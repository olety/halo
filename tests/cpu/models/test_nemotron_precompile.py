"""CPU tests for Nemotron-H opt-in async multi-TU CUDA and parallel Triton precompilation
(``HALO_NEMOTRON_ASYNC_PRECOMPILE``)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from triton.runtime.cache import get_cache_manager

import halo.env
from halo.entrypoints.nemotron_precompile import (
    build_adamw_bf16_compile_specs,
    build_liger_ce_compile_specs,
    reset_nemotron_async_precompile_state,
    start_nemotron_async_precompile_from_config,
    wait_nemotron_async_precompile,
)
from halo.env import (
    NEMOTRON_ASYNC_PRECOMPILE_ENV,
    NEMOTRON_COLD_STEP1_OPT_ENV,
    nemotron_async_precompile_enabled,
    nemotron_cold_step1_opt_enabled,
)
from halo.kernels.blockwise_fp8_sm90 import get_blockwise_fp8_cuda_sources
from halo.kernels.nemotron_cuda_build import (
    generate_blockwise_fp8_multi_tu_sources,
    generate_nemotron_tg_multi_tu_sources,
    load_blockwise_fp8_cuda_ops_parallel,
    load_nemotron_tg_cuda_ops_parallel,
    reset_nemotron_cuda_build_state,
)
from halo.kernels.nemotron_precompile import (
    NemotronTritonConfig,
    build_nemotron_triton_compile_specs,
    is_triton_spec_disk_cached,
    register_post_wait_hook,
    reset_nemotron_triton_precompile_state,
    run_post_wait_hooks,
    shard_triton_specs,
    start_nemotron_triton_precompile,
    submit_nemotron_triton_specs,
    wait_nemotron_triton_precompile,
    warm_nemotron_expert_kernels_once,
)
from halo.kernels.nemotron_tunable_gemm import get_nemotron_tg_cuda_source
from halo.models.attention import nemotron_fast_attention as nfa
from halo.models.gradient_checkpointing import RecomputeScope
from halo.models.micro_batched_forward import MicroBatchedForward


def _fake_nemotron_config():
    return SimpleNamespace(
        model_type="nemotron_h",
        hidden_size=2688,
        vocab_size=131072,
        mamba_num_heads=64,
        mamba_head_dim=64,
        ssm_state_size=128,
        n_groups=8,
        chunk_size=128,
        hybrid_override_pattern="MEMEMAEM",
        use_conv_bias=True,
        n_routed_experts=128,
        num_experts_per_tok=6,
        norm_topk_prob=True,
    )


def test_default_off_switch_invariance(monkeypatch):
    monkeypatch.delenv(NEMOTRON_ASYNC_PRECOMPILE_ENV, raising=False)
    assert not nemotron_async_precompile_enabled()
    assert start_nemotron_async_precompile_from_config(_fake_nemotron_config(), sm=89) == (False, False, 0)

    monkeypatch.setenv(NEMOTRON_ASYNC_PRECOMPILE_ENV, "0")
    assert not nemotron_async_precompile_enabled()
    assert start_nemotron_async_precompile_from_config(_fake_nemotron_config(), sm=89) == (False, False, 0)


def test_multi_tu_source_splits_isolate_cuda_from_torch_headers():
    tg_files = generate_nemotron_tg_multi_tu_sources(get_nemotron_tg_cuda_source())
    assert set(tg_files) == {
        "nemotron_tg_kernels.h",
        "nemotron_tg_api.h",
        "cu_tg_route_gather.cu",
        "cu_tg_relu_meta.cu",
        "host_tg_cublaslt.cpp",
        "host_tg_launchers.cpp",
        "bindings.cpp",
    }
    for fname, src in tg_files.items():
        if fname.endswith(".cu"):
            assert "torch/extension.h" not in src
            assert "ATen/" not in src
        if fname.endswith(".cpp"):
            assert "<<<" not in src

    fp8_src, fp8_bind = get_blockwise_fp8_cuda_sources()
    fp8_files = generate_blockwise_fp8_multi_tu_sources(fp8_src, fp8_bind)
    assert set(fp8_files) == {
        "fp8_kernels.h",
        "fp8_api.h",
        "cu_fp8_2d.cu",
        "cu_fp8_grouped.cu",
        "host_fp8.cpp",
        "bindings.cpp",
    }
    for fname, src in fp8_files.items():
        if fname.endswith(".cu"):
            assert "torch/extension.h" not in src
            assert "ATen/" not in src
        if fname.endswith(".cpp"):
            assert "<<<" not in src


def test_triton_spec_pruning_and_gpu_key_selection():
    cfg_ep1_unpacked = NemotronTritonConfig(
        sm=89,
        dtype=torch.bfloat16,
        hidden_size=2688,
        vocab_size=131072,
        num_experts=128,
        top_k=6,
        ep_size=1,
        gpu_key="default",
        max_length=1024,
        has_seq_idx=False,
    )
    specs_ep1 = build_nemotron_triton_compile_specs(cfg_ep1_unpacked)
    labels_ep1 = {s.label for s in specs_ep1}
    assert any("mamba_pipe_scan_fwd" in lbl for lbl in labels_ep1)
    assert all("seq1" not in lbl for lbl in labels_ep1)
    assert "tc_router_fwd" not in labels_ep1
    assert "ep_wire_pad" not in labels_ep1
    assert "ep_wire_gather_reduce_k6_w1" in labels_ep1
    assert "ep_wire_gather_reduce_k6_w0" in labels_ep1
    assert "ep_wire_unsort_dw_k6" in labels_ep1
    assert "ep_wire_epilogue_b1_s1_r0" not in labels_ep1
    assert "ep_wire_epilogue_b0_s1_r0" in labels_ep1

    # dA_cumsum[:, :, :, -1] is 4-byte aligned, so state_passing dA_cs_ptr must not carry tt.divisibility=16.
    sp_fwd = next(s for s in specs_ep1 if s.label == "mamba_pipe_sp_fwd_seq0")
    assert sp_fwd.attrs.get((1,), []) == []
    sp_bwd = next(s for s in specs_ep1 if s.label.startswith("mamba_pipe_sp_bwd_") and s.label.endswith("_seq0"))
    assert sp_bwd.attrs.get((2,), []) == []

    # AdamW multi-tensor norm_first_prog is int64; Liger CE sum_non_ignore_weight is int32.
    adam_specs = build_adamw_bf16_compile_specs(89, use_multi_tensor=True, ep_size=1)
    norm_spec = next(s for s in adam_specs if s.label.startswith("adamw_norm_sq_"))
    assert norm_spec.signature["norm_first_prog"] == "*i64"
    liger_specs = build_liger_ce_compile_specs(
        89, dtype=torch.bfloat16, hidden_size=2688, vocab_size=131072, include_fp8_predicted_variant=False
    )
    ce_spec = next(s for s in liger_specs if s.label.startswith("liger_ce_sum_acc1_"))
    assert ce_spec.signature["sum_non_ignore_weight"] == "i32"

    cfg_ep8_h200 = NemotronTritonConfig(
        sm=90,
        dtype=torch.bfloat16,
        hidden_size=2688,
        vocab_size=131072,
        num_experts=128,
        top_k=6,
        ep_size=8,
        gpu_key="H200",
        max_length=8192,
        has_seq_idx=False,
        fp8_gemm_mode="native",
    )
    specs_ep8 = build_nemotron_triton_compile_specs(cfg_ep8_h200)
    labels_ep8 = {s.label for s in specs_ep8}
    assert "ep_wire_pad" in labels_ep8
    assert "ep_wire_unsort_dw_k6" in labels_ep8
    assert "ep_wire_epilogue_b1_s1_r0" in labels_ep8
    cs_bwd_h200 = next(s for s in specs_ep8 if s.label == "mamba_cumsum_bwd_bf16")
    cs_bwd_def = next(s for s in specs_ep1 if s.label == "mamba_cumsum_bwd_bf16")
    assert cs_bwd_h200.constexprs != cs_bwd_def.constexprs


def test_local_rank_sharding_partitions_specs_disjointly():
    cfg = NemotronTritonConfig(
        sm=90,
        dtype=torch.bfloat16,
        hidden_size=2688,
        vocab_size=131072,
        num_experts=128,
        top_k=6,
        ep_size=8,
        has_seq_idx=False,
    )
    specs = build_nemotron_triton_compile_specs(cfg)
    shards = [shard_triton_specs(specs, shard_rank=r, shard_world=8) for r in range(8)]
    all_keys = [s.cache_key for shard in shards for s in shard]
    assert len(all_keys) == len(specs)
    assert set(all_keys) == {s.cache_key for s in specs}


def test_expert_warmup_deduplicates_across_23_moe_layers():
    reset_nemotron_triton_precompile_state()
    calls = 0

    class _FakeMixer:
        _use_grouped_mm = True
        ep_size = 8
        experts_per_rank = 16

        def __init__(self) -> None:
            self._expert_kernels_warmed = False

        def _warm_expert_kernels(self, _device, _dtype, _hidden, _top_k) -> None:
            nonlocal calls
            calls += 1
            self._expert_kernels_warmed = True

    mixers = [_FakeMixer() for _ in range(23)]
    dev = torch.device("cpu")
    executed = [warm_nemotron_expert_kernels_once(m, dev, torch.bfloat16, 2688, 6) for m in mixers]
    assert calls == 1
    assert executed[0] is True
    assert not any(executed[1:])
    assert all(m._expert_kernels_warmed for m in mixers)
    reset_nemotron_triton_precompile_state()


@pytest.mark.parametrize(
    ("sm", "gpu_key", "ep_size", "fp8_mode", "compact_single_pass"),
    [
        (89, "default", 1, "off", False),
        (89, "default", 1, "native", False),
        (90, "H200", 8, "native", False),
    ],
)
def test_offline_triton_precompile_and_warm_cache_skip(
    monkeypatch, tmp_path, sm, gpu_key, ep_size, fp8_mode, compact_single_pass
):
    cache_dir = tmp_path / f"triton_sm{sm}_{fp8_mode}"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    reset_nemotron_async_precompile_state()

    cfg = NemotronTritonConfig(
        sm=sm,
        dtype=torch.bfloat16,
        hidden_size=2688,
        vocab_size=131072,
        num_experts=128,
        top_k=6,
        ep_size=ep_size,
        gpu_key=gpu_key,
        max_length=1024 if ep_size == 1 else 8192,
        has_seq_idx=False,
        compact_single_pass=compact_single_pass,
        fp8_gemm_mode=fp8_mode,
        fp8_saved_moe=True,
    )
    queued = start_nemotron_triton_precompile(cfg, max_workers=6)
    adam_specs = build_adamw_bf16_compile_specs(sm, use_multi_tensor=True, ep_size=ep_size)
    liger_specs = build_liger_ce_compile_specs(
        sm,
        dtype=torch.bfloat16,
        hidden_size=2688,
        vocab_size=131072,
        include_fp8_predicted_variant=(fp8_mode == "native" and sm == 90),
    )
    queued += submit_nemotron_triton_specs(adam_specs + liger_specs, max_workers=6)
    assert queued > 0

    stats = wait_nemotron_triton_precompile()
    assert stats.failed == 0
    assert stats.completed == queued
    assert not any(t.name.startswith("halo-nemotron-triton-") and t.is_alive() for t in threading.enumerate())

    # Second launch against the warm TRITON_CACHE_DIR must skip every cubin and spawn zero worker threads.
    reset_nemotron_async_precompile_state()
    warm_queued = start_nemotron_triton_precompile(cfg, max_workers=6)
    warm_queued += submit_nemotron_triton_specs(adam_specs + liger_specs, max_workers=6)
    warm_stats = wait_nemotron_triton_precompile()
    assert warm_queued == 0
    assert warm_stats.submitted == 0
    assert warm_stats.skipped_cached == queued
    reset_nemotron_async_precompile_state()


def test_multi_tu_cuda_extensions_compile_and_warm_reload(monkeypatch, tmp_path):
    data_root = tmp_path / "data"
    monkeypatch.setattr(halo.env, "HALO_DATA_ROOT", str(data_root))
    sentinel_arch = "7.5 8.0 8.6 9.0 10.0 12.0+PTX"
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", sentinel_arch)
    monkeypatch.delenv("MAX_JOBS", raising=False)
    reset_nemotron_cuda_build_state()

    tg_src = get_nemotron_tg_cuda_source()
    fp8_src, fp8_bind = get_blockwise_fp8_cuda_sources()

    # Build tg (sm89) and fp8 (sm90) concurrently on two threads as local_rank 0 does on SM90;
    # neither may mutate os.environ["TORCH_CUDA_ARCH_LIST"] or os.environ["MAX_JOBS"].
    results: dict[str, tuple[object, float]] = {}
    errors: list[BaseException] = []

    def _build_tg() -> None:
        try:
            t0 = time.perf_counter()
            mod = load_nemotron_tg_cuda_ops_parallel(tg_src, arch_tag="sm89")
            results["tg"] = (mod, time.perf_counter() - t0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _build_fp8() -> None:
        try:
            t0 = time.perf_counter()
            mod = load_blockwise_fp8_cuda_ops_parallel(fp8_src, fp8_bind, arch_tag="sm90")
            results["fp8"] = (mod, time.perf_counter() - t0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t_tg = threading.Thread(target=_build_tg)
    t_fp8 = threading.Thread(target=_build_fp8)
    t_tg.start()
    t_fp8.start()
    t_tg.join()
    t_fp8.join()
    assert not errors, f"concurrent multi-TU builds failed: {errors}"
    assert os.environ.get("TORCH_CUDA_ARCH_LIST") == sentinel_arch
    assert os.environ.get("MAX_JOBS") is None

    tg_mod, tg_cold_s = results["tg"]
    fp8_mod, fp8_cold_s = results["fp8"]
    for fn in (
        "gemm_2d",
        "grouped_mm",
        "route_hist_scan",
        "route_place_i32",
        "route_unscatter_grad_w",
        "gather_bf16_i32",
        "gather_reduce_bf16_i32",
        "relu2_fwd_bf16",
        "relu2_adjoint_bwd_bf16",
        "relu2_mlp_bwd_bf16",
        "pack_qkv_bf16",
        "stats",
        "report",
        "reset_caches",
    ):
        assert hasattr(tg_mod, fn), f"nemotron_tg missing {fn}"
    for fn in (
        "probe_sm90_caps",
        "quantize_1x128_2d",
        "quantize_1x128_t_2d",
        "quantize_128x128_2d",
        "quantize_128x128_3d",
        "fp8_mm_fwd",
        "fp8_mm_dgrad",
        "fp8_mm_dgrad_prequant_w",
        "fp8_mm_wgrad",
        "fp8_grouped_mm_fwd",
        "fp8_grouped_mm_dgrad",
        "fp8_grouped_mm_wgrad",
    ):
        assert hasattr(fp8_mod, fn), f"blockwise_fp8_sm90 missing {fn}"

    tg_so = os.path.abspath(str(getattr(tg_mod, "__file__", "")))
    fp8_so = os.path.abspath(str(getattr(fp8_mod, "__file__", "")))
    assert tg_so.startswith(str(data_root / "cuda_ops"))
    assert fp8_so.startswith(str(data_root / "cuda_ops"))
    assert os.path.isfile(os.path.join(os.path.dirname(tg_so), ".build.ready"))
    assert os.path.isfile(os.path.join(os.path.dirname(fp8_so), ".build.ready"))

    # Concurrent warm reload across 8 threads must all hit the same ready .so with zero probe race or rebuild.
    reset_nemotron_cuda_build_state()
    barrier = threading.Barrier(8)
    warm_paths: list[str] = []
    warm_lock = threading.Lock()
    warm_errors: list[BaseException] = []
    t1 = time.perf_counter()

    def _warm_worker() -> None:
        try:
            barrier.wait()
            mod = load_nemotron_tg_cuda_ops_parallel(tg_src, arch_tag="sm89")
            with warm_lock:
                warm_paths.append(os.path.abspath(str(getattr(mod, "__file__", ""))))
        except BaseException as exc:  # noqa: BLE001
            warm_errors.append(exc)

    threads = [threading.Thread(target=_warm_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    tg_warm_s = time.perf_counter() - t1
    assert not warm_errors
    assert len(warm_paths) == 8 and set(warm_paths) == {tg_so}
    assert tg_warm_s < 1.0 and tg_warm_s < tg_cold_s

    reset_nemotron_cuda_build_state()
    t3 = time.perf_counter()
    fp8_warm = load_blockwise_fp8_cuda_ops_parallel(fp8_src, fp8_bind, arch_tag="sm90")
    fp8_warm_s = time.perf_counter() - t3
    assert hasattr(fp8_warm, "fp8_mm_fwd")
    assert fp8_warm_s < 0.5 and fp8_warm_s < fp8_cold_s

    # A truncated/corrupt .so without .build.ready for a never-loaded arch must never be dlopen'd: discard and rebuild.
    reset_nemotron_cuda_build_state()
    partial_root = tmp_path / "data_partial"
    sm90_tag_dir = os.path.basename(os.path.dirname(tg_so)).replace("_sm89", "_sm90")
    sm90_so_name = os.path.basename(tg_so).replace("_sm89", "_sm90")
    partial_dir = partial_root / "cuda_ops" / sm90_tag_dir
    partial_dir.mkdir(parents=True, exist_ok=True)
    partial_so = partial_dir / sm90_so_name
    partial_so.write_bytes(b"NOT_AN_ELF_PARTIAL_SO")
    monkeypatch.setattr(halo.env, "HALO_DATA_ROOT", str(partial_root))
    rebuilt = load_nemotron_tg_cuda_ops_parallel(tg_src, arch_tag="sm90")
    assert hasattr(rebuilt, "gemm_2d")
    assert (partial_dir / ".build.ready").is_file()
    assert partial_so.stat().st_size > 1024

    print(
        f"MTU build timings: tg_sm89={tg_cold_s:.2f}s (warm8 {tg_warm_s:.4f}s), "
        f"fp8_sm90={fp8_cold_s:.2f}s (warm {fp8_warm_s:.4f}s)"
    )
    reset_nemotron_cuda_build_state()
    wait_nemotron_async_precompile()


def test_triton_cache_requires_cubin_and_deferred_hooks(monkeypatch, tmp_path):
    cache_dir = tmp_path / "triton_partial"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    reset_nemotron_triton_precompile_state()

    specs = build_adamw_bf16_compile_specs(89, use_multi_tensor=True, ep_size=1)
    spec = specs[0]
    key_hash = hashlib.sha256(spec.cache_key.encode("utf-8")).hexdigest()
    meta_name = f"{spec.kernel_name[:150]}.json"
    cm = get_cache_manager(key_hash)
    meta_path = cm.put("{}", meta_name, binary=False)
    cm.put_group(meta_name, {meta_name: meta_path})
    # Metadata without a .cubin must not be treated as a warm disk cache hit.
    assert not is_triton_spec_disk_cached(spec)

    hook_calls: list[int] = []
    register_post_wait_hook(lambda: hook_calls.append(1))
    wait_nemotron_triton_precompile(run_hooks=False)
    assert hook_calls == []
    run_post_wait_hooks()
    assert hook_calls == [1]
    run_post_wait_hooks()
    assert hook_calls == [1]
    reset_nemotron_triton_precompile_state()


def test_spilled_attention_recompute_scope_and_inplace_microbatch_loss(monkeypatch):
    def _fake_fwd(_backend, q, _k, _v, _scaling, *, needs_lse):
        return q * 2.0, (torch.zeros(1) if needs_lse else None), (), ()

    def _fake_bwd(_backend, dout, q, k, v, _out, _lse, _et, _es, _scale, _det):
        return dout * 2.0, torch.zeros_like(k), torch.zeros_like(v)

    monkeypatch.setattr(nfa, "_run_forward_kernel", _fake_fwd)
    monkeypatch.setattr(nfa, "_run_backward_kernel", _fake_bwd)

    owner = torch.nn.Module()
    q = torch.randn(1, 4, 2, 8, requires_grad=True)
    k = torch.randn(1, 4, 2, 8, requires_grad=True)
    v = torch.randn(1, 4, 2, 8, requires_grad=True)
    scope = RecomputeScope()
    # Pass 1: spilled layer sets use_replay=False under checkpoint no_grad.
    with scope, torch.no_grad():
        out1 = nfa.run_fast_causal_attention(
            owner, q, k, v, backend="sdpa", scaling=1.0, deterministic=False, use_replay=False
        )
    assert torch.allclose(out1, q * 2.0)
    # Pass 2: recompute after step_plan pop passes use_replay=True; must fall back to direct recompute cleanly.
    with scope:
        out2 = nfa.run_fast_causal_attention(
            owner, q, k, v, backend="sdpa", scaling=1.0, deterministic=False, use_replay=True
        )
        out2.sum().backward()
    assert torch.allclose(q.grad, torch.full_like(q, 2.0))

    # MicroBatchedForward _LossGradient must tolerate in-place loss scaling (e.g. Trainer.compute_loss loss *= scale).
    weight = torch.nn.Parameter(torch.tensor(3.0))

    class _ToyModel(torch.nn.Module):
        def forward(self, input_ids=None, labels=None, num_items_in_batch=None):
            return {"loss": (weight * input_ids.float().sum()) / num_items_in_batch}

    toy = _ToyModel()
    mbf = MicroBatchedForward(toy, toy.forward, bound=2, row_tokens=1, hold_gradient_sync=torch.enable_grad)
    inp = torch.ones((4, 1), dtype=torch.long)
    out = mbf(input_ids=inp, labels=inp, num_items_in_batch=torch.tensor(4.0))
    loss = out["loss"]
    loss *= 2.0
    loss.backward()
    assert mbf.loss_gradient is not None and float(mbf.loss_gradient) == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("async_flag", "cold_opt_flag", "smpo_fast", "padding_free", "expected_seq_idx"),
    [
        ("0", "0", "0", False, "not_called"),
        ("1", "0", "0", False, False),
        ("1", "1", "1", False, None),
        ("1", "1", "0", True, True),
    ],
)
def test_smpo_script_nemotron_async_precompile_contract(
    monkeypatch, async_flag: str, cold_opt_flag: str, smpo_fast: str, padding_free: bool, expected_seq_idx
) -> None:
    monkeypatch.setenv(NEMOTRON_ASYNC_PRECOMPILE_ENV, async_flag)
    monkeypatch.setenv(NEMOTRON_COLD_STEP1_OPT_ENV, cold_opt_flag)
    monkeypatch.setenv("HALO_SMPO_FAST_PATH", smpo_fast)

    smpo_path = Path(__file__).resolve().parents[3] / "scripts/training/preference/smpo.py"
    spec = importlib.util.spec_from_file_location("_test_smpo_script", smpo_path)
    assert spec is not None and spec.loader is not None
    smpo_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smpo_mod)

    events: list[str] = []
    captured: dict[str, object] = {}

    args = SimpleNamespace(text_only_model=False, reset_sinks=False)
    smpo_cfg = SimpleNamespace(
        use_cpu=False,
        padding_free=padding_free,
        max_prompt_length=2048,
        max_grad_norm=1.0,
        bf16=True,
        optim="adamw_torch_fused",
    )
    model_cfg = SimpleNamespace(model_name_or_path="dummy/nemotron", model_revision=None, trust_remote_code=False)
    dist_args = SimpleNamespace(bf16_optimizer=None, context_parallel_size=1, pipeline_parallel_size=1)
    p_cfg = SimpleNamespace(ep_size=8, is_cp_mode=False, is_pp_mode=False)
    ctx = SimpleNamespace(parallelism_config=p_cfg, local_rank=2)

    monkeypatch.setattr(smpo_mod, "parse_script_args", lambda *a, **kw: (args, smpo_cfg, model_cfg, dist_args))
    monkeypatch.setattr(smpo_mod, "init_training_script", lambda *a, **kw: ctx)
    monkeypatch.setattr(smpo_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(smpo_mod, "get_local_world_size", lambda: 8)
    monkeypatch.setattr(smpo_mod, "probe_checkpoint", lambda *a, **kw: (_fake_nemotron_config(), False))
    monkeypatch.setattr(smpo_mod, "resolve_training_dtype", lambda _c: torch.bfloat16)
    monkeypatch.setattr(smpo_mod, "resolve_bf16_optimizer", lambda *a, **kw: True)

    def _fake_start(cfg, **kw):
        events.append("start_precompile")
        captured.update(kw)
        return False, False, 1

    def _fake_wait(*a, **kw):
        events.append("wait_precompile")

    def _fake_load_datasets(*a, **kw):
        events.append("load_datasets")
        return {}, False

    def _fake_load_model(*a, **kw):
        events.append("load_model")
        return SimpleNamespace(model=object(), tokenizer=object(), processing_class=object())

    def _fake_prepare_data(*a, **kw):
        events.append("prepare_data")
        return None, None, None

    monkeypatch.setattr(smpo_mod, "start_nemotron_async_precompile_from_config", _fake_start)
    monkeypatch.setattr(smpo_mod, "wait_nemotron_async_precompile", _fake_wait)
    monkeypatch.setattr(smpo_mod, "load_script_datasets", _fake_load_datasets)
    monkeypatch.setattr(smpo_mod, "resolve_preference_vlm_run", lambda *a, **kw: False)
    monkeypatch.setattr(smpo_mod, "resolve_smpo_attn_default", lambda *a, **kw: "sdpa")
    monkeypatch.setattr(smpo_mod, "load_policy_model", _fake_load_model)
    monkeypatch.setattr(smpo_mod, "apply_max_length", lambda *a, **kw: a[3])
    monkeypatch.setattr(smpo_mod, "install_resolved_tokenizer", lambda *a, **kw: a[0])
    monkeypatch.setattr(smpo_mod, "apply_text_path_padding_side", lambda *a, **kw: None)
    monkeypatch.setattr(smpo_mod, "configure_adapter_training", lambda *a, **kw: None)
    monkeypatch.setattr(smpo_mod, "apply_vision_options", lambda *a, **kw: None)
    monkeypatch.setattr(smpo_mod, "log_model_info", lambda *a, **kw: None)
    monkeypatch.setattr(smpo_mod, "prepare_script_preference_data", _fake_prepare_data)
    monkeypatch.setattr(smpo_mod, "configure_balancing_and_build_callbacks", lambda *a, **kw: [])
    monkeypatch.setattr(smpo_mod, "barrier", lambda: None)
    monkeypatch.setattr(smpo_mod, "distributed_trainer_kwargs", lambda *a, **kw: {})
    monkeypatch.setattr(smpo_mod, "SMPOTrainer", lambda *a, **kw: object())
    monkeypatch.setattr(smpo_mod, "install_smpo_fast_path", lambda _t: False)
    monkeypatch.setattr(smpo_mod, "run_trainer", lambda *a, **kw: events.append("run_trainer"))

    smpo_mod.main()

    if expected_seq_idx == "not_called":
        assert "start_precompile" not in events
        assert "wait_precompile" not in events
    else:
        assert events == [
            "start_precompile",
            "load_datasets",
            "load_model",
            "wait_precompile",
            "prepare_data",
            "run_trainer",
        ]
        assert captured["use_liger_kernel"] is False
        assert captured["use_adamw_bf16"] is True
        assert captured["max_length"] is None
        assert captured["ep_size"] == 8
        assert captured["local_rank"] == 2
        assert captured["local_world_size"] == 8
        assert captured["has_seq_idx"] is expected_seq_idx
        if cold_opt_flag == "1":
            assert captured["max_grad_norm"] == 1.0
        else:
            assert "max_grad_norm" not in captured


def test_cold_step1_opt_default_off_and_pruned_specs(monkeypatch, tmp_path):
    monkeypatch.delenv(NEMOTRON_COLD_STEP1_OPT_ENV, raising=False)
    assert not nemotron_cold_step1_opt_enabled()

    # Minimal-header + CPython C-API generators keep pure-CUDA isolation and drop pybind11/ATen monolith.
    tg_fast = generate_nemotron_tg_multi_tu_sources(get_nemotron_tg_cuda_source(), minimal_headers=True)
    assert "<ATen/ATen.h>" not in tg_fast["nemotron_tg_api.h"]
    assert "<ATen/ATen.h>" not in tg_fast["host_tg_cublaslt.cpp"]
    assert "<ATen/ATen.h>" not in tg_fast["host_tg_launchers.cpp"]
    assert "pybind11" not in tg_fast["bindings.cpp"]
    assert "PyInit_" in tg_fast["bindings.cpp"]

    fp8_src, fp8_bind = get_blockwise_fp8_cuda_sources()
    fp8_fast = generate_blockwise_fp8_multi_tu_sources(fp8_src, fp8_bind, minimal_headers=True)
    assert "<ATen/ATen.h>" not in fp8_fast["fp8_api.h"]
    assert "<ATen/ATen.h>" not in fp8_fast["host_fp8.cpp"]
    assert "pybind11" not in fp8_fast["bindings.cpp"]
    assert "PyInit_" in fp8_fast["bindings.cpp"]

    # Pruned SM90 EP8 spec set removes fp32 norms/mamba, unused epilogues, dead AdamW/Liger combos,
    # and moves moe_route_sort into the parallel Triton pool.
    monkeypatch.setenv(NEMOTRON_COLD_STEP1_OPT_ENV, "1")
    cfg_base = NemotronTritonConfig(
        sm=90,
        dtype=torch.bfloat16,
        hidden_size=2688,
        vocab_size=131072,
        num_experts=128,
        top_k=6,
        ep_size=8,
        gpu_key="H200",
        max_length=8192,
        has_seq_idx=False,
        fp8_gemm_mode="native",
    )
    cfg_opt = NemotronTritonConfig(
        sm=90,
        dtype=torch.bfloat16,
        hidden_size=2688,
        vocab_size=131072,
        num_experts=128,
        top_k=6,
        ep_size=8,
        gpu_key="H200",
        max_length=8192,
        has_seq_idx=False,
        fp8_gemm_mode="native",
        param_dtypes=(torch.bfloat16,),
        has_shared_expert=True,
        cold_step1_opt=True,
    )
    specs_base = build_nemotron_triton_compile_specs(cfg_base)
    specs_opt = build_nemotron_triton_compile_specs(cfg_opt)
    labels_opt = {s.label for s in specs_opt}
    assert len(specs_opt) < len(specs_base)
    assert all("_fp32" not in lbl for lbl in labels_opt)
    assert "mamba_pipe_scan_fwd_bf16_hpc8_seq0" in labels_opt
    assert "mamba_pipe_scan_fwd_bf16_hpc4_seq0" not in labels_opt
    assert "ep_wire_epilogue_b0_s1_r0" in labels_opt
    assert "ep_wire_epilogue_b1_s1_r0" in labels_opt
    assert "ep_wire_epilogue_b0_s0_r1" not in labels_opt
    assert "moe_route_sort_hist_e16_k6" in labels_opt
    assert "moe_route_sort_scan_e16" in labels_opt
    assert "moe_route_sort_place_e16_k6" in labels_opt

    adam_base = build_adamw_bf16_compile_specs(90, use_multi_tensor=True, ep_size=8)
    adam_opt = build_adamw_bf16_compile_specs(
        90, use_multi_tensor=True, ep_size=8, max_grad_norm=1.0, cold_step1_opt=True
    )
    assert len(adam_base) == 28
    assert len(adam_opt) == 8
    assert all("_sk0_" in s.label for s in adam_opt if "norm_sq" not in s.label)

    liger_base = build_liger_ce_compile_specs(
        90, dtype=torch.bfloat16, hidden_size=2688, vocab_size=131072, include_fp8_predicted_variant=True
    )
    liger_opt = build_liger_ce_compile_specs(
        90,
        dtype=torch.bfloat16,
        hidden_size=2688,
        vocab_size=131072,
        include_fp8_predicted_variant=True,
        average_tokens_across_devices=True,
        cold_step1_opt=True,
    )
    assert len(liger_base) == 4
    assert len(liger_opt) == 2
    assert all("_sum_" in s.label for s in liger_opt)

    # Async spec-packing coordinator compiles all pruned SM90 specs with 0 failures and leaves 0 lingering threads.
    cache_dir = tmp_path / "triton_sm90_cold_opt"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv(NEMOTRON_ASYNC_PRECOMPILE_ENV, "1")
    monkeypatch.setenv("HALO_NEMOTRON_FAST_PATH", "1")
    monkeypatch.setenv("HALO_MAMBA2_SCAN_PIPELINED", "1")
    monkeypatch.setenv("HALO_NEMOTRON_EP_OVERLAP", "1")
    monkeypatch.setenv("HALO_NEMOTRON_FP8_GEMM", "native")
    monkeypatch.setenv("HALO_NEMOTRON_TUNABLE_GEMM", "0")
    monkeypatch.setenv("HALO_ADAMW_BF16_MULTI_TENSOR", "1")
    reset_nemotron_async_precompile_state()
    try:
        fake_cfg = _fake_nemotron_config()
        fake_cfg.n_shared_experts = 1
        # Avoid CUDA build in CPU test by targeting sm=89 with fp8 native (skips fp8 build) + tg=0.
        tg_s, fp8_s, queued = start_nemotron_async_precompile_from_config(
            fake_cfg,
            sm=89,
            gpu_key="default",
            ep_size=1,
            max_length=1024,
            has_seq_idx=False,
            max_grad_norm=1.0,
            average_tokens_across_devices=True,
        )
        assert not tg_s and not fp8_s and queued == 1
        stats = wait_nemotron_async_precompile(arch_tag="sm89")
        assert stats.triton_failed == 0
        assert stats.triton_submitted > 0
        assert stats.triton_completed == stats.triton_submitted
        assert not [t for t in threading.enumerate() if t.is_alive() and t.name.startswith("halo-")]
    finally:
        reset_nemotron_async_precompile_state()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
