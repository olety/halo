"""CPU tests for Nemotron-H opt-in async multi-TU CUDA and parallel Triton precompilation
(``HALO_NEMOTRON_ASYNC_PRECOMPILE``)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
import torch

import halo.env
from halo.entrypoints.nemotron_precompile import (
    build_adamw_bf16_compile_specs,
    build_liger_ce_compile_specs,
    reset_nemotron_async_precompile_state,
    start_nemotron_async_precompile_from_config,
    wait_nemotron_async_precompile,
)
from halo.env import NEMOTRON_ASYNC_PRECOMPILE_ENV, nemotron_async_precompile_enabled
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
    reset_nemotron_triton_precompile_state,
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
    monkeypatch.setattr(halo.env, "HALO_DATA_ROOT", str(tmp_path / "data"))
    reset_nemotron_cuda_build_state()

    t0 = time.perf_counter()
    tg_mod = load_nemotron_tg_cuda_ops_parallel(get_nemotron_tg_cuda_source(), arch_tag="sm89")
    tg_cold_s = time.perf_counter() - t0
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

    reset_nemotron_cuda_build_state()
    t1 = time.perf_counter()
    tg_warm = load_nemotron_tg_cuda_ops_parallel(get_nemotron_tg_cuda_source(), arch_tag="sm89")
    tg_warm_s = time.perf_counter() - t1
    assert hasattr(tg_warm, "gemm_2d")
    assert tg_warm_s < 0.5 and tg_warm_s < tg_cold_s

    fp8_src, fp8_bind = get_blockwise_fp8_cuda_sources()
    t2 = time.perf_counter()
    fp8_mod = load_blockwise_fp8_cuda_ops_parallel(fp8_src, fp8_bind, arch_tag="sm90")
    fp8_cold_s = time.perf_counter() - t2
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

    reset_nemotron_cuda_build_state()
    t3 = time.perf_counter()
    fp8_warm = load_blockwise_fp8_cuda_ops_parallel(fp8_src, fp8_bind, arch_tag="sm90")
    fp8_warm_s = time.perf_counter() - t3
    assert hasattr(fp8_warm, "fp8_mm_fwd")
    assert fp8_warm_s < 0.5 and fp8_warm_s < fp8_cold_s
    print(
        f"MTU build timings: tg_sm89={tg_cold_s:.2f}s (warm {tg_warm_s:.4f}s), "
        f"fp8_sm90={fp8_cold_s:.2f}s (warm {fp8_warm_s:.4f}s)"
    )
    reset_nemotron_cuda_build_state()
    wait_nemotron_async_precompile()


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
