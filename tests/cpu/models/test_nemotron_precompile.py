"""CPU tests for Nemotron-H opt-in async multi-TU CUDA and parallel Triton precompilation
(``HALO_NEMOTRON_ASYNC_PRECOMPILE``)."""

from __future__ import annotations

import hashlib
import threading
from types import SimpleNamespace

import pytest
import torch
from triton.runtime.cache import get_cache_manager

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
from halo.models.attention import nemotron_fast_attention as nfa
from halo.models.gradient_checkpointing import RecomputeScope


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
    assert start_nemotron_async_precompile_from_config(_fake_nemotron_config(), sm=89) == 0

    monkeypatch.setenv(NEMOTRON_ASYNC_PRECOMPILE_ENV, "0")
    assert not nemotron_async_precompile_enabled()
    assert start_nemotron_async_precompile_from_config(_fake_nemotron_config(), sm=89) == 0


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
    assert "relu2_fwd_wr0" in labels_ep1
    assert "sparse_router_bwd_dx_k6" in labels_ep1

    # dA_cumsum[:, :, :, -1] is 4-byte aligned, so state_passing dA_cs_ptr must not carry tt.divisibility=16.
    sp_fwd = next(s for s in specs_ep1 if s.label == "mamba_pipe_sp_fwd_seq0")
    assert sp_fwd.attrs.get((1,), []) == []
    sp_bwd = next(s for s in specs_ep1 if s.label.startswith("mamba_pipe_sp_bwd_") and s.label.endswith("_seq0"))
    assert sp_bwd.attrs.get((2,), []) == []

    # AdamW multi-tensor norm_first_prog is int64; Liger CE sum_non_ignore_weight is int32.
    adam_specs = build_adamw_bf16_compile_specs(89, use_multi_tensor=True, ep_size=1)
    norm_spec = next(s for s in adam_specs if s.label.startswith("adamw_norm_sq_"))
    assert norm_spec.signature["norm_first_prog"] == "*i64"
    liger_specs = build_liger_ce_compile_specs(89, dtype=torch.bfloat16, hidden_size=2688, vocab_size=131072)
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
    )
    specs_ep8 = build_nemotron_triton_compile_specs(cfg_ep8_h200)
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
    ("sm", "gpu_key", "ep_size"),
    [
        (89, "default", 1),
        (90, "H200", 8),
    ],
)
def test_offline_triton_precompile_and_warm_cache_skip(monkeypatch, tmp_path, sm, gpu_key, ep_size):
    cache_dir = tmp_path / f"triton_sm{sm}"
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
    )
    queued = start_nemotron_triton_precompile(cfg, max_workers=6)
    adam_specs = build_adamw_bf16_compile_specs(sm, use_multi_tensor=True, ep_size=ep_size)
    liger_specs = build_liger_ce_compile_specs(sm, dtype=torch.bfloat16, hidden_size=2688, vocab_size=131072)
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


def test_spilled_attention_recompute_scope(monkeypatch):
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


def test_cold_step1_opt_spec_pruning_and_async_spec_coordinator(monkeypatch, tmp_path):
    monkeypatch.delenv(NEMOTRON_COLD_STEP1_OPT_ENV, raising=False)
    assert not nemotron_cold_step1_opt_enabled()

    monkeypatch.setenv(NEMOTRON_COLD_STEP1_OPT_ENV, "1")
    assert nemotron_cold_step1_opt_enabled()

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
        param_dtypes=(torch.bfloat16,),
        cold_step1_opt=True,
    )
    specs_base = build_nemotron_triton_compile_specs(cfg_base)
    specs_opt = build_nemotron_triton_compile_specs(cfg_opt)
    labels_opt = {s.label for s in specs_opt}
    assert len(specs_opt) < len(specs_base)
    assert all("_fp32" not in lbl for lbl in labels_opt)
    assert "mamba_pipe_scan_fwd_bf16_hpc8_seq0" in labels_opt
    assert "mamba_pipe_scan_fwd_bf16_hpc4_seq0" not in labels_opt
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

    liger_base = build_liger_ce_compile_specs(90, dtype=torch.bfloat16, hidden_size=2688, vocab_size=131072)
    liger_opt = build_liger_ce_compile_specs(
        90,
        dtype=torch.bfloat16,
        hidden_size=2688,
        vocab_size=131072,
        average_tokens_across_devices=True,
        cold_step1_opt=True,
    )
    assert len(liger_opt) < len(liger_base)
    assert all("_sum_" in s.label for s in liger_opt if s.label.startswith("liger_ce_"))

    cache_dir = tmp_path / "triton_cold_opt"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv(NEMOTRON_ASYNC_PRECOMPILE_ENV, "1")
    monkeypatch.setenv("HALO_NEMOTRON_FAST_PATH", "1")
    monkeypatch.setenv("HALO_ADAMW_BF16_MULTI_TENSOR", "1")
    reset_nemotron_async_precompile_state()
    try:
        queued = start_nemotron_async_precompile_from_config(
            _fake_nemotron_config(),
            sm=89,
            gpu_key="default",
            ep_size=1,
            max_length=1024,
            has_seq_idx=False,
            max_grad_norm=1.0,
            average_tokens_across_devices=True,
        )
        assert queued == 1
        stats = wait_nemotron_async_precompile()
        assert stats.triton_failed == 0
        assert stats.triton_submitted > 0
        assert stats.triton_completed == stats.triton_submitted
        assert not [t for t in threading.enumerate() if t.is_alive() and t.name.startswith("halo-")]
    finally:
        reset_nemotron_async_precompile_state()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
