"""CPU unit tests for Gemma 4 SMPO background Triton precompilation (``HALO_GEMMA4_ASYNC_PRECOMPILE`` and
``HALO_GEMMA4_COLD_STEP1_FAST``)."""

from __future__ import annotations

import hashlib
import os
import threading
from types import SimpleNamespace

import pytest
import torch
from triton.runtime.cache import get_cache_manager

from halo.entrypoints import gemma4_precompile as gp_entry
from halo.env import (
    GEMMA4_ASYNC_PRECOMPILE_ENV,
    GEMMA4_COLD_STEP1_FAST_ENV,
    SMPO_STEP_FAST_ENV,
    env_pinned,
    gemma4_async_precompile_enabled,
    gemma4_cold_step1_fast_enabled,
)
from halo.kernels import gemma4_precompile
from halo.kernels.gemma4_precompile import (
    KernelCompileSpec,
    build_ep_moe_compile_specs,
    is_triton_spec_disk_cached,
    reset_gemma4_precompile_state,
    submit_extra_gemma4_compile_specs,
    wait_gemma4_precompile,
)
from halo.models.attention.sdpa_flex_sliding import (
    SDPA_FLEX_SLIDING,
    set_skip_flex_sliding_warmup,
    warm_flex_sliding_kernels,
)
from halo.optimizers.adamw_bf16 import build_adamw_bf16_compile_specs


def test_default_cold_switches_are_off(monkeypatch):
    monkeypatch.delenv(GEMMA4_ASYNC_PRECOMPILE_ENV, raising=False)
    monkeypatch.delenv(GEMMA4_COLD_STEP1_FAST_ENV, raising=False)
    assert not gemma4_async_precompile_enabled()
    assert not gemma4_cold_step1_fast_enabled()
    cfg = SimpleNamespace(model_type="gemma4")
    assert gp_entry.start_gemma4_async_precompile_from_config(cfg, sm=90) == (False, 0)


def test_adamw_bf16_and_ep_moe_compile_specs_unique():
    adamw_specs_sm90 = build_adamw_bf16_compile_specs(90, ep_size=8)
    labels_sm90 = {s.label for s in adamw_specs_sm90}
    assert len(adamw_specs_sm90) == 8
    assert len(adamw_specs_sm90) == len({s.cache_key for s in adamw_specs_sm90})
    assert "adamw_bf16_step_t1_d0_sk1" in labels_sm90
    assert "adamw_bf16_step_t1_d1_sk0_nogs" in labels_sm90

    moe_specs = build_ep_moe_compile_specs(
        90,
        dtype=torch.bfloat16,
        hidden_size=2816,
        moe_intermediate_size=704,
        num_local_experts=16,
        top_k=8,
    )
    assert len(moe_specs) >= 8
    assert len(moe_specs) == len({s.cache_key for s in moe_specs})
    moe_labels = {s.label for s in moe_specs}
    assert "moe_sort_hist_e16_k8" in moe_labels
    assert "moe_permute_gather_h2816_k8_now" in moe_labels
    assert "fused_glu_gelu_tanh_fwd_w704" in moe_labels
    assert "fused_glu_gelu_tanh_bwd_w704" in moe_labels


def test_build_gemma4_triton_specs_from_config_smpo_ep8_and_ljf():
    text_cfg = SimpleNamespace(
        model_type="gemma4_text",
        hidden_size=2816,
        enable_moe_block=True,
        num_experts=128,
        top_k_experts=8,
        moe_intermediate_size=704,
    )
    cfg = SimpleNamespace(model_type="gemma4", get_text_config=lambda: text_cfg)
    with env_pinned(GEMMA4_COLD_STEP1_FAST_ENV, "1"):
        specs = gp_entry.build_gemma4_triton_specs_from_config(
            cfg,
            sm=90,
            dtype=torch.bfloat16,
            ep_size=8,
            use_liger_kernel=False,
            use_adamw_bf16=True,
            include_ep_moe_specs=True,
        )
    assert len(specs) == 18
    assert len(specs) == len({s.cache_key for s in specs})
    # LJF places AdamWBF16 specs ahead of fused_glu, moe_permute, and moe_sort.
    assert specs[0].label.startswith("adamw_bf16_step_")
    assert specs[-1].label.startswith("moe_sort_")

    with env_pinned(GEMMA4_COLD_STEP1_FAST_ENV, "1"), env_pinned(SMPO_STEP_FAST_ENV, "1"):
        mt_dp1 = build_adamw_bf16_compile_specs(90, ep_size=1)
        mt_ep8 = build_adamw_bf16_compile_specs(90, ep_size=8)
        mt_specs = gp_entry.build_gemma4_triton_specs_from_config(
            cfg,
            sm=90,
            dtype=torch.bfloat16,
            ep_size=8,
            use_liger_kernel=False,
            use_adamw_bf16=True,
            include_ep_moe_specs=True,
        )
    assert len(mt_dp1) == 6
    assert len(mt_ep8) == 12
    assert len(mt_specs) == 22
    assert len(mt_specs) == len({s.cache_key for s in mt_specs})
    assert mt_specs[0].label.startswith("adamw_bf16_mt_")
    assert mt_specs[-1].label.startswith("moe_sort_")


def test_triton_sharding_dedup_and_zero_lingering_threads(monkeypatch, tmp_path):
    reset_gemma4_precompile_state()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    compiled: list[str] = []
    lock = threading.Lock()

    def _fake_compile(spec: KernelCompileSpec) -> None:
        with lock:
            compiled.append(spec.label)

    monkeypatch.setattr(gemma4_precompile, "compile_spec_offline", _fake_compile)
    specs = [
        KernelCompileSpec(
            label=f"k{i}",
            jit_fn=None,
            signature={},
            constexprs={},
            attrs={},
            options_dict={},
            cache_key=f"key_{i}",
            sm=89,
        )
        for i in range(6)
    ]
    n0 = submit_extra_gemma4_compile_specs(specs, shard_rank=0, shard_world=2, max_workers=2)
    stats = wait_gemma4_precompile()
    assert n0 == 3
    assert stats.triton_submitted == 3
    assert stats.triton_completed == 3
    assert stats.triton_failed == 0
    assert stats.sharded is True
    assert set(compiled) == {"k0", "k2", "k4"}
    assert not any(t.name.startswith("halo-gemma4-") and t.is_alive() for t in threading.enumerate())

    # Duplicate submission of the same keys in the same cache dir submits 0 new work.
    assert submit_extra_gemma4_compile_specs(specs, shard_rank=0, shard_world=2, max_workers=2) == 0
    reset_gemma4_precompile_state()


def test_flex_sliding_warmup_skip_gated_by_switch(monkeypatch):
    called = [0]

    def _fake_flex_calls(_model):
        called[0] += 1
        return set()

    monkeypatch.setattr("halo.models.attention.sdpa_flex_sliding.flex_attention_calls", _fake_flex_calls)
    dummy_model = SimpleNamespace(config=SimpleNamespace(_attn_implementation=SDPA_FLEX_SLIDING))
    try:
        set_skip_flex_sliding_warmup(True)
        with env_pinned(GEMMA4_ASYNC_PRECOMPILE_ENV, "0"):
            warm_flex_sliding_kernels(dummy_model, dtype=torch.bfloat16)
        assert called[0] == 1

        with env_pinned(GEMMA4_ASYNC_PRECOMPILE_ENV, "1"):
            warm_flex_sliding_kernels(dummy_model, dtype=torch.bfloat16)
        assert called[0] == 1  # skipped when switch is ON
    finally:
        set_skip_flex_sliding_warmup(False)


def test_partial_triton_cubin_without_group_manifest_is_not_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    gemma4_precompile._sync_triton_cache_knob()
    specs = build_adamw_bf16_compile_specs(90, ep_size=8)
    spec = specs[0]
    digest = hashlib.sha256(spec.cache_key.encode("utf-8")).hexdigest()
    mgr = get_cache_manager(digest)
    os.makedirs(mgr.cache_dir, exist_ok=True)
    # Half-written 0-byte .cubin with no __grp__<fn>.json manifest must NOT be treated as cached.
    with open(os.path.join(mgr.cache_dir, "_adam_bf16_sr_kernel.cubin"), "wb") as fh:
        fh.write(b"")
    assert is_triton_spec_disk_cached(spec) is False
    assert gemma4_precompile._disk_cache_has_key(str(tmp_path), spec.cache_key, spec.jit_fn) is False


def test_triton_shard_assignment_across_local_ranks():
    all_shards = [
        gp_entry._resolve_triton_shard_assignment(local_rank=r, local_world_size=8, triton_shared=True)
        for r in range(8)
    ]
    assert all_shards == [(r, 8) for r in range(8)]
    assert gp_entry._resolve_triton_shard_assignment(local_rank=3, local_world_size=8, triton_shared=False) == (0, 1)


def test_early_precompile_defers_post_wait_hooks_and_wait_runs_them():
    reset_gemma4_precompile_state()
    ran: list[str] = []
    gemma4_precompile.set_early_precompile_active(True)
    assert gemma4_precompile.is_early_precompile_active() is True
    gemma4_precompile.register_post_wait_hook(lambda: ran.append("warm"))
    assert ran == []
    stats = gp_entry.wait_gemma4_async_precompile()
    assert ran == ["warm"]
    assert gemma4_precompile.is_early_precompile_active() is False
    assert stats.triton_failed == 0
    reset_gemma4_precompile_state()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
