"""CPU tests for ``HALO_QWEN3_ASYNC_PRECOMPILE`` (default-off invariance, lean 4-TU CUDA source generation,
exact Triton spec pruning across architectures/switches, offline ASTSource compile, and clean thread drain)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config

import halo.entrypoints.qwen3_precompile as ep_mod
import halo.kernels.tunable_gemm as tg_mod
from halo.entrypoints.qwen3_precompile import (
    _emit_adamw_bf16_specs,
    _emit_liger_flce_specs,
    build_qwen3_triton_config_from_checkpoint,
    reset_qwen3_async_precompile_state,
    start_qwen3_async_precompile_from_config,
    wait_qwen3_async_precompile,
)
from halo.env import (
    QWEN3_ASYNC_PRECOMPILE_ENV,
    TRAINER_HOST_FAST_ENV,
    TUNABLE_GEMM_CACHE_ENV,
    env_pinned,
    qwen3_async_precompile_enabled,
)
from halo.kernels.qwen3_precompile import (
    Qwen3TritonConfig,
    are_exact_chunked_ce_specs_cached,
    build_qwen3_triton_compile_specs,
    build_spec_emitter,
    is_triton_spec_cached,
    precompile_exact_chunked_ce_specs_now,
    reset_qwen3_triton_precompile_state,
    start_qwen3_triton_precompile_async,
    wait_qwen3_triton_precompile,
)
from halo.kernels.tunable_gemm import get_tunable_gemm_sources
from halo.kernels.tunable_gemm_build import (
    build_tunable_gemm_multi_tu_sources,
    compute_tunable_gemm_build_tag,
    resolve_tunable_gemm_cache_dir,
)


def _qwen3_4b_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=151936,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        tie_word_embeddings=True,
        pad_token_id=151643,
    )


def test_switch_defaults_off_and_noop():
    with env_pinned(QWEN3_ASYNC_PRECOMPILE_ENV, "0"):
        assert not qwen3_async_precompile_enabled()
        assert not start_qwen3_async_precompile_from_config(_qwen3_4b_config(), dtype=torch.bfloat16)


def test_tunable_gemm_multi_tu_source_generation():
    cpp_src, cuda_src = get_tunable_gemm_sources()
    files = build_tunable_gemm_multi_tu_sources(cpp_src, cuda_src)
    assert set(files) == {
        "tunable_gemm_common.h",
        "tunable_gemm_api.h",
        "cu_grouped_meta.cu",
        "host_tunable_2d.cpp",
        "host_tunable_grouped.cpp",
        "bindings.cpp",
    }
    for name, src in files.items():
        assert "#include <torch/extension.h>" not in src, f"{name} must not pull monolithic torch/extension.h"
        assert "#include <ATen/ATen.h>" not in src, f"{name} must not pull monolithic ATen/ATen.h"

    assert "summary_stats_reduce_kernel" in files["cu_grouped_meta.cu"]
    assert "launch_summary_stats" in files["cu_grouped_meta.cu"]
    assert "get_algo_cap_infos" in files["host_tunable_2d.cpp"]
    assert "get_timing_events" in files["host_tunable_2d.cpp"]
    assert "export_2d_plans_bytes" in files["host_tunable_2d.cpp"]
    assert "import_2d_plans_bytes" in files["host_tunable_2d.cpp"]
    for symbol in (
        "warm_device",
        "run_gemm_2d",
        "run_gemm_2d_into",
        "tune_grouped_cublaslt",
        "tune_grouped_cublaslt_slice",
        "run_grouped_cublaslt",
        "run_grouped_cublaslt_into",
        "cache_stats",
        "cache_entries_2d",
        "clear_caches",
        "export_2d_plans_bytes",
        "import_2d_plans_bytes",
    ):
        assert f'm.def("{symbol}"' in files["bindings.cpp"]


def test_tunable_gemm_cache_dir_honors_torch_extensions_dir(tmp_path):
    cpp_src, cuda_src = get_tunable_gemm_sources()
    tag = compute_tunable_gemm_build_tag(cpp_src, cuda_src, "sm89")
    with env_pinned("TORCH_EXTENSIONS_DIR", str(tmp_path)):
        resolved = resolve_tunable_gemm_cache_dir(tag)
        assert resolved == str(tmp_path / tag)


def _constexpr_val(spec, name: str):
    if name in spec.constexprs:
        return spec.constexprs[name]
    idx = [p.name for p in spec.jit_fn.params].index(name)
    return spec.constexprs[(idx,)]


@pytest.mark.parametrize(
    ("sm", "sm_count", "expected_ce_bs", "expected_sw_bm"),
    [(89, 128, 4096, 16384), (90, 132, 4096, 16384), (100, 148, 16384, 1024)],
)
def test_qwen3_bf16_specs_and_arch_geometry(sm, sm_count, expected_ce_bs, expected_sw_bm):
    cfg = Qwen3TritonConfig(
        sm=sm,
        sm_count=sm_count,
        dtype=torch.bfloat16,
        hidden_size=2560,
        intermediate_size=9728,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
        tie_word_embeddings=True,
        pad_token_id=151643,
        fast_path=True,
        exact_chunked_head_loss=True,
        adaptive_causal=True,
    )
    specs = build_qwen3_triton_compile_specs(cfg)
    labels = {s.label for s in specs}
    # 12 qwen3_block specs (incl. Tier-0 CUDA Graph WRITE_NORMED=0 & WRITE_ACT=0) + 4 exact_chunked_ce specs.
    assert len(specs) == 16
    assert "add_rmsnorm_bwd:dres=1_wn=1" in labels
    assert "add_rmsnorm_bwd:dres=1_wn=0" in labels
    assert "packed_swiglu_bwd:wa=1" in labels
    assert "packed_swiglu_bwd:wa=0" in labels
    assert "ce_inplace" in labels
    assert "sorted_embed_grad_add:pad=1" in labels
    # Dead variants must be pruned.
    assert not any(lbl.startswith("qk_norm_rope_") for lbl in labels)
    assert not any("mx" in lbl or "sm90" in lbl for lbl in labels)

    ce_spec = next(s for s in specs if s.label == "ce_inplace")
    assert _constexpr_val(ce_spec, "BLOCK_SIZE") == expected_ce_bs
    sw_spec = next(s for s in specs if s.label == "packed_swiglu_fwd")
    assert _constexpr_val(sw_spec, "BLOCK_M") == expected_sw_bm


def test_qwen3_fallback_specs_from_checkpoint():
    ckpt = _qwen3_4b_config()
    with (
        env_pinned("HALO_QWEN3_FAST_PATH", "0"),
        env_pinned("HALO_ADAPTIVE_CAUSAL_ATTENTION", "1"),
        env_pinned("HALO_EXACT_CHUNKED_HEAD_LOSS", "0"),
    ):
        cfg_fb = build_qwen3_triton_config_from_checkpoint(ckpt, sm=89, sm_count=128, dtype=torch.bfloat16)
        assert cfg_fb is not None
        specs_fb = build_qwen3_triton_compile_specs(cfg_fb)
        assert {s.label for s in specs_fb} == {"qk_norm_rope_fwd", "qk_norm_rope_bwd"}


def test_adamw_bf16_and_liger_extra_specs_emit_cleanly():
    for sm in (89, 100):
        emit, specs = build_spec_emitter(sm)
        _emit_adamw_bf16_specs(emit, sm=sm, use_multi_tensor=True)
        _emit_adamw_bf16_specs(emit, sm=sm, use_multi_tensor=False)
        _emit_liger_flce_specs(emit, dtype=torch.bfloat16, vocab_size=151936, hidden_size=2560)
        assert len(specs) >= 9


def test_offline_triton_compile_and_warm_cache_hit(tmp_path):
    reset_qwen3_async_precompile_state()
    with env_pinned("TRITON_CACHE_DIR", str(tmp_path)):
        cfg = Qwen3TritonConfig(
            sm=89,
            sm_count=128,
            dtype=torch.bfloat16,
            hidden_size=2560,
            intermediate_size=9728,
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            vocab_size=151936,
            tie_word_embeddings=True,
            pad_token_id=151643,
            fast_path=True,
            exact_chunked_head_loss=True,
        )
        specs = build_qwen3_triton_compile_specs(cfg)
        assert not are_exact_chunked_ce_specs_cached(
            sm=89, dtype=torch.bfloat16, vocab_size=151936, hidden_size=2560, tied=True, padding_idx=151643
        )
        assert start_qwen3_triton_precompile_async(specs, max_workers=4)
        stats_cold = wait_qwen3_triton_precompile()
        assert stats_cold.failed == 0
        assert stats_cold.completed == stats_cold.submitted == len(specs)
        assert stats_cold.skipped_cached == 0
        assert all(is_triton_spec_cached(s, str(tmp_path)) for s in specs)
        assert are_exact_chunked_ce_specs_cached(
            sm=89, dtype=torch.bfloat16, vocab_size=151936, hidden_size=2560, tied=True, padding_idx=151643
        )
        # Zero lingering worker threads after drain.
        lingering = [t.name for t in threading.enumerate() if t.name.startswith("halo-qwen3-triton-")]
        assert lingering == []

        # Second run hits disk cache with 0 recompiles.
        assert start_qwen3_triton_precompile_async(specs, max_workers=4)
        stats_warm = wait_qwen3_triton_precompile()
        assert stats_warm.failed == 0
        assert stats_warm.completed == 0
        assert stats_warm.skipped_cached == len(specs)

        # Helper compiles missing specs cleanly for a fresh cache.
        fresh = tmp_path / "fresh"
        fresh.mkdir()
        with env_pinned("TRITON_CACHE_DIR", str(fresh)):
            assert precompile_exact_chunked_ce_specs_now(
                sm=100, dtype=torch.bfloat16, vocab_size=151936, hidden_size=2560, tied=True, padding_idx=151643
            )
            assert are_exact_chunked_ce_specs_cached(
                sm=100, dtype=torch.bfloat16, vocab_size=151936, hidden_size=2560, tied=True, padding_idx=151643
            )
    reset_qwen3_triton_precompile_state()


def test_deferred_clip_activates_multi_tensor_adamw_precompile_specs(monkeypatch):
    captured: list[list[str]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(major=8, minor=9, multi_processor_count=128),
    )
    monkeypatch.setattr(
        ep_mod,
        "start_qwen3_triton_precompile_async",
        lambda specs, **_kw: captured.append([s.label for s in specs]) or True,
    )

    ckpt = _qwen3_4b_config()
    with (
        env_pinned(QWEN3_ASYNC_PRECOMPILE_ENV, "1"),
        env_pinned("HALO_TUNABLE_GEMM", "0"),
        env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "0"),
        env_pinned(TRAINER_HOST_FAST_ENV, "deferred_clip"),
    ):
        assert start_qwen3_async_precompile_from_config(ckpt, dtype=torch.bfloat16, use_adamw_bf16=True)

    with (
        env_pinned(QWEN3_ASYNC_PRECOMPILE_ENV, "1"),
        env_pinned("HALO_TUNABLE_GEMM", "0"),
        env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "0"),
        env_pinned(TRAINER_HOST_FAST_ENV, "0"),
    ):
        assert start_qwen3_async_precompile_from_config(ckpt, dtype=torch.bfloat16, use_adamw_bf16=True)

    assert len(captured) == 2
    assert "adamw_mt_norm_sq" in captured[0]
    assert "adamw_mt_sr:gs=1_sk=0" in captured[0]
    assert "adamw_mt_norm_sq" not in captured[1]
    assert "adamw_sr:gs=1_sk=0" in captured[1]


def test_tunable_gemm_cache_takes_precedence_over_multi_tu_build(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(major=8, minor=9, multi_processor_count=128),
    )
    monkeypatch.setattr(tg_mod, "_tunable_gemm_enabled", True)
    monkeypatch.setattr(ep_mod, "start_tunable_gemm_prebuild_async", lambda: events.append("cache_start") or True)
    monkeypatch.setattr(ep_mod, "wait_tunable_gemm_prebuild", lambda: events.append("cache_wait") or True)
    monkeypatch.setattr(
        ep_mod, "start_tunable_gemm_build_async", lambda *_a, **_kw: events.append("mtu_start") or True
    )
    monkeypatch.setattr(
        ep_mod,
        "wait_tunable_gemm_build",
        lambda *_a, **_kw: (events.append("mtu_wait"), (None, 0.0, 0.0, False))[1],
    )
    monkeypatch.setattr(ep_mod, "has_warm_tunable_gemm_so", lambda *_a, **_kw: False)
    monkeypatch.setattr(ep_mod, "start_qwen3_triton_precompile_async", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        ep_mod,
        "wait_qwen3_triton_precompile",
        lambda: SimpleNamespace(submitted=0, completed=0, skipped_cached=0, failed=0, wall_wait_s=0.0),
    )

    ckpt = _qwen3_4b_config()
    with (
        env_pinned(QWEN3_ASYNC_PRECOMPILE_ENV, "1"),
        env_pinned("HALO_TUNABLE_GEMM", "1"),
        env_pinned(TUNABLE_GEMM_CACHE_ENV, "1"),
    ):
        assert start_qwen3_async_precompile_from_config(ckpt, dtype=torch.bfloat16)
        wait_qwen3_async_precompile()
    assert events == ["cache_start", "cache_wait"]

    events.clear()
    with (
        env_pinned(QWEN3_ASYNC_PRECOMPILE_ENV, "1"),
        env_pinned("HALO_TUNABLE_GEMM", "1"),
        env_pinned(TUNABLE_GEMM_CACHE_ENV, "0"),
    ):
        assert start_qwen3_async_precompile_from_config(ckpt, dtype=torch.bfloat16)
        wait_qwen3_async_precompile()
    assert events == ["mtu_start", "mtu_wait"]

    # _load_extension prefers cached fast2d backend when both switches are active.
    class _FakeBackend:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def warm_device(self, _dev: int) -> None:
            pass

    fast2d_sentinel = _FakeBackend("fast2d")
    mtu_sentinel = _FakeBackend("mtu")
    monkeypatch.setattr(
        tg_mod,
        "load_cached_fast2d_backend",
        lambda **_kw: (fast2d_sentinel, 0.0, 0.0, True),
    )
    monkeypatch.setattr(tg_mod, "load_tunable_gemm_extension_parallel", lambda *_a, **_kw: mtu_sentinel)
    monkeypatch.setattr(tg_mod, "_ext_module", None)
    monkeypatch.setattr(tg_mod, "_ext_load_attempted", False)
    with env_pinned(QWEN3_ASYNC_PRECOMPILE_ENV, "1"), env_pinned(TUNABLE_GEMM_CACHE_ENV, "1"):
        assert tg_mod._load_extension() is fast2d_sentinel

    monkeypatch.setattr(tg_mod, "_ext_module", None)
    monkeypatch.setattr(tg_mod, "_ext_load_attempted", False)
    with env_pinned(QWEN3_ASYNC_PRECOMPILE_ENV, "1"), env_pinned(TUNABLE_GEMM_CACHE_ENV, "0"):
        assert tg_mod._load_extension() is mtu_sentinel


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
