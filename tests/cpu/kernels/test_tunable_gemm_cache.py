#!/usr/bin/env python
"""CPU tests for ``HALO_TUNABLE_GEMM_CACHE``: fixed ``HALO_DATA_ROOT/cuda_ops`` cache, sub-second header probe,
async build pool, atomic plan store, and pure-C++ 2D cuBLASLt compilation."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import torch

from halo.env import TUNABLE_GEMM_CACHE_ENV, tunable_gemm_cache_enabled
from halo.kernels import tunable_gemm as tg
from halo.kernels import tunable_gemm_cache as tgc


def test_switch_defaults_off():
    assert not tunable_gemm_cache_enabled()
    assert not tg.start_tunable_gemm_prebuild_async()
    assert not tg.wait_tunable_gemm_prebuild()


def test_cuda_ops_dir_uses_halo_data_root_and_keys_by_source_and_cuda(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_DATA_ROOT", str(tmp_path))
    inc_a = tmp_path / "inc_a"
    inc_b = tmp_path / "inc_b"
    inc_a.mkdir()
    inc_b.mkdir()
    (inc_a / "cublasLt.h").write_text("int cublasLtMatmul(void);\n", encoding="utf-8")
    (inc_a / "cublas_api.h").write_text(
        "#define CUBLAS_VER_MAJOR 13\n#define CUBLAS_VER_MINOR 0\n#define CUBLAS_VER_PATCH 0\n",
        encoding="utf-8",
    )
    (inc_b / "cublasLt.h").write_text("int cublasLtMatmul(void);\n", encoding="utf-8")
    (inc_b / "cublas_api.h").write_text(
        "#define CUBLAS_VER_MAJOR 13\n#define CUBLAS_VER_MINOR 2\n#define CUBLAS_VER_PATCH 1\n",
        encoding="utf-8",
    )

    d_a1 = tgc.resolve_cuda_ops_dir("demo", "src_v1", arch_tag="sm89", include_dirs=[str(inc_a)])
    d_a2 = tgc.resolve_cuda_ops_dir("demo", "src_v2", arch_tag="sm89", include_dirs=[str(inc_a)])
    d_b1 = tgc.resolve_cuda_ops_dir("demo", "src_v1", arch_tag="sm89", include_dirs=[str(inc_b)])

    assert d_a1.parent == tmp_path / "cuda_ops"
    assert d_a1 != d_a2, "different source content must map to distinct cache folders"
    assert d_a1 != d_b1, "different CUDA header versions must map to distinct cache folders"
    assert "lt13_0_0" in d_a1.name
    assert "lt13_2_1" in d_b1.name


def test_header_probe_fast_fail_on_missing_grouped_symbol(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_DATA_ROOT", str(tmp_path))
    tgc.reset_tunable_gemm_cache_state()

    # Simulated CUDA 13.0 header: mentions grouped symbol only in a comment, declares 2D APIs.
    fake_cu130 = tmp_path / "cu130_inc"
    fake_cu130.mkdir()
    (fake_cu130 / "cublas_api.h").write_text(
        "#define CUBLAS_VER_MAJOR 13\n#define CUBLAS_VER_MINOR 0\n#define CUBLAS_VER_PATCH 0\n",
        encoding="utf-8",
    )
    (fake_cu130 / "cublasLt.h").write_text(
        "// cublasLtGroupedMatrixLayoutInit is not in CUDA 13.0\n"
        "/* cublasLtGroupedMatrixLayoutInit */\n"
        "int cublasLtMatmul(void);\n"
        "int cublasLtMatrixLayoutInit(void);\n",
        encoding="utf-8",
    )

    probe_grp = tgc.probe_cuda_header_symbols(
        "cublasLt.h", ("cublasLtGroupedMatrixLayoutInit",), include_dirs=[str(fake_cu130)]
    )
    assert not probe_grp.ok
    assert probe_grp.missing_symbols == ("cublasLtGroupedMatrixLayoutInit",)
    assert probe_grp.header_version == "13_0_0"
    assert probe_grp.elapsed_s < 0.2

    probe_2d = tgc.probe_cuda_header_symbols(
        "cublasLt.h", ("cublasLtMatmul", "cublasLtMatrixLayoutInit"), include_dirs=[str(fake_cu130)]
    )
    assert probe_2d.ok

    # Grouped extension build must give up in well under 1 second without invoking nvcc/g++.
    t0 = time.perf_counter()
    mod, cache_dir, dt, warm = tgc.build_or_load_cached_torch_extension(
        "grouped_test",
        ["int f() { return 0; }"],
        required_header_symbols={"cublasLt.h": ("cublasLtGroupedMatrixLayoutInit",)},
        arch_tag="sm89",
        include_dirs=[str(fake_cu130)],
    )
    wall = time.perf_counter() - t0
    assert mod is None
    assert not warm
    assert dt < 0.5 and wall < 0.5
    assert cache_dir.parent == tmp_path / "cuda_ops"
    assert not list(cache_dir.glob("*.so")) if cache_dir.exists() else True

    # Missing cublasLt.h altogether must also fail in under a second for fast2d.
    empty_inc = tmp_path / "empty_inc"
    empty_inc.mkdir()
    mod2d, _, dt2d, warm2d = tgc.build_or_load_fast2d_c_ext(include_dirs=[str(empty_inc)])
    assert mod2d is None and not warm2d and dt2d < 0.5


def test_fast2d_source_has_no_torch_headers_or_grouped_symbol():
    src = tgc._FAST2D_CPP_SRC
    assert "<torch/" not in src
    assert "<ATen/" not in src
    assert "pybind11" not in src
    assert "cublasLtGroupedMatrixLayoutInit" not in src


def test_fast2d_cold_build_and_warm_load_in_halo_data_root_cuda_ops(monkeypatch, tmp_path):
    probe = tgc.probe_cuda_header_symbols("cublasLt.h", ("cublasLtMatmul", "cublasLtMatrixLayoutInit"))
    if not probe.ok:
        pytest.skip("CUDA cublasLt.h not installed in this environment")

    monkeypatch.setenv("HALO_DATA_ROOT", str(tmp_path))
    tgc.reset_tunable_gemm_cache_state()

    mod_cold, dir_cold, dt_cold, warm_cold = tgc.build_or_load_fast2d_c_ext()
    assert mod_cold is not None
    assert not warm_cold
    assert dir_cold.parent == tmp_path / "cuda_ops"
    assert dt_cold < 10.0, f"expected fast pure-C++ compile, took {dt_cold:.3f}s"

    expected_fns = {
        "warm_device",
        "cublaslt_version",
        "dispatch_2d",
        "tune_2d",
        "export_2d_plans",
        "import_2d_plans",
        "has_dirty_2d_plans",
        "mark_2d_plans_clean",
        "cache_stats",
        "cache_entries_2d",
        "clear_caches",
    }
    assert expected_fns <= set(dir(mod_cold))
    assert int(mod_cold.cublaslt_version()) > 0
    assert mod_cold.cache_stats() == (0, 0, 0)
    assert not mod_cold.has_dirty_2d_plans()

    mod_warm, dir_warm, dt_warm, warm_hit = tgc.build_or_load_fast2d_c_ext()
    assert mod_warm is not None
    assert warm_hit
    assert dir_warm == dir_cold
    assert dt_warm < 0.2, f"warm .so load should be milliseconds, took {dt_warm:.3f}s"

    # Also verify real image cublasLt.h grouped probe status is sub-second.
    grp_probe = tgc.probe_cuda_header_symbols("cublasLt.h", ("cublasLtGroupedMatrixLayoutInit",))
    assert grp_probe.elapsed_s < 0.2


def test_build_pool_async_overlap_and_zero_lingering_threads(monkeypatch, tmp_path):
    pool = tgc.TunableBuildPool()
    gate = threading.Event()
    calls = 0

    def _job():
        nonlocal calls
        calls += 1
        gate.wait(timeout=2.0)
        return ("built_mod", 0.01, False)

    assert pool.start_async("unit_demo", _job)
    assert not pool.start_async("unit_demo", _job), "duplicate start must be ignored"
    assert pool.has_pending("unit_demo")
    gate.set()
    res, _wait_s, build_s, warm = pool.wait("unit_demo")
    assert res == "built_mod" and build_s == 0.01 and not warm
    assert calls == 1
    assert not pool.has_pending("unit_demo")

    # Second get_or_build hits memory cache without rerunning job.
    res2, wait2, _, _ = pool.get_or_build("unit_demo", _job)
    assert res2 == "built_mod" and wait2 == 0.0 and calls == 1

    lingering = [t.name for t in threading.enumerate() if t.name.startswith("halo-tuner-unit_demo") and t.is_alive()]
    assert not lingering
    pool.reset()

    # Exercise async fast2d prebuild lifecycle against a fresh HALO_DATA_ROOT when cublasLt.h is available.
    if tgc.probe_cuda_header_symbols("cublasLt.h", ("cublasLtMatmul",)).ok:
        monkeypatch.setenv("HALO_DATA_ROOT", str(tmp_path))
        monkeypatch.setenv(TUNABLE_GEMM_CACHE_ENV, "1")
        tgc.reset_tunable_gemm_cache_state()
        assert tgc.start_fast2d_prebuild_async()
        backend, _ws, _bs, _wh = tgc.load_cached_fast2d_backend()
        assert backend is not None
        assert backend.cache_dir.parent == tmp_path / "cuda_ops"
        tgc.reset_tunable_gemm_cache_state()
        lingering_fast = [t.name for t in threading.enumerate() if t.name.startswith("halo-tuner-") and t.is_alive()]
        assert not lingering_fast


def test_plan_store_atomic_binary_and_json_merge(tmp_path):
    store = tgc.TunablePlanStore(tmp_path / "cuda_ops" / "demo")
    assert store.load_bytes("plans_2d") == b""
    assert store.load_json("plans_grouped") == {}

    assert store.save_bytes("plans_2d", lambda prev: prev + b"A")
    assert store.save_bytes("plans_2d", lambda prev: prev + b"B")
    assert store.load_bytes("plans_2d") == b"AB"

    assert store.save_json_merge("plans_grouped", {"k1": {"mode": 1, "ms": 0.42}})
    assert store.save_json_merge("plans_grouped", {"k2": {"mode": 2, "ms": 0.31}})
    assert store.load_json("plans_grouped") == {
        "k1": {"mode": 1, "ms": 0.42},
        "k2": {"mode": 2, "ms": 0.31},
    }
    assert not list(Path(store.cache_dir).glob("*.tmp"))

    # Corrupted JSON file must not raise.
    store.plan_path("broken", suffix=".json").write_text("{not-json", encoding="utf-8")
    assert store.load_json("broken") == {}


def test_summary_stats_zero_spike_matches_fp32_exact():
    torch.manual_seed(17)
    for dtype in (torch.bfloat16, torch.float32):
        x = torch.randn(64, 128, dtype=dtype)
        got_s, got_sq = tgc._summary_stats_zero_spike(x)
        xf = x.float()
        ref_s = float(xf.sum().item())
        ref_sq = float(xf.square().sum().item())
        assert got_s == pytest.approx(ref_s, rel=1e-4, abs=1e-4)
        assert got_sq == pytest.approx(ref_sq, rel=1e-4, abs=1e-4)

    # Force chunked path by temporarily lowering chunk threshold.
    old_chunk = tgc._SUMMARY_CHUNK_ELEMS
    try:
        tgc._SUMMARY_CHUNK_ELEMS = 512
        x = torch.randn(32, 64, dtype=torch.bfloat16)
        got_s, got_sq = tgc._summary_stats_zero_spike(x)
        xf = x.float()
        assert got_s == pytest.approx(float(xf.sum().item()), rel=1e-4, abs=1e-4)
        assert got_sq == pytest.approx(float(xf.square().sum().item()), rel=1e-4, abs=1e-4)
    finally:
        tgc._SUMMARY_CHUNK_ELEMS = old_chunk


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
