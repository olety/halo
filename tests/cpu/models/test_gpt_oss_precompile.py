"""CPU tests for opt-in GptOss parallel multi-TU CUDA build and background Triton precompilation
behind ``HALO_GPTOSS_ASYNC_PRECOMPILE``."""

from __future__ import annotations

import importlib.util
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from halo.entrypoints import data_setup
from halo.entrypoints.gpt_oss_precompile import (
    GptOssTritonConfig,
    build_gptoss_triton_compile_specs,
    compile_triton_spec_offline,
    reset_gptoss_async_precompile_state,
    start_gptoss_async_precompile_from_config,
    start_gptoss_triton_precompile,
    wait_gptoss_async_precompile,
)
from halo.env import gptoss_async_precompile_enabled, gptoss_lean_build_enabled
from halo.kernels.gpt_oss_block import get_gptoss_cuda_sources
from halo.kernels.gpt_oss_cuda_build import (
    _BUILD_SCHEMA_VERSION,
    _KERNEL_TU_GROUPS,
    _SHARED_HOST_INLINE_HELPERS,
    _can_split_bindings,
    _compute_build_tag,
    _extract_global_kernels,
    _extract_inline_function,
    _rewrite_cuda_launches,
    _split_bindings,
    generate_gptoss_multi_tu_sources,
)


def test_async_precompile_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("HALO_GPTOSS_ASYNC_PRECOMPILE", raising=False)
    assert gptoss_async_precompile_enabled() is False
    monkeypatch.setenv("HALO_GPTOSS_ASYNC_PRECOMPILE", "1")
    assert gptoss_async_precompile_enabled() is True


def test_lean_build_is_opt_in_and_isolates_only_host_headers(monkeypatch):
    monkeypatch.delenv("HALO_GPTOSS_LEAN_BUILD", raising=False)
    assert not gptoss_lean_build_enabled()
    sources = get_gptoss_cuda_sources()
    default = generate_gptoss_multi_tu_sources(sources)
    monkeypatch.setenv("HALO_GPTOSS_LEAN_BUILD", "1")
    assert gptoss_lean_build_enabled()
    lean = generate_gptoss_multi_tu_sources(sources, lean=True)
    assert lean.keys() == default.keys()
    assert {name for name in lean if lean[name] != default[name]} == {"gptoss_host_api.h"}
    assert "<ATen/ATen.h>" in default["gptoss_host_api.h"]
    assert "<ATen/ATen.h>" not in lean["gptoss_host_api.h"]
    assert _compute_build_tag(sources, "sm90", lean=True) != _compute_build_tag(sources, "sm90")


def test_split_bindings_keep_one_module_and_all_registrations_in_order():
    sources = get_gptoss_cuda_sources()
    files = generate_gptoss_multi_tu_sources(sources, lean=True)
    original = files["bindings.cpp"]
    _split_bindings(files)
    parts = [files[name] for name in ("bindings.cpp", "bindings_attn.cpp", "bindings_moe.cpp")]
    joined = "".join(parts)
    assert joined.count("PYBIND11_MODULE(") == 1
    registrations = re.compile(r"m\.def\(.*?;", re.DOTALL)
    assert registrations.findall(joined) == registrations.findall(original)
    assert _compute_build_tag(sources, "sm90", lean=True, split=True) != _compute_build_tag(sources, "sm90", lean=True)


def test_split_bindings_respects_cpu_quota_and_max_jobs(monkeypatch):
    cpus = 11
    monkeypatch.setattr("halo.kernels.gpt_oss_cuda_build.available_cpu_count", lambda: cpus)
    monkeypatch.delenv("MAX_JOBS", raising=False)
    assert _can_split_bindings()
    monkeypatch.setenv("MAX_JOBS", "10")
    assert not _can_split_bindings()
    monkeypatch.setenv("MAX_JOBS", "11")
    assert _can_split_bindings()
    cpus = 10
    assert not _can_split_bindings()


def test_multi_tu_source_generation_covers_all_kernels_without_pytorch_headers_in_cu():
    sources = get_gptoss_cuda_sources()
    files = generate_gptoss_multi_tu_sources(sources)

    cu_files = {k: v for k, v in files.items() if k.endswith(".cu")}
    cpp_files = {k: v for k, v in files.items() if k.endswith(".cpp")}
    assert len(cu_files) == len(_KERNEL_TU_GROUPS)
    assert set(cpp_files) == {
        "bindings.cpp",
        "host_attn_router.cpp",
        "host_moe_mem.cpp",
        "host_moe_std.cpp",
        "host_tunable_gemm.cpp",
    }

    # Pure-CUDA .cu files and their common header must pull in no PyTorch, ATen, or <algorithm> headers.
    for header_or_cu in ("gptoss_device_common.cuh", "gptoss_launchers.h", *cu_files):
        text = files[header_or_cu]
        assert "torch/extension.h" not in text, header_or_cu
        assert "ATen/" not in text, header_or_cu
        assert "<algorithm>" not in text, header_or_cu

    # bindings.cpp must use minimal torch/csrc/utils/pybind.h rather than torch/extension.h.
    assert "torch/csrc/utils/pybind.h" in files["bindings.cpp"]
    assert "torch/extension.h" not in files["bindings.cpp"]

    # Every __global__ kernel across all 4 source blocks is accounted for in _KERNEL_TU_GROUPS.
    extracted = []
    for key in ("body", "tunable_gemm", "step_fast", "aux_loss_v2"):
        ks, _ = _extract_global_kernels(sources[key])
        extracted.extend(k.name for k in ks)
    grouped = {k for _, names in _KERNEL_TU_GROUPS for k in names}
    assert set(extracted) == grouped

    # No raw <<<...>>> kernel launch syntax may remain in any host .cpp file.
    for name, text in cpp_files.items():
        assert "<<<" not in text, f"Unrewritten CUDA launch left in {name}"


def test_rewrite_cuda_launches_handles_commas_and_templates():
    sample = (
        "foo_kernel<float, true><<<dim3((M + 31) / 32, E), dim3(32, 8), 0, stream>>>(a, b);\n"
        "bar_kernel<<<(n + 255) / 256, 256, smem, stream>>>(x);\n"
    )
    out = _rewrite_cuda_launches(sample, {"foo_kernel", "bar_kernel"})
    assert "<<<" not in out
    assert "launch_foo_kernel<float, true>(halo_gptoss_as_dim3(dim3((M + 31) / 32, E)), " in out
    assert "launch_bar_kernel(halo_gptoss_as_dim3((n + 255) / 256), halo_gptoss_as_dim3(256), " in out


def test_triton_compile_specs_dedup_and_compile_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    reset_gptoss_async_precompile_state()
    try:
        cfg = GptOssTritonConfig(
            sm=89,
            dtype=torch.bfloat16,
            hidden_size=512,
            vocab_size=201088,
            use_liger_kernel=True,
            use_adamw_bf16=True,
            use_multi_tensor_adamw=True,
            use_fused_clip=True,
            ep_size=8,
        )
        specs = build_gptoss_triton_compile_specs(cfg)
        assert len(specs) >= 10
        assert len({s.cache_key for s in specs}) == len(specs)
        assert any(s.label.startswith("liger_ce_") for s in specs)
        assert any(s.label.startswith("adamw_norm_sq_") for s in specs)
        assert any(s.label.startswith("adamw_prescaled_") for s in specs)
        assert any(s.label.startswith("adamw_sr_") for s in specs)

        # Compile one Liger spec and one AdamWBF16 spec completely offline (CPU-only, no CUDA context).
        liger_spec = next(s for s in specs if s.label.startswith("liger_ce_sum_acc1"))
        adam_spec = next(s for s in specs if s.label.startswith("adamw_norm_sq_"))
        compile_triton_spec_offline(liger_spec)
        compile_triton_spec_offline(adam_spec)
        assert len(list(tmp_path.rglob("*.cubin"))) >= 2

        # Background thread pool compiles and drains with 0 lingering threads.
        queued = start_gptoss_triton_precompile(
            GptOssTritonConfig(
                sm=89,
                dtype=torch.bfloat16,
                hidden_size=512,
                vocab_size=201088,
                use_liger_kernel=False,
                use_adamw_bf16=True,
                use_multi_tensor_adamw=True,
                use_fused_clip=True,
                ep_size=1,
            ),
            max_workers=2,
        )
        assert queued > 0
        # Duplicate submit is deduplicated to 0.
        assert (
            start_gptoss_triton_precompile(
                GptOssTritonConfig(
                    sm=89,
                    dtype=torch.bfloat16,
                    hidden_size=512,
                    vocab_size=201088,
                    use_liger_kernel=False,
                    use_adamw_bf16=True,
                    use_multi_tensor_adamw=True,
                    use_fused_clip=True,
                    ep_size=1,
                ),
                max_workers=2,
            )
            == 0
        )
        stats = wait_gptoss_async_precompile()
        assert stats.triton_completed == queued
        assert stats.triton_failed == 0
        lingering = [t.name for t in threading.enumerate() if t.name.startswith("halo-gptoss-")]
        assert not lingering
    finally:
        reset_gptoss_async_precompile_state()


def test_start_from_config_respects_switch_model_type_and_local_rank(monkeypatch):
    reset_gptoss_async_precompile_state()
    gpt_cfg = SimpleNamespace(model_type="gpt_oss", hidden_size=512, vocab_size=201088)
    other_cfg = SimpleNamespace(model_type="qwen3", hidden_size=512, vocab_size=151936)

    monkeypatch.delenv("HALO_GPTOSS_ASYNC_PRECOMPILE", raising=False)
    assert start_gptoss_async_precompile_from_config(gpt_cfg, sm=89) == (False, 0)

    monkeypatch.setenv("HALO_GPTOSS_ASYNC_PRECOMPILE", "1")
    assert start_gptoss_async_precompile_from_config(other_cfg, sm=89) == (False, 0)
    assert start_gptoss_async_precompile_from_config(gpt_cfg, local_rank=1, sm=89) == (False, 0)


def test_multi_tu_host_helpers_match_single_tu_verbatim():
    sources = get_gptoss_cuda_sources()
    files = generate_gptoss_multi_tu_sources(sources)
    host_api = files["gptoss_host_api.h"]
    dev_common = files["gptoss_device_common.cuh"]

    _, body_no_k = _extract_global_kernels(sources["body"])
    for fn in _SHARED_HOST_INLINE_HELPERS:
        single_tu_def = _extract_inline_function(body_no_k, fn)
        assert single_tu_def in host_api, f"{fn} drifted from single-TU definition in gptoss_host_api.h"

    # Guard specifically against the H=2880 (H/8=360 > 256) thread-cap and split-count regressions.
    assert "((chunks + 31) / 32) * 32" in host_api
    assert "std::min<int64_t>(1024" in host_api
    assert "(avg_rows + 255) / 256" in host_api

    # No non-kernel code line between the device preamble and C++ Launch Helpers may be silently dropped.
    p_end = body_no_k.find("// =====")
    h_start = body_no_k.find("// C++ Launch Helpers")
    assert 0 < p_end < h_start
    for raw_line in body_no_k[p_end:h_start].splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        assert line in host_api or line in dev_common, f"Dropped code line from _CUDA_BODY: {line!r}"

    # Schema version bumped past broken mtu_v3 so stale cached .so artifacts are never reused.
    assert _BUILD_SCHEMA_VERSION != "mtu_v3"
    tag = _compute_build_tag(sources, "sm90")
    assert tag.startswith("gptoss_fast_mtu_") and tag.endswith("_sm90")


def test_smpo_precompile_hook_reuses_probe_and_respects_switch(monkeypatch):
    spec = importlib.util.spec_from_file_location("_test_smpo_script", Path("scripts/training/preference/smpo.py"))
    assert spec is not None and spec.loader is not None
    smpo_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smpo_mod)

    gpt_cfg = SimpleNamespace(model_type="gpt_oss", hidden_size=2880, vocab_size=201088)
    model_cfg = SimpleNamespace(
        model_name_or_path="unsloth/gpt-oss-20b-BF16", model_revision="rev", trust_remote_code=False
    )
    smpo_cfg = SimpleNamespace(use_cpu=False, bf16=True, fp16=False, optim="adamw_torch_fused")
    dist_args = SimpleNamespace(bf16_optimizer=None)
    p_cfg = SimpleNamespace(ep_size=8, bf16_optimizer=None)

    probe_calls: list[str] = []
    start_calls: list[dict] = []

    def fake_probe(name, *, revision=None, trust_remote_code=False):
        probe_calls.append(name)
        return gpt_cfg, False

    def fake_start(cfg, **kwargs):
        start_calls.append({"cfg": cfg, **kwargs})
        return True, 12

    monkeypatch.setattr(smpo_mod, "probe_checkpoint", fake_probe)
    monkeypatch.setattr(smpo_mod, "start_gptoss_async_precompile_from_config", fake_start)
    monkeypatch.setattr(smpo_mod.torch.cuda, "is_available", lambda: True)

    # Switch off: no probe, no background precompile.
    monkeypatch.delenv("HALO_GPTOSS_ASYNC_PRECOMPILE", raising=False)
    off_ctx = SimpleNamespace(local_rank=0, parallelism_config=p_cfg)
    assert smpo_mod._start_precompile(model_cfg, smpo_cfg, dist_args, off_ctx) == (None, False)
    assert probe_calls == []
    assert start_calls == []

    # Switch on, local_rank=0: single probe, starts async precompile with use_liger_kernel=False, ep_size=8.
    monkeypatch.setenv("HALO_GPTOSS_ASYNC_PRECOMPILE", "1")
    probe, active = smpo_mod._start_precompile(
        model_cfg, smpo_cfg, dist_args, SimpleNamespace(local_rank=0, parallelism_config=p_cfg)
    )
    assert active is True
    assert probe == (gpt_cfg, False)
    assert len(probe_calls) == 1
    assert len(start_calls) == 1
    assert start_calls[0]["use_liger_kernel"] is False
    assert start_calls[0]["use_adamw_bf16"] is True
    assert start_calls[0]["ep_size"] == 8
    assert start_calls[0]["local_rank"] == 0

    # Switch on, local_rank=1: still runs collective probe_checkpoint, does not start node-local build.
    probe_r1, active_r1 = smpo_mod._start_precompile(
        model_cfg, smpo_cfg, dist_args, SimpleNamespace(local_rank=1, parallelism_config=p_cfg)
    )
    assert active_r1 is False
    assert probe_r1 == (gpt_cfg, False)
    assert len(probe_calls) == 2
    assert len(start_calls) == 1

    # resolve_preference_vlm_run reuses precomputed checkpoint_probe without calling probe_checkpoint again.
    def fail_probe(*_args, **_kwargs):
        raise AssertionError("probe_checkpoint should not be called twice")

    monkeypatch.setattr(data_setup, "probe_checkpoint", fail_probe)
    monkeypatch.setattr(data_setup, "resolve_vlm_run", lambda *a, **kw: kw["checkpoint_probe"][1])
    assert (
        data_setup.resolve_preference_vlm_run(
            SimpleNamespace(), model_cfg, {}, text_only_model=False, method="SMPO", checkpoint_probe=probe
        )
        is False
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
