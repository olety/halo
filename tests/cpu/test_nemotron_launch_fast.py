#!/usr/bin/env python
"""Unit and parity tests for post-import cold-launch overlap behind ``HALO_NEMOTRON_LAUNCH_FAST`` (default off)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from halo.entrypoints import bytecode_cache
from halo.entrypoints.nemotron_launch_fast import (
    _build_adamw_specs_light,
    _spec_compile_priority,
    early_precompile_signature,
    extract_launch_hints,
    prefetch_checkpoint_shards,
    resolve_cached_checkpoint_dir,
    wait_early_precompile_helper,
)
from halo.entrypoints.nemotron_precompile import build_adamw_bf16_compile_specs
from halo.env import NEMOTRON_LAUNCH_FAST_ENV, nemotron_launch_fast_enabled
from halo.kernels import nemotron_precompile as kern_precompile
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.fast_safetensors import try_fast_safetensors_load
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction, WeightPlan
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from tests.common.nemotron_h import tiny_lightning_config
from tests.common.repo import REPO_ROOT


def _run_python(code: str, *, env_overrides: dict[str, str | None], extra_args: list[str] | None = None) -> str:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    cmd = [sys.executable, "-c", textwrap.dedent(code), *(extra_args or [])]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, (
        f"subprocess failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    return res.stdout


def _tiny_nemotron_config():
    raw = {**tiny_lightning_config(), "torch_dtype": "bfloat16"}
    return AutoConfig.for_model(**raw)


def _save_tiny_nemotron_checkpoint(ckpt_dir: Path) -> AutoConfig:
    torch.manual_seed(7)
    cfg = _tiny_nemotron_config()
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    model.generation_config = GenerationConfig(bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    return cfg


def test_env_switch_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(NEMOTRON_LAUNCH_FAST_ENV, raising=False)
    assert nemotron_launch_fast_enabled() is False
    monkeypatch.setenv(NEMOTRON_LAUNCH_FAST_ENV, "0")
    assert nemotron_launch_fast_enabled() is False
    monkeypatch.setenv(NEMOTRON_LAUNCH_FAST_ENV, "1")
    assert nemotron_launch_fast_enabled() is True


@pytest.mark.parametrize("flag_value", [None, "0"])
def test_sitecustomize_switch_off_leaves_launch_fast_inactive(flag_value: str | None) -> None:
    _run_python(
        """
        import sys
        assert "_halo_nemotron_launch_fast_bootstrap" not in sys.modules
        assert "_HALO_EARLY_PRECOMPILE_STATE" not in __import__("os").environ
        """,
        env_overrides={
            NEMOTRON_LAUNCH_FAST_ENV: flag_value,
            "HALO_PARALLEL_PYCACHE": "0",
            "HALO_LAZY_IMPORTS": "0",
        },
    )


def test_extract_launch_hints_yaml_cli_metadata_and_hub_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "nemotron_h",
                "hidden_size": 2688,
                "vocab_size": 131072,
                "n_routed_experts": 128,
                "num_experts_per_tok": 6,
                "hybrid_override_pattern": "MEME",
            }
        ),
        encoding="utf-8",
    )
    (ckpt_dir / "model-00001-of-00002.safetensors").write_bytes(b"0" * 64)
    (ckpt_dir / "model-00002-of-00002.safetensors").write_bytes(b"0" * 64)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "metadata.json").write_text(json.dumps({"packed": False}), encoding="utf-8")

    cfg_yaml = tmp_path / "run.yaml"
    cfg_yaml.write_text(
        textwrap.dedent(
            f"""
            model_name_or_path: {ckpt_dir}
            dataset: ${{TEST_DATA_DIR}}
            expert_parallel_size: 8
            per_device_train_batch_size: 2
            max_length: 4096
            use_peft: false
            optim: adamw_torch_fused
            max_grad_norm: 1.0
            average_tokens_across_devices: true
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_DATA_DIR", str(data_dir))

    cmdline = [
        "python3",
        "scripts/benchmarks/reference/recording.py",
        "scripts/training/sft.py",
        str(cfg_yaml),
        "--max_length=8192",
    ]
    hints = extract_launch_hints(cmdline, cold_step1_opt=True)
    assert hints is not None
    assert hints.checkpoint_dir == str(ckpt_dir.resolve())
    assert hints.ep_size == 8
    assert hints.batch_size == 2
    assert hints.max_length == 8192
    assert hints.has_seq_idx is False
    assert hints.use_adamw_bf16 is True
    assert hints.use_liger_kernel is True
    assert hints.average_tokens_across_devices is True
    assert hints.bf16 is True

    # Packed metadata flips has_seq_idx to True; cold_step1_opt=False leaves it None matching sft.py.
    (data_dir / "metadata.json").write_text(json.dumps({"packed": True}), encoding="utf-8")
    assert extract_launch_hints(cmdline, cold_step1_opt=True).has_seq_idx is True  # type: ignore[union-attr]
    assert extract_launch_hints(cmdline, cold_step1_opt=False).has_seq_idx is None  # type: ignore[union-attr]

    # CPU-only launches are skipped.
    assert extract_launch_hints([*cmdline, "--use_cpu=true"], cold_step1_opt=True) is None

    # HF Hub snapshot cache resolution works without importing huggingface_hub.
    hub_home = tmp_path / "hf_home"
    rev = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
    snap = hub_home / "hub" / "models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16" / "snapshots" / rev
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"model_type": "nemotron_h"}), encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(hub_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    assert resolve_cached_checkpoint_dir("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", revision=rev) == str(
        snap.resolve()
    )

    # Shard prefetch selects each local rank's slice cleanly.
    assert prefetch_checkpoint_shards(str(ckpt_dir), local_rank=0, local_world_size=2) == 1
    assert prefetch_checkpoint_shards(str(ckpt_dir), local_rank=0, local_world_size=1) == 2


def test_early_precompile_signature_sensitivity_and_adamw_spec_parity() -> None:
    base_kwargs = {
        "sm": 90,
        "gpu_key": "H200",
        "dtype_name": "torch.bfloat16",
        "hidden_size": 2688,
        "vocab_size": 131072,
        "num_experts": 128,
        "top_k": 6,
        "ep_size": 8,
        "has_seq_idx": False,
        "max_length": 8192,
        "fast_path": True,
        "cold_step1_opt": True,
        "use_multi_tensor": True,
        "use_adamw_bf16": True,
        "use_liger_kernel": True,
        "max_grad_norm": 1.0,
        "average_tokens_across_devices": True,
    }
    base_sig = early_precompile_signature(**base_kwargs)
    for field_name, alt_val in (
        ("sm", 89),
        ("gpu_key", "default"),
        ("ep_size", 1),
        ("has_seq_idx", True),
        ("max_length", 1024),
        ("fast_path", False),
        ("cold_step1_opt", False),
        ("use_multi_tensor", False),
        ("max_grad_norm", 0.0),
    ):
        alt = dict(base_kwargs)
        alt[field_name] = alt_val
        assert early_precompile_signature(**alt) != base_sig, f"signature ignored {field_name}"

    for ep_size in (1, 8):
        for cold_opt in (False, True):
            for use_mt in (False, True):
                light = _build_adamw_specs_light(
                    torch,
                    kern_precompile,
                    90,
                    use_multi_tensor=use_mt,
                    ep_size=ep_size,
                    max_grad_norm=1.0 if cold_opt else None,
                    cold_step1_opt=cold_opt,
                )
                full = build_adamw_bf16_compile_specs(
                    90,
                    use_multi_tensor=use_mt,
                    ep_size=ep_size,
                    max_grad_norm=1.0 if cold_opt else None,
                    cold_step1_opt=cold_opt,
                )
                assert [s.cache_key for s in light] == [s.cache_key for s in full], (
                    f"AdamW spec mismatch for ep={ep_size}, cold_opt={cold_opt}, mt={use_mt}"
                )


def test_launch_fast_lazy_imports_and_zero_import_liger_nemotron_sft() -> None:
    """Under HALO_LAZY_IMPORTS=1 + HALO_NEMOTRON_LAUNCH_FAST=1 + HALO_NEMOTRON_FAST_PATH=1, importing
    recording.py + sft.py, applying Liger + Nemotron patches, running Trainer.apply_liger_kernel, and executing a
    forward with labels never materializes sympy, torch._dynamo, fla, liger_kernel, or VLM modeling modules."""
    _run_python(
        """
        import importlib.util
        import json
        import sys
        from pathlib import Path
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        rec_spec = importlib.util.spec_from_file_location("recording", Path("scripts/benchmarks/reference/recording.py"))
        rec_mod = importlib.util.module_from_spec(rec_spec)
        rec_spec.loader.exec_module(rec_mod)

        sft_spec = importlib.util.spec_from_file_location("sft", Path("scripts/training/sft.py"))
        sft_mod = importlib.util.module_from_spec(sft_spec)
        sft_spec.loader.exec_module(sft_mod)

        import halo.entrypoints.lazy_imports as lazy_mod
        from halo.model_loading.liger.dispatch import apply_liger_kernel, trl_reapplication_config
        from halo.models.families.nemotron_h import apply_nemotron_h_patches
        import transformers.trainer as hf_trainer

        def is_materialized(name: str) -> bool:
            mod = sys.modules.get(name)
            return mod is not None and not isinstance(mod, lazy_mod._LazyProxyModule)

        raw = json.loads(Path("tests/common/nemotron_h_lightning_config.json").read_text(encoding="utf-8"))
        raw.update(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=32,
            layers_block_type=["mamba", "moe", "attention", "moe"],
            num_hidden_layers=4,
            mamba_num_heads=8,
            mamba_head_dim=8,
            ssm_state_size=8,
            n_groups=2,
            chunk_size=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            moe_shared_expert_intermediate_size=32,
        )
        cfg = AutoConfig.for_model(**raw)
        applied = apply_liger_kernel(cfg, None, needs_ep_layers=True)
        assert applied is not None and applied.get("fused_linear_cross_entropy") is True
        apply_nemotron_h_patches()

        reapply = trl_reapplication_config(cfg, applied)
        assert reapply == applied

        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
        hf_trainer.apply_liger_kernel(model, reapply)

        model.train()
        ids = torch.randint(0, cfg.vocab_size, (1, 16))
        out = model(input_ids=ids, labels=ids.clone(), use_cache=False, return_token_accuracy=True)
        assert out.loss is not None and torch.isfinite(out.loss)
        assert out.token_accuracy is not None and torch.isfinite(out.token_accuracy)

        must_stay_unloaded = [
            "transformers.generation.continuous_batching.cache",
            "accelerate.commands.config.config_args",
            "fla",
            "fla.modules",
            "liger_kernel",
            "liger_kernel.transformers",
            "liger_kernel.transformers.auto_model",
            "liger_kernel.transformers.model.output_classes",
            "liger_kernel.ops.cross_entropy",
            "liger_kernel.ops.fused_linear_cross_entropy",
            "halo.model_loading.liger.upstream_outputs",
            "transformers.models.nemotron_h_omni.modeling_nemotron_h_omni",
            "transformers.models.radio.modeling_radio",
            "peft",
            "peft.tuners.tuners_utils",
        ]
        leaked = [name for name in must_stay_unloaded if is_materialized(name)]
        assert not leaked, f"unexpectedly materialized modules: {leaked}"
        """,
        env_overrides={
            "HALO_LAZY_IMPORTS": "1",
            "HALO_PARALLEL_PYCACHE": "0",
            "HALO_NEMOTRON_FAST_PATH": "1",
            NEMOTRON_LAUNCH_FAST_ENV: "1",
        },
    )


def test_nemotron_meta_shell_fast_matches_from_pretrained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_dir = tmp_path / "nemotron_ckpt"
    cfg = _save_tiny_nemotron_checkpoint(ckpt_dir)

    monkeypatch.setenv(NEMOTRON_LAUNCH_FAST_ENV, "0")
    base_shell = instantiate_on_meta(str(ckpt_dir), AutoModelForCausalLM, cfg, torch.bfloat16, trust_remote_code=False)
    monkeypatch.setenv(NEMOTRON_LAUNCH_FAST_ENV, "1")
    fast_shell = instantiate_on_meta(str(ckpt_dir), AutoModelForCausalLM, cfg, torch.bfloat16, trust_remote_code=False)

    base_sd = base_shell.state_dict()
    fast_sd = fast_shell.state_dict()
    assert set(base_sd.keys()) == set(fast_sd.keys())
    for key in base_sd:
        assert base_sd[key].shape == fast_sd[key].shape, f"shape mismatch on {key}"
        assert base_sd[key].dtype == fast_sd[key].dtype, f"dtype mismatch on {key}"
    assert fast_shell.generation_config.eos_token_id == base_shell.generation_config.eos_token_id


def test_parallel_safetensors_loader_matches_serial_bit_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weights = nn.ParameterList([nn.Parameter(torch.empty(8, 8, device="meta")) for _ in range(20)])
            self.expert_bank = nn.Parameter(torch.empty(2, 4, 8, device="meta"))

    shard0: dict[str, torch.Tensor] = {}
    shard1: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    plans: list[WeightPlan] = []
    torch.manual_seed(123)
    for i in range(20):
        key = f"weights.{i}"
        t = torch.randn(8, 8, dtype=torch.bfloat16)
        sf = "shard-0.safetensors" if i % 2 == 0 else "shard-1.safetensors"
        (shard0 if i % 2 == 0 else shard1)[key] = t
        weight_map[key] = sf
        plans.append(WeightPlan(WeightAction.REPLICATE, sf, key, key))
    full_experts = torch.randn(4, 4, 8, dtype=torch.bfloat16)
    shard1["expert_bank"] = full_experts
    weight_map["expert_bank"] = "shard-1.safetensors"
    plans.append(
        WeightPlan(
            WeightAction.EXPERT_SHARD,
            "shard-1.safetensors",
            "expert_bank",
            "expert_bank",
            shard_dim=0,
            shard_start=2,
            shard_end=4,
            shard_total=4,
        )
    )
    save_file(shard0, str(tmp_path / "shard-0.safetensors"))
    save_file(shard1, str(tmp_path / "shard-1.safetensors"))

    keep_fp32 = frozenset({"weights.0"})
    m_serial = _ToyModel()
    m_parallel = _ToyModel()

    monkeypatch.setenv(NEMOTRON_LAUNCH_FAST_ENV, "0")
    SafetensorsWeightLoader(str(tmp_path), weight_map, device="cpu").load_into_model(
        m_serial, plans, dtype=torch.bfloat16, keep_fp32=keep_fp32
    )
    monkeypatch.setenv(NEMOTRON_LAUNCH_FAST_ENV, "1")
    SafetensorsWeightLoader(str(tmp_path), weight_map, device="cpu").load_into_model(
        m_parallel, plans, dtype=torch.bfloat16, keep_fp32=keep_fp32
    )

    sd_s = m_serial.state_dict()
    sd_p = m_parallel.state_dict()
    assert set(sd_s) == set(sd_p)
    for key in sd_s:
        assert sd_s[key].dtype == sd_p[key].dtype
        assert torch.equal(sd_s[key], sd_p[key]), f"mismatch on {key}"
    assert sd_p["weights.0"].dtype == torch.float32
    assert torch.equal(sd_p["expert_bank"], full_experts[2:4])

    # Missing shard still fails before reads.
    bad_plans = [*plans, WeightPlan(WeightAction.REPLICATE, "missing.safetensors", "x", "weights.1")]
    bad_map = {**weight_map, "x": "missing.safetensors"}
    with pytest.raises(FileNotFoundError):
        SafetensorsWeightLoader(str(tmp_path), bad_map, device="cpu").load_into_model(
            _ToyModel(), bad_plans, dtype=torch.bfloat16
        )


def test_try_fast_safetensors_load_matches_from_pretrained_bit_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_dir = tmp_path / "nemotron_ckpt"
    cfg = _save_tiny_nemotron_checkpoint(ckpt_dir)

    monkeypatch.setenv(NEMOTRON_LAUNCH_FAST_ENV, "0")
    base_model = from_pretrained_verified(
        AutoModelForCausalLM,
        str(ckpt_dir),
        config=cfg,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=False,
    )
    monkeypatch.setenv(NEMOTRON_LAUNCH_FAST_ENV, "1")
    fast_hit = try_fast_safetensors_load(
        AutoModelForCausalLM,
        str(ckpt_dir),
        config=cfg,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=False,
    )
    assert fast_hit is not None
    fast_model = from_pretrained_verified(
        AutoModelForCausalLM,
        str(ckpt_dir),
        config=cfg,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=False,
    )

    base_sd = base_model.state_dict()
    fast_sd = fast_model.state_dict()
    assert set(base_sd) == set(fast_sd)
    for key in base_sd:
        assert base_sd[key].dtype == fast_sd[key].dtype, f"dtype mismatch on {key}"
        assert torch.equal(base_sd[key], fast_sd[key]), f"value mismatch on {key}"
    assert fast_model.generation_config.eos_token_id == base_model.generation_config.eos_token_id

    # Multi-device or unknown kwargs fall back cleanly to None (HF from_pretrained).
    assert (
        try_fast_safetensors_load(
            AutoModelForCausalLM, str(ckpt_dir), config=cfg, dtype=torch.bfloat16, device_map="auto"
        )
        is None
    )


def test_sitecustomize_launch_fast_avoids_wave1_self_block() -> None:
    """With HALO_PARALLEL_PYCACHE=1 + HALO_LAZY_IMPORTS=1 + HALO_NEMOTRON_LAUNCH_FAST=1, sitecustomize must not
    synchronously join Wave 1 before user code even runs."""
    out = _run_python(
        """
        import json, sys
        state_mod = sys.modules.get("_halo_bytecode_cache_state")
        joined = bool(state_mod.state.joined) if state_mod is not None else False
        active = bool(state_mod.state.active) if state_mod is not None else False
        print(json.dumps({"active": active, "joined": joined, "has_lazy": "_halo_lazy_imports_bootstrap" in sys.modules}))
        """,
        env_overrides={
            "HALO_PARALLEL_PYCACHE": "1",
            "HALO_LAZY_IMPORTS": "1",
            NEMOTRON_LAUNCH_FAST_ENV: "1",
        },
    )
    payload = json.loads(out.strip().splitlines()[-1])
    assert payload["has_lazy"] is True
    assert payload["joined"] is False


def test_wait_early_precompile_helper_reads_done_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    done = tmp_path / "early.done"
    done.write_text("ok:sm=90|ep=8", encoding="utf-8")
    monkeypatch.setenv("_HALO_EARLY_PRECOMPILE_STATE", f"{os.getpid()}:{done}")
    assert wait_early_precompile_helper(timeout_s=2.0) == "ok:sm=90|ep=8"


def test_lpt_priority_and_pycache_skip_safety() -> None:
    labels = ["rms_norm_bf16", "moe_route_sort", "mamba_pipe_scan_fwd", "mamba_pipe_bwd_dx"]
    ordered = [s.label for s in sorted((SimpleNamespace(label=lbl) for lbl in labels), key=_spec_compile_priority)]
    assert ordered == ["mamba_pipe_bwd_dx", "mamba_pipe_scan_fwd", "moe_route_sort", "rms_norm_bf16"]
    for needed_pkg in ("torchvision", "aiohttp", "yarl", "tabulate"):
        assert needed_pkg not in bytecode_cache._LAZY_SKIP_PACKAGES


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
