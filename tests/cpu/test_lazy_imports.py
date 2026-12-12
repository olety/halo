"""Unit tests for opt-in demand-loaded lazy imports and fast metadata discovery behind ``HALO_LAZY_IMPORTS``."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

from halo.entrypoints.lazy_imports import fast_packages_distributions
from tests.common.repo import REPO_ROOT


def _run_python(code: str, *, env_overrides: dict[str, str | None], pythonpath_repo: bool = True) -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if pythonpath_repo:
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    else:
        env.pop("PYTHONPATH", None)
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"subprocess failed (rc={result.returncode}):\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_fast_packages_distributions_matches_stdlib() -> None:
    expected = dict(importlib_metadata.packages_distributions())
    first = fast_packages_distributions()
    assert first == expected

    # Mutating a returned list must not corrupt the cached value returned by subsequent calls.
    first_key = next(iter(first))
    first[first_key].append("__sentinel__")
    second = fast_packages_distributions()
    assert second == expected


@pytest.mark.parametrize("flag_value", [None, "0"])
def test_switch_off_keeps_stock_import_path(flag_value: str | None) -> None:
    _run_python(
        """
        import importlib.metadata as importlib_metadata
        import sys

        import halo

        assert "_halo_lazy_imports_bootstrap" not in sys.modules
        assert "halo.entrypoints.lazy_imports" not in sys.modules
        assert not any(type(f).__name__ == "_LazyImportFinder" for f in sys.meta_path)
        assert importlib_metadata.packages_distributions.__name__ == "packages_distributions"
        assert "transformers" in sys.modules
        assert "halo.kernels.hub_kernel_dispatch" in sys.modules
        """,
        env_overrides={"HALO_LAZY_IMPORTS": flag_value},
    )


def test_lazy_sft_launch_defers_unused_heavy_modules() -> None:
    _run_python(
        """
        import importlib.util
        import sys
        from pathlib import Path

        # Mirror scripts/benchmarks/reference/launching.py -> recording.py -> scripts/training/sft.py
        rec_path = Path("scripts/benchmarks/reference/recording.py")
        rec_spec = importlib.util.spec_from_file_location("recording", rec_path)
        rec_mod = importlib.util.module_from_spec(rec_spec)
        rec_spec.loader.exec_module(rec_mod)

        sft_spec = importlib.util.spec_from_file_location("sft", Path("scripts/training/sft.py"))
        sft_mod = importlib.util.module_from_spec(sft_spec)
        sft_spec.loader.exec_module(sft_mod)

        import halo.entrypoints.lazy_imports as lazy_mod

        assert sys.modules.get("_halo_lazy_imports_bootstrap") is lazy_mod

        def is_materialized(name: str) -> bool:
            mod = sys.modules.get(name)
            return mod is not None and not isinstance(mod, lazy_mod._LazyProxyModule)

        deferred = [
            "clearml",
            "wandb",
            "fla",
            "causal_conv1d",
            "scipy",
            "bitsandbytes",
            "torchao",
            "boto3",
            "peft",
            "networkx",
            "s3fs",
            "rich",
            "gram_newton_schulz",
            "flashoptim",
            "liger_kernel.transformers.auto_model",
            "halo.model_loading.liger.cross_entropy",
            "halo.model_loading.liger.dispatch",
            "halo.callbacks.gpt_oss_ep_placement",
            "halo.entrypoints.gpt_oss_step_fast",
            "halo.entrypoints.gpt_oss_precompile",
            "halo.optimizers.adamw_bf16_multi_tensor",
            "halo.models.families.gpt_oss",
            "halo.distributed.context_parallel.families",
            "halo.distributed.context_parallel.ulysses_model",
            "halo.models.attention.inkling2_relative_flex",
            "halo.models.attention.sdpa_flex_sliding",
            "halo.models.attention.tree",
            "halo.kernels.fla_launch",
            "halo.models.peft_adapters",
            "halo.models.families.inkling2",
            "halo.models.families.qwen4_exp.forwards",
            "halo.models.upstream.seq_cls_heads",
            "halo.optimizers.muon",
            "halo.optimizers.flash_adamw",
            "halo.weight_sync.registry",
            "halo.checkpoint.model_card",
        ]
        leaked = [name for name in deferred if is_materialized(name)]
        assert not leaked, f"unexpectedly materialized at SFT launch: {leaked}"

        # Verify sound O(1) predicates and isinstance checks without triggering materialization.
        from transformers.trainer_utils import PeftModel
        import wandb
        from halo.distributed.context_parallel.ulysses_model import UlyssesModel, find_ulysses_model
        from halo.models.peft_adapters import has_adapter_layers, tuner_adapter_param_ids
        from halo.models.attention.inkling2_relative_flex import (
            INKLING2_RELATIVE_FLEX,
            warm_inkling2_relative_flex_kernels,
        )
        import torch

        assert isinstance(object(), PeftModel) is False
        assert isinstance(object(), UlyssesModel) is False
        assert find_ulysses_model(object()) is None
        assert has_adapter_layers(object()) is False
        assert tuner_adapter_param_ids(object()) == set()
        assert wandb.run is None
        assert INKLING2_RELATIVE_FLEX == "inkling2_relative_flex"
        warm_inkling2_relative_flex_kernels(torch.nn.Linear(4, 4), dtype=torch.bfloat16)

        from halo.models.families.gpt_oss import (
            apply_gptoss_patches,
            consume_fast_moe_counts,
            gptoss_fast_path_enabled,
            gptoss_fused_aux_loss_enabled,
            install_gptoss_fused_aux_loss,
        )

        assert gptoss_fast_path_enabled() is False
        assert gptoss_fused_aux_loss_enabled() is False
        assert install_gptoss_fused_aux_loss() is False
        assert apply_gptoss_patches() is False
        assert consume_fast_moe_counts(torch.nn.Linear(4, 4), {}) is None

        leaked_after = [name for name in deferred if is_materialized(name)]
        assert not leaked_after, f"predicates unexpectedly materialized: {leaked_after}"

        # Querying AutoModelForSequenceClassification materializes halo.models.upstream.seq_cls_heads on demand.
        from transformers import AutoModelForSequenceClassification
        from transformers.models.gemma4.configuration_gemma4 import Gemma4Config

        assert Gemma4Config in AutoModelForSequenceClassification._model_mapping
        assert is_materialized("halo.models.upstream.seq_cls_heads")
        """,
        env_overrides={"HALO_LAZY_IMPORTS": "1"},
    )


def test_lazy_peft_materializes_on_lora_and_preserves_identity() -> None:
    _run_python(
        """
        import sys
        import torch
        from transformers.trainer_utils import PeftModel as TrainerPeftModel

        import halo
        import halo.entrypoints.lazy_imports as lazy_mod
        from halo.models.peft_adapters import has_adapter_layers, lora_fold_targets, tuner_adapter_param_ids

        assert isinstance(sys.modules["peft"], lazy_mod._LazyProxyModule)
        assert isinstance(torch.nn.Linear(8, 8), TrainerPeftModel) is False
        assert has_adapter_layers(torch.nn.Linear(8, 8)) is False

        class TinyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(x)

        from peft import LoraConfig, get_peft_model

        base = TinyModel()
        peft_model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["proj"]))

        # Core peft materialized, while unused non-LoRA tuners and quantized LoRA backends stay lazy.
        assert not isinstance(sys.modules["peft"], lazy_mod._LazyProxyModule)
        assert isinstance(sys.modules.get("peft.tuners.adalora"), lazy_mod._LazyProxyModule)
        assert isinstance(sys.modules.get("peft.tuners.cartridge"), lazy_mod._LazyProxyModule)
        assert "bitsandbytes" not in sys.modules
        assert "torchao" not in sys.modules

        # Earlier lazy PeftModel binding and lazy peft_adapters helpers agree with real PEFT.
        assert isinstance(peft_model, TrainerPeftModel) is True
        assert has_adapter_layers(peft_model) is True
        assert len(tuner_adapter_param_ids(peft_model)) == 2
        assert len(lora_fold_targets(peft_model)) >= 1

        # Accessing a deferred peft.auto symbol resolves the real AutoPeft class cleanly.
        import peft

        assert peft.MODEL_TYPE_TO_PEFT_MODEL_MAPPING["CAUSAL_LM"].__name__ == "PeftModelForCausalLM"
        assert callable(peft.AutoPeftModelForCausalLM.from_pretrained)
        assert not isinstance(sys.modules["peft.auto"], lazy_mod._LazyProxyModule)
        """,
        env_overrides={"HALO_LAZY_IMPORTS": "1"},
    )


def test_lazy_compare_defers_transformers_and_fires_hub_kernel_hook() -> None:
    _run_python(
        """
        import sys
        from halo.hardware import available_cpu_count

        assert available_cpu_count() >= 1
        assert "transformers" not in sys.modules
        assert "halo.kernels.hub_kernel_dispatch" not in sys.modules

        import transformers
        import transformers.integrations.hub_kernels as hub_kernels

        assert transformers.logging.get_verbosity() == transformers.logging.INFO
        assert "halo.kernels.hub_kernel_dispatch" in sys.modules
        assert getattr(hub_kernels, "_halo_device_aware_kernel_dispatch", False) is True
        assert hub_kernels.use_kernel_func_from_hub_with_fallback.__name__ == "device_aware_factory"
        """,
        env_overrides={"HALO_LAZY_IMPORTS": "1"},
    )


def test_lazy_subclassing_and_parent_submodule_materialization() -> None:
    _run_python(
        """
        import sys
        import halo
        import halo.entrypoints.lazy_imports as lazy_mod
        import pandas as pd

        assert isinstance(sys.modules["pandas"], lazy_mod._LazyProxyModule)

        class SubFrame(pd.DataFrame):
            pass

        assert not isinstance(sys.modules["pandas"], lazy_mod._LazyProxyModule)
        assert issubclass(SubFrame, pd.DataFrame)
        frame = SubFrame({"a": [1, 2]})
        assert list(frame["a"]) == [1, 2]

        # Direct submodule import under an unmaterialized proxy package must load parent cleanly once.
        from transformers.trainer_utils import PeftModel

        assert isinstance(sys.modules["peft"], lazy_mod._LazyProxyModule)
        from peft.tuners.lora import LoraConfig

        assert not isinstance(sys.modules["peft"], lazy_mod._LazyProxyModule)
        cfg = LoraConfig(r=4, target_modules=["q_proj"])
        assert cfg.r == 4
        assert PeftModel is not None
        """,
        env_overrides={"HALO_LAZY_IMPORTS": "1"},
    )


def test_lazy_gptoss_materializes_on_demand_when_flags_enabled() -> None:
    _run_python(
        """
        import sys
        import halo
        import halo.entrypoints.lazy_imports as lazy_mod
        from halo.models.families.gpt_oss import (
            apply_gptoss_patches,
            gptoss_fast_path_enabled,
            gptoss_fused_aux_loss_enabled,
        )
        from halo.model_loading.liger.cross_entropy import (
            install_supervised_rows_loss,
            precomputed_supervised_rows,
        )

        assert isinstance(sys.modules["halo.models.families.gpt_oss"], lazy_mod._LazyProxyModule)
        assert isinstance(sys.modules["halo.model_loading.liger.cross_entropy"], lazy_mod._LazyProxyModule)
        assert gptoss_fast_path_enabled() is True
        assert gptoss_fused_aux_loss_enabled() is False
        # Still deferred after reading flag predicate; materializes when patches actually install.
        assert isinstance(sys.modules["halo.models.families.gpt_oss"], lazy_mod._LazyProxyModule)
        apply_gptoss_patches()
        assert not isinstance(sys.modules["halo.models.families.gpt_oss"], lazy_mod._LazyProxyModule)
        assert callable(install_supervised_rows_loss)
        with precomputed_supervised_rows(None, None, None, 0, is_shift_labels=False):
            pass
        assert not isinstance(sys.modules["halo.model_loading.liger.cross_entropy"], lazy_mod._LazyProxyModule)
        """,
        env_overrides={
            "HALO_LAZY_IMPORTS": "1",
            "HALO_GPTOSS_FAST_PATH": "1",
            "HALO_GPTOSS_FUSED_AUX_LOSS": "0",
        },
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_lazy_imports_composes_with_parallel_pycache_under_torchrun(tmp_path: Path) -> None:
    out_dir = tmp_path / "rank_out"
    out_dir.mkdir()
    worker_script = tmp_path / "rank_worker.py"
    worker_script.write_text(
        textwrap.dedent(
            """
            import importlib.util, json, os, sys
            from pathlib import Path

            rec_spec = importlib.util.spec_from_file_location("recording", Path("scripts/benchmarks/reference/recording.py"))
            rec_mod = importlib.util.module_from_spec(rec_spec)
            rec_spec.loader.exec_module(rec_mod)
            sft_spec = importlib.util.spec_from_file_location("sft", Path("scripts/training/sft.py"))
            sft_mod = importlib.util.module_from_spec(sft_spec)
            sft_spec.loader.exec_module(sft_mod)

            import halo.entrypoints.lazy_imports as lazy_mod
            from halo.entrypoints.bytecode_cache import get_parallel_pycache_stats, is_parallel_pycache_active

            def is_mat(name: str) -> bool:
                mod = sys.modules.get(name)
                return mod is not None and not isinstance(mod, lazy_mod._LazyProxyModule)

            rec = {
                "rank": int(os.environ["LOCAL_RANK"]),
                "ppid": os.getppid(),
                "pycache_active": is_parallel_pycache_active(),
                "pycache_stats": get_parallel_pycache_stats(),
                "lazy_adopted": sys.modules.get("_halo_lazy_imports_bootstrap") is lazy_mod,
                "leaked": [
                    m
                    for m in (
                        "clearml",
                        "wandb",
                        "peft",
                        "fla",
                        "scipy",
                        "boto3",
                        "bitsandbytes",
                        "pyarrow.dataset",
                        "transformers.integrations.finegrained_fp8",
                        "halo.distributed.pipeline_parallel.runner",
                    )
                    if is_mat(m)
                ],
            }
            Path(os.environ["TEST_RANK_OUT"], f"r{rec['rank']}.json").write_text(json.dumps(rec), encoding="utf-8")
            """
        ),
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HALO_PARALLEL_PYCACHE": "1",
        "HALO_LAZY_IMPORTS": "1",
        "TEST_RANK_OUT": str(out_dir),
    }
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=2",
        "--master_addr=127.0.0.1",
        f"--master_port={_free_port()}",
        str(worker_script),
        "scripts/training/sft.py",
        "scripts/benchmarks/reference/configs/gpt-oss-20b-sft-ep8.yaml",
    ]
    res = subprocess.run(cmd, cwd=REPO_ROOT, env=env, text=True, capture_output=True, timeout=120, check=False)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"

    recs = [json.loads((out_dir / f"r{r}.json").read_text(encoding="utf-8")) for r in (0, 1)]
    parent_pid = recs[0]["ppid"]
    assert recs[1]["ppid"] == parent_pid
    for rec in recs:
        assert rec["pycache_active"] is True
        assert rec["lazy_adopted"] is True
        assert rec["leaked"] == []
        stats = rec["pycache_stats"]
        assert stats["attached_parent"] is True
        assert stats["workers"] == 0
        assert stats["joined"] is True
        assert stats["hits"] > 200
        # Pruned compilation skips deferred packages & unrelated model families (< 3200 vs ~5012 unpruned).
        assert stats["compiled"] < 3200

    # Parent's atexit must remove the shared pycache folder completely after all ranks exit.
    parent_dir = Path(tempfile.gettempdir()) / f"halo-pycache-p{parent_pid}-u{os.geteuid()}"
    assert not parent_dir.exists(), f"stale parent pycache dir remained: {parent_dir}"


def test_liger_supervised_rows_keeps_unused_models_lazy_and_unwraps_forward() -> None:
    """``install_supervised_rows_loss()`` must patch materialized Liger models without eagerly importing the 12 unused
    ``liger_kernel.transformers.model.*`` proxies, and first ``model.forward`` lookup must unwrap ``_LazyCallable``
    on ``GptOssForCausalLM`` while firing the post-import supervised-rows hook on ``gpt_oss``."""
    _run_python(
        """
        import sys, types
        from transformers import GptOssConfig, GptOssForCausalLM
        import halo  # noqa: F401
        from halo.model_loading.liger.dispatch import apply_liger_kernel
        from halo.entrypoints.lazy_imports import _LazyProxyModule

        cfg = GptOssConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=8,
            num_local_experts=4,
            num_experts_per_tok=2,
            sliding_window=16,
            use_cache=False,
        )
        apply_liger_kernel(cfg, {})

        still_lazy_after_apply = {
            name
            for name, mod in sys.modules.items()
            if name.startswith("liger_kernel.transformers.model.") and isinstance(mod, _LazyProxyModule)
        }
        assert "liger_kernel.transformers.model.gpt_oss" in still_lazy_after_apply
        assert len(still_lazy_after_apply) >= 12, f"unexpectedly materialized: {sorted(still_lazy_after_apply)}"

        model = GptOssForCausalLM(cfg)
        bound_fwd = model.forward
        fwd_on_class = GptOssForCausalLM.forward
        gpt_oss_mod = sys.modules["liger_kernel.transformers.model.gpt_oss"]
        still_lazy_after_fwd = {
            name
            for name, mod in sys.modules.items()
            if name.startswith("liger_kernel.transformers.model.") and isinstance(mod, _LazyProxyModule)
        }
        assert "liger_kernel.transformers.model.llama" in still_lazy_after_fwd
        assert "liger_kernel.transformers.model.qwen2" in still_lazy_after_fwd
        assert "liger_kernel.transformers.model.gpt_oss" not in still_lazy_after_fwd
        assert isinstance(fwd_on_class, types.FunctionType), f"expected function, got {type(fwd_on_class)}"
        assert fwd_on_class.__name__ == "lce_forward"
        assert getattr(bound_fwd, "__func__", None) is fwd_on_class
        assert not isinstance(gpt_oss_mod, _LazyProxyModule)
        assert getattr(getattr(gpt_oss_mod, "LigerForCausalLMLoss", None), "__name__", None) == (
            "_upstream_supervised_rows_loss"
        )
        """,
        env_overrides={"HALO_LAZY_IMPORTS": "1"},
    )


@pytest.mark.parametrize(
    ("pycache_flag", "lazy_flag"),
    [("0", "0"), ("1", "0"), ("0", "1"), ("1", "1")],
)
def test_smpo_four_way_matrix(pycache_flag: str, lazy_flag: str) -> None:
    _run_python(
        f"""
        import importlib.util
        import sys
        from pathlib import Path

        rec_spec = importlib.util.spec_from_file_location("recording", Path("scripts/benchmarks/reference/recording.py"))
        rec_mod = importlib.util.module_from_spec(rec_spec)
        rec_spec.loader.exec_module(rec_mod)

        smpo_spec = importlib.util.spec_from_file_location("smpo_script", Path("scripts/training/preference/smpo.py"))
        smpo_mod = importlib.util.module_from_spec(smpo_spec)
        smpo_spec.loader.exec_module(smpo_mod)

        lazy_on = {lazy_flag!r} == "1"
        pycache_on = {pycache_flag!r} == "1"

        assert ("_halo_lazy_imports_bootstrap" in sys.modules) is lazy_on
        if lazy_on:
            import halo.entrypoints.lazy_imports as lazy_mod

            for mod_name in (
                "clearml",
                "wandb",
                "peft",
                "fla",
                "halo.entrypoints.gpt_oss_precompile",
                "halo.entrypoints.smpo_fast_path",
                "halo.models.families.gpt_oss",
                "halo.kernels.lowp.quantization",
                "halo.optimizers.adamw_bf16",
            ):
                assert isinstance(sys.modules.get(mod_name), lazy_mod._LazyProxyModule) or mod_name not in sys.modules, (
                    f"{{mod_name}} materialized eagerly on SMPO launch"
                )
        else:
            assert "halo.entrypoints.lazy_imports" not in sys.modules

        if pycache_on:
            from halo.entrypoints.bytecode_cache import get_parallel_pycache_stats, is_parallel_pycache_active

            assert is_parallel_pycache_active() is True
            assert get_parallel_pycache_stats()["hits"] >= 0
        else:
            assert "_halo_bytecode_cache_state" not in sys.modules
        """,
        env_overrides={"HALO_PARALLEL_PYCACHE": pycache_flag, "HALO_LAZY_IMPORTS": lazy_flag},
    )


def test_smpo_peft_lora_linear_rebinds_on_peft_load() -> None:
    _run_python(
        """
        import sys
        import halo  # noqa: F401
        import halo.entrypoints.lazy_imports as lazy_mod
        import halo.trainers.head_projection as hp

        assert isinstance(sys.modules.get("peft"), lazy_mod._LazyProxyModule) or "peft" not in sys.modules
        from peft import LoraConfig

        _ = LoraConfig(r=4)
        assert not isinstance(sys.modules["peft"], lazy_mod._LazyProxyModule)
        import peft.tuners.lora.layer as lora_layer

        assert hp.LoraLinear is lora_layer.Linear
        """,
        env_overrides={"HALO_LAZY_IMPORTS": "1"},
    )


def test_sdpa_flex_sliding_defers_torch_compile_under_lazy_imports() -> None:
    _run_python(
        """
        import sys
        import halo  # noqa: F401
        import halo.entrypoints.lazy_imports as lazy_mod
        import halo.models.attention.sdpa_flex_sliding as sfs

        assert isinstance(sfs._compiled_flex, sfs._LazyCompiledFlex)
        dynamo = sys.modules.get("torch._dynamo")
        assert dynamo is None or isinstance(dynamo, lazy_mod._LazyProxyModule)
        """,
        env_overrides={"HALO_LAZY_IMPORTS": "1"},
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
