"""The fused LoRA block on a tiny Muse Glimmer: the frozen projections packed side by side give back each weight bit for
bit and each projection's output from one GEMM; the gates refuse every model or run the block does not reproduce; the
installed block's training step is the eager layer's bit for bit on CPU, in every checkpointing-plan mode, and within
fp32 rounding with its Triton kernels under the interpreter."""

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.models import gradient_checkpointing_plan
from halo.models.fused_lora_block import (
    PACKED_ATTENTION_PROJECTIONS,
    fused_lora_block_refusal,
    install_fused_lora_blocks,
    pack_frozen_weights,
    packed_weight,
    split_packed_output,
    unpack_frozen_weights,
)
from halo.models.gradient_checkpointing_plan import LayerCheckpointingMode, apply_checkpointing_policy
from tests.common.fused_lora_block_models import adapted, glimmer, installed_pair, pair_findings
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MUSE_GLIMMER_FAMILY, tiny_family_model

# The reference row's LoRA targets (scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml).
ROW_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj))"
)


def _glimmer(dtype=torch.float32):
    torch.manual_seed(0)
    return tiny_family_model(TINY_MUSE_GLIMMER_FAMILY).to(dtype)


def _adapted(model=None, **lora):
    model = model if model is not None else _glimmer()
    config = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": ROW_TARGETS, **lora}
    return get_peft_model(model, LoraConfig(**config))


def _first_layer(model):
    return next(m for m in model.modules() if type(m).__name__ == "MuseGlimmerTextDecoderLayer")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "group", [PACKED_ATTENTION_PROJECTIONS, (("mlp", "gate_proj"), ("mlp", "up_proj"))], ids=["qkvg", "gate_up"]
)
def test_packed_weights_round_trip_and_one_gemm_gives_each_projection(group, dtype):
    layer = _first_layer(_glimmer(dtype))
    weights = [getattr(getattr(layer, module), name).weight for module, name in group]
    packed, widths = pack_frozen_weights(weights)
    assert packed.shape == (sum(w.shape[0] for w in weights), weights[0].shape[1]) and packed.is_contiguous()
    for unpacked, weight in zip(unpack_frozen_weights(packed, widths), weights, strict=True):
        assert torch.equal(unpacked, weight)
    x = torch.randn(2, 5, weights[0].shape[1], generator=torch.Generator().manual_seed(1)).to(dtype)
    outputs = split_packed_output(F.linear(x, packed), widths)
    tolerance = {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 1.6e-2, "atol": 1e-2}
    for output, weight in zip(outputs, weights, strict=True):
        torch.testing.assert_close(output, F.linear(x, weight), **tolerance)
        assert output.untyped_storage().data_ptr() == outputs[0].untyped_storage().data_ptr()  # views, no copy


def test_packing_refuses_weights_of_different_input_widths():
    with pytest.raises(ValueError, match="one input width"):
        pack_frozen_weights([torch.zeros(4, 8), torch.zeros(4, 6)])


def test_the_reference_recipe_passes_every_gate():
    assert fused_lora_block_refusal(_adapted(), use_liger_kernel=False, use_fp8=False) is None


def _set_norm_trainable(model):
    _first_layer(model).input_layernorm.weight.requires_grad_(True)
    return model


@pytest.mark.parametrize(
    ("build", "flags", "reason"),
    [
        (lambda: _adapted(), {"use_fp8": True}, "FP8 is not built"),
        (lambda: _adapted(), {"use_liger_kernel": True}, "Liger"),
        (lambda: _adapted(tiny_family_model(TINY_DENSE_FAMILY), target_modules=["q_proj"]), {}, "text model type"),
        (lambda: _glimmer(), {}, "not a PEFT LoRA Linear"),
        (
            lambda: _adapted(target_modules=ROW_TARGETS.replace("|down_proj", "")),
            {},
            "mlp.down_proj is torch.nn.modules.linear.Linear",
        ),
        (
            lambda: _adapted(target_modules=ROW_TARGETS.replace("o_proj)", "o_proj|gate_proj)")),
            {},
            "self_attn.gate_proj is peft.tuners.lora.layer.Linear, not a plain nn.Linear",
        ),
        (lambda: _adapted(use_dora=True), {}, "LoRA variant"),
        (lambda: _adapted(lora_dropout=0.0), {}, None),
        (lambda: _set_norm_trainable(_adapted()), {}, "trains base parameters"),
    ],
    ids=[
        "fp8",
        "liger",
        "qwen3",
        "no-adapter",
        "no-down-proj",
        "adapted-attention-gate",
        "dora",
        "no-dropout",
        "trainable-norm",
    ],
)
def test_the_gates_refuse_what_the_block_does_not_reproduce(build, flags, reason):
    found = fused_lora_block_refusal(build(), **{"use_liger_kernel": False, "use_fp8": False, **flags})
    if reason is None:
        assert found is None
    else:
        assert found is not None and reason in found, found


# --- the installed block -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("install_before_adapters", [True, False], ids=["before-adapters", "after-adapters"])
def test_the_installed_block_is_the_eager_layer_bit_for_bit(install_before_adapters):
    """On CPU the block runs the eager chains: loss and every adapter gradient equal the PEFT-wrapped model's bit for
    bit, LoRA dropout live (the same masks from the same RNG stream), RoPE and NoPE layers both run."""
    reference, fused = installed_pair(install_before_adapters=install_before_adapters)
    assert pair_findings(reference, fused, rtol=0, atol=0) == []


def test_the_bf16_adapter_mode_casts_each_adapter_at_its_first_call_and_keeps_its_parameters():
    """The opt-in mode: the step equals PEFT's with its adapters cast to bf16, bit for bit, and every adapter
    weight is the same Parameter object as before (an optimizer built first still holds it)."""
    reference, fused = installed_pair(adapter_dtype=torch.bfloat16)
    adapters = {n: p for n, p in fused.named_parameters() if "lora_A" in n or "lora_B" in n}
    assert {p.dtype for p in adapters.values()} == {torch.float32}
    assert pair_findings(reference, fused, rtol=0, atol=0) == []
    after = {n: p for n, p in fused.named_parameters() if "lora_A" in n or "lora_B" in n}
    assert all(after[n] is p for n, p in adapters.items())
    assert {p.dtype for p in after.values()} == {torch.bfloat16}


def test_the_bit_for_bit_check_fails_its_negative_control():
    reference, fused = installed_pair()
    with torch.no_grad():
        next(p for n, p in fused.named_parameters() if "lora_B" in n).add_(1e-3)
    assert pair_findings(reference, fused, rtol=0, atol=0)


def test_the_block_runs_under_the_plans_selective_modes_bit_for_bit(monkeypatch):
    """Every mode of the checkpointing plan around the block, its matmul outputs kept by the plan's own policy (the
    width floor lowered so the tiny widths qualify): the same loss and gradients as the eager model in the same modes."""
    monkeypatch.setattr(gradient_checkpointing_plan, "SELECTIVE_MIN_WIDTH", 8)
    reference, fused = installed_pair()
    modes = [mode.value for mode in LayerCheckpointingMode]  # one layer in each mode
    for model in (reference, fused):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert apply_checkpointing_policy(model, modes) == len(modes) - 1
    assert pair_findings(reference, fused, rtol=0, atol=0) == []


def test_installing_packs_the_attention_inputs_into_one_storage():
    reference, fused = installed_pair()
    reference_layers = [m for m in reference.modules() if type(m).__name__ == "MuseGlimmerTextDecoderLayer"]
    fused_layers = [m for m in fused.modules() if type(m).__name__ == "MuseGlimmerTextDecoderLayer"]
    for expected_layer, layer in zip(reference_layers, fused_layers, strict=True):
        weights = [_base(layer, path).weight for path in PACKED_ATTENTION_PROJECTIONS]
        packed = packed_weight(weights)
        assert packed is not None and packed.shape == (sum(w.shape[0] for w in weights), weights[0].shape[1])
        expected = torch.cat([_base(expected_layer, path).weight for path in PACKED_ATTENTION_PROJECTIONS])
        assert torch.equal(packed, expected)
        assert not any(w.requires_grad for w in weights)
    # Separate storages (as after a `.to()` that copies) are not one packed matrix.
    assert packed_weight([w.clone() for w in weights]) is None


def _base(layer, path):
    module = getattr(getattr(layer, path[0]), path[1])
    return module.get_base_layer() if hasattr(module, "get_base_layer") else module


def test_a_layer_the_gates_refuse_keeps_its_own_forward():
    """DoRA adapters: every layer refuses at its first call and runs its own forward, so the step is the eager one."""
    reference = adapted(glimmer(), use_dora=True)
    model = glimmer()
    assert install_fused_lora_blocks(model, use_liger_kernel=False) is None
    fused = adapted(model, use_dora=True)
    fused.load_state_dict(reference.state_dict())
    reference.train(), fused.train()
    assert pair_findings(reference, fused, rtol=0, atol=0) == []
    refusals = {getattr(m, "_halo_fused_lora_block_refusal", None) for m in fused.modules()
                if type(m).__name__ == "MuseGlimmerTextDecoderLayer"}  # fmt: skip
    assert len(refusals) == 1 and "LoRA variant" in refusals.pop()


def test_the_block_installs_on_glimmer_only_and_without_fp8_or_liger():
    assert "text model type" in install_fused_lora_blocks(tiny_family_model(TINY_DENSE_FAMILY), use_liger_kernel=False)
    assert "FP8" in install_fused_lora_blocks(glimmer(), use_liger_kernel=False, use_fp8=True)
    assert "Liger" in install_fused_lora_blocks(glimmer(), use_liger_kernel=True)


_MARKER = "FUSED_BLOCK_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.fused_lora_block import kernels_apply
from tests.common.fused_lora_block_models import installed_pair, pair_findings
findings = [] if kernels_apply(torch.zeros(1)) else ["the kernels do not apply under the interpreter"]
reference, fused = installed_pair()
findings += pair_findings(reference, fused, rtol=2e-4, atol=1e-5)
print(MARKER + "|".join(findings))
"""


def test_the_block_with_its_kernels_matches_the_eager_layer_under_the_interpreter():
    """Every kernel the block launches (norms, QK norm + RoPE, the sigmoid gate, the LoRA sums, the packed input
    gradient) under Triton's interpreter in a fresh process: loss and gradients within fp32 rounding of eager's."""
    assert probe_findings(_PROBE.replace("MARKER", repr(_MARKER)), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
