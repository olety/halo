"""The fused LoRA block's model side on a tiny Muse Glimmer: the frozen projections packed side by side give back each
weight bit for bit and each projection's output from one GEMM, and the gates refuse every model or run the block
does not reproduce."""

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.models.fused_lora_block import (
    PACKED_ATTENTION_PROJECTIONS,
    PACKED_MLP_PROJECTIONS,
    fused_lora_block_refusal,
    pack_frozen_weights,
    split_packed_output,
    unpack_frozen_weights,
)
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
@pytest.mark.parametrize("group", [PACKED_ATTENTION_PROJECTIONS, PACKED_MLP_PROJECTIONS], ids=["qkvg", "gate_up"])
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
