"""The fused LoRA block's frozen base in MXFP8, the format chosen where SM90's block-scaled GEMM is refused and SM100's
runs (on CPU, both refusals forced): one log line naming the format, every base weight an MXFP8 weight with its bf16
copy freed, the step near bf16 and, with the codes kept in fp32, the bf16 step itself (so every scale layout, packed
slice and row-major input gradient is right); where both formats are refused, bf16 with one warning."""

import logging

import pytest
import torch

from halo.kernels import frozen_fp8_linear_sm100 as mx
from halo.kernels.frozen_fp8_linear import FrozenFP8Weight
from halo.kernels.frozen_fp8_linear_sm100 import MXFP8Weight
from halo.models import fused_lora_block
from halo.models.fused_lora_block import (
    ADAPTED_PROJECTIONS,
    FP8_SWITCH,
    UNADAPTED_PROJECTIONS,
    install_fused_lora_blocks,
)
from tests.common.fused_lora_block_models import adapted, batch, loss_and_grads
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY, tiny_family_model

LOG = "halo.models.fused_lora_block"
SWITCH_LINE = "Frozen base GEMMs of the fused LoRA block:"
# q, k, v and the attention gate 256, 128, 128 and 256 wide: whole 32-row tiles, so the MXFP8 path packs them.
PACKED = {"head_dim": 128, "num_attention_heads": 2, "num_key_value_heads": 1}
SM90_REFUSAL = "SM100: torch's 1x128 x 128x128 block-scaled GEMM runs on SM90 (H100, H200) only"


def _model(dtype: torch.dtype = torch.bfloat16) -> torch.nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MUSE_GLIMMER_FAMILY, overrides={"num_hidden_layers": 2, **PACKED}).to(dtype)
    assert install_fused_lora_blocks(model, use_liger_kernel=False) is None
    model = adapted(model)
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.data = parameter.data.to(dtype)
            if "lora_B" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    return model.train()


def _bases(model) -> list:
    layers = [m for m in model.modules() if type(m).__name__ == "MuseGlimmerTextDecoderLayer"]
    projections = [getattr(getattr(l, a), b) for l in layers for a, b in ADAPTED_PROJECTIONS + UNADAPTED_PROJECTIONS]
    return [p.get_base_layer() if hasattr(p, "get_base_layer") else p for p in projections]


def _switch_line(caplog) -> logging.LogRecord:
    (line,) = [r for r in caplog.records if r.getMessage().startswith(SWITCH_LINE)]
    return line


def _step(model, autocast=torch.bfloat16):
    return loss_and_grads(model, *batch(model), autocast)


def _distance(grads, reference) -> float:
    names = sorted(reference)
    flat, ref = (torch.cat([g[n].flatten().float() for n in names]) for g in (grads, reference))
    return ((flat - ref).norm() / ref.norm()).item()


@pytest.fixture
def sm100(monkeypatch):
    """A device whose SM90 block-scaled GEMM is refused and whose MXFP8 GEMM runs (CPU's dequantized form)."""
    monkeypatch.setattr(fused_lora_block, "blockwise_fp8_refusal", lambda device: SM90_REFUSAL)


def test_where_sm90s_blocks_are_refused_the_frozen_base_runs_in_mxfp8(sm100, caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=LOG)
    monkeypatch.delenv(FP8_SWITCH, raising=False)
    bf16_loss, bf16_grads = _step(_model())
    caplog.clear()
    monkeypatch.setenv(FP8_SWITCH, "1")
    model = _model()
    shapes = [tuple(base.weight.shape) for base in _bases(model)]
    loss, grads = _step(model)
    line = _switch_line(caplog)
    assert line.levelno == logging.INFO
    assert line.getMessage().startswith(f"{SWITCH_LINE} FP8 (HALO_FUSED_LORA_BLOCK_FP8=1) in 2 of 2 layers, MXFP8:")
    for base, shape in zip(_bases(model), shapes, strict=True):
        weight = base._halo_fused_lora_block_fp8_weight
        assert isinstance(weight, MXFP8Weight) and (weight.out_features, weight.in_features) == shape
        assert base.weight.numel() == 0 and not base.weight.requires_grad
    census = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Fused LoRA block:")]
    assert "2 of them with q, k, v" in census[-1] and census[-1].endswith("Frozen base GEMMs in FP8 in 2 of them.")
    assert torch.isfinite(loss) and all(torch.isfinite(g).all() for g in grads.values())
    # The SM90 path's bar on the same tiny model: the loss within 1 % and the adapter gradients' cosine at least 0.85
    torch.testing.assert_close(loss, bf16_loss, rtol=1e-2, atol=0)
    names = sorted(bf16_grads)
    flat, ref = (torch.cat([g[n].flatten().float() for n in names]) for g in (grads, bf16_grads))
    assert torch.nn.functional.cosine_similarity(flat, ref, dim=0) >= 0.85


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_without_its_rounding_the_mxfp8_step_is_the_bf16_step(sm100, monkeypatch, dtype):
    """With the codes kept in fp32 the power-of-two scaling is exact, so the MXFP8 path's step is the bf16 block's: in
    fp32 to its rounding, in bf16 within bf16's. Every swizzled scale, packed slice and the row-major input gradient
    are then right, and what MXFP8 changes is the E4M3 rounding alone."""
    autocast = torch.bfloat16 if dtype == torch.bfloat16 else None
    monkeypatch.delenv(FP8_SWITCH, raising=False)
    bf16_loss, bf16_grads = _step(_model(dtype), autocast)
    monkeypatch.setenv(FP8_SWITCH, "1")
    monkeypatch.setattr(mx, "FP8_DTYPE", torch.float32)
    model = _model(dtype)
    loss, grads = _step(model, autocast)
    assert all(isinstance(base._halo_fused_lora_block_fp8_weight, MXFP8Weight) for base in _bases(model))
    torch.testing.assert_close(loss, bf16_loss, rtol=1e-5, atol=0)
    assert _distance(grads, bf16_grads) <= (1e-5 if dtype == torch.float32 else 2e-2)


def test_where_both_formats_are_refused_the_frozen_base_stays_bf16(sm100, caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=LOG)
    monkeypatch.setattr(fused_lora_block, "mxfp8_refusal", lambda device: "its start-up GEMM failed")
    monkeypatch.delenv(FP8_SWITCH, raising=False)
    bf16_loss, bf16_grads = _step(_model())
    caplog.clear()
    monkeypatch.setenv(FP8_SWITCH, "1")
    model = _model()
    loss, grads = _step(model)
    line = _switch_line(caplog)
    assert line.levelno == logging.WARNING
    assert line.getMessage() == (
        f"{SWITCH_LINE} bf16 (HALO_FUSED_LORA_BLOCK_FP8=1, but {SM90_REFUSAL}; and MXFP8: its start-up GEMM failed)."
    )
    assert all(base.weight.numel() > 0 for base in _bases(model))
    assert torch.equal(loss, bf16_loss) and all(torch.equal(grads[n], bf16_grads[n]) for n in bf16_grads)


@pytest.mark.parametrize(
    ("capability", "chosen"),
    [((9, 0), FrozenFP8Weight), ((10, 0), MXFP8Weight), ((10, 3), MXFP8Weight), ((12, 0), None), ((8, 9), None)],
    ids=["sm90", "sm100", "sm103", "sm120", "sm89"],
)
def test_the_device_capability_picks_the_frozen_base_format_through_the_model(caplog, monkeypatch, capability, chosen):
    """The capability decides through the model, both real refusals asked about a CUDA device: SM90 the 1x128 x 128x128
    blocks, SM100 and SM103 MXFP8 (its start-up GEMM, the GPU's own check, taken as passed), any other device the bf16
    block with one warning naming both reasons and the step the bf16 step bit for bit. The FP8 legs are the negative
    control: there the step is not the bf16 one."""
    blockwise, mxfp8 = fused_lora_block.blockwise_fp8_refusal, fused_lora_block.mxfp8_refusal
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(mx, "_startup_gemm_refusal", lambda device: None)  # no GPU here: the check passes
    monkeypatch.setattr(fused_lora_block, "blockwise_fp8_refusal", lambda device: blockwise(cuda))
    monkeypatch.setattr(fused_lora_block, "mxfp8_refusal", lambda device: mxfp8(cuda))
    caplog.set_level(logging.INFO, logger=LOG)
    monkeypatch.delenv(FP8_SWITCH, raising=False)
    bf16_loss, bf16_grads = _step(_model())
    caplog.clear()
    monkeypatch.setenv(FP8_SWITCH, "1")
    model = _model()
    loss, grads = _step(model)
    line = _switch_line(caplog)
    weights = [getattr(base, "_halo_fused_lora_block_fp8_weight", None) for base in _bases(model)]
    if chosen is None:
        sm = f"SM{capability[0]}{capability[1]}"
        reasons = (blockwise(cuda), mxfp8(cuda))
        assert all(reason is not None and reason.startswith(f"{sm}: ") for reason in reasons)
        assert line.levelno == logging.WARNING
        assert line.getMessage() == (
            f"{SWITCH_LINE} bf16 (HALO_FUSED_LORA_BLOCK_FP8=1, but {reasons[0]}; and MXFP8: {reasons[1]})."
        )
        assert weights == [None] * len(weights) and all(base.weight.numel() > 0 for base in _bases(model))
        assert torch.equal(loss, bf16_loss) and all(torch.equal(grads[n], bf16_grads[n]) for n in bf16_grads)
    else:
        assert line.levelno == logging.INFO
        assert line.getMessage().startswith(f"{SWITCH_LINE} FP8 (HALO_FUSED_LORA_BLOCK_FP8=1) in 2 of 2 layers")
        assert all(isinstance(weight, chosen) for weight in weights)
        assert not torch.equal(loss, bf16_loss)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
