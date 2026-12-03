#!/usr/bin/env python
"""The fused LoRA block's kernel math (``halo/kernels/fused_lora_block.py``): the closed-form QK-norm + scale + RoPE
backward against fp64 autograd, the eager CenteredRMSNorm against Glimmer's module bit for bit, and the Triton
CenteredRMSNorm kernels under Triton's interpreter in a fresh process against the eager forward and fp64 autograd."""

import pytest
import torch
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextCenteredRMSNorm,
    apply_rotary_pos_emb,
)

from halo.kernels.fused_lora_block import (
    centered_rms_norm_eager,
    qk_norm_rope,
    qk_norm_rope_backward,
    rotate_half,
    rotate_half_transposed,
)
from tests.common.repo import probe_findings

QK_SCALE = 3.87  # Glimmer's qk_scale_factor
EPS = 1e-5


def _rope(batch: int, seq: int, head_dim: int, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    freqs = torch.arange(seq, dtype=torch.float64)[:, None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1).expand(batch, seq, head_dim)
    return emb.cos().unsqueeze(1).to(dtype), emb.sin().unsqueeze(1).to(dtype)


def test_rotate_half_transposed_is_the_adjoint_of_rotate_half():
    generator = torch.Generator().manual_seed(0)
    a, b = (
        torch.randn(2, 3, 5, 8, generator=generator, dtype=torch.float64),
        torch.randn(2, 3, 5, 8, generator=generator, dtype=torch.float64),
    )
    torch.testing.assert_close((rotate_half(a) * b).sum(), (a * rotate_half_transposed(b)).sum(), rtol=0, atol=1e-12)


@pytest.mark.parametrize("scale", [QK_SCALE, 1.0], ids=["query", "key"])
@pytest.mark.parametrize("rope", [True, False], ids=["rope", "nope"])
def test_the_closed_form_qk_backward_is_fp64_autograd(scale, rope):
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(2, 4, 6, 32, generator=generator, dtype=torch.float64) * 3.0
    grad = torch.randn(2, 4, 6, 32, generator=generator, dtype=torch.float64)
    cos, sin = _rope(2, 6, 32, torch.float64) if rope else (None, None)
    leaf = x.clone().requires_grad_(True)
    (expected,) = torch.autograd.grad(qk_norm_rope(leaf, cos, sin, scale, EPS), leaf, grad)
    torch.testing.assert_close(qk_norm_rope_backward(x, grad, cos, sin, scale, EPS), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("scale", [QK_SCALE, 1.0], ids=["query", "key"])
def test_the_qk_forward_is_glimmers_attention_path(scale):
    """Upstream: ``qk_norm(x) * qk_scale_factor`` in the input dtype, then ``apply_rotary_pos_emb``; in fp32 the one
    difference is where the scale rounds."""
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(2, 4, 6, 32, generator=generator)
    cos, sin = _rope(2, 6, 32, torch.float32)
    normed = MuseGlimmerRMSNorm(eps=EPS, with_scale=False)(x) * scale
    upstream, _ = apply_rotary_pos_emb(normed, x, cos.squeeze(1), sin.squeeze(1))  # it adds the head axis itself
    torch.testing.assert_close(qk_norm_rope(x, cos, sin, scale, EPS), upstream, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_eager_norm_is_glimmers_module_bit_for_bit(dtype):
    torch.manual_seed(3)
    module = MuseGlimmerTextCenteredRMSNorm(96, eps=EPS)
    torch.nn.init.normal_(module.weight, std=0.5)
    module = module.to(dtype)
    x = (torch.randn(3, 7, 96) * 4).to(dtype)
    with torch.no_grad():
        assert torch.equal(centered_rms_norm_eager(x, module.weight, EPS), module(x))


_MARKER = "FUSED_NORM_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.fused_lora_block import _CenteredRMSNorm, centered_rms_norm_eager

findings = []
for dtype, width, rows in ((torch.float32, 200, 9), (torch.bfloat16, 200, 9), (torch.float32, 1024, 3)):
    generator = torch.Generator().manual_seed(width + rows)
    x = (torch.randn(rows, width, generator=generator) * 4).to(dtype)
    weight = (torch.randn(width, generator=generator) * 0.5).to(dtype)
    grad = torch.randn(rows, width, generator=generator).to(dtype)
    leaf = x.clone().requires_grad_(True)
    out = _CenteredRMSNorm.apply(leaf, weight, 1e-5)
    (dx,) = torch.autograd.grad(out, leaf, grad)
    reference = x.double().requires_grad_(True)
    expected_out = centered_rms_norm_eager(reference, weight.double(), 1e-5)
    (expected_dx,) = torch.autograd.grad(expected_out, reference, grad.double())
    tolerance = 1e-5 if dtype == torch.float32 else 2e-2
    for name, got, want in (("out", out, expected_out), ("dx", dx, expected_dx)):
        if got.dtype != dtype or not torch.allclose(got.double(), want, rtol=tolerance, atol=tolerance):
            error = (got.double() - want).abs().max().item()
            findings.append(f"{dtype} width {width} {name}: {got.dtype}, max error {error:.3g}")
print(MARKER + "|".join(findings))
"""


def test_the_triton_norm_matches_the_eager_forward_and_fp64_autograd():
    """Widths of 200 and 1,024: a masked tail and a full power-of-two block."""
    assert probe_findings(_PROBE.replace("MARKER", repr(_MARKER)), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
