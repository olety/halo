#!/usr/bin/env python
"""The fused LoRA block's kernels (``halo/kernels/fused_lora_block.py``): each eager form against Glimmer's or PEFT's
own ops bit for bit, the closed-form QK-norm + scale + RoPE backward against fp64 autograd, and every Triton kernel
under Triton's interpreter in a fresh process: the norm, the QK path and the sigmoid gate against fp64 autograd, the
LoRA sum's backward against the eager ops bit for bit and its forward within the interpreter's bf16 cast."""

import pytest
import torch
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextCenteredRMSNorm,
    apply_rotary_pos_emb,
)

from halo.kernels.fused_lora_block import centered_rms_norm_eager, lora_add_eager, qk_norm_rope_eager, rotate_half
from tests.common.fused_lora_block_reference import (
    qk_norm_rope_backward,
    qk_norm_rope_reference,
    rotate_half_transposed,
)
from tests.common.repo import probe_findings

QK_SCALE = 3.87  # Glimmer's qk_scale_factor
EPS = 1e-5


def _tables(batch: int, seq: int, head_dim: int, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE's ``[batch, seq, head_dim]`` cos and sin."""
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    freqs = torch.arange(seq, dtype=torch.float64)[:, None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1).expand(batch, seq, head_dim)
    return emb.cos().to(dtype), emb.sin().to(dtype)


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
    cos, sin = (t.unsqueeze(1) for t in _tables(2, 6, 32, torch.float64)) if rope else (None, None)
    leaf = x.clone().requires_grad_(True)
    (expected,) = torch.autograd.grad(qk_norm_rope_reference(leaf, cos, sin, scale, EPS), leaf, grad)
    torch.testing.assert_close(qk_norm_rope_backward(x, grad, cos, sin, scale, EPS), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [QK_SCALE, None], ids=["query", "key"])
@pytest.mark.parametrize("rope", [True, False], ids=["rope", "nope"])
def test_the_eager_qk_path_is_glimmers_attention_bit_for_bit(dtype, scale, rope):
    """Glimmer's attention: ``qk_norm(query) * qk_scale_factor`` and ``qk_norm(key)``, then
    ``apply_rotary_pos_emb``, on the projection's ``[batch, heads, seq, head_dim]`` transposed view."""
    generator = torch.Generator().manual_seed(2)
    x = (torch.randn(2, 6, 4, 32, generator=generator) * 3).to(dtype).transpose(1, 2)
    cos, sin = _tables(2, 6, 32, dtype) if rope else (None, None)
    expected = MuseGlimmerRMSNorm(eps=EPS, with_scale=False)(x)
    if scale is not None:
        expected = expected * scale
    if rope:
        expected, _ = apply_rotary_pos_emb(expected, expected, cos, sin)
    assert torch.equal(qk_norm_rope_eager(x, cos, sin, scale, EPS), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_eager_norm_is_glimmers_module_bit_for_bit(dtype):
    torch.manual_seed(3)
    module = MuseGlimmerTextCenteredRMSNorm(96, eps=EPS)
    torch.nn.init.normal_(module.weight, std=0.5)
    module = module.to(dtype)
    x = (torch.randn(3, 7, 96) * 4).to(dtype)
    with torch.no_grad():
        assert torch.equal(centered_rms_norm_eager(x, module.weight, EPS), module(x))


# The row's alpha / r, and rsLoRA's 16 / sqrt(8), whose product with an fp32 term is not exact.
SCALINGS = (2.0, 16 / 8**0.5)


@pytest.mark.parametrize("scaling", SCALINGS)
@pytest.mark.parametrize("lora_dtype", [torch.float32, torch.bfloat16])
def test_the_eager_lora_sum_is_pefts_tail(lora_dtype, scaling):
    """PEFT: ``result = result + lora_B(...) * scaling``, then ``result.to(torch_result_dtype)``."""
    generator = torch.Generator().manual_seed(4)
    base = torch.randn(3, 5, 16, generator=generator).to(torch.bfloat16)
    lora = torch.randn(3, 5, 16, generator=generator).to(lora_dtype)
    result = base
    result = result + lora * scaling
    assert torch.equal(lora_add_eager(base, lora, scaling), result.to(torch.bfloat16))


_MARKER = "FUSED_KERNEL_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.fused_lora_block import (
    _CenteredRMSNorm, _LoRAAdd, _NormResidual, _NormResidualNorm, _QKNormRope, _SigmoidGate, centered_rms_norm_eager,
    lora_add_eager, sigmoid_gate_eager,
)
from tests.common.fused_lora_block_reference import qk_norm_rope_reference

findings = []


def check(name, got, want, dtype):
    tolerance = 1e-5 if dtype == torch.float32 else 2e-2
    if got.dtype != dtype or not torch.allclose(got.double(), want.double(), rtol=tolerance, atol=tolerance):
        error = (got.double() - want.double()).abs().max().item()
        findings.append(f"{name} {dtype}: {got.dtype}, max error {error:.3g}")


def check_bf16_ulps(name, got, want, magnitude, ulps):
    # got within ulps bf16 spacings (2**-7 relative) of magnitude of the eager bf16 result want: the interpreter
    # converts fp32 to bf16 by its own rule, and a reduction order can move a rounding by one.
    error = (got.double() - want.double()).abs()
    if got.dtype != want.dtype or bool((error > ulps * 2.0**-7 * magnitude.double().abs() + 1e-6).any()):
        findings.append(f"{name}: {got.dtype}, max error {error.max().item():.3g} beyond {ulps} bf16 spacings")


def fp64_reference(fn, inputs, grad):
    leaves = [t.double().requires_grad_(True) for t in inputs]
    out = fn(*leaves)
    return out, torch.autograd.grad(out, leaves, grad.double())


for dtype in (torch.float32, torch.bfloat16):
    generator = torch.Generator().manual_seed(5)
    # The norm: widths of 200 (a masked tail) and 1,024 (a full power-of-two block).
    for width, rows in ((200, 9), (1024, 3)):
        x = (torch.randn(rows, width, generator=generator) * 4).to(dtype)
        weight = (torch.randn(width, generator=generator) * 0.5).to(dtype)
        grad = torch.randn(rows, width, generator=generator).to(dtype)
        leaf = x.clone().requires_grad_(True)
        out = _CenteredRMSNorm.apply(leaf, weight, 1e-5)
        (dx,) = torch.autograd.grad(out, leaf, grad)
        want, (want_dx,) = fp64_reference(lambda t: centered_rms_norm_eager(t, weight.double(), 1e-5), [x], grad)
        check(f"norm width {width} out", out, want, dtype)
        check(f"norm width {width} dx", dx, want_dx, dtype)
    # The QK path: query (scaled; 12 heads, so a second tile of 8 is part masked) and key (2 heads), RoPE and NoPE,
    # from [batch, heads, seq, head_dim]; RoPE tables of one row for the batch (read with batch stride 0) or one row
    # per batch row (each its own positions).
    for heads, scale in ((12, 3.87), (2, 1.0)):
        for rope in (True, "per-row", False):
            x = (torch.randn(2, 5, heads, 32, generator=generator) * 3).to(dtype).transpose(1, 2)
            grad = torch.randn(2, heads, 5, 32, generator=generator).to(dtype)
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float64) / 32))
            offsets = torch.tensor([[0.0], [7.0]]) if rope == "per-row" else torch.zeros(1, 1)
            positions = torch.arange(5, dtype=torch.float64)[None] + offsets
            emb = torch.cat([positions[..., None] * inv_freq] * 2, dim=-1)
            cos, sin = (emb.cos().to(dtype), emb.sin().to(dtype)) if rope else (None, None)
            leaf = x.clone().requires_grad_(True)
            out = _QKNormRope.apply(leaf, cos, sin, scale, 1e-5)
            (dx,) = torch.autograd.grad(out, leaf, grad)
            tables = (cos.double().unsqueeze(1), sin.double().unsqueeze(1)) if rope else (None, None)
            want, (want_dx,) = fp64_reference(lambda t: qk_norm_rope_reference(t, *tables, scale, 1e-5), [x], grad)
            check(f"qk heads {heads} rope {rope} out", out, want, dtype)
            check(f"qk heads {heads} rope {rope} dx", dx, want_dx, dtype)
    # The residual junctions: residual + norm(x) (post-norm eps 1e-8), and with the next norm of the sum.
    x, residual = ((torch.randn(9, 200, generator=generator) * 3).to(dtype) for _ in range(2))
    w, next_w = ((torch.randn(200, generator=generator) * 0.5).to(dtype) for _ in range(2))
    grad_h, grad_y = (torch.randn(9, 200, generator=generator).to(dtype) for _ in range(2))
    leaves = [x.clone().requires_grad_(True), residual.clone().requires_grad_(True)]
    out = _NormResidual.apply(*leaves, w, 1e-8)
    got = torch.autograd.grad(out, leaves, grad_h)
    want, want_grads = fp64_reference(lambda a, r: r + centered_rms_norm_eager(a, w.double(), 1e-8), [x, residual], grad_h)
    # In bf16 the junction rounds where eager rounds (the norm, then the sum), so its reference is eager's bf16 ops.
    normed = centered_rms_norm_eager(x, w, 1e-8)
    if dtype == torch.float32:
        check("junction out", out, want, dtype)
    else:
        check_bf16_ulps("junction out", out, residual + normed, residual.abs() + normed.abs(), 2)
    for name, g, wg in zip(("dx", "dresidual"), got, want_grads):
        check(f"junction {name}", g, wg, dtype)
    leaves = [x.clone().requires_grad_(True), residual.clone().requires_grad_(True)]
    h, y = _NormResidualNorm.apply(*leaves, w, 1e-8, next_w, 1e-5)
    got = torch.autograd.grad((h, y), leaves, (grad_h, grad_y))
    leaves64 = [x.double().requires_grad_(True), residual.double().requires_grad_(True)]
    h64 = leaves64[1] + centered_rms_norm_eager(leaves64[0], w.double(), 1e-8)
    y64 = centered_rms_norm_eager(h64, next_w.double(), 1e-5)
    want_grads = torch.autograd.grad((h64, y64), leaves64, (grad_h.double(), grad_y.double()))
    if dtype == torch.float32:
        check("double junction h", h, h64, dtype)
        check("double junction y", y, y64, dtype)
    else:
        h_eager = residual + normed
        check_bf16_ulps("double junction h", h, h_eager, residual.abs() + normed.abs(), 2)
        y_eager = centered_rms_norm_eager(h_eager, next_w, 1e-5)
        check_bf16_ulps("double junction y", y, y_eager, y_eager.abs() + 1.0, 3)
    for name, g, wg in zip(("dx", "dresidual"), got, want_grads):
        check(f"double junction {name}", g, wg, dtype)
    # The sigmoid gate, over a numel that leaves a tail block.
    attn, gate = ((torch.randn(3, 700, generator=generator) * 3).to(dtype) for _ in range(2))
    grad = torch.randn(3, 700, generator=generator).to(dtype)
    leaves = [attn.clone().requires_grad_(True), gate.clone().requires_grad_(True)]
    out = _SigmoidGate.apply(*leaves)
    got = torch.autograd.grad(out, leaves, grad)
    want, want_grads = fp64_reference(sigmoid_gate_eager, [attn, gate], grad)
    check("gate out", out, want, dtype)
    for name, g, w in zip(("dattn", "dgate"), got, want_grads):
        check(f"gate {name}", g, w, dtype)

# The LoRA sum against the eager ops bit for bit: a bf16 base with fp32 (PEFT's default) and bf16 adapters, at the row's
# scaling and at one whose product is not exact (on CUDA a fused multiply-add would differ there; GPU job G1 checks it).
for lora_dtype, scaling in [(d, s) for d in (torch.float32, torch.bfloat16) for s in (2.0, 16 / 8**0.5)]:
    generator = torch.Generator().manual_seed(6)
    base = torch.randn(3, 700, generator=generator).to(torch.bfloat16)
    lora = torch.randn(3, 700, generator=generator).to(lora_dtype)
    grad = torch.randn(3, 700, generator=generator).to(torch.bfloat16)
    pairs = []
    for fn in (lambda b, l: _LoRAAdd.apply(b, l, scaling), lambda b, l: lora_add_eager(b, l, scaling)):
        leaves = [base.clone().requires_grad_(True), lora.clone().requires_grad_(True)]
        out = fn(*leaves)
        pairs.append((out, *torch.autograd.grad(out, leaves, grad)))
    # Bit for bit where no bf16 cast rounds; the interpreter casts fp32 to bf16 by truncation (Triton on CUDA rounds to
    # nearest even), so the forward (the sum, and a bf16 term before it) and a bf16 lora gradient at a scaling that is
    # not a power of two are held within one bf16 spacing per cast here (the GPU job G1: bit for bit).
    for name, got, want in zip(("out", "dbase", "dlora"), *pairs):
        if name == "out":
            check_bf16_ulps(f"lora sum {lora_dtype} {scaling} out", got, want, base.abs() + lora.abs() * scaling, 2)
        elif name == "dlora" and lora_dtype == torch.bfloat16 and scaling != 2.0:
            check_bf16_ulps(f"lora sum {lora_dtype} {scaling} dlora", got, want, want, 1)
        elif got.dtype != want.dtype or not torch.equal(got, want):
            findings.append(f"lora sum {lora_dtype} {scaling} {name}: {got.dtype} vs {want.dtype}, not bit for bit")
print(MARKER + "|".join(findings))
"""


def test_every_triton_kernel_matches_its_eager_form_under_the_interpreter():
    assert probe_findings(_PROBE.replace("MARKER", repr(_MARKER)), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
