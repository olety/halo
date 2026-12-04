"""The MXFP8 frozen-base linear's pieces on CPU: the 32_4_4 scale swizzle against cuBLAS's documented index formula,
power-of-two scales that are the tightest that hold each group, 1x32 activation and 32x32 weight round trips, one set
of weight codes decoding identically along K and along N, the linear and its input gradient as the product of the
dequantized operands (the packed q | k | v | gate too), the capability check on both sides of SM100, and under
Triton's interpreter the quantizer kernel against the eager reference byte for byte."""

import pytest
import torch

from halo.kernels import frozen_fp8_linear_sm100 as mx
from halo.kernels.frozen_fp8_linear import FP8_DTYPE, FP8_E4M3_MAX
from halo.kernels.frozen_fp8_linear_sm100 import (
    GROUP,
    dequantize_activation_mx,
    dequantize_weight_mx,
    frozen_mx_linear,
    mxfp8_refusal,
    packed_frozen_mx_linears,
    quantize_activation_mx,
    quantize_activation_mx_eager,
    quantize_weight_mx,
    swizzle_scales,
    swizzled_scale_numel,
    swizzled_scale_offset,
    ue8m0_exponents,
    unswizzle_scales,
)
from tests.common.repo import probe_findings


def _documented_offset(row: int, group: int, groups: int) -> int:
    """cuBLAS's 1D block-scaling-factor layout, written out: 128 x 4 tiles row-major over the scale matrix, inside a
    tile (row % 32) * 16 + (row // 32) * 4 + group % 4."""
    tiles_per_row = -(-groups // 4)
    return (
        ((row // 128) * tiles_per_row + group // 4) * 512 + (row % 128 % 32) * 16 + (row % 128 // 32) * 4 + group % 4
    )


@pytest.mark.parametrize("shape", [(1, 1), (130, 3), (256, 8), (300, 13), (128, 208)])
def test_the_swizzle_puts_every_scale_where_the_documented_formula_says(shape):
    rows, groups = shape
    codes = (torch.arange(rows * groups).view(rows, groups) % 251 + 1).to(torch.uint8)
    flat = swizzle_scales(codes)
    assert flat.dtype == torch.uint8 and flat.numel() == swizzled_scale_numel(rows, groups)
    placed = torch.zeros(flat.numel(), dtype=torch.bool)
    for r in range(rows):
        for g in range(groups):
            offset = _documented_offset(r, g, groups)
            assert swizzled_scale_offset(r, g, groups) == offset
            assert flat[offset] == codes[r, g]
            placed[offset] = True
    assert (flat[~placed] == 127).all()  # the padding decodes as 1.0
    assert torch.equal(unswizzle_scales(flat, rows, groups), codes)


def test_a_scale_is_the_smallest_power_of_two_that_holds_its_group():
    amax = torch.tensor([448.0, 448.0 * 2**-3, 449.0, 1.0, 3.0e-30, 0.0, 5.0e4, 447.99997])
    exponents = ue8m0_exponents(amax)
    scale = torch.exp2(exponents.double() - 127)
    nonzero = amax > 0
    assert (amax.double() <= FP8_E4M3_MAX * scale).all()
    assert (amax.double()[nonzero] > FP8_E4M3_MAX * scale[nonzero] / 2).all()  # one power lower would overflow
    assert exponents.tolist()[:3] == [127, 124, 128]
    assert exponents[5] == 1  # an all-zero group: the smallest normal scale, all codes zero


@pytest.mark.parametrize("shape", [(5, 64), (130, 96), (16, 6656)])
def test_rows_round_trip_through_1x32_groups(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16) * 3
    x[0] = 0
    x[1, :GROUP] *= 1.0e4  # one loud group must not coarsen its neighbours
    codes, scales = quantize_activation_mx(x)
    assert codes.dtype == FP8_DTYPE and codes.shape == shape
    assert scales.numel() == swizzled_scale_numel(shape[0], shape[1] // GROUP)
    restored = dequantize_activation_mx(codes, scales, shape[0])
    assert torch.equal(restored[0], torch.zeros(shape[1]))
    # E4M3 keeps three mantissa bits: a normal code is within 2^-4 of its value, and every group's largest
    # magnitude lands in (224, 448], so no code saturates and none wastes a binade.
    group_amax = x.float().abs().view(shape[0], -1, GROUP).amax(dim=-1, keepdim=True)
    subnormal_step = (group_amax * 2 / FP8_E4M3_MAX * 2**-9).expand(-1, -1, GROUP).reshape(shape)
    assert ((restored - x.float()).abs() <= x.float().abs() * 2**-4 + subnormal_step / 2).all()
    group_max = codes.float().abs().view(shape[0], -1, GROUP).amax(dim=-1)[1:]
    assert ((group_max >= 224) & (group_max <= 448)).all()
    alone = quantize_activation_mx(x[1:2, GROUP:].contiguous())
    assert torch.equal(restored[1:2, GROUP:], dequantize_activation_mx(*alone, 1))


@pytest.mark.parametrize("shape", [(64, 96), (256, 6656 // 26)])
def test_one_set_of_weight_codes_decodes_the_same_along_k_and_along_n(shape):
    torch.manual_seed(0)
    n, k = shape
    weight = torch.randn(n, k, dtype=torch.bfloat16) * 0.05
    weight[:32, :32] *= 100.0
    quantized = quantize_weight_mx(weight)
    restored = dequantize_weight_mx(quantized, torch.float32)
    along_k = dequantize_activation_mx(quantized.qdata, quantized.scale_fwd, n)  # rows of W, groups along K
    along_n = dequantize_activation_mx(quantized.qdata.t().contiguous(), quantized.scale_bwd, k).t()  # rows of W.T
    assert torch.equal(along_k, restored) and torch.equal(along_n, restored)
    tile_amax = weight.float().abs().view(n // GROUP, GROUP, k // GROUP, GROUP).amax(dim=(1, 3), keepdim=True)
    subnormal_step = (tile_amax * 2 / FP8_E4M3_MAX * 2**-9).expand(-1, GROUP, -1, GROUP).reshape(n, k)
    assert ((restored - weight.float()).abs() <= weight.float().abs() * 2**-4 + subnormal_step / 2).all()
    neighbour = dequantize_weight_mx(quantize_weight_mx(weight[32:64, 32:64]), torch.float32)
    assert torch.equal(restored[32:64, 32:64], neighbour)  # the loud tile does not coarsen its neighbours


def test_packed_row_slices_are_the_weights_quantized_alone():
    torch.manual_seed(0)
    weights = [torch.randn(w, 96, dtype=torch.bfloat16) for w in (128, 32, 32, 128)]
    packed = quantize_weight_mx(torch.cat(weights))
    start = 0
    for weight in weights:
        alone, part = quantize_weight_mx(weight), packed.slice_rows(start, weight.shape[0])
        assert torch.equal(part.qdata.view(torch.uint8), alone.qdata.view(torch.uint8))
        assert torch.equal(part.scale_fwd.view(torch.uint8), alone.scale_fwd.view(torch.uint8))
        start += weight.shape[0]
    with pytest.raises(ValueError):
        packed.slice_rows(16, 32)


def _decoded_product(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    restored = dequantize_activation_mx(*quantize_activation_mx(rows), rows.shape[0])
    return restored @ dequantize_weight_mx(quantize_weight_mx(weight), torch.float32).t()


@pytest.mark.parametrize("given_groups", [False, True])
def test_the_linear_and_its_input_gradient_are_the_decoded_products(given_groups):
    torch.manual_seed(0)
    x = torch.randn(3, 5, 96, requires_grad=True)
    weight = torch.randn(64, 96) * 0.1
    # Given groups are those of 2x (an exact power-of-two scaling): the output doubles only if they are the ones used.
    groups = quantize_activation_mx(2 * x.detach()) if given_groups else ()
    out = frozen_mx_linear(x, quantize_weight_mx(weight), *groups)
    expected = _decoded_product(x.detach().view(15, 96), weight).view(3, 5, 64)
    torch.testing.assert_close(out, 2 * expected if given_groups else expected)
    grad = torch.randn(3, 5, 64)
    out.backward(grad)
    restored_grad = dequantize_activation_mx(*quantize_activation_mx(grad), 15)
    expected_dx = restored_grad @ dequantize_weight_mx(quantize_weight_mx(weight), torch.float32)
    torch.testing.assert_close(x.grad, expected_dx.view(3, 5, 96))


def test_the_packed_linears_equal_the_singles_and_take_one_input_gradient():
    torch.manual_seed(0)
    widths = (128, 32, 32, 128)
    weights = [torch.randn(w, 96) * 0.1 for w in widths]
    packed = quantize_weight_mx(torch.cat(weights))
    slices = tuple(packed.slice_rows(s, w) for s, w in zip((0, 128, 160, 192), widths, strict=True))
    x = torch.randn(2, 4, 96, requires_grad=True)
    outs = packed_frozen_mx_linears(x, packed, slices)
    for out, weight in zip(outs, weights, strict=True):
        torch.testing.assert_close(out, _decoded_product(x.detach().view(8, 96), weight).view(2, 4, -1))
    grads = [torch.randn(o.shape) for o in outs]
    grads[1] = None  # an output that takes no gradient arrives as None (no materialized zeros) and counts as zeros
    torch.autograd.backward(
        [o for o, g in zip(outs, grads, strict=True) if g is not None], [g for g in grads if g is not None]
    )
    side_by_side = torch.cat(
        [torch.zeros(2, 4, w) if g is None else g for g, w in zip(grads, widths, strict=True)], -1
    )
    restored = dequantize_activation_mx(*quantize_activation_mx(side_by_side), 8)
    expected = restored @ dequantize_weight_mx(packed, torch.float32)
    torch.testing.assert_close(x.grad, expected.view(2, 4, 96))


@pytest.mark.parametrize(
    ("capability", "refused"), [((9, 0), True), ((10, 0), False), ((10, 3), False), ((12, 0), True), ((8, 9), True)]
)
def test_the_mxfp8_gemm_runs_only_where_it_was_measured(monkeypatch, capability, refused):
    """The B200 (SM100) and the B300 (SM103) only; every other device is refused as unmeasured."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mx, "_startup_gemm_refusal", lambda device: None)  # no GPU here: the check passes
    refusal = mxfp8_refusal(torch.device("cuda"))
    assert (refusal is not None) == refused
    assert refusal is None or "unmeasured on this device" in refusal
    monkeypatch.setattr(mx, "_startup_gemm_refusal", lambda device: "its start-up GEMM failed")
    assert mxfp8_refusal(torch.device("cuda")) is not None  # a failed start-up GEMM refuses on every capability
    assert mxfp8_refusal(torch.device("cpu")) is None


def test_the_mxfp8_gemm_refuses_rocm_as_unmeasured(monkeypatch):
    """A ROCm device's capability pair is gfx-derived, not an SM number: it is refused whatever pair it reads."""
    monkeypatch.setattr(torch.version, "hip", "6.4")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mx, "_startup_gemm_refusal", lambda device: None)
    refusal = mxfp8_refusal(torch.device("cuda"))
    assert refusal is not None and "unmeasured on this device" in refusal


_MARKER = "FROZEN_MX_KERNEL_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import frozen_fp8_linear_sm100 as mx
findings = []
torch.manual_seed(0)
for shape in ((13, 160), (130, 96), (33, 512)):
    x = torch.randn(shape, dtype=torch.bfloat16) * 3
    x[0] = 0
    x[1, :32] *= 1.0e4
    x[2] *= 1.0e-20
    x[3, 1] = -1.0e-6  # rounds to zero: the code must be -0, as torch casts it
    (codes, scales), (want_codes, want_scales) = mx.quantize_activation_mx(x), mx.quantize_activation_mx_eager(x)
    if not torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8)):
        findings.append(f"rows {shape}: {int((codes.view(torch.uint8) != want_codes.view(torch.uint8)).sum())} codes")
    if not torch.equal(scales.view(torch.uint8), want_scales.view(torch.uint8)):
        findings.append(f"rows {shape}: scales")
print(MARKER + "|".join(findings))
"""


def test_the_quantizer_kernel_matches_the_eager_reference_under_the_interpreter():
    """The Triton quantizer in a fresh process under Triton's interpreter: codes and swizzled scales equal to the
    eager ones byte for byte, an all-zero row, a loud group and a tiny row included."""
    assert probe_findings(_PROBE.replace("MARKER", repr(_MARKER)), _MARKER) == []


def test_rows_off_the_32_grid_are_refused():
    with pytest.raises(ValueError):
        quantize_activation_mx(torch.randn(4, 48))
    with pytest.raises(ValueError):
        quantize_weight_mx(torch.randn(48, 64))
    assert quantize_activation_mx_eager(torch.randn(4, 64))[0].shape == (4, 64)
    assert mx.E8M0_DTYPE is None or quantize_activation_mx(torch.randn(4, 64))[1].dtype == mx.E8M0_DTYPE


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_the_unindexed_cuda_device_is_checked_and_probed_as_the_current_one(monkeypatch):
    asked, probed = [], []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: asked.append(device) or (10, 0))
    monkeypatch.setattr(mx, "_startup_gemm_refusal", lambda device: probed.append(device))
    assert mxfp8_refusal(torch.device("cuda")) is None
    assert asked == [1]
    assert probed == [torch.device("cuda", 1)]


def test_the_startup_check_passes_under_autocast_and_refuses_on_any_failure(monkeypatch):
    check = mx._startup_gemm_refusal.__wrapped__  # uncached
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert check(torch.device("cpu")) is None  # the reference product stays fp32 under autocast

    def broken_kernel(x):
        raise ValueError("the quantizer kernel does not compile")

    monkeypatch.setattr(mx, "quantize_activation_mx", broken_kernel)
    assert "does not compile" in check(torch.device("cpu"))


def test_the_input_gradient_rounds_to_the_autocast_dtype_like_f_linear():
    weight = torch.zeros(32, 32)
    weight[0, 0], weight[1, 0] = 1.0, 2.0**-8  # both exact in MXFP8; their sum is not a bfloat16
    x = torch.zeros(1, 32, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    grad = torch.zeros(1, 32)
    grad[0, :2] = 1.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = frozen_mx_linear(x, quantize_weight_mx(weight))
        reference = torch.nn.functional.linear(reference_x, weight)
    assert out.dtype == reference.dtype == torch.bfloat16
    out.backward(grad.to(out.dtype))
    reference.backward(grad.to(reference.dtype))
    assert x.grad.dtype == torch.float32
    assert x.grad[0, 0].item() == reference_x.grad[0, 0].item() == 1.0


def test_the_packed_linears_take_zero_tokens():
    widths = (128, 32, 32, 128)
    packed = quantize_weight_mx(torch.randn(sum(widths), 96))
    slices = tuple(packed.slice_rows(s, w) for s, w in zip((0, 128, 160, 192), widths, strict=True))
    outs = packed_frozen_mx_linears(torch.zeros(0, 96), packed, slices)
    assert [tuple(o.shape) for o in outs] == [(0, w) for w in widths]
