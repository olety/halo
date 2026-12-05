"""The frozen-base FP8 linear's pieces on CPU: 128x128 weight and 1x128 activation quantization round trips in the
scale layouts torch's SM90 ``scaled_mm`` takes, a packed weight's row slices equal to the weights quantized alone, the
FP8 linear and its input gradient as the product of the dequantized operands, the emulation as the same product in
the model's dtype through the same quantizers, the checkpointing plan reading the FP8 GEMM as a matmul, and under
Triton's interpreter every kernel against the eager references."""

import dataclasses
import functools

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import frozen_fp8_linear as fp8
from halo.kernels.frozen_fp8_linear import (
    BLOCK_SIZE,
    FP8_DTYPE,
    FP8_E4M3_MAX,
    dequantize_activation_1x128,
    dequantize_weight_128x128,
    emulated_fp8_linear,
    fp8_transpose,
    frozen_fp8_linear,
    packed_emulated_fp8_linears,
    packed_frozen_fp8_linears,
    quantize_activation_1x128,
    quantize_concat_1x128,
    quantize_weight_128x128,
    round_weight_128x128_,
)
from halo.models.gradient_checkpointing_plan import LayerCheckpointingMode, _matmul_widths, is_kept_matmul
from tests.common.repo import probe_findings


def _blocks(n: int) -> int:
    return -(-n // BLOCK_SIZE)


def _scale_layout_findings(scale: torch.Tensor, outer: int, inner: int) -> list[str]:
    """What breaks the 128x128 operand's scale layout: ``[round_up(KB, 4), NB]``, stride ``(1, round_up(KB, 4))``,
    the padding rows zero."""
    inner4 = -(-_blocks(inner) // 4) * 4
    findings = []
    if scale.dtype != torch.float32 or tuple(scale.shape) != (inner4, _blocks(outer)):
        findings.append(f"shape {tuple(scale.shape)} {scale.dtype}, expected ({inner4}, {_blocks(outer)}) fp32")
    if scale.stride(0) != 1 or (_blocks(outer) > 1 and scale.stride(1) != inner4):
        findings.append(f"stride {scale.stride()}")
    if scale[_blocks(inner) :].any():
        findings.append("padding rows not zero")
    return findings


@pytest.mark.parametrize("shape", [(256, 256), (128, 384), (512, 640), (144, 160)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_weight_round_trips_through_its_blocks_in_scaled_mms_layouts(shape, dtype):
    torch.manual_seed(0)
    n, k = shape
    weight = torch.randn(n, k, dtype=dtype) * 0.05
    weight[:128, :128] *= 100.0  # one loud block must not coarsen its neighbours
    quantized = quantize_weight_128x128(weight)
    assert quantized.qdata.dtype == FP8_DTYPE and quantized.qdata.shape == (n, k) and quantized.qdata.is_contiguous()
    assert _scale_layout_findings(quantized.scale_fwd, n, k) == []
    assert _scale_layout_findings(quantized.scale_bwd, k, n) == []
    assert torch.equal(
        quantized.scale_fwd[: _blocks(k), : _blocks(n)], quantized.scale_bwd[: _blocks(n), : _blocks(k)].t()
    )
    restored = dequantize_weight_128x128(quantized, torch.float32)
    error = (restored - weight.float()).norm() / weight.float().norm()
    assert error < 0.035
    if n >= 256 and k >= 256:
        quiet = weight[128:256, 128:256].float()
        assert (restored[128:256, 128:256] - quiet).norm() / quiet.norm() < 0.035


def test_zero_tiny_and_largest_blocks_round_trip():
    weight = torch.zeros(256, 256)
    weight[:128, 128:] = 1e-35
    weight[128:, :128] = FP8_E4M3_MAX
    weight[128:, 128:] = -12.5
    quantized = quantize_weight_128x128(weight)
    restored = dequantize_weight_128x128(quantized, torch.float32)
    assert torch.isfinite(quantized.scale_fwd).all() and quantized.scale_fwd[0, 0] == 1.0
    assert torch.equal(restored[:128, :128], torch.zeros(128, 128))
    assert torch.isfinite(restored).all()
    assert torch.equal(restored[128:, :128], weight[128:, :128])
    torch.testing.assert_close(restored[128:, 128:], weight[128:, 128:], rtol=1e-6, atol=0)


def test_weight_dims_off_the_fp8_gemms_alignment_are_refused():
    for shape in ((18, 128), (128, 20)):
        with pytest.raises(ValueError, match="divisible by 16"):
            quantize_weight_128x128(torch.randn(shape))


@pytest.mark.parametrize("rows", [1, 7, 13])
@pytest.mark.parametrize("width", [128, 160, 512])
def test_activation_groups_round_trip_with_the_rows_padded_to_four(rows, width):
    torch.manual_seed(1)
    x = torch.randn(rows, width, dtype=torch.bfloat16)
    x[-1] = 0  # an all-zero row decodes to zeros
    codes, scale = quantize_activation_1x128(x)
    padded = -(-rows // 4) * 4
    assert codes.shape == (padded, width) and codes.dtype == FP8_DTYPE
    assert scale.shape == (padded, _blocks(width)) and scale.stride() == (1, padded)
    assert not codes[rows:].view(torch.uint8).any() and (scale[rows:] == 1).all()
    restored = dequantize_activation_1x128(codes, scale, rows)
    assert torch.equal(restored[-1], torch.zeros(width))
    if rows > 1:
        assert F.cosine_similarity(restored[:-1].flatten(), x[:-1].float().flatten(), dim=0) > 0.999


@pytest.mark.parametrize("missing", [None, 2])
def test_side_by_side_gradients_quantize_as_their_concatenation(missing):
    torch.manual_seed(2)
    widths = (256, 128, 128, 256)
    parts = [None if i == missing else torch.randn(2, 7, w, dtype=torch.bfloat16) for i, w in enumerate(widths)]
    whole = torch.cat(
        [torch.zeros(2, 7, w, dtype=torch.bfloat16) if p is None else p for p, w in zip(parts, widths, strict=True)],
        -1,
    )
    codes, scale = quantize_concat_1x128(tuple(parts), widths, 14, torch.bfloat16)
    expected_codes, expected_scale = quantize_activation_1x128(whole)
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(scale, expected_scale)


def test_the_sign_of_a_zero_code_changes_no_gemm_output():
    """A negative value rounding to zero codes as -0 (as torch casts it): the GEMM's output is the one the +0 code gives,
    bit for bit, but for the sign of an output that is exactly zero. The kit's batch digests hash token ids and labels,
    never a GEMM output, and every op after the GEMM reads -0 as 0, so neither the digests nor a loss can move."""
    torch.manual_seed(0)
    x = torch.randn(64, 256)
    x[:, ::7] = -1.0e-9
    codes, scale = quantize_activation_1x128(x)
    negative_zero = codes.view(torch.uint8) == 0x80
    assert negative_zero[:, ::7].all()
    positive_zero = codes.view(torch.uint8).masked_fill(negative_zero, 0).view(FP8_DTYPE)
    weight = quantize_weight_128x128(torch.randn(128, 256))
    out = fp8.scaled_mm_blockwise(codes, scale, weight.qdata.t(), weight.scale_fwd, torch.float32, 64)
    plus = fp8.scaled_mm_blockwise(positive_zero, scale, weight.qdata.t(), weight.scale_fwd, torch.float32, 64)
    differ = out.view(torch.int32) != plus.view(torch.int32)
    assert torch.equal(out, plus) and (out[differ] == 0).all()


def test_a_packed_weights_slices_are_the_weights_quantized_alone():
    torch.manual_seed(3)
    widths = (256, 128, 128, 256)
    weights = [torch.randn(w, 512, dtype=torch.bfloat16) * 0.02 * (i + 1) for i, w in enumerate(widths)]
    packed = quantize_weight_128x128(torch.cat(weights))
    start = 0
    for weight, width in zip(weights, widths, strict=True):
        alone, part = quantize_weight_128x128(weight), packed.slice_rows(start, width)
        assert part.qdata.untyped_storage().data_ptr() == packed.qdata.untyped_storage().data_ptr()
        assert torch.equal(part.qdata.view(torch.uint8), alone.qdata.view(torch.uint8))
        assert torch.equal(part.scale_fwd, alone.scale_fwd) and torch.equal(part.scale_bwd, alone.scale_bwd)
        start += width
    with pytest.raises(ValueError, match="128-row blocks"):
        packed.slice_rows(64, 128)


def test_the_transpose_gives_the_column_major_operand():
    codes = quantize_weight_128x128(torch.randn(144, 272)).qdata
    transposed = fp8_transpose(codes)
    assert transposed.is_contiguous() and transposed.t().stride() == (1, 144)
    assert torch.equal(transposed.view(torch.uint8), codes.t().contiguous().view(torch.uint8))


def _dequantized_product(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``dequant(quant(x)) @ dequant(quant(W)).T`` in fp32, the reference both paths compute."""
    rows = x.reshape(-1, x.shape[-1])
    restored_x = dequantize_activation_1x128(*quantize_activation_1x128(rows), rows.shape[0])
    return restored_x @ dequantize_weight_128x128(quantize_weight_128x128(weight), torch.float32).t()


def test_the_fp8_linear_and_its_input_gradient_are_the_dequantized_products():
    torch.manual_seed(4)
    x = torch.randn(1, 13, 256, requires_grad=True)
    weight = torch.randn(384, 256) * 0.05
    out = frozen_fp8_linear(x, quantize_weight_128x128(weight))
    grad = torch.randn_like(out)
    out.backward(grad)
    torch.testing.assert_close(out.reshape(13, 384), _dequantized_product(x.detach(), weight), rtol=1e-6, atol=1e-6)
    restored_grad = dequantize_activation_1x128(*quantize_activation_1x128(grad), 13)
    expected_dx = restored_grad @ dequantize_weight_128x128(quantize_weight_128x128(weight), torch.float32)
    torch.testing.assert_close(x.grad.reshape(13, 256), expected_dx, rtol=1e-6, atol=1e-6)
    reference = x.detach().clone().requires_grad_()
    F.linear(reference, weight).backward(grad)
    assert F.cosine_similarity(out.flatten(), F.linear(x, weight).flatten(), dim=0) > 0.998
    assert F.cosine_similarity(x.grad.flatten(), reference.grad.flatten(), dim=0) > 0.998


def test_packed_fp8_linears_equal_the_single_ones_and_take_one_input_gradient():
    torch.manual_seed(5)
    widths = (256, 128, 128, 256)
    weights = [torch.randn(w, 256, dtype=torch.bfloat16) * 0.05 for w in widths]
    packed = quantize_weight_128x128(torch.cat(weights))
    slices = tuple(packed.slice_rows(s, w) for s, w in zip((0, 256, 384, 512), widths, strict=True))
    x = torch.randn(2, 7, 256, dtype=torch.bfloat16, requires_grad=True)
    single_x = x.detach().clone().requires_grad_()
    outs = packed_frozen_fp8_linears(x, packed, slices)
    singles = [frozen_fp8_linear(single_x, s) for s in slices]
    grads = [torch.randn_like(o) for o in outs]
    sum((o * g).sum() for o, g in zip(outs, grads, strict=True)).backward()
    sum((o * g).sum() for o, g in zip(singles, grads, strict=True)).backward()
    assert all(torch.equal(a, b) for a, b in zip(outs, singles, strict=True))
    # One input-gradient GEMM over the packed weight against four summed ones: equal up to the bf16 sums' rounding.
    torch.testing.assert_close(x.grad, single_x.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(("cache_tokens", "kept"), [(14, True), (13, False), (0, False)])
def test_a_run_of_few_enough_tokens_keeps_each_weights_transposed_codes(monkeypatch, packed, cache_tokens, kept):
    """A backward of 14 rows keeps the transposed codes of its first input gradient when the switch's value is at
    least 14, and transposes at every backward under it; the input gradients are the same bytes either way."""
    monkeypatch.setattr(fp8, "_TRANSPOSE_CACHE_TOKENS", cache_tokens)
    transposes = _spied(monkeypatch, "fp8_transpose")
    torch.manual_seed(6)
    widths = (256, 128, 128, 256)
    weight = quantize_weight_128x128(torch.cat([torch.randn(w, 256) * 0.05 for w in widths]))
    slices = tuple(weight.slice_rows(s, w) for s, w in zip((0, 256, 384, 512), widths, strict=True))
    x = torch.randn(2, 7, 256)
    grads, uncached = [], None
    for _ in range(3):
        leaf = x.clone().requires_grad_()
        outs = packed_frozen_fp8_linears(leaf, weight, slices) if packed else (frozen_fp8_linear(leaf, weight),)
        sum(o.sum() for o in outs).backward()
        grads.append(leaf.grad)
        if uncached is None:
            uncached = fp8.fp8_transpose(weight.qdata)
            transposes.pop()
    assert len(transposes) == (1 if kept else 3) and (weight.kept_transpose[0] is not None) == kept
    assert not any(s.kept_transpose for s in slices)
    if kept:
        assert torch.equal(weight.kept_transpose[0].view(torch.uint8), uncached.view(torch.uint8))
        assert dataclasses.replace(weight).kept_transpose == []  # a replaced weight decides afresh
    assert all(torch.equal(g, grads[0]) for g in grads)


@pytest.mark.parametrize("packed", [False, True])
def test_the_kept_transposes_are_priced_and_released_for_the_checkpointing_plan(monkeypatch, packed):
    """The kept codes count as the weight's codes' bytes (one copy for a packed weight, none for its slices); released,
    they count zero, the weight transposes at every later backward, and the input gradients stay the same bytes."""
    monkeypatch.setattr(fp8, "_TRANSPOSE_CACHE_TOKENS", 14)
    monkeypatch.setattr(fp8, "_weight_refs_keeping_transposes", [])
    transposes = _spied(monkeypatch, "fp8_transpose")
    torch.manual_seed(9)
    widths = (256, 128, 128, 256)
    weight = quantize_weight_128x128(torch.cat([torch.randn(w, 256) * 0.05 for w in widths]))
    slices = tuple(weight.slice_rows(s, w) for s, w in zip((0, 256, 384, 512), widths, strict=True))
    x = torch.randn(2, 7, 256)
    assert fp8.kept_transpose_bytes() == 0
    grads = []
    for step in range(3):
        leaf = x.clone().requires_grad_()
        outs = packed_frozen_fp8_linears(leaf, weight, slices) if packed else (frozen_fp8_linear(leaf, weight),)
        sum(o.sum() for o in outs).backward()
        grads.append(leaf.grad)
        if step == 0:
            assert fp8.kept_transpose_bytes() == weight.qdata.numel()
            assert fp8.release_kept_transposes() == weight.qdata.numel()
            assert fp8.kept_transpose_bytes() == 0 and weight.kept_transpose == [None]
            assert fp8.release_kept_transposes() == 0
    assert len(transposes) == 3  # the kept copy, then one per backward after the release
    assert all(torch.equal(g, grads[0]) for g in grads)


@pytest.mark.parametrize(("rows", "kept"), [((14, 15, 14), True), ((15, 14, 14), False)])
def test_the_first_input_gradient_decides_whether_the_transposed_codes_are_kept(monkeypatch, rows, kept):
    """The forward decides nothing; the weight's first backward decides once for the run (14 rows at a threshold of 14
    keep the codes, 15 do not), and later backwards of other row counts follow it, so the codes never appear after the
    first step; the input gradients equal those of a weight that transposes at every backward."""
    monkeypatch.setattr(fp8, "_TRANSPOSE_CACHE_TOKENS", 14)
    transposes = _spied(monkeypatch, "fp8_transpose")
    torch.manual_seed(7)
    weight = quantize_weight_128x128(torch.randn(384, 256) * 0.05)
    fresh = dataclasses.replace(weight)  # the same codes, an empty decision of its own
    fresh.kept_transpose.append(None)  # decided: transpose at every backward
    for step, count in enumerate(rows):
        x = torch.randn(count, 256)
        leaf, other = x.clone().requires_grad_(), x.clone().requires_grad_()
        out = frozen_fp8_linear(leaf, weight)
        assert step or weight.kept_transpose == [], "the forward must not decide"
        out.sum().backward()
        frozen_fp8_linear(other, fresh).sum().backward()
        assert torch.equal(leaf.grad, other.grad)
    assert (weight.kept_transpose[0] is not None) == kept
    assert len(transposes) == (1 if kept else 3) + 3  # this weight's, then the fresh weight's three


def _spied(monkeypatch, name: str) -> list[int]:
    """Calls of the real path's quantizer ``name`` made through the module, as every caller in it reaches it."""
    calls = []
    original = getattr(fp8, name)

    @functools.wraps(original)
    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(fp8, name, spy)
    return calls


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_emulation_is_the_product_of_the_rounded_operands_through_the_real_quantizers(monkeypatch, dtype):
    """emulate's output and input gradient: ``dequant(quant(x)) @ dequant(quant(W)).T`` and ``dequant(quant(dy)) @
    dequant(quant(W))`` in the model's dtype, within its rounding, from the same quantizer calls the FP8 path makes."""
    torch.manual_seed(6)
    activation_calls = _spied(monkeypatch, "quantize_activation_1x128")
    weight_calls = _spied(monkeypatch, "quantize_weight_128x128")
    weight = (torch.randn(384, 256) * 0.05).to(dtype)
    original = weight.clone()
    storage = weight.untyped_storage().data_ptr()
    round_weight_128x128_(weight)
    assert weight_calls == [1] and weight.dtype == dtype and weight.untyped_storage().data_ptr() == storage
    assert torch.equal(weight, dequantize_weight_128x128(quantize_weight_128x128(original), dtype))
    x = torch.randn(1, 13, 256, dtype=dtype, requires_grad=True)
    out = emulated_fp8_linear(x, weight)
    assert len(activation_calls) == 1
    grad = torch.randn_like(out)
    out.backward(grad)
    assert len(activation_calls) == 2
    tolerance = {"rtol": 1e-5, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 1e-2, "atol": 1e-2}
    torch.testing.assert_close(out.reshape(13, 384).float(), _dequantized_product(x.detach(), original), **tolerance)
    restored_grad = dequantize_activation_1x128(*quantize_activation_1x128(grad), 13)
    expected_dx = restored_grad @ dequantize_weight_128x128(quantize_weight_128x128(original), torch.float32)
    torch.testing.assert_close(x.grad.reshape(13, 256).float(), expected_dx, **tolerance)
    if dtype == torch.float32:  # the FP8 path's CPU GEMM computes the same products in fp32
        torch.testing.assert_close(out, frozen_fp8_linear(x, quantize_weight_128x128(original)), rtol=1e-6, atol=1e-6)


def test_the_packed_emulation_rounds_the_four_gradients_side_by_side():
    torch.manual_seed(7)
    widths = (256, 128, 128, 256)
    packed = torch.randn(sum(widths), 256) * 0.05
    round_weight_128x128_(packed)
    x = torch.randn(2, 7, 256, requires_grad=True)
    single_x = x.detach().clone().requires_grad_()
    outs = packed_emulated_fp8_linears(x, packed, widths)
    singles = [emulated_fp8_linear(single_x, w) for w in packed.split(widths)]
    grads = [torch.randn_like(o) for o in outs]
    sum((o * g).sum() for o, g in zip(outs, grads, strict=True)).backward()
    sum((o * g).sum() for o, g in zip(singles, grads, strict=True)).backward()
    assert all(torch.equal(a, b) for a, b in zip(outs, singles, strict=True))
    torch.testing.assert_close(x.grad, single_x.grad, rtol=1e-5, atol=1e-5)


def test_the_checkpointing_plan_keeps_the_fp8_gemm_as_it_keeps_a_matmul():
    """``aten._scaled_mm_v2`` (``F.scaled_mm``'s op) has the operands of ``aten.mm`` first, so the selective modes
    keep a frozen-base FP8 GEMM's output exactly where they would keep the bf16 one's."""
    a, b = torch.empty(4096, 6656, device="meta"), torch.empty(6656, 19968, device="meta")
    scaled = (a, b, [], [], [], [], [], [], None, torch.bfloat16)
    assert _matmul_widths(torch.ops.aten._scaled_mm_v2.default, scaled) == _matmul_widths(
        torch.ops.aten.mm.default, (a, b)
    )
    assert _matmul_widths(torch.ops.aten._scaled_mm_v2.default, scaled) == (6656, 19968)
    for mode in LayerCheckpointingMode:
        assert is_kept_matmul(_matmul_widths(torch.ops.aten._scaled_mm_v2.default, scaled), mode) == is_kept_matmul(
            (6656, 19968), mode
        )


_MARKER = "FROZEN_FP8_KERNEL_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels import frozen_fp8_linear as fp8
from halo.kernels import fused_lora_block as block
findings = []


def exact_findings(label, codes, expected_codes, scale, expected_scale):
    # The kernels round onto the E4M3 grid in fp32 themselves, so even the interpreter's cast is exact: codes and
    # scales equal the eager ones bit for bit.
    out = []
    if not torch.equal(scale, expected_scale):
        out.append(f"{label}: scales differ by {(scale - expected_scale).abs().max().item():.3g}")
    if not torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8)):
        out.append(f"{label}: {int((codes.view(torch.uint8) != expected_codes.view(torch.uint8)).sum())} codes differ")
    return out


torch.manual_seed(0)
for shape in ((256, 384), (144, 160)):
    weight = torch.randn(shape, dtype=torch.bfloat16)
    got, expected = fp8.quantize_weight_128x128(weight), fp8.quantize_weight_128x128_eager(weight)
    findings += exact_findings(f"weight {shape}", got.qdata, expected.qdata, got.scale_fwd, expected.scale_fwd)
    findings += [] if torch.equal(got.scale_bwd, expected.scale_bwd) else [f"weight {shape}: scale_bwd"]
for shape in ((13, 160), (16, 1024), (5, 6656)):
    x = torch.randn(shape, dtype=torch.bfloat16) * 3
    x[0, 3] = -1.0e-9  # rounds to zero: its code is -0, as torch casts it
    got, expected = fp8.quantize_activation_1x128(x), fp8.quantize_activation_1x128_eager(x)
    findings += exact_findings(f"rows {shape}", got[0], expected[0], got[1], expected[1])
widths = (256, 128, 128, 256)
parts = (torch.randn(2, 7, 256, dtype=torch.bfloat16), None, torch.randn(2, 7, 128, dtype=torch.bfloat16),
         torch.randn(2, 7, 256, dtype=torch.bfloat16))
whole = torch.cat([torch.zeros(2, 7, w, dtype=torch.bfloat16) if p is None else p for p, w in zip(parts, widths, strict=True)], -1)
got, expected = fp8.quantize_concat_1x128(parts, widths, 14, torch.bfloat16), fp8.quantize_activation_1x128(whole)
if not (torch.equal(got[0].view(torch.uint8), expected[0].view(torch.uint8)) and torch.equal(got[1], expected[1])):
    findings.append("concat kernel differs from the kernel on the concatenation")
codes = fp8.quantize_weight_128x128(torch.randn(144, 272)).qdata
if not torch.equal(fp8.fp8_transpose(codes).view(torch.uint8), codes.t().contiguous().view(torch.uint8)):
    findings.append("transpose")
# Every byte value, both sides of the word kernel's condition (N and K multiples of 4) and of its tiles dividing the
# matrix (the interpreter's 16-row x 4-word tiles): 32 x 16 and 16 x 32 bytes take the unmasked word kernel, 20 x 36
# and 52 x 4 the masked one with tiles cut at both edges, 6 x 10 the byte kernel.
for shape in ((32, 16), (16, 32), (20, 36), (36, 20), (4, 8), (52, 4), (6, 10)):
    raw = torch.randint(0, 256, shape, dtype=torch.uint8)
    got = fp8.fp8_transpose(raw.view(torch.float8_e4m3fn))
    if not (got.is_contiguous() and torch.equal(got.view(torch.uint8), raw.t().contiguous())):
        findings.append(f"transpose {shape}")
# A matrix that does not start on a 32-bit word (one byte into its storage) takes the byte kernel.
raw = torch.randint(0, 256, (17 * 16,), dtype=torch.uint8)[1:257].view(16, 16)
got = fp8.fp8_transpose(raw.view(torch.float8_e4m3fn))
if not torch.equal(got.view(torch.uint8), raw.t().contiguous()):
    findings.append("transpose of a matrix off a word boundary")


def epilogue_findings(label, fused, plain_out, args, grads):
    # The FP8 variant writes the bf16 kernel's own output, and as its 1x128 groups exactly the kernel quantizer's of
    # that output; its gradients are the bf16 kernel's.
    out = []
    *outs, codes, scale = fused
    if not all(torch.equal(a, b) for a, b in zip(outs, plain_out)):
        out.append(f"{label}: output differs from the bf16 kernel's")
    expected_codes, expected_scale = fp8.quantize_activation_1x128(outs[-1])
    if not (torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8)) and torch.equal(scale, expected_scale)):
        out.append(f"{label}: its groups differ from the quantizer's")
    if codes.requires_grad or scale.requires_grad:
        out.append(f"{label}: its groups carry a gradient")
    first = torch.autograd.grad(sum((o.float() * g).sum() for o, g in zip(outs, grads)), args)
    second = torch.autograd.grad(sum((o.float() * g).sum() for o, g in zip(plain_out, grads)), args)
    if not all(torch.equal(a, b) for a, b in zip(first, second)):
        out.append(f"{label}: gradients differ from the bf16 kernel's")
    return out


x = torch.randn(2, 7, 256, dtype=torch.bfloat16, requires_grad=True)
residual = torch.randn(2, 7, 256, dtype=torch.bfloat16, requires_grad=True)
w1, w2 = torch.randn(256, dtype=torch.bfloat16) * 0.1, torch.randn(256, dtype=torch.bfloat16) * 0.1
g = [torch.randn(2, 7, 256) for _ in range(2)]
findings += epilogue_findings("norm", block.centered_rms_norm_quant_fp8(x, w1, 1e-6),
                              [block.centered_rms_norm(x, w1, 1e-6)], (x,), g[:1])
findings += epilogue_findings("junction", block.norm_residual_add_norm_quant_fp8(x, residual, w1, 1e-8, w2, 1e-6),
                              block.norm_residual_add_norm(x, residual, w1, 1e-8, w2, 1e-6), (x, residual), g)
attn = torch.randn(2, 7, 640, dtype=torch.bfloat16, requires_grad=True)
gate = torch.randn(2, 7, 640, dtype=torch.bfloat16, requires_grad=True)
findings += epilogue_findings("gate", block.sigmoid_gate_quant_fp8(attn, gate), [block.sigmoid_gate(attn, gate)],
                              (attn, gate), [torch.randn(2, 7, 640)])
up = torch.randn(2, 7, 640, dtype=torch.bfloat16, requires_grad=True)
out, codes, scale = fp8.swiglu_fp8(gate, up)
expected = fp8.quantize_activation_1x128(out)
if not (torch.equal(codes.view(torch.uint8), expected[0].view(torch.uint8)) and torch.equal(scale, expected[1])):
    findings.append("swiglu: its groups differ from the quantizer's")
eager = F.silu(gate.float()) * up.float()
if not torch.allclose(out.float(), eager, rtol=2 ** -7, atol=1e-6):  # one bf16 rounding (truncation here)
    findings.append(f"swiglu: {(out.float() - eager).abs().max().item():.3g} from eager")
dout = torch.randn(2, 7, 640)
fused_grads = torch.autograd.grad((out.float() * dout).sum(), (gate, up))
eager_grads = torch.autograd.grad((eager * dout).sum(), (gate, up))
if not all(torch.allclose(a.float(), b.float(), rtol=2e-2, atol=2e-2) for a, b in zip(fused_grads, eager_grads)):
    findings.append("swiglu: gradients off eager's")
print(MARKER + "|".join(findings))
"""


def test_the_kernels_match_the_eager_references_under_the_interpreter():
    """Every Triton kernel of the FP8 path in a fresh process under Triton's interpreter: the quantizers equal to the
    eager ones bit for bit, the side-by-side quantizer and the transpose exact, and each
    fused epilogue's groups exactly the quantizer's of its own output, which and whose gradients are the bf16
    kernel's."""
    assert probe_findings(_PROBE.replace("MARKER", repr(_MARKER)), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
