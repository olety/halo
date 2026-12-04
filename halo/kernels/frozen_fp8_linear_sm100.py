"""Frozen base weights of a LoRA model as MXFP8 for Blackwell's block-scaled GEMM: E4M3 codes with one power-of-two
(E8M0) scale per 32 values along each GEMM's reduction, the scales in cuBLAS's 32_4_4 swizzle. A weight is quantized
once in 32x32 tiles, so the same codes decode identically along K (the forward) and along N (the input gradient);
activations and input gradients in 1x32 row groups. Both GEMMs run through ``F.scaled_mm`` with fp32 accumulation on
SM100 (on CPU, the dequantized operands in fp32)."""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.frozen_fp8_linear import FP8_DTYPE, FP8_E4M3_MAX, linear_output_dtype, on_e4m3_grid
from halo.kernels.lowp.deepgemm_cast_triton import ue8m0_scale

GROUP = 32  # MXFP8: one E8M0 scale per 32 values along the reduction
E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)
# cuBLAS's swizzled block-scale layout: 128 rows x 4 groups per 512-byte tile, tiles row-major over the scale matrix.
SWIZZLE_ROWS, SWIZZLE_GROUPS = 128, 4
_E8M0_ONE = 127  # the E8M0 code of 1.0, written into the swizzle's padding
_FP8_MAX = tl.constexpr(FP8_E4M3_MAX)
_INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
# The devices this path was measured on, by (major, minor) compute capability: the B200 (SM100) and the B300 (SM103),
# each through the kit's checks at 4096x5. Every other device keeps the bf16 path with a WARNING that the format is
# unmeasured there.
MEASURED_CAPABILITIES = ((10, 0), (10, 3))


# --- scales --------------------------------------------------------------------------------------------------------


def ue8m0_exponents(amax: torch.Tensor) -> torch.Tensor:
    """The E8M0 code (biased exponent, int32) of each group's decoding scale, ``ceil_to_power_of_two(amax / 448)``
    with the code clamped to [1, 254]: :func:`ue8m0_scale`'s rounding in torch ops. The division is tensor by tensor:
    torch divides by a scalar as a multiply by its rounded reciprocal."""
    bits = (amax.float() / torch.full_like(amax, FP8_E4M3_MAX, dtype=torch.float32)).view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return exponent.clamp(1, 254)


def _encode(values: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    """E4M3 codes of fp32 ``values`` divided by ``2 ** (exponents - 127)``, broadcast: an exact power-of-two scaling,
    then one round to nearest even."""
    inverse = ((254 - exponents) << 23).view(torch.float32)
    return (values * inverse).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(FP8_DTYPE)


def swizzled_scale_offset(row: int, group: int, groups: int) -> int:
    """The byte offset of the scale of ``(row, group)`` in the 32_4_4 swizzle of a ``[rows, groups]`` scale matrix."""
    tile = (row // SWIZZLE_ROWS) * triton.cdiv(groups, SWIZZLE_GROUPS) + group // SWIZZLE_GROUPS
    return tile * SWIZZLE_ROWS * SWIZZLE_GROUPS + (row % 32) * 16 + (row // 32 % 4) * 4 + group % SWIZZLE_GROUPS


def swizzled_scale_numel(rows: int, groups: int) -> int:
    return triton.cdiv(rows, SWIZZLE_ROWS) * SWIZZLE_ROWS * triton.cdiv(groups, SWIZZLE_GROUPS) * SWIZZLE_GROUPS


def swizzle_scales(exponents: torch.Tensor) -> torch.Tensor:
    """``[rows, groups]`` E8M0 codes as the flat uint8 32_4_4 swizzle ``F.scaled_mm`` reads, padded with 1.0."""
    rows, groups = exponents.shape
    row_tiles, group_tiles = triton.cdiv(rows, SWIZZLE_ROWS), triton.cdiv(groups, SWIZZLE_GROUPS)
    padded = torch.full(
        (row_tiles * SWIZZLE_ROWS, group_tiles * SWIZZLE_GROUPS), _E8M0_ONE, dtype=torch.uint8, device=exponents.device
    )
    padded[:rows, :groups] = exponents.to(torch.uint8)
    return padded.view(row_tiles, 4, 32, group_tiles, SWIZZLE_GROUPS).permute(0, 3, 2, 1, 4).reshape(-1)


def unswizzle_scales(swizzled: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
    """The ``[rows, groups]`` E8M0 codes (uint8) of :func:`swizzle_scales`'s layout."""
    row_tiles, group_tiles = triton.cdiv(rows, SWIZZLE_ROWS), triton.cdiv(groups, SWIZZLE_GROUPS)
    tiles = swizzled.view(torch.uint8).view(row_tiles, group_tiles, 32, 4, SWIZZLE_GROUPS).permute(0, 3, 2, 1, 4)
    return tiles.reshape(row_tiles * SWIZZLE_ROWS, group_tiles * SWIZZLE_GROUPS)[:rows, :groups]


def _as_e8m0(scales: torch.Tensor) -> torch.Tensor:
    return scales.view(E8M0_DTYPE) if E8M0_DTYPE is not None else scales


def _decode_scales(exponents: torch.Tensor) -> torch.Tensor:
    return (exponents.to(torch.int32) << 23).view(torch.float32)


# --- activations and input gradients: 1x32 row groups --------------------------------------------------------------


# The row stride stays specialized: Triton then knows each row start is 16-byte aligned and loads 128 bits per thread.
# Unspecialized, it loaded bf16 one element at a time and the pass ran at ~3.1 of 8 TB/s on a B200 (5.9 with it).
@triton.jit(do_not_specialize=["n_rows"])
def _quantize_rows_mx_kernel(
    x_ptr, q_ptr, scale_ptr, n_rows, width, stride_x, group_tiles, ROWS: tl.constexpr, BLOCK_K: tl.constexpr,
    EXACT_GRID: tl.constexpr,
):  # fmt: skip
    """``ROWS`` rows x ``BLOCK_K`` columns per program: codes row-major, each group's E8M0 code at its swizzled byte.
    On a GPU the fp32 -> E4M3 conversion is one hardware instruction (round to nearest even, keeps -0); under Triton's
    interpreter, whose cast drops the carry of a rounding across a power of two, ``EXACT_GRID`` rounds exactly first."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < width)
    x = tl.load(x_ptr + rows[:, None] * stride_x + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    groups = tl.reshape(x, (ROWS, BLOCK_K // 32, 32))
    scale, inverse = ue8m0_scale(tl.max(tl.abs(groups), axis=2), 0.0, _FP8_MAX)
    v = groups * inverse[:, :, None]
    if EXACT_GRID:
        v = on_e4m3_grid(v)
    codes = tl.clamp(v, -_FP8_MAX, _FP8_MAX).to(tl.float8e4nv)
    tl.store(q_ptr + rows[:, None] * width + cols[None, :], tl.reshape(codes, (ROWS, BLOCK_K)), mask=mask)
    group = tl.program_id(1).to(tl.int64) * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    exponent = ((scale.to(tl.int32, bitcast=True) >> 23) & 0xFF).to(tl.uint8)
    r, g = rows[:, None], group[None, :]
    offset = ((r // 128) * group_tiles + g // 4) * 512 + (r % 32) * 16 + (r // 32 % 4) * 4 + g % 4
    tl.store(scale_ptr + offset, exponent, mask=(r < n_rows) & (g < width // 32))


def _empty_scales(rows: int, groups: int, device: torch.device) -> torch.Tensor:
    """A swizzled scale buffer whose padding (rows past ``rows``, groups past ``groups``) already holds 1.0."""
    numel = swizzled_scale_numel(rows, groups)
    if rows % SWIZZLE_ROWS or groups % SWIZZLE_GROUPS:
        return torch.full((numel,), _E8M0_ONE, dtype=torch.uint8, device=device)
    return torch.empty((numel,), dtype=torch.uint8, device=device)


def quantize_activation_mx_eager(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = rows.shape
    groups = rows.float().view(m, k // GROUP, GROUP)
    exponents = ue8m0_exponents(groups.abs().amax(dim=-1))
    return _encode(groups, exponents[..., None]).view(m, k), _as_e8m0(swizzle_scales(exponents))


@torch.no_grad()
def quantize_activation_mx(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` (``[..., K]``, ``K`` a multiple of 32) as rows of 1x32 E4M3 groups: codes ``[M, K]`` and the E8M0
    decoding scales, flat in the 32_4_4 swizzle of ``[M, K / 32]``."""
    rows = x.reshape(-1, x.shape[-1])
    if rows.shape[1] % GROUP:
        raise ValueError(f"MXFP8 rows take a width divisible by {GROUP}, got {rows.shape[1]}")
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    if not (rows.is_cuda or _INTERPRETED):
        return quantize_activation_mx_eager(rows)
    (m, k), block_k, row_tile = rows.shape, 128, 32
    codes = torch.empty((m, k), device=rows.device, dtype=FP8_DTYPE)
    scales = _empty_scales(m, k // GROUP, rows.device)
    _quantize_rows_mx_kernel[(triton.cdiv(m, row_tile), triton.cdiv(k, block_k))](
        rows, codes, scales, m, k, rows.stride(0), triton.cdiv(k // GROUP, SWIZZLE_GROUPS), ROWS=row_tile,
        BLOCK_K=block_k, EXACT_GRID=_INTERPRETED, num_warps=4,
    )  # fmt: skip
    return codes, _as_e8m0(scales)


def dequantize_activation_mx(codes: torch.Tensor, scales: torch.Tensor, n_rows: int) -> torch.Tensor:
    """The fp32 ``[n_rows, K]`` values of :func:`quantize_activation_mx`'s output."""
    k = codes.shape[1]
    exponents = unswizzle_scales(scales, n_rows, k // GROUP)
    groups = codes[:n_rows].float().view(n_rows, k // GROUP, GROUP)
    return (groups * _decode_scales(exponents)[..., None]).view(n_rows, k)


# --- weights: 32x32 tiles ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MXFP8Weight:
    """A frozen ``[out_features, in_features]`` weight held once as E4M3 ``qdata`` (contiguous ``[N, K]``) with one
    E8M0 exponent per 32x32 tile (``tile_exponents`` ``[N / 32, K / 32]``) and the two swizzled scale layouts the
    GEMMs read: ``scale_fwd`` (rows N, groups along K) for ``x @ W.T`` and ``scale_bwd`` (rows K, groups along N) for
    ``dy @ W``, which reads ``qdata`` row-major: SM100's block-scaled GEMM takes either major, so no transposed copy."""

    qdata: torch.Tensor
    tile_exponents: torch.Tensor
    scale_fwd: torch.Tensor
    scale_bwd: torch.Tensor
    out_features: int
    in_features: int
    out_dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        held = (self.qdata, self.tile_exponents, self.scale_fwd, self.scale_bwd)
        return sum(t.numel() * t.element_size() for t in held)

    def slice_rows(self, start: int, width: int) -> MXFP8Weight:
        """Rows ``[start, start + width)`` of a packed weight, on 32-row tile boundaries: ``qdata`` a view of the
        packed storage, the slice's scales built from its tiles."""
        if start % GROUP or width % GROUP or start + width > self.out_features:
            raise ValueError(f"rows [{start}, {start + width}) of {self.out_features} are not 32-row tiles")
        tiles = self.tile_exponents[start // GROUP : (start + width) // GROUP]
        return _build_weight(self.qdata[start : start + width], tiles, self.out_dtype)


def _build_weight(qdata: torch.Tensor, tiles: torch.Tensor, out_dtype: torch.dtype) -> MXFP8Weight:
    n, k = qdata.shape
    return MXFP8Weight(
        qdata=qdata,
        tile_exponents=tiles,
        scale_fwd=_as_e8m0(swizzle_scales(tiles.repeat_interleave(GROUP, dim=0))),
        scale_bwd=_as_e8m0(swizzle_scales(tiles.t().repeat_interleave(GROUP, dim=0))),
        out_features=n,
        in_features=k,
        out_dtype=out_dtype,
    )


@torch.no_grad()
def quantize_weight_mx(weight: torch.Tensor) -> MXFP8Weight:
    """A frozen 2-D ``[N, K]`` weight (``N`` and ``K`` multiples of 32) as E4M3 codes with one power-of-two scale per
    32x32 tile. The caller frees the weight."""
    n, k = weight.shape
    if n % GROUP or k % GROUP:
        raise ValueError(f"MXFP8 weights take both dims divisible by {GROUP}, got ({n}, {k})")
    tiles = weight.detach().float().contiguous().view(n // GROUP, GROUP, k // GROUP, GROUP)
    exponents = ue8m0_exponents(tiles.abs().amax(dim=(1, 3)))
    qdata = _encode(tiles, exponents[:, None, :, None]).view(n, k)
    del tiles
    return _build_weight(qdata, exponents, weight.dtype)


def dequantize_weight_mx(weight: MXFP8Weight, dtype: torch.dtype | None = None) -> torch.Tensor:
    n, k = weight.out_features, weight.in_features
    tiles = weight.qdata.float().view(n // GROUP, GROUP, k // GROUP, GROUP)
    out = tiles * _decode_scales(weight.tile_exponents)[:, None, :, None]
    return out.view(n, k).to(dtype or weight.out_dtype)


# --- the GEMM ------------------------------------------------------------------------------------------------------


def scaled_mm_mx(
    a: torch.Tensor, a_scales: torch.Tensor, b: torch.Tensor, b_scales: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """``[M, N]`` in ``dtype``: 1x32-scaled ``a`` ``[M, K]`` times ``b`` ``[K, N]`` scaled per 32 along K (either
    major), accumulated in fp32 (cuBLASLt on CUDA; on CPU the same product of the dequantized operands)."""
    if a.is_cuda:
        return F.scaled_mm(
            a,
            b,
            scale_a=a_scales,
            scale_recipe_a=F.ScalingType.BlockWise1x32,
            scale_b=b_scales,
            scale_recipe_b=F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            output_dtype=dtype,
        )
    m, n = a.shape[0], b.shape[1]
    b_decoded = dequantize_activation_mx(b.t().contiguous(), b_scales, n)  # rows of b.T are b's columns
    with torch.autocast("cpu", enabled=False):
        return torch.mm(dequantize_activation_mx(a, a_scales, m), b_decoded.t()).to(dtype)


@functools.cache
def _startup_gemm_refusal(device: torch.device) -> str | None:
    """Once per device: a 256 x 256 x 256 MXFP8 forward (``W`` column-major) and input gradient (``W`` row-major)
    against the fp32 products of their decoded operands; why it failed, or None. A GPU or driver whose cuBLASLt refuses
    a layout or computes another product, or a quantizer kernel that does not compile, leaves the run in bf16 instead
    of failing or drifting mid-run. Autocast is off inside: the reference product stays fp32."""
    try:
        with torch.autocast(device.type, enabled=False):
            return _startup_gemm_mismatch(device)
    except Exception as error:  # any failure here refuses the format; it must not abort the first forward
        return f"its start-up GEMM failed ({type(error).__name__}: {str(error)[:160]})"


def _startup_gemm_mismatch(device: torch.device) -> str | None:
    generator = torch.Generator(device=device).manual_seed(0)
    x, dy = (torch.randn(256, 256, device=device, generator=generator, dtype=torch.bfloat16) for _ in range(2))
    weight = quantize_weight_mx(torch.randn(256, 256, device=device, generator=generator) * 0.05)
    decoded = dequantize_weight_mx(weight, torch.float32)
    checks = (
        (quantize_activation_mx(x), weight.qdata.t(), weight.scale_fwd, decoded.t()),
        (quantize_activation_mx(dy), weight.qdata, weight.scale_bwd, decoded),
    )
    for (codes, scales), b, b_scales, b_decoded in checks:
        out = scaled_mm_mx(codes, scales, b, b_scales, torch.bfloat16).float()
        expected = dequantize_activation_mx(codes, scales, 256) @ b_decoded
        if not torch.allclose(out, expected, rtol=1e-2, atol=1e-2 * expected.abs().max().item()):
            return "its start-up GEMM differs from the product of its decoded operands"
    return None


def mxfp8_refusal(device: torch.device) -> str | None:
    """Why the MXFP8 GEMM cannot run on ``device``, or None: on CUDA it needs a device it was measured on
    (:data:`MEASURED_CAPABILITIES`, the B200 and the B300), a torch with E8M0 scales and ``ScalingType.BlockWise1x32``, and a
    start-up GEMM in both operand layouts
    that matches its decoded fp32 product (:func:`_startup_gemm_refusal`); on CPU it runs dequantized in fp32."""
    if device.type == "cpu":
        return None
    if device.type != "cuda":
        return f"device {device.type} is neither CUDA nor CPU"
    index = device.index if device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(index)
    if (major, minor) not in MEASURED_CAPABILITIES:
        return f"SM{major}{minor}: MXFP8 is unmeasured on this device (measured on SM100 and SM103, the B200 and the B300, only)"
    scaling, swizzle = getattr(F, "ScalingType", None), getattr(F, "SwizzleType", None)
    if E8M0_DTYPE is None or not hasattr(scaling, "BlockWise1x32") or not hasattr(swizzle, "SWIZZLE_32_4_4"):
        return f"torch {torch.__version__} has no E8M0 dtype or 1x32 block scaling (32_4_4 swizzle) for F.scaled_mm"
    return _startup_gemm_refusal(torch.device("cuda", index))


class _FrozenMXLinear(torch.autograd.Function):
    """``x @ W.T`` for a frozen bias-free MXFP8 weight, forward and input gradient in MXFP8; saves no activation (the
    weight takes no gradient). ``x_codes``/``x_scales``, when given, are ``x``'s 1x32 groups, quantized once for every
    GEMM that reads ``x``."""

    @staticmethod
    def forward(ctx, x, x_codes, x_scales, weight: MXFP8Weight):
        if x_codes is None:
            x_codes, x_scales = quantize_activation_mx(x)
        ctx.weight, ctx.shape, ctx.x_dtype, ctx.dtype = weight, x.shape, x.dtype, linear_output_dtype(x)
        out = scaled_mm_mx(x_codes, x_scales, weight.qdata.t(), weight.scale_fwd, ctx.dtype)
        return out.view(*x.shape[:-1], weight.out_features)

    @staticmethod
    def backward(ctx, grad_out):
        weight = ctx.weight
        dy, dy_scales = quantize_activation_mx(grad_out)
        dx = scaled_mm_mx(dy, dy_scales, weight.qdata, weight.scale_bwd, ctx.dtype)
        return dx.to(ctx.x_dtype).view(ctx.shape), None, None, None


class _PackedFrozenMXLinears(torch.autograd.Function):
    """The packed frozen ``q | k | v | attention gate`` in MXFP8: one GEMM per output against row slices of the packed
    weight, and ONE input-gradient GEMM over the packed weight on the four gradients side by side (a missing one as
    zeros)."""

    @staticmethod
    def forward(ctx, x, x_codes, x_scales, packed: MXFP8Weight, slices: tuple[MXFP8Weight, ...]):
        if x_codes is None:
            x_codes, x_scales = quantize_activation_mx(x)
        dtype = linear_output_dtype(x)
        ctx.packed, ctx.widths, ctx.shape, ctx.x_dtype, ctx.dtype = (
            packed,
            tuple(s.out_features for s in slices),
            x.shape,
            x.dtype,
            dtype,
        )
        ctx.set_materialize_grads(False)  # an output without a gradient arrives as None and is written as zeros
        return tuple(
            scaled_mm_mx(x_codes, x_scales, s.qdata.t(), s.scale_fwd, dtype).view(*x.shape[:-1], s.out_features)
            for s in slices
        )

    @staticmethod
    def backward(ctx, *grads):
        rows = ctx.shape[:-1].numel()
        present = next(g for g in grads if g is not None)
        dy = torch.cat(
            [
                g.reshape(rows, w) if g is not None else present.new_zeros(rows, w)
                for g, w in zip(grads, ctx.widths, strict=True)
            ],
            dim=1,
        )
        dy, dy_scales = quantize_activation_mx(dy)
        dx = scaled_mm_mx(dy, dy_scales, ctx.packed.qdata, ctx.packed.scale_bwd, ctx.dtype)
        return dx.to(ctx.x_dtype).view(ctx.shape), None, None, None, None


def frozen_mx_linear(
    x: torch.Tensor, weight: MXFP8Weight, x_codes: torch.Tensor | None = None, x_scales: torch.Tensor | None = None
) -> torch.Tensor:
    return _FrozenMXLinear.apply(x, x_codes, x_scales, weight)


def packed_frozen_mx_linears(
    x: torch.Tensor,
    packed: MXFP8Weight,
    slices: tuple[MXFP8Weight, ...],
    x_codes: torch.Tensor | None = None,
    x_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    return _PackedFrozenMXLinears.apply(x, x_codes, x_scales, packed, slices)
