"""Frozen base weights of a LoRA model as FP8 E4M3 for Hopper's block-scaled GEMM: each weight quantized once in
128x128 blocks, activations and input gradients in 1x128 row groups, both GEMMs through ``F.scaled_mm`` with fp32
accumulation in the scale layouts torch 2.11 takes on SM90 (on CPU, the dequantized operands in fp32); and its
emulation on any device: the same rounding of both operands, then the GEMM in the model's dtype. The Triton kernels
follow the fused LoRA block's switch (``HALO_FUSED_LORA_BLOCK_KERNELS``) and run on CPU under ``TRITON_INTERPRET=1``."""

from __future__ import annotations

import os
import weakref
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag, env_non_negative_int
from halo.kernels.fused_glu import fused_glu_enabled

FP8_DTYPE = torch.float8_e4m3fn
FP8_E4M3_MAX = 448.0
BLOCK_SIZE = 128
# Floor on a block's largest magnitude, so 448 / amax stays finite; an all-zero block decodes with scale 1.
SCALE_MIN_AMAX = 1e-30
_FP8_MAX = tl.constexpr(FP8_E4M3_MAX)
_MIN_AMAX = tl.constexpr(SCALE_MIN_AMAX)
# 1.5 * 2^23: adding it to an fp32 under 2^22 and subtracting it again rounds to the nearest even integer.
_ROUND_TO_INTEGER = tl.constexpr(12582912.0)
# The fused LoRA block's kernel switch: ``0`` runs these quantizations as torch ops on CUDA too.
_KERNELS_ENABLED = env_flag("HALO_FUSED_LORA_BLOCK_KERNELS", True)
_INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
# Round to the E4M3 grid in fp32 before the cast only under the interpreter, whose cast drops the carry across a power
# of two; the GPU's cast (cvt.rn.satfinite) gives the same code for every fp32 within 448, -0 included (on an H200).
_EXACT_GRID = tl.constexpr(_INTERPRETED)
# On a run of at most this many tokens per forward a weight keeps the transposed codes of its first input gradient:
# the transposes cost the same at every token count (the whole frozen base, 25 GB of codes on Glimmer, each step), so
# they weigh most where the step is short and the activations leave memory free; 0 transposes at every backward.
TRANSPOSE_CACHE_SWITCH = "HALO_FUSED_LORA_BLOCK_FP8_TRANSPOSE_CACHE_TOKENS"
TRANSPOSE_CACHE_TOKENS_DEFAULT = 2048
_TRANSPOSE_CACHE_TOKENS = env_non_negative_int(TRANSPOSE_CACHE_SWITCH, TRANSPOSE_CACHE_TOKENS_DEFAULT)


def _kernels_apply(t: torch.Tensor) -> bool:
    return _KERNELS_ENABLED and (t.is_cuda or _INTERPRETED)


def _round_up(n: int, multiple: int) -> int:
    return triton.cdiv(n, multiple) * multiple


def blockwise_fp8_refusal(device: torch.device) -> str | None:
    """Why the block-scaled FP8 GEMM cannot run on ``device``, or None: on CUDA it needs SM90 (H100, H200) and CUDA
    12.9 or later; on CPU it runs dequantized in fp32."""
    if device.type == "cpu":
        return None
    if device.type != "cuda":
        return f"device {device.type} is neither CUDA nor CPU"
    major, minor = torch.cuda.get_device_capability(device)
    if major != 9:
        return f"SM{major}{minor}: torch's 1x128 x 128x128 block-scaled GEMM runs on SM90 (H100, H200) only"
    if tuple(int(part) for part in (torch.version.cuda or "0.0").split(".")[:2]) < (12, 9):
        return f"CUDA {torch.version.cuda}: the block-scaled GEMM needs cuBLASLt from CUDA 12.9"
    return None


def _scaled_mm_block_scales(decode: torch.Tensor) -> torch.Tensor:
    """A ``[outer_blocks, inner_blocks]`` fp32 scale matrix as ``scaled_mm`` takes a 128x128 operand's on SM90:
    ``[round_up(inner_blocks, 4), outer_blocks]``, stride ``(1, round_up(inner_blocks, 4))``, the tail zero."""
    pad = (-decode.shape[1]) % 4
    return F.pad(decode.to(torch.float32).contiguous(), (0, pad)).t()


@dataclass(frozen=True)
class FrozenFP8Weight:
    """A frozen ``[out_features, in_features]`` weight held once as E4M3 ``qdata`` (contiguous ``[N, K]``) with its
    128x128 decoding scales laid out for both GEMMs: ``scale_fwd`` ``[round_up(KB, 4), NB]`` for ``x @ W.T`` and
    ``scale_bwd`` ``[round_up(NB, 4), KB]`` for ``dy @ W`` (``KB``, ``NB``: the 128-blocks along K and N).
    ``kept_transpose`` holds the contiguous ``[K, N]`` codes once the first input gradient kept them
    (:func:`input_gradient_codes`)."""

    qdata: torch.Tensor
    scale_fwd: torch.Tensor
    scale_bwd: torch.Tensor
    out_features: int
    in_features: int
    out_dtype: torch.dtype
    # Empty until the first input gradient decides: then ``[codes]`` (kept) or ``[None]`` (transpose at every backward).
    # Not an init field, so ``dataclasses.replace`` gives the new weight an empty list of its own.
    kept_transpose: list[torch.Tensor | None] = field(default_factory=list, init=False, compare=False, repr=False)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.qdata, self.scale_fwd, self.scale_bwd))

    def slice_rows(self, start: int, width: int) -> FrozenFP8Weight:
        """Rows ``[start, start + width)`` of a packed weight, on 128-row block boundaries: ``qdata`` and ``scale_fwd``
        are views of the packed storage, ``scale_bwd`` a copy of the slice's scales."""
        if start % BLOCK_SIZE or width % BLOCK_SIZE or start + width > self.out_features:
            raise ValueError(f"rows [{start}, {start + width}) of {self.out_features} are not 128-row blocks")
        blocks = slice(start // BLOCK_SIZE, (start + width) // BLOCK_SIZE)
        scale_fwd = self.scale_fwd[:, blocks]
        k_blocks = triton.cdiv(self.in_features, BLOCK_SIZE)
        return FrozenFP8Weight(
            qdata=self.qdata[start : start + width],
            scale_fwd=scale_fwd,
            scale_bwd=_scaled_mm_block_scales(scale_fwd[:k_blocks]),
            out_features=width,
            in_features=self.in_features,
            out_dtype=self.out_dtype,
        )


# --- quantization --------------------------------------------------------------------------------------------------


@triton.jit
def on_e4m3_grid(v):
    """``v`` (fp32, within 448) rounded to the nearest even E4M3 value in exact fp32 steps, so the cast that follows
    is exact: Triton's interpreter casts with the carry of a rounding across a power of two dropped (125 to 64).
    Applied under the interpreter only (``_EXACT_GRID``)."""
    bits = v.to(tl.int32, bitcast=True)
    exponent = tl.maximum(((bits >> 23) & 0xFF) - 127, -6)  # subnormals: 2^-6's spacing
    up = ((130 - exponent) << 23).to(tl.float32, bitcast=True)  # 2^(3 - exponent): three mantissa bits
    down = ((124 + exponent) << 23).to(tl.float32, bitcast=True)
    magnitude = ((tl.abs(v) * up + _ROUND_TO_INTEGER) - _ROUND_TO_INTEGER) * down
    # The sign bit copied, not negated: Triton lowers ``-x`` as ``0 - x``, which turns a negative value rounding to zero
    # into +0 where torch's cast gives -0.
    return (magnitude.to(tl.int32, bitcast=True) | ((bits >> 31) << 31)).to(tl.float32, bitcast=True)


@triton.jit
def quantize_row_groups(vals):
    """``[groups, 128]`` fp32 values to E4M3 codes and one fp32 decoding scale per group (``value ~ code * scale``),
    as :func:`quantize_activation_1x128_eager` computes them."""
    amax = tl.max(tl.abs(vals), axis=1)
    safe = tl.maximum(amax, _MIN_AMAX)
    decode = tl.where(amax == 0.0, 1.0, tl.math.div_rn(safe, _FP8_MAX))
    encode = tl.where(amax == 0.0, 0.0, tl.math.div_rn(tl.zeros_like(safe) + _FP8_MAX, safe))
    scaled = vals * encode[:, None]
    codes = tl.clamp(on_e4m3_grid(scaled) if _EXACT_GRID else scaled, -_FP8_MAX, _FP8_MAX).to(tl.float8e4nv)
    return codes, decode


def _encode(blocks: torch.Tensor, amax: torch.Tensor, scale_shape) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 codes of fp32 ``blocks`` and the decoding scales, from each block's ``amax`` (the eager form of
    :func:`quantize_row_groups`)."""
    safe = amax.clamp(min=SCALE_MIN_AMAX)
    decode = torch.where(amax == 0, torch.ones_like(amax), safe / FP8_E4M3_MAX)
    # A tensor over a tensor: torch takes ``448 / safe`` as ``safe.reciprocal() * 448``, two roundings, and a code on
    # an E4M3 tie (common with bf16 inputs) would then fall the other way than in the kernels' IEEE division.
    encode = torch.where(amax == 0, torch.zeros_like(amax), torch.full_like(safe, FP8_E4M3_MAX) / safe)
    codes = (blocks * encode.view(scale_shape)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(FP8_DTYPE)
    return codes, decode


@triton.jit(do_not_specialize=["n_rows", "k", "stride_n", "stride_k", "k_blocks4", "n_blocks4"])
def _quantize_weight_kernel(
    w_ptr, q_ptr, scale_fwd_ptr, scale_bwd_ptr, n_rows, k, stride_n, stride_k, k_blocks4, n_blocks4,
    ROW_CHUNK: tl.constexpr,
):  # fmt: skip
    """One 128x128 block per program, read twice (its amax, then its codes) in row chunks."""
    nb = tl.program_id(0).to(tl.int64)
    kb = tl.program_id(1).to(tl.int64)
    cols = kb * 128 + tl.arange(0, 128)
    amax = tl.zeros((), dtype=tl.float32)
    for chunk in tl.static_range(128 // ROW_CHUNK):
        rows = nb * 128 + chunk * ROW_CHUNK + tl.arange(0, ROW_CHUNK)
        mask = (rows[:, None] < n_rows) & (cols[None, :] < k)
        tile = tl.load(w_ptr + rows[:, None] * stride_n + cols[None, :] * stride_k, mask=mask, other=0.0)
        amax = tl.maximum(amax, tl.max(tl.max(tl.abs(tile.to(tl.float32)), axis=1), axis=0))
    safe = tl.maximum(amax, _MIN_AMAX)
    decode = tl.where(amax == 0.0, 1.0, tl.math.div_rn(safe, _FP8_MAX))
    encode = tl.where(amax == 0.0, 0.0, tl.math.div_rn(tl.zeros_like(safe) + _FP8_MAX, safe))
    tl.store(scale_fwd_ptr + nb * k_blocks4 + kb, decode)  # [NB, KB4] row-major: scale_fwd is its transpose
    tl.store(scale_bwd_ptr + kb * n_blocks4 + nb, decode)  # [KB, NB4] row-major: scale_bwd is its transpose
    for chunk in tl.static_range(128 // ROW_CHUNK):
        rows = nb * 128 + chunk * ROW_CHUNK + tl.arange(0, ROW_CHUNK)
        mask = (rows[:, None] < n_rows) & (cols[None, :] < k)
        tile = tl.load(w_ptr + rows[:, None] * stride_n + cols[None, :] * stride_k, mask=mask, other=0.0)
        scaled = tile.to(tl.float32) * encode
        codes = tl.clamp(on_e4m3_grid(scaled) if _EXACT_GRID else scaled, -_FP8_MAX, _FP8_MAX).to(tl.float8e4nv)
        tl.store(q_ptr + rows[:, None] * k + cols[None, :], codes, mask=mask)


def quantize_weight_128x128_eager(weight: torch.Tensor) -> FrozenFP8Weight:
    n, k = weight.shape
    nb, kb = triton.cdiv(n, BLOCK_SIZE), triton.cdiv(k, BLOCK_SIZE)
    w32 = F.pad(weight.detach().to(torch.float32), (0, kb * BLOCK_SIZE - k, 0, nb * BLOCK_SIZE - n))
    blocks = w32.view(nb, BLOCK_SIZE, kb, BLOCK_SIZE)
    codes, decode = _encode(blocks, blocks.abs().amax(dim=(1, 3)), (nb, 1, kb, 1))
    return FrozenFP8Weight(
        qdata=codes.view(nb * BLOCK_SIZE, kb * BLOCK_SIZE)[:n, :k].contiguous(),
        scale_fwd=_scaled_mm_block_scales(decode),
        scale_bwd=_scaled_mm_block_scales(decode.t()),
        out_features=n,
        in_features=k,
        out_dtype=weight.dtype,
    )


@torch.no_grad()
def quantize_weight_128x128(weight: torch.Tensor) -> FrozenFP8Weight:
    """A frozen 2-D ``[N, K]`` weight (``N`` and ``K`` multiples of 16, cuBLASLt's FP8 alignment) as 128x128
    block-scaled E4M3; edge blocks may be partial. The caller frees the weight."""
    n, k = weight.shape
    if n % 16 or k % 16:
        raise ValueError(f"FP8 scaled_mm needs both weight dims divisible by 16, got ({n}, {k})")
    if not _kernels_apply(weight):
        return quantize_weight_128x128_eager(weight)
    nb, kb = triton.cdiv(n, BLOCK_SIZE), triton.cdiv(k, BLOCK_SIZE)
    qdata = torch.empty((n, k), device=weight.device, dtype=FP8_DTYPE)
    scale_fwd = torch.zeros((nb, _round_up(kb, 4)), device=weight.device, dtype=torch.float32)
    scale_bwd = torch.zeros((kb, _round_up(nb, 4)), device=weight.device, dtype=torch.float32)
    _quantize_weight_kernel[(nb, kb)](
        weight, qdata, scale_fwd, scale_bwd, n, k, weight.stride(0), weight.stride(1), scale_fwd.shape[1],
        scale_bwd.shape[1], ROW_CHUNK=16, num_warps=4 if _INTERPRETED else 8,
    )  # fmt: skip
    return FrozenFP8Weight(qdata, scale_fwd.t(), scale_bwd.t(), n, k, weight.dtype)


def dequantize_weight_128x128(weight: FrozenFP8Weight, dtype: torch.dtype | None = None) -> torch.Tensor:
    n, k = weight.out_features, weight.in_features
    nb, kb = triton.cdiv(n, BLOCK_SIZE), triton.cdiv(k, BLOCK_SIZE)
    codes = F.pad(weight.qdata.to(torch.float32), (0, kb * BLOCK_SIZE - k, 0, nb * BLOCK_SIZE - n))
    scale = weight.scale_fwd[:kb, :nb].t()
    out = (codes.view(nb, BLOCK_SIZE, kb, BLOCK_SIZE) * scale[:, None, :, None]).view(nb * BLOCK_SIZE, -1)
    return out[:n, :k].to(dtype or weight.out_dtype).contiguous()


def empty_fp8_rows(n_rows: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """``(codes, scale_t)`` for ``n_rows`` rows of 1x128 groups: codes ``[M, width]`` and the scales transposed,
    ``[KB, M]``, with ``M`` the rows rounded up to 4 (the scales' 16-byte stride); the padding rows encode zero."""
    m_pad = _round_up(n_rows, 4)
    codes = torch.empty((m_pad, width), device=device, dtype=FP8_DTYPE)
    scale_t = torch.empty((triton.cdiv(width, BLOCK_SIZE), m_pad), device=device, dtype=torch.float32)
    if m_pad != n_rows:
        codes[n_rows:].zero_()
        scale_t[:, n_rows:].fill_(1.0)
    return codes, scale_t


# The row strides of the per-step kernels stay specialized: their divisibility by 16 lets Triton prove that each row
# starts on 16 bytes and move 8 bf16 values at once; unspecialized, every value moved alone.
@triton.jit(do_not_specialize=["n_rows", "m_pad"])
def _quantize_rows_kernel(
    x_ptr, q_ptr, scale_t_ptr, n_rows, m_pad, width, stride_x, k_blocks,
    BLOCK_K: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    groups = tl.program_id(1).to(tl.int64) * (BLOCK_K // 128) + tl.arange(0, BLOCK_K // 128)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < width) & (row < n_rows)
        vals = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        codes, decode = quantize_row_groups(tl.reshape(vals, (BLOCK_K // 128, 128)))
        tl.store(q_ptr + row * width + cols, tl.reshape(codes, (BLOCK_K,)), mask=mask)
        tl.store(scale_t_ptr + groups * m_pad + row, decode, mask=(groups < k_blocks) & (row < n_rows))


def quantize_activation_1x128_eager(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = rows.shape
    kb = triton.cdiv(k, BLOCK_SIZE)
    blocks = F.pad(rows.to(torch.float32), (0, kb * BLOCK_SIZE - k)).view(m, kb, BLOCK_SIZE)
    codes, decode = _encode(blocks, blocks.abs().amax(dim=-1), (m, kb, 1))
    qdata, scale_t = empty_fp8_rows(m, k, rows.device)
    qdata[:m] = codes.view(m, -1)[:, :k]
    scale_t[:, :m] = decode.t()
    return qdata, scale_t.t()


@torch.no_grad()
def quantize_activation_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` (``[..., K]``) as rows of 1x128 E4M3 groups: codes ``[M, K]`` and fp32 decoding scales ``[M, KB]`` with
    stride ``(1, M)``, the layout ``scaled_mm``'s BlockWise1x128 operand takes; ``M`` is the row count rounded up
    to 4, the extra rows zero."""
    rows = x.reshape(-1, x.shape[-1])
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    if not _kernels_apply(rows):
        return quantize_activation_1x128_eager(rows)
    # 1,024 columns x 4 rows a program: 2.9-3.1 TB/s at 16,384 rows on an H200 against 2.4-2.5 with 512 columns
    (m, k), block_k, row_tile = rows.shape, 1024, 4
    qdata, scale_t = empty_fp8_rows(m, k, rows.device)
    _quantize_rows_kernel[(triton.cdiv(m, row_tile), triton.cdiv(k, block_k))](
        rows, qdata, scale_t, m, scale_t.shape[1], k, rows.stride(0), scale_t.shape[0], BLOCK_K=block_k,
        ROWS=row_tile, num_warps=4,
    )  # fmt: skip
    return qdata, scale_t.t()


def dequantize_activation_1x128(qdata: torch.Tensor, scale: torch.Tensor, n_rows: int) -> torch.Tensor:
    """The fp32 ``[n_rows, K]`` values of :func:`quantize_activation_1x128`'s output."""
    k = qdata.shape[1]
    kb = triton.cdiv(k, BLOCK_SIZE)
    codes = F.pad(qdata[:n_rows].to(torch.float32), (0, kb * BLOCK_SIZE - k)).view(n_rows, kb, BLOCK_SIZE)
    return (codes * scale[:n_rows, :kb, None]).view(n_rows, -1)[:, :k]


@triton.jit
def _quantize_concat_part(src_ptr, stride, col0, q_ptr, scale_t_ptr, row0, block, n_rows, m_pad, width,
                          HAS_SRC: tl.constexpr, ROWS: tl.constexpr):  # fmt: skip
    d = tl.arange(0, 128)
    for r in tl.static_range(ROWS):
        row = row0 + r
        if HAS_SRC:
            vals = tl.load(src_ptr + row * stride + col0 + d, mask=row < n_rows, other=0.0).to(tl.float32)
        else:
            vals = tl.zeros((128,), dtype=tl.float32)
        codes, decode = quantize_row_groups(tl.reshape(vals, (1, 128)))
        tl.store(q_ptr + row * width + block * 128 + d, tl.reshape(codes, (128,)), mask=row < n_rows)
        tl.store(scale_t_ptr + block * m_pad + row + tl.arange(0, 1), decode, mask=row < n_rows)


@triton.jit(do_not_specialize=["n_rows", "m_pad"])
def _quantize_concat_kernel(
    p0, p1, p2, p3, q_ptr, scale_t_ptr, n_rows, m_pad, w0, w1, w2, width, s0, s1, s2, s3,
    HAS_0: tl.constexpr, HAS_1: tl.constexpr, HAS_2: tl.constexpr, HAS_3: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    block = tl.program_id(1).to(tl.int64)
    col = block * 128
    if col < w0:
        _quantize_concat_part(p0, s0, col, q_ptr, scale_t_ptr, row0, block, n_rows, m_pad, width, HAS_0, ROWS)
    elif col < w0 + w1:
        _quantize_concat_part(p1, s1, col - w0, q_ptr, scale_t_ptr, row0, block, n_rows, m_pad, width, HAS_1, ROWS)
    elif col < w0 + w1 + w2:
        _quantize_concat_part(
            p2, s2, col - w0 - w1, q_ptr, scale_t_ptr, row0, block, n_rows, m_pad, width, HAS_2, ROWS
        )
    else:
        _quantize_concat_part(
            p3, s3, col - w0 - w1 - w2, q_ptr, scale_t_ptr, row0, block, n_rows, m_pad, width, HAS_3, ROWS
        )


def quantize_concat_1x128(
    parts: tuple[torch.Tensor | None, ...], widths: tuple[int, ...], n_rows: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`quantize_activation_1x128` of the four ``[..., width_i]`` gradients side by side (a None part is zeros),
    without the concatenation: each width is a multiple of 128, so no group straddles two parts."""
    if len(parts) != 4 or any(w % BLOCK_SIZE for w in widths):
        raise ValueError(f"four parts of 128-multiple widths, got {len(parts)} of {widths}")
    rows = [None if p is None else p.reshape(n_rows, w) for p, w in zip(parts, widths, strict=True)]
    rows = [r if r is None or r.stride(-1) == 1 else r.contiguous() for r in rows]
    present = [r for r in rows if r is not None]
    if not present or not _kernels_apply(present[0]) or any(r.dtype != present[0].dtype for r in present):
        device = present[0].device if present else torch.device("cpu")
        whole = [
            torch.zeros((n_rows, w), device=device, dtype=dtype) if r is None else r
            for r, w in zip(rows, widths, strict=True)
        ]
        return quantize_activation_1x128(torch.cat(whole, dim=1))
    width = sum(widths)
    qdata, scale_t = empty_fp8_rows(n_rows, width, present[0].device)
    pointers = [present[0] if r is None else r for r in rows]
    row_tile = 8
    _quantize_concat_kernel[(triton.cdiv(n_rows, row_tile), width // BLOCK_SIZE)](
        *pointers, qdata, scale_t, n_rows, scale_t.shape[1], *widths[:3], width,
        *(0 if r is None else r.stride(0) for r in rows),
        HAS_0=rows[0] is not None, HAS_1=rows[1] is not None, HAS_2=rows[2] is not None, HAS_3=rows[3] is not None,
        ROWS=row_tile, num_warps=4,
    )  # fmt: skip
    return qdata, scale_t.t()


@triton.jit(do_not_specialize=["n", "k"])
def _transpose_bytes_kernel(src_ptr, dst_ptr, n, k, BLOCK: tl.constexpr):
    rn = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    rk = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tile = tl.load(src_ptr + rn[:, None] * k + rk[None, :], mask=(rn[:, None] < n) & (rk[None, :] < k), other=0)
    tl.store(dst_ptr + rk[:, None] * n + rn[None, :], tl.trans(tile), mask=(rk[:, None] < k) & (rn[None, :] < n))


@triton.jit
def _transpose_words_kernel(
    src_ptr, dst_ptr, n, n_words, k_words, BN: tl.constexpr, BKW: tl.constexpr, EVEN: tl.constexpr
):
    """The byte transpose of a ``[N, K]`` matrix read and written as 32-bit words: ``src`` is ``[N, K / 4]`` words,
    ``dst`` ``[K, N / 4]``. Each 4x4 byte block moves in registers (byte ``i`` of output word ``(4 kw + j, nw)`` is
    byte ``j`` of input word ``(4 nw + i, kw)``), then the tile of words is transposed. ``EVEN`` (the tiles divide the
    matrix) drops the masks; the word counts stay specialized, since their alignment is what lets each thread move 16
    bytes at once (masked, or with the counts unspecialized, it measured slower than the byte kernel)."""
    n0 = tl.program_id(0).to(tl.int64) * BN
    kw = tl.program_id(1).to(tl.int64) * BKW + tl.arange(0, BKW)
    rn = n0 + tl.arange(0, BN)
    src = src_ptr + rn[:, None] * k_words + kw[None, :]
    words = tl.load(src) if EVEN else tl.load(src, mask=(rn[:, None] < n) & (kw[None, :] < k_words))
    blocks = tl.reshape(words, (BN // 4, 4, BKW))  # (output word column, its byte i, input word column)
    shift = (tl.arange(0, 4) * 8)[None, :, None]
    nw = n0 // 4 + tl.arange(0, BN // 4)
    for j in tl.static_range(4):
        # the bytes of the four words are disjoint, so their sum is their bitwise or
        packed = tl.trans(tl.sum(((blocks >> (8 * j)) & 0xFF) << shift, axis=1))
        dst = dst_ptr + (4 * kw[:, None] + j) * n_words + nw[None, :]
        if EVEN:
            tl.store(dst, packed)
        else:
            tl.store(dst, packed, mask=(kw[:, None] < k_words) & (nw[None, :] < n_words))


def fp8_transpose(qdata: torch.Tensor) -> torch.Tensor:
    """A contiguous ``[N, K]`` E4M3 matrix as a contiguous ``[K, N]`` copy, whose ``.t()`` is the column-major
    ``[N, K]`` operand the input-gradient GEMM takes. Byte for byte the same copy in every form; with ``N`` and ``K``
    multiples of 4 (every FP8 weight: :func:`quantize_weight_128x128` takes multiples of 16) it moves 32-bit words:
    on an H200 at Glimmer's weights 2.3-3.6 TB/s against the byte kernel's 1.2-1.3, 2.7x over a step's transposes."""
    if not _kernels_apply(qdata):
        return qdata.t().contiguous()
    n, k = qdata.shape
    out = torch.empty((k, n), device=qdata.device, dtype=torch.uint8)
    # 32-bit words need the matrix to start on a word: a weight's codes do (fresh, or 128-row slices of a fresh one)
    if n % 4 == 0 and k % 4 == 0 and qdata.is_contiguous() and qdata.data_ptr() % 4 == 0:
        block_n, block_kw = (16, 4) if _INTERPRETED else (128, 32)
        _transpose_words_kernel[(triton.cdiv(n, block_n), triton.cdiv(k // 4, block_kw))](
            qdata.view(torch.uint8).view(torch.int32), out.view(torch.int32), n, n // 4, k // 4, BN=block_n,
            BKW=block_kw, EVEN=n % block_n == 0 and (k // 4) % block_kw == 0, num_warps=4,
        )  # fmt: skip
        return out.view(qdata.dtype)
    block = 64 if _INTERPRETED else 128
    _transpose_bytes_kernel[(triton.cdiv(n, block), triton.cdiv(k, block))](
        qdata.view(torch.uint8), out, n, k, BLOCK=block, num_warps=4 if _INTERPRETED else 8
    )
    return out.view(qdata.dtype)


def input_gradient_codes(weight: FrozenFP8Weight, rows: int) -> torch.Tensor:
    """The column-major ``[N, K]`` operand of ``dy @ W`` for an input gradient of ``rows`` tokens: the weight's codes
    transposed by :func:`fp8_transpose`. The weight's FIRST input gradient decides, once: at most
    ``HALO_FUSED_LORA_BLOCK_FP8_TRANSPOSE_CACHE_TOKENS`` rows keeps its transposed codes for every later backward, more
    transposes at every backward. So the kept codes are made in the first step's backward, before the checkpointing
    plan measures the step it prices (step 2), whatever later steps' token counts are. The frozen codes never change,
    and autograd runs this backward on the stream that made them. The same bytes either way."""
    if weight.kept_transpose:
        kept = weight.kept_transpose[0]
        return (kept if kept is not None else fp8_transpose(weight.qdata)).t()
    transposed = fp8_transpose(weight.qdata)
    keep = rows <= _TRANSPOSE_CACHE_TOKENS
    weight.kept_transpose.append(transposed if keep else None)
    if keep:
        _weight_refs_keeping_transposes.append(weakref.ref(weight))
    return transposed.t()


# The weights that keep transposed codes, so the checkpointing plan can price them at the step it measures and release
# them where they would change its plan.
_weight_refs_keeping_transposes: list[weakref.ref[FrozenFP8Weight]] = []


def _weights_keeping_transposes() -> list[FrozenFP8Weight]:
    return [weight for ref in _weight_refs_keeping_transposes if (weight := ref()) is not None]


def kept_transpose_bytes() -> int:
    """The bytes of transposed codes this process's weights keep (:func:`input_gradient_codes`): resident memory from
    the first step's backward on."""
    return sum(t.nbytes for w in _weights_keeping_transposes() if (t := w.kept_transpose[0]) is not None)


def release_kept_transposes() -> int:
    """Drop every kept copy, so every later backward transposes again (the same bytes); the bytes released."""
    released = kept_transpose_bytes()
    for weight in _weights_keeping_transposes():
        weight.kept_transpose[0] = None
    _weight_refs_keeping_transposes.clear()
    return released


# --- the GEMM and its autograd -------------------------------------------------------------------------------------


def scaled_mm_blockwise(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_col: torch.Tensor,
    w_scale: torch.Tensor,
    dtype: torch.dtype,
    rows: int,
) -> torch.Tensor:
    """``[rows, N]`` in ``dtype``: 1x128-scaled ``x_fp8`` ``[M, K]`` times the 128x128-scaled column-major ``w_col``
    ``[K, N]``, accumulated in fp32 (cuBLASLt on CUDA; on CPU the same product of the dequantized operands)."""
    if x_fp8.is_cuda:
        out = F.scaled_mm(
            x_fp8,
            w_col,
            scale_a=x_scale,
            scale_recipe_a=F.ScalingType.BlockWise1x128,
            scale_b=w_scale,
            scale_recipe_b=F.ScalingType.BlockWise128x128,
            swizzle_a=F.SwizzleType.NO_SWIZZLE,
            swizzle_b=F.SwizzleType.NO_SWIZZLE,
            output_dtype=dtype,
            use_fast_accum=False,  # fp32 accumulation; cuBLASLt refuses fast accumulation with block scales on SM90
        )
        return out[:rows]
    k, n = w_col.shape
    kb, nb = triton.cdiv(k, BLOCK_SIZE), triton.cdiv(n, BLOCK_SIZE)
    codes = F.pad(w_col.to(torch.float32), (0, nb * BLOCK_SIZE - n, 0, kb * BLOCK_SIZE - k))
    w = (codes.view(kb, BLOCK_SIZE, nb, BLOCK_SIZE) * w_scale[:kb, :nb, None, None].transpose(1, 2)).view(kb * 128, -1)
    with torch.autocast("cpu", enabled=False):
        return torch.mm(dequantize_activation_1x128(x_fp8, x_scale, rows), w[:k, :n]).to(dtype)


def linear_output_dtype(x: torch.Tensor) -> torch.dtype:
    """``F.linear``'s output dtype for ``x``: an active bf16 or fp16 autocast's, else ``x``'s."""
    if torch.is_autocast_enabled(x.device.type) and torch.get_autocast_dtype(x.device.type) in (
        torch.bfloat16,
        torch.float16,
    ):
        return torch.get_autocast_dtype(x.device.type)
    return x.dtype


class _FrozenFP8Linear(torch.autograd.Function):
    """``x @ W.T`` for a frozen bias-free FP8 weight, forward and input gradient in FP8; saves no activation (the
    weight takes no gradient). ``x_fp8``/``x_scale``, when given, are ``x``'s 1x128 groups from a fused epilogue."""

    @staticmethod
    def forward(ctx, x, x_fp8, x_scale, weight: FrozenFP8Weight):
        rows = x.numel() // x.shape[-1]
        if x_fp8 is None:
            x_fp8, x_scale = quantize_activation_1x128(x)
        ctx.weight, ctx.shape, ctx.x_dtype = weight, x.shape, x.dtype
        out = scaled_mm_blockwise(x_fp8, x_scale, weight.qdata.t(), weight.scale_fwd, linear_output_dtype(x), rows)
        return out.view(*x.shape[:-1], weight.out_features)

    @staticmethod
    def backward(ctx, grad_out):
        weight = ctx.weight
        dy_fp8, dy_scale = quantize_activation_1x128(grad_out)
        rows = grad_out.numel() // weight.out_features
        dx = scaled_mm_blockwise(
            dy_fp8, dy_scale, input_gradient_codes(weight, rows), weight.scale_bwd, ctx.x_dtype, rows
        )
        return dx.view(ctx.shape), None, None, None


class _PackedFrozenFP8Linears(torch.autograd.Function):
    """The packed frozen ``q | k | v | attention gate`` in FP8: one GEMM per output against row views of the packed
    weight, and ONE input-gradient GEMM over the packed weight, its four gradients quantized side by side."""

    @staticmethod
    def forward(ctx, x, x_fp8, x_scale, packed: FrozenFP8Weight, slices: tuple[FrozenFP8Weight, ...]):
        rows = x.numel() // x.shape[-1]
        if x_fp8 is None:
            x_fp8, x_scale = quantize_activation_1x128(x)
        ctx.packed, ctx.widths, ctx.shape, ctx.x_dtype = (
            packed,
            tuple(s.out_features for s in slices),
            x.shape,
            x.dtype,
        )
        dtype = linear_output_dtype(x)
        return tuple(
            scaled_mm_blockwise(x_fp8, x_scale, s.qdata.t(), s.scale_fwd, dtype, rows).view(*x.shape[:-1], -1)
            for s in slices
        )

    @staticmethod
    def backward(ctx, *grads):
        rows = ctx.shape[:-1].numel()
        dy_fp8, dy_scale = quantize_concat_1x128(grads, ctx.widths, rows, ctx.x_dtype)
        w_col = input_gradient_codes(ctx.packed, rows)
        dx = scaled_mm_blockwise(dy_fp8, dy_scale, w_col, ctx.packed.scale_bwd, ctx.x_dtype, rows)
        return dx.view(ctx.shape), None, None, None, None


def frozen_fp8_linear(
    x: torch.Tensor, weight: FrozenFP8Weight, x_fp8: torch.Tensor | None = None, x_scale: torch.Tensor | None = None
) -> torch.Tensor:
    return _FrozenFP8Linear.apply(x, x_fp8, x_scale, weight)


def packed_frozen_fp8_linears(
    x: torch.Tensor,
    packed: FrozenFP8Weight,
    slices: tuple[FrozenFP8Weight, ...],
    x_fp8: torch.Tensor | None = None,
    x_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    return _PackedFrozenFP8Linears.apply(x, x_fp8, x_scale, packed, slices)


# --- emulation: the same rounding, the GEMM in the model's dtype ---------------------------------------------------


@torch.no_grad()
def round_weight_128x128_(weight: torch.Tensor) -> None:
    """``weight``'s values replaced in place by their 128x128 E4M3 rounding (:func:`quantize_weight_128x128`, then
    dequantized to its dtype): the dtype, storage and memory stay."""
    weight.copy_(dequantize_weight_128x128(quantize_weight_128x128(weight)))


def _rounded_rows(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``t`` as ``[rows, K]``, each 1x128 group rounded to E4M3 (:func:`quantize_activation_1x128`), in ``dtype``."""
    return dequantize_activation_1x128(*quantize_activation_1x128(t), t.numel() // t.shape[-1]).to(dtype)


class _EmulatedFP8Linear(torch.autograd.Function):
    """``x @ W.T`` with ``x`` and the incoming gradient rounded to 1x128 E4M3 groups and ``W`` already rounded to
    128x128 blocks (:func:`round_weight_128x128_`), both GEMMs in the dtype ``F.linear`` would run."""

    @staticmethod
    def forward(ctx, x, weight):
        dtype = linear_output_dtype(x)
        ctx.save_for_backward(weight)
        ctx.shape, ctx.x_dtype, ctx.dtype = x.shape, x.dtype, dtype
        with torch.autocast(x.device.type, enabled=False):
            return torch.mm(_rounded_rows(x, dtype), weight.t().to(dtype)).view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, grad_out):
        (weight,) = ctx.saved_tensors
        with torch.autocast(grad_out.device.type, enabled=False):
            dx = torch.mm(_rounded_rows(grad_out, ctx.dtype), weight.to(ctx.dtype))
        return dx.to(ctx.x_dtype).view(ctx.shape), None


class _EmulatedPackedFP8Linears(torch.autograd.Function):
    """:class:`_EmulatedFP8Linear` over the packed ``q | k | v | attention gate`` weight: one GEMM per output, one
    input-gradient GEMM on the four gradients rounded side by side (:func:`quantize_concat_1x128`)."""

    @staticmethod
    def forward(ctx, x, packed: torch.Tensor, widths: tuple[int, ...]):
        dtype = linear_output_dtype(x)
        ctx.save_for_backward(packed)
        ctx.widths, ctx.shape, ctx.x_dtype, ctx.dtype = widths, x.shape, x.dtype, dtype
        rows = _rounded_rows(x, dtype)
        with torch.autocast(x.device.type, enabled=False):
            return tuple(torch.mm(rows, w.t().to(dtype)).view(*x.shape[:-1], -1) for w in packed.split(widths))

    @staticmethod
    def backward(ctx, *grads):
        (packed,) = ctx.saved_tensors
        rows = ctx.shape[:-1].numel()
        dy = dequantize_activation_1x128(*quantize_concat_1x128(grads, ctx.widths, rows, ctx.dtype), rows)
        with torch.autocast(packed.device.type, enabled=False):
            dx = torch.mm(dy.to(ctx.dtype), packed.to(ctx.dtype))
        return dx.to(ctx.x_dtype).view(ctx.shape), None, None


def emulated_fp8_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _EmulatedFP8Linear.apply(x, weight)


def packed_emulated_fp8_linears(x: torch.Tensor, packed: torch.Tensor, widths: tuple[int, ...]) -> tuple:
    return _EmulatedPackedFP8Linears.apply(x, packed, widths)


# --- SwiGLU with the down projection's 1x128 groups ----------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "m_pad"])
def _swiglu_fp8_fwd_kernel(
    gate_ptr, up_ptr, out_ptr, q_ptr, scale_t_ptr, n_rows, m_pad, width, stride_g, stride_u, k_blocks,
    BLOCK_K: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    """``silu(gate) * up`` in fp32 as ``halo.kernels.fused_glu`` computes it, rounded once into ``out`` and that
    rounded row quantized in registers."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    groups = tl.program_id(1).to(tl.int64) * (BLOCK_K // 128) + tl.arange(0, BLOCK_K // 128)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < width) & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_u + cols, mask=mask, other=0.0).to(tl.float32)
        out = (gate * tl.sigmoid(gate) * up).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * width + cols, out, mask=mask)
        codes, decode = quantize_row_groups(tl.reshape(out.to(tl.float32), (BLOCK_K // 128, 128)))
        tl.store(q_ptr + row * width + cols, tl.reshape(codes, (BLOCK_K,)), mask=mask)
        tl.store(scale_t_ptr + groups * m_pad + row, decode, mask=(groups < k_blocks) & (row < n_rows))


@triton.jit(do_not_specialize=["n_rows"])
def _swiglu_bwd_kernel(
    gate_ptr, up_ptr, dout_ptr, dgate_ptr, dup_ptr, n_rows, width, stride_g, stride_u, stride_dout,
    BLOCK_K: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    """``halo.kernels.fused_glu``'s SiLU backward, term for term."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < width) & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_u + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
        sigmoid = tl.sigmoid(gate)
        tl.store(dgate_ptr + row * width + cols, dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid))), mask=mask)
        tl.store(dup_ptr + row * width + cols, dout * (gate * sigmoid), mask=mask)


class _SwiGLUFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        width = gate.shape[-1]
        g2d, u2d = (t.reshape(-1, width) if t.stride(-1) == 1 else t.contiguous().view(-1, width) for t in (gate, up))
        n_rows, (block_k, row_tile) = g2d.shape[0], (512, 4)
        out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        qdata, scale_t = empty_fp8_rows(n_rows, width, gate.device)
        _swiglu_fp8_fwd_kernel[(triton.cdiv(n_rows, row_tile), triton.cdiv(width, block_k))](
            g2d, u2d, out, qdata, scale_t, n_rows, scale_t.shape[1], width, g2d.stride(0), u2d.stride(0),
            scale_t.shape[0], BLOCK_K=block_k, ROWS=row_tile, num_warps=4,
        )  # fmt: skip
        scale = scale_t.t()
        ctx.save_for_backward(g2d, u2d)
        ctx.shape = gate.shape
        ctx.mark_non_differentiable(qdata, scale)
        return out.view(gate.shape), qdata, scale

    @staticmethod
    def backward(ctx, grad_out, _grad_fp8, _grad_scale):
        g2d, u2d = ctx.saved_tensors
        n_rows, width = g2d.shape
        dout = grad_out.reshape(n_rows, width) if grad_out.stride(-1) == 1 else grad_out.contiguous().view(-1, width)
        dgate, dup = (torch.empty_like(t, memory_format=torch.contiguous_format) for t in (g2d, u2d))
        block_k, row_tile = 512, 8
        _swiglu_bwd_kernel[(triton.cdiv(n_rows, row_tile), triton.cdiv(width, block_k))](
            g2d, u2d, dout, dgate, dup, n_rows, width, g2d.stride(0), u2d.stride(0), dout.stride(0), BLOCK_K=block_k,
            ROWS=row_tile, num_warps=4,
        )  # fmt: skip
        return dgate.view(ctx.shape), dup.view(ctx.shape)


def swiglu_fp8(gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(silu(gate) * up, its 1x128 E4M3 codes, their scales)``: one pass where the kernels and the fused GLU apply
    (``HALO_FUSED_GLU``), else the eager product and :func:`quantize_activation_1x128`."""
    if _kernels_apply(gate) and fused_glu_enabled() and gate.shape == up.shape and gate.dtype == up.dtype:
        return _SwiGLUFP8.apply(gate, up)
    out = F.silu(gate) * up
    return out, *quantize_activation_1x128(out)
