"""Shared forward Triton primitives for the pipelined Mamba-2 chunk scan: GPU launch-config tables, device-side math
and scan-combine helpers, and the per-chunk ``dt`` / ``dA`` cumsum kernel. Adapted from state-spaces/mamba (Tri Dao,
Albert Gu; Apache-2.0, commit e9594ce1c732d97440f0332fdc43170a2294dbfa)."""

from __future__ import annotations

import functools
import math
from typing import Any

import torch
import triton
import triton.language as tl

NEMOTRON_H_SHAPE = (128, 64, 128)  # (chunk_size, head_dim, state_size)

_NEMOTRON_H_H100_FORWARD = {
    "chunk_cumsum": {"BLOCK_SIZE_H": 8, "num_warps": 4, "num_stages": 2},
    "bmm_chunk": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 3},
    "chunk_state": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 2},
    "state_passing": {"BLOCK_SIZE_C": 16, "BLOCK_SIZE_D": 128, "num_warps": 4, "num_stages": 1},
    "chunk_scan": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 1},
}
_NEMOTRON_H_H200_FORWARD = {
    "chunk_cumsum": {"BLOCK_SIZE_H": 8, "num_warps": 4, "num_stages": 2},
    "bmm_chunk": {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 1},
    "chunk_state": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 1},
    "state_passing": {"BLOCK_SIZE_C": 8, "BLOCK_SIZE_D": 256, "num_warps": 4, "num_stages": 1},
    "chunk_scan": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 1},
}
# Keyed by (chunk_size, head_dim, state_size), then by the GPU (resolve_kernel_config_gpu): an entry under a GPU's
# name is tuned on that GPU with Triton 3.6.0, and "default" serves every other GPU and every untuned shape.
FORWARD_KERNEL_CONFIGS: dict[tuple[int, int, int] | str, dict[str, dict[str, dict[str, int]]]] = {
    NEMOTRON_H_SHAPE: {
        "H100": _NEMOTRON_H_H100_FORWARD,
        "H200": _NEMOTRON_H_H200_FORWARD,
        "default": _NEMOTRON_H_H100_FORWARD,
    },
    "default": {"default": _NEMOTRON_H_H100_FORWARD},
}


def require_cuda_device_index(device: torch.device) -> int:
    """``device``'s CUDA index, the current device's for a bare ``cuda``; raises ``ValueError`` for a device that is
    not CUDA."""
    if device.type != "cuda":
        raise ValueError(f"the chunk scan's kernel configs are chosen per CUDA device, got {device}")
    return device.index if device.index is not None else torch.cuda.current_device()


@functools.cache
def resolve_kernel_config_gpu(device_index: int) -> str:
    """The GPU key of the scan's config tables for CUDA device ``device_index``: a GPU the tables are tuned for whose
    name is a word of the device's name (so a GH200 is not an H200), else ``"default"``. Cached per device index, so
    a device's warm-up and its later steps launch the same variants; a failed name lookup raises and is not cached."""
    words = torch.cuda.get_device_name(device_index).split()
    tuned = sorted({gpu for by_gpu in FORWARD_KERNEL_CONFIGS.values() for gpu in by_gpu} - {"default"})
    return next((gpu for gpu in tuned if gpu in words), "default")


def get_forward_kernel_configs(
    chunk_size: int, head_dim: int, state_size: int, device: torch.device
) -> dict[str, dict[str, int]]:
    """The forward kernels' launch configs for this shape on ``device``'s GPU (:func:`resolve_kernel_config_gpu`), the
    ``"default"`` GPU's for an untuned GPU and the ``"default"`` shape's for an untuned shape; raises ``ValueError``
    for a device that is not CUDA."""
    by_gpu = FORWARD_KERNEL_CONFIGS.get((chunk_size, head_dim, state_size), FORWARD_KERNEL_CONFIGS["default"])
    return by_gpu.get(resolve_kernel_config_gpu(require_cuda_device_index(device)), by_gpu["default"])


@triton.jit
def fast_exp(x):
    """``exp(x)`` as one approximate hardware ``exp2`` (``ex2.approx.f32``) of ``x * log2(e)``."""
    return tl.math.exp2(x * 1.4426950408889634)


@triton.jit
def softplus(x):
    """fp32 ``softplus`` matching ``torch.nn.functional.softplus`` (beta 1, threshold 20). Goldberg's identity
    ``log(1 + u) = log(w) * u / (w - 1)`` with ``w = 1 + u`` keeps full fp32 accuracy for very negative inputs, where
    ``log(1 + exp(x))`` rounds to zero, without a libdevice ``log1p``."""
    x_clamped = tl.minimum(x, 20.0)
    u = tl.exp(x_clamped)
    w = 1.0 + u
    denom = tl.where(w == 1.0, 1.0, w - 1.0)
    sp = tl.where(w == 1.0, u, tl.log(w) * (u / denom))
    return tl.where(x > 20.0, x, sp)


@triton.jit
def _seg_cumsum_combine(keep_left, sum_left, keep_right, sum_right):
    """Associative segmented inclusive sum for the ``dA`` cumsum that restarts at each document: ``keep`` is 0.0 at a
    segment start and 1.0 inside one. ``tl.where`` rather than a product, so no ``0.0 * inf = NaN`` crosses a
    boundary."""
    return keep_left * keep_right, tl.where(keep_right == 0.0, sum_right, sum_left + sum_right)


@triton.jit
def affine_scan_combine(a_left, b_left, a_right, b_right):
    """Associative combine of the affine recurrence, ``(a1, b1) o (a2, b2) = (a1*a2, a2*b1 + b2)``. A document reset
    (``a_right == 0.0``) takes ``b_right`` through ``tl.where``, so no ``0.0 * inf = NaN`` crosses a boundary."""
    return a_left * a_right, tl.where(a_right == 0.0, b_right, a_right * b_left + b_right)


@triton.jit(
    do_not_specialize=(
        "batch",
        "seqlen",
        "stride_dt_batch",
        "stride_seq_idx_batch",
        "stride_dt_out_batch",
        "stride_dt_out_head",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
    )
)
def _chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    dt_out_ptr,
    dA_cumsum_ptr,
    batch,
    seqlen,
    nheads,
    chunk_size,
    dt_min,
    dt_max,
    stride_dt_batch,
    stride_dt_seqlen,
    stride_dt_head,
    stride_A_head,
    stride_dt_bias_head,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    stride_dt_out_batch,
    stride_dt_out_chunk,
    stride_dt_out_head,
    stride_dt_out_csize,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_dA_cs_csize,
    DT_SOFTPLUS: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_CHUNK: tl.constexpr,
):
    """Per chunk: ``dt`` after bias, softplus and clamp, and the inclusive cumsum of ``dt * A`` that restarts at each
    document start of ``seq_idx``, both fp32."""
    pid_b = tl.program_id(axis=0).to(tl.int64)
    pid_c = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2)

    dt_ptr += pid_b * stride_dt_batch + pid_c * chunk_size * stride_dt_seqlen
    dt_out_ptr += pid_b * stride_dt_out_batch + pid_c * stride_dt_out_chunk
    dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_h = pid_h * BLOCK_SIZE_H + tl.arange(0, BLOCK_SIZE_H)
    offs_c = tl.arange(0, BLOCK_SIZE_CHUNK)

    chunk_size_limit = tl.minimum(chunk_size, seqlen - tl.program_id(axis=1) * chunk_size)
    h_mask = offs_h < nheads
    c_mask = offs_c < chunk_size
    valid_mask = h_mask[:, None] & (offs_c[None, :] < chunk_size_limit)

    dt_ptrs = dt_ptr + (offs_h[:, None] * stride_dt_head + offs_c[None, :] * stride_dt_seqlen)
    A_ptrs = A_ptr + offs_h * stride_A_head
    dt_out_ptrs = dt_out_ptr + (offs_h[:, None] * stride_dt_out_head + offs_c[None, :] * stride_dt_out_csize)
    dA_cs_ptrs = dA_cumsum_ptr + (offs_h[:, None] * stride_dA_cs_head + offs_c[None, :] * stride_dA_cs_csize)

    # Bias add, softplus and clamp each round to dt's dtype before the fp32 cast, as the eager PyTorch scan does.
    dt_in_dtype = dt_ptr.dtype.element_ty
    dt_raw = tl.load(dt_ptrs, mask=valid_mask, other=0.0)
    if HAS_DT_BIAS:
        dt_bias_val = tl.load(dt_bias_ptr + offs_h * stride_dt_bias_head, mask=h_mask, other=0.0).to(dt_in_dtype)
        dt_raw = (dt_raw.to(tl.float32) + dt_bias_val[:, None].to(tl.float32)).to(dt_in_dtype)
    if DT_SOFTPLUS:
        dt_raw = softplus(dt_raw.to(tl.float32)).to(dt_in_dtype)
    dt_val = tl.minimum(tl.maximum(dt_raw.to(tl.float32), dt_min), dt_max)
    dt_val = tl.where(valid_mask, dt_val, 0.0)
    tl.store(dt_out_ptrs, dt_val, mask=h_mask[:, None] & c_mask[None, :])

    A_val = tl.load(A_ptrs, mask=h_mask, other=0.0).to(tl.float32)
    dA = dt_val * A_val[:, None]
    if HAS_SEQ_IDX:
        c_in_limit = offs_c < chunk_size_limit
        seq_cur = tl.load(seq_idx_ptr + offs_c * stride_seq_idx_seqlen, mask=c_in_limit, other=-1)
        prev_offs = tl.maximum(offs_c - 1, 0)
        seq_prv = tl.load(
            seq_idx_ptr + prev_offs * stride_seq_idx_seqlen,
            mask=(offs_c > 0) & c_in_limit,
            other=-1,
        )
        same_seg = (offs_c > 0) & ((offs_c >= chunk_size_limit) | (seq_cur == seq_prv))
        keep_1d = tl.where(same_seg, 1.0, 0.0).to(tl.float32)
        keep_2d = tl.broadcast_to(keep_1d[None, :], (BLOCK_SIZE_H, BLOCK_SIZE_CHUNK))
        _, dA_cs = tl.associative_scan((keep_2d, dA), axis=1, combine_fn=_seg_cumsum_combine)
    else:
        dA_cs = tl.cumsum(dA, axis=1)
    tl.store(dA_cs_ptrs, dA_cs, mask=h_mask[:, None] & c_mask[None, :])


def with_unit_inner_stride(*tensors: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
    """Each tensor with a unit innermost stride, copied only when it has another, so a strided split view of one
    projection passes uncopied; ``None`` stays ``None``."""
    return tuple(t.contiguous() if t is not None and t.stride(-1) != 1 else t for t in tensors)


@functools.lru_cache(maxsize=64)
def quantize_dt_bound(val: float, dtype: torch.dtype) -> float:
    """``val`` rounded to ``dtype`` on the host, so the kernels compare a clamp bound in ``dt``'s precision without a
    scalar cast; zero, a non-finite bound and fp32 pass through."""
    fval = float(val)
    if fval == 0.0 or not math.isfinite(fval) or dtype == torch.float32:
        return fval
    return float(torch.tensor(fval, dtype=dtype).item())


def launch_chunk_cumsum_forward(
    dt: torch.Tensor,
    A: torch.Tensor,
    chunk_size: int,
    dt_bias: torch.Tensor | None,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
    seq_idx: torch.Tensor | None,
    cfg: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(dt_out, dA_cumsum)``: the preprocessed ``dt`` and its per-chunk ``dA`` cumsum, fp32
    ``[batch, heads, chunks, chunk_size]``."""
    batch, length, nheads = dt.shape
    nchunks = math.ceil(length / chunk_size)
    device = dt.device
    has_seq_idx = seq_idx is not None
    seq_strides = (seq_idx.stride(0), seq_idx.stride(1)) if has_seq_idx else (0, 0)
    dt_min_q = quantize_dt_bound(dt_min, dt.dtype)
    dt_max_q = quantize_dt_bound(dt_max, dt.dtype)

    dt_out = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    dA_cumsum = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    block_chunk = max(16, triton.next_power_of_2(chunk_size))
    grid_cumsum = (batch, nchunks, triton.cdiv(nheads, cfg["BLOCK_SIZE_H"]))
    _chunk_cumsum_fwd_kernel[grid_cumsum](
        dt,
        A,
        dt_bias,
        seq_idx,
        dt_out,
        dA_cumsum,
        batch,
        length,
        nheads,
        chunk_size,
        dt_min_q,
        dt_max_q,
        *dt.stride(),
        A.stride(0),
        dt_bias.stride(0) if dt_bias is not None else 0,
        *seq_strides,
        dt_out.stride(0),
        dt_out.stride(2),
        dt_out.stride(1),
        dt_out.stride(3),
        dA_cumsum.stride(0),
        dA_cumsum.stride(2),
        dA_cumsum.stride(1),
        dA_cumsum.stride(3),
        DT_SOFTPLUS=bool(dt_softplus),
        HAS_DT_BIAS=dt_bias is not None,
        HAS_SEQ_IDX=has_seq_idx,
        BLOCK_SIZE_H=cfg["BLOCK_SIZE_H"],
        BLOCK_SIZE_CHUNK=block_chunk,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return dt_out, dA_cumsum


def get_mamba2_forward_triton_kernels() -> dict[str, Any]:
    """Return shared Mamba-2 forward Triton JIT kernels for offline precompilation."""
    return {"chunk_cumsum_fwd": _chunk_cumsum_fwd_kernel}
