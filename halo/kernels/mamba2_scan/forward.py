"""Forward pass of the Mamba-2 grouped SSD chunk scan in Triton: the five stage kernels and their launchers, the jit
dot, exp and scan-combine functions the backward kernels reuse, the kernel configs per shape and GPU and the forward
warm-up. Adapted from the Triton SSD kernels of state-spaces/mamba (Tri Dao, Albert Gu; Apache-2.0, commit
e9594ce1c732d97440f0332fdc43170a2294dbfa): ssd_chunk_state, ssd_bmm, ssd_state_passing, ssd_chunk_scan and
ssd_combined."""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator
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


@triton.jit
def dot_bf16_f32(a_bf16, b_f32, acc):
    """``acc + a @ b`` in fp32 for an exact-bf16 ``a`` and an fp32 ``b``: only ``b`` splits into bf16 ``hi + lo``, two
    bf16 tensor-core dots into the one fp32 accumulator."""
    b_hi = b_f32.to(tl.bfloat16)
    b_lo = (b_f32 - b_hi.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(a_bf16, b_hi, acc=acc, out_dtype=tl.float32)
    acc = tl.dot(a_bf16, b_lo, acc=acc, out_dtype=tl.float32)
    return acc


@triton.jit
def dot_f32_bf16(a_f32, b_bf16, acc):
    """``acc + a @ b`` in fp32 for an fp32 ``a`` and an exact-bf16 ``b``. ``b`` stays unmodified bf16, so the
    tensor-core dot pipelines it straight into shared memory while ``a``'s bf16 halves feed it from registers."""
    a_hi = a_f32.to(tl.bfloat16)
    a_lo = (a_f32 - a_hi.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(a_hi, b_bf16, acc=acc, out_dtype=tl.float32)
    acc = tl.dot(a_lo, b_bf16, acc=acc, out_dtype=tl.float32)
    return acc


@triton.jit
def dot_f32_f32(a_f32, b_f32, acc):
    """``acc + a @ b`` in fp32 for fp32 ``a`` and ``b``, both split into bf16 halves: ``a_lo@b_hi + a_hi@b_hi +
    a_hi@b_lo`` into the one fp32 accumulator, in that order so ``a_lo`` and ``b_lo`` are never live together."""
    a_hi = a_f32.to(tl.bfloat16)
    a_lo = (a_f32 - a_hi.to(tl.float32)).to(tl.bfloat16)
    b_hi = b_f32.to(tl.bfloat16)
    acc = tl.dot(a_lo, b_hi, acc=acc, out_dtype=tl.float32)
    acc = tl.dot(a_hi, b_hi, acc=acc, out_dtype=tl.float32)
    b_lo = (b_f32 - b_hi.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(a_hi, b_lo, acc=acc, out_dtype=tl.float32)
    return acc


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
        # Tail slots past the sequence stay in the last token's segment, so the chunk's last dA_cs slot holds the
        # last real token's value.
        same_seg = (offs_c > 0) & ((offs_c >= chunk_size_limit) | (seq_cur == seq_prv))
        keep_1d = tl.where(same_seg, 1.0, 0.0).to(tl.float32)
        keep_2d = tl.broadcast_to(keep_1d[None, :], (BLOCK_SIZE_H, BLOCK_SIZE_CHUNK))
        _, dA_cs = tl.associative_scan((keep_2d, dA), axis=1, combine_fn=_seg_cumsum_combine)
    else:
        dA_cs = tl.cumsum(dA, axis=1)
    tl.store(dA_cs_ptrs, dA_cs, mask=h_mask[:, None] & c_mask[None, :])


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "stride_c_batch",
        "stride_b_batch",
        "stride_cb_batch",
        "stride_seq_idx_batch",
    )
)
def _bmm_chunk_fwd_kernel(
    c_ptr,
    b_ptr,
    cb_ptr,
    seq_idx_ptr,
    seqlen,
    chunk_size,
    dstate,
    ngroups,
    stride_c_batch,
    stride_c_seqlen,
    stride_c_group,
    stride_c_dstate,
    stride_b_batch,
    stride_b_seqlen,
    stride_b_group,
    stride_b_dstate,
    stride_cb_batch,
    stride_cb_chunk,
    stride_cb_group,
    stride_cb_m,
    stride_cb_n,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    USE_BF16_DOT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Per chunk and group, the causal ``CB = C @ B^T`` in fp32, zero between tokens of different documents."""
    pid_b = tl.program_id(axis=1).to(tl.int64)
    pid_cg = tl.program_id(axis=2)
    pid_c_i32 = pid_cg // ngroups
    pid_g_i32 = pid_cg - pid_c_i32 * ngroups
    pid_c = pid_c_i32.to(tl.int64)
    pid_g = pid_g_i32.to(tl.int64)

    num_pid_n = tl.cdiv(chunk_size, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    # CB is causal: skip tiles wholly above the diagonal.
    if pid_n * BLOCK_SIZE_N >= (pid_m + 1) * BLOCK_SIZE_M:
        return

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if pid_m * BLOCK_SIZE_M >= chunk_size_limit or pid_n * BLOCK_SIZE_N >= chunk_size_limit:
        return

    c_ptr += pid_b * stride_c_batch + pid_c * chunk_size * stride_c_seqlen + pid_g * stride_c_group
    b_ptr += pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_g * stride_b_group
    cb_ptr += pid_b * stride_cb_batch + pid_c * stride_cb_chunk + pid_g * stride_cb_group
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    m_mask = offs_m < chunk_size_limit
    n_mask = offs_n < chunk_size_limit
    c_ptrs = c_ptr + (offs_m[:, None] * stride_c_seqlen + offs_k[None, :] * stride_c_dstate)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_b_dstate + offs_n[None, :] * stride_b_seqlen)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, dstate, BLOCK_SIZE_K):
        k_mask = offs_k < dstate - k
        c_tile = tl.load(c_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b_tile = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        if USE_BF16_DOT:
            acc = tl.dot(c_tile.to(tl.bfloat16), b_tile.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)
        else:
            acc = dot_f32_f32(c_tile.to(tl.float32), b_tile.to(tl.float32), acc)
        c_ptrs += BLOCK_SIZE_K * stride_c_dstate
        b_ptrs += BLOCK_SIZE_K * stride_b_dstate

    valid = m_mask[:, None] & n_mask[None, :] & (offs_m[:, None] >= offs_n[None, :])
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=m_mask, other=-1)
        seq_n = tl.load(seq_idx_ptr + offs_n * stride_seq_idx_seqlen, mask=n_mask, other=-2)
        valid = valid & (seq_m[:, None] == seq_n[None, :])
    acc = tl.where(valid, acc, 0.0)

    cb_ptrs = cb_ptr + (offs_m[:, None] * stride_cb_m + offs_n[None, :] * stride_cb_n)
    tl.store(
        cb_ptrs,
        acc.to(cb_ptr.dtype.element_ty),
        mask=(offs_m[:, None] < chunk_size) & (offs_n[None, :] < chunk_size),
    )


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "nchunks",
        "stride_x_batch",
        "stride_b_batch",
        "stride_states_batch",
        "stride_dt_batch",
        "stride_dt_head",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
        "stride_seq_idx_batch",
    )
)
def _chunk_state_fwd_kernel(
    x_ptr,
    b_ptr,
    states_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    hdim,
    dstate,
    chunk_size,
    seqlen,
    nchunks,
    nheads_ngroups_ratio,
    stride_x_batch,
    stride_x_seqlen,
    stride_x_head,
    stride_x_hdim,
    stride_b_batch,
    stride_b_seqlen,
    stride_b_group,
    stride_b_dstate,
    stride_states_batch,
    stride_states_chunk,
    stride_states_head,
    stride_states_hdim,
    stride_states_dstate,
    stride_dt_batch,
    stride_dt_chunk,
    stride_dt_head,
    stride_dt_csize,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_dA_cs_csize,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    B_IS_BF16: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    FAST_BF16: tl.constexpr = False,
):
    """Per chunk and head, the fp32 state the chunk's own tokens leave, ``x^T @ (B * exp(dA_cs_last - dA_cs) * dt)``
    over the tokens of the chunk's last document."""
    # Grid: (tiles_m * tiles_n, nheads, batch * nchunks) so all heads in a group share B in L2.
    pid_h_i32 = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_h = pid_h_i32.to(tl.int64)
    pid_g = (pid_h_i32 // nheads_ngroups_ratio).to(tl.int64)

    num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    x_ptr += pid_b * stride_x_batch + pid_c * chunk_size * stride_x_seqlen + pid_h * stride_x_head
    b_ptr += pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_g * stride_b_group
    dt_ptr += pid_b * stride_dt_batch + pid_c * stride_dt_chunk + pid_h * stride_dt_head
    dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    m_mask = offs_m < hdim
    n_mask = offs_n < dstate

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    dA_cs_last = tl.load(dA_cumsum_ptr + (chunk_size_limit - 1) * stride_dA_cs_csize).to(tl.float32)
    if HAS_SEQ_IDX:
        seq_idx_last = tl.load(seq_idx_ptr + (chunk_size_limit - 1) * stride_seq_idx_seqlen)
        seq_idx_ptrs = seq_idx_ptr + offs_k * stride_seq_idx_seqlen

    x_ptrs = x_ptr + (offs_m[:, None] * stride_x_hdim + offs_k[None, :] * stride_x_seqlen)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_b_seqlen + offs_n[None, :] * stride_b_dstate)
    dt_ptrs = dt_ptr + offs_k * stride_dt_csize
    dA_cs_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
        k_in_bounds = offs_k < chunk_size_limit - k
        if HAS_SEQ_IDX:
            seq_idx_k = tl.load(seq_idx_ptrs, mask=k_in_bounds, other=0)
            k_valid = k_in_bounds & (seq_idx_k == seq_idx_last)
            seq_idx_ptrs += BLOCK_SIZE_K * stride_seq_idx_seqlen
        else:
            k_valid = k_in_bounds

        # The decay * dt scale goes on x (operand A, in registers) so B (operand B) stays unmodified bf16, which the
        # tensor-core dot pipelines straight into shared memory.
        x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_valid[None, :], other=0.0).to(tl.float32)
        b_tile = tl.load(b_ptrs, mask=k_valid[:, None] & n_mask[None, :], other=0.0)
        dA_cs_k = tl.load(dA_cs_ptrs, mask=k_valid, other=0.0).to(tl.float32)
        dt_k = tl.load(dt_ptrs, mask=k_valid, other=0.0).to(tl.float32)

        diff = tl.where(k_valid, dA_cs_last - dA_cs_k, 0.0)
        scale = tl.where(k_valid, fast_exp(diff) * dt_k, 0.0)
        x_scaled = x_tile * scale[None, :]
        if FAST_BF16 and B_IS_BF16:
            acc = tl.dot(x_scaled.to(tl.bfloat16), b_tile.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)
        elif B_IS_BF16:
            acc = dot_f32_bf16(x_scaled, b_tile.to(tl.bfloat16), acc)
        else:
            acc = dot_f32_f32(x_scaled, b_tile.to(tl.float32), acc)

        x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
        b_ptrs += BLOCK_SIZE_K * stride_b_seqlen
        dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
        dA_cs_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

    states_ptr += pid_b * stride_states_batch + pid_c * stride_states_chunk + pid_h * stride_states_head
    states_ptrs = states_ptr + (offs_m[:, None] * stride_states_hdim + offs_n[None, :] * stride_states_dstate)
    tl.store(states_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(
    do_not_specialize=(
        "nchunks",
        "seqlen",
        "stride_states_batch",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
        "stride_seq_idx_batch",
    )
)
def _state_passing_fwd_kernel(
    states_ptr,
    final_states_ptr,
    dA_cs_ptr,
    initstates_ptr,
    seq_idx_ptr,
    dim,
    nchunks,
    seqlen,
    chunk_size,
    stride_states_batch,
    stride_states_chunk,
    stride_states_head,
    stride_states_dim,
    stride_final_states_batch,
    stride_final_states_head,
    stride_final_states_dim,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_initstates_batch,
    stride_initstates_head,
    stride_initstates_dim,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    HAS_INITSTATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    WRITE_FINAL_STATE: tl.constexpr,
    BLOCK_SIZE_C: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    """Overwrites each chunk's own state with the fp32 state entering it: a blocked parallel scan over the chunks of
    ``h = exp(dA_chunk) * h + s`` from ``initstates``, reset at each document start; writes the final state on
    request."""
    pid_d = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2).to(tl.int64)

    # An int64 zero: adding it widens the chunk offsets and strides so the address math cannot overflow int32.
    zero_i64 = pid_b - pid_b
    stride_states_chunk_i64 = zero_i64 + stride_states_chunk
    stride_dA_cs_chunk_i64 = zero_i64 + stride_dA_cs_chunk
    seqlen_i64 = zero_i64 + seqlen
    chunk_size_i64 = zero_i64 + chunk_size

    states_ptr += pid_b * stride_states_batch + pid_h * stride_states_head
    dA_cs_ptr += pid_b * stride_dA_cs_batch + pid_h * stride_dA_cs_head
    if WRITE_FINAL_STATE:
        final_states_ptr += pid_b * stride_final_states_batch + pid_h * stride_final_states_head
    if HAS_INITSTATES:
        initstates_ptr += pid_b * stride_initstates_batch + pid_h * stride_initstates_head
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch

    offs_d = pid_d * BLOCK_SIZE_D + tl.arange(0, BLOCK_SIZE_D)
    d_mask = offs_d < dim
    offs_d_bytes = (zero_i64 + offs_d) * stride_states_dim
    idx = tl.arange(0, BLOCK_SIZE_C)

    if HAS_INITSTATES:
        carry_H = tl.load(initstates_ptr + offs_d * stride_initstates_dim, mask=d_mask, other=0.0).to(tl.float32)
    else:
        carry_H = tl.zeros((BLOCK_SIZE_D,), dtype=tl.float32)

    n_superblocks = tl.cdiv(nchunks, BLOCK_SIZE_C)
    for blk in range(n_superblocks):
        c0 = blk * BLOCK_SIZE_C
        offs_c = c0 + idx
        c_valid = offs_c < nchunks
        offs_c_i64 = zero_i64 + offs_c

        s_ptrs = states_ptr + offs_c_i64[:, None] * stride_states_chunk_i64 + offs_d_bytes[None, :]
        x = tl.load(s_ptrs, mask=c_valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

        dA_cs = tl.load(dA_cs_ptr + offs_c_i64 * stride_dA_cs_chunk_i64, mask=c_valid, other=0.0).to(tl.float32)
        scale = fast_exp(dA_cs)
        if HAS_SEQ_IDX:
            last_tok = tl.maximum(tl.minimum((offs_c_i64 + 1) * chunk_size_i64, seqlen_i64) - 1, zero_i64)
            prev_tok = tl.where(offs_c_i64 > 0, offs_c_i64 * chunk_size_i64 - 1, zero_i64)
            seq_last = tl.load(seq_idx_ptr + last_tok * stride_seq_idx_seqlen, mask=c_valid, other=-1)
            seq_prev = tl.load(seq_idx_ptr + prev_tok * stride_seq_idx_seqlen, mask=c_valid, other=-2)
            g = tl.where(c_valid & (seq_last == seq_prev), scale, 0.0)
        else:
            g = tl.where(c_valid, scale, 0.0)

        # Padded tail chunks (offs_c >= nchunks) take the identity (a=1, b=0), so H[BLOCK_SIZE_C - 1] carries the
        # final state out of a partial last block.
        a_scan = tl.where(c_valid, g, 1.0)
        a_2d = tl.broadcast_to(a_scan[:, None], (BLOCK_SIZE_C, BLOCK_SIZE_D))
        b_first = tl.where(a_2d == 0.0, x, a_2d * carry_H[None, :] + x)
        b_scan = tl.where((idx == 0)[:, None], b_first, tl.where(c_valid[:, None], x, 0.0))

        _, H = tl.associative_scan((a_2d, b_scan), axis=0, combine_fn=affine_scan_combine)

        # The state entering chunk c0, stored in place: every chunk of this block is already loaded.
        c0_i64 = zero_i64 + c0
        if HAS_SEQ_IDX:
            first_tok_0 = c0_i64 * chunk_size_i64
            prev_tok_0 = tl.where(c0_i64 > 0, first_tok_0 - 1, zero_i64)
            seq_first_0 = tl.load(seq_idx_ptr + first_tok_0 * stride_seq_idx_seqlen)
            seq_prev_0 = tl.load(seq_idx_ptr + prev_tok_0 * stride_seq_idx_seqlen)
            carry_in = tl.where(seq_first_0 == seq_prev_0, carry_H, 0.0)
        else:
            carry_in = carry_H
        tl.store(states_ptr + c0_i64 * stride_states_chunk_i64 + offs_d_bytes, carry_in, mask=d_mask)

        # H[i] is the state entering chunk c0 + i + 1.
        next_c = offs_c + 1
        store_next_mask = (idx < BLOCK_SIZE_C - 1) & (next_c < nchunks)
        next_c_i64 = zero_i64 + next_c
        if HAS_SEQ_IDX:
            first_tok_n = next_c_i64 * chunk_size_i64
            prev_tok_n = tl.where(next_c_i64 > 0, first_tok_n - 1, zero_i64)
            seq_first_n = tl.load(seq_idx_ptr + first_tok_n * stride_seq_idx_seqlen, mask=store_next_mask, other=-1)
            seq_prev_n = tl.load(seq_idx_ptr + prev_tok_n * stride_seq_idx_seqlen, mask=store_next_mask, other=-2)
            H_in = tl.where((seq_first_n == seq_prev_n)[:, None], H, 0.0)
        else:
            H_in = H
        next_ptrs = states_ptr + next_c_i64[:, None] * stride_states_chunk_i64 + offs_d_bytes[None, :]
        tl.store(next_ptrs, H_in, mask=store_next_mask[:, None] & d_mask[None, :])

        # The state leaving this block; the next block stores it as its first entering state.
        carry_H = tl.sum(tl.where((idx == BLOCK_SIZE_C - 1)[:, None], H, 0.0), axis=0)

    if WRITE_FINAL_STATE:
        tl.store(final_states_ptr + offs_d * stride_final_states_dim, carry_H, mask=d_mask)


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "nchunks",
        "stride_cb_batch",
        "stride_x_batch",
        "stride_out_batch",
        "stride_dt_batch",
        "stride_dt_head",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
        "stride_seq_idx_batch",
        "stride_C_batch",
        "stride_states_batch",
    )
)
def _chunk_scan_fwd_kernel(
    cb_ptr,
    x_ptr,
    out_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    C_ptr,
    prev_states_ptr,
    D_ptr,
    chunk_size,
    hdim,
    dstate,
    seqlen,
    nchunks,
    nheads_ngroups_ratio,
    stride_cb_batch,
    stride_cb_chunk,
    stride_cb_group,
    stride_cb_m,
    stride_cb_k,
    stride_x_batch,
    stride_x_seqlen,
    stride_x_head,
    stride_x_hdim,
    stride_out_batch,
    stride_out_seqlen,
    stride_out_head,
    stride_out_hdim,
    stride_dt_batch,
    stride_dt_chunk,
    stride_dt_head,
    stride_dt_csize,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_dA_cs_csize,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    stride_C_batch,
    stride_C_seqlen,
    stride_C_group,
    stride_C_dstate,
    stride_states_batch,
    stride_states_chunk,
    stride_states_head,
    stride_states_hdim,
    stride_states_dstate,
    stride_D_head,
    C_IS_BF16: tl.constexpr,
    X_IS_BF16: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    FAST_BF16: tl.constexpr = False,
):
    """Per chunk and head, the fp32 scan output: the entering state read through ``C``, plus the causal in-chunk term
    ``(CB * decay * dt) @ x`` within each document, plus ``D * x``."""
    # Grid: (tiles_m * tiles_n, nheads, batch * nchunks) so all heads in a group share C/CB in L2.
    pid_h_i32 = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    num_pid_n = tl.cdiv(hdim, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if pid_m * BLOCK_SIZE_M >= chunk_size_limit:
        return

    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_h = pid_h_i32.to(tl.int64)
    pid_g = (pid_h_i32 // nheads_ngroups_ratio).to(tl.int64)

    cb_ptr += pid_b * stride_cb_batch + pid_c * stride_cb_chunk + pid_g * stride_cb_group
    x_ptr += pid_b * stride_x_batch + pid_c * chunk_size * stride_x_seqlen + pid_h * stride_x_head
    out_ptr += pid_b * stride_out_batch + pid_c * chunk_size * stride_out_seqlen + pid_h * stride_out_head
    dt_ptr += pid_b * stride_dt_batch + pid_c * stride_dt_chunk + pid_h * stride_dt_head
    dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head
    C_ptr += pid_b * stride_C_batch + pid_c * chunk_size * stride_C_seqlen + pid_g * stride_C_group
    prev_states_ptr += pid_b * stride_states_batch + pid_c * stride_states_chunk + pid_h * stride_states_head
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    m_mask = offs_m < chunk_size_limit
    n_mask = offs_n < hdim

    dA_cs_m = tl.load(dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=m_mask, other=0.0).to(tl.float32)
    if HAS_SEQ_IDX:
        seq_idx_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=m_mask, other=-1)
        prev_offset = tl.where(pid_c_i32 > 0, -stride_seq_idx_seqlen, 0).to(tl.int64)
        seq_idx_prev = tl.load(seq_idx_ptr + prev_offset)

    # 1. Off-diagonal contribution: y_off = (C @ prev_states^T) * exp(dA_cs_m).
    offs_k_n = tl.arange(0, BLOCK_SIZE_K)
    C_ptrs = C_ptr + (offs_m[:, None] * stride_C_seqlen + offs_k_n[None, :] * stride_C_dstate)
    ps_ptrs = prev_states_ptr + (offs_k_n[:, None] * stride_states_dstate + offs_n[None, :] * stride_states_hdim)
    acc_off = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, dstate, BLOCK_SIZE_K):
        k_mask = offs_k_n < dstate - k
        c_tile = tl.load(C_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        ps_tile = tl.load(ps_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        if FAST_BF16 and C_IS_BF16:
            acc_off = tl.dot(c_tile.to(tl.bfloat16), ps_tile.to(tl.bfloat16), acc=acc_off, out_dtype=tl.float32)
        elif C_IS_BF16:
            acc_off = dot_bf16_f32(c_tile.to(tl.bfloat16), ps_tile, acc_off)
        else:
            acc_off = dot_f32_f32(c_tile.to(tl.float32), ps_tile, acc_off)
        C_ptrs += BLOCK_SIZE_K * stride_C_dstate
        ps_ptrs += BLOCK_SIZE_K * stride_states_dstate

    if HAS_SEQ_IDX:
        same_as_prev = m_mask & (seq_idx_m == seq_idx_prev)
        scale_m = tl.where(same_as_prev, fast_exp(tl.where(same_as_prev, dA_cs_m, 0.0)), 0.0)
        acc = tl.where(same_as_prev[:, None], acc_off * scale_m[:, None], 0.0)
    else:
        scale_m = fast_exp(tl.where(m_mask, dA_cs_m, 0.0))
        acc = tl.where(m_mask[:, None], acc_off * scale_m[:, None], 0.0)

    # 2. Diagonal (intra-chunk causal) contribution: y_diag = (CB * exp(dA_cs_m - dA_cs_k) * dt_k) @ x
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    cb_ptrs = cb_ptr + (offs_m[:, None] * stride_cb_m + offs_k[None, :] * stride_cb_k)
    x_ptrs = x_ptr + (offs_k[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim)
    dt_ptrs = dt_ptr + offs_k * stride_dt_csize
    dA_cs_k_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize
    if HAS_SEQ_IDX:
        seq_idx_k_ptrs = seq_idx_ptr + offs_k * stride_seq_idx_seqlen

    K_MAX = tl.minimum((pid_m + 1) * BLOCK_SIZE_M, chunk_size_limit)
    for k in range(0, K_MAX, BLOCK_SIZE_K):
        k_offs = k + offs_k
        k_in_bounds = k_offs < K_MAX
        cb_tile = tl.load(cb_ptrs, mask=m_mask[:, None] & k_in_bounds[None, :], other=0.0).to(tl.float32)
        dA_cs_k = tl.load(dA_cs_k_ptrs, mask=k_in_bounds, other=0.0).to(tl.float32)
        dt_k = tl.load(dt_ptrs, mask=k_in_bounds, other=0.0).to(tl.float32)

        valid = m_mask[:, None] & k_in_bounds[None, :] & (offs_m[:, None] >= k_offs[None, :])
        if HAS_SEQ_IDX:
            seq_idx_k = tl.load(seq_idx_k_ptrs, mask=k_in_bounds, other=-2)
            valid = valid & (seq_idx_m[:, None] == seq_idx_k[None, :])
            seq_idx_k_ptrs += BLOCK_SIZE_K * stride_seq_idx_seqlen

        # Mask diff before the exp so a dA_cumsum difference across a document boundary can never overflow.
        diff = tl.where(valid, dA_cs_m[:, None] - dA_cs_k[None, :], 0.0)
        m_tile = tl.where(valid, cb_tile * fast_exp(diff) * dt_k[None, :], 0.0)

        x_tile = tl.load(x_ptrs, mask=k_in_bounds[:, None] & n_mask[None, :], other=0.0)
        if FAST_BF16 and X_IS_BF16:
            acc = tl.dot(m_tile.to(tl.bfloat16), x_tile.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)
        elif X_IS_BF16:
            acc = dot_f32_bf16(m_tile, x_tile.to(tl.bfloat16), acc)
        else:
            acc = dot_f32_f32(m_tile, x_tile.to(tl.float32), acc)

        cb_ptrs += BLOCK_SIZE_K * stride_cb_k
        x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
        dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
        dA_cs_k_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

    # 3. Skip connection: + D * x.
    if HAS_D:
        D_val = tl.load(D_ptr + pid_h * stride_D_head).to(tl.float32)
        x_res_ptrs = x_ptr + (offs_m[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim)
        x_res = tl.load(x_res_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        acc += x_res * D_val

    out_ptrs = out_ptr + (offs_m[:, None] * stride_out_seqlen + offs_n[None, :] * stride_out_hdim)
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class _LastSeqIdxMemo:
    """Whether the last ``seq_idx`` seen marks several documents in a row, keyed on its storage, layout and version so
    the layers of one step share one host sync."""

    def __init__(self) -> None:
        self._source: torch.Tensor | None = None
        self._key: tuple | None = None
        self._value: bool = False

    def has_multiple_docs(self, seq_idx: torch.Tensor) -> bool:
        if seq_idx.shape[1] <= 1:
            return False
        # An inference tensor has no version counter to key on.
        if seq_idx.is_inference():
            return bool((seq_idx[:, 1:] != seq_idx[:, :-1]).any().item())
        key = (
            seq_idx.device,
            seq_idx.untyped_storage().data_ptr(),
            seq_idx.storage_offset(),
            tuple(seq_idx.shape),
            tuple(seq_idx.stride()),
            seq_idx._version,
        )
        if key != self._key:
            self._value = bool((seq_idx[:, 1:] != seq_idx[:, :-1]).any().item())
            # Held so the keyed storage cannot be freed and its address reused by another seq_idx.
            self._source = seq_idx
            self._key = key
        return self._value


_seq_idx_memo = _LastSeqIdxMemo()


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


def launch_bmm_chunk_forward(
    C: torch.Tensor,
    B: torch.Tensor,
    chunk_size: int,
    seq_idx: torch.Tensor | None,
    cfg: dict[str, int],
    *,
    fast_bf16: bool = False,
) -> torch.Tensor:
    """``cb``, the causal per-chunk ``C @ B^T`` of each group, fp32 (or bf16 under ``fast_bf16``)
    ``[batch, chunks, groups, chunk_size, chunk_size]``; tiles wholly above the diagonal or past the sequence end stay
    unwritten."""
    batch, length, ngroups, dstate = B.shape
    nchunks = math.ceil(length / chunk_size)
    has_seq_idx = seq_idx is not None
    seq_strides = (seq_idx.stride(0), seq_idx.stride(1)) if has_seq_idx else (0, 0)

    use_bf16_cb_dot = (C.dtype == torch.bfloat16) and (B.dtype == torch.bfloat16)
    cb_dtype = torch.bfloat16 if (fast_bf16 and use_bf16_cb_dot) else torch.float32
    cb = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=B.device, dtype=cb_dtype)
    grid_bmm = (
        triton.cdiv(chunk_size, cfg["BLOCK_SIZE_M"]) * triton.cdiv(chunk_size, cfg["BLOCK_SIZE_N"]),
        batch,
        nchunks * ngroups,
    )
    _bmm_chunk_fwd_kernel[grid_bmm](
        C,
        B,
        cb,
        seq_idx,
        length,
        chunk_size,
        dstate,
        ngroups,
        *C.stride(),
        *B.stride(),
        *cb.stride(),
        *seq_strides,
        USE_BF16_DOT=use_bf16_cb_dot,
        HAS_SEQ_IDX=has_seq_idx,
        BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=cfg["BLOCK_SIZE_K"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return cb


def launch_chunk_state_forward(
    hidden_states: torch.Tensor,
    B: torch.Tensor,
    dt_out: torch.Tensor,
    dA_cumsum: torch.Tensor,
    chunk_size: int,
    seq_idx: torch.Tensor | None,
    cfg: dict[str, int],
    *,
    fast_bf16: bool = False,
) -> torch.Tensor:
    """The state each chunk's own tokens leave, fp32 ``[batch, chunks, heads, head_dim, state_size]``."""
    batch, length, nheads, headdim = hidden_states.shape
    _, _, ngroups, dstate = B.shape
    nchunks = math.ceil(length / chunk_size)
    has_seq_idx = seq_idx is not None
    seq_strides = (seq_idx.stride(0), seq_idx.stride(1)) if has_seq_idx else (0, 0)

    states = torch.empty((batch, nchunks, nheads, headdim, dstate), device=hidden_states.device, dtype=torch.float32)
    grid_state = (
        triton.cdiv(headdim, cfg["BLOCK_SIZE_M"]) * triton.cdiv(dstate, cfg["BLOCK_SIZE_N"]),
        nheads,
        batch * nchunks,
    )
    _chunk_state_fwd_kernel[grid_state](
        hidden_states,
        B,
        states,
        dt_out,
        dA_cumsum,
        seq_idx,
        headdim,
        dstate,
        chunk_size,
        length,
        nchunks,
        nheads // ngroups,
        *hidden_states.stride(),
        *B.stride(),
        *states.stride(),
        dt_out.stride(0),
        dt_out.stride(2),
        dt_out.stride(1),
        dt_out.stride(3),
        dA_cumsum.stride(0),
        dA_cumsum.stride(2),
        dA_cumsum.stride(1),
        dA_cumsum.stride(3),
        *seq_strides,
        B_IS_BF16=(B.dtype == torch.bfloat16),
        HAS_SEQ_IDX=has_seq_idx,
        BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=cfg["BLOCK_SIZE_K"],
        FAST_BF16=fast_bf16,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return states


def launch_state_passing_forward_in_place(
    states: torch.Tensor,
    dA_cumsum: torch.Tensor,
    length: int,
    chunk_size: int,
    initial_states: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    write_final_state: bool,
    cfg: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(states, final_state)``: ``states`` overwritten in place with the state entering each chunk, and the fp32
    final state when ``write_final_state``, else ``None``."""
    batch, nchunks, nheads, headdim, dstate = states.shape
    dim = headdim * dstate
    has_seq_idx = seq_idx is not None
    seq_strides = (seq_idx.stride(0), seq_idx.stride(1)) if has_seq_idx else (0, 0)

    final_state = (
        torch.empty((batch, nheads, headdim, dstate), device=states.device, dtype=torch.float32)
        if write_final_state
        else None
    )
    states_flat = states.view(batch, nchunks, nheads, dim)
    final_flat = final_state.view(batch, nheads, dim) if final_state is not None else None
    init_flat = initial_states.reshape(batch, nheads, dim) if initial_states is not None else None
    dA_chunk_last = dA_cumsum[:, :, :, -1]  # view [batch, nheads, nchunks]

    grid_pass = (triton.cdiv(dim, cfg["BLOCK_SIZE_D"]), batch, nheads)
    _state_passing_fwd_kernel[grid_pass](
        states_flat,
        final_flat,
        dA_chunk_last,
        init_flat,
        seq_idx,
        dim,
        nchunks,
        length,
        chunk_size,
        *states_flat.stride(),
        *((final_flat.stride(0), final_flat.stride(1), final_flat.stride(2)) if final_flat is not None else (0, 0, 0)),
        dA_chunk_last.stride(0),
        dA_chunk_last.stride(2),
        dA_chunk_last.stride(1),
        *((init_flat.stride(0), init_flat.stride(1), init_flat.stride(2)) if init_flat is not None else (0, 0, 0)),
        *seq_strides,
        HAS_INITSTATES=init_flat is not None,
        HAS_SEQ_IDX=has_seq_idx,
        WRITE_FINAL_STATE=write_final_state,
        BLOCK_SIZE_C=cfg["BLOCK_SIZE_C"],
        BLOCK_SIZE_D=cfg["BLOCK_SIZE_D"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return states, final_state


def _launch_chunk_scan_forward(
    cb: torch.Tensor,
    hidden_states: torch.Tensor,
    dt_out: torch.Tensor,
    dA_cumsum: torch.Tensor,
    C: torch.Tensor,
    states: torch.Tensor,
    D: torch.Tensor | None,
    chunk_size: int,
    seq_idx: torch.Tensor | None,
    cfg: dict[str, int],
    *,
    fast_bf16: bool = False,
) -> torch.Tensor:
    batch, length, nheads, headdim = hidden_states.shape
    _, _, ngroups, dstate = C.shape
    nchunks = math.ceil(length / chunk_size)
    has_seq_idx = seq_idx is not None
    seq_strides = (seq_idx.stride(0), seq_idx.stride(1)) if has_seq_idx else (0, 0)

    out_dtype = torch.bfloat16 if (fast_bf16 and hidden_states.dtype == torch.bfloat16) else torch.float32
    out = torch.empty((batch, length, nheads, headdim), device=hidden_states.device, dtype=out_dtype)
    grid_scan = (
        triton.cdiv(chunk_size, cfg["BLOCK_SIZE_M"]) * triton.cdiv(headdim, cfg["BLOCK_SIZE_N"]),
        nheads,
        batch * nchunks,
    )
    _chunk_scan_fwd_kernel[grid_scan](
        cb,
        hidden_states,
        out,
        dt_out,
        dA_cumsum,
        seq_idx,
        C,
        states,
        D,
        chunk_size,
        headdim,
        dstate,
        length,
        nchunks,
        nheads // ngroups,
        *cb.stride(),
        *hidden_states.stride(),
        *out.stride(),
        dt_out.stride(0),
        dt_out.stride(2),
        dt_out.stride(1),
        dt_out.stride(3),
        dA_cumsum.stride(0),
        dA_cumsum.stride(2),
        dA_cumsum.stride(1),
        dA_cumsum.stride(3),
        *seq_strides,
        *C.stride(),
        *states.stride(),
        D.stride(0) if D is not None else 0,
        C_IS_BF16=(C.dtype == torch.bfloat16),
        X_IS_BF16=(hidden_states.dtype == torch.bfloat16),
        HAS_D=D is not None,
        HAS_SEQ_IDX=has_seq_idx,
        BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=cfg["BLOCK_SIZE_K"],
        FAST_BF16=fast_bf16,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out


def _validate_and_normalize_inputs(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    dt_limit: tuple[float, float] | None,
    seq_idx: torch.Tensor | None,
    initial_states: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    float,
    float,
]:
    """Raises ``ValueError`` on a malformed shape or a non-CUDA input. Returns the inputs with a unit innermost stride (a strided split view passes uncopied), ``seq_idx`` as int32, ``initial_states``
    contiguous, and ``dt_limit`` as ``(dt_min, dt_max)``, ``(0.0, inf)`` when ``None``."""
    if hidden_states.ndim != 4:
        raise ValueError(f"hidden_states must be 4D [b, l, h, p], got shape {tuple(hidden_states.shape)}")
    batch, length, nheads, headdim = hidden_states.shape
    if B.ndim != 4 or C.ndim != 4:
        raise ValueError(f"B and C must be 4D [b, l, g, n], got {tuple(B.shape)} and {tuple(C.shape)}")
    _, _, ngroups, dstate = B.shape
    if B.shape != (batch, length, ngroups, dstate) or C.shape != B.shape:
        raise ValueError(
            f"B {tuple(B.shape)} and C {tuple(C.shape)} mismatch hidden_states {tuple(hidden_states.shape)}"
        )
    if nheads % ngroups != 0:
        raise ValueError(f"nheads ({nheads}) must be divisible by ngroups ({ngroups})")
    if dt.shape != (batch, length, nheads):
        raise ValueError(f"dt must have shape {(batch, length, nheads)}, got {tuple(dt.shape)}")
    if A.shape != (nheads,):
        raise ValueError(f"A must have shape {(nheads,)}, got {tuple(A.shape)}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if D is not None and D.shape != (nheads,):
        raise ValueError(f"D must have shape {(nheads,)}, got {tuple(D.shape)}")
    if dt_bias is not None and dt_bias.shape != (nheads,):
        raise ValueError(f"dt_bias must have shape {(nheads,)}, got {tuple(dt_bias.shape)}")
    if initial_states is not None and initial_states.shape != (batch, nheads, headdim, dstate):
        raise ValueError(
            f"initial_states must have shape {(batch, nheads, headdim, dstate)}, got {tuple(initial_states.shape)}"
        )
    if seq_idx is not None:
        if seq_idx.shape != (batch, length):
            raise ValueError(f"seq_idx must have shape {(batch, length)}, got {tuple(seq_idx.shape)}")
        seq_idx = seq_idx.to(torch.int32)

    if not hidden_states.is_cuda:
        raise ValueError("chunk_scan_forward requires CUDA tensors")

    if dt_limit is None:
        dt_min, dt_max = 0.0, float("inf")
    else:
        dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])

    hidden_states, dt, A, B, C, D, dt_bias, seq_idx = with_unit_inner_stride(
        hidden_states, dt, A, B, C, D, dt_bias, seq_idx
    )
    if initial_states is not None:
        initial_states = initial_states.contiguous()
    return hidden_states, dt, A, B, C, D, dt_bias, seq_idx, initial_states, dt_min, dt_max


def chunk_scan_forward(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float] | None,
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    *,
    return_final_states: bool = True,
    raise_on_multi_doc_final_state: bool = False,
    fast_bf16: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """The forward scan: ``(out, final_state, dt_out, dA_cumsum, states, cb)``, all fp32, the last four the
    intermediates the backward reuses (``None`` for an empty batch or sequence).

    ``final_state`` is ``None`` unless ``return_final_states``, and also when ``seq_idx`` marks several documents in a
    row, which raises ``ValueError`` instead under ``raise_on_multi_doc_final_state``; ``initial_states`` with several
    documents in a row raises too.
    """
    (
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        seq_idx,
        initial_states,
        dt_min,
        dt_max,
    ) = _validate_and_normalize_inputs(
        hidden_states, dt, A, B, C, chunk_size, D, dt_bias, dt_limit, seq_idx, initial_states
    )

    batch, length, nheads, headdim = hidden_states.shape
    _, _, _, dstate = B.shape

    # Read seq_idx on the host only when initial or final states need it, so the training path (neither) never syncs.
    has_multiple_docs = False
    if seq_idx is not None and (initial_states is not None or return_final_states):
        has_multiple_docs = _seq_idx_memo.has_multiple_docs(seq_idx)
        if has_multiple_docs and initial_states is not None:
            raise ValueError(
                "A row holding several documents has no single state to carry; initial_states must be None when "
                "seq_idx marks multiple documents."
            )
        if has_multiple_docs and return_final_states and raise_on_multi_doc_final_state:
            raise ValueError(
                "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                "training rows, which take none."
            )

    write_final_state = return_final_states and not has_multiple_docs

    if batch == 0 or length == 0:
        out_dtype = torch.bfloat16 if (fast_bf16 and hidden_states.dtype == torch.bfloat16) else torch.float32
        out = torch.empty((batch, length, nheads, headdim), device=hidden_states.device, dtype=out_dtype)
        if not write_final_state:
            return out, None, None, None, None, None
        final_state = (
            torch.zeros((batch, nheads, headdim, dstate), device=hidden_states.device, dtype=torch.float32)
            if initial_states is None
            else initial_states.to(dtype=torch.float32, device=hidden_states.device).clone()
        )
        return out, final_state, None, None, None, None

    cfgs = get_forward_kernel_configs(chunk_size, headdim, dstate, hidden_states.device)
    with torch.cuda.device(hidden_states.device):
        dt_out, dA_cumsum = launch_chunk_cumsum_forward(
            dt, A, chunk_size, dt_bias, dt_softplus, dt_min, dt_max, seq_idx, cfgs["chunk_cumsum"]
        )
        states = launch_chunk_state_forward(
            hidden_states, B, dt_out, dA_cumsum, chunk_size, seq_idx, cfgs["chunk_state"], fast_bf16=fast_bf16
        )
        states, final_state = launch_state_passing_forward_in_place(
            states, dA_cumsum, length, chunk_size, initial_states, seq_idx, write_final_state, cfgs["state_passing"]
        )
        # cb is computed right before its one reader, so it is still in L2 when the chunk scan reads it.
        cb = launch_bmm_chunk_forward(C, B, chunk_size, seq_idx, cfgs["bmm_chunk"], fast_bf16=fast_bf16)
        out = _launch_chunk_scan_forward(
            cb,
            hidden_states,
            dt_out,
            dA_cumsum,
            C,
            states,
            D,
            chunk_size,
            seq_idx,
            cfgs["chunk_scan"],
            fast_bf16=fast_bf16,
        )

    return out, final_state, dt_out, dA_cumsum, states, cb


def build_warm_up_operands(
    device: torch.device,
    *,
    heads: int,
    head_dim: int,
    state_size: int,
    groups: int,
    chunk_size: int,
    dtypes: tuple[torch.dtype, ...],
    param_dtypes: tuple[torch.dtype, ...] = (),
) -> Iterator[tuple[torch.dtype, torch.dtype, tuple]]:
    """The warm-ups' ``(dtype, p_dtype, operands)``: per activation dtype, ``x``, ``dt``, ``B`` and ``C`` as strided
    split views of one projection, the layout the Nemotron-H mixer passes, with ``D`` and ``dt_bias`` in each of
    ``param_dtypes``, else in that dtype, in bf16 and in fp32 (a bf16 model holds them in bf16). The operands are the
    positional arguments both scan passes take after ``dout``, over two chunks of zeros: they cover every length and
    batch, as the kernels take sizes and batch strides unspecialized (``do_not_specialize``)."""
    length = 2 * chunk_size
    A = -torch.ones(heads, device=device, dtype=torch.float32)
    conv_dim = heads * head_dim + 2 * groups * state_size
    proj_dim = heads * head_dim + conv_dim + heads
    for dtype in dtypes:
        proj = torch.zeros((1, length, proj_dim), device=device, dtype=dtype)
        _, xbc_buf, dt = proj.split([heads * head_dim, conv_dim, heads], dim=-1)
        x_flat, B_flat, C_flat = xbc_buf.split([heads * head_dim, groups * state_size, groups * state_size], dim=-1)
        x = x_flat.view(1, length, heads, head_dim)
        B = B_flat.view(1, length, groups, state_size)
        C = C_flat.view(1, length, groups, state_size)
        for p_dtype in param_dtypes or dict.fromkeys((dtype, torch.bfloat16, torch.float32)):
            D = torch.ones(heads, device=device, dtype=p_dtype)
            dt_bias = torch.zeros(heads, device=device, dtype=p_dtype)
            yield dtype, p_dtype, (x, dt, A, B, C, chunk_size, D, dt_bias, True, (0.0, float("inf")))


def build_warm_up_seq_idx(device: torch.device, chunk_size: int) -> dict[str | None, torch.Tensor | None]:
    """The warm-ups' ``seq_idx`` over two chunks, by how many documents the row holds: ``"several"``, ``"one"``, or
    ``None`` for no ``seq_idx``."""
    several = torch.zeros((1, 2 * chunk_size), device=device, dtype=torch.int32)
    several[:, chunk_size // 2 :] = 1
    return {"several": several, "one": torch.zeros_like(several), None: None}


def warm_forward_kernels(
    device: torch.device | str,
    *,
    heads: int,
    head_dim: int,
    state_size: int,
    groups: int,
    chunk_size: int,
    dtypes: tuple[torch.dtype, ...],
    param_dtypes: tuple[torch.dtype, ...] = (),
    include_initial_states: bool = True,
    fast_bf16: bool = False,
) -> None:
    """Compile every forward kernel specialization the scan launches for this geometry on the operands of
    :func:`build_warm_up_operands`, so none compiles mid-run: several or one document per row, with and without
    ``seq_idx``, final states, and initial states in the activation dtype when ``include_initial_states``."""
    dev = torch.device(device)
    seq_idx = build_warm_up_seq_idx(dev, chunk_size)
    geometry = {"heads": heads, "head_dim": head_dim, "state_size": state_size, "groups": groups}
    operand_sets = build_warm_up_operands(
        dev, **geometry, chunk_size=chunk_size, dtypes=dtypes, param_dtypes=param_dtypes
    )
    with torch.no_grad():
        for dtype, p_dtype, operands in operand_sets:
            init_s = torch.zeros((1, heads, head_dim, state_size), device=dev, dtype=dtype)
            # (documents, initial state, final state): the training rows (several documents, then no seq_idx; no
            # final state), one document with a final state with and without seq_idx, then HAS_INITSTATES.
            for documents, with_initial, with_final in (
                ("several", False, False),
                (None, False, False),
                ("one", False, True),
                (None, False, True),
                (None, True, True),
                ("one", True, False),
            ):
                if with_initial and not (include_initial_states and p_dtype == dtype):
                    continue
                chunk_scan_forward(
                    *operands,
                    seq_idx=seq_idx[documents],
                    initial_states=init_s if with_initial else None,
                    return_final_states=with_final,
                    fast_bf16=fast_bf16,
                )
    torch.cuda.synchronize(dev)


def get_mamba2_forward_triton_kernels() -> dict[str, Any]:
    """Return Mamba-2 forward Triton JIT kernels for offline precompilation."""
    return {
        "chunk_cumsum_fwd": _chunk_cumsum_fwd_kernel,
        "bmm_chunk_fwd": _bmm_chunk_fwd_kernel,
        "chunk_state_fwd": _chunk_state_fwd_kernel,
        "state_passing_fwd": _state_passing_fwd_kernel,
        "chunk_scan_fwd": _chunk_scan_fwd_kernel,
    }
