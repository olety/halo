"""Backward pass of the Mamba-2 grouped SSD chunk scan in Triton: eight kernels with deterministic reductions (no
float atomics) that reuse the forward's saved intermediates, ``chunk_scan_backward``, the kernel configs per shape
and GPU and the backward warm-up. Adapted from the Triton SSD kernels of state-spaces/mamba (Tri Dao, Albert Gu;
Apache-2.0, commit e9594ce1c732d97440f0332fdc43170a2294dbfa): ssd_chunk_scan, ssd_state_passing, ssd_combined,
ssd_chunk_state, ssd_bmm."""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl

from halo.kernels.mamba2_scan.forward import (
    NEMOTRON_H_SHAPE,
    affine_scan_combine,
    build_warm_up_operands,
    build_warm_up_seq_idx,
    dot_bf16_f32,
    dot_f32_bf16,
    dot_f32_f32,
    fast_exp,
    get_forward_kernel_configs,
    launch_bmm_chunk_forward,
    launch_chunk_cumsum_forward,
    launch_chunk_state_forward,
    launch_state_passing_forward_in_place,
    quantize_dt_bound,
    require_cuda_device_index,
    resolve_kernel_config_gpu,
    softplus,
    with_unit_inner_stride,
)

_NEMOTRON_H_H100_BACKWARD = {
    "bwd_dstates": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "num_warps": 8, "num_stages": 1},
    # Chosen for the single-pass kernel and measured with it, not swept.
    "state_passing_bwd": {"BLOCK_SIZE_C": 8, "BLOCK_SIZE_D": 128, "num_warps": 4, "num_stages": 1},
    "bwd_dx": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "num_warps": 4, "num_stages": 1},
    "bwd_dcb_ddA": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "num_warps": 8, "num_stages": 1},
    "bwd_db": {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "BLOCK_SIZE_CS": 32,
        "num_warps": 4,
        "num_stages": 1,
    },
    "bwd_dc": {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 32,
        "BLOCK_SIZE_CS": 32,
        "num_warps": 4,
        "num_stages": 1,
    },
    "chunk_cumsum_bwd": {"BLOCK_SIZE_H": 8, "num_warps": 4, "num_stages": 2},
}
_NEMOTRON_H_H200_BACKWARD = {
    "bwd_dstates": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "num_warps": 4, "num_stages": 1},
    "state_passing_bwd": {"BLOCK_SIZE_C": 8, "BLOCK_SIZE_D": 64, "num_warps": 4, "num_stages": 1},
    "bwd_dx": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "num_warps": 4, "num_stages": 1},
    "bwd_dcb_ddA": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "num_warps": 8, "num_stages": 1},
    "bwd_db": {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "BLOCK_SIZE_CS": 32,
        "num_warps": 8,
        "num_stages": 1,
    },
    "bwd_dc": {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 32,
        "BLOCK_SIZE_CS": 32,
        "num_warps": 4,
        "num_stages": 1,
    },
    "chunk_cumsum_bwd": {"BLOCK_SIZE_H": 4, "num_warps": 2, "num_stages": 1},
}
# Keyed as FORWARD_KERNEL_CONFIGS: by shape, then by the GPU.
BACKWARD_KERNEL_CONFIGS: dict[tuple[int, int, int] | str, dict[str, dict[str, dict[str, int]]]] = {
    NEMOTRON_H_SHAPE: {
        "H100": _NEMOTRON_H_H100_BACKWARD,
        "H200": _NEMOTRON_H_H200_BACKWARD,
        "default": _NEMOTRON_H_H100_BACKWARD,
    },
    "default": {"default": _NEMOTRON_H_H100_BACKWARD},
}


def _validate_dcb_ddA_tile(config: dict[str, int]) -> None:
    """Raises ``ValueError`` unless ``bwd_dcb_ddA``'s ``BLOCK_SIZE_N`` is a multiple of its ``BLOCK_SIZE_M``. The kernel
    stores a row's off-diagonal ``ddA`` sum only from a tile wholly below the next column tile; with a narrower
    ``BLOCK_SIZE_N``, rows of a diagonal tile that lie below that column tile get no sum and ``ddA`` comes out wrong."""
    if config["BLOCK_SIZE_N"] % config["BLOCK_SIZE_M"] != 0:
        raise ValueError(
            f"bwd_dcb_ddA BLOCK_SIZE_N={config['BLOCK_SIZE_N']} is not a multiple of "
            f"BLOCK_SIZE_M={config['BLOCK_SIZE_M']}: the kernel would leave off-diagonal ddA row sums unwritten; "
            "set BLOCK_SIZE_N to a multiple of BLOCK_SIZE_M"
        )


def get_backward_kernel_configs(
    chunk_size: int, head_dim: int, state_size: int, device: torch.device
) -> dict[str, dict[str, int]]:
    """The backward kernels' launch configs for this shape on ``device``'s GPU (:func:`resolve_kernel_config_gpu`),
    the ``"default"`` GPU's for an untuned GPU and the ``"default"`` shape's for an untuned shape; raises
    ``ValueError`` for a device that is not CUDA and for an entry whose ``bwd_dcb_ddA`` tile computes ``ddA`` wrong
    (:func:`_validate_dcb_ddA_tile`)."""
    by_gpu = BACKWARD_KERNEL_CONFIGS.get((chunk_size, head_dim, state_size), BACKWARD_KERNEL_CONFIGS["default"])
    configs = by_gpu.get(resolve_kernel_config_gpu(require_cuda_device_index(device)), by_gpu["default"])
    _validate_dcb_ddA_tile(configs["bwd_dcb_ddA"])
    return configs


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "nchunks",
        "stride_dout_batch",
        "stride_c_batch",
        "stride_dprev_states_batch",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
        "stride_seq_idx_batch",
    )
)
def _chunk_scan_bwd_dstates_kernel(
    dout_ptr,
    c_ptr,
    dprev_states_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    hdim,
    dstate,
    chunk_size,
    seqlen,
    nchunks,
    nheads_ngroups_ratio,
    stride_dout_batch,
    stride_dout_seqlen,
    stride_dout_head,
    stride_dout_hdim,
    stride_c_batch,
    stride_c_seqlen,
    stride_c_group,
    stride_c_dstate,
    stride_dprev_states_batch,
    stride_dprev_states_chunk,
    stride_dprev_states_head,
    stride_dprev_states_hdim,
    stride_dprev_states_dstate,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_dA_cs_csize,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    C_IS_BF16: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    FAST_BF16: tl.constexpr = False,
):
    """Per chunk and head, the fp32 gradient of the state entering the chunk through the output,
    ``dout^T @ (C * exp(dA_cs))`` over the chunk's tokens in the document the previous chunk ends in."""
    # Grid: (tiles_m * tiles_n, nheads, batch * nchunks) so all heads in a group share C in L2.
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

    dout_ptr += pid_b * stride_dout_batch + pid_c * chunk_size * stride_dout_seqlen + pid_h * stride_dout_head
    c_ptr += pid_b * stride_c_batch + pid_c * chunk_size * stride_c_seqlen + pid_g * stride_c_group
    dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    m_mask = offs_m < hdim
    n_mask = offs_n < dstate

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if HAS_SEQ_IDX:
        prev_offset = tl.where(pid_c_i32 > 0, -stride_seq_idx_seqlen, 0).to(tl.int64)
        seq_idx_prev = tl.load(seq_idx_ptr + prev_offset)
        seq_idx_ptrs = seq_idx_ptr + offs_k * stride_seq_idx_seqlen

    dout_ptrs = dout_ptr + (offs_m[:, None] * stride_dout_hdim + offs_k[None, :] * stride_dout_seqlen)
    c_ptrs = c_ptr + (offs_k[:, None] * stride_c_seqlen + offs_n[None, :] * stride_c_dstate)
    dA_cs_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
        k_in_bounds = offs_k < chunk_size_limit - k
        if HAS_SEQ_IDX:
            seq_idx_k = tl.load(seq_idx_ptrs, mask=k_in_bounds, other=-1)
            k_valid = k_in_bounds & (seq_idx_k == seq_idx_prev)
            seq_idx_ptrs += BLOCK_SIZE_K * stride_seq_idx_seqlen
        else:
            k_valid = k_in_bounds

        dout_tile = tl.load(dout_ptrs, mask=m_mask[:, None] & k_valid[None, :], other=0.0).to(tl.float32)
        c_tile = tl.load(c_ptrs, mask=k_valid[:, None] & n_mask[None, :], other=0.0)
        dA_cs_k = tl.load(dA_cs_ptrs, mask=k_valid, other=0.0).to(tl.float32)

        scale_k = tl.where(k_valid, fast_exp(tl.where(k_valid, dA_cs_k, 0.0)), 0.0)
        dout_scaled = dout_tile * scale_k[None, :]
        if FAST_BF16 and C_IS_BF16:
            acc = tl.dot(dout_scaled.to(tl.bfloat16), c_tile.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)
        elif C_IS_BF16:
            acc = dot_f32_bf16(dout_scaled, c_tile.to(tl.bfloat16), acc)
        else:
            acc = dot_f32_f32(dout_scaled, c_tile.to(tl.float32), acc)

        dout_ptrs += BLOCK_SIZE_K * stride_dout_seqlen
        c_ptrs += BLOCK_SIZE_K * stride_c_seqlen
        dA_cs_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

    dprev_states_ptr += (
        pid_b * stride_dprev_states_batch + pid_c * stride_dprev_states_chunk + pid_h * stride_dprev_states_head
    )
    out_ptrs = dprev_states_ptr + (
        offs_m[:, None] * stride_dprev_states_hdim + offs_n[None, :] * stride_dprev_states_dstate
    )
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(
    do_not_specialize=(
        "nchunks",
        "seqlen",
        "stride_dstates_batch",
        "stride_states_batch",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
        "stride_ddA_cs_batch",
        "stride_ddA_cs_head",
        "stride_seq_idx_batch",
    )
)
def _state_passing_bwd_kernel(
    dstates_ptr,
    states_ptr,
    dA_cs_ptr,
    dfinal_states_ptr,
    seq_idx_ptr,
    ddA_cs_ws_ptr,
    dinitstates_ptr,
    dim,
    nchunks,
    seqlen,
    chunk_size,
    stride_dstates_batch,
    stride_dstates_chunk,
    stride_dstates_head,
    stride_dstates_dim,
    stride_states_batch,
    stride_states_chunk,
    stride_states_head,
    stride_states_dim,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_dfinal_states_batch,
    stride_dfinal_states_head,
    stride_dfinal_states_dim,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    stride_ddA_cs_batch,
    stride_ddA_cs_chunk,
    stride_ddA_cs_head,
    stride_ddA_cs_block,
    stride_dinitstates_batch,
    stride_dinitstates_head,
    stride_dinitstates_dim,
    HAS_DFINAL_STATES: tl.constexpr,
    WRITE_DINITSTATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_C: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    """The state passing reversed, as a blocked parallel scan: overwrites ``dstates`` in place with the gradient of
    each chunk's own state, writes per-block partials of the gradient of each chunk's last ``dA_cumsum``, and the
    gradient of ``initstates`` on request."""
    pid_d = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2).to(tl.int64)

    # An int64 zero: adding it widens the chunk offsets and strides so the address math cannot overflow int32.
    zero_i64 = pid_b - pid_b
    stride_dstates_chunk_i64 = zero_i64 + stride_dstates_chunk
    stride_states_chunk_i64 = zero_i64 + stride_states_chunk
    stride_dA_cs_chunk_i64 = zero_i64 + stride_dA_cs_chunk
    stride_ddA_cs_chunk_i64 = zero_i64 + stride_ddA_cs_chunk
    seqlen_i64 = zero_i64 + seqlen
    chunk_size_i64 = zero_i64 + chunk_size

    dstates_ptr += pid_b * stride_dstates_batch + pid_h * stride_dstates_head
    states_ptr += pid_b * stride_states_batch + pid_h * stride_states_head
    dA_cs_ptr += pid_b * stride_dA_cs_batch + pid_h * stride_dA_cs_head
    ddA_cs_ws_ptr += (
        pid_b * stride_ddA_cs_batch + pid_h * stride_ddA_cs_head + pid_d.to(tl.int64) * stride_ddA_cs_block
    )
    if HAS_DFINAL_STATES:
        dfinal_states_ptr += pid_b * stride_dfinal_states_batch + pid_h * stride_dfinal_states_head
    if WRITE_DINITSTATES:
        dinitstates_ptr += pid_b * stride_dinitstates_batch + pid_h * stride_dinitstates_head
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch

    offs_d = pid_d * BLOCK_SIZE_D + tl.arange(0, BLOCK_SIZE_D)
    d_mask = offs_d < dim
    offs_d_ds = (zero_i64 + offs_d) * stride_dstates_dim
    offs_d_s = (zero_i64 + offs_d) * stride_states_dim
    idx = tl.arange(0, BLOCK_SIZE_C)

    if HAS_DFINAL_STATES:
        carry_dS = tl.load(dfinal_states_ptr + offs_d * stride_dfinal_states_dim, mask=d_mask, other=0.0).to(
            tl.float32
        )
    else:
        carry_dS = tl.zeros((BLOCK_SIZE_D,), dtype=tl.float32)

    n_superblocks = tl.cdiv(nchunks, BLOCK_SIZE_C)
    for blk in range(n_superblocks):
        c_hi = (nchunks - 1) - blk * BLOCK_SIZE_C
        c_rev = c_hi - idx
        c_valid = c_rev >= 0
        c_rev_i64 = zero_i64 + c_rev

        # One pass: E[idx] is the gradient leaving chunk c_rev; slot 0 takes the carry, slot idx > 0 chunk
        # c_rev + 1's (g, dS_y). dS_prev and dS_lo are read before dstates[c_rev] is overwritten, so each chunk's
        # dS_y is read once.
        c_src = c_rev + 1
        src_valid = (idx > 0) & (c_src >= 0)
        c_src_i64 = zero_i64 + c_src
        ds_src_ptrs = dstates_ptr + c_src_i64[:, None] * stride_dstates_chunk_i64 + offs_d_ds[None, :]
        dS_prev = tl.load(ds_src_ptrs, mask=src_valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

        c_lo = c_hi - (BLOCK_SIZE_C - 1)
        c_lo_safe_i64 = zero_i64 + tl.maximum(c_lo, 0)
        dS_lo = tl.load(
            dstates_ptr + c_lo_safe_i64 * stride_dstates_chunk_i64 + offs_d_ds,
            mask=(c_lo >= 0) & d_mask,
            other=0.0,
        ).to(tl.float32)

        dA_src = tl.load(dA_cs_ptr + c_src_i64 * stride_dA_cs_chunk_i64, mask=src_valid, other=0.0).to(tl.float32)
        scale_src = fast_exp(dA_src)
        if HAS_SEQ_IDX:
            last_tok_s = tl.maximum(tl.minimum((c_src_i64 + 1) * chunk_size_i64, seqlen_i64) - 1, zero_i64)
            prev_tok_s = tl.where(c_src_i64 > 0, c_src_i64 * chunk_size_i64 - 1, zero_i64)
            seq_last_s = tl.load(seq_idx_ptr + last_tok_s * stride_seq_idx_seqlen, mask=src_valid, other=-1)
            seq_prev_s = tl.load(seq_idx_ptr + prev_tok_s * stride_seq_idx_seqlen, mask=src_valid, other=-2)
            g_src = tl.where(src_valid & (seq_last_s == seq_prev_s), scale_src, 0.0)
        else:
            g_src = tl.where(src_valid, scale_src, 0.0)

        # Padded tail slots (c_src < 0) and slot 0 take the identity a=1.0, so E[BLOCK_SIZE_C - 1] carries
        # dH_enter[0] out of a partial last block (c_lo < 0).
        a_scan = tl.where(src_valid, g_src, 1.0)
        a_2d = tl.broadcast_to(a_scan[:, None], (BLOCK_SIZE_C, BLOCK_SIZE_D))
        b_scan = tl.where((idx == 0)[:, None], carry_dS[None, :], tl.where(src_valid[:, None], dS_prev, 0.0))

        _, E = tl.associative_scan((a_2d, b_scan), axis=0, combine_fn=affine_scan_combine)

        # Stored in place: dS_intra[c_rev] = E.
        ds_out_ptrs = dstates_ptr + c_rev_i64[:, None] * stride_dstates_chunk_i64 + offs_d_ds[None, :]
        tl.store(ds_out_ptrs, E, mask=c_valid[:, None] & d_mask[None, :])

        # Then ddA_last_ws[c_rev] = sum_d(states[c_rev] * E) * g[c_rev].
        s_cur_ptrs = states_ptr + c_rev_i64[:, None] * stride_states_chunk_i64 + offs_d_s[None, :]
        S_cur = tl.load(s_cur_ptrs, mask=c_valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        dA_cur = tl.load(dA_cs_ptr + c_rev_i64 * stride_dA_cs_chunk_i64, mask=c_valid, other=0.0).to(tl.float32)
        scale_cur = fast_exp(dA_cur)
        if HAS_SEQ_IDX:
            last_tok = tl.maximum(tl.minimum((c_rev_i64 + 1) * chunk_size_i64, seqlen_i64) - 1, zero_i64)
            prev_tok = tl.where(c_rev_i64 > 0, c_rev_i64 * chunk_size_i64 - 1, zero_i64)
            seq_last = tl.load(seq_idx_ptr + last_tok * stride_seq_idx_seqlen, mask=c_valid, other=-1)
            seq_prev = tl.load(seq_idx_ptr + prev_tok * stride_seq_idx_seqlen, mask=c_valid, other=-2)
            g_cur = tl.where(c_valid & (seq_last == seq_prev), scale_cur, 0.0)
        else:
            g_cur = tl.where(c_valid, scale_cur, 0.0)

        prod = tl.sum(tl.where(c_valid[:, None] & d_mask[None, :], S_cur * E, 0.0), axis=1)
        ddA_cur = tl.where(g_cur == 0.0, 0.0, prod * g_cur)
        tl.store(ddA_cs_ws_ptr + c_rev_i64 * stride_ddA_cs_chunk_i64, ddA_cur, mask=c_valid)

        # Carry dH_enter[c_lo] into the next super-block (or dH_enter[0] = E[BC-1] when c_lo < 0).
        E_last = tl.sum(tl.where((idx == (BLOCK_SIZE_C - 1))[:, None], E, 0.0), axis=0)
        g_lo = tl.sum(tl.where(idx == (BLOCK_SIZE_C - 1), g_cur, 0.0), axis=0)
        carry_next = tl.where(g_lo == 0.0, dS_lo, g_lo * E_last + dS_lo)
        carry_dS = tl.where(c_lo >= 0, carry_next, E_last)

    if WRITE_DINITSTATES:
        tl.store(
            dinitstates_ptr + offs_d * stride_dinitstates_dim,
            carry_dS.to(dinitstates_ptr.dtype.element_ty),
            mask=d_mask,
        )


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "nchunks",
        "stride_x_batch",
        "stride_cb_batch",
        "stride_dout_batch",
        "stride_dt_batch",
        "stride_dt_head",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
        "stride_seq_idx_batch",
        "stride_b_batch",
        "stride_dstates_batch",
        "stride_dx_batch",
        "stride_ddt_batch",
        "stride_ddt_head",
        "stride_dD_m",
        "stride_dD_n",
        "stride_dD_batch",
    )
)
def _chunk_scan_chunk_state_bwd_dx_kernel(
    x_ptr,
    cb_ptr,
    dout_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    D_ptr,
    b_ptr,
    dstates_ptr,
    dx_ptr,
    ddt_ws_ptr,
    dD_ws_ptr,
    chunk_size,
    hdim,
    dstate,
    seqlen,
    nchunks,
    nheads_ngroups_ratio,
    stride_x_batch,
    stride_x_seqlen,
    stride_x_head,
    stride_x_hdim,
    stride_cb_batch,
    stride_cb_chunk,
    stride_cb_group,
    stride_cb_m,
    stride_cb_k,
    stride_dout_batch,
    stride_dout_seqlen,
    stride_dout_head,
    stride_dout_hdim,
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
    stride_D_head,
    stride_b_batch,
    stride_b_seqlen,
    stride_b_group,
    stride_b_dstate,
    stride_dstates_batch,
    stride_dstates_chunk,
    stride_dstates_head,
    stride_dstates_hdim,
    stride_dstates_dstate,
    stride_dx_batch,
    stride_dx_seqlen,
    stride_dx_head,
    stride_dx_hdim,
    stride_ddt_batch,
    stride_ddt_chunk,
    stride_ddt_head,
    stride_ddt_tile,
    stride_ddt_csize,
    stride_dD_m,
    stride_dD_n,
    stride_dD_batch,
    stride_dD_chunk,
    stride_dD_head,
    B_IS_BF16: tl.constexpr,
    DOUT_IS_BF16: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    FAST_BF16: tl.constexpr = False,
):
    """Per chunk and head, ``dx`` plus per-tile fp32 partials of the gradients of the preprocessed ``dt`` and of
    ``D``."""
    # Grid: (tiles_m * tiles_n, nheads, batch * nchunks) so all heads in a group share B/CB in L2.
    pid_h_i32 = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    num_pid_n = tl.cdiv(hdim, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if pid_m * BLOCK_SIZE_M >= chunk_size_limit:
        # A tile past the sequence end still writes its zero dD partial: dD_ws is not zero-filled.
        if HAS_D:
            dD_base = (
                dD_ws_ptr
                + pid_m.to(tl.int64) * stride_dD_m
                + pid_b_i32.to(tl.int64) * stride_dD_batch
                + pid_c_i32.to(tl.int64) * stride_dD_chunk
                + pid_h_i32.to(tl.int64) * stride_dD_head
            )
            tl.store(dD_base + pid_n.to(tl.int64) * stride_dD_n + tl.arange(0, 1), tl.zeros((1,), dtype=tl.float32))
        return

    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_h = pid_h_i32.to(tl.int64)
    pid_g = (pid_h_i32 // nheads_ngroups_ratio).to(tl.int64)

    x_ptr += pid_b * stride_x_batch + pid_c * chunk_size * stride_x_seqlen + pid_h * stride_x_head
    cb_ptr += pid_b * stride_cb_batch + pid_c * stride_cb_chunk + pid_g * stride_cb_group
    dout_ptr += pid_b * stride_dout_batch + pid_c * chunk_size * stride_dout_seqlen + pid_h * stride_dout_head
    dt_ptr += pid_b * stride_dt_batch + pid_c * stride_dt_chunk + pid_h * stride_dt_head
    dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head
    b_ptr += pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_g * stride_b_group
    dstates_ptr += pid_b * stride_dstates_batch + pid_c * stride_dstates_chunk + pid_h * stride_dstates_head
    dx_ptr += pid_b * stride_dx_batch + pid_c * chunk_size * stride_dx_seqlen + pid_h * stride_dx_head
    ddt_ws_ptr += (
        pid_b * stride_ddt_batch + pid_c * stride_ddt_chunk + pid_h * stride_ddt_head + pid_n * stride_ddt_tile
    )
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    m_mask = offs_m < chunk_size_limit
    n_mask = offs_n < hdim

    dA_cs_m = tl.load(dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=m_mask, other=0.0).to(tl.float32)
    dA_cs_last = tl.load(dA_cumsum_ptr + (chunk_size_limit - 1) * stride_dA_cs_csize).to(tl.float32)
    if HAS_SEQ_IDX:
        seq_idx_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=m_mask, other=-1)
        seq_idx_last = tl.load(seq_idx_ptr + (chunk_size_limit - 1) * stride_seq_idx_seqlen)
        same_last = m_mask & (seq_idx_m == seq_idx_last)
    else:
        same_last = m_mask

    # 1. Off-diagonal state contribution: A_state = (B @ dstates^T) * exp(dA_cs_last - dA_cs_m).
    offs_k_n = tl.arange(0, BLOCK_SIZE_K)
    b_ptrs = b_ptr + (offs_m[:, None] * stride_b_seqlen + offs_k_n[None, :] * stride_b_dstate)
    ds_ptrs = dstates_ptr + (offs_k_n[:, None] * stride_dstates_dstate + offs_n[None, :] * stride_dstates_hdim)
    acc_state = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, dstate, BLOCK_SIZE_K):
        k_mask = offs_k_n < dstate - k
        b_tile = tl.load(b_ptrs, mask=same_last[:, None] & k_mask[None, :], other=0.0)
        ds_tile = tl.load(ds_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        if FAST_BF16 and B_IS_BF16:
            acc_state = tl.dot(b_tile.to(tl.bfloat16), ds_tile.to(tl.bfloat16), acc=acc_state, out_dtype=tl.float32)
        elif B_IS_BF16:
            acc_state = dot_bf16_f32(b_tile.to(tl.bfloat16), ds_tile, acc_state)
        else:
            acc_state = dot_f32_f32(b_tile.to(tl.float32), ds_tile, acc_state)
        b_ptrs += BLOCK_SIZE_K * stride_b_dstate
        ds_ptrs += BLOCK_SIZE_K * stride_dstates_dstate

    diff_state = tl.where(same_last, dA_cs_last - dA_cs_m, 0.0)
    scale_state = tl.where(same_last, fast_exp(diff_state), 0.0)
    acc = tl.where(same_last[:, None], acc_state * scale_state[:, None], 0.0)

    # 2. Diagonal (intra-chunk causal transpose) contribution:
    #    A_diag[m] = sum_{k >= m, same_doc} CB[k, m] * exp(dA_cs_k - dA_cs_m) * dout[k].
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    K_MIN = pid_m * BLOCK_SIZE_M
    K_MAX = chunk_size_limit
    cb_ptrs = cb_ptr + (offs_m[:, None] * stride_cb_m + (K_MIN + offs_k[None, :]) * stride_cb_k)
    dout_k_ptrs = dout_ptr + ((K_MIN + offs_k[:, None]) * stride_dout_seqlen + offs_n[None, :] * stride_dout_hdim)
    dA_cs_k_ptrs = dA_cumsum_ptr + (K_MIN + offs_k) * stride_dA_cs_csize
    if HAS_SEQ_IDX:
        seq_idx_k_ptrs = seq_idx_ptr + (K_MIN + offs_k) * stride_seq_idx_seqlen

    for k in range(K_MIN, K_MAX, BLOCK_SIZE_K):
        k_offs = k + offs_k
        k_in_bounds = k_offs < K_MAX
        valid = m_mask[:, None] & k_in_bounds[None, :] & (k_offs[None, :] >= offs_m[:, None])
        if HAS_SEQ_IDX:
            seq_idx_k = tl.load(seq_idx_k_ptrs, mask=k_in_bounds, other=-2)
            valid = valid & (seq_idx_k[None, :] == seq_idx_m[:, None])
            seq_idx_k_ptrs += BLOCK_SIZE_K * stride_seq_idx_seqlen

        cb_tile = tl.load(cb_ptrs, mask=valid, other=0.0).to(tl.float32)
        dA_cs_k = tl.load(dA_cs_k_ptrs, mask=k_in_bounds, other=0.0).to(tl.float32)
        diff_diag = tl.where(valid, dA_cs_k[None, :] - dA_cs_m[:, None], 0.0)
        m_tile = tl.where(valid, cb_tile * fast_exp(diff_diag), 0.0)

        dout_tile = tl.load(dout_k_ptrs, mask=k_in_bounds[:, None] & n_mask[None, :], other=0.0)
        if FAST_BF16 and (DOUT_IS_BF16 or B_IS_BF16):
            acc = tl.dot(m_tile.to(tl.bfloat16), dout_tile.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)
        elif DOUT_IS_BF16:
            acc = dot_f32_bf16(m_tile, dout_tile.to(tl.bfloat16), acc)
        else:
            acc = dot_f32_f32(m_tile, dout_tile.to(tl.float32), acc)

        cb_ptrs += BLOCK_SIZE_K * stride_cb_k
        dout_k_ptrs += BLOCK_SIZE_K * stride_dout_seqlen
        dA_cs_k_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

    # 3. Emit ddt_out partial, dx, and optional deterministic dD partial.
    #    Order ddt_out -> in-place dx -> dD so acc/dx never coexist as separate [BM, BN] fp32 tiles.
    x_res_ptrs = x_ptr + (offs_m[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim)
    x_res = tl.load(x_res_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    ddt = tl.sum(tl.where(m_mask[:, None] & n_mask[None, :], acc * x_res, 0.0), axis=1)
    tl.store(ddt_ws_ptr + offs_m * stride_ddt_csize, ddt, mask=m_mask)

    dt_m = tl.load(dt_ptr + offs_m * stride_dt_csize, mask=m_mask, other=0.0).to(tl.float32)
    acc = acc * dt_m[:, None]
    if HAS_D:
        dout_res_ptrs = dout_ptr + (offs_m[:, None] * stride_dout_seqlen + offs_n[None, :] * stride_dout_hdim)
        dout_res = tl.load(dout_res_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        D_val = tl.load(D_ptr + pid_h * stride_D_head).to(tl.float32)
        acc += dout_res * D_val

    dx_ptrs = dx_ptr + (offs_m[:, None] * stride_dx_seqlen + offs_n[None, :] * stride_dx_hdim)
    tl.store(dx_ptrs, acc.to(dx_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    if HAS_D:
        dD_base = (
            dD_ws_ptr
            + pid_m.to(tl.int64) * stride_dD_m
            + pid_b * stride_dD_batch
            + pid_c * stride_dD_chunk
            + pid_h * stride_dD_head
        )
        prod_d = tl.where(m_mask[:, None] & n_mask[None, :], dout_res * x_res, 0.0)
        dD_scalar = tl.sum(prod_d)
        tl.store(dD_base + pid_n.to(tl.int64) * stride_dD_n, dD_scalar)


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "nchunks",
        "stride_x_batch",
        "stride_dout_batch",
        "stride_dt_batch",
        "stride_dt_head",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
        "stride_cb_batch",
        "stride_seq_idx_batch",
        "stride_dcb_batch",
        "stride_ddA_col_batch",
        "stride_ddA_col_head",
        "stride_ddA_row_batch",
        "stride_ddA_row_head",
    )
)
def _chunk_scan_bwd_dcb_ddA_kernel(
    x_ptr,
    dout_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    cb_ptr,
    seq_idx_ptr,
    dcb_ptr,
    ddA_col_ws_ptr,
    ddA_row_ws_ptr,
    chunk_size,
    hdim,
    seqlen,
    nchunks,
    nheads_ngroups_ratio,
    stride_x_batch,
    stride_x_seqlen,
    stride_x_head,
    stride_x_hdim,
    stride_dout_batch,
    stride_dout_seqlen,
    stride_dout_head,
    stride_dout_hdim,
    stride_dt_batch,
    stride_dt_chunk,
    stride_dt_head,
    stride_dt_csize,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_dA_cs_csize,
    stride_cb_batch,
    stride_cb_chunk,
    stride_cb_group,
    stride_cb_m,
    stride_cb_n,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    stride_dcb_batch,
    stride_dcb_chunk,
    stride_dcb_group,
    stride_dcb_m,
    stride_dcb_n,
    stride_ddA_col_batch,
    stride_ddA_col_chunk,
    stride_ddA_col_head,
    stride_ddA_col_tile,
    stride_ddA_col_csize,
    stride_ddA_row_batch,
    stride_ddA_row_chunk,
    stride_ddA_row_head,
    stride_ddA_row_tile,
    stride_ddA_row_csize,
    X_IS_BF16: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_ROW_WS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    FAST_BF16: tl.constexpr = False,
):
    """Per chunk and group, ``dCB`` summed over the group's heads, and per head the per-tile fp32 partials of the
    diagonal ``ddA`` term (by column, and by row for strictly lower tiles)."""
    # Grid: (tiles_m * tiles_n, ngroups, batch * nchunks); skips strictly upper-triangular tiles.
    pid_g_i32 = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    num_pid_n = tl.cdiv(chunk_size, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    if pid_n * BLOCK_SIZE_N >= (pid_m + 1) * BLOCK_SIZE_M:
        return

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if pid_m * BLOCK_SIZE_M >= chunk_size_limit or pid_n * BLOCK_SIZE_N >= chunk_size_limit:
        return

    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_g = pid_g_i32.to(tl.int64)
    h_start = (pid_g_i32 * nheads_ngroups_ratio).to(tl.int64)

    x_ptr += pid_b * stride_x_batch + pid_c * chunk_size * stride_x_seqlen + h_start * stride_x_head
    dout_ptr += pid_b * stride_dout_batch + pid_c * chunk_size * stride_dout_seqlen + h_start * stride_dout_head
    dt_ptr += pid_b * stride_dt_batch + pid_c * stride_dt_chunk + h_start * stride_dt_head
    dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + h_start * stride_dA_cs_head
    cb_ptr += pid_b * stride_cb_batch + pid_c * stride_cb_chunk + pid_g * stride_cb_group
    dcb_ptr += pid_b * stride_dcb_batch + pid_c * stride_dcb_chunk + pid_g * stride_dcb_group
    ddA_col_ws_ptr += (
        pid_b * stride_ddA_col_batch
        + pid_c * stride_ddA_col_chunk
        + h_start * stride_ddA_col_head
        + pid_m * stride_ddA_col_tile
    )
    if HAS_ROW_WS:
        ddA_row_ws_ptr += (
            pid_b * stride_ddA_row_batch
            + pid_c * stride_ddA_row_chunk
            + h_start * stride_ddA_row_head
            + pid_n * stride_ddA_row_tile
        )
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    m_mask = offs_m < chunk_size_limit
    n_mask = offs_n < chunk_size_limit

    valid = m_mask[:, None] & n_mask[None, :] & (offs_m[:, None] >= offs_n[None, :])
    strict_valid = m_mask[:, None] & n_mask[None, :] & (offs_m[:, None] > offs_n[None, :])
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=m_mask, other=-1)
        seq_n = tl.load(seq_idx_ptr + offs_n * stride_seq_idx_seqlen, mask=n_mask, other=-2)
        same_doc = seq_m[:, None] == seq_n[None, :]
        valid = valid & same_doc
        strict_valid = strict_valid & same_doc

    cb_ptrs = cb_ptr + (offs_m[:, None] * stride_cb_m + offs_n[None, :] * stride_cb_n)
    col_store_mask = offs_n < (chunk_size_limit - 1)
    is_strict_lower_tile = pid_m * BLOCK_SIZE_M >= (pid_n + 1) * BLOCK_SIZE_N

    acc_dcb = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for _ in range(nheads_ngroups_ratio):
        dout_ptrs = dout_ptr + (offs_m[:, None] * stride_dout_seqlen + offs_k[None, :] * stride_dout_hdim)
        x_ptrs = x_ptr + (offs_k[:, None] * stride_x_hdim + offs_n[None, :] * stride_x_seqlen)
        dot_h = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, hdim, BLOCK_SIZE_K):
            k_mask = offs_k < hdim - k
            dout_tile = tl.load(dout_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            x_tile = tl.load(x_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            if FAST_BF16 and X_IS_BF16:
                dot_h = tl.dot(dout_tile.to(tl.bfloat16), x_tile.to(tl.bfloat16), acc=dot_h, out_dtype=tl.float32)
            elif X_IS_BF16:
                dot_h = dot_f32_bf16(dout_tile.to(tl.float32), x_tile.to(tl.bfloat16), dot_h)
            else:
                dot_h = dot_f32_f32(dout_tile.to(tl.float32), x_tile.to(tl.float32), dot_h)
            dout_ptrs += BLOCK_SIZE_K * stride_dout_hdim
            x_ptrs += BLOCK_SIZE_K * stride_x_hdim

        dt_n = tl.load(dt_ptr + offs_n * stride_dt_csize, mask=n_mask, other=0.0).to(tl.float32)
        dA_cs_m = tl.load(dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=m_mask, other=0.0).to(tl.float32)
        dA_cs_n = tl.load(dA_cumsum_ptr + offs_n * stride_dA_cs_csize, mask=n_mask, other=0.0).to(tl.float32)
        diff = tl.where(valid, dA_cs_m[:, None] - dA_cs_n[None, :], 0.0)
        dcb_h = tl.where(valid, dot_h * dt_n[None, :] * fast_exp(diff), 0.0)
        acc_dcb += dcb_h

        # CB loads after the K loop (L1-resident after the group's first head) to keep registers free there, and
        # ddA_row is taken before the cumsum so w_tile dies inside it.
        cb_tile = tl.load(cb_ptrs, mask=strict_valid, other=0.0).to(tl.float32)
        w_tile = tl.where(strict_valid, dcb_h * cb_tile, 0.0)
        if HAS_ROW_WS:
            if is_strict_lower_tile:
                ddA_row = tl.sum(w_tile, axis=1)
                tl.store(ddA_row_ws_ptr + offs_m * stride_ddA_row_csize, ddA_row, mask=m_mask)
            ddA_row_ws_ptr += stride_ddA_row_head

        w_tile = tl.where(strict_valid, tl.cumsum(w_tile, axis=1), 0.0)
        ddA_col = tl.sum(w_tile, axis=0)
        tl.store(ddA_col_ws_ptr + (offs_n + 1) * stride_ddA_col_csize, ddA_col, mask=col_store_mask)

        x_ptr += stride_x_head
        dout_ptr += stride_dout_head
        dt_ptr += stride_dt_head
        dA_cumsum_ptr += stride_dA_cs_head
        ddA_col_ws_ptr += stride_ddA_col_head

    dcb_ptrs = dcb_ptr + (offs_m[:, None] * stride_dcb_m + offs_n[None, :] * stride_dcb_n)
    tl.store(
        dcb_ptrs,
        acc_dcb.to(dcb_ptr.dtype.element_ty),
        mask=(offs_m[:, None] < chunk_size) & (offs_n[None, :] < chunk_size),
    )


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "nchunks",
        "stride_x_batch",
        "stride_dstates_batch",
        "stride_b_batch",
        "stride_c_batch",
        "stride_dcb_batch",
        "stride_dt_batch",
        "stride_dt_head",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
        "stride_seq_idx_batch",
        "stride_db_batch",
        "stride_g_state_batch",
        "stride_g_state_head",
    )
)
def _chunk_state_bwd_db_kernel(
    x_ptr,
    dstates_ptr,
    b_ptr,
    c_ptr,
    dcb_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    db_ptr,
    g_state_ws_ptr,
    chunk_size,
    dstate,
    hdim,
    seqlen,
    nchunks,
    nheads_ngroups_ratio,
    stride_x_batch,
    stride_x_seqlen,
    stride_x_head,
    stride_x_hdim,
    stride_dstates_batch,
    stride_dstates_chunk,
    stride_dstates_head,
    stride_dstates_hdim,
    stride_dstates_dstate,
    stride_b_batch,
    stride_b_seqlen,
    stride_b_group,
    stride_b_dstate,
    stride_c_batch,
    stride_c_seqlen,
    stride_c_group,
    stride_c_dstate,
    stride_dcb_batch,
    stride_dcb_chunk,
    stride_dcb_group,
    stride_dcb_m,
    stride_dcb_cs,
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
    stride_db_batch,
    stride_db_seqlen,
    stride_db_group,
    stride_db_dstate,
    stride_g_state_batch,
    stride_g_state_chunk,
    stride_g_state_head,
    stride_g_state_tile,
    stride_g_state_csize,
    X_IS_BF16: tl.constexpr,
    C_IS_BF16: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_CS: tl.constexpr,
    FAST_BF16: tl.constexpr = False,
):
    """Per chunk and group, ``dB``: the chunk-state term summed over the group's heads plus ``dCB^T @ C``; also per
    head the per-tile ``g_state`` partials of ``ddA``, shifted one token."""
    # Grid: (tiles_m * tiles_n, ngroups, batch * nchunks); loops over heads in group g,
    # then fuses diagonal dB_diag = dCB^T @ C into the same fp32 accumulator.
    pid_g_i32 = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if pid_m * BLOCK_SIZE_M >= chunk_size_limit:
        return

    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_g = pid_g_i32.to(tl.int64)
    h_start = (pid_g_i32 * nheads_ngroups_ratio).to(tl.int64)

    x_ptr += pid_b * stride_x_batch + pid_c * chunk_size * stride_x_seqlen + h_start * stride_x_head
    dstates_ptr += pid_b * stride_dstates_batch + pid_c * stride_dstates_chunk + h_start * stride_dstates_head
    b_ptr += pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_g * stride_b_group
    c_ptr += pid_b * stride_c_batch + pid_c * chunk_size * stride_c_seqlen + pid_g * stride_c_group
    dcb_ptr += pid_b * stride_dcb_batch + pid_c * stride_dcb_chunk + pid_g * stride_dcb_group
    dt_ptr += pid_b * stride_dt_batch + pid_c * stride_dt_chunk + h_start * stride_dt_head
    dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + h_start * stride_dA_cs_head
    db_ptr += pid_b * stride_db_batch + pid_c * chunk_size * stride_db_seqlen + pid_g * stride_db_group
    g_state_ws_ptr += (
        pid_b * stride_g_state_batch
        + pid_c * stride_g_state_chunk
        + h_start * stride_g_state_head
        + pid_n * stride_g_state_tile
    )
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    m_mask = offs_m < chunk_size_limit
    n_mask = offs_n < dstate

    if HAS_SEQ_IDX:
        seq_idx_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=m_mask, other=-1)
        seq_idx_last = tl.load(seq_idx_ptr + (chunk_size_limit - 1) * stride_seq_idx_seqlen)
        same_last = m_mask & (seq_idx_m == seq_idx_last)
    else:
        same_last = m_mask

    b_tile_ptrs = b_ptr + (offs_m[:, None] * stride_b_seqlen + offs_n[None, :] * stride_b_dstate)
    acc_db = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    store_g_mask = offs_m < (chunk_size_limit - 1)

    # 1. Off-diagonal state contribution summed over all heads in group g.
    for _ in range(nheads_ngroups_ratio):
        x_ptrs = x_ptr + (offs_m[:, None] * stride_x_seqlen + offs_k[None, :] * stride_x_hdim)
        ds_ptrs = dstates_ptr + (offs_k[:, None] * stride_dstates_hdim + offs_n[None, :] * stride_dstates_dstate)
        db_h = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, hdim, BLOCK_SIZE_K):
            k_mask = offs_k < hdim - k
            x_tile = tl.load(x_ptrs, mask=same_last[:, None] & k_mask[None, :], other=0.0)
            ds_tile = tl.load(ds_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
            if FAST_BF16 and X_IS_BF16:
                db_h = tl.dot(x_tile.to(tl.bfloat16), ds_tile.to(tl.bfloat16), acc=db_h, out_dtype=tl.float32)
            elif X_IS_BF16:
                db_h = dot_bf16_f32(x_tile.to(tl.bfloat16), ds_tile, db_h)
            else:
                db_h = dot_f32_f32(x_tile.to(tl.float32), ds_tile, db_h)
            x_ptrs += BLOCK_SIZE_K * stride_x_hdim
            ds_ptrs += BLOCK_SIZE_K * stride_dstates_hdim

        dA_cs_last = tl.load(dA_cumsum_ptr + (chunk_size_limit - 1) * stride_dA_cs_csize).to(tl.float32)
        dA_cs_m = tl.load(dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=same_last, other=0.0).to(tl.float32)
        dt_m = tl.load(dt_ptr + offs_m * stride_dt_csize, mask=same_last, other=0.0).to(tl.float32)
        diff = tl.where(same_last, dA_cs_last - dA_cs_m, 0.0)
        scale = tl.where(same_last, fast_exp(diff) * dt_m, 0.0)
        db_h = tl.where(same_last[:, None], db_h * scale[:, None], 0.0)

        # B loads after the K loop (L1-resident after the group's first head) to keep registers free there.
        b_tile = tl.load(b_tile_ptrs, mask=same_last[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        g_state_h = tl.sum(db_h * b_tile, axis=1)
        tl.store(g_state_ws_ptr + (offs_m + 1) * stride_g_state_csize, g_state_h, mask=store_g_mask)

        acc_db += db_h
        x_ptr += stride_x_head
        dstates_ptr += stride_dstates_head
        dt_ptr += stride_dt_head
        dA_cumsum_ptr += stride_dA_cs_head
        g_state_ws_ptr += stride_g_state_head

    # 2. Fused diagonal contribution: acc_db += dCB^T @ C (cs >= m, seq_idx masked).
    #    Caller passes stride_dcb_m = dcb.stride(4) and stride_dcb_cs = dcb.stride(3).
    offs_cs = tl.arange(0, BLOCK_SIZE_CS)
    cs_min = pid_m * BLOCK_SIZE_M
    cs_max = chunk_size_limit
    dcb_ptrs = dcb_ptr + (offs_m[:, None] * stride_dcb_m + (cs_min + offs_cs[None, :]) * stride_dcb_cs)
    c_ptrs = c_ptr + ((cs_min + offs_cs[:, None]) * stride_c_seqlen + offs_n[None, :] * stride_c_dstate)
    if HAS_SEQ_IDX:
        seq_cs_ptrs = seq_idx_ptr + (cs_min + offs_cs) * stride_seq_idx_seqlen

    for cs in range(cs_min, cs_max, BLOCK_SIZE_CS):
        cs_offs = cs + offs_cs
        cs_in_bounds = cs_offs < cs_max
        valid_cs = m_mask[:, None] & cs_in_bounds[None, :] & (cs_offs[None, :] >= offs_m[:, None])
        if HAS_SEQ_IDX:
            seq_cs = tl.load(seq_cs_ptrs, mask=cs_in_bounds, other=-2)
            valid_cs = valid_cs & (seq_idx_m[:, None] == seq_cs[None, :])
            seq_cs_ptrs += BLOCK_SIZE_CS * stride_seq_idx_seqlen

        dcb_tile = tl.load(dcb_ptrs, mask=valid_cs, other=0.0)
        c_k_tile = tl.load(c_ptrs, mask=cs_in_bounds[:, None] & n_mask[None, :], other=0.0)
        if FAST_BF16 and C_IS_BF16:
            acc_db = tl.dot(dcb_tile.to(tl.bfloat16), c_k_tile.to(tl.bfloat16), acc=acc_db, out_dtype=tl.float32)
        elif C_IS_BF16:
            acc_db = dot_f32_bf16(dcb_tile.to(tl.float32), c_k_tile.to(tl.bfloat16), acc_db)
        else:
            acc_db = dot_f32_f32(dcb_tile.to(tl.float32), c_k_tile.to(tl.float32), acc_db)

        dcb_ptrs += BLOCK_SIZE_CS * stride_dcb_cs
        c_ptrs += BLOCK_SIZE_CS * stride_c_seqlen

    db_ptrs = db_ptr + (offs_m[:, None] * stride_db_seqlen + offs_n[None, :] * stride_db_dstate)
    tl.store(db_ptrs, acc_db.to(db_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "nchunks",
        "stride_dout_batch",
        "stride_prev_states_batch",
        "stride_c_batch",
        "stride_b_batch",
        "stride_dcb_batch",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
        "stride_seq_idx_batch",
        "stride_dc_batch",
        "stride_g_prev_batch",
        "stride_g_prev_head",
    )
)
def _chunk_scan_bwd_dc_kernel(
    dout_ptr,
    prev_states_ptr,
    c_ptr,
    b_ptr,
    dcb_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    dc_ptr,
    g_prev_ws_ptr,
    chunk_size,
    dstate,
    hdim,
    seqlen,
    nchunks,
    nheads_ngroups_ratio,
    stride_dout_batch,
    stride_dout_seqlen,
    stride_dout_head,
    stride_dout_hdim,
    stride_prev_states_batch,
    stride_prev_states_chunk,
    stride_prev_states_head,
    stride_prev_states_hdim,
    stride_prev_states_dstate,
    stride_c_batch,
    stride_c_seqlen,
    stride_c_group,
    stride_c_dstate,
    stride_b_batch,
    stride_b_seqlen,
    stride_b_group,
    stride_b_dstate,
    stride_dcb_batch,
    stride_dcb_chunk,
    stride_dcb_group,
    stride_dcb_m,
    stride_dcb_cs,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_dA_cs_csize,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    stride_dc_batch,
    stride_dc_seqlen,
    stride_dc_group,
    stride_dc_dstate,
    stride_g_prev_batch,
    stride_g_prev_chunk,
    stride_g_prev_head,
    stride_g_prev_tile,
    stride_g_prev_csize,
    DOUT_IS_BF16: tl.constexpr,
    B_IS_BF16: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_CS: tl.constexpr,
    FAST_BF16: tl.constexpr = False,
):
    """Per chunk and group, ``dC``: the entering-state term summed over the group's heads plus ``dCB @ B``; also per
    head the per-tile ``g_prev`` partials of ``ddA``."""
    # Grid: (tiles_m * tiles_n, ngroups, batch * nchunks); loops over heads in group g,
    # then fuses diagonal dC_diag = dCB @ B into the same fp32 accumulator.
    pid_g_i32 = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if pid_m * BLOCK_SIZE_M >= chunk_size_limit:
        return

    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_g = pid_g_i32.to(tl.int64)
    h_start = (pid_g_i32 * nheads_ngroups_ratio).to(tl.int64)

    dout_ptr += pid_b * stride_dout_batch + pid_c * chunk_size * stride_dout_seqlen + h_start * stride_dout_head
    prev_states_ptr += (
        pid_b * stride_prev_states_batch + pid_c * stride_prev_states_chunk + h_start * stride_prev_states_head
    )
    c_ptr += pid_b * stride_c_batch + pid_c * chunk_size * stride_c_seqlen + pid_g * stride_c_group
    b_ptr += pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_g * stride_b_group
    dcb_ptr += pid_b * stride_dcb_batch + pid_c * stride_dcb_chunk + pid_g * stride_dcb_group
    dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + h_start * stride_dA_cs_head
    dc_ptr += pid_b * stride_dc_batch + pid_c * chunk_size * stride_dc_seqlen + pid_g * stride_dc_group
    g_prev_ws_ptr += (
        pid_b * stride_g_prev_batch
        + pid_c * stride_g_prev_chunk
        + h_start * stride_g_prev_head
        + pid_n * stride_g_prev_tile
    )
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    m_mask = offs_m < chunk_size_limit
    n_mask = offs_n < dstate

    if HAS_SEQ_IDX:
        seq_idx_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=m_mask, other=-1)
        prev_offset = tl.where(pid_c_i32 > 0, -stride_seq_idx_seqlen, 0).to(tl.int64)
        seq_idx_prev = tl.load(seq_idx_ptr + prev_offset)
        same_prev = m_mask & (seq_idx_m == seq_idx_prev)
    else:
        same_prev = m_mask

    c_tile_ptrs = c_ptr + (offs_m[:, None] * stride_c_seqlen + offs_n[None, :] * stride_c_dstate)
    acc_dc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # 1. Off-diagonal state contribution summed over all heads in group g.
    for _ in range(nheads_ngroups_ratio):
        dout_ptrs = dout_ptr + (offs_m[:, None] * stride_dout_seqlen + offs_k[None, :] * stride_dout_hdim)
        ps_ptrs = prev_states_ptr + (
            offs_k[:, None] * stride_prev_states_hdim + offs_n[None, :] * stride_prev_states_dstate
        )
        dc_h = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, hdim, BLOCK_SIZE_K):
            k_mask = offs_k < hdim - k
            dout_tile = tl.load(dout_ptrs, mask=same_prev[:, None] & k_mask[None, :], other=0.0)
            ps_tile = tl.load(ps_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
            if FAST_BF16 and (DOUT_IS_BF16 or B_IS_BF16):
                dc_h = tl.dot(dout_tile.to(tl.bfloat16), ps_tile.to(tl.bfloat16), acc=dc_h, out_dtype=tl.float32)
            elif DOUT_IS_BF16:
                dc_h = dot_bf16_f32(dout_tile.to(tl.bfloat16), ps_tile, dc_h)
            else:
                dc_h = dot_f32_f32(dout_tile.to(tl.float32), ps_tile, dc_h)
            dout_ptrs += BLOCK_SIZE_K * stride_dout_hdim
            ps_ptrs += BLOCK_SIZE_K * stride_prev_states_hdim

        dA_cs_m = tl.load(dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=same_prev, other=0.0).to(tl.float32)
        scale = tl.where(same_prev, fast_exp(tl.where(same_prev, dA_cs_m, 0.0)), 0.0)
        dc_h = tl.where(same_prev[:, None], dc_h * scale[:, None], 0.0)

        # C loads after the K loop (L1-resident after the group's first head) to keep registers free there.
        c_tile = tl.load(c_tile_ptrs, mask=same_prev[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        g_prev_h = tl.sum(dc_h * c_tile, axis=1)
        tl.store(g_prev_ws_ptr + offs_m * stride_g_prev_csize, g_prev_h, mask=m_mask)

        acc_dc += dc_h
        dout_ptr += stride_dout_head
        prev_states_ptr += stride_prev_states_head
        dA_cumsum_ptr += stride_dA_cs_head
        g_prev_ws_ptr += stride_g_prev_head

    # 2. Fused diagonal contribution: acc_dc += dCB @ B (0 <= cs <= m, seq_idx masked).
    #    Caller passes stride_dcb_m = dcb.stride(3) and stride_dcb_cs = dcb.stride(4).
    offs_cs = tl.arange(0, BLOCK_SIZE_CS)
    cs_max = tl.minimum((pid_m + 1) * BLOCK_SIZE_M, chunk_size_limit)
    dcb_ptrs = dcb_ptr + (offs_m[:, None] * stride_dcb_m + offs_cs[None, :] * stride_dcb_cs)
    b_ptrs = b_ptr + (offs_cs[:, None] * stride_b_seqlen + offs_n[None, :] * stride_b_dstate)
    if HAS_SEQ_IDX:
        seq_cs_ptrs = seq_idx_ptr + offs_cs * stride_seq_idx_seqlen

    for cs in range(0, cs_max, BLOCK_SIZE_CS):
        cs_offs = cs + offs_cs
        cs_in_bounds = cs_offs < cs_max
        valid_cs = m_mask[:, None] & cs_in_bounds[None, :] & (offs_m[:, None] >= cs_offs[None, :])
        if HAS_SEQ_IDX:
            seq_cs = tl.load(seq_cs_ptrs, mask=cs_in_bounds, other=-2)
            valid_cs = valid_cs & (seq_idx_m[:, None] == seq_cs[None, :])
            seq_cs_ptrs += BLOCK_SIZE_CS * stride_seq_idx_seqlen

        dcb_tile = tl.load(dcb_ptrs, mask=valid_cs, other=0.0)
        b_k_tile = tl.load(b_ptrs, mask=cs_in_bounds[:, None] & n_mask[None, :], other=0.0)
        if FAST_BF16 and B_IS_BF16:
            acc_dc = tl.dot(dcb_tile.to(tl.bfloat16), b_k_tile.to(tl.bfloat16), acc=acc_dc, out_dtype=tl.float32)
        elif B_IS_BF16:
            acc_dc = dot_f32_bf16(dcb_tile.to(tl.float32), b_k_tile.to(tl.bfloat16), acc_dc)
        else:
            acc_dc = dot_f32_f32(dcb_tile.to(tl.float32), b_k_tile.to(tl.float32), acc_dc)

        dcb_ptrs += BLOCK_SIZE_CS * stride_dcb_cs
        b_ptrs += BLOCK_SIZE_CS * stride_b_seqlen

    dc_ptrs = dc_ptr + (offs_m[:, None] * stride_dc_seqlen + offs_n[None, :] * stride_dc_dstate)
    tl.store(dc_ptrs, acc_dc.to(dc_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(
    do_not_specialize=(
        "batch",
        "seqlen",
        "stride_ddA_col_batch",
        "stride_ddA_col_head",
        "stride_ddA_row_batch",
        "stride_ddA_row_head",
        "stride_g_state_batch",
        "stride_g_state_head",
        "stride_g_prev_batch",
        "stride_g_prev_head",
        "stride_ddA_last_batch",
        "stride_ddA_last_head",
        "stride_ddt_out_batch",
        "stride_ddt_out_head",
        "stride_dt_batch",
        "stride_ddt_batch",
        "stride_dA_ws_batch",
        "stride_ddt_bias_ws_batch",
    )
)
def _chunk_cumsum_bwd_kernel(
    ddA_col_ws_ptr,
    ddA_row_ws_ptr,
    g_state_ws_ptr,
    g_prev_ws_ptr,
    ddA_last_ws_ptr,
    ddt_out_ws_ptr,
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    ddt_ptr,
    dA_ws_ptr,
    ddt_bias_ws_ptr,
    batch,
    seqlen,
    nheads,
    chunk_size,
    n_blocks_sp,
    dt_min,
    dt_max,
    stride_ddA_col_batch,
    stride_ddA_col_chunk,
    stride_ddA_col_head,
    stride_ddA_col_tile,
    stride_ddA_col_csize,
    stride_ddA_row_batch,
    stride_ddA_row_chunk,
    stride_ddA_row_head,
    stride_ddA_row_tile,
    stride_ddA_row_csize,
    stride_g_state_batch,
    stride_g_state_chunk,
    stride_g_state_head,
    stride_g_state_tile,
    stride_g_state_csize,
    stride_g_prev_batch,
    stride_g_prev_chunk,
    stride_g_prev_head,
    stride_g_prev_tile,
    stride_g_prev_csize,
    stride_ddA_last_batch,
    stride_ddA_last_chunk,
    stride_ddA_last_head,
    stride_ddA_last_block,
    stride_ddt_out_batch,
    stride_ddt_out_chunk,
    stride_ddt_out_head,
    stride_ddt_out_tile,
    stride_ddt_out_csize,
    stride_dt_batch,
    stride_dt_seqlen,
    stride_dt_head,
    stride_A_head,
    stride_dt_bias_head,
    stride_ddt_batch,
    stride_ddt_seqlen,
    stride_ddt_head,
    stride_dA_ws_batch,
    stride_dA_ws_chunk,
    stride_dA_ws_head,
    stride_ddt_bias_ws_batch,
    stride_ddt_bias_ws_chunk,
    stride_ddt_bias_ws_head,
    DT_SOFTPLUS: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_ROW_WS: tl.constexpr,
    N_TILES_COL: tl.constexpr,
    N_TILES_ROW: tl.constexpr,
    BLOCK_SIZE_M_DCB: tl.constexpr,
    BLOCK_SIZE_N_DCB: tl.constexpr,
    N_TILES_DB: tl.constexpr,
    N_TILES_DC: tl.constexpr,
    N_TILES_DX: tl.constexpr,
    BLOCK_SIZE_SP: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_CHUNK: tl.constexpr,
):
    """Per chunk, sums the tile partials into ``ddA`` and backpropagates it with ``ddt_out`` through ``dA = A * dt``,
    the clamp, softplus and ``dt_bias``: writes ``ddt`` and per-chunk partials of ``dA`` and ``ddt_bias``."""
    pid_b = tl.program_id(axis=0).to(tl.int64)
    pid_c = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2)

    ddA_col_ws_ptr += pid_b * stride_ddA_col_batch + pid_c * stride_ddA_col_chunk
    if HAS_ROW_WS:
        ddA_row_ws_ptr += pid_b * stride_ddA_row_batch + pid_c * stride_ddA_row_chunk
    g_state_ws_ptr += pid_b * stride_g_state_batch + pid_c * stride_g_state_chunk
    g_prev_ws_ptr += pid_b * stride_g_prev_batch + pid_c * stride_g_prev_chunk
    ddA_last_ws_ptr += pid_b * stride_ddA_last_batch + pid_c * stride_ddA_last_chunk
    ddt_out_ws_ptr += pid_b * stride_ddt_out_batch + pid_c * stride_ddt_out_chunk
    dt_ptr += pid_b * stride_dt_batch + pid_c * chunk_size * stride_dt_seqlen
    ddt_ptr += pid_b * stride_ddt_batch + pid_c * chunk_size * stride_ddt_seqlen
    dA_ws_ptr += pid_b * stride_dA_ws_batch + pid_c * stride_dA_ws_chunk
    if HAS_DT_BIAS:
        ddt_bias_ws_ptr += pid_b * stride_ddt_bias_ws_batch + pid_c * stride_ddt_bias_ws_chunk

    offs_h = pid_h * BLOCK_SIZE_H + tl.arange(0, BLOCK_SIZE_H)
    offs_c = tl.arange(0, BLOCK_SIZE_CHUNK)
    chunk_size_limit = tl.minimum(chunk_size, seqlen - tl.program_id(axis=1) * chunk_size)
    h_mask = offs_h < nheads
    valid_mask = h_mask[:, None] & (offs_c[None, :] < chunk_size_limit)

    # 1. Deterministic sums of the tile workspaces: ddA_diag (columns, plus the reverse cumsum of the off-diagonal
    #    rows), g_state, g_prev, ddt_out and ddA_last. They are not zero-filled, so each mask reads exactly the slots
    #    its producer wrote.
    ddA_diag = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_CHUNK), dtype=tl.float32)
    col_base = ddA_col_ws_ptr + (offs_h[:, None] * stride_ddA_col_head + offs_c[None, :] * stride_ddA_col_csize)
    for t in tl.static_range(N_TILES_COL):
        col_upper = (((t + 1) * BLOCK_SIZE_M_DCB + BLOCK_SIZE_N_DCB - 1) // BLOCK_SIZE_N_DCB) * BLOCK_SIZE_N_DCB
        col_tile_mask = (
            valid_mask
            & ((t * BLOCK_SIZE_M_DCB) < chunk_size_limit)
            & (offs_c[None, :] > 0)
            & (offs_c[None, :] <= col_upper)
        )
        ddA_diag += tl.load(col_base + t * stride_ddA_col_tile, mask=col_tile_mask, other=0.0)

    if HAS_ROW_WS:
        row_base = ddA_row_ws_ptr + (offs_h[:, None] * stride_ddA_row_head + offs_c[None, :] * stride_ddA_row_csize)
        for tn in tl.static_range(N_TILES_ROW):
            boundary = (tn + 1) * BLOCK_SIZE_N_DCB
            r_tile = tl.load(
                row_base + tn * stride_ddA_row_tile,
                mask=valid_mask & (offs_c[None, :] >= boundary),
                other=0.0,
            )
            r_rev = tl.cumsum(r_tile, axis=1, reverse=True)
            ddA_diag += tl.where(valid_mask & (offs_c[None, :] > boundary), r_rev, 0.0)

    g_state = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_CHUNK), dtype=tl.float32)
    gs_base = g_state_ws_ptr + (offs_h[:, None] * stride_g_state_head + offs_c[None, :] * stride_g_state_csize)
    gs_mask = valid_mask & (offs_c[None, :] > 0)
    for t in tl.static_range(N_TILES_DB):
        g_state += tl.load(gs_base + t * stride_g_state_tile, mask=gs_mask, other=0.0)
    ddA_next = tl.cumsum(g_state, axis=1)

    g_prev = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_CHUNK), dtype=tl.float32)
    gp_base = g_prev_ws_ptr + (offs_h[:, None] * stride_g_prev_head + offs_c[None, :] * stride_g_prev_csize)
    for t in tl.static_range(N_TILES_DC):
        g_prev += tl.load(gp_base + t * stride_g_prev_tile, mask=valid_mask, other=0.0)

    offs_sp = tl.arange(0, BLOCK_SIZE_SP)
    sp_mask = h_mask[:, None] & (offs_sp[None, :] < n_blocks_sp)
    ddA_last_blk = tl.load(
        ddA_last_ws_ptr + (offs_h[:, None] * stride_ddA_last_head + offs_sp[None, :] * stride_ddA_last_block),
        mask=sp_mask,
        other=0.0,
    )
    ddA_last = tl.sum(ddA_last_blk, axis=1)
    g_prev = g_prev + tl.where(h_mask[:, None] & (offs_c[None, :] == (chunk_size_limit - 1)), ddA_last[:, None], 0.0)
    ddA_prev = tl.cumsum(g_prev, axis=1, reverse=True)

    ddA = tl.where(valid_mask, ddA_diag + ddA_next + ddA_prev, 0.0)

    ddt_out = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_CHUNK), dtype=tl.float32)
    ddt_base = ddt_out_ws_ptr + (offs_h[:, None] * stride_ddt_out_head + offs_c[None, :] * stride_ddt_out_csize)
    for t in tl.static_range(N_TILES_DX):
        ddt_out += tl.load(ddt_base + t * stride_ddt_out_tile, mask=valid_mask, other=0.0)

    # 2. Replay the forward dt preprocessing in dt's dtype for the clamp and softplus masks.
    dt_in_dtype = dt_ptr.dtype.element_ty
    dt_ptrs = dt_ptr + (offs_h[:, None] * stride_dt_head + offs_c[None, :] * stride_dt_seqlen)
    dt_raw = tl.load(dt_ptrs, mask=valid_mask, other=0.0)
    if HAS_DT_BIAS:
        dt_bias_val = tl.load(dt_bias_ptr + offs_h * stride_dt_bias_head, mask=h_mask, other=0.0).to(dt_in_dtype)
        dt_raw = (dt_raw.to(tl.float32) + dt_bias_val[:, None].to(tl.float32)).to(dt_in_dtype)
    dt_presoftplus = dt_raw.to(tl.float32)
    if DT_SOFTPLUS:
        dt_raw = softplus(dt_presoftplus).to(dt_in_dtype)
    dt_preclamp = dt_raw.to(tl.float32)

    dt_val = tl.where(valid_mask, tl.minimum(tl.maximum(dt_preclamp, dt_min), dt_max), 0.0)

    # 3. Backprop through dA = A * dt_val, clamp, softplus, and dt_bias.
    A_val = tl.load(A_ptr + offs_h * stride_A_head, mask=h_mask, other=0.0).to(tl.float32)
    dA_part = tl.sum(ddA * dt_val, axis=1)
    tl.store(dA_ws_ptr + offs_h * stride_dA_ws_head, dA_part, mask=h_mask)

    ddt_clamped = ddA * A_val[:, None] + ddt_out
    clamp_mask = (dt_preclamp < dt_min) | (dt_preclamp > dt_max)
    ddt = tl.where(valid_mask & (~clamp_mask), ddt_clamped, 0.0)
    if DT_SOFTPLUS:
        ddt = tl.where(dt_presoftplus <= 20.0, ddt * tl.sigmoid(dt_presoftplus), ddt)

    ddt_ptrs = ddt_ptr + (offs_h[:, None] * stride_ddt_head + offs_c[None, :] * stride_ddt_seqlen)
    tl.store(ddt_ptrs, ddt.to(ddt_ptr.dtype.element_ty), mask=valid_mask)

    if HAS_DT_BIAS:
        ddt_bias_part = tl.sum(ddt, axis=1)
        tl.store(ddt_bias_ws_ptr + offs_h * stride_ddt_bias_ws_head, ddt_bias_part, mask=h_mask)


@triton.jit(
    do_not_specialize=(
        "n_items",
        "n_d_items",
    )
)
def _reduce_param_grads_kernel(
    dA_ws_ptr,
    ddt_bias_ws_ptr,
    dD_ws_ptr,
    dA_ptr,
    ddt_bias_ptr,
    dD_ptr,
    n_items,
    n_d_items,
    nheads,
    HAS_DT_BIAS: tl.constexpr,
    HAS_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Per head block, the fixed-order sums of the per-chunk partials of ``dA``, ``ddt_bias`` and a per-head ``D``'s
    gradient, cast to each parameter's dtype: one launch for the three, deterministic."""
    pid_h = tl.program_id(axis=0)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < nheads
    offs_r = tl.arange(0, BLOCK_R)

    # An int64 zero: adding it widens the row offsets so the address math cannot overflow int32.
    zero_i64 = pid_h.to(tl.int64) - pid_h.to(tl.int64)
    nheads_i64 = zero_i64 + nheads
    offs_h_i64 = zero_i64 + offs_h

    acc_A = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if HAS_DT_BIAS:
        acc_bias = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for r0 in range(0, n_items, BLOCK_R):
        r_idx = r0 + offs_r
        r_mask = r_idx < n_items
        ptrs_off = (zero_i64 + r_idx[:, None]) * nheads_i64 + offs_h_i64[None, :]
        mask_2d = r_mask[:, None] & h_mask[None, :]
        acc_A += tl.sum(tl.load(dA_ws_ptr + ptrs_off, mask=mask_2d, other=0.0), axis=0)
        if HAS_DT_BIAS:
            acc_bias += tl.sum(tl.load(ddt_bias_ws_ptr + ptrs_off, mask=mask_2d, other=0.0), axis=0)

    tl.store(dA_ptr + offs_h, acc_A.to(dA_ptr.dtype.element_ty), mask=h_mask)
    if HAS_DT_BIAS:
        tl.store(ddt_bias_ptr + offs_h, acc_bias.to(ddt_bias_ptr.dtype.element_ty), mask=h_mask)

    if HAS_D:
        acc_D = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for r0 in range(0, n_d_items, BLOCK_R):
            r_idx = r0 + offs_r
            r_mask = r_idx < n_d_items
            ptrs_off = (zero_i64 + r_idx[:, None]) * nheads_i64 + offs_h_i64[None, :]
            mask_2d = r_mask[:, None] & h_mask[None, :]
            acc_D += tl.sum(tl.load(dD_ws_ptr + ptrs_off, mask=mask_2d, other=0.0), axis=0)
        tl.store(dD_ptr + offs_h, acc_D.to(dD_ptr.dtype.element_ty), mask=h_mask)


def launch_chunk_cumsum_backward(
    ddA_col_ws: torch.Tensor,
    ddA_row_ws: torch.Tensor | None,
    g_state_ws: torch.Tensor,
    g_prev_ws: torch.Tensor,
    ddA_last_ws: torch.Tensor,
    ddt_ws: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    dt_bias: torch.Tensor | None,
    chunk_size: int,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
    *,
    n_tiles_dcb_m: int,
    n_tiles_row_strict: int,
    block_m_dcb: int,
    block_n_dcb: int,
    n_tiles_db_n: int,
    n_tiles_dc_n: int,
    n_tiles_dx_n: int,
    n_blocks_sp: int,
    cfg: dict[str, int],
    ddt_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Sum the backward tile workspaces into ``ddA``, backprop through ``dt``, and emit ``(ddt, dA_ws, ddt_bias_ws)``."""
    batch, length, nheads = dt.shape
    nchunks = math.ceil(length / chunk_size)
    device = dt.device
    has_dt_bias = dt_bias is not None
    has_row_ws = ddA_row_ws is not None and n_tiles_row_strict > 0
    ddA_row_strides = (
        (
            ddA_row_ws.stride(0),
            ddA_row_ws.stride(2),
            ddA_row_ws.stride(1),
            ddA_row_ws.stride(3),
            ddA_row_ws.stride(4),
        )
        if has_row_ws
        else (0, 0, 0, 0, 0)
    )
    ddt = ddt_out if ddt_out is not None else torch.empty((batch, length, nheads), device=device, dtype=dt.dtype)
    dA_ws = torch.empty((batch, nchunks, nheads), device=device, dtype=torch.float32)
    ddt_bias_ws = torch.empty((batch, nchunks, nheads), device=device, dtype=torch.float32) if has_dt_bias else None
    block_chunk = max(16, triton.next_power_of_2(chunk_size))
    block_sp = max(16, triton.next_power_of_2(n_blocks_sp))
    dt_min_q = quantize_dt_bound(dt_min, dt.dtype)
    dt_max_q = quantize_dt_bound(dt_max, dt.dtype)
    grid_cs_bwd = (batch, nchunks, triton.cdiv(nheads, cfg["BLOCK_SIZE_H"]))
    _chunk_cumsum_bwd_kernel[grid_cs_bwd](
        ddA_col_ws,
        ddA_row_ws,
        g_state_ws,
        g_prev_ws,
        ddA_last_ws,
        ddt_ws,
        dt,
        A,
        dt_bias,
        ddt,
        dA_ws,
        ddt_bias_ws,
        batch,
        length,
        nheads,
        chunk_size,
        n_blocks_sp,
        dt_min_q,
        dt_max_q,
        ddA_col_ws.stride(0),
        ddA_col_ws.stride(2),
        ddA_col_ws.stride(1),
        ddA_col_ws.stride(3),
        ddA_col_ws.stride(4),
        *ddA_row_strides,
        g_state_ws.stride(0),
        g_state_ws.stride(2),
        g_state_ws.stride(1),
        g_state_ws.stride(3),
        g_state_ws.stride(4),
        g_prev_ws.stride(0),
        g_prev_ws.stride(2),
        g_prev_ws.stride(1),
        g_prev_ws.stride(3),
        g_prev_ws.stride(4),
        ddA_last_ws.stride(0),
        ddA_last_ws.stride(2),
        ddA_last_ws.stride(1),
        ddA_last_ws.stride(3),
        ddt_ws.stride(0),
        ddt_ws.stride(2),
        ddt_ws.stride(1),
        ddt_ws.stride(3),
        ddt_ws.stride(4),
        *dt.stride(),
        A.stride(0),
        dt_bias.stride(0) if has_dt_bias else 0,
        *ddt.stride(),
        *dA_ws.stride(),
        *(
            (ddt_bias_ws.stride(0), ddt_bias_ws.stride(1), ddt_bias_ws.stride(2))
            if ddt_bias_ws is not None
            else (0, 0, 0)
        ),
        DT_SOFTPLUS=bool(dt_softplus),
        HAS_DT_BIAS=has_dt_bias,
        HAS_ROW_WS=has_row_ws,
        N_TILES_COL=n_tiles_dcb_m,
        N_TILES_ROW=n_tiles_row_strict,
        BLOCK_SIZE_M_DCB=block_m_dcb,
        BLOCK_SIZE_N_DCB=block_n_dcb,
        N_TILES_DB=n_tiles_db_n,
        N_TILES_DC=n_tiles_dc_n,
        N_TILES_DX=n_tiles_dx_n,
        BLOCK_SIZE_SP=block_sp,
        BLOCK_SIZE_H=cfg["BLOCK_SIZE_H"],
        BLOCK_SIZE_CHUNK=block_chunk,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return ddt, dA_ws, ddt_bias_ws


def launch_reduce_param_grads(
    dA_ws: torch.Tensor,
    ddt_bias_ws: torch.Tensor | None,
    dD_ws: torch.Tensor | None,
    *,
    A_dtype: torch.dtype,
    dt_bias_dtype: torch.dtype | None,
    D_dtype: torch.dtype | None,
    n_items: int,
    n_d_items: int,
    nheads: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Deterministic reduction of per-chunk ``dA``, ``ddt_bias`` and ``dD`` partials in one Triton launch."""
    device = dA_ws.device
    has_dt_bias = ddt_bias_ws is not None and dt_bias_dtype is not None
    has_d = dD_ws is not None and D_dtype is not None
    dA = torch.empty((nheads,), device=device, dtype=A_dtype)
    ddt_bias = torch.empty((nheads,), device=device, dtype=dt_bias_dtype) if has_dt_bias else None
    dD = torch.empty((nheads,), device=device, dtype=D_dtype) if has_d else None
    block_h = 16
    block_r = 64
    grid_red = (triton.cdiv(nheads, block_h),)
    _reduce_param_grads_kernel[grid_red](
        dA_ws,
        ddt_bias_ws,
        dD_ws,
        dA,
        ddt_bias,
        dD,
        n_items,
        n_d_items,
        nheads,
        HAS_DT_BIAS=has_dt_bias,
        HAS_D=has_d,
        BLOCK_H=block_h,
        BLOCK_R=block_r,
        num_warps=4,
        num_stages=1,
    )
    return dA, ddt_bias, dD


def chunk_scan_backward(
    dout: torch.Tensor,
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
    dfinal_states: torch.Tensor | None = None,
    *,
    dt_out: torch.Tensor | None = None,
    dA_cumsum: torch.Tensor | None = None,
    states: torch.Tensor | None = None,
    cb: torch.Tensor | None = None,
    compute_dinitial_states: bool | None = None,
    fast_bf16: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Gradients of the chunk scan, ``(dx, ddt, dA, dB, dC, dD, ddt_bias, dinitial_states)``, each in its input's
    dtype, accumulated in fp32 with deterministic reductions; ``dD``, ``ddt_bias`` and ``dinitial_states`` are ``None``
    when that input is ``None`` (``dinitial_states`` also when ``compute_dinitial_states`` is false).

    Takes the forward's ``dt_out``, ``dA_cumsum``, ``states`` and ``cb`` when the caller saved them, so no forward
    kernel runs again, and recomputes any it omits. Raises ``ValueError`` on a non-CUDA input or heads not divisible
    by groups.
    """
    if not hidden_states.is_cuda:
        raise ValueError("chunk_scan_backward requires CUDA tensors")

    batch, length, nheads, headdim = hidden_states.shape
    _, _, ngroups, dstate = B.shape
    if nheads % ngroups != 0:
        raise ValueError(f"nheads ({nheads}) must be divisible by ngroups ({ngroups})")

    if dt_limit is None:
        dt_min, dt_max = 0.0, float("inf")
    else:
        dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])

    write_dinit = (
        (initial_states is not None)
        if compute_dinitial_states is None
        else (bool(compute_dinitial_states) and (initial_states is not None))
    )

    if batch == 0 or length == 0:
        dx = torch.zeros_like(hidden_states)
        ddt = torch.zeros_like(dt)
        dA = torch.zeros_like(A)
        dB = torch.zeros_like(B)
        dC = torch.zeros_like(C)
        dD = torch.zeros_like(D) if D is not None else None
        ddt_bias = torch.zeros_like(dt_bias) if dt_bias is not None else None
        if write_dinit:
            dinit = (
                dfinal_states.to(dtype=initial_states.dtype, device=initial_states.device).clone()
                if dfinal_states is not None
                else torch.zeros_like(initial_states)
            )
        else:
            dinit = None
        return dx, ddt, dA, dB, dC, dD, ddt_bias, dinit

    seq_idx = seq_idx.to(torch.int32) if seq_idx is not None else None
    dout, hidden_states, dt, A, B, C, D, dt_bias, seq_idx = with_unit_inner_stride(
        dout, hidden_states, dt, A, B, C, D, dt_bias, seq_idx
    )
    initial_states = initial_states.contiguous() if initial_states is not None else None
    dfinal_states = dfinal_states.contiguous() if dfinal_states is not None else None

    device = hidden_states.device
    nchunks = math.ceil(length / chunk_size)
    nheads_ngroups_ratio = nheads // ngroups
    has_seq_idx = seq_idx is not None
    seq_strides = (seq_idx.stride(0), seq_idx.stride(1)) if has_seq_idx else (0, 0)
    x_is_bf16 = hidden_states.dtype == torch.bfloat16
    b_is_bf16 = B.dtype == torch.bfloat16
    c_is_bf16 = C.dtype == torch.bfloat16
    dout_is_bf16 = dout.dtype == torch.bfloat16

    fwd_cfgs = get_forward_kernel_configs(chunk_size, headdim, dstate, device)
    cfgs = get_backward_kernel_configs(chunk_size, headdim, dstate, device)

    with torch.cuda.device(device):
        # 0. Recompute only the intermediates the caller did not pass.
        if dt_out is None or dA_cumsum is None:
            dt_out, dA_cumsum = launch_chunk_cumsum_forward(
                dt, A, chunk_size, dt_bias, dt_softplus, dt_min, dt_max, seq_idx, fwd_cfgs["chunk_cumsum"]
            )
        if cb is None:
            cb = launch_bmm_chunk_forward(C, B, chunk_size, seq_idx, fwd_cfgs["bmm_chunk"], fast_bf16=fast_bf16)
        if states is None:
            states = launch_chunk_state_forward(
                hidden_states, B, dt_out, dA_cumsum, chunk_size, seq_idx, fwd_cfgs["chunk_state"], fast_bf16=fast_bf16
            )
            states, _ = launch_state_passing_forward_in_place(
                states, dA_cumsum, length, chunk_size, initial_states, seq_idx, False, fwd_cfgs["state_passing"]
            )

        # 1. dprev_states from off-diagonal scan output (fp32)
        ds_cfg = cfgs["bwd_dstates"]
        dstates = torch.empty((batch, nchunks, nheads, headdim, dstate), device=device, dtype=torch.float32)
        grid_dstates = (
            triton.cdiv(headdim, ds_cfg["BLOCK_SIZE_M"]) * triton.cdiv(dstate, ds_cfg["BLOCK_SIZE_N"]),
            nheads,
            batch * nchunks,
        )
        _chunk_scan_bwd_dstates_kernel[grid_dstates](
            dout,
            C,
            dstates,
            dA_cumsum,
            seq_idx,
            headdim,
            dstate,
            chunk_size,
            length,
            nchunks,
            nheads_ngroups_ratio,
            *dout.stride(),
            *C.stride(),
            *dstates.stride(),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            *seq_strides,
            C_IS_BF16=c_is_bf16,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SIZE_M=ds_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=ds_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=ds_cfg["BLOCK_SIZE_K"],
            FAST_BF16=fast_bf16,
            num_warps=ds_cfg["num_warps"],
            num_stages=ds_cfg["num_stages"],
        )

        # 2. In-place parallel reverse state passing -> dS_intra (in dstates), ddA_last_ws, dinitial_states
        sp_cfg = cfgs["state_passing_bwd"]
        dim = headdim * dstate
        n_blocks_sp = triton.cdiv(dim, sp_cfg["BLOCK_SIZE_D"])
        dstates_flat = dstates.view(batch, nchunks, nheads, dim)
        states_flat = states.view(batch, nchunks, nheads, dim)
        dfinal_flat = dfinal_states.reshape(batch, nheads, dim) if dfinal_states is not None else None
        dinitial_states = (
            torch.empty((batch, nheads, headdim, dstate), device=device, dtype=initial_states.dtype)
            if write_dinit
            else None
        )
        dinit_flat = dinitial_states.view(batch, nheads, dim) if dinitial_states is not None else None
        dA_chunk_last = dA_cumsum[:, :, :, -1]
        ddA_last_ws = torch.empty((batch, nheads, nchunks, n_blocks_sp), device=device, dtype=torch.float32)

        grid_sp_bwd = (n_blocks_sp, batch, nheads)
        _state_passing_bwd_kernel[grid_sp_bwd](
            dstates_flat,
            states_flat,
            dA_chunk_last,
            dfinal_flat,
            seq_idx,
            ddA_last_ws,
            dinit_flat,
            dim,
            nchunks,
            length,
            chunk_size,
            *dstates_flat.stride(),
            *states_flat.stride(),
            dA_chunk_last.stride(0),
            dA_chunk_last.stride(2),
            dA_chunk_last.stride(1),
            *(
                (dfinal_flat.stride(0), dfinal_flat.stride(1), dfinal_flat.stride(2))
                if dfinal_flat is not None
                else (0, 0, 0)
            ),
            *seq_strides,
            ddA_last_ws.stride(0),
            ddA_last_ws.stride(2),
            ddA_last_ws.stride(1),
            ddA_last_ws.stride(3),
            *(
                (dinit_flat.stride(0), dinit_flat.stride(1), dinit_flat.stride(2))
                if dinit_flat is not None
                else (0, 0, 0)
            ),
            HAS_DFINAL_STATES=dfinal_flat is not None,
            WRITE_DINITSTATES=dinit_flat is not None,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SIZE_C=sp_cfg["BLOCK_SIZE_C"],
            BLOCK_SIZE_D=sp_cfg["BLOCK_SIZE_D"],
            num_warps=sp_cfg["num_warps"],
            num_stages=sp_cfg["num_stages"],
        )

        # 3. Fused dx, ddt_out workspace, and deterministic dD workspace
        dx_cfg = cfgs["bwd_dx"]
        n_tiles_dx_m = triton.cdiv(chunk_size, dx_cfg["BLOCK_SIZE_M"])
        n_tiles_dx_n = triton.cdiv(headdim, dx_cfg["BLOCK_SIZE_N"])
        dx = torch.empty((batch, length, nheads, headdim), device=device, dtype=hidden_states.dtype)
        ddt_ws = torch.empty((batch, nheads, nchunks, n_tiles_dx_n, chunk_size), device=device, dtype=torch.float32)

        has_d = D is not None
        if has_d:
            dD_ws = torch.empty(
                (n_tiles_dx_m, n_tiles_dx_n, batch, nchunks, nheads), device=device, dtype=torch.float32
            )
            dD_strides = dD_ws.stride()
        else:
            dD_ws = None
            dD_strides = (0, 0, 0, 0, 0)

        grid_dx = (n_tiles_dx_m * n_tiles_dx_n, nheads, batch * nchunks)
        _chunk_scan_chunk_state_bwd_dx_kernel[grid_dx](
            hidden_states,
            cb,
            dout,
            dt_out,
            dA_cumsum,
            seq_idx,
            D,
            B,
            dstates,
            dx,
            ddt_ws,
            dD_ws,
            chunk_size,
            headdim,
            dstate,
            length,
            nchunks,
            nheads_ngroups_ratio,
            *hidden_states.stride(),
            cb.stride(0),
            cb.stride(1),
            cb.stride(2),
            cb.stride(4),  # transposed: stride_cb_m -> col m of CB
            cb.stride(3),  # transposed: stride_cb_k -> row k of CB
            *dout.stride(),
            dt_out.stride(0),
            dt_out.stride(2),
            dt_out.stride(1),
            dt_out.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            *seq_strides,
            D.stride(0) if has_d else 0,
            *B.stride(),
            *dstates.stride(),
            *dx.stride(),
            ddt_ws.stride(0),
            ddt_ws.stride(2),
            ddt_ws.stride(1),
            ddt_ws.stride(3),
            ddt_ws.stride(4),
            *dD_strides,
            B_IS_BF16=b_is_bf16,
            DOUT_IS_BF16=dout_is_bf16,
            HAS_D=has_d,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SIZE_M=dx_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=dx_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=dx_cfg["BLOCK_SIZE_K"],
            FAST_BF16=fast_bf16,
            num_warps=dx_cfg["num_warps"],
            num_stages=dx_cfg["num_stages"],
        )

        # 4. Fused causal per-group dCB and stable diagonal ddA_diag
        dcb_cfg = cfgs["bwd_dcb_ddA"]
        n_tiles_dcb_m = triton.cdiv(chunk_size, dcb_cfg["BLOCK_SIZE_M"])
        n_tiles_dcb_n = triton.cdiv(chunk_size, dcb_cfg["BLOCK_SIZE_N"])
        n_tiles_row_strict = max(n_tiles_dcb_n - 1, 0)
        has_row_ws = n_tiles_row_strict > 0

        dcb_dtype = torch.bfloat16 if (fast_bf16 and x_is_bf16) else torch.float32
        dcb = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=device, dtype=dcb_dtype)
        ddA_col_ws = torch.empty(
            (batch, nheads, nchunks, n_tiles_dcb_m, chunk_size), device=device, dtype=torch.float32
        )
        if has_row_ws:
            # Not zero-filled: with BLOCK_SIZE_N a multiple of BLOCK_SIZE_M (get_backward_kernel_configs refuses any
            # other tile) the dcb kernel writes every row slot the reduction reads.
            ddA_row_ws = torch.empty(
                (batch, nheads, nchunks, n_tiles_row_strict, chunk_size), device=device, dtype=torch.float32
            )
            ddA_row_strides = (
                ddA_row_ws.stride(0),
                ddA_row_ws.stride(2),
                ddA_row_ws.stride(1),
                ddA_row_ws.stride(3),
                ddA_row_ws.stride(4),
            )
        else:
            ddA_row_ws = None
            ddA_row_strides = (0, 0, 0, 0, 0)

        grid_dcb = (n_tiles_dcb_m * n_tiles_dcb_n, ngroups, batch * nchunks)
        _chunk_scan_bwd_dcb_ddA_kernel[grid_dcb](
            hidden_states,
            dout,
            dt_out,
            dA_cumsum,
            cb,
            seq_idx,
            dcb,
            ddA_col_ws,
            ddA_row_ws,
            chunk_size,
            headdim,
            length,
            nchunks,
            nheads_ngroups_ratio,
            *hidden_states.stride(),
            *dout.stride(),
            dt_out.stride(0),
            dt_out.stride(2),
            dt_out.stride(1),
            dt_out.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            *cb.stride(),
            *seq_strides,
            *dcb.stride(),
            ddA_col_ws.stride(0),
            ddA_col_ws.stride(2),
            ddA_col_ws.stride(1),
            ddA_col_ws.stride(3),
            ddA_col_ws.stride(4),
            *ddA_row_strides,
            X_IS_BF16=x_is_bf16,
            HAS_SEQ_IDX=has_seq_idx,
            HAS_ROW_WS=has_row_ws,
            BLOCK_SIZE_M=dcb_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=dcb_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=dcb_cfg["BLOCK_SIZE_K"],
            FAST_BF16=fast_bf16,
            num_warps=dcb_cfg["num_warps"],
            num_stages=dcb_cfg["num_stages"],
        )

        # 5. Fused dB = dB_off + dCB^T @ C and pre-shifted g_state_ws (for ddA_next)
        db_cfg = cfgs["bwd_db"]
        n_tiles_db_m = triton.cdiv(chunk_size, db_cfg["BLOCK_SIZE_M"])
        n_tiles_db_n = triton.cdiv(dstate, db_cfg["BLOCK_SIZE_N"])
        dB = torch.empty((batch, length, ngroups, dstate), device=device, dtype=B.dtype)
        g_state_ws = torch.empty(
            (batch, nheads, nchunks, n_tiles_db_n, chunk_size), device=device, dtype=torch.float32
        )
        grid_db = (n_tiles_db_m * n_tiles_db_n, ngroups, batch * nchunks)
        _chunk_state_bwd_db_kernel[grid_db](
            hidden_states,
            dstates,
            B,
            C,
            dcb,
            dt_out,
            dA_cumsum,
            seq_idx,
            dB,
            g_state_ws,
            chunk_size,
            dstate,
            headdim,
            length,
            nchunks,
            nheads_ngroups_ratio,
            *hidden_states.stride(),
            *dstates.stride(),
            *B.stride(),
            *C.stride(),
            dcb.stride(0),
            dcb.stride(1),
            dcb.stride(2),
            dcb.stride(4),  # dCB^T: row m -> col m of dCB
            dcb.stride(3),  # dCB^T: col cs -> row cs of dCB
            dt_out.stride(0),
            dt_out.stride(2),
            dt_out.stride(1),
            dt_out.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            *seq_strides,
            *dB.stride(),
            g_state_ws.stride(0),
            g_state_ws.stride(2),
            g_state_ws.stride(1),
            g_state_ws.stride(3),
            g_state_ws.stride(4),
            X_IS_BF16=x_is_bf16,
            C_IS_BF16=c_is_bf16,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SIZE_M=db_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=db_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=db_cfg["BLOCK_SIZE_K"],
            BLOCK_SIZE_CS=db_cfg["BLOCK_SIZE_CS"],
            FAST_BF16=fast_bf16,
            num_warps=db_cfg["num_warps"],
            num_stages=db_cfg["num_stages"],
        )
        del dstates

        # 6. Fused dC = dC_off + dCB @ B and g_prev_ws (for ddA_prev)
        dc_cfg = cfgs["bwd_dc"]
        n_tiles_dc_m = triton.cdiv(chunk_size, dc_cfg["BLOCK_SIZE_M"])
        n_tiles_dc_n = triton.cdiv(dstate, dc_cfg["BLOCK_SIZE_N"])
        dC = torch.empty((batch, length, ngroups, dstate), device=device, dtype=C.dtype)
        g_prev_ws = torch.empty((batch, nheads, nchunks, n_tiles_dc_n, chunk_size), device=device, dtype=torch.float32)
        grid_dc = (n_tiles_dc_m * n_tiles_dc_n, ngroups, batch * nchunks)
        _chunk_scan_bwd_dc_kernel[grid_dc](
            dout,
            states,
            C,
            B,
            dcb,
            dA_cumsum,
            seq_idx,
            dC,
            g_prev_ws,
            chunk_size,
            dstate,
            headdim,
            length,
            nchunks,
            nheads_ngroups_ratio,
            *dout.stride(),
            *states.stride(),
            *C.stride(),
            *B.stride(),
            dcb.stride(0),
            dcb.stride(1),
            dcb.stride(2),
            dcb.stride(3),  # dCB: row m -> row m of dCB
            dcb.stride(4),  # dCB: col cs -> col cs of dCB
            dA_cumsum.stride(0),
            dA_cumsum.stride(2),
            dA_cumsum.stride(1),
            dA_cumsum.stride(3),
            *seq_strides,
            *dC.stride(),
            g_prev_ws.stride(0),
            g_prev_ws.stride(2),
            g_prev_ws.stride(1),
            g_prev_ws.stride(3),
            g_prev_ws.stride(4),
            DOUT_IS_BF16=dout_is_bf16,
            B_IS_BF16=b_is_bf16,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SIZE_M=dc_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=dc_cfg["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=dc_cfg["BLOCK_SIZE_K"],
            BLOCK_SIZE_CS=dc_cfg["BLOCK_SIZE_CS"],
            FAST_BF16=fast_bf16,
            num_warps=dc_cfg["num_warps"],
            num_stages=dc_cfg["num_stages"],
        )
        del dcb

        # 7. Fused ddA reduction/cumsum/rev-cumsum + chunk_cumsum backward (deterministic)
        cs_bwd_cfg = cfgs["chunk_cumsum_bwd"]
        has_dt_bias = dt_bias is not None
        ddt = torch.empty((batch, length, nheads), device=device, dtype=dt.dtype)
        dA_ws = torch.empty((batch, nchunks, nheads), device=device, dtype=torch.float32)
        ddt_bias_ws = (
            torch.empty((batch, nchunks, nheads), device=device, dtype=torch.float32) if has_dt_bias else None
        )
        block_chunk = max(16, triton.next_power_of_2(chunk_size))
        block_sp = max(16, triton.next_power_of_2(n_blocks_sp))
        dt_min_q = quantize_dt_bound(dt_min, dt.dtype)
        dt_max_q = quantize_dt_bound(dt_max, dt.dtype)
        grid_cs_bwd = (batch, nchunks, triton.cdiv(nheads, cs_bwd_cfg["BLOCK_SIZE_H"]))
        _chunk_cumsum_bwd_kernel[grid_cs_bwd](
            ddA_col_ws,
            ddA_row_ws,
            g_state_ws,
            g_prev_ws,
            ddA_last_ws,
            ddt_ws,
            dt,
            A,
            dt_bias,
            ddt,
            dA_ws,
            ddt_bias_ws,
            batch,
            length,
            nheads,
            chunk_size,
            n_blocks_sp,
            dt_min_q,
            dt_max_q,
            ddA_col_ws.stride(0),
            ddA_col_ws.stride(2),
            ddA_col_ws.stride(1),
            ddA_col_ws.stride(3),
            ddA_col_ws.stride(4),
            *ddA_row_strides,
            g_state_ws.stride(0),
            g_state_ws.stride(2),
            g_state_ws.stride(1),
            g_state_ws.stride(3),
            g_state_ws.stride(4),
            g_prev_ws.stride(0),
            g_prev_ws.stride(2),
            g_prev_ws.stride(1),
            g_prev_ws.stride(3),
            g_prev_ws.stride(4),
            ddA_last_ws.stride(0),
            ddA_last_ws.stride(2),
            ddA_last_ws.stride(1),
            ddA_last_ws.stride(3),
            ddt_ws.stride(0),
            ddt_ws.stride(2),
            ddt_ws.stride(1),
            ddt_ws.stride(3),
            ddt_ws.stride(4),
            *dt.stride(),
            A.stride(0),
            dt_bias.stride(0) if has_dt_bias else 0,
            *ddt.stride(),
            *dA_ws.stride(),
            *(
                (ddt_bias_ws.stride(0), ddt_bias_ws.stride(1), ddt_bias_ws.stride(2))
                if ddt_bias_ws is not None
                else (0, 0, 0)
            ),
            DT_SOFTPLUS=bool(dt_softplus),
            HAS_DT_BIAS=has_dt_bias,
            HAS_ROW_WS=has_row_ws,
            N_TILES_COL=n_tiles_dcb_m,
            N_TILES_ROW=n_tiles_row_strict,
            BLOCK_SIZE_M_DCB=dcb_cfg["BLOCK_SIZE_M"],
            BLOCK_SIZE_N_DCB=dcb_cfg["BLOCK_SIZE_N"],
            N_TILES_DB=n_tiles_db_n,
            N_TILES_DC=n_tiles_dc_n,
            N_TILES_DX=n_tiles_dx_n,
            BLOCK_SIZE_SP=block_sp,
            BLOCK_SIZE_H=cs_bwd_cfg["BLOCK_SIZE_H"],
            BLOCK_SIZE_CHUNK=block_chunk,
            num_warps=cs_bwd_cfg["num_warps"],
            num_stages=cs_bwd_cfg["num_stages"],
        )

        # 8. Deterministic parameter reductions: one launch for dA, ddt_bias and dD.
        dA = torch.empty((nheads,), device=device, dtype=A.dtype)
        ddt_bias = torch.empty((nheads,), device=device, dtype=dt_bias.dtype) if has_dt_bias else None
        dD = torch.empty((nheads,), device=device, dtype=D.dtype) if has_d else None
        block_h = 16
        block_r = 64
        n_items = batch * nchunks
        n_d_items = n_tiles_dx_m * n_tiles_dx_n * batch * nchunks if has_d else 0
        grid_red = (triton.cdiv(nheads, block_h),)
        _reduce_param_grads_kernel[grid_red](
            dA_ws,
            ddt_bias_ws,
            dD_ws,
            dA,
            ddt_bias,
            dD,
            n_items,
            n_d_items,
            nheads,
            HAS_DT_BIAS=has_dt_bias,
            HAS_D=has_d,
            BLOCK_H=block_h,
            BLOCK_R=block_r,
            num_warps=4,
            num_stages=1,
        )

    return dx, ddt, dA, dB, dC, dD, ddt_bias, dinitial_states


def warm_backward_kernels(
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
    """Compile every backward kernel specialization the scan launches for this geometry on the operands of
    :func:`build_warm_up_operands`, so none compiles mid-run: several or one document per row, with and without
    ``seq_idx``, and ``dfinal_states`` with ``initial_states`` in the activation dtype when ``include_initial_states``."""
    dev = torch.device(device)
    seq_idx = build_warm_up_seq_idx(dev, chunk_size)
    dout_fp32 = torch.zeros((1, 2 * chunk_size, heads, head_dim), device=dev, dtype=torch.float32)
    dout_bf16 = (
        torch.zeros((1, 2 * chunk_size, heads, head_dim), device=dev, dtype=torch.bfloat16) if fast_bf16 else None
    )
    dfinal_fp32 = torch.zeros((1, heads, head_dim, state_size), device=dev, dtype=torch.float32)
    geometry = {"heads": heads, "head_dim": head_dim, "state_size": state_size, "groups": groups}
    operand_sets = build_warm_up_operands(
        dev, **geometry, chunk_size=chunk_size, dtypes=dtypes, param_dtypes=param_dtypes
    )
    with torch.no_grad():
        for dtype, p_dtype, operands in operand_sets:
            dout = dout_bf16 if (fast_bf16 and dtype == torch.bfloat16) else dout_fp32
            init_s = torch.zeros((1, heads, head_dim, state_size), device=dev, dtype=dtype)
            # (documents, state gradients): the training rows (several documents, then no seq_idx; no state
            # gradients), then one document with HAS_DFINAL_STATES and WRITE_DINITSTATES without and with seq_idx.
            for documents, with_states in (("several", False), (None, False), (None, True), ("one", True)):
                if with_states and not (include_initial_states and p_dtype == dtype):
                    continue
                chunk_scan_backward(
                    dout,
                    *operands,
                    seq_idx=seq_idx[documents],
                    initial_states=init_s if with_states else None,
                    dfinal_states=dfinal_fp32 if with_states else None,
                    fast_bf16=fast_bf16,
                )
    torch.cuda.synchronize(dev)


def get_mamba2_backward_triton_kernels() -> dict[str, Any]:
    """Return Mamba-2 backward Triton JIT kernels for offline precompilation."""
    return {
        "bwd_dstates": _chunk_scan_bwd_dstates_kernel,
        "state_passing_bwd": _state_passing_bwd_kernel,
        "bwd_dx": _chunk_scan_chunk_state_bwd_dx_kernel,
        "bwd_dcb_ddA": _chunk_scan_bwd_dcb_ddA_kernel,
        "bwd_db": _chunk_state_bwd_db_kernel,
        "bwd_dc": _chunk_scan_bwd_dc_kernel,
        "chunk_cumsum_bwd": _chunk_cumsum_bwd_kernel,
        "reduce_param_grads": _reduce_param_grads_kernel,
    }
