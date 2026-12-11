"""Pipelined grouped-CB Mamba-2 chunk scan, compact BF16 state storage, transient L2-hot lower-triangle backward CB,
and deterministic coalesced channels-last width-4 causal conv1d+SiLU behind ``HALO_MAMBA2_SCAN_PIPELINED`` (default
off). Keeps recurrence scans and accumulators in FP32 while halving state HBM traffic, eliminating retained ``cb``
storage, and eliminating backward ``aten::cat`` copies."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.gated_rms_norm import gated_rms_norm_backward_into, gated_rms_norm_forward_with_rstd
from halo.kernels.mamba2_scan.backward import (
    get_backward_kernel_configs,
    launch_chunk_cumsum_backward,
    launch_reduce_param_grads,
)
from halo.kernels.mamba2_scan.forward import (
    affine_scan_combine,
    fast_exp,
    get_forward_kernel_configs,
    launch_chunk_cumsum_forward,
    with_unit_inner_stride,
)

MAMBA2_SCAN_PIPELINED_ENV = "HALO_MAMBA2_SCAN_PIPELINED"
# Below 2048 tokens (e.g., 1024x1, 8 chunks) cb is L2-resident and backward CB recompute/launch overhead exceeds savings.
PIPELINED_SCAN_MIN_TOKENS = 2048

_MAX_PIPELINED_CHUNK = 128
_MAX_PIPELINED_DSTATE = 128
_MAX_PIPELINED_HDIM = 64
_CONV_WIDTH = 4
_CONV_BLOCK_C = 256
_CONV_BLOCK_L = 128
_SP_FWD_BLOCK_C = 8
_SP_BWD_SHORT_BLOCK_C = 8
_SP_BWD_LONG_BLOCK_C = 16
_SP_BLOCK_D = 256

_pipelined_stats: dict[str, int] = {
    "conv_scan_norm_calls": 0,
    "standalone_scan_calls": 0,
    "recompute_states_calls": 0,
    "recompute_conv_calls": 0,
}


def mamba2_scan_pipelined_enabled() -> bool:
    """Whether ``HALO_MAMBA2_SCAN_PIPELINED`` enables the pipelined grouped-CB Mamba-2 scan and conv path."""
    return env_flag(MAMBA2_SCAN_PIPELINED_ENV, False)


def get_pipelined_mamba2_stats() -> dict[str, int]:
    """Snapshot of pipelined Mamba-2 execution counters."""
    return dict(_pipelined_stats)


def reset_pipelined_mamba2_stats() -> None:
    """Reset pipelined Mamba-2 execution counters to zero."""
    for key in _pipelined_stats:
        _pipelined_stats[key] = 0


def supports_pipelined_scan(
    *,
    heads: int,
    head_dim: int,
    state_size: int,
    groups: int,
    chunk_size: int,
    fast_bf16: bool,
    dtype: torch.dtype,
    has_initial_states: bool = False,
    return_final_states: bool = False,
) -> bool:
    """Whether this geometry and dtype qualify for the pipelined BF16 grouped-CB scan."""
    return (
        fast_bf16
        and dtype == torch.bfloat16
        and not has_initial_states
        and not return_final_states
        and groups > 0
        and heads > 0
        and heads % groups == 0
        and 16 <= head_dim <= _MAX_PIPELINED_HDIM
        and 16 <= state_size <= _MAX_PIPELINED_DSTATE
        and 16 <= chunk_size <= _MAX_PIPELINED_CHUNK
    )


def supports_pipelined_conv_scan_norm(
    *,
    heads: int,
    head_dim: int,
    state_size: int,
    groups: int,
    chunk_size: int,
    conv_width: int,
    norm_group_size: int,
    activation: str,
    dtype: torch.dtype,
) -> bool:
    """Whether a Mamba-2 block qualifies for the zero-``cat`` fused conv + pipelined grouped-CB scan + norm op."""
    return (
        conv_width == _CONV_WIDTH
        and activation == "silu"
        and norm_group_size == (heads // max(1, groups)) * head_dim
        and supports_pipelined_scan(
            heads=heads,
            head_dim=head_dim,
            state_size=state_size,
            groups=groups,
            chunk_size=chunk_size,
            fast_bf16=True,
            dtype=dtype,
        )
    )


def estimate_pipelined_mamba_state_bytes(heads: int, head_dim: int, state_size: int, nchunks: int) -> int:
    """Saved chunk-state bytes per layer under ``HALO_MAMBA2_SCAN_PIPELINED=1``: BF16 ``states``, zero ``cb``."""
    return nchunks * 2 * heads * head_dim * state_size


# ---------------------------------------------------------------------------
# 1. Deterministic coalesced channels-last width-4 causal_conv1d + SiLU
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "stride_x_b",
        "stride_x_l",
        "stride_y_b",
        "stride_y_l",
        "stride_seq_b",
    )
)
def _causal_conv1d_silu_cl_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    seq_idx_ptr,
    y_ptr,
    seqlen,
    channels,
    stride_x_b,
    stride_x_l,
    stride_w_c,
    stride_w_k,
    stride_y_b,
    stride_y_l,
    stride_seq_b,
    stride_seq_l,
    HAS_BIAS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    """Channels-last width-4 depthwise causal conv1d + SiLU with exact ``seq_idx`` resets using a 4-tap shift
    register; 100% coalesced along the channel axis."""
    pid_c = tl.program_id(axis=0)
    pid_l = tl.program_id(axis=1)
    pid_b = tl.program_id(axis=2).to(tl.int64)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = offs_c < channels
    t0 = pid_l * BLOCK_L
    if t0 >= seqlen:
        return
    t_end = tl.minimum(t0 + BLOCK_L, seqlen)

    zero_i64 = pid_b - pid_b
    offs_c_i64 = zero_i64 + offs_c
    stride_x_l_i64 = zero_i64 + stride_x_l
    stride_y_l_i64 = zero_i64 + stride_y_l

    w_base = w_ptr + offs_c_i64 * stride_w_c
    w0 = tl.load(w_base + 0 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_c_i64, mask=c_mask, other=0.0).to(tl.float32)
    else:
        bias = tl.zeros((BLOCK_C,), dtype=tl.float32)

    x_base = x_ptr + pid_b * stride_x_b + offs_c_i64
    y_base = y_ptr + pid_b * stride_y_b + offs_c_i64
    if HAS_SEQ_IDX:
        seq_base = seq_idx_ptr + pid_b * stride_seq_b

    # Preload 3 halo rows (t0 - 3, t0 - 2, t0 - 1).
    t_m3 = t0 - 3
    t_m2 = t0 - 2
    t_m1 = t0 - 1
    x_m3 = tl.load(x_base + (zero_i64 + t_m3) * stride_x_l_i64, mask=c_mask & (t_m3 >= 0), other=0.0).to(tl.float32)
    x_m2 = tl.load(x_base + (zero_i64 + t_m2) * stride_x_l_i64, mask=c_mask & (t_m2 >= 0), other=0.0).to(tl.float32)
    x_m1 = tl.load(x_base + (zero_i64 + t_m1) * stride_x_l_i64, mask=c_mask & (t_m1 >= 0), other=0.0).to(tl.float32)
    if HAS_SEQ_IDX:
        s_m3 = tl.load(seq_base + (zero_i64 + tl.maximum(t_m3, 0)) * stride_seq_l, mask=(t_m3 >= 0), other=-1)
        s_m2 = tl.load(seq_base + (zero_i64 + tl.maximum(t_m2, 0)) * stride_seq_l, mask=(t_m2 >= 0), other=-1)
        s_m1 = tl.load(seq_base + (zero_i64 + tl.maximum(t_m1, 0)) * stride_seq_l, mask=(t_m1 >= 0), other=-1)

    for t in range(t0, t_end):
        t_i64 = zero_i64 + t
        x_cur = tl.load(x_base + t_i64 * stride_x_l_i64, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_SEQ_IDX:
            s_cur = tl.load(seq_base + t_i64 * stride_seq_l)
            v1 = tl.where(s_m1 == s_cur, x_m1, 0.0)
            v2 = tl.where(s_m2 == s_cur, x_m2, 0.0)
            v3 = tl.where(s_m3 == s_cur, x_m3, 0.0)
            u = bias + w3 * x_cur + w2 * v1 + w1 * v2 + w0 * v3
            s_m3 = s_m2
            s_m2 = s_m1
            s_m1 = s_cur
        else:
            u = bias + w3 * x_cur + w2 * x_m1 + w1 * x_m2 + w0 * x_m3

        y_val = u * tl.sigmoid(u)
        tl.store(y_base + t_i64 * stride_y_l_i64, y_val.to(y_ptr.dtype.element_ty), mask=c_mask)

        x_m3 = x_m2
        x_m2 = x_m1
        x_m1 = x_cur


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "n_l_blocks",
        "stride_x_b",
        "stride_x_l",
        "stride_dy_b",
        "stride_dy_l",
        "stride_dx_b",
        "stride_dx_l",
        "stride_seq_b",
    )
)
def _causal_conv1d_silu_cl_bwd_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    b_ptr,
    seq_idx_ptr,
    dx_ptr,
    dw_partial_ptr,
    seqlen,
    channels,
    n_l_blocks,
    stride_x_b,
    stride_x_l,
    stride_dy_b,
    stride_dy_l,
    stride_w_c,
    stride_w_k,
    stride_dx_b,
    stride_dx_l,
    stride_seq_b,
    stride_seq_l,
    stride_dw_row,
    stride_dw_slot,
    HAS_BIAS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    WRITE_DX: tl.constexpr,
    WRITE_DW: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    """Single-pass shift-register backward for channels-last width-4 causal conv1d + SiLU: writes ``dx`` directly into
    strided ``dx_ptr`` (zero ``cat``) and emits deterministic per-block ``dw``/``db`` partials (zero atomics)."""
    pid_c = tl.program_id(axis=0)
    pid_l = tl.program_id(axis=1)
    pid_b = tl.program_id(axis=2).to(tl.int64)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = offs_c < channels
    t0 = pid_l * BLOCK_L
    if t0 >= seqlen:
        return
    t_end = tl.minimum(t0 + BLOCK_L, seqlen)
    tile_len = t_end - t0

    zero_i64 = pid_b - pid_b
    offs_c_i64 = zero_i64 + offs_c
    stride_x_l_i64 = zero_i64 + stride_x_l
    stride_dy_l_i64 = zero_i64 + stride_dy_l
    stride_dx_l_i64 = zero_i64 + stride_dx_l

    w_base = w_ptr + offs_c_i64 * stride_w_c
    w0 = tl.load(w_base + 0 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_c_i64, mask=c_mask, other=0.0).to(tl.float32)
    else:
        bias = tl.zeros((BLOCK_C,), dtype=tl.float32)

    x_base = x_ptr + pid_b * stride_x_b + offs_c_i64
    dy_base = dy_ptr + pid_b * stride_dy_b + offs_c_i64
    dx_base = dx_ptr + pid_b * stride_dx_b + offs_c_i64
    if HAS_SEQ_IDX:
        seq_base = seq_idx_ptr + pid_b * stride_seq_b

    t_m3 = t0 - 3
    t_m2 = t0 - 2
    t_m1 = t0 - 1
    x_m3 = tl.load(x_base + (zero_i64 + t_m3) * stride_x_l_i64, mask=c_mask & (t_m3 >= 0), other=0.0).to(tl.float32)
    x_m2 = tl.load(x_base + (zero_i64 + t_m2) * stride_x_l_i64, mask=c_mask & (t_m2 >= 0), other=0.0).to(tl.float32)
    x_m1 = tl.load(x_base + (zero_i64 + t_m1) * stride_x_l_i64, mask=c_mask & (t_m1 >= 0), other=0.0).to(tl.float32)
    if HAS_SEQ_IDX:
        s_m3 = tl.load(seq_base + (zero_i64 + tl.maximum(t_m3, 0)) * stride_seq_l, mask=(t_m3 >= 0), other=-1)
        s_m2 = tl.load(seq_base + (zero_i64 + tl.maximum(t_m2, 0)) * stride_seq_l, mask=(t_m2 >= 0), other=-1)
        s_m1 = tl.load(seq_base + (zero_i64 + tl.maximum(t_m1, 0)) * stride_seq_l, mask=(t_m1 >= 0), other=-1)
        sd_0 = tl.full((), -2, dtype=tl.int32)
        sd_1 = tl.full((), -2, dtype=tl.int32)
        sd_2 = tl.full((), -2, dtype=tl.int32)

    du_0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    du_1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    du_2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    if WRITE_DW:
        acc_dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_dw3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc_db = tl.zeros((BLOCK_C,), dtype=tl.float32)

    n_steps = tile_len + 3
    for step in range(n_steps):
        s = t0 + step
        s_valid = s < seqlen
        s_i64 = zero_i64 + s
        x_s = tl.load(x_base + s_i64 * stride_x_l_i64, mask=c_mask & s_valid, other=0.0).to(tl.float32)
        dy_s = tl.load(dy_base + s_i64 * stride_dy_l_i64, mask=c_mask & s_valid, other=0.0).to(tl.float32)
        if HAS_SEQ_IDX:
            seq_s = tl.load(seq_base + (zero_i64 + tl.minimum(s, seqlen - 1)) * stride_seq_l, mask=s_valid, other=-3)
            xm1_v = tl.where(s_m1 == seq_s, x_m1, 0.0)
            xm2_v = tl.where(s_m2 == seq_s, x_m2, 0.0)
            xm3_v = tl.where(s_m3 == seq_s, x_m3, 0.0)
        else:
            xm1_v = x_m1
            xm2_v = x_m2
            xm3_v = x_m3

        u_s = bias + w3 * x_s + w2 * xm1_v + w1 * xm2_v + w0 * xm3_v
        sig_s = tl.sigmoid(u_s)
        dsilu_s = sig_s * (1.0 + u_s * (1.0 - sig_s))
        du_s = tl.where(s_valid, dy_s * dsilu_s, 0.0)

        if WRITE_DW:
            in_tile = step < tile_len
            du_tile = tl.where(in_tile, du_s, 0.0)
            acc_db += du_tile
            acc_dw3 += du_tile * x_s
            acc_dw2 += du_tile * xm1_v
            acc_dw1 += du_tile * xm2_v
            acc_dw0 += du_tile * xm3_v

        if WRITE_DX:  # noqa: SIM102 - constexpr branch resolved at compile time
            if step >= 3:
                t_out = s - 3
                if HAS_SEQ_IDX:
                    d1 = tl.where(sd_1 == sd_0, du_1, 0.0)
                    d2 = tl.where(sd_2 == sd_0, du_2, 0.0)
                    d3 = tl.where(seq_s == sd_0, du_s, 0.0)
                    dx_val = w3 * du_0 + w2 * d1 + w1 * d2 + w0 * d3
                else:
                    dx_val = w3 * du_0 + w2 * du_1 + w1 * du_2 + w0 * du_s
                tl.store(
                    dx_base + (zero_i64 + t_out) * stride_dx_l_i64, dx_val.to(dx_ptr.dtype.element_ty), mask=c_mask
                )

        x_m3 = x_m2
        x_m2 = x_m1
        x_m1 = x_s
        du_0 = du_1
        du_1 = du_2
        du_2 = du_s
        if HAS_SEQ_IDX:
            s_m3 = s_m2
            s_m2 = s_m1
            s_m1 = seq_s
            sd_0 = sd_1
            sd_1 = sd_2
            sd_2 = seq_s

    if WRITE_DW:
        row_idx = pid_b * n_l_blocks + pid_l
        p_base = dw_partial_ptr + row_idx * stride_dw_row + offs_c_i64
        tl.store(p_base + 0 * stride_dw_slot, acc_dw0, mask=c_mask)
        tl.store(p_base + 1 * stride_dw_slot, acc_dw1, mask=c_mask)
        tl.store(p_base + 2 * stride_dw_slot, acc_dw2, mask=c_mask)
        tl.store(p_base + 3 * stride_dw_slot, acc_dw3, mask=c_mask)
        if HAS_BIAS:
            tl.store(p_base + 4 * stride_dw_slot, acc_db, mask=c_mask)


@triton.jit(do_not_specialize=("n_rows",))
def _reduce_conv1d_grads_kernel(
    dw_partial_ptr,
    dw_ptr,
    db_ptr,
    n_rows,
    channels,
    stride_p_row,
    stride_p_slot,
    stride_dw_c,
    stride_dw_k,
    HAS_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Deterministic fixed-order reduction of ``dw`` (4 taps) and ``db`` partials."""
    pid_c = tl.program_id(axis=0)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = offs_c < channels
    offs_r = tl.arange(0, BLOCK_R)
    zero_i64 = pid_c.to(tl.int64) - pid_c.to(tl.int64)
    offs_c_i64 = zero_i64 + offs_c

    a0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    a1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    a3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    ab = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for r0 in range(0, n_rows, BLOCK_R):
        r_idx = r0 + offs_r
        r_mask = r_idx < n_rows
        base = dw_partial_ptr + (zero_i64 + r_idx[:, None]) * stride_p_row + offs_c_i64[None, :]
        mask_2d = r_mask[:, None] & c_mask[None, :]
        a0 += tl.sum(tl.load(base + 0 * stride_p_slot, mask=mask_2d, other=0.0), axis=0)
        a1 += tl.sum(tl.load(base + 1 * stride_p_slot, mask=mask_2d, other=0.0), axis=0)
        a2 += tl.sum(tl.load(base + 2 * stride_p_slot, mask=mask_2d, other=0.0), axis=0)
        a3 += tl.sum(tl.load(base + 3 * stride_p_slot, mask=mask_2d, other=0.0), axis=0)
        if HAS_BIAS:
            ab += tl.sum(tl.load(base + 4 * stride_p_slot, mask=mask_2d, other=0.0), axis=0)

    dw_base = dw_ptr + offs_c_i64 * stride_dw_c
    dw_ty = dw_ptr.dtype.element_ty
    tl.store(dw_base + 0 * stride_dw_k, a0.to(dw_ty), mask=c_mask)
    tl.store(dw_base + 1 * stride_dw_k, a1.to(dw_ty), mask=c_mask)
    tl.store(dw_base + 2 * stride_dw_k, a2.to(dw_ty), mask=c_mask)
    tl.store(dw_base + 3 * stride_dw_k, a3.to(dw_ty), mask=c_mask)
    if HAS_BIAS:
        tl.store(db_ptr + offs_c_i64, ab.to(db_ptr.dtype.element_ty), mask=c_mask)


def causal_conv1d_silu_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Channels-last width-4 depthwise causal conv1d + SiLU on ``[B, L, C]`` returning contiguous ``[B, L, C]``."""
    batch, seqlen, channels = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    if weight.shape != (channels, _CONV_WIDTH):
        raise ValueError(f"conv weight must have shape {(channels, _CONV_WIDTH)}, got {tuple(weight.shape)}")
    w = weight if weight.is_contiguous() else weight.contiguous()
    b = None if bias is None else (bias if bias.stride(0) == 1 else bias.contiguous())
    s_idx = seq_idx.to(torch.int32).contiguous() if seq_idx is not None else None
    out = torch.empty((batch, seqlen, channels), device=x.device, dtype=x.dtype)
    if batch == 0 or seqlen == 0 or channels == 0:
        return out

    block_l = 64 if seqlen <= 2048 else _CONV_BLOCK_L
    grid = (triton.cdiv(channels, _CONV_BLOCK_C), triton.cdiv(seqlen, block_l), batch)
    with torch.cuda.device(x.device):
        _causal_conv1d_silu_cl_fwd_kernel[grid](
            x,
            w,
            b,
            s_idx,
            out,
            seqlen,
            channels,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            out.stride(0),
            out.stride(1),
            s_idx.stride(0) if s_idx is not None else 0,
            s_idx.stride(1) if s_idx is not None else 0,
            HAS_BIAS=b is not None,
            HAS_SEQ_IDX=s_idx is not None,
            BLOCK_C=_CONV_BLOCK_C,
            BLOCK_L=block_l,
            num_warps=4,
            num_stages=2,
        )
    return out


def causal_conv1d_silu_backward_into(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None = None,
    *,
    dx_out: torch.Tensor | None = None,
    need_dx: bool = True,
    need_dw: bool = True,
    need_db: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Deterministic channels-last width-4 causal conv1d + SiLU backward writing ``dx`` directly into ``dx_out``."""
    batch, seqlen, channels = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    if dy.stride(-1) != 1:
        dy = dy.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    b = None if bias is None else (bias if bias.stride(0) == 1 else bias.contiguous())
    s_idx = seq_idx.to(torch.int32).contiguous() if seq_idx is not None else None
    has_bias = b is not None
    want_dw_or_db = need_dw or (has_bias and need_db)

    dx = (
        (dx_out if dx_out is not None else torch.empty((batch, seqlen, channels), device=x.device, dtype=x.dtype))
        if need_dx
        else None
    )
    if batch == 0 or seqlen == 0 or channels == 0:
        dw = torch.zeros_like(weight) if need_dw else None
        db = torch.zeros_like(bias) if (has_bias and need_db) else None
        return dx, dw, db

    block_l = 64 if seqlen <= 2048 else _CONV_BLOCK_L
    n_l_blocks = triton.cdiv(seqlen, block_l)
    n_rows = batch * n_l_blocks
    slots = 5 if has_bias else 4
    dw_partial = (
        torch.empty((n_rows, slots, channels), device=x.device, dtype=torch.float32) if want_dw_or_db else None
    )

    grid = (triton.cdiv(channels, _CONV_BLOCK_C), n_l_blocks, batch)
    with torch.cuda.device(x.device):
        _causal_conv1d_silu_cl_bwd_kernel[grid](
            x,
            dy,
            w,
            b,
            s_idx,
            dx if dx is not None else x,
            dw_partial,
            seqlen,
            channels,
            n_l_blocks,
            x.stride(0),
            x.stride(1),
            dy.stride(0),
            dy.stride(1),
            w.stride(0),
            w.stride(1),
            dx.stride(0) if dx is not None else 0,
            dx.stride(1) if dx is not None else 0,
            s_idx.stride(0) if s_idx is not None else 0,
            s_idx.stride(1) if s_idx is not None else 0,
            dw_partial.stride(0) if dw_partial is not None else 0,
            dw_partial.stride(1) if dw_partial is not None else 0,
            HAS_BIAS=has_bias,
            HAS_SEQ_IDX=s_idx is not None,
            WRITE_DX=need_dx,
            WRITE_DW=want_dw_or_db,
            BLOCK_C=_CONV_BLOCK_C,
            BLOCK_L=block_l,
            num_warps=4,
            num_stages=2,
        )

        dw = None
        db = None
        if want_dw_or_db:
            dw = torch.empty_like(weight)
            db = torch.empty_like(bias) if has_bias else None
            grid_red = (triton.cdiv(channels, 128),)
            _reduce_conv1d_grads_kernel[grid_red](
                dw_partial,
                dw,
                db,
                n_rows,
                channels,
                dw_partial.stride(0),
                dw_partial.stride(1),
                dw.stride(0),
                dw.stride(1),
                HAS_BIAS=has_bias,
                BLOCK_C=128,
                BLOCK_R=64,
                num_warps=4,
                num_stages=1,
            )
            if not need_dw:
                dw = None
            if not need_db:
                db = None

    return dx, dw, db


# ---------------------------------------------------------------------------
# 2. Pipelined BF16-state forward scan kernels (+ optional fused gated RMSNorm)
# ---------------------------------------------------------------------------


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
def _pipelined_chunk_state_fwd_kernel(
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
    HAS_SEQ_IDX: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Grouped chunk-state forward: processes ``HEADS_PER_CTA`` heads sharing L1-resident ``B`` and stores compact BF16
    chunk states (halving HBM write traffic)."""
    pid_hg = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    h_base_i32 = pid_hg * HEADS_PER_CTA
    pid_g_i32 = h_base_i32 // nheads_ngroups_ratio

    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_g = pid_g_i32.to(tl.int64)
    h_base = h_base_i32.to(tl.int64)

    num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    b_base = b_ptr + pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_g * stride_b_group
    x_base = x_ptr + pid_b * stride_x_batch + pid_c * chunk_size * stride_x_seqlen + h_base * stride_x_head
    dt_base = dt_ptr + pid_b * stride_dt_batch + pid_c * stride_dt_chunk + h_base * stride_dt_head
    dA_base = dA_cumsum_ptr + pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + h_base * stride_dA_cs_head
    st_base = states_ptr + pid_b * stride_states_batch + pid_c * stride_states_chunk + h_base * stride_states_head
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    m_mask = offs_m < hdim
    n_mask = offs_n < dstate

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if HAS_SEQ_IDX:
        seq_idx_last = tl.load(seq_idx_ptr + (chunk_size_limit - 1) * stride_seq_idx_seqlen)

    for r in range(HEADS_PER_CTA):
        x_h = x_base + r * stride_x_head
        dt_h = dt_base + r * stride_dt_head
        dA_h = dA_base + r * stride_dA_cs_head
        dA_cs_last = tl.load(dA_h + (chunk_size_limit - 1) * stride_dA_cs_csize).to(tl.float32)

        x_ptrs = x_h + (offs_m[:, None] * stride_x_hdim + offs_k[None, :] * stride_x_seqlen)
        b_ptrs = b_base + (offs_k[:, None] * stride_b_seqlen + offs_n[None, :] * stride_b_dstate)
        dt_ptrs = dt_h + offs_k * stride_dt_csize
        dA_ptrs = dA_h + offs_k * stride_dA_cs_csize
        if HAS_SEQ_IDX:
            seq_ptrs = seq_idx_ptr + offs_k * stride_seq_idx_seqlen

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
            k_in_bounds = offs_k < chunk_size_limit - k
            if HAS_SEQ_IDX:
                seq_k = tl.load(seq_ptrs, mask=k_in_bounds, other=0)
                k_valid = k_in_bounds & (seq_k == seq_idx_last)
                seq_ptrs += BLOCK_SIZE_K * stride_seq_idx_seqlen
            else:
                k_valid = k_in_bounds

            x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_valid[None, :], other=0.0).to(tl.float32)
            b_tile = tl.load(b_ptrs, mask=k_valid[:, None] & n_mask[None, :], other=0.0)
            dA_cs_k = tl.load(dA_ptrs, mask=k_valid, other=0.0).to(tl.float32)
            dt_k = tl.load(dt_ptrs, mask=k_valid, other=0.0).to(tl.float32)

            diff = tl.where(k_valid, dA_cs_last - dA_cs_k, 0.0)
            scale = tl.where(k_valid, fast_exp(diff) * dt_k, 0.0)
            x_scaled = (x_tile * scale[None, :]).to(tl.bfloat16)
            acc = tl.dot(x_scaled, b_tile.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)

            x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
            b_ptrs += BLOCK_SIZE_K * stride_b_seqlen
            dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
            dA_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

        st_ptrs = (
            st_base
            + r * stride_states_head
            + (offs_m[:, None] * stride_states_hdim + offs_n[None, :] * stride_states_dstate)
        )
        tl.store(st_ptrs, acc.to(states_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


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
def _pipelined_state_passing_fwd_kernel(
    states_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dim,
    nchunks,
    seqlen,
    chunk_size,
    stride_states_batch,
    stride_states_chunk,
    stride_states_head,
    stride_states_dim,
    stride_dA_cs_batch,
    stride_dA_cs_chunk,
    stride_dA_cs_head,
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_C: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    """Blocked parallel state passing: FP32 carry and associative scan in registers, BF16 state HBM I/O."""
    pid_d = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2).to(tl.int64)

    zero_i64 = pid_b - pid_b
    stride_states_chunk_i64 = zero_i64 + stride_states_chunk
    stride_dA_cs_chunk_i64 = zero_i64 + stride_dA_cs_chunk
    seqlen_i64 = zero_i64 + seqlen
    chunk_size_i64 = zero_i64 + chunk_size

    states_ptr += pid_b * stride_states_batch + pid_h * stride_states_head
    dA_cs_ptr += pid_b * stride_dA_cs_batch + pid_h * stride_dA_cs_head
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch

    offs_d = pid_d * BLOCK_SIZE_D + tl.arange(0, BLOCK_SIZE_D)
    d_mask = offs_d < dim
    offs_d_bytes = (zero_i64 + offs_d) * stride_states_dim
    idx = tl.arange(0, BLOCK_SIZE_C)
    st_ty = states_ptr.dtype.element_ty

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

        a_scan = tl.where(c_valid, g, 1.0)
        a_2d = tl.broadcast_to(a_scan[:, None], (BLOCK_SIZE_C, BLOCK_SIZE_D))
        b_first = tl.where(a_2d == 0.0, x, a_2d * carry_H[None, :] + x)
        b_scan = tl.where((idx == 0)[:, None], b_first, tl.where(c_valid[:, None], x, 0.0))

        _, H = tl.associative_scan((a_2d, b_scan), axis=0, combine_fn=affine_scan_combine)

        c0_i64 = zero_i64 + c0
        if HAS_SEQ_IDX:
            first_tok_0 = c0_i64 * chunk_size_i64
            prev_tok_0 = tl.where(c0_i64 > 0, first_tok_0 - 1, zero_i64)
            seq_first_0 = tl.load(seq_idx_ptr + first_tok_0 * stride_seq_idx_seqlen)
            seq_prev_0 = tl.load(seq_idx_ptr + prev_tok_0 * stride_seq_idx_seqlen)
            carry_in = tl.where(seq_first_0 == seq_prev_0, carry_H, 0.0)
        else:
            carry_in = carry_H
        tl.store(states_ptr + c0_i64 * stride_states_chunk_i64 + offs_d_bytes, carry_in.to(st_ty), mask=d_mask)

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
        tl.store(next_ptrs, H_in.to(st_ty), mask=store_next_mask[:, None] & d_mask[None, :])

        carry_H = tl.sum(tl.where((idx == BLOCK_SIZE_C - 1)[:, None], H, 0.0), axis=0)


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "nchunks",
        "stride_x_batch",
        "stride_out_batch",
        "stride_dt_batch",
        "stride_dt_head",
        "stride_dA_cs_batch",
        "stride_dA_cs_head",
        "stride_seq_idx_batch",
        "stride_B_batch",
        "stride_C_batch",
        "stride_states_batch",
    )
)
def _pipelined_grouped_cb_scan_fwd_kernel(
    x_ptr,
    out_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    B_ptr,
    C_ptr,
    prev_states_ptr,
    D_ptr,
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
    stride_B_batch,
    stride_B_seqlen,
    stride_B_group,
    stride_B_dstate,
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
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_N_HI: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K_N: tl.constexpr,
):
    """LPT-scheduled pipelined grouped-CB forward chunk scan: loads ``C_m`` and computes ``CB`` tiles on-the-fly ONCE
    per CTA across ``HEADS_PER_CTA`` heads, reads BF16 entering states with coalesced transposes, and fuses ``D*x``
    without reloading ``x`` (zero ``cb`` HBM allocation)."""
    n_tiles_m = tl.cdiv(chunk_size, BLOCK_M)
    pid_m = (n_tiles_m - 1) - tl.program_id(axis=0)
    pid_hg_i32 = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if pid_m * BLOCK_M >= chunk_size_limit:
        return

    h_start_i32 = pid_hg_i32 * HEADS_PER_CTA
    pid_g_i32 = h_start_i32 // nheads_ngroups_ratio

    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_g = pid_g_i32.to(tl.int64)
    h_start = h_start_i32.to(tl.int64)

    x_base = x_ptr + pid_b * stride_x_batch + pid_c * chunk_size * stride_x_seqlen + h_start * stride_x_head
    out_base = out_ptr + pid_b * stride_out_batch + pid_c * chunk_size * stride_out_seqlen + h_start * stride_out_head
    dt_base = dt_ptr + pid_b * stride_dt_batch + pid_c * stride_dt_chunk + h_start * stride_dt_head
    dA_base = dA_cumsum_ptr + pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + h_start * stride_dA_cs_head
    B_base = B_ptr + pid_b * stride_B_batch + pid_c * chunk_size * stride_B_seqlen + pid_g * stride_B_group
    C_base = C_ptr + pid_b * stride_C_batch + pid_c * chunk_size * stride_C_seqlen + pid_g * stride_C_group
    ps_base = (
        prev_states_ptr + pid_b * stride_states_batch + pid_c * stride_states_chunk + h_start * stride_states_head
    )
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_kn = tl.arange(0, BLOCK_K_N)
    m_mask = offs_m < chunk_size_limit
    n_mask = offs_n < hdim
    kn_lo_mask = offs_kn < dstate

    if HAS_SEQ_IDX:
        seq_idx_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=m_mask, other=-1)
        prev_offset = tl.where(pid_c_i32 > 0, -stride_seq_idx_seqlen, 0).to(tl.int64)
        seq_idx_prev = tl.load(seq_idx_ptr + prev_offset)
        same_as_prev = m_mask & (seq_idx_m == seq_idx_prev)
    else:
        same_as_prev = m_mask

    c_lo = tl.load(
        C_base + offs_m[:, None] * stride_C_seqlen + offs_kn[None, :] * stride_C_dstate,
        mask=m_mask[:, None] & kn_lo_mask[None, :],
        other=0.0,
    ).to(tl.bfloat16)
    if HAS_N_HI:
        offs_kn_hi = BLOCK_K_N + offs_kn
        kn_hi_mask = offs_kn_hi < dstate
        c_hi = tl.load(
            C_base + offs_m[:, None] * stride_C_seqlen + offs_kn_hi[None, :] * stride_C_dstate,
            mask=m_mask[:, None] & kn_hi_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)

    offs_k0 = tl.arange(0, BLOCK_M)
    k0_mask = offs_k0 < chunk_size_limit
    b0_lo = tl.trans(
        tl.load(
            B_base + offs_k0[:, None] * stride_B_seqlen + offs_kn[None, :] * stride_B_dstate,
            mask=k0_mask[:, None] & kn_lo_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
    )
    cb0_acc = tl.dot(c_lo, b0_lo, out_dtype=tl.float32)
    if HAS_N_HI:
        b0_hi = tl.trans(
            tl.load(
                B_base + offs_k0[:, None] * stride_B_seqlen + offs_kn_hi[None, :] * stride_B_dstate,
                mask=k0_mask[:, None] & kn_hi_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
        )
        cb0_acc = tl.dot(c_hi, b0_hi, acc=cb0_acc, out_dtype=tl.float32)

    valid_cb0 = m_mask[:, None] & k0_mask[None, :] & (offs_m[:, None] >= offs_k0[None, :])
    if HAS_SEQ_IDX:
        seq_k0 = tl.load(seq_idx_ptr + offs_k0 * stride_seq_idx_seqlen, mask=k0_mask, other=-2)
        valid_cb0 = valid_cb0 & (seq_idx_m[:, None] == seq_k0[None, :])
    cb0 = tl.where(valid_cb0, cb0_acc, 0.0).to(tl.bfloat16)

    if pid_m == 0:
        for r in range(HEADS_PER_CTA):
            dA_h = dA_base + r * stride_dA_cs_head
            dt_h = dt_base + r * stride_dt_head
            x_h = x_base + r * stride_x_head
            ps_h = ps_base + r * stride_states_head
            out_h = out_base + r * stride_out_head

            dA_cs_m = tl.load(dA_h + offs_m * stride_dA_cs_csize, mask=m_mask, other=0.0).to(tl.float32)
            ps_lo = tl.trans(
                tl.load(
                    ps_h + offs_n[:, None] * stride_states_hdim + offs_kn[None, :] * stride_states_dstate,
                    mask=n_mask[:, None] & kn_lo_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            )
            acc = tl.dot(c_lo, ps_lo, out_dtype=tl.float32)
            if HAS_N_HI:
                ps_hi = tl.trans(
                    tl.load(
                        ps_h + offs_n[:, None] * stride_states_hdim + offs_kn_hi[None, :] * stride_states_dstate,
                        mask=n_mask[:, None] & kn_hi_mask[None, :],
                        other=0.0,
                    ).to(tl.bfloat16)
                )
                acc = tl.dot(c_hi, ps_hi, acc=acc, out_dtype=tl.float32)

            scale_m = tl.where(same_as_prev, fast_exp(tl.where(same_as_prev, dA_cs_m, 0.0)), 0.0)
            acc = tl.where(same_as_prev[:, None], acc * scale_m[:, None], 0.0)

            dt_k0 = tl.load(dt_h + offs_k0 * stride_dt_csize, mask=k0_mask, other=0.0).to(tl.float32)
            diff0 = tl.where(cb0 != 0.0, dA_cs_m[:, None] - dA_cs_m[None, :], 0.0)
            m0 = (cb0.to(tl.float32) * fast_exp(diff0) * dt_k0[None, :]).to(tl.bfloat16)
            x0 = tl.load(
                x_h + offs_k0[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim,
                mask=k0_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            acc = tl.dot(m0, x0, acc=acc, out_dtype=tl.float32)

            if HAS_D:
                D_val = tl.load(D_ptr + (h_start + r) * stride_D_head).to(tl.float32)
                acc += x0.to(tl.float32) * D_val

            tl.store(
                out_h + offs_m[:, None] * stride_out_seqlen + offs_n[None, :] * stride_out_hdim,
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
    else:
        offs_k1 = BLOCK_M + tl.arange(0, BLOCK_M)
        k1_mask = offs_k1 < chunk_size_limit
        b1_lo = tl.trans(
            tl.load(
                B_base + offs_k1[:, None] * stride_B_seqlen + offs_kn[None, :] * stride_B_dstate,
                mask=k1_mask[:, None] & kn_lo_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
        )
        cb1_acc = tl.dot(c_lo, b1_lo, out_dtype=tl.float32)
        if HAS_N_HI:
            b1_hi = tl.trans(
                tl.load(
                    B_base + offs_k1[:, None] * stride_B_seqlen + offs_kn_hi[None, :] * stride_B_dstate,
                    mask=k1_mask[:, None] & kn_hi_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            )
            cb1_acc = tl.dot(c_hi, b1_hi, acc=cb1_acc, out_dtype=tl.float32)

        valid_cb1 = m_mask[:, None] & k1_mask[None, :] & (offs_m[:, None] >= offs_k1[None, :])
        if HAS_SEQ_IDX:
            seq_k1 = tl.load(seq_idx_ptr + offs_k1 * stride_seq_idx_seqlen, mask=k1_mask, other=-2)
            valid_cb1 = valid_cb1 & (seq_idx_m[:, None] == seq_k1[None, :])
        cb1 = tl.where(valid_cb1, cb1_acc, 0.0).to(tl.bfloat16)

        for r in range(HEADS_PER_CTA):
            dA_h = dA_base + r * stride_dA_cs_head
            dt_h = dt_base + r * stride_dt_head
            x_h = x_base + r * stride_x_head
            ps_h = ps_base + r * stride_states_head
            out_h = out_base + r * stride_out_head

            dA_cs_m = tl.load(dA_h + offs_m * stride_dA_cs_csize, mask=m_mask, other=0.0).to(tl.float32)
            ps_lo = tl.trans(
                tl.load(
                    ps_h + offs_n[:, None] * stride_states_hdim + offs_kn[None, :] * stride_states_dstate,
                    mask=n_mask[:, None] & kn_lo_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            )
            acc = tl.dot(c_lo, ps_lo, out_dtype=tl.float32)
            if HAS_N_HI:
                ps_hi = tl.trans(
                    tl.load(
                        ps_h + offs_n[:, None] * stride_states_hdim + offs_kn_hi[None, :] * stride_states_dstate,
                        mask=n_mask[:, None] & kn_hi_mask[None, :],
                        other=0.0,
                    ).to(tl.bfloat16)
                )
                acc = tl.dot(c_hi, ps_hi, acc=acc, out_dtype=tl.float32)

            scale_m = tl.where(same_as_prev, fast_exp(tl.where(same_as_prev, dA_cs_m, 0.0)), 0.0)
            acc = tl.where(same_as_prev[:, None], acc * scale_m[:, None], 0.0)

            dA_cs_k0 = tl.load(dA_h + offs_k0 * stride_dA_cs_csize, mask=k0_mask, other=0.0).to(tl.float32)
            dt_k0 = tl.load(dt_h + offs_k0 * stride_dt_csize, mask=k0_mask, other=0.0).to(tl.float32)
            diff0 = tl.where(cb0 != 0.0, dA_cs_m[:, None] - dA_cs_k0[None, :], 0.0)
            m0 = (cb0.to(tl.float32) * fast_exp(diff0) * dt_k0[None, :]).to(tl.bfloat16)
            x0 = tl.load(
                x_h + offs_k0[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim,
                mask=k0_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            acc = tl.dot(m0, x0, acc=acc, out_dtype=tl.float32)

            dt_k1 = tl.load(dt_h + offs_k1 * stride_dt_csize, mask=k1_mask, other=0.0).to(tl.float32)
            diff1 = tl.where(cb1 != 0.0, dA_cs_m[:, None] - dA_cs_m[None, :], 0.0)
            m1 = (cb1.to(tl.float32) * fast_exp(diff1) * dt_k1[None, :]).to(tl.bfloat16)
            x1 = tl.load(
                x_h + offs_k1[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim,
                mask=k1_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            acc = tl.dot(m1, x1, acc=acc, out_dtype=tl.float32)

            if HAS_D:
                D_val = tl.load(D_ptr + (h_start + r) * stride_D_head).to(tl.float32)
                acc += x1.to(tl.float32) * D_val

            tl.store(
                out_h + offs_m[:, None] * stride_out_seqlen + offs_n[None, :] * stride_out_hdim,
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )


# ---------------------------------------------------------------------------
# 3. Pipelined BF16-dstate backward scan kernels (on-the-fly CB, 1D ddA, BN=128)
# ---------------------------------------------------------------------------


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
def _pipelined_bwd_dstates_kernel(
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
    HAS_SEQ_IDX: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Grouped backward dstates: shares L1-resident ``C`` across ``HEADS_PER_CTA`` heads and writes compact BF16
    ``dstates``."""
    pid_hg = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    h_base_i32 = pid_hg * HEADS_PER_CTA
    pid_g_i32 = h_base_i32 // nheads_ngroups_ratio

    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_g = pid_g_i32.to(tl.int64)
    h_base = h_base_i32.to(tl.int64)

    num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n

    c_base = c_ptr + pid_b * stride_c_batch + pid_c * chunk_size * stride_c_seqlen + pid_g * stride_c_group
    dout_base = (
        dout_ptr + pid_b * stride_dout_batch + pid_c * chunk_size * stride_dout_seqlen + h_base * stride_dout_head
    )
    dA_base = dA_cumsum_ptr + pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + h_base * stride_dA_cs_head
    ds_base = (
        dprev_states_ptr
        + pid_b * stride_dprev_states_batch
        + pid_c * stride_dprev_states_chunk
        + h_base * stride_dprev_states_head
    )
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

    for r in range(HEADS_PER_CTA):
        dout_h = dout_base + r * stride_dout_head
        dA_h = dA_base + r * stride_dA_cs_head
        dout_ptrs = dout_h + (offs_m[:, None] * stride_dout_hdim + offs_k[None, :] * stride_dout_seqlen)
        c_ptrs = c_base + (offs_k[:, None] * stride_c_seqlen + offs_n[None, :] * stride_c_dstate)
        dA_ptrs = dA_h + offs_k * stride_dA_cs_csize
        if HAS_SEQ_IDX:
            seq_ptrs = seq_idx_ptr + offs_k * stride_seq_idx_seqlen

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
            k_in_bounds = offs_k < chunk_size_limit - k
            if HAS_SEQ_IDX:
                seq_k = tl.load(seq_ptrs, mask=k_in_bounds, other=-1)
                k_valid = k_in_bounds & (seq_k == seq_idx_prev)
                seq_ptrs += BLOCK_SIZE_K * stride_seq_idx_seqlen
            else:
                k_valid = k_in_bounds

            dout_tile = tl.load(dout_ptrs, mask=m_mask[:, None] & k_valid[None, :], other=0.0).to(tl.float32)
            c_tile = tl.load(c_ptrs, mask=k_valid[:, None] & n_mask[None, :], other=0.0)
            dA_cs_k = tl.load(dA_ptrs, mask=k_valid, other=0.0).to(tl.float32)
            scale_k = tl.where(k_valid, fast_exp(tl.where(k_valid, dA_cs_k, 0.0)), 0.0)
            dout_scaled = (dout_tile * scale_k[None, :]).to(tl.bfloat16)
            acc = tl.dot(dout_scaled, c_tile.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)

            dout_ptrs += BLOCK_SIZE_K * stride_dout_seqlen
            c_ptrs += BLOCK_SIZE_K * stride_c_seqlen
            dA_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

        out_ptrs = (
            ds_base
            + r * stride_dprev_states_head
            + (offs_m[:, None] * stride_dprev_states_hdim + offs_n[None, :] * stride_dprev_states_dstate)
        )
        tl.store(out_ptrs, acc.to(dprev_states_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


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
def _pipelined_state_passing_bwd_kernel(
    dstates_ptr,
    states_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    ddA_cs_ws_ptr,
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
    stride_seq_idx_batch,
    stride_seq_idx_seqlen,
    stride_ddA_cs_batch,
    stride_ddA_cs_chunk,
    stride_ddA_cs_head,
    stride_ddA_cs_block,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_C: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    """Reverse blocked parallel state passing: FP32 carry, scan, and ``ddA_last`` dot in registers, BF16 HBM I/O."""
    pid_d = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2).to(tl.int64)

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
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch

    offs_d = pid_d * BLOCK_SIZE_D + tl.arange(0, BLOCK_SIZE_D)
    d_mask = offs_d < dim
    offs_d_ds = (zero_i64 + offs_d) * stride_dstates_dim
    offs_d_s = (zero_i64 + offs_d) * stride_states_dim
    idx = tl.arange(0, BLOCK_SIZE_C)
    ds_ty = dstates_ptr.dtype.element_ty

    carry_dS = tl.zeros((BLOCK_SIZE_D,), dtype=tl.float32)
    n_superblocks = tl.cdiv(nchunks, BLOCK_SIZE_C)
    for blk in range(n_superblocks):
        c_hi = (nchunks - 1) - blk * BLOCK_SIZE_C
        c_rev = c_hi - idx
        c_valid = c_rev >= 0
        c_rev_i64 = zero_i64 + c_rev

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

        a_scan = tl.where(src_valid, g_src, 1.0)
        a_2d = tl.broadcast_to(a_scan[:, None], (BLOCK_SIZE_C, BLOCK_SIZE_D))
        b_scan = tl.where((idx == 0)[:, None], carry_dS[None, :], tl.where(src_valid[:, None], dS_prev, 0.0))

        _, E = tl.associative_scan((a_2d, b_scan), axis=0, combine_fn=affine_scan_combine)

        ds_out_ptrs = dstates_ptr + c_rev_i64[:, None] * stride_dstates_chunk_i64 + offs_d_ds[None, :]
        tl.store(ds_out_ptrs, E.to(ds_ty), mask=c_valid[:, None] & d_mask[None, :])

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

        E_last = tl.sum(tl.where((idx == (BLOCK_SIZE_C - 1))[:, None], E, 0.0), axis=0)
        g_lo = tl.sum(tl.where(idx == (BLOCK_SIZE_C - 1), g_cur, 0.0), axis=0)
        carry_next = tl.where(g_lo == 0.0, dS_lo, g_lo * E_last + dS_lo)
        carry_dS = tl.where(c_lo >= 0, carry_next, E_last)


@triton.jit(
    do_not_specialize=(
        "seqlen",
        "nchunks",
        "stride_c_batch",
        "stride_b_batch",
        "stride_cb_batch",
        "stride_seq_idx_batch",
    )
)
def _pipelined_cb_lower_kernel(
    c_ptr,
    b_ptr,
    cb_ptr,
    seq_idx_ptr,
    chunk_size,
    dstate,
    seqlen,
    nchunks,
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
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Packed lower-triangle transient ``CB = C @ B^T`` in BF16 (1 or 3 tiles per chunk, zero wasted upper tiles),
    pre-masked with causal and ``seq_idx`` bounds; stays L2-hot for ``bwd_dx`` and ``bwd_dcb_ddA`` then is freed."""
    pid_t = tl.program_id(axis=0)
    pid_m = tl.where(pid_t == 0, 0, 1)
    pid_n = tl.where(pid_t == 2, 1, 0)
    pid_g_i32 = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if pid_m * BLOCK_M >= chunk_size_limit or pid_n * BLOCK_N >= chunk_size_limit:
        return

    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_g = pid_g_i32.to(tl.int64)

    c_base = c_ptr + pid_b * stride_c_batch + pid_c * chunk_size * stride_c_seqlen + pid_g * stride_c_group
    b_base = b_ptr + pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_g * stride_b_group
    cb_base = cb_ptr + pid_b * stride_cb_batch + pid_c * stride_cb_chunk + pid_g * stride_cb_group
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < chunk_size_limit
    n_mask = offs_n < chunk_size_limit

    c_ptrs = c_base + offs_m[:, None] * stride_c_seqlen + offs_k[None, :] * stride_c_dstate
    b_ptrs = b_base + offs_k[:, None] * stride_b_dstate + offs_n[None, :] * stride_b_seqlen
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, dstate, BLOCK_K):
        k_mask = offs_k < dstate - k
        c_t = tl.load(c_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.bfloat16)
        b_t = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.bfloat16)
        acc = tl.dot(c_t, b_t, acc=acc, out_dtype=tl.float32)
        c_ptrs += BLOCK_K * stride_c_dstate
        b_ptrs += BLOCK_K * stride_b_dstate

    valid = m_mask[:, None] & n_mask[None, :] & (offs_m[:, None] >= offs_n[None, :])
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=m_mask, other=-1)
        seq_n = tl.load(seq_idx_ptr + offs_n * stride_seq_idx_seqlen, mask=n_mask, other=-2)
        valid = valid & (seq_m[:, None] == seq_n[None, :])

    cb_out = tl.where(valid, acc, 0.0).to(cb_ptr.dtype.element_ty)
    tl.store(
        cb_base + offs_m[:, None] * stride_cb_m + offs_n[None, :] * stride_cb_n,
        cb_out,
        mask=(offs_m[:, None] < chunk_size) & (offs_n[None, :] < chunk_size),
    )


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
        "stride_seq_idx_batch",
        "stride_b_batch",
        "stride_cb_batch",
        "stride_dstates_batch",
        "stride_dx_batch",
        "stride_ddt_batch",
        "stride_ddt_head",
        "stride_dD_m",
        "stride_dD_batch",
    )
)
def _pipelined_bwd_dx_kernel(
    x_ptr,
    dout_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    D_ptr,
    b_ptr,
    cb_ptr,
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
    stride_cb_batch,
    stride_cb_chunk,
    stride_cb_group,
    stride_cb_m,
    stride_cb_n,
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
    stride_ddt_csize,
    stride_dD_m,
    stride_dD_batch,
    stride_dD_chunk,
    stride_dD_head,
    HAS_D: tl.constexpr,
    COMPUTE_DD: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Per-head backward ``dx`` reading L2-hot pre-masked ``CB`` (coalesced transpose) and BF16 ``dstates``, processing
    upper tiles before diagonal so ``dout_d`` stays live for ``D``/``dD`` (1× load), writing directly to ``dx_ptr``."""
    pid_m = tl.program_id(axis=0)
    pid_h_i32 = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

    pid_g_i32 = pid_h_i32 // nheads_ngroups_ratio
    pid_b = pid_b_i32.to(tl.int64)
    pid_c = pid_c_i32.to(tl.int64)
    pid_h = pid_h_i32.to(tl.int64)
    pid_g = pid_g_i32.to(tl.int64)

    chunk_size_limit = tl.minimum(chunk_size, seqlen - pid_c_i32 * chunk_size)
    if pid_m * BLOCK_M >= chunk_size_limit:
        if COMPUTE_DD:
            dD_ptr = (
                dD_ws_ptr
                + pid_m.to(tl.int64) * stride_dD_m
                + pid_b * stride_dD_batch
                + pid_c * stride_dD_chunk
                + pid_h * stride_dD_head
            )
            tl.store(dD_ptr + tl.arange(0, 1), tl.zeros((1,), dtype=tl.float32))
        return

    x_ptr += pid_b * stride_x_batch + pid_c * chunk_size * stride_x_seqlen + pid_h * stride_x_head
    dout_ptr += pid_b * stride_dout_batch + pid_c * chunk_size * stride_dout_seqlen + pid_h * stride_dout_head
    dt_ptr += pid_b * stride_dt_batch + pid_c * stride_dt_chunk + pid_h * stride_dt_head
    dA_cumsum_ptr += pid_b * stride_dA_cs_batch + pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head
    b_ptr += pid_b * stride_b_batch + pid_c * chunk_size * stride_b_seqlen + pid_g * stride_b_group
    cb_ptr += pid_b * stride_cb_batch + pid_c * stride_cb_chunk + pid_g * stride_cb_group
    dstates_ptr += pid_b * stride_dstates_batch + pid_c * stride_dstates_chunk + pid_h * stride_dstates_head
    dx_ptr += pid_b * stride_dx_batch + pid_c * chunk_size * stride_dx_seqlen + pid_h * stride_dx_head
    ddt_ws_ptr += pid_b * stride_ddt_batch + pid_c * stride_ddt_chunk + pid_h * stride_ddt_head
    if HAS_SEQ_IDX:
        seq_idx_ptr += pid_b * stride_seq_idx_batch + pid_c * chunk_size * stride_seq_idx_seqlen

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < chunk_size_limit
    n_mask = offs_n < hdim

    b_ptrs = b_ptr + offs_m[:, None] * stride_b_seqlen + offs_k[None, :] * stride_b_dstate
    ds_ptrs = dstates_ptr + offs_k[:, None] * stride_dstates_dstate + offs_n[None, :] * stride_dstates_hdim
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, dstate, BLOCK_K):
        k_mask = offs_k < dstate - k
        b_t = tl.load(b_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.bfloat16)
        ds_t = tl.load(ds_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.bfloat16)
        acc = tl.dot(b_t, ds_t, acc=acc, out_dtype=tl.float32)
        b_ptrs += BLOCK_K * stride_b_dstate
        ds_ptrs += BLOCK_K * stride_dstates_dstate

    dA_cs_m = tl.load(dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=m_mask, other=0.0).to(tl.float32)
    dA_cs_last = tl.load(dA_cumsum_ptr + (chunk_size_limit - 1) * stride_dA_cs_csize).to(tl.float32)
    if HAS_SEQ_IDX:
        seq_idx_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=m_mask, other=-1)
        seq_idx_last = tl.load(seq_idx_ptr + (chunk_size_limit - 1) * stride_seq_idx_seqlen)
        same_last = m_mask & (seq_idx_m == seq_idx_last)
    else:
        same_last = m_mask
    scale_state = tl.where(same_last, fast_exp(tl.where(same_last, dA_cs_last - dA_cs_m, 0.0)), 0.0)
    acc = tl.where(same_last[:, None], acc * scale_state[:, None], 0.0)

    offs_kb = tl.arange(0, BLOCK_M)
    for k0 in range((pid_m + 1) * BLOCK_M, chunk_size_limit, BLOCK_M):
        k_offs = k0 + offs_kb
        k_mask = k_offs < chunk_size_limit
        cbt_u = tl.trans(
            tl.load(
                cb_ptr + k_offs[:, None] * stride_cb_m + offs_m[None, :] * stride_cb_n,
                mask=k_mask[:, None] & m_mask[None, :],
                other=0.0,
            )
        ).to(tl.float32)
        dA_cs_k = tl.load(dA_cumsum_ptr + k_offs * stride_dA_cs_csize, mask=k_mask, other=0.0).to(tl.float32)
        diff_u = tl.where(cbt_u != 0.0, dA_cs_k[None, :] - dA_cs_m[:, None], 0.0)
        m_u = (cbt_u * fast_exp(diff_u)).to(tl.bfloat16)
        dout_u = tl.load(
            dout_ptr + k_offs[:, None] * stride_dout_seqlen + offs_n[None, :] * stride_dout_hdim,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(m_u, dout_u, acc=acc, out_dtype=tl.float32)

    cbt_d = tl.trans(
        tl.load(
            cb_ptr + offs_m[:, None] * stride_cb_m + offs_m[None, :] * stride_cb_n,
            mask=m_mask[:, None] & m_mask[None, :],
            other=0.0,
        )
    ).to(tl.float32)
    diff_d = tl.where(cbt_d != 0.0, dA_cs_m[None, :] - dA_cs_m[:, None], 0.0)
    m_d = (cbt_d * fast_exp(diff_d)).to(tl.bfloat16)
    dout_d = tl.load(
        dout_ptr + offs_m[:, None] * stride_dout_seqlen + offs_n[None, :] * stride_dout_hdim,
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.bfloat16)
    acc = tl.dot(m_d, dout_d, acc=acc, out_dtype=tl.float32)

    x_res = tl.load(
        x_ptr + offs_m[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim,
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    ddt = tl.sum(tl.where(m_mask[:, None] & n_mask[None, :], acc * x_res, 0.0), axis=1)
    tl.store(ddt_ws_ptr + offs_m * stride_ddt_csize, ddt, mask=m_mask)

    dt_m = tl.load(dt_ptr + offs_m * stride_dt_csize, mask=m_mask, other=0.0).to(tl.float32)
    acc = acc * dt_m[:, None]
    if HAS_D:
        D_val = tl.load(D_ptr + pid_h * stride_D_head).to(tl.float32)
        dout_f32 = dout_d.to(tl.float32)
        acc += dout_f32 * D_val
        if COMPUTE_DD:
            dD_scalar = tl.sum(tl.where(m_mask[:, None] & n_mask[None, :], dout_f32 * x_res, 0.0))
            dD_ptr = (
                dD_ws_ptr
                + pid_m.to(tl.int64) * stride_dD_m
                + pid_b * stride_dD_batch
                + pid_c * stride_dD_chunk
                + pid_h * stride_dD_head
            )
            tl.store(dD_ptr, dD_scalar)

    tl.store(
        dx_ptr + offs_m[:, None] * stride_dx_seqlen + offs_n[None, :] * stride_dx_hdim,
        acc.to(dx_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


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
def _pipelined_bwd_dcb_ddA_kernel(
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
    HAS_SEQ_IDX: tl.constexpr,
    HAS_ROW_WS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Packed lower-triangle ``dcb`` + exact 1D algebraic ``ddA`` kernel reading L2-hot pre-masked ``CB``."""
    pid_t = tl.program_id(axis=0)
    pid_m = tl.where(pid_t == 0, 0, 1)
    pid_n = tl.where(pid_t == 2, 1, 0)
    pid_g_i32 = tl.program_id(axis=1)
    pid_bc = tl.program_id(axis=2)
    pid_b_i32 = pid_bc // nchunks
    pid_c_i32 = pid_bc - pid_b_i32 * nchunks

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
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + offs_m * stride_seq_idx_seqlen, mask=m_mask, other=-1)
        seq_n = tl.load(seq_idx_ptr + offs_n * stride_seq_idx_seqlen, mask=n_mask, other=-2)
        valid = valid & (seq_m[:, None] == seq_n[None, :])

    cb_raw = tl.load(
        cb_ptr + offs_m[:, None] * stride_cb_m + offs_n[None, :] * stride_cb_n,
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.bfloat16)
    cb_strict = tl.where(offs_m[:, None] > offs_n[None, :], cb_raw, 0.0).to(tl.bfloat16)

    col_store_mask = offs_n < (chunk_size_limit - 1)
    is_strict_lower_tile = pid_m > pid_n
    acc_dcb = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for _ in range(nheads_ngroups_ratio):
        dout_ptrs = dout_ptr + (offs_m[:, None] * stride_dout_seqlen + offs_k[None, :] * stride_dout_hdim)
        x_ptrs = x_ptr + (offs_k[:, None] * stride_x_hdim + offs_n[None, :] * stride_x_seqlen)
        dot_h = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, hdim, BLOCK_SIZE_K):
            k_mask = offs_k < hdim - k
            dout_tile = tl.load(dout_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.bfloat16)
            x_tile = tl.load(x_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.bfloat16)
            dot_h = tl.dot(dout_tile, x_tile, acc=dot_h, out_dtype=tl.float32)
            dout_ptrs += BLOCK_SIZE_K * stride_dout_hdim
            x_ptrs += BLOCK_SIZE_K * stride_x_hdim

        dt_n = tl.load(dt_ptr + offs_n * stride_dt_csize, mask=n_mask, other=0.0).to(tl.float32)
        dA_cs_m = tl.load(dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=m_mask, other=0.0).to(tl.float32)
        dA_cs_n = tl.load(dA_cumsum_ptr + offs_n * stride_dA_cs_csize, mask=n_mask, other=0.0).to(tl.float32)
        diff = tl.where(valid, dA_cs_m[:, None] - dA_cs_n[None, :], 0.0)
        dcb_h = tl.where(valid, dot_h * dt_n[None, :] * fast_exp(diff), 0.0)
        acc_dcb += dcb_h

        w_tile = dcb_h * cb_strict.to(tl.float32)
        w_col = tl.sum(w_tile, axis=0)
        w_row = tl.sum(w_tile, axis=1)
        if HAS_ROW_WS:
            if is_strict_lower_tile:
                tl.store(ddA_row_ws_ptr + offs_m * stride_ddA_row_csize, w_row, mask=m_mask)
            ddA_row_ws_ptr += stride_ddA_row_head

        if is_strict_lower_tile:  # noqa: SIM108 - Triton control flow on runtime tile predicate
            ddA_col = tl.cumsum(w_col, axis=0)
        else:
            ddA_col = tl.cumsum(w_col - w_row, axis=0)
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
def _pipelined_bwd_db_kernel(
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
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_CS: tl.constexpr,
):
    """Full-``dstate`` ``BN=128`` ``dB`` kernel: reads ``x`` and ``dcb`` ONCE (vs 2×), reads BF16 ``dstates``, and
    writes ``dB`` directly into ``d_xbc_conv``."""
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

    for _ in range(nheads_ngroups_ratio):
        x_ptrs = x_ptr + (offs_m[:, None] * stride_x_seqlen + offs_k[None, :] * stride_x_hdim)
        ds_ptrs = dstates_ptr + (offs_k[:, None] * stride_dstates_hdim + offs_n[None, :] * stride_dstates_dstate)
        db_h = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, hdim, BLOCK_SIZE_K):
            k_mask = offs_k < hdim - k
            x_tile = tl.load(x_ptrs, mask=same_last[:, None] & k_mask[None, :], other=0.0).to(tl.bfloat16)
            ds_tile = tl.load(ds_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.bfloat16)
            db_h = tl.dot(x_tile, ds_tile, acc=db_h, out_dtype=tl.float32)
            x_ptrs += BLOCK_SIZE_K * stride_x_hdim
            ds_ptrs += BLOCK_SIZE_K * stride_dstates_hdim

        dA_cs_last = tl.load(dA_cumsum_ptr + (chunk_size_limit - 1) * stride_dA_cs_csize).to(tl.float32)
        dA_cs_m = tl.load(dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=same_last, other=0.0).to(tl.float32)
        dt_m = tl.load(dt_ptr + offs_m * stride_dt_csize, mask=same_last, other=0.0).to(tl.float32)
        diff = tl.where(same_last, dA_cs_last - dA_cs_m, 0.0)
        scale = tl.where(same_last, fast_exp(diff) * dt_m, 0.0)
        db_h = tl.where(same_last[:, None], db_h * scale[:, None], 0.0)

        b_tile = tl.load(b_tile_ptrs, mask=same_last[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        g_state_h = tl.sum(db_h * b_tile, axis=1)
        tl.store(g_state_ws_ptr + (offs_m + 1) * stride_g_state_csize, g_state_h, mask=store_g_mask)

        acc_db += db_h
        x_ptr += stride_x_head
        dstates_ptr += stride_dstates_head
        dt_ptr += stride_dt_head
        dA_cumsum_ptr += stride_dA_cs_head
        g_state_ws_ptr += stride_g_state_head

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

        dcb_tile = tl.load(dcb_ptrs, mask=valid_cs, other=0.0).to(tl.bfloat16)
        c_k_tile = tl.load(c_ptrs, mask=cs_in_bounds[:, None] & n_mask[None, :], other=0.0).to(tl.bfloat16)
        acc_db = tl.dot(dcb_tile, c_k_tile, acc=acc_db, out_dtype=tl.float32)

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
def _pipelined_bwd_dc_kernel(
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
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_CS: tl.constexpr,
):
    """Full-``dstate`` ``BN=128`` ``dC`` kernel: reads ``dout`` and ``dcb`` ONCE (vs 2×), reads BF16 ``states``, and
    writes ``dC`` directly into ``d_xbc_conv``."""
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

    for _ in range(nheads_ngroups_ratio):
        dout_ptrs = dout_ptr + (offs_m[:, None] * stride_dout_seqlen + offs_k[None, :] * stride_dout_hdim)
        ps_ptrs = prev_states_ptr + (
            offs_k[:, None] * stride_prev_states_hdim + offs_n[None, :] * stride_prev_states_dstate
        )
        dc_h = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, hdim, BLOCK_SIZE_K):
            k_mask = offs_k < hdim - k
            dout_tile = tl.load(dout_ptrs, mask=same_prev[:, None] & k_mask[None, :], other=0.0).to(tl.bfloat16)
            ps_tile = tl.load(ps_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0).to(tl.bfloat16)
            dc_h = tl.dot(dout_tile, ps_tile, acc=dc_h, out_dtype=tl.float32)
            dout_ptrs += BLOCK_SIZE_K * stride_dout_hdim
            ps_ptrs += BLOCK_SIZE_K * stride_prev_states_hdim

        dA_cs_m = tl.load(dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=same_prev, other=0.0).to(tl.float32)
        scale = tl.where(same_prev, fast_exp(tl.where(same_prev, dA_cs_m, 0.0)), 0.0)
        dc_h = tl.where(same_prev[:, None], dc_h * scale[:, None], 0.0)

        c_tile = tl.load(c_tile_ptrs, mask=same_prev[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        g_prev_h = tl.sum(dc_h * c_tile, axis=1)
        tl.store(g_prev_ws_ptr + offs_m * stride_g_prev_csize, g_prev_h, mask=m_mask)

        acc_dc += dc_h
        dout_ptr += stride_dout_head
        prev_states_ptr += stride_prev_states_head
        dA_cumsum_ptr += stride_dA_cs_head
        g_prev_ws_ptr += stride_g_prev_head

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

        dcb_tile = tl.load(dcb_ptrs, mask=valid_cs, other=0.0).to(tl.bfloat16)
        b_k_tile = tl.load(b_ptrs, mask=cs_in_bounds[:, None] & n_mask[None, :], other=0.0).to(tl.bfloat16)
        acc_dc = tl.dot(dcb_tile, b_k_tile, acc=acc_dc, out_dtype=tl.float32)

        dcb_ptrs += BLOCK_SIZE_CS * stride_dcb_cs
        b_ptrs += BLOCK_SIZE_CS * stride_b_seqlen

    dc_ptrs = dc_ptr + (offs_m[:, None] * stride_dc_seqlen + offs_n[None, :] * stride_dc_dstate)
    tl.store(dc_ptrs, acc_dc.to(dc_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


# ---------------------------------------------------------------------------
# 4. Pipelined scan forward/backward launchers
# ---------------------------------------------------------------------------


def _choose_scan_fwd_heads_per_cta(heads_per_group: int, nchunks: int) -> int:
    cap = 4 if nchunks <= 16 else 8
    for candidate in (8, 4, 2, 1):
        if candidate <= cap and heads_per_group % candidate == 0:
            return candidate
    return 1


def _launch_pipelined_states_forward(
    hidden_states: torch.Tensor,
    B: torch.Tensor,
    dt_out: torch.Tensor,
    dA_cumsum: torch.Tensor,
    chunk_size: int,
    seq_idx: torch.Tensor | None,
) -> torch.Tensor:
    batch, length, nheads, headdim = hidden_states.shape
    _, _, ngroups, dstate = B.shape
    nchunks = math.ceil(length / chunk_size)
    has_seq_idx = seq_idx is not None
    seq_strides = (seq_idx.stride(0), seq_idx.stride(1)) if has_seq_idx else (0, 0)

    states = torch.empty((batch, nchunks, nheads, headdim, dstate), device=hidden_states.device, dtype=torch.bfloat16)
    bm = max(16, triton.next_power_of_2(headdim))
    bn = min(128, max(16, triton.next_power_of_2(dstate)))
    # BK=32 keeps BN=128 spill-free on sm_89/sm_90a with seq_idx (BK=64 spills 2-6 KB/thread).
    bk = min(32, max(16, triton.next_power_of_2(chunk_size)))
    grid_state = (triton.cdiv(headdim, bm) * triton.cdiv(dstate, bn), nheads, batch * nchunks)
    _pipelined_chunk_state_fwd_kernel[grid_state](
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
        HAS_SEQ_IDX=has_seq_idx,
        HEADS_PER_CTA=1,
        BLOCK_SIZE_M=bm,
        BLOCK_SIZE_N=bn,
        BLOCK_SIZE_K=bk,
        num_warps=4,
        num_stages=2,
    )

    dim = headdim * dstate
    states_flat = states.view(batch, nchunks, nheads, dim)
    dA_chunk_last = dA_cumsum[:, :, :, -1]
    grid_pass = (triton.cdiv(dim, _SP_BLOCK_D), batch, nheads)
    _pipelined_state_passing_fwd_kernel[grid_pass](
        states_flat,
        dA_chunk_last,
        seq_idx,
        dim,
        nchunks,
        length,
        chunk_size,
        *states_flat.stride(),
        dA_chunk_last.stride(0),
        dA_chunk_last.stride(2),
        dA_chunk_last.stride(1),
        *seq_strides,
        HAS_SEQ_IDX=has_seq_idx,
        BLOCK_SIZE_C=_SP_FWD_BLOCK_C,
        BLOCK_SIZE_D=_SP_BLOCK_D,
        num_warps=4,
        num_stages=1,
    )
    return states


def pipelined_chunk_scan_forward(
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
    *,
    gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pipelined grouped-CB scan forward returning ``(y_scan, y_norm, rstd, dt_out, dA_cumsum, states_bf16)``."""
    batch, length, nheads, headdim = hidden_states.shape
    _, _, ngroups, dstate = B.shape
    dt_min, dt_max = (0.0, float("inf")) if dt_limit is None else (float(dt_limit[0]), float(dt_limit[1]))
    seq_i32 = seq_idx.to(torch.int32) if seq_idx is not None else None
    hidden_states, dt, A, B, C, D, dt_bias, seq_i32 = with_unit_inner_stride(
        hidden_states, dt, A, B, C, D, dt_bias, seq_i32
    )

    device = hidden_states.device
    want_gnorm = gate is not None and norm_weight is not None
    out = torch.empty((batch, length, nheads, headdim), device=device, dtype=torch.bfloat16)
    if batch == 0 or length == 0:
        empty_f32 = torch.empty((batch, nheads, 0, chunk_size), device=device, dtype=torch.float32)
        empty_st = torch.empty((batch, 0, nheads, headdim, dstate), device=device, dtype=torch.bfloat16)
        ynorm = torch.empty((batch, length, nheads, headdim), device=device, dtype=gate.dtype) if want_gnorm else None
        rstd = torch.empty((ngroups, 0), device=device, dtype=torch.float32) if want_gnorm else None
        return out, ynorm, rstd, empty_f32, empty_f32, empty_st

    nchunks = math.ceil(length / chunk_size)
    nheads_ngroups_ratio = nheads // ngroups
    has_seq_idx = seq_i32 is not None
    seq_strides = (seq_i32.stride(0), seq_i32.stride(1)) if has_seq_idx else (0, 0)
    fwd_cfgs = get_forward_kernel_configs(chunk_size, headdim, dstate, device)

    with torch.cuda.device(device):
        dt_out, dA_cumsum = launch_chunk_cumsum_forward(
            dt, A, chunk_size, dt_bias, dt_softplus, dt_min, dt_max, seq_i32, fwd_cfgs["chunk_cumsum"]
        )
        states = _launch_pipelined_states_forward(hidden_states, B, dt_out, dA_cumsum, chunk_size, seq_i32)

        bm = min(64, max(16, triton.next_power_of_2(chunk_size)))
        bn = max(16, triton.next_power_of_2(headdim))
        bk_n = min(64, max(16, triton.next_power_of_2(dstate)))
        has_n_hi = dstate > bk_n
        hpc = _choose_scan_fwd_heads_per_cta(nheads_ngroups_ratio, nchunks)
        grid_scan = (triton.cdiv(chunk_size, bm), nheads // hpc, batch * nchunks)
        _pipelined_grouped_cb_scan_fwd_kernel[grid_scan](
            hidden_states,
            out,
            dt_out,
            dA_cumsum,
            seq_i32,
            B,
            C,
            states,
            D,
            chunk_size,
            headdim,
            dstate,
            length,
            nchunks,
            nheads_ngroups_ratio,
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
            *B.stride(),
            *C.stride(),
            *states.stride(),
            D.stride(0) if D is not None else 0,
            HAS_D=D is not None,
            HAS_SEQ_IDX=has_seq_idx,
            HAS_N_HI=has_n_hi,
            HEADS_PER_CTA=hpc,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K_N=bk_n,
            num_warps=4,
            num_stages=2,
        )

        if want_gnorm:
            d_inner = nheads * headdim
            ynorm_3d, rstd = gated_rms_norm_forward_with_rstd(
                out.view(batch, length, d_inner),
                norm_weight,
                gate,
                group_size=nheads_ngroups_ratio * headdim,
                eps=norm_eps,
                out_dtype=gate.dtype,
                return_rstd=True,
                weight_in_fp32=True,
            )
            ynorm = ynorm_3d.view(batch, length, nheads, headdim)
        else:
            ynorm = None
            rstd = None

    return out, ynorm, rstd, dt_out, dA_cumsum, states


def pipelined_chunk_scan_backward(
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
    *,
    dt_out: torch.Tensor | None = None,
    dA_cumsum: torch.Tensor | None = None,
    states: torch.Tensor | None = None,
    dx_out: torch.Tensor | None = None,
    dB_out: torch.Tensor | None = None,
    dC_out: torch.Tensor | None = None,
    ddt_out: torch.Tensor | None = None,
    need_dA: bool = True,
    need_dD: bool = True,
    need_ddt_bias: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Pipelined scan backward using BF16 ``states``/``dstates``, transient L2-hot lower-triangle ``CB`` (zero saved
    HBM), 1D ``ddA``, and optional direct writes into ``dx_out``/``dB_out``/``dC_out``/``ddt_out`` (zero ``cat``)."""
    batch, length, nheads, headdim = hidden_states.shape
    _, _, ngroups, dstate = B.shape
    dt_min, dt_max = (0.0, float("inf")) if dt_limit is None else (float(dt_limit[0]), float(dt_limit[1]))

    if batch == 0 or length == 0:
        dx = dx_out if dx_out is not None else torch.zeros_like(hidden_states)
        ddt = ddt_out if ddt_out is not None else torch.zeros_like(dt)
        dA = torch.zeros_like(A) if need_dA else None
        dB = dB_out if dB_out is not None else torch.zeros_like(B)
        dC = dC_out if dC_out is not None else torch.zeros_like(C)
        dD = torch.zeros_like(D) if (D is not None and need_dD) else None
        ddt_bias = torch.zeros_like(dt_bias) if (dt_bias is not None and need_ddt_bias) else None
        return dx, ddt, dA, dB, dC, dD, ddt_bias

    seq_i32 = seq_idx.to(torch.int32) if seq_idx is not None else None
    dout, hidden_states, dt, A, B, C, D, dt_bias, seq_i32 = with_unit_inner_stride(
        dout, hidden_states, dt, A, B, C, D, dt_bias, seq_i32
    )
    device = hidden_states.device
    nchunks = math.ceil(length / chunk_size)
    nheads_ngroups_ratio = nheads // ngroups
    has_seq_idx = seq_i32 is not None
    seq_strides = (seq_i32.stride(0), seq_i32.stride(1)) if has_seq_idx else (0, 0)
    fwd_cfgs = get_forward_kernel_configs(chunk_size, headdim, dstate, device)
    bwd_cfgs = get_backward_kernel_configs(chunk_size, headdim, dstate, device)

    with torch.cuda.device(device):
        if dt_out is None or dA_cumsum is None:
            dt_out, dA_cumsum = launch_chunk_cumsum_forward(
                dt, A, chunk_size, dt_bias, dt_softplus, dt_min, dt_max, seq_i32, fwd_cfgs["chunk_cumsum"]
            )
        if states is None:
            _pipelined_stats["recompute_states_calls"] += 1
            states = _launch_pipelined_states_forward(hidden_states, B, dt_out, dA_cumsum, chunk_size, seq_i32)

        # 1. Per-head dprev_states in BF16 (0 spills, full SM occupancy).
        dstates = torch.empty((batch, nchunks, nheads, headdim, dstate), device=device, dtype=torch.bfloat16)
        bm_ds = max(16, triton.next_power_of_2(headdim))
        bn_ds = min(128, max(16, triton.next_power_of_2(dstate)))
        # BK=32 keeps BN=128 spill-free on sm_89/sm_90a with seq_idx (BK=64 spills 2-6 KB/thread).
        bk_ds = min(32, max(16, triton.next_power_of_2(chunk_size)))
        grid_ds = (triton.cdiv(headdim, bm_ds) * triton.cdiv(dstate, bn_ds), nheads, batch * nchunks)
        _pipelined_bwd_dstates_kernel[grid_ds](
            dout,
            C,
            dstates,
            dA_cumsum,
            seq_i32,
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
            HAS_SEQ_IDX=has_seq_idx,
            HEADS_PER_CTA=1,
            BLOCK_SIZE_M=bm_ds,
            BLOCK_SIZE_N=bn_ds,
            BLOCK_SIZE_K=bk_ds,
            num_warps=4,
            num_stages=2,
        )

        # 2. In-place FP32-carry / BF16-HBM reverse state passing.
        dim = headdim * dstate
        n_blocks_sp = triton.cdiv(dim, _SP_BLOCK_D)
        # BC=8 keeps HAS_SEQ_IDX=True spill-free on sm_89/sm_90a (BC=16 spills ~110-120 B/thread).
        sp_bwd_bc = _SP_BWD_SHORT_BLOCK_C if (nchunks <= 8 or has_seq_idx) else _SP_BWD_LONG_BLOCK_C
        dstates_flat = dstates.view(batch, nchunks, nheads, dim)
        states_flat = states.view(batch, nchunks, nheads, dim)
        dA_chunk_last = dA_cumsum[:, :, :, -1]
        ddA_last_ws = torch.empty((batch, nheads, nchunks, n_blocks_sp), device=device, dtype=torch.float32)
        grid_sp_bwd = (n_blocks_sp, batch, nheads)
        _pipelined_state_passing_bwd_kernel[grid_sp_bwd](
            dstates_flat,
            states_flat,
            dA_chunk_last,
            seq_i32,
            ddA_last_ws,
            dim,
            nchunks,
            length,
            chunk_size,
            *dstates_flat.stride(),
            *states_flat.stride(),
            dA_chunk_last.stride(0),
            dA_chunk_last.stride(2),
            dA_chunk_last.stride(1),
            *seq_strides,
            ddA_last_ws.stride(0),
            ddA_last_ws.stride(2),
            ddA_last_ws.stride(1),
            ddA_last_ws.stride(3),
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SIZE_C=sp_bwd_bc,
            BLOCK_SIZE_D=_SP_BLOCK_D,
            num_warps=4,
            num_stages=1,
        )

        # 3a. Transient lower-triangle pre-masked CB (stays L2-hot for bwd_dx & bwd_dcb_ddA, freed right after).
        bm_cb = min(64, max(16, triton.next_power_of_2(chunk_size)))
        bk_n = min(64, max(16, triton.next_power_of_2(dstate)))
        n_tiles_cb = triton.cdiv(chunk_size, bm_cb)
        n_lower_tiles = n_tiles_cb * (n_tiles_cb + 1) // 2
        cb = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=device, dtype=torch.bfloat16)
        grid_cb = (n_lower_tiles, ngroups, batch * nchunks)
        _pipelined_cb_lower_kernel[grid_cb](
            C,
            B,
            cb,
            seq_i32,
            chunk_size,
            dstate,
            length,
            nchunks,
            *C.stride(),
            *B.stride(),
            *cb.stride(),
            *seq_strides,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_M=bm_cb,
            BLOCK_N=bm_cb,
            BLOCK_K=bk_n,
            num_warps=4,
            num_stages=1,
        )

        # 3b. Per-head bwd_dx reading L2-hot CB and BF16 dstates, single dout load, direct dx_out write.
        bm_dx = bm_cb
        bn_dx = max(16, triton.next_power_of_2(headdim))
        n_tiles_dx_m = n_tiles_cb
        dx = (
            dx_out
            if dx_out is not None
            else torch.empty((batch, length, nheads, headdim), device=device, dtype=hidden_states.dtype)
        )
        ddt_ws = torch.empty((batch, nheads, nchunks, 1, chunk_size), device=device, dtype=torch.float32)
        has_d = D is not None
        compute_dd = has_d and need_dD
        if compute_dd:
            dD_ws = torch.empty((n_tiles_dx_m, 1, batch, nchunks, nheads), device=device, dtype=torch.float32)
            dD_strides = (dD_ws.stride(0), dD_ws.stride(2), dD_ws.stride(3), dD_ws.stride(4))
        else:
            dD_ws = None
            dD_strides = (0, 0, 0, 0)

        grid_dx = (n_tiles_dx_m, nheads, batch * nchunks)
        _pipelined_bwd_dx_kernel[grid_dx](
            hidden_states,
            dout,
            dt_out,
            dA_cumsum,
            seq_i32,
            D,
            B,
            cb,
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
            *cb.stride(),
            *dstates.stride(),
            *dx.stride(),
            ddt_ws.stride(0),
            ddt_ws.stride(2),
            ddt_ws.stride(1),
            ddt_ws.stride(4),
            *dD_strides,
            HAS_D=has_d,
            COMPUTE_DD=compute_dd,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_M=bm_dx,
            BLOCK_N=bn_dx,
            BLOCK_K=bk_n,
            num_warps=4,
            num_stages=2,
        )

        # 4. Packed lower-triangle dcb + 1D algebraic ddA reading the same L2-hot CB, then free CB immediately.
        bm_dcb = bm_cb
        bn_dcb = bm_cb
        bk_dcb = max(16, triton.next_power_of_2(headdim))
        n_tiles_dcb_m = n_tiles_cb
        n_tiles_dcb_n = n_tiles_cb
        n_tiles_row_strict = max(n_tiles_dcb_n - 1, 0)
        has_row_ws = n_tiles_row_strict > 0

        dcb = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=device, dtype=torch.bfloat16)
        ddA_col_ws = torch.empty(
            (batch, nheads, nchunks, n_tiles_dcb_m, chunk_size), device=device, dtype=torch.float32
        )
        if has_row_ws:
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

        grid_dcb = (n_lower_tiles, ngroups, batch * nchunks)
        _pipelined_bwd_dcb_ddA_kernel[grid_dcb](
            hidden_states,
            dout,
            dt_out,
            dA_cumsum,
            cb,
            seq_i32,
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
            HAS_SEQ_IDX=has_seq_idx,
            HAS_ROW_WS=has_row_ws,
            BLOCK_SIZE_M=bm_dcb,
            BLOCK_SIZE_N=bn_dcb,
            BLOCK_SIZE_K=bk_dcb,
            num_warps=4,
            num_stages=1,
        )
        del cb

        # 5. BN=64 low-spill dB kernel writing directly into dB_out.
        bm_bc = min(64, max(16, triton.next_power_of_2(chunk_size)))
        bn_bc = min(64, max(16, triton.next_power_of_2(dstate)))
        bk_bc = max(16, triton.next_power_of_2(headdim))
        bcs_bc = min(64, max(16, triton.next_power_of_2(chunk_size)))
        n_tiles_db_m = triton.cdiv(chunk_size, bm_bc)
        n_tiles_db_n = triton.cdiv(dstate, bn_bc)
        dB = (
            dB_out
            if dB_out is not None
            else torch.empty((batch, length, ngroups, dstate), device=device, dtype=B.dtype)
        )
        g_state_ws = torch.empty(
            (batch, nheads, nchunks, n_tiles_db_n, chunk_size), device=device, dtype=torch.float32
        )
        grid_db = (n_tiles_db_m * n_tiles_db_n, ngroups, batch * nchunks)
        _pipelined_bwd_db_kernel[grid_db](
            hidden_states,
            dstates,
            B,
            C,
            dcb,
            dt_out,
            dA_cumsum,
            seq_i32,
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
            dcb.stride(4),
            dcb.stride(3),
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
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SIZE_M=bm_bc,
            BLOCK_SIZE_N=bn_bc,
            BLOCK_SIZE_K=bk_bc,
            BLOCK_SIZE_CS=bcs_bc,
            num_warps=4,
            num_stages=1,
        )
        del dstates

        # 6. BN=64 low-spill dC kernel writing directly into dC_out.
        n_tiles_dc_m = triton.cdiv(chunk_size, bm_bc)
        n_tiles_dc_n = triton.cdiv(dstate, bn_bc)
        dC = (
            dC_out
            if dC_out is not None
            else torch.empty((batch, length, ngroups, dstate), device=device, dtype=C.dtype)
        )
        g_prev_ws = torch.empty((batch, nheads, nchunks, n_tiles_dc_n, chunk_size), device=device, dtype=torch.float32)
        grid_dc = (n_tiles_dc_m * n_tiles_dc_n, ngroups, batch * nchunks)
        _pipelined_bwd_dc_kernel[grid_dc](
            dout,
            states,
            C,
            B,
            dcb,
            dA_cumsum,
            seq_i32,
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
            dcb.stride(3),
            dcb.stride(4),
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
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SIZE_M=bm_bc,
            BLOCK_SIZE_N=bn_bc,
            BLOCK_SIZE_K=bk_bc,
            BLOCK_SIZE_CS=bcs_bc,
            num_warps=4,
            num_stages=1,
        )
        del dcb

        # 7. Fused ddA + dt backward writing directly into ddt_out.
        ddt, dA_ws, ddt_bias_ws = launch_chunk_cumsum_backward(
            ddA_col_ws,
            ddA_row_ws,
            g_state_ws,
            g_prev_ws,
            ddA_last_ws,
            ddt_ws,
            dt,
            A,
            dt_bias,
            chunk_size,
            dt_softplus,
            dt_min,
            dt_max,
            n_tiles_dcb_m=n_tiles_dcb_m,
            n_tiles_row_strict=n_tiles_row_strict,
            block_m_dcb=bm_dcb,
            block_n_dcb=bn_dcb,
            n_tiles_db_n=n_tiles_db_n,
            n_tiles_dc_n=n_tiles_dc_n,
            n_tiles_dx_n=1,
            n_blocks_sp=n_blocks_sp,
            cfg=bwd_cfgs["chunk_cumsum_bwd"],
            ddt_out=ddt_out,
        )

        # 8. Deterministic parameter reductions (skipped when A, D, dt_bias are all frozen, e.g. LoRA).
        want_dt_bias = dt_bias is not None and need_ddt_bias
        if need_dA or compute_dd or want_dt_bias:
            dA, ddt_bias, dD = launch_reduce_param_grads(
                dA_ws,
                ddt_bias_ws if want_dt_bias else None,
                dD_ws if compute_dd else None,
                A_dtype=A.dtype,
                dt_bias_dtype=dt_bias.dtype if want_dt_bias else None,
                D_dtype=D.dtype if compute_dd else None,
                n_items=batch * nchunks,
                n_d_items=n_tiles_dx_m * batch * nchunks if compute_dd else 0,
                nheads=nheads,
            )
            if not need_dA:
                dA = None
        else:
            dA, ddt_bias, dD = None, None, None

    return dx, ddt, dA, dB, dC, dD, ddt_bias


# ---------------------------------------------------------------------------
# 5. Autograd nodes: standalone scan & zero-cat fused conv+scan+norm(+out_proj)
# ---------------------------------------------------------------------------


class _PipelinedChunkScanFn(torch.autograd.Function):
    """Standalone pipelined Mamba-2 chunk scan autograd node (no ``cb`` saved, BF16 ``states``)."""

    @staticmethod
    def forward(
        ctx,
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
        seq_idx: torch.Tensor | None,
        save_states: bool,
    ) -> torch.Tensor:
        _pipelined_stats["standalone_scan_calls"] += 1
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            out, _, _, dt_out, dA_cumsum, states = pipelined_chunk_scan_forward(
                hidden_states,
                dt,
                A,
                B,
                C,
                chunk_size,
                D,
                dt_bias,
                dt_softplus,
                dt_limit,
                seq_idx=seq_idx,
            )
        ctx.save_for_backward(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            seq_idx,
            dt_out,
            dA_cumsum,
            states if save_states else None,
        )
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = bool(dt_softplus)
        ctx.dt_limit = dt_limit
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        hidden_states, dt, A, B, C, D, dt_bias, seq_idx, dt_out, dA_cumsum, states = ctx.saved_tensors
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            dx, ddt, dA, dB, dC, dD, ddt_bias = pipelined_chunk_scan_backward(
                dout,
                hidden_states,
                dt,
                A,
                B,
                C,
                ctx.chunk_size,
                D,
                dt_bias,
                ctx.dt_softplus,
                ctx.dt_limit,
                seq_idx=seq_idx,
                dt_out=dt_out,
                dA_cumsum=dA_cumsum,
                states=states,
                need_dA=bool(ctx.needs_input_grad[2]),
                need_dD=bool(D is not None and ctx.needs_input_grad[6]),
                need_ddt_bias=bool(dt_bias is not None and ctx.needs_input_grad[7]),
            )
        return (
            dx if ctx.needs_input_grad[0] else None,
            ddt if ctx.needs_input_grad[1] else None,
            dA if ctx.needs_input_grad[2] else None,
            dB if ctx.needs_input_grad[3] else None,
            dC if ctx.needs_input_grad[4] else None,
            None,
            dD if (D is not None and ctx.needs_input_grad[6]) else None,
            ddt_bias if (dt_bias is not None and ctx.needs_input_grad[7]) else None,
            None,
            None,
            None,
            None,
        )


def pipelined_mamba2_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] | None = None,
    seq_idx: torch.Tensor | None = None,
    *,
    save_states: bool = True,
) -> torch.Tensor:
    """Differentiable pipelined grouped-CB Mamba-2 chunk scan (BF16 states, on-the-fly CB)."""
    need_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (hidden_states, dt, A, B, C, D, dt_bias)
    )
    if not need_grad:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            return pipelined_chunk_scan_forward(
                hidden_states, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit, seq_idx=seq_idx
            )[0]
    return _PipelinedChunkScanFn.apply(
        hidden_states, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit, seq_idx, save_states
    )


def _apply_out_proj_forward(
    y_norm: torch.Tensor,
    out_weight: torch.Tensor,
    residual: torch.Tensor | None,
) -> torch.Tensor:
    orig_shape = (*y_norm.shape[:-1], out_weight.shape[0])
    y_2d = y_norm.reshape(-1, y_norm.shape[-1])
    w = out_weight if out_weight.dtype == y_2d.dtype else out_weight.to(y_2d.dtype)
    if residual is not None:
        res_2d = residual.reshape(-1, orig_shape[-1])
        if res_2d.dtype != y_2d.dtype:
            res_2d = res_2d.to(y_2d.dtype)
        return torch.addmm(res_2d, y_2d, w.t()).view(orig_shape)
    return F.linear(y_2d, w).view(orig_shape)


class _PipelinedMambaConvScanNormFn(torch.autograd.Function):
    """Zero-``cat`` fused ``causal_conv1d_silu + pipelined_grouped_cb_scan + gated_rms_norm`` (plus optional
    ``out_proj + residual`` when ``drop_norm_outs=True`` so ``y_norm`` is never retained in HBM)."""

    @staticmethod
    def forward(
        ctx,
        proj: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor | None,
        A_log: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        norm_w: torch.Tensor,
        out_proj_w: torch.Tensor | None,
        residual: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        in_split: tuple[int, int, int],
        conv_split: tuple[int, int, int],
        mamba_heads: int,
        mamba_head_dim: int,
        mamba_groups: int,
        ssm_state_size: int,
        chunk_size: int,
        dt_limit: tuple[float, float] | None,
        norm_eps: float,
        drop_states: bool,
        drop_conv: bool,
    ) -> torch.Tensor:
        _pipelined_stats["conv_scan_norm_calls"] += 1
        bs, slen, _ = proj.shape
        d_inner, conv_dim, _ = in_split
        gate, xbc, dt = proj.split(in_split, dim=-1)

        with torch.autocast(device_type=proj.device.type, enabled=False):
            cw_in = conv_w if conv_w.dtype == xbc.dtype else conv_w.to(xbc.dtype)
            cb_in = None if conv_b is None else (conv_b if conv_b.dtype == xbc.dtype else conv_b.to(xbc.dtype))
            xbc_conv = causal_conv1d_silu_forward(xbc, cw_in, cb_in, seq_idx=seq_idx)
            x_ssm, b_ssm, c_ssm = xbc_conv.split(conv_split, dim=-1)
            A = -torch.exp(A_log.float())
            y_scan, y_norm, rstd, dt_out, dA_cumsum, states = pipelined_chunk_scan_forward(
                x_ssm.view(bs, slen, mamba_heads, mamba_head_dim),
                dt,
                A,
                b_ssm.view(bs, slen, mamba_groups, ssm_state_size),
                c_ssm.view(bs, slen, mamba_groups, ssm_state_size),
                chunk_size,
                D,
                dt_bias,
                True,
                dt_limit,
                seq_idx=seq_idx,
                gate=gate,
                norm_weight=norm_w,
                norm_eps=norm_eps,
            )

        y_norm_3d = y_norm.view(bs, slen, d_inner)
        if out_proj_w is not None:
            out = _apply_out_proj_forward(y_norm_3d, out_proj_w, residual)
            del y_norm, y_norm_3d
        else:
            out = y_norm_3d

        ctx.save_for_backward(
            proj,
            xbc_conv if not drop_conv else None,
            conv_w,
            conv_b,
            A,
            D,
            dt_bias,
            norm_w,
            out_proj_w,
            seq_idx,
            y_scan,
            rstd,
            dt_out,
            dA_cumsum,
            states if not drop_states else None,
        )
        ctx.in_split = in_split
        ctx.conv_split = conv_split
        ctx.mamba_heads = mamba_heads
        ctx.mamba_head_dim = mamba_head_dim
        ctx.mamba_groups = mamba_groups
        ctx.ssm_state_size = ssm_state_size
        ctx.chunk_size = chunk_size
        ctx.dt_limit = dt_limit
        ctx.norm_group_size = (mamba_heads // mamba_groups) * mamba_head_dim
        ctx.alog_dtype = A_log.dtype
        ctx.has_out_proj = out_proj_w is not None
        ctx.has_residual = residual is not None
        ctx.res_dtype = residual.dtype if residual is not None else proj.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (
            proj,
            xbc_conv,
            conv_w,
            conv_b,
            A,
            D,
            dt_bias,
            norm_w,
            out_proj_w,
            seq_idx,
            y_scan,
            rstd,
            dt_out,
            dA_cumsum,
            states,
        ) = ctx.saved_tensors
        (
            need_proj,
            need_cw,
            need_cb,
            need_alog,
            need_d,
            need_dtbias,
            need_nw,
            need_outw,
            need_res,
        ) = ctx.needs_input_grad[:9]

        bs, slen, _ = proj.shape
        d_inner, conv_dim, _ = ctx.in_split
        gate, xbc, dt = proj.split(ctx.in_split, dim=-1)

        # Pre-allocate ONE dproj buffer for direct dgate / dxbc / ddt writes (zero aten::cat).
        dproj = torch.empty_like(proj) if need_proj else None
        dgate_out = dproj[:, :, :d_inner] if dproj is not None else None
        dxbc_out = dproj[:, :, d_inner : d_inner + conv_dim] if dproj is not None else None
        ddt_out = dproj[:, :, d_inner + conv_dim :] if dproj is not None else None

        dw_out = None
        dres = None
        if ctx.has_out_proj:
            compute_dtype = gate.dtype
            dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
            if dy_2d.dtype != compute_dtype:
                dy_2d = dy_2d.to(compute_dtype)
            if not dy_2d.is_contiguous():
                dy_2d = dy_2d.contiguous()
            w_out = out_proj_w if out_proj_w.dtype == compute_dtype else out_proj_w.to(compute_dtype)
            d_ynorm = torch.mm(dy_2d, w_out).view(bs, slen, d_inner)
            if ctx.has_residual and need_res:
                dres = grad_out if grad_out.dtype == ctx.res_dtype else grad_out.to(ctx.res_dtype)
        else:
            d_ynorm = grad_out
            dy_2d = None

        with torch.autocast(device_type=proj.device.type, enabled=False):
            dy_scan_3d, dnorm_w, _, y_rec = gated_rms_norm_backward_into(
                d_ynorm,
                y_scan.view(bs, slen, d_inner),
                norm_w,
                rstd,
                gate,
                group_size=ctx.norm_group_size,
                need_dw=need_nw,
                weight_in_fp32=True,
                emit_y_dtype=gate.dtype if (ctx.has_out_proj and need_outw) else None,
                dg_out=dgate_out,
            )
        del d_ynorm

        if ctx.has_out_proj and need_outw and y_rec is not None:
            y_rec_2d = y_rec.reshape(-1, d_inner)
            dw_out = torch.mm(dy_2d.t(), y_rec_2d)
            if dw_out.dtype != out_proj_w.dtype:
                dw_out = dw_out.to(out_proj_w.dtype)
            del y_rec, y_rec_2d

        with torch.autocast(device_type=proj.device.type, enabled=False):
            cw_in = conv_w if conv_w.dtype == xbc.dtype else conv_w.to(xbc.dtype)
            cb_in = None if conv_b is None else (conv_b if conv_b.dtype == xbc.dtype else conv_b.to(xbc.dtype))
            if xbc_conv is None:
                _pipelined_stats["recompute_conv_calls"] += 1
                xbc_conv = causal_conv1d_silu_forward(xbc, cw_in, cb_in, seq_idx=seq_idx)
            x_ssm, b_ssm, c_ssm = xbc_conv.split(ctx.conv_split, dim=-1)

            # Pre-allocate ONE d_xbc_conv buffer for direct dx / dB / dC writes (zero aten::cat).
            d_xbc_conv = torch.empty((bs, slen, conv_dim), device=proj.device, dtype=xbc.dtype)
            gs_dim = ctx.mamba_groups * ctx.ssm_state_size
            dx_out = d_xbc_conv[:, :, :d_inner].view(bs, slen, ctx.mamba_heads, ctx.mamba_head_dim)
            dB_out = d_xbc_conv[:, :, d_inner : d_inner + gs_dim].view(bs, slen, ctx.mamba_groups, ctx.ssm_state_size)
            dC_out = d_xbc_conv[:, :, d_inner + gs_dim :].view(bs, slen, ctx.mamba_groups, ctx.ssm_state_size)

            _, _, dA, _, _, dD, ddt_bias = pipelined_chunk_scan_backward(
                dy_scan_3d.view(bs, slen, ctx.mamba_heads, ctx.mamba_head_dim),
                x_ssm.view(bs, slen, ctx.mamba_heads, ctx.mamba_head_dim),
                dt,
                A,
                b_ssm.view(bs, slen, ctx.mamba_groups, ctx.ssm_state_size),
                c_ssm.view(bs, slen, ctx.mamba_groups, ctx.ssm_state_size),
                ctx.chunk_size,
                D,
                dt_bias,
                True,
                ctx.dt_limit,
                seq_idx=seq_idx,
                dt_out=dt_out,
                dA_cumsum=dA_cumsum,
                states=states,
                dx_out=dx_out,
                dB_out=dB_out,
                dC_out=dC_out,
                ddt_out=ddt_out,
                need_dA=bool(need_alog),
                need_dD=bool(D is not None and need_d),
                need_ddt_bias=bool(dt_bias is not None and need_dtbias),
            )
            del dy_scan_3d, xbc_conv

            _, dcw_k, dcb_k = causal_conv1d_silu_backward_into(
                d_xbc_conv,
                xbc,
                cw_in,
                cb_in,
                seq_idx=seq_idx,
                dx_out=dxbc_out,
                need_dx=need_proj,
                need_dw=need_cw,
                need_db=(conv_b is not None and need_cb),
            )
            del d_xbc_conv

        dcw = None
        if need_cw and dcw_k is not None:
            dcw = dcw_k if dcw_k.dtype == conv_w.dtype else dcw_k.to(conv_w.dtype)
        dcb = None
        if conv_b is not None and need_cb and dcb_k is not None:
            dcb = dcb_k if dcb_k.dtype == conv_b.dtype else dcb_k.to(conv_b.dtype)
        dA_log = (dA * A).to(ctx.alog_dtype) if (need_alog and dA is not None) else None

        return (
            dproj,
            dcw,
            dcb,
            dA_log,
            dD if (D is not None and need_d) else None,
            ddt_bias if (dt_bias is not None and need_dtbias) else None,
            dnorm_w if need_nw else None,
            dw_out if (ctx.has_out_proj and need_outw) else None,
            dres,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def pipelined_mamba2_conv_scan_norm(
    proj: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    A_log: torch.Tensor,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    norm_w: torch.Tensor,
    seq_idx: torch.Tensor | None,
    *,
    in_split: tuple[int, int, int],
    conv_split: tuple[int, int, int],
    mamba_heads: int,
    mamba_head_dim: int,
    mamba_groups: int,
    ssm_state_size: int,
    chunk_size: int,
    dt_limit: tuple[float, float] | None,
    norm_eps: float,
    drop_states: bool = False,
    drop_conv: bool = False,
    out_proj_w: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-``cat`` fused ``conv1d+SiLU -> pipelined grouped-CB scan -> gated RMSNorm`` (+ optional ``out_proj +
    residual`` when ``drop_norm_outs=True``)."""
    need_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (proj, conv_w, conv_b, A_log, D, dt_bias, norm_w, out_proj_w, residual)
    )
    if not need_grad:
        bs, slen, _ = proj.shape
        d_inner, _, _ = in_split
        gate, xbc, dt = proj.split(in_split, dim=-1)
        with torch.autocast(device_type=proj.device.type, enabled=False):
            cw_in = conv_w if conv_w.dtype == xbc.dtype else conv_w.to(xbc.dtype)
            cb_in = None if conv_b is None else (conv_b if conv_b.dtype == xbc.dtype else conv_b.to(xbc.dtype))
            xbc_conv = causal_conv1d_silu_forward(xbc, cw_in, cb_in, seq_idx=seq_idx)
            x_ssm, b_ssm, c_ssm = xbc_conv.split(conv_split, dim=-1)
            A = -torch.exp(A_log.float())
            _, y_norm, _, _, _, _ = pipelined_chunk_scan_forward(
                x_ssm.view(bs, slen, mamba_heads, mamba_head_dim),
                dt,
                A,
                b_ssm.view(bs, slen, mamba_groups, ssm_state_size),
                c_ssm.view(bs, slen, mamba_groups, ssm_state_size),
                chunk_size,
                D,
                dt_bias,
                True,
                dt_limit,
                seq_idx=seq_idx,
                gate=gate,
                norm_weight=norm_w,
                norm_eps=norm_eps,
            )
        y_norm_3d = y_norm.view(bs, slen, d_inner)
        if out_proj_w is not None:
            return _apply_out_proj_forward(y_norm_3d, out_proj_w, residual)
        return y_norm_3d

    return _PipelinedMambaConvScanNormFn.apply(
        proj,
        conv_w,
        conv_b,
        A_log,
        D,
        dt_bias,
        norm_w,
        out_proj_w,
        residual,
        seq_idx,
        in_split,
        conv_split,
        mamba_heads,
        mamba_head_dim,
        mamba_groups,
        ssm_state_size,
        chunk_size,
        dt_limit,
        norm_eps,
        drop_states,
        drop_conv,
    )


# ---------------------------------------------------------------------------
# 6. Load-time kernel warmup (compile every specialization before any step)
# ---------------------------------------------------------------------------


_warmed_pipelined_keys: set[tuple] = set()


def warm_pipelined_mamba2_kernels(
    device: torch.device | str,
    *,
    heads: int,
    head_dim: int,
    state_size: int,
    groups: int,
    chunk_size: int,
    param_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32),
) -> None:
    """Compile every pipelined conv1d, scan forward/backward, and fused gated RMSNorm specialization for this geometry
    so no training step compiles mid-run. Rank-local, no collective."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    if not supports_pipelined_scan(
        heads=heads,
        head_dim=head_dim,
        state_size=state_size,
        groups=groups,
        chunk_size=chunk_size,
        fast_bf16=True,
        dtype=torch.bfloat16,
    ):
        return
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    p_dtypes_key = tuple(dict.fromkeys(param_dtypes))
    warm_key = (dev_idx, heads, head_dim, state_size, groups, chunk_size, p_dtypes_key)
    if warm_key in _warmed_pipelined_keys:
        return

    d_inner = heads * head_dim
    gs_dim = groups * state_size
    conv_dim = d_inner + 2 * gs_dim
    in_dim = d_inner + conv_dim + heads
    in_split = (d_inner, conv_dim, heads)
    conv_split = (d_inner, gs_dim, gs_dim)

    with torch.no_grad():
        # Warm both short (nchunks=2: conv BLOCK_L=64, scan_fwd hpc<=4, sp_bwd BC=8) and long
        # (nchunks=17: conv BLOCK_L=128, scan_fwd hpc<=8, sp_bwd BC=16) specializations at load time.
        long_len = max(17 * chunk_size, 2048 + chunk_size)
        A = -torch.ones(heads, device=dev, dtype=torch.float32)
        for length in (2 * chunk_size, long_len):
            proj = torch.zeros((1, length, in_dim), device=dev, dtype=torch.bfloat16)
            gate, xbc, dt = proj.split(in_split, dim=-1)
            cw = torch.zeros((conv_dim, _CONV_WIDTH), device=dev, dtype=torch.bfloat16)
            cb = torch.zeros((conv_dim,), device=dev, dtype=torch.bfloat16)
            d_xbc = torch.zeros((1, length, conv_dim), device=dev, dtype=torch.bfloat16)
            dproj = torch.zeros_like(proj)
            seq_several = torch.zeros((1, length), device=dev, dtype=torch.int32)
            seq_several[:, chunk_size // 2 :] = 1

            for s_idx in (None, seq_several):
                causal_conv1d_silu_forward(xbc, cw, cb, seq_idx=s_idx)
                for need_p in (True, False):
                    causal_conv1d_silu_backward_into(
                        d_xbc,
                        xbc,
                        cw,
                        cb,
                        seq_idx=s_idx,
                        dx_out=dproj[:, :, d_inner : d_inner + conv_dim],
                        need_dw=need_p,
                        need_db=need_p,
                    )

            x_flat, b_flat, c_flat = xbc.split(conv_split, dim=-1)
            x4 = x_flat.view(1, length, heads, head_dim)
            b4 = b_flat.view(1, length, groups, state_size)
            c4 = c_flat.view(1, length, groups, state_size)
            dout = torch.zeros_like(x4)
            dx_out = d_xbc[:, :, :d_inner].view(1, length, heads, head_dim)
            dB_out = d_xbc[:, :, d_inner : d_inner + gs_dim].view(1, length, groups, state_size)
            dC_out = d_xbc[:, :, d_inner + gs_dim :].view(1, length, groups, state_size)
            ddt_out = dproj[:, :, d_inner + conv_dim :]
            dgate_out = dproj[:, :, :d_inner]

            for p_dtype in dict.fromkeys(param_dtypes):
                D = torch.ones(heads, device=dev, dtype=p_dtype)
                dt_bias = torch.zeros(heads, device=dev, dtype=p_dtype)
                norm_w = torch.ones(d_inner, device=dev, dtype=p_dtype)
                for s_idx in (None, seq_several):
                    y_scan, _, rstd, dt_o, dA_cs, st = pipelined_chunk_scan_forward(
                        x4,
                        dt,
                        A,
                        b4,
                        c4,
                        chunk_size,
                        D,
                        dt_bias,
                        True,
                        (0.0, float("inf")),
                        seq_idx=s_idx,
                        gate=gate,
                        norm_weight=norm_w,
                        norm_eps=1e-5,
                    )
                    for need_p in (True, False):
                        pipelined_chunk_scan_backward(
                            dout,
                            x4,
                            dt,
                            A,
                            b4,
                            c4,
                            chunk_size,
                            D,
                            dt_bias,
                            True,
                            (0.0, float("inf")),
                            seq_idx=s_idx,
                            dt_out=dt_o,
                            dA_cumsum=dA_cs,
                            states=st,
                            dx_out=dx_out,
                            dB_out=dB_out,
                            dC_out=dC_out,
                            ddt_out=ddt_out,
                            need_dA=need_p,
                            need_dD=need_p,
                            need_ddt_bias=need_p,
                        )
                    if s_idx is None:
                        for need_dw in (True, False):
                            gated_rms_norm_backward_into(
                                dout.view(1, length, d_inner),
                                y_scan.view(1, length, d_inner),
                                norm_w,
                                rstd,
                                gate,
                                group_size=(heads // groups) * head_dim,
                                need_dw=need_dw,
                                weight_in_fp32=True,
                                dg_out=dgate_out,
                            )
    torch.cuda.synchronize(dev)
    _warmed_pipelined_keys.add(warm_key)


def get_pipelined_mamba2_triton_kernels() -> dict[str, Any]:
    """Return pipelined Mamba-2 Triton JIT kernels and launch constants for offline precompilation."""
    return {
        "conv_fwd": _causal_conv1d_silu_cl_fwd_kernel,
        "conv_bwd": _causal_conv1d_silu_cl_bwd_kernel,
        "conv_reduce": _reduce_conv1d_grads_kernel,
        "chunk_state_fwd": _pipelined_chunk_state_fwd_kernel,
        "state_passing_fwd": _pipelined_state_passing_fwd_kernel,
        "grouped_cb_scan_fwd": _pipelined_grouped_cb_scan_fwd_kernel,
        "bwd_dstates": _pipelined_bwd_dstates_kernel,
        "state_passing_bwd": _pipelined_state_passing_bwd_kernel,
        "cb_lower": _pipelined_cb_lower_kernel,
        "bwd_dx": _pipelined_bwd_dx_kernel,
        "bwd_dcb_ddA": _pipelined_bwd_dcb_ddA_kernel,
        "bwd_db": _pipelined_bwd_db_kernel,
        "bwd_dc": _pipelined_bwd_dc_kernel,
        "choose_scan_fwd_hpc": _choose_scan_fwd_heads_per_cta,
        "conv_width": _CONV_WIDTH,
        "conv_block_c": _CONV_BLOCK_C,
        "conv_block_l": _CONV_BLOCK_L,
        "sp_fwd_block_c": _SP_FWD_BLOCK_C,
        "sp_bwd_short_block_c": _SP_BWD_SHORT_BLOCK_C,
        "sp_bwd_long_block_c": _SP_BWD_LONG_BLOCK_C,
        "sp_block_d": _SP_BLOCK_D,
    }
