"""Shared backward Triton primitives for the pipelined Mamba-2 chunk scan: GPU launch-config tables, chunk-cumsum
backward, and deterministic parameter-gradient reduction. Adapted from state-spaces/mamba (Tri Dao, Albert Gu;
Apache-2.0, commit e9594ce1c732d97440f0332fdc43170a2294dbfa)."""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl

from halo.kernels.mamba2_scan.forward import (
    NEMOTRON_H_SHAPE,
    quantize_dt_bound,
    require_cuda_device_index,
    resolve_kernel_config_gpu,
    softplus,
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
    """Raises ``ValueError`` unless ``bwd_dcb_ddA``'s ``BLOCK_SIZE_N`` is a multiple of its ``BLOCK_SIZE_M``."""
    if config["BLOCK_SIZE_N"] % config["BLOCK_SIZE_M"] != 0:
        raise ValueError(
            f"bwd_dcb_ddA BLOCK_SIZE_N={config['BLOCK_SIZE_N']} is not a multiple of "
            f"BLOCK_SIZE_M={config['BLOCK_SIZE_M']}: the kernel would leave off-diagonal ddA row sums unwritten; "
            "set BLOCK_SIZE_N to a multiple of BLOCK_SIZE_M"
        )


def get_backward_kernel_configs(
    chunk_size: int, head_dim: int, state_size: int, device: torch.device
) -> dict[str, dict[str, int]]:
    """The backward kernels' launch configs for this shape on ``device``'s GPU (:func:`resolve_kernel_config_gpu`)."""
    by_gpu = BACKWARD_KERNEL_CONFIGS.get((chunk_size, head_dim, state_size), BACKWARD_KERNEL_CONFIGS["default"])
    configs = by_gpu.get(resolve_kernel_config_gpu(require_cuda_device_index(device)), by_gpu["default"])
    _validate_dcb_ddA_tile(configs["bwd_dcb_ddA"])
    return configs


@triton.jit(
    do_not_specialize=(
        "batch",
        "seqlen",
        "stride_ddA_col_batch",
        "stride_ddA_row_batch",
        "stride_g_state_batch",
        "stride_g_prev_batch",
        "stride_ddA_last_batch",
        "stride_ddt_out_batch",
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


@triton.jit(do_not_specialize=("n_items", "n_d_items"))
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
    """Per head block, the fixed-order sums of the per-chunk partials of ``dA``, ``ddt_bias`` and ``D``'s gradient."""
    pid_h = tl.program_id(axis=0)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < nheads
    offs_r = tl.arange(0, BLOCK_R)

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


def get_mamba2_backward_triton_kernels() -> dict[str, Any]:
    """Return shared Mamba-2 backward Triton JIT kernels for offline precompilation."""
    return {
        "chunk_cumsum_bwd": _chunk_cumsum_bwd_kernel,
        "reduce_param_grads": _reduce_param_grads_kernel,
    }
