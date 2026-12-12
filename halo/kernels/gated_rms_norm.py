"""Nemotron-H's gated grouped RMS norm in Triton, with ``NemotronHRMSNormGated``'s arithmetic and casts, and its block
norm (``NemotronHRMSNorm``'s, the weight in fp32): one forward kernel, a deterministic backward (per-slice ``dw``
partials summed in a fixed order, no float atomics), the differentiable op and its warm-ups. Adapted from the gated norm kernel of state-spaces/mamba (layernorm_gated; Tri Dao;
Apache-2.0, commit e9594ce1c732d97440f0332fdc43170a2294dbfa)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.blockwise_fp8_sm90 import (
    BlockwiseFP8Mode,
    fp8_mm_dgrad,
    fp8_mm_fwd,
    fp8_mm_wgrad,
    resolve_effective_fp8_mode,
)
from halo.kernels.nemotron_tunable_gemm import (
    nemotron_tunable_gemm_enabled,
    tuned_addmm_bf16,
    tuned_dgrad_2d,
    tuned_mm_bf16,
    tuned_wgrad_2d,
)

_NEMOTRON_H_GROUP_SIZE = 512  # Nemotron-H Lightning: 4096 channels / 8 groups
_NEMOTRON_H_SUPER_GROUP_SIZE = 1024  # Nemotron-H Super VL: 8192 channels / 8 groups
_MAX_BLOCK_S = 16384  # 64 KiB in fp32

# Keyed by group size. num_stages=1 throughout: double-buffered row vectors would cost registers and occupancy.
_CONFIGS_BY_GROUP_SIZE: dict[int | str, dict[str, dict[str, int]]] = {
    _NEMOTRON_H_GROUP_SIZE: {
        "fwd": {"ROWS_PER_CTA": 4, "num_warps": 4, "num_stages": 1},
        "bwd": {"BLOCKS_PER_SM": 8, "num_warps": 4, "num_stages": 1},
        "reduce_dw": {"BLOCK_N": 32, "BLOCK_R": 16, "num_warps": 4, "num_stages": 1},
    },
    _NEMOTRON_H_SUPER_GROUP_SIZE: {
        "fwd": {"ROWS_PER_CTA": 4, "num_warps": 4, "num_stages": 1},
        "bwd": {"BLOCKS_PER_SM": 4, "num_warps": 8, "num_stages": 1},
        "reduce_dw": {"BLOCK_N": 32, "BLOCK_R": 16, "num_warps": 4, "num_stages": 1},
    },
    "default": {
        "fwd": {"ROWS_PER_CTA": 4, "num_warps": 4, "num_stages": 1},
        "bwd": {"BLOCKS_PER_SM": 8, "num_warps": 4, "num_stages": 1},
        "reduce_dw": {"BLOCK_N": 32, "BLOCK_R": 16, "num_warps": 4, "num_stages": 1},
    },
}

_sm_counts: dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    """The SM count of ``device`` (the current device when it has no index), read once per device."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _sm_counts.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _sm_counts[idx] = count
    return count


def _resolve_norm_configs(group_size: int) -> dict[str, dict[str, int]]:
    """The table's configs for ``group_size``; for an untabled group wider than 512, more warps per row and fewer
    blocks per SM."""
    cfg = _CONFIGS_BY_GROUP_SIZE.get(group_size)
    if cfg is not None:
        return cfg
    base = _CONFIGS_BY_GROUP_SIZE["default"]
    block_s = max(16, triton.next_power_of_2(group_size))
    if block_s <= 512:
        return base
    num_warps = min(max(block_s // 256, 4), 8)
    blocks_per_sm = max(2, 32 // num_warps)
    return {
        "fwd": {"ROWS_PER_CTA": base["fwd"]["ROWS_PER_CTA"], "num_warps": num_warps, "num_stages": 1},
        "bwd": {"BLOCKS_PER_SM": blocks_per_sm, "num_warps": num_warps, "num_stages": 1},
        "reduce_dw": base["reduce_dw"],
    }


def _flatten_to_2d(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` as ``[rows, last_dim]`` with a unit last stride. Leading dims that collapse to one row stride give a
    view: the gate, a split of the mixer's ``in_proj`` output, has strides ``(L * width, width, 1)``, and ``reshape``
    would copy it."""
    last_dim = tensor.shape[-1]
    if tensor.ndim == 2:
        return tensor if tensor.stride(-1) == 1 else tensor.contiguous()
    if tensor.ndim == 1:
        t = tensor if tensor.stride(-1) == 1 else tensor.contiguous()
        return t.view(1, last_dim)

    n_rows = 1
    for s in tensor.shape[:-1]:
        n_rows *= s
    if n_rows == 0:
        return tensor.reshape(0, last_dim)

    if tensor.stride(-1) == 1:
        # The leading dims of size > 1 collapse when each stride is the next one's size times its stride.
        non_trivial = [(tensor.shape[i], tensor.stride(i)) for i in range(tensor.ndim - 1) if tensor.shape[i] > 1]
        if not non_trivial:
            return torch.as_strided(tensor, (1, last_dim), (last_dim, 1), tensor.storage_offset())
        flattenable = True
        for i in range(len(non_trivial) - 1):
            if non_trivial[i][1] != non_trivial[i + 1][0] * non_trivial[i + 1][1]:
                flattenable = False
                break
        if flattenable:
            row_stride = non_trivial[-1][1]
            return torch.as_strided(tensor, (n_rows, last_dim), (row_stride, 1), tensor.storage_offset())

    return tensor.contiguous().view(n_rows, last_dim)


@triton.jit(
    do_not_specialize=(
        "n_rows",
        "rows_per_cta",
    )
)
def _gated_rms_norm_fwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_x_row,
    stride_g_row,
    stride_y_row,
    n_rows,
    group_size,
    eps,
    rows_per_cta,
    HAS_GATE: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    CAST_BEFORE_WEIGHT: tl.constexpr,
    CAST_MUL_TO_WEIGHT: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Per block of rows and group: ``h = x * silu(gate)`` (``x`` ungated), ``rstd = rsqrt(mean(h^2) + eps)`` and
    ``y = w * (h * rstd)`` in fp32, rounded where the eager norm rounds; stores ``rstd`` for the backward on
    request."""
    pid_m = tl.program_id(axis=0)
    pid_g = tl.program_id(axis=1)
    row_start = pid_m * rows_per_cta
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)

    # An int64 zero: adding it widens the row offsets so the address math cannot overflow int32.
    zero_i64 = pid_m.to(tl.int64) - pid_m.to(tl.int64)
    row_start_i64 = zero_i64 + row_start
    g_col_off_i64 = (zero_i64 + pid_g) * group_size
    offs_s = tl.arange(0, BLOCK_S)
    s_mask = offs_s < group_size

    w = tl.load(w_ptr + g_col_off_i64 + offs_s, mask=s_mask, other=0.0).to(tl.float32)
    eps_f32 = tl.cast(eps, tl.float32)

    x_row_ptr = x_ptr + row_start_i64 * stride_x_row + g_col_off_i64 + offs_s
    y_row_ptr = y_ptr + row_start_i64 * stride_y_row + g_col_off_i64 + offs_s
    if HAS_GATE:
        g_row_ptr = g_ptr + row_start_i64 * stride_g_row + g_col_off_i64 + offs_s
    if STORE_RSTD:
        rstd_base = rstd_ptr + (zero_i64 + pid_g) * n_rows

    for row in range(row_start, row_end):
        x = tl.load(x_row_ptr, mask=s_mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g = tl.load(g_row_ptr, mask=s_mask, other=0.0).to(tl.float32)
            h = x * (g * tl.sigmoid(g))
        else:
            h = x

        mean_sq = tl.sum(h * h, axis=0) / group_size
        rstd = tl.rsqrt(mean_sq + eps_f32)
        if STORE_RSTD:
            tl.store(rstd_base + row, rstd)

        h_norm = h * rstd
        if CAST_BEFORE_WEIGHT:
            h_norm = h_norm.to(x_ptr.dtype.element_ty).to(tl.float32)

        y = w * h_norm
        if CAST_MUL_TO_WEIGHT:
            y = y.to(w_ptr.dtype.element_ty)
        tl.store(y_row_ptr, y.to(y_ptr.dtype.element_ty), mask=s_mask)

        x_row_ptr += stride_x_row
        y_row_ptr += stride_y_row
        if HAS_GATE:
            g_row_ptr += stride_g_row


@triton.jit(
    do_not_specialize=(
        "n_rows",
        "n_row_blocks",
    )
)
def _gated_rms_norm_bwd_kernel(
    dy_ptr,
    x_ptr,
    g_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dg_ptr,
    dw_partial_ptr,
    y_out_ptr,
    stride_dy_row,
    stride_x_row,
    stride_g_row,
    stride_dx_row,
    stride_dg_row,
    stride_dw_row,
    stride_y_out_row,
    n_rows,
    n_row_blocks,
    group_size,
    HAS_GATE: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    CAST_BEFORE_WEIGHT: tl.constexpr,
    CAST_M_TO_INPUT: tl.constexpr,
    CAST_DW_PROD: tl.constexpr,
    CAST_DY_TO_MUL: tl.constexpr,
    BLOCK_S: tl.constexpr,
    EMIT_Y: tl.constexpr = False,
    CAST_MUL_TO_WEIGHT: tl.constexpr = False,
):
    """Per balanced slice of rows and group: each row's ``dx`` and ``dgate``, with the eager norm's roundings
    replayed, and the slice's fp32 partial of ``dw``."""
    pid_m = tl.program_id(axis=0)
    pid_g = tl.program_id(axis=1)

    # Balanced deterministic partition of [0, n_rows) across n_row_blocks CTAs.
    base_rows = n_rows // n_row_blocks
    rem = n_rows - base_rows * n_row_blocks
    row_start = pid_m * base_rows + tl.minimum(pid_m, rem)
    row_count = base_rows + tl.where(pid_m < rem, 1, 0)
    row_end = row_start + row_count

    # An int64 zero: adding it widens the row offsets so the address math cannot overflow int32.
    zero_i64 = pid_m.to(tl.int64) - pid_m.to(tl.int64)
    row_start_i64 = zero_i64 + row_start
    g_col_off_i64 = (zero_i64 + pid_g) * group_size
    offs_s = tl.arange(0, BLOCK_S)
    s_mask = offs_s < group_size

    w = tl.load(w_ptr + g_col_off_i64 + offs_s, mask=s_mask, other=0.0).to(tl.float32)
    if COMPUTE_DW:
        dw_acc = tl.zeros((BLOCK_S,), dtype=tl.float32)

    dy_row_ptr = dy_ptr + row_start_i64 * stride_dy_row + g_col_off_i64 + offs_s
    x_row_ptr = x_ptr + row_start_i64 * stride_x_row + g_col_off_i64 + offs_s
    dx_row_ptr = dx_ptr + row_start_i64 * stride_dx_row + g_col_off_i64 + offs_s
    rstd_base = rstd_ptr + (zero_i64 + pid_g) * n_rows
    if HAS_GATE:
        g_row_ptr = g_ptr + row_start_i64 * stride_g_row + g_col_off_i64 + offs_s
        dg_row_ptr = dg_ptr + row_start_i64 * stride_dg_row + g_col_off_i64 + offs_s
    if EMIT_Y:
        y_out_row_ptr = y_out_ptr + row_start_i64 * stride_y_out_row + g_col_off_i64 + offs_s

    for row in range(row_start, row_end):
        x = tl.load(x_row_ptr, mask=s_mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_row_ptr, mask=s_mask, other=0.0).to(tl.float32)
        if CAST_DY_TO_MUL:
            dy = dy.to(w_ptr.dtype.element_ty).to(tl.float32)
        rstd = tl.load(rstd_base + row).to(tl.float32)

        if HAS_GATE:
            g = tl.load(g_row_ptr, mask=s_mask, other=0.0).to(tl.float32)
            sig_g = tl.sigmoid(g)
            silu_g = g * sig_g
            h_norm = (x * silu_g) * rstd
        else:
            h_norm = x * rstd

        if CAST_BEFORE_WEIGHT:  # noqa: SIM108 - a constexpr branch, resolved when the kernel compiles
            h_q = h_norm.to(x_ptr.dtype.element_ty).to(tl.float32)
        else:
            h_q = h_norm

        if EMIT_Y:
            y_val = w * h_q
            if CAST_MUL_TO_WEIGHT:
                y_val = y_val.to(w_ptr.dtype.element_ty)
            tl.store(y_out_row_ptr, y_val.to(y_out_ptr.dtype.element_ty), mask=s_mask)

        if COMPUTE_DW:
            if CAST_DW_PROD:
                dw_acc += (dy * h_q).to(w_ptr.dtype.element_ty).to(tl.float32)
            else:
                dw_acc += dy * h_q

        m = dy * w
        if CAST_M_TO_INPUT:
            m = m.to(x_ptr.dtype.element_ty).to(tl.float32)

        c1 = tl.sum(m * h_norm, axis=0) / group_size
        dh = rstd * (m - h_norm * c1)

        if HAS_GATE:
            dsilu = sig_g + silu_g * (1.0 - sig_g)
            dg = dh * (x * dsilu)
            tl.store(dg_row_ptr, dg.to(dg_ptr.dtype.element_ty), mask=s_mask)
            dx = dh * silu_g
        else:
            dx = dh

        tl.store(dx_row_ptr, dx.to(dx_ptr.dtype.element_ty), mask=s_mask)

        dy_row_ptr += stride_dy_row
        x_row_ptr += stride_x_row
        dx_row_ptr += stride_dx_row
        if HAS_GATE:
            g_row_ptr += stride_g_row
            dg_row_ptr += stride_dg_row
        if EMIT_Y:
            y_out_row_ptr += stride_y_out_row

    if COMPUTE_DW:
        dw_out_ptr = dw_partial_ptr + (zero_i64 + pid_m) * stride_dw_row + g_col_off_i64 + offs_s
        tl.store(dw_out_ptr, dw_acc, mask=s_mask)


@triton.jit(do_not_specialize=("n_row_blocks",))
def _reduce_dw_kernel(
    dw_partial_ptr,
    dw_ptr,
    stride_dw_row,
    n_row_blocks,
    n_cols,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """``dw``: the per-slice partials summed in a fixed order and cast to the weight's dtype, so it is bitwise
    repeatable."""
    pid_n = tl.program_id(axis=0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < n_cols
    offs_r = tl.arange(0, BLOCK_R)

    # An int64 zero: adding it widens the row offsets so the address math cannot overflow int32.
    zero_i64 = pid_n.to(tl.int64) - pid_n.to(tl.int64)
    stride_row_i64 = zero_i64 + stride_dw_row
    offs_n_i64 = zero_i64 + offs_n

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r0 in range(0, n_row_blocks, BLOCK_R):
        r_idx = r0 + offs_r
        r_mask = r_idx < n_row_blocks
        ptrs = dw_partial_ptr + (zero_i64 + r_idx[:, None]) * stride_row_i64 + offs_n_i64[None, :]
        vals = tl.load(ptrs, mask=r_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.sum(vals, axis=0)

    tl.store(dw_ptr + offs_n, acc.to(dw_ptr.dtype.element_ty), mask=n_mask)


def _require_group_size(last_dim: int, group_size: int) -> int:
    """``group_size`` as an int; raises ``ValueError`` unless it divides ``last_dim``, and ``NotImplementedError`` when
    a group is wider than one kernel block holds."""
    gs = int(group_size)
    if gs <= 0 or last_dim % gs != 0:
        raise ValueError(f"hidden_states last dim ({last_dim}) must be divisible by positive group_size ({gs})")
    block_s = max(16, triton.next_power_of_2(gs))
    if block_s > _MAX_BLOCK_S:
        raise NotImplementedError(f"group_size ({gs}) exceeds maximum supported fused width ({_MAX_BLOCK_S})")
    return gs


def _gated_rms_norm_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    group_size: int,
    eps: float,
    out_dtype: torch.dtype | None,
    return_rstd: bool,
    weight_in_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(out, rstd)``: the norm in ``out_dtype`` (``promote_types(weight, hidden_states)`` when ``None``) and the fp32
    ``[groups, rows]`` rstd, ``None`` unless ``return_rstd``. Raises ``ValueError`` on a non-CUDA input or a shape
    mismatch."""
    if not hidden_states.is_cuda:
        raise ValueError("gated_rms_norm requires CUDA tensors")
    if hidden_states.ndim < 1:
        raise ValueError(f"hidden_states must be at least 1D, got shape {tuple(hidden_states.shape)}")
    last_dim = hidden_states.shape[-1]
    if weight.ndim != 1 or weight.shape[0] != last_dim:
        raise ValueError(f"weight must have shape ({last_dim},), got {tuple(weight.shape)}")
    if gate is not None and gate.shape != hidden_states.shape:
        raise ValueError(f"gate shape {tuple(gate.shape)} must match hidden_states shape {tuple(hidden_states.shape)}")

    gs = _require_group_size(last_dim, group_size)
    ngroups = last_dim // gs
    orig_shape = hidden_states.shape

    mul_dtype = torch.promote_types(weight.dtype, hidden_states.dtype)
    resolved_out_dtype = mul_dtype if out_dtype is None else out_dtype

    x_2d = _flatten_to_2d(hidden_states)
    n_rows = x_2d.shape[0]
    if n_rows == 0:
        out_empty = torch.empty(orig_shape, device=hidden_states.device, dtype=resolved_out_dtype)
        rstd_empty = (
            torch.empty((ngroups, 0), device=hidden_states.device, dtype=torch.float32) if return_rstd else None
        )
        return out_empty, rstd_empty

    g_2d = _flatten_to_2d(gate) if gate is not None else None
    w_1d = weight if weight.stride(0) == 1 else weight.contiguous()

    out_2d = torch.empty((n_rows, last_dim), device=hidden_states.device, dtype=resolved_out_dtype)
    rstd = torch.empty((ngroups, n_rows), device=hidden_states.device, dtype=torch.float32) if return_rstd else None

    cfgs = _resolve_norm_configs(gs)
    fwd_cfg = cfgs["fwd"]
    block_s = max(16, triton.next_power_of_2(gs))
    rows_per_cta = fwd_cfg["ROWS_PER_CTA"] if n_rows >= 1024 else 1
    grid = (triton.cdiv(n_rows, rows_per_cta), ngroups)

    cast_before_weight = hidden_states.dtype != torch.float32 and not weight_in_fp32
    cast_mul_to_weight = (mul_dtype != torch.float32) and (resolved_out_dtype == torch.float32) and not weight_in_fp32

    with torch.cuda.device(hidden_states.device):
        _gated_rms_norm_fwd_kernel[grid](
            x_2d,
            g_2d,
            w_1d,
            out_2d,
            rstd,
            x_2d.stride(0),
            g_2d.stride(0) if g_2d is not None else 0,
            out_2d.stride(0),
            n_rows,
            gs,
            float(eps),
            rows_per_cta,
            HAS_GATE=g_2d is not None,
            STORE_RSTD=return_rstd,
            CAST_BEFORE_WEIGHT=cast_before_weight,
            CAST_MUL_TO_WEIGHT=cast_mul_to_weight,
            BLOCK_S=block_s,
            num_warps=fwd_cfg["num_warps"],
            num_stages=fwd_cfg["num_stages"],
        )

    return out_2d.view(orig_shape), rstd


def _gated_rms_norm_backward_impl(
    dout: torch.Tensor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    group_size: int,
    need_dw: bool,
    weight_in_fp32: bool = False,
    emit_y_dtype: torch.dtype | None = None,
    dg_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """``(dx, dw, dgate, y_out)`` in the dtypes of ``hidden_states``, ``weight``, ``gate`` and ``emit_y_dtype``;
    ``y_out`` is ``None`` unless ``emit_y_dtype`` is set, avoiding a separate saved norm output. When ``dg_out`` is
    provided for a gated norm, ``dgate`` is written directly into that strided buffer."""
    if not hidden_states.is_cuda:
        raise ValueError("gated_rms_norm requires CUDA tensors")
    if dout.shape != hidden_states.shape:
        raise ValueError(f"dout shape {tuple(dout.shape)} must match hidden_states shape {tuple(hidden_states.shape)}")
    last_dim = hidden_states.shape[-1]
    if weight.ndim != 1 or weight.shape[0] != last_dim:
        raise ValueError(f"weight must have shape ({last_dim},), got {tuple(weight.shape)}")
    if gate is not None and gate.shape != hidden_states.shape:
        raise ValueError(f"gate shape {tuple(gate.shape)} must match hidden_states shape {tuple(hidden_states.shape)}")

    gs = _require_group_size(last_dim, group_size)
    ngroups = last_dim // gs
    orig_shape = hidden_states.shape

    x_2d = _flatten_to_2d(hidden_states)
    n_rows = x_2d.shape[0]
    if n_rows == 0:
        dx_empty = torch.empty(orig_shape, device=hidden_states.device, dtype=hidden_states.dtype)
        dw_empty = torch.zeros_like(weight) if need_dw else None
        if gate is not None:
            dg_empty = dg_out if dg_out is not None else torch.empty(orig_shape, device=gate.device, dtype=gate.dtype)
        else:
            dg_empty = None
        y_empty = (
            torch.empty(orig_shape, device=hidden_states.device, dtype=emit_y_dtype)
            if emit_y_dtype is not None
            else None
        )
        return dx_empty, dw_empty, dg_empty, y_empty

    dy_2d = _flatten_to_2d(dout)
    g_2d = _flatten_to_2d(gate) if gate is not None else None
    w_1d = weight if weight.stride(0) == 1 else weight.contiguous()
    if rstd.shape != (ngroups, n_rows) or not rstd.is_contiguous():
        rstd = rstd.reshape(ngroups, n_rows).contiguous()

    dx_2d = torch.empty((n_rows, last_dim), device=hidden_states.device, dtype=hidden_states.dtype)
    if g_2d is not None:
        if dg_out is not None:
            if dg_out.shape != orig_shape or dg_out.stride(-1) != 1:
                raise ValueError(
                    f"dg_out must match shape {tuple(orig_shape)} with unit last stride, "
                    f"got shape {tuple(dg_out.shape)} stride {dg_out.stride()}"
                )
            dg_2d = _flatten_to_2d(dg_out)
        else:
            dg_2d = torch.empty((n_rows, last_dim), device=gate.device, dtype=gate.dtype)
    else:
        dg_2d = None
    emit_y = emit_y_dtype is not None
    y_out_2d = torch.empty((n_rows, last_dim), device=hidden_states.device, dtype=emit_y_dtype) if emit_y else None

    cfgs = _resolve_norm_configs(gs)
    bwd_cfg = cfgs["bwd"]
    red_cfg = cfgs["reduce_dw"]
    block_s = max(16, triton.next_power_of_2(gs))

    sm_count = _get_sm_count(hidden_states.device)
    target_row_blocks = max(1, math.ceil(sm_count * bwd_cfg["BLOCKS_PER_SM"] / ngroups))
    n_row_blocks = min(n_rows, target_row_blocks)

    dw_partial = torch.empty((n_row_blocks, last_dim), device=weight.device, dtype=torch.float32) if need_dw else None

    # The block norm's product and its gradients are fp32 throughout, rounded only where they leave the kernel.
    raw_mul_dtype = torch.promote_types(weight.dtype, hidden_states.dtype)
    mul_dtype = torch.float32 if weight_in_fp32 else raw_mul_dtype
    cast_before_weight = hidden_states.dtype != torch.float32 and not weight_in_fp32
    cast_m_to_input = hidden_states.dtype != torch.float32 and not weight_in_fp32
    cast_dw_prod = mul_dtype != torch.float32
    cast_dy_to_mul = (mul_dtype != torch.float32) and (dout.dtype == torch.float32)
    cast_mul_to_weight = (
        emit_y and (raw_mul_dtype != torch.float32) and (emit_y_dtype == torch.float32) and not weight_in_fp32
    )

    grid_bwd = (n_row_blocks, ngroups)
    with torch.cuda.device(hidden_states.device):
        _gated_rms_norm_bwd_kernel[grid_bwd](
            dy_2d,
            x_2d,
            g_2d,
            w_1d,
            rstd,
            dx_2d,
            dg_2d,
            dw_partial,
            y_out_2d if emit_y else dx_2d,
            dy_2d.stride(0),
            x_2d.stride(0),
            g_2d.stride(0) if g_2d is not None else 0,
            dx_2d.stride(0),
            dg_2d.stride(0) if dg_2d is not None else 0,
            dw_partial.stride(0) if dw_partial is not None else 0,
            y_out_2d.stride(0) if emit_y else 0,
            n_rows,
            n_row_blocks,
            gs,
            HAS_GATE=g_2d is not None,
            COMPUTE_DW=need_dw,
            CAST_BEFORE_WEIGHT=cast_before_weight,
            CAST_M_TO_INPUT=cast_m_to_input,
            CAST_DW_PROD=cast_dw_prod,
            CAST_DY_TO_MUL=cast_dy_to_mul,
            BLOCK_S=block_s,
            EMIT_Y=emit_y,
            CAST_MUL_TO_WEIGHT=cast_mul_to_weight,
            num_warps=bwd_cfg["num_warps"],
            num_stages=bwd_cfg["num_stages"],
        )

        if need_dw:
            dw = torch.empty((last_dim,), device=weight.device, dtype=weight.dtype)
            grid_red = (triton.cdiv(last_dim, red_cfg["BLOCK_N"]),)
            _reduce_dw_kernel[grid_red](
                dw_partial,
                dw,
                dw_partial.stride(0),
                n_row_blocks,
                last_dim,
                BLOCK_N=red_cfg["BLOCK_N"],
                BLOCK_R=red_cfg["BLOCK_R"],
                num_warps=red_cfg["num_warps"],
                num_stages=red_cfg["num_stages"],
            )
        else:
            dw = None

    dg_res = (
        dg_out
        if (dg_2d is not None and dg_out is not None)
        else (dg_2d.view(orig_shape) if dg_2d is not None else None)
    )
    return (
        dx_2d.view(orig_shape),
        dw,
        dg_res,
        (y_out_2d.view(orig_shape) if y_out_2d is not None else None),
    )


def gated_rms_norm_forward_with_rstd(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    group_size: int,
    eps: float,
    out_dtype: torch.dtype | None = None,
    return_rstd: bool = True,
    weight_in_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the gated RMSNorm forward directly, optionally returning ``rstd`` for a fused caller's backward."""
    return _gated_rms_norm_forward(
        hidden_states,
        weight,
        gate,
        group_size=group_size,
        eps=eps,
        out_dtype=out_dtype,
        return_rstd=return_rstd,
        weight_in_fp32=weight_in_fp32,
    )


def gated_rms_norm_backward_into(
    dout: torch.Tensor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    group_size: int,
    need_dw: bool,
    weight_in_fp32: bool = False,
    emit_y_dtype: torch.dtype | None = None,
    dg_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Run the gated RMSNorm backward, optionally writing ``dgate`` directly into ``dg_out`` and re-emitting ``y``."""
    return _gated_rms_norm_backward_impl(
        dout,
        hidden_states,
        weight,
        rstd,
        gate,
        group_size=group_size,
        need_dw=need_dw,
        weight_in_fp32=weight_in_fp32,
        emit_y_dtype=emit_y_dtype,
        dg_out=dg_out,
    )


def _gated_rms_norm_backward(
    dout: torch.Tensor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    gate: torch.Tensor | None,
    *,
    group_size: int,
    need_dw: bool,
    weight_in_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """``(dx, dw, dgate)`` in the dtypes of ``hidden_states``, ``weight`` and ``gate``; ``dw`` is ``None`` unless
    ``need_dw``, ``dgate`` without a gate. Deterministic: no float atomics."""
    dx, dw, dg, _ = _gated_rms_norm_backward_impl(
        dout,
        hidden_states,
        weight,
        rstd,
        gate,
        group_size=group_size,
        need_dw=need_dw,
        weight_in_fp32=weight_in_fp32,
        emit_y_dtype=None,
    )
    return dx, dw, dg


class _GatedRMSNorm(torch.autograd.Function):
    """The gated norm as one autograd node, run with autocast off; the forward saves ``rstd`` for the backward."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        group_size: int,
        eps: float,
        out_dtype: torch.dtype | None,
        weight_in_fp32: bool,
    ) -> torch.Tensor:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            out, rstd = _gated_rms_norm_forward(
                hidden_states,
                weight,
                gate,
                group_size=group_size,
                eps=eps,
                out_dtype=out_dtype,
                return_rstd=True,
                weight_in_fp32=weight_in_fp32,
            )
        ctx.save_for_backward(hidden_states, weight, gate, rstd)
        ctx.group_size = group_size
        ctx.weight_in_fp32 = weight_in_fp32
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        hidden_states, weight, gate, rstd = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_dg = (gate is not None) and bool(ctx.needs_input_grad[2])
        if not (need_dx or need_dw or need_dg):
            return None, None, None, None, None, None, None

        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            dx, dw, dgate = _gated_rms_norm_backward(
                dout,
                hidden_states,
                weight,
                rstd,
                gate,
                group_size=ctx.group_size,
                need_dw=need_dw,
                weight_in_fp32=ctx.weight_in_fp32,
            )

        return (
            dx if need_dx else None,
            dw if need_dw else None,
            dgate if need_dg else None,
            None,
            None,
            None,
            None,
        )


def gated_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None = None,
    *,
    group_size: int,
    eps: float,
    out_dtype: torch.dtype | None = None,
    weight_in_fp32: bool = False,
) -> torch.Tensor:
    """``NemotronHRMSNormGated`` on CUDA, differentiable, autocast off: per ``group_size`` channels,
    ``weight * (h * rsqrt(mean(h^2) + eps))`` with ``h = hidden_states * silu(gate)`` in fp32 (``hidden_states``
    without a gate), rounded to ``hidden_states``' dtype before the weight as the eager norm rounds. Returns
    ``out_dtype``, ``promote_types(weight, hidden_states)`` when ``None``; a narrower ``out_dtype`` folds the caller's
    cast into the store. ``weight_in_fp32``: the weight multiplies the fp32 value and only the product is rounded, as
    ``NemotronHRMSNorm`` computes. With no gradient to compute it builds no autograd node and stores no ``rstd``.
    """
    need_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (hidden_states, weight, gate)
    )
    if not need_grad:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            out, _ = _gated_rms_norm_forward(
                hidden_states,
                weight,
                gate,
                group_size=group_size,
                eps=eps,
                out_dtype=out_dtype,
                return_rstd=False,
                weight_in_fp32=weight_in_fp32,
            )
        return out
    return _GatedRMSNorm.apply(hidden_states, weight, gate, group_size, eps, out_dtype, weight_in_fp32)


class _GatedRMSNormLinear(torch.autograd.Function):
    """Fuses gated/block RMSNorm with a biasless linear (+ optional residual addmm) without saving the norm output;
    backward re-emits the exact norm output inside ``_gated_rms_norm_bwd_kernel`` in the same HBM pass."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        norm_weight: torch.Tensor,
        linear_weight: torch.Tensor,
        gate: torch.Tensor | None,
        residual: torch.Tensor | None,
        group_size: int,
        eps: float,
        out_dtype: torch.dtype | None,
        weight_in_fp32: bool,
        fp8_mode: BlockwiseFP8Mode = "off",
    ) -> torch.Tensor:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            y_norm, rstd = _gated_rms_norm_forward(
                hidden_states,
                norm_weight,
                gate,
                group_size=group_size,
                eps=eps,
                out_dtype=out_dtype,
                return_rstd=True,
                weight_in_fp32=weight_in_fp32,
            )
        compute_dtype = y_norm.dtype
        y_2d = y_norm.reshape(-1, y_norm.shape[-1])
        w = linear_weight if linear_weight.dtype == compute_dtype else linear_weight.to(compute_dtype)
        out_shape = (*hidden_states.shape[:-1], linear_weight.shape[0])
        use_fp8 = (
            fp8_mode != "off"
            and compute_dtype == torch.bfloat16
            and linear_weight.dtype == torch.bfloat16
            and resolve_effective_fp8_mode(hidden_states.device, fp8_mode, owner="gated_rms_norm") != 0
        )
        use_tg = (
            not use_fp8
            and nemotron_tunable_gemm_enabled()
            and compute_dtype == torch.bfloat16
            and hidden_states.is_cuda
        )
        if use_fp8:
            out_2d = fp8_mm_fwd(y_2d, w, mode=fp8_mode)
            if residual is not None:
                res_2d = residual.reshape(-1, out_shape[-1])
                if res_2d.dtype != compute_dtype:
                    res_2d = res_2d.to(compute_dtype)
                out_2d.add_(res_2d)
            out = out_2d.view(out_shape)
        elif use_tg:
            if residual is not None:
                res_2d = residual.reshape(-1, out_shape[-1])
                fresh_c = res_2d.dtype != compute_dtype
                if fresh_c:
                    res_2d = res_2d.to(compute_dtype)
                out = tuned_addmm_bf16(y_2d, w, res_2d, in_place_c=fresh_c).view(out_shape)
            else:
                out = tuned_mm_bf16(y_2d, w).view(out_shape)
        elif residual is not None:
            res_2d = residual.reshape(-1, out_shape[-1])
            if res_2d.dtype != compute_dtype:
                res_2d = res_2d.to(compute_dtype)
            out = torch.addmm(res_2d, y_2d, w.t()).view(out_shape)
        else:
            out = F.linear(y_2d, w).view(out_shape)
        del y_norm, y_2d

        ctx.save_for_backward(hidden_states, norm_weight, linear_weight, gate, rstd)
        ctx.group_size = group_size
        ctx.weight_in_fp32 = weight_in_fp32
        ctx.compute_dtype = compute_dtype
        ctx.fp8_mode = fp8_mode if use_fp8 else "off"
        ctx.use_tunable_gemm = use_tg
        ctx.has_residual = residual is not None
        ctx.res_dtype = residual.dtype if residual is not None else compute_dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        hidden_states, norm_weight, linear_weight, gate, rstd = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw_norm = bool(ctx.needs_input_grad[1])
        need_dw_lin = bool(ctx.needs_input_grad[2])
        need_dg = (gate is not None) and bool(ctx.needs_input_grad[3])
        need_dres = ctx.has_residual and bool(ctx.needs_input_grad[4])

        compute_dtype = ctx.compute_dtype
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != compute_dtype:
            dy_2d = dy_2d.to(compute_dtype)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        w = linear_weight if linear_weight.dtype == compute_dtype else linear_weight.to(compute_dtype)
        fp8_mode = ctx.fp8_mode
        use_fp8 = fp8_mode != "off"
        use_tg = ctx.use_tunable_gemm
        need_norm_bwd = need_dx or need_dw_norm or need_dg or need_dw_lin
        dx = dw_norm = dgate = dw_lin = None
        if need_norm_bwd:
            if use_fp8:
                d_ynorm_2d = fp8_mm_dgrad(dy_2d, w, mode=fp8_mode)
            elif use_tg:
                d_ynorm_2d = tuned_dgrad_2d(dy_2d, w)
            else:
                d_ynorm_2d = torch.mm(dy_2d, w)
            d_ynorm = d_ynorm_2d.view(hidden_states.shape)
            with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                dx_k, dw_norm_k, dgate_k, y_rec = _gated_rms_norm_backward_impl(
                    d_ynorm,
                    hidden_states,
                    norm_weight,
                    rstd,
                    gate,
                    group_size=ctx.group_size,
                    need_dw=need_dw_norm,
                    weight_in_fp32=ctx.weight_in_fp32,
                    emit_y_dtype=compute_dtype if need_dw_lin else None,
                )
            del d_ynorm
            dx = dx_k if need_dx else None
            dw_norm = dw_norm_k if need_dw_norm else None
            dgate = dgate_k if need_dg else None
            if need_dw_lin:
                y_rec_2d = y_rec.reshape(-1, y_rec.shape[-1])
                if use_fp8:
                    dw_lin = fp8_mm_wgrad(dy_2d, y_rec_2d, mode=fp8_mode)
                elif use_tg:
                    dw_lin = tuned_wgrad_2d(dy_2d, y_rec_2d)
                else:
                    dw_lin = torch.mm(dy_2d.t(), y_rec_2d)
                if dw_lin.dtype != linear_weight.dtype:
                    dw_lin = dw_lin.to(linear_weight.dtype)
                del y_rec

        dres = None
        if need_dres:
            dres = grad_out if grad_out.dtype == ctx.res_dtype else grad_out.to(ctx.res_dtype)

        return dx, dw_norm, dw_lin, dgate, dres, None, None, None, None, None


def gated_rms_norm_linear(
    hidden_states: torch.Tensor,
    norm_weight: torch.Tensor,
    linear_weight: torch.Tensor,
    gate: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    *,
    group_size: int,
    eps: float,
    out_dtype: torch.dtype | None = None,
    weight_in_fp32: bool = False,
    fp8_mode: BlockwiseFP8Mode = "off",
) -> torch.Tensor:
    """Differentiable ``residual + F.linear(gated_rms_norm(hidden_states, norm_weight, gate), linear_weight)`` that
    never retains the norm output in HBM (re-emitted inside the norm backward kernel with zero extra reads)."""
    need_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (hidden_states, norm_weight, linear_weight, gate, residual)
    )
    if not need_grad:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            y_norm, _ = _gated_rms_norm_forward(
                hidden_states,
                norm_weight,
                gate,
                group_size=group_size,
                eps=eps,
                out_dtype=out_dtype,
                return_rstd=False,
                weight_in_fp32=weight_in_fp32,
            )
        y_2d = y_norm.reshape(-1, y_norm.shape[-1])
        w = linear_weight if linear_weight.dtype == y_2d.dtype else linear_weight.to(y_2d.dtype)
        out_shape = (*hidden_states.shape[:-1], linear_weight.shape[0])
        use_fp8 = (
            fp8_mode != "off"
            and y_2d.dtype == torch.bfloat16
            and linear_weight.dtype == torch.bfloat16
            and resolve_effective_fp8_mode(hidden_states.device, fp8_mode, owner="gated_rms_norm") != 0
        )
        if use_fp8:
            out_2d = fp8_mm_fwd(y_2d, w, mode=fp8_mode)
            if residual is not None:
                res_2d = residual.reshape(-1, out_shape[-1])
                if res_2d.dtype != y_2d.dtype:
                    res_2d = res_2d.to(y_2d.dtype)
                out_2d.add_(res_2d)
            return out_2d.view(out_shape)
        if nemotron_tunable_gemm_enabled() and y_2d.dtype == torch.bfloat16 and hidden_states.is_cuda:
            if residual is not None:
                res_2d = residual.reshape(-1, out_shape[-1])
                fresh_c = res_2d.dtype != y_2d.dtype
                if fresh_c:
                    res_2d = res_2d.to(y_2d.dtype)
                return tuned_addmm_bf16(y_2d, w, res_2d, in_place_c=fresh_c).view(out_shape)
            return tuned_mm_bf16(y_2d, w).view(out_shape)
        if residual is not None:
            res_2d = residual.reshape(-1, out_shape[-1])
            if res_2d.dtype != y_2d.dtype:
                res_2d = res_2d.to(y_2d.dtype)
            return torch.addmm(res_2d, y_2d, w.t()).view(out_shape)
        return F.linear(y_2d, w).view(out_shape)
    return _GatedRMSNormLinear.apply(
        hidden_states, norm_weight, linear_weight, gate, residual, group_size, eps, out_dtype, weight_in_fp32, fp8_mode
    )


def warm_gated_rms_norm(
    device: torch.device | str,
    *,
    hidden_size: int,
    group_size: int,
    projection_size: int,
    input_dtypes: tuple[torch.dtype, ...],
    gate_dtypes: tuple[torch.dtype, ...],
    weight_dtypes: tuple[torch.dtype, ...],
    out_dtypes: tuple[torch.dtype | None, ...],
    weight_in_fp32: bool = False,
    include_emit_y: bool = False,
) -> None:
    """Compile the gated norm's kernels for these dtypes, so no step compiles one: every input, weight and output dtype
    (``None`` resolves to the promoted dtype) with every gate dtype, the gate a split view of a projection
    ``projection_size`` wide as the mixer passes it, the forward with and without ``rstd`` and the backward with and
    without ``dw``. Row counts are unspecialized, so 16 rows cover every length. The ungated path (``gate=None``) is
    not warmed."""
    dev = torch.device(device)
    length = 16

    with torch.no_grad():
        for x_dtype in input_dtypes:
            x = torch.zeros((1, length, hidden_size), device=dev, dtype=x_dtype)
            for w_dtype in weight_dtypes:
                w = torch.ones((hidden_size,), device=dev, dtype=w_dtype)
                mul_dtype = torch.promote_types(w_dtype, x_dtype)
                seen_out_dtypes: set[torch.dtype] = set()
                for od in out_dtypes:
                    eff_od = mul_dtype if od is None else od
                    if eff_od in seen_out_dtypes:
                        continue
                    seen_out_dtypes.add(eff_od)
                    dout = torch.zeros((1, length, hidden_size), device=dev, dtype=eff_od)

                    for g_dtype in gate_dtypes:
                        proj = torch.zeros((1, length, projection_size), device=dev, dtype=g_dtype)
                        gate = proj[:, :, :hidden_size]
                        # The forward without and with rstd, then the backward with and without dw.
                        _gated_rms_norm_forward(
                            x,
                            w,
                            gate,
                            group_size=group_size,
                            eps=1e-5,
                            out_dtype=eff_od,
                            return_rstd=False,
                            weight_in_fp32=weight_in_fp32,
                        )
                        _, rstd = _gated_rms_norm_forward(
                            x,
                            w,
                            gate,
                            group_size=group_size,
                            eps=1e-5,
                            out_dtype=eff_od,
                            return_rstd=True,
                            weight_in_fp32=weight_in_fp32,
                        )
                        _gated_rms_norm_backward(
                            dout, x, w, rstd, gate, group_size=group_size, need_dw=True, weight_in_fp32=weight_in_fp32
                        )
                        _gated_rms_norm_backward(
                            dout, x, w, rstd, gate, group_size=group_size, need_dw=False, weight_in_fp32=weight_in_fp32
                        )
                        if include_emit_y:
                            for need_dw in (True, False):
                                _gated_rms_norm_backward_impl(
                                    dout,
                                    x,
                                    w,
                                    rstd,
                                    gate,
                                    group_size=group_size,
                                    need_dw=need_dw,
                                    weight_in_fp32=weight_in_fp32,
                                    emit_y_dtype=eff_od,
                                )

    torch.cuda.synchronize(dev)


def warm_rms_norm(
    device: torch.device | str,
    *,
    hidden_size: int,
    input_dtypes: tuple[torch.dtype, ...],
    weight_dtypes: tuple[torch.dtype, ...],
    include_emit_y: bool = False,
) -> None:
    """Compile the block norm's kernels (no gate, one group, the weight in fp32, the output in the input's dtype) for
    these dtypes, so no step compiles one: the forward with and without ``rstd`` and the backward with and without
    ``dw``. Row counts are unspecialized, so 16 rows cover every length."""
    dev = torch.device(device)
    length = 16
    with torch.no_grad():
        for x_dtype in input_dtypes:
            x = torch.zeros((1, length, hidden_size), device=dev, dtype=x_dtype)
            dout = torch.zeros((1, length, hidden_size), device=dev, dtype=x_dtype)
            for w_dtype in weight_dtypes:
                w = torch.ones((hidden_size,), device=dev, dtype=w_dtype)
                options = {"group_size": hidden_size, "eps": 1e-5, "out_dtype": x_dtype, "weight_in_fp32": True}
                _gated_rms_norm_forward(x, w, None, return_rstd=False, **options)
                _, rstd = _gated_rms_norm_forward(x, w, None, return_rstd=True, **options)
                for need_dw in (True, False):
                    _gated_rms_norm_backward(
                        dout, x, w, rstd, None, group_size=hidden_size, need_dw=need_dw, weight_in_fp32=True
                    )
                    if include_emit_y:
                        _gated_rms_norm_backward_impl(
                            dout,
                            x,
                            w,
                            rstd,
                            None,
                            group_size=hidden_size,
                            need_dw=need_dw,
                            weight_in_fp32=True,
                            emit_y_dtype=x_dtype,
                        )
    torch.cuda.synchronize(dev)


def get_gated_rms_norm_triton_kernels() -> dict[str, Any]:
    """Return gated/block RMSNorm Triton JIT kernels and config resolver for offline precompilation."""
    return {
        "fwd": _gated_rms_norm_fwd_kernel,
        "bwd": _gated_rms_norm_bwd_kernel,
        "reduce_dw": _reduce_dw_kernel,
        "resolve_configs": _resolve_norm_configs,
    }
