"""Fused Triton kernels for Qwen3 dense decoder layers: residual-add RMSNorm, packed-QKV QK-RMSNorm+RoPE, and
column-tiled packed SwiGLU with register-level activation recomputation for backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_sm_count_cache: dict[int, int] = {}
_cc_major_cache: dict[int, int] = {}


def _sm_count(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    count = _sm_count_cache.get(index)
    if count is None:
        props = torch.cuda.get_device_properties(index)
        count = props.multi_processor_count
        _sm_count_cache[index] = count
        _cc_major_cache[index] = props.major
    return count


def _cc_major(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    major = _cc_major_cache.get(index)
    if major is None:
        _sm_count(device)
        major = _cc_major_cache[index]
    return major


def resolve_swiglu_launch_config_for_sm(ffn_size: int, sm: int) -> tuple[int, int]:
    """Column-tile on Blackwell wide rows (1024-wide, 4 warps); full-row up to 16384 on Ada/Hopper."""
    next_p2 = triton.next_power_of_2(ffn_size)
    if (sm // 10) >= 10 and next_p2 >= 16384:
        return 1024, 4
    block_m = min(16384, next_p2)
    if block_m >= 4096:
        num_warps = 16
    elif block_m >= 2048:
        num_warps = 8
    else:
        num_warps = 4
    return block_m, num_warps


def _swiglu_launch_config(ffn_size: int, device: torch.device) -> tuple[int, int]:
    return resolve_swiglu_launch_config_for_sm(ffn_size, _cc_major(device) * 10)


def resolve_rmsnorm_launch_config(n_cols: int) -> tuple[int, int]:
    """``(block_size, num_warps)`` for RMSNorm forward/backward kernels over width ``n_cols``."""
    block_size = triton.next_power_of_2(n_cols)
    if block_size <= 1024:
        num_warps = 4
    elif block_size <= 4096:
        num_warps = 8
    else:
        num_warps = 16
    return block_size, num_warps


def _rmsnorm_launch_config(n_cols: int) -> tuple[int, int]:
    return resolve_rmsnorm_launch_config(n_cols)


def rmsnorm_bwd_num_programs(n_rows: int, device: torch.device) -> int:
    """Persistent program count for RMSNorm backward: 1 block/SM keeps partial buffers tiny in L2 and beats Liger at
    both small and large T."""
    return min(n_rows, _sm_count(device))


def qk_rope_bwd_num_programs(n_rows: int, device: torch.device) -> int:
    """Persistent program count for QK-norm+RoPE backward: 4 blocks/SM raises 4-warp occupancy while partial buffers
    stay tiny (~512 KB for D=128)."""
    return min(n_rows, _sm_count(device) * 4)


@triton.jit
def _fused_add_rmsnorm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    res_out_ptr,
    y_ptr,
    rstd_ptr,
    n_cols,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    off = row * n_cols + cols

    x = tl.load(x_ptr + off, mask=mask, other=0.0)
    if HAS_RESIDUAL:
        res = tl.load(res_ptr + off, mask=mask, other=0.0)
        x = x + res
        tl.store(res_out_ptr + off, x, mask=mask)

    x_f32 = x.to(tl.float32)
    mean_sq = tl.sum(x_f32 * x_f32, axis=0) / n_cols
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    x_hat = (x_f32 * rstd).to(x.dtype)
    tl.store(y_ptr + off, x_hat * w, mask=mask)


@triton.jit
def _fused_add_rmsnorm_bwd_kernel(
    dy_ptr,
    d_res_ptr,
    x_ptr,
    rstd_ptr,
    w_ptr,
    dx_ptr,
    dw_partial_ptr,
    normed_out_ptr,
    n_rows,
    n_cols,
    num_progs,
    HAS_D_RES: tl.constexpr,
    WRITE_NORMED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per_prog = tl.cdiv(n_rows, num_progs)
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, n_rows)

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    inv_n_cols = 1.0 / n_cols

    for row in range(row_start, row_end):
        off = row.to(tl.int64) * n_cols + cols
        dy = tl.load(dy_ptr + off, mask=mask, other=0.0)
        x = tl.load(x_ptr + off, mask=mask, other=0.0)
        rstd = tl.load(rstd_ptr + row)

        x_f32 = x.to(tl.float32)
        x_hat = (x_f32 * rstd).to(x.dtype)
        if WRITE_NORMED:
            tl.store(normed_out_ptr + off, x_hat * w, mask=mask)

        dw_acc += dy.to(tl.float32) * x_hat.to(tl.float32)
        m = (dy * w).to(tl.float32)
        dot = tl.sum(m * x_f32, axis=0)
        dx_f32 = rstd * (m - (rstd * rstd * inv_n_cols) * dot * x_f32)
        if HAS_D_RES:
            d_res = tl.load(d_res_ptr + off, mask=mask, other=0.0)
            dx = (dx_f32 + d_res.to(tl.float32)).to(x.dtype)
        else:
            dx = dx_f32.to(x.dtype)
        tl.store(dx_ptr + off, dx, mask=mask)

    tl.store(dw_partial_ptr + pid.to(tl.int64) * n_cols + cols, dw_acc, mask=mask)


@triton.jit
def _reduce_dw_2d_kernel(
    partial_ptr,
    out_ptr,
    num_progs,
    n_cols,
    ROW_TILE: tl.constexpr,
    COL_TILE: tl.constexpr,
):
    col_block = tl.program_id(0)
    cols = col_block * COL_TILE + tl.arange(0, COL_TILE)
    col_mask = cols < n_cols
    acc = tl.zeros((COL_TILE,), dtype=tl.float32)
    row_offs = tl.arange(0, ROW_TILE)

    for r0 in range(0, num_progs, ROW_TILE):
        rows = r0 + row_offs
        mask = (rows[:, None] < num_progs) & col_mask[None, :]
        tile = tl.load(partial_ptr + rows[:, None].to(tl.int64) * n_cols + cols[None, :], mask=mask, other=0.0)
        acc += tl.sum(tile, axis=0)

    tl.store(out_ptr + cols, acc.to(out_ptr.dtype.element_ty), mask=col_mask)


def fused_rmsnorm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out_y: torch.Tensor | None = None,
    out_rstd: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Llama-cast RMSNorm forward over the last dimension of a contiguous 2D ``[T, H]`` tensor."""
    n_rows, n_cols = x.shape
    y = out_y if out_y is not None else torch.empty_like(x)
    rstd = out_rstd if out_rstd is not None else torch.empty(n_rows, dtype=torch.float32, device=x.device)
    block_size, num_warps = _rmsnorm_launch_config(n_cols)
    _fused_add_rmsnorm_fwd_kernel[(n_rows,)](
        x,
        x,
        weight,
        x,
        y,
        rstd,
        n_cols,
        float(eps),
        HAS_RESIDUAL=False,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y, rstd


def fused_add_rmsnorm_fwd(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out_res: torch.Tensor | None = None,
    out_y: torch.Tensor | None = None,
    out_rstd: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``res = x + residual; y = rmsnorm(res, weight, eps)`` over contiguous ``[T, H]`` tensors."""
    n_rows, n_cols = x.shape
    res_out = out_res if out_res is not None else torch.empty_like(x)
    y = out_y if out_y is not None else torch.empty_like(x)
    rstd = out_rstd if out_rstd is not None else torch.empty(n_rows, dtype=torch.float32, device=x.device)
    block_size, num_warps = _rmsnorm_launch_config(n_cols)
    _fused_add_rmsnorm_fwd_kernel[(n_rows,)](
        x,
        residual,
        weight,
        res_out,
        y,
        rstd,
        n_cols,
        float(eps),
        HAS_RESIDUAL=True,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return res_out, y, rstd


def fused_rmsnorm_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    *,
    d_res: torch.Tensor | None = None,
    out_dx: torch.Tensor | None = None,
    out_dw: torch.Tensor | None = None,
    dw_partial: torch.Tensor | None = None,
    out_normed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm backward with optional fused residual-gradient add (``dx = dx_norm + d_res``) and optional bit-exact
    ``out_normed`` recomputation in the same register pass."""
    n_rows, n_cols = x.shape
    num_progs = rmsnorm_bwd_num_programs(n_rows, x.device)
    dx = out_dx if out_dx is not None else torch.empty_like(x)
    dw = out_dw if out_dw is not None else torch.empty_like(weight)
    partial = (
        dw_partial[:num_progs]
        if dw_partial is not None
        else torch.empty((num_progs, n_cols), dtype=torch.float32, device=x.device)
    )
    block_size, num_warps = _rmsnorm_launch_config(n_cols)
    has_d_res = d_res is not None
    write_normed = out_normed is not None
    _fused_add_rmsnorm_bwd_kernel[(num_progs,)](
        dy,
        d_res if has_d_res else dy,
        x,
        rstd,
        weight,
        dx,
        partial,
        out_normed if write_normed else dy,
        n_rows,
        n_cols,
        num_progs,
        HAS_D_RES=has_d_res,
        WRITE_NORMED=write_normed,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    _reduce_dw_2d_kernel[(triton.cdiv(n_cols, 64),)](
        partial,
        dw,
        num_progs,
        n_cols,
        ROW_TILE=16,
        COL_TILE=64,
        num_warps=4,
    )
    return dx, dw


@triton.jit
def _fused_qkv_qk_norm_rope_fwd_kernel(
    qkv_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    q_rot_ptr,
    k_rot_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    seq_len,
    qkv_stride,
    cos_stride,
    sin_stride,
    eps,
    HAS_BATCH_CS: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    PAD_HALF_D: tl.constexpr,
    Q_HEAD_BLOCK: tl.constexpr,
    K_HEAD_BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    b_idx = t // seq_len
    s_idx = t % seq_len
    cs_row = b_idx * seq_len + s_idx if HAS_BATCH_CS else s_idx

    d_offs = tl.arange(0, PAD_HALF_D)
    d_mask = d_offs < HALF_D

    c = tl.load(cos_ptr + cs_row * cos_stride + d_offs, mask=d_mask, other=0.0)
    s = tl.load(sin_ptr + cs_row * sin_stride + d_offs, mask=d_mask, other=0.0)
    wq1 = tl.load(wq_ptr + d_offs, mask=d_mask, other=0.0)
    wq2 = tl.load(wq_ptr + HALF_D + d_offs, mask=d_mask, other=0.0)
    wk1 = tl.load(wk_ptr + d_offs, mask=d_mask, other=0.0)
    wk2 = tl.load(wk_ptr + HALF_D + d_offs, mask=d_mask, other=0.0)

    qkv_row = qkv_ptr + t * qkv_stride
    inv_d = 1.0 / HEAD_DIM

    for h0 in range(0, HQ, Q_HEAD_BLOCK):
        h_offs = h0 + tl.arange(0, Q_HEAD_BLOCK)
        h_mask = h_offs < HQ
        m2 = h_mask[:, None] & d_mask[None, :]
        in_base = qkv_row + h_offs[:, None].to(tl.int64) * HEAD_DIM
        q1 = tl.load(in_base + d_offs[None, :], mask=m2, other=0.0)
        q2 = tl.load(in_base + HALF_D + d_offs[None, :], mask=m2, other=0.0)

        q1_f = q1.to(tl.float32)
        q2_f = q2.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(q1_f * q1_f + q2_f * q2_f, axis=1) * inv_d + eps)
        tl.store(q_rstd_ptr + t * HQ + h_offs, rstd, mask=h_mask)

        qn1 = (q1_f * rstd[:, None]).to(q1.dtype) * wq1[None, :]
        qn2 = (q2_f * rstd[:, None]).to(q2.dtype) * wq2[None, :]
        qr1 = qn1 * c[None, :] - qn2 * s[None, :]
        qr2 = qn2 * c[None, :] + qn1 * s[None, :]

        out_base = q_rot_ptr + (t * HQ + h_offs[:, None].to(tl.int64)) * HEAD_DIM
        tl.store(out_base + d_offs[None, :], qr1, mask=m2)
        tl.store(out_base + HALF_D + d_offs[None, :], qr2, mask=m2)

    k_col_base = qkv_row + HQ * HEAD_DIM
    for h0 in range(0, HKV, K_HEAD_BLOCK):
        h_offs = h0 + tl.arange(0, K_HEAD_BLOCK)
        h_mask = h_offs < HKV
        m2 = h_mask[:, None] & d_mask[None, :]
        in_base = k_col_base + h_offs[:, None].to(tl.int64) * HEAD_DIM
        k1 = tl.load(in_base + d_offs[None, :], mask=m2, other=0.0)
        k2 = tl.load(in_base + HALF_D + d_offs[None, :], mask=m2, other=0.0)

        k1_f = k1.to(tl.float32)
        k2_f = k2.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(k1_f * k1_f + k2_f * k2_f, axis=1) * inv_d + eps)
        tl.store(k_rstd_ptr + t * HKV + h_offs, rstd, mask=h_mask)

        kn1 = (k1_f * rstd[:, None]).to(k1.dtype) * wk1[None, :]
        kn2 = (k2_f * rstd[:, None]).to(k2.dtype) * wk2[None, :]
        kr1 = kn1 * c[None, :] - kn2 * s[None, :]
        kr2 = kn2 * c[None, :] + kn1 * s[None, :]

        out_base = k_rot_ptr + (t * HKV + h_offs[:, None].to(tl.int64)) * HEAD_DIM
        tl.store(out_base + d_offs[None, :], kr1, mask=m2)
        tl.store(out_base + HALF_D + d_offs[None, :], kr2, mask=m2)


@triton.jit
def _fused_qkv_qk_norm_rope_bwd_kernel(
    dq_rot_ptr,
    dk_rot_ptr,
    dv_ptr,
    qkv_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    d_qkv_ptr,
    dw_qk_partial_ptr,
    n_tokens,
    seq_len,
    num_progs,
    qkv_stride,
    cos_stride,
    sin_stride,
    dq_stride_b,
    dq_stride_s,
    dq_stride_h,
    dk_stride_b,
    dk_stride_s,
    dk_stride_h,
    dv_stride_b,
    dv_stride_s,
    dv_stride_h,
    HAS_BATCH_CS: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    PAD_HALF_D: tl.constexpr,
    Q_HEAD_BLOCK: tl.constexpr,
    K_HEAD_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    toks_per_prog = tl.cdiv(n_tokens, num_progs)
    t_start = pid * toks_per_prog
    t_end = tl.minimum(t_start + toks_per_prog, n_tokens)

    d_offs = tl.arange(0, PAD_HALF_D)
    d_mask = d_offs < HALF_D
    wq1 = tl.load(wq_ptr + d_offs, mask=d_mask, other=0.0)
    wq2 = tl.load(wq_ptr + HALF_D + d_offs, mask=d_mask, other=0.0)
    wk1 = tl.load(wk_ptr + d_offs, mask=d_mask, other=0.0)
    wk2 = tl.load(wk_ptr + HALF_D + d_offs, mask=d_mask, other=0.0)

    dwq1_acc = tl.zeros((PAD_HALF_D,), dtype=tl.float32)
    dwq2_acc = tl.zeros((PAD_HALF_D,), dtype=tl.float32)
    dwk1_acc = tl.zeros((PAD_HALF_D,), dtype=tl.float32)
    dwk2_acc = tl.zeros((PAD_HALF_D,), dtype=tl.float32)
    inv_d = 1.0 / HEAD_DIM

    for t_i32 in range(t_start, t_end):
        t = t_i32.to(tl.int64)
        b_idx = t // seq_len
        s_idx = t % seq_len
        cs_row = b_idx * seq_len + s_idx if HAS_BATCH_CS else s_idx

        c = tl.load(cos_ptr + cs_row * cos_stride + d_offs, mask=d_mask, other=0.0)
        s = tl.load(sin_ptr + cs_row * sin_stride + d_offs, mask=d_mask, other=0.0)

        qkv_row = qkv_ptr + t * qkv_stride
        dqkv_row = d_qkv_ptr + t * qkv_stride
        dq_tok_base = dq_rot_ptr + b_idx * dq_stride_b + s_idx * dq_stride_s

        for h0 in range(0, HQ, Q_HEAD_BLOCK):
            h_offs = h0 + tl.arange(0, Q_HEAD_BLOCK)
            h_mask = h_offs < HQ
            m2 = h_mask[:, None] & d_mask[None, :]
            h_i64 = h_offs[:, None].to(tl.int64)

            dq_in = dq_tok_base + h_i64 * dq_stride_h
            dqr1 = tl.load(dq_in + d_offs[None, :], mask=m2, other=0.0)
            dqr2 = tl.load(dq_in + HALF_D + d_offs[None, :], mask=m2, other=0.0)

            dqn1 = dqr1 * c[None, :] + dqr2 * s[None, :]
            dqn2 = dqr2 * c[None, :] - dqr1 * s[None, :]

            q_in = qkv_row + h_i64 * HEAD_DIM
            q1 = tl.load(q_in + d_offs[None, :], mask=m2, other=0.0)
            q2 = tl.load(q_in + HALF_D + d_offs[None, :], mask=m2, other=0.0)
            rstd = tl.load(q_rstd_ptr + t * HQ + h_offs, mask=h_mask, other=0.0)

            q1_f = q1.to(tl.float32)
            q2_f = q2.to(tl.float32)
            qhat1 = (q1_f * rstd[:, None]).to(q1.dtype)
            qhat2 = (q2_f * rstd[:, None]).to(q2.dtype)

            dwq1_acc += tl.sum(dqn1.to(tl.float32) * qhat1.to(tl.float32), axis=0)
            dwq2_acc += tl.sum(dqn2.to(tl.float32) * qhat2.to(tl.float32), axis=0)

            m1 = (dqn1 * wq1[None, :]).to(tl.float32)
            m2_val = (dqn2 * wq2[None, :]).to(tl.float32)
            dot = tl.sum(m1 * q1_f + m2_val * q2_f, axis=1)
            scale_c = (rstd * rstd * inv_d) * dot

            dq1 = (rstd[:, None] * (m1 - scale_c[:, None] * q1_f)).to(q1.dtype)
            dq2 = (rstd[:, None] * (m2_val - scale_c[:, None] * q2_f)).to(q2.dtype)

            dq_out = dqkv_row + h_i64 * HEAD_DIM
            tl.store(dq_out + d_offs[None, :], dq1, mask=m2)
            tl.store(dq_out + HALF_D + d_offs[None, :], dq2, mask=m2)

        k_in_row = qkv_row + HQ * HEAD_DIM
        dk_out_row = dqkv_row + HQ * HEAD_DIM
        dv_out_row = dqkv_row + (HQ + HKV) * HEAD_DIM
        dk_tok_base = dk_rot_ptr + b_idx * dk_stride_b + s_idx * dk_stride_s
        dv_tok_base = dv_ptr + b_idx * dv_stride_b + s_idx * dv_stride_s

        for h0 in range(0, HKV, K_HEAD_BLOCK):
            h_offs = h0 + tl.arange(0, K_HEAD_BLOCK)
            h_mask = h_offs < HKV
            m2 = h_mask[:, None] & d_mask[None, :]
            h_i64 = h_offs[:, None].to(tl.int64)

            dk_in = dk_tok_base + h_i64 * dk_stride_h
            dkr1 = tl.load(dk_in + d_offs[None, :], mask=m2, other=0.0)
            dkr2 = tl.load(dk_in + HALF_D + d_offs[None, :], mask=m2, other=0.0)

            dkn1 = dkr1 * c[None, :] + dkr2 * s[None, :]
            dkn2 = dkr2 * c[None, :] - dkr1 * s[None, :]

            k_in = k_in_row + h_i64 * HEAD_DIM
            k1 = tl.load(k_in + d_offs[None, :], mask=m2, other=0.0)
            k2 = tl.load(k_in + HALF_D + d_offs[None, :], mask=m2, other=0.0)
            rstd = tl.load(k_rstd_ptr + t * HKV + h_offs, mask=h_mask, other=0.0)

            k1_f = k1.to(tl.float32)
            k2_f = k2.to(tl.float32)
            khat1 = (k1_f * rstd[:, None]).to(k1.dtype)
            khat2 = (k2_f * rstd[:, None]).to(k2.dtype)

            dwk1_acc += tl.sum(dkn1.to(tl.float32) * khat1.to(tl.float32), axis=0)
            dwk2_acc += tl.sum(dkn2.to(tl.float32) * khat2.to(tl.float32), axis=0)

            m1 = (dkn1 * wk1[None, :]).to(tl.float32)
            m2_val = (dkn2 * wk2[None, :]).to(tl.float32)
            dot = tl.sum(m1 * k1_f + m2_val * k2_f, axis=1)
            scale_c = (rstd * rstd * inv_d) * dot

            dk1 = (rstd[:, None] * (m1 - scale_c[:, None] * k1_f)).to(k1.dtype)
            dk2 = (rstd[:, None] * (m2_val - scale_c[:, None] * k2_f)).to(k2.dtype)

            dk_out = dk_out_row + h_i64 * HEAD_DIM
            tl.store(dk_out + d_offs[None, :], dk1, mask=m2)
            tl.store(dk_out + HALF_D + d_offs[None, :], dk2, mask=m2)

            dv_in = dv_tok_base + h_i64 * dv_stride_h
            dv1 = tl.load(dv_in + d_offs[None, :], mask=m2, other=0.0)
            dv2 = tl.load(dv_in + HALF_D + d_offs[None, :], mask=m2, other=0.0)
            dv_out = dv_out_row + h_i64 * HEAD_DIM
            tl.store(dv_out + d_offs[None, :], dv1, mask=m2)
            tl.store(dv_out + HALF_D + d_offs[None, :], dv2, mask=m2)

    p_base = dw_qk_partial_ptr + pid.to(tl.int64) * (2 * HEAD_DIM)
    tl.store(p_base + d_offs, dwq1_acc, mask=d_mask)
    tl.store(p_base + HALF_D + d_offs, dwq2_acc, mask=d_mask)
    tl.store(p_base + HEAD_DIM + d_offs, dwk1_acc, mask=d_mask)
    tl.store(p_base + HEAD_DIM + HALF_D + d_offs, dwk2_acc, mask=d_mask)


@triton.jit
def _reduce_dw_qk_kernel(
    partial_ptr,
    dw_q_ptr,
    dw_k_ptr,
    num_progs,
    HEAD_DIM: tl.constexpr,
    PAD_D: tl.constexpr,
    ROW_TILE: tl.constexpr,
):
    which = tl.program_id(0)
    cols = tl.arange(0, PAD_D)
    col_mask = cols < HEAD_DIM
    row_offs = tl.arange(0, ROW_TILE)
    acc = tl.zeros((PAD_D,), dtype=tl.float32)
    stride = 2 * HEAD_DIM
    col_shift = which * HEAD_DIM

    for r0 in range(0, num_progs, ROW_TILE):
        rows = r0 + row_offs
        mask = (rows[:, None] < num_progs) & col_mask[None, :]
        tile = tl.load(
            partial_ptr + rows[:, None].to(tl.int64) * stride + col_shift + cols[None, :], mask=mask, other=0.0
        )
        acc += tl.sum(tile, axis=0)

    if which == 0:
        tl.store(dw_q_ptr + cols, acc.to(dw_q_ptr.dtype.element_ty), mask=col_mask)
    else:
        tl.store(dw_k_ptr + cols, acc.to(dw_k_ptr.dtype.element_ty), mask=col_mask)


def fused_qkv_qk_norm_rope_fwd(
    qkv: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    eps: float,
    out_q_rot: torch.Tensor | None = None,
    out_k_rot: torch.Tensor | None = None,
    out_q_rstd: torch.Tensor | None = None,
    out_k_rstd: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QK-RMSNorm + RoPE reading Q/K directly from packed ``qkv [T, (Hq+2*Hkv)*D]`` into contiguous BSHD."""
    n_tokens = qkv.shape[0]
    batch_size = n_tokens // seq_len
    half_d = head_dim // 2
    pad_half_d = triton.next_power_of_2(half_d)
    q_hb = min(4, triton.next_power_of_2(num_q_heads))
    k_hb = min(4, triton.next_power_of_2(num_kv_heads))

    q_rot = (
        out_q_rot
        if out_q_rot is not None
        else torch.empty((batch_size, seq_len, num_q_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    )
    k_rot = (
        out_k_rot
        if out_k_rot is not None
        else torch.empty((batch_size, seq_len, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    )
    q_rstd = (
        out_q_rstd
        if out_q_rstd is not None
        else torch.empty((n_tokens, num_q_heads), dtype=torch.float32, device=qkv.device)
    )
    k_rstd = (
        out_k_rstd
        if out_k_rstd is not None
        else torch.empty((n_tokens, num_kv_heads), dtype=torch.float32, device=qkv.device)
    )

    has_batch_cs = cos.shape[0] > 1
    _fused_qkv_qk_norm_rope_fwd_kernel[(n_tokens,)](
        qkv,
        w_q,
        w_k,
        cos,
        sin,
        q_rot,
        k_rot,
        q_rstd,
        k_rstd,
        seq_len,
        qkv.stride(0),
        cos.stride(-2),
        sin.stride(-2),
        float(eps),
        HAS_BATCH_CS=has_batch_cs,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_D=half_d,
        PAD_HALF_D=pad_half_d,
        Q_HEAD_BLOCK=q_hb,
        K_HEAD_BLOCK=k_hb,
        num_warps=4,
    )
    return q_rot, k_rot, q_rstd, k_rstd


def fused_qkv_qk_norm_rope_bwd(
    dq_rot: torch.Tensor,
    dk_rot: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    out_d_qkv: torch.Tensor | None = None,
    out_dw_q: torch.Tensor | None = None,
    out_dw_k: torch.Tensor | None = None,
    dw_qk_partial: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused inverse-RoPE + QK-RMSNorm backward + ``dv`` scatter into packed ``d_qkv``. Reads any 4D ``[B, S, H, D]``
    attention gradient layout with unit trailing stride (both native BSHD and zero-copy transposed BHSD)."""
    n_tokens = qkv.shape[0]
    half_d = head_dim // 2
    pad_half_d = triton.next_power_of_2(half_d)
    pad_d = triton.next_power_of_2(head_dim)
    q_hb = min(4, triton.next_power_of_2(num_q_heads))
    k_hb = min(4, triton.next_power_of_2(num_kv_heads))
    num_progs = qk_rope_bwd_num_programs(n_tokens, qkv.device)

    if dq_rot.stride(-1) != 1:
        dq_rot = dq_rot.contiguous()
    if dk_rot.stride(-1) != 1:
        dk_rot = dk_rot.contiguous()
    if dv.stride(-1) != 1:
        dv = dv.contiguous()

    d_qkv = out_d_qkv if out_d_qkv is not None else torch.empty_like(qkv)
    dw_q = out_dw_q if out_dw_q is not None else torch.empty_like(w_q)
    dw_k = out_dw_k if out_dw_k is not None else torch.empty_like(w_k)
    partial = (
        dw_qk_partial[:num_progs]
        if dw_qk_partial is not None
        else torch.empty((num_progs, 2 * head_dim), dtype=torch.float32, device=qkv.device)
    )

    dq_sb, dq_ss, dq_sh, _ = dq_rot.stride()
    dk_sb, dk_ss, dk_sh, _ = dk_rot.stride()
    dv_sb, dv_ss, dv_sh, _ = dv.stride()

    has_batch_cs = cos.shape[0] > 1
    _fused_qkv_qk_norm_rope_bwd_kernel[(num_progs,)](
        dq_rot,
        dk_rot,
        dv,
        qkv,
        q_rstd,
        k_rstd,
        w_q,
        w_k,
        cos,
        sin,
        d_qkv,
        partial,
        n_tokens,
        seq_len,
        num_progs,
        qkv.stride(0),
        cos.stride(-2),
        sin.stride(-2),
        dq_sb,
        dq_ss,
        dq_sh,
        dk_sb,
        dk_ss,
        dk_sh,
        dv_sb,
        dv_ss,
        dv_sh,
        HAS_BATCH_CS=has_batch_cs,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_D=half_d,
        PAD_HALF_D=pad_half_d,
        Q_HEAD_BLOCK=q_hb,
        K_HEAD_BLOCK=k_hb,
        num_warps=4,
    )
    _reduce_dw_qk_kernel[(2,)](
        partial,
        dw_q,
        dw_k,
        num_progs,
        HEAD_DIM=head_dim,
        PAD_D=pad_d,
        ROW_TILE=32,
        num_warps=4,
    )
    return d_qkv, dw_q, dw_k


@triton.jit
def _fused_packed_swiglu_fwd_kernel(
    gate_up_ptr,
    act_ptr,
    ffn_size,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    cols = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = cols < ffn_size

    in_row = gate_up_ptr + row * (2 * ffn_size)
    gate = tl.load(in_row + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(in_row + ffn_size + cols, mask=mask, other=0.0)
    act = (gate * tl.sigmoid(gate)).to(up.dtype) * up
    tl.store(act_ptr + row * ffn_size + cols, act, mask=mask)


@triton.jit
def _fused_packed_swiglu_bwd_kernel(
    gate_up_ptr,
    d_act_ptr,
    d_gate_up_ptr,
    act_recomp_ptr,
    ffn_size,
    WRITE_ACT: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    cols = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = cols < ffn_size

    in_row = gate_up_ptr + row * (2 * ffn_size)
    dc_off = row * ffn_size + cols
    dc = tl.load(d_act_ptr + dc_off, mask=mask, other=0.0)
    gate = tl.load(in_row + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(in_row + ffn_size + cols, mask=mask, other=0.0)

    sig = tl.sigmoid(gate)
    silu_g = gate * sig
    if WRITE_ACT:
        tl.store(act_recomp_ptr + dc_off, silu_g.to(up.dtype) * up, mask=mask)

    dc_f = dc.to(tl.float32)
    d_gate = (dc_f * (silu_g * (1.0 - sig) + sig) * up.to(tl.float32)).to(up.dtype)
    d_up = (dc_f * silu_g).to(up.dtype)

    out_row = d_gate_up_ptr + row * (2 * ffn_size)
    tl.store(out_row + cols, d_gate, mask=mask)
    tl.store(out_row + ffn_size + cols, d_up, mask=mask)


def fused_packed_swiglu_fwd(
    gate_up: torch.Tensor,
    *,
    out_act: torch.Tensor | None = None,
) -> torch.Tensor:
    """Column-tiled SwiGLU forward over packed ``gate_up [T, 2*M] -> act [T, M]``."""
    n_rows, two_m = gate_up.shape
    ffn_size = two_m // 2
    act = (
        out_act if out_act is not None else torch.empty((n_rows, ffn_size), dtype=gate_up.dtype, device=gate_up.device)
    )
    block_m, num_warps = _swiglu_launch_config(ffn_size, gate_up.device)
    grid = (n_rows, triton.cdiv(ffn_size, block_m))
    _fused_packed_swiglu_fwd_kernel[grid](
        gate_up,
        act,
        ffn_size,
        BLOCK_M=block_m,
        num_warps=num_warps,
    )
    return act


def fused_packed_swiglu_bwd(
    gate_up: torch.Tensor,
    d_act: torch.Tensor,
    *,
    out_d_gate_up: torch.Tensor | None = None,
    out_act_recomp: torch.Tensor | None = None,
) -> torch.Tensor:
    """Column-tiled SwiGLU backward over packed ``gate_up [T, 2*M]``. ``out_d_gate_up`` may alias ``gate_up`` for
    in-place overwrite; ``out_act_recomp`` writes the bit-exact forward activation in the same register pass."""
    n_rows, two_m = gate_up.shape
    ffn_size = two_m // 2
    d_gate_up = out_d_gate_up if out_d_gate_up is not None else torch.empty_like(gate_up)
    write_act = out_act_recomp is not None
    block_m, num_warps = _swiglu_launch_config(ffn_size, gate_up.device)
    grid = (n_rows, triton.cdiv(ffn_size, block_m))
    _fused_packed_swiglu_bwd_kernel[grid](
        gate_up,
        d_act,
        d_gate_up,
        out_act_recomp if write_act else d_act,
        ffn_size,
        WRITE_ACT=write_act,
        BLOCK_M=block_m,
        num_warps=num_warps,
    )
    return d_gate_up


def get_qwen3_block_triton_kernels() -> dict[str, object]:
    """Return the Triton JIT kernels owned by ``qwen3_block`` for offline precompilation."""
    return {
        "add_rmsnorm_fwd": _fused_add_rmsnorm_fwd_kernel,
        "add_rmsnorm_bwd": _fused_add_rmsnorm_bwd_kernel,
        "reduce_dw_2d": _reduce_dw_2d_kernel,
        "qkv_qk_norm_rope_fwd": _fused_qkv_qk_norm_rope_fwd_kernel,
        "qkv_qk_norm_rope_bwd": _fused_qkv_qk_norm_rope_bwd_kernel,
        "reduce_dw_qk": _reduce_dw_qk_kernel,
        "packed_swiglu_fwd": _fused_packed_swiglu_fwd_kernel,
        "packed_swiglu_bwd": _fused_packed_swiglu_bwd_kernel,
    }
