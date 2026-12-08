"""Fused Triton kernels for Inkling 2 / Inkling-2-Mini (``HALO_INKLING2_FAST_PATH``): block and message attention
residuals, message gates, softcapped SwiGLU + adjoint MoE backward, short/dynamic convs, head L2-clip / RMSNorm /
sink-gate transposes, graph-safe EP1 frozen-expert MoE, and chunked softcapped cross-entropy."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.hardware import supports_grouped_mm
from halo.kernels.grouped_mm import GROUPED_MM_STRIDE_ALIGNMENT_BYTES
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.moe_route_sort import (
    _BLOCK_SLOTS,
    _LANE_BITS,
    _SCAN_TILE,
    _histogram_kernel,
    _place_kernel,
    _scan_kernel,
)

# Read once at import; off by default so base behavior is unchanged.
_INKLING2_FAST_PATH = env_flag("HALO_INKLING2_FAST_PATH", False)

_CONV_KERNEL_SIZE = 4
_BLOCK_RES_BLOCK_H = 256
_CONV_TILE_T = 32
_CONV_TILE_C = 128
_MSG_GATE_ELEM_BLOCK = 1024
_SWIGLU_ADJOINT_BLOCK_I = 512
_CE_BLOCK_V = 4096
_CE_TARGET_CHUNK_ELEMS = 200 * 1024 * 1024
_L2_CLIP_EPS = tl.constexpr(1e-6)
_TOPK_WEIGHT_NORM_EPS = 1e-20


def inkling2_fast_path_enabled() -> bool:
    """Whether Inkling 2's fused kernels and collapsed layer plan are active."""
    return _INKLING2_FAST_PATH


# ---------------------------------------------------------------------------
# 1. Fused Softcapped SwiGLU (+ Adjoint Backward for Frozen-Expert EP1 MoE)
# ---------------------------------------------------------------------------


def _swiglu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict[str, int]]:
    block_m, rows = (256, 4) if width <= 512 else (512, 4)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit(do_not_specialize=["n_rows", "width", "stride_gate", "stride_up"])
def _softcapped_swiglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    cg,
    inv_cg,
    cu,
    inv_cu,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        tg = tanh(g * inv_cg)
        sg = tl.sigmoid(g)
        tu = tanh(u * inv_cu)
        out = (cg * tg) * sg * (cu * tu)
        tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "width", "stride_gate", "stride_up", "stride_dgate", "stride_dup"])
def _softcapped_swiglu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    cg,
    inv_cg,
    cu,
    inv_cu,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        tg = tanh(g * inv_cg)
        sg = tl.sigmoid(g)
        tu = tanh(u * inv_cu)
        g_cap = cg * tg
        u_cap = cu * tu
        d_act = (1.0 - tg * tg) * sg + g_cap * sg * (1.0 - sg)
        dgate = dout * u_cap * d_act
        dup = dout * (g_cap * sg) * (1.0 - tu * tu)
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup.to(dup_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "width"])
def _softcapped_swiglu_bwd_adjoint_kernel(
    gu_ptr,
    u_grad_ptr,
    weights_ptr,
    dgu_ptr,
    dw_ptr,
    n_rows,
    width,
    cg,
    inv_cg,
    cu,
    inv_cu,
    BLOCK_I: tl.constexpr,
):
    """For each sorted expert row j: given ``gu[j] = [gate | up]``, unweighted ``u_grad[j] = grad_out[tok[j]] @ W2.T``,
    and routing weight ``w[j]``, computes packed ``dgu[j] = [d_gate | d_up]`` and adjoint ``dw[j] = <u_grad[j], act[j]>``
    in one pass without ever saving ``act`` or ``expert_out``."""
    row = tl.program_id(0).to(tl.int64)
    w = tl.load(weights_ptr + row).to(tl.float32)
    stride_gu = 2 * width
    gu_base = row * stride_gu
    u_base = row * width
    dw_acc = tl.zeros((BLOCK_I,), dtype=tl.float32)

    for c0 in range(0, width, BLOCK_I):
        cols = c0 + tl.arange(0, BLOCK_I)
        mask = cols < width
        g = tl.load(gu_ptr + gu_base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + gu_base + width + cols, mask=mask, other=0.0).to(tl.float32)
        u_grad = tl.load(u_grad_ptr + u_base + cols, mask=mask, other=0.0).to(tl.float32)

        tg = tanh(g * inv_cg)
        sg = tl.sigmoid(g)
        tu = tanh(u * inv_cu)
        g_cap = cg * tg
        u_cap = cu * tu
        g_sg = g_cap * sg
        act_rounded = (g_sg * u_cap).to(u_grad_ptr.dtype.element_ty).to(tl.float32)
        dw_acc += tl.where(mask, u_grad * act_rounded, 0.0)

        d_act = u_grad * w
        d_g_sg = (1.0 - tg * tg) * sg + g_sg * (1.0 - sg)
        dgate = d_act * u_cap * d_g_sg
        dup = d_act * g_sg * (1.0 - tu * tu)
        tl.store(dgu_ptr + gu_base + cols, dgate.to(dgu_ptr.dtype.element_ty), mask=mask)
        tl.store(dgu_ptr + gu_base + width + cols, dup.to(dgu_ptr.dtype.element_ty), mask=mask)

    tl.store(dw_ptr + row, tl.sum(dw_acc, axis=0))


def _as_2d_rows(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 2 and tensor.stride(1) == 1:
        return tensor
    if tensor.stride(-1) != 1 or not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor.view(-1, tensor.shape[-1])


class _SoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, cg: float, cu: float) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_2d_rows(gate), _as_2d_rows(up)
        n_rows, width = gate2d.shape
        out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        if n_rows > 0:
            grid, tile = _swiglu_launch(n_rows, width)
            _softcapped_swiglu_fwd_kernel[grid](
                gate2d, up2d, out, n_rows, width, gate2d.stride(0), up2d.stride(0), cg, 1.0 / cg, cu, 1.0 / cu, **tile
            )
        ctx.save_for_backward(gate2d, up2d)
        ctx.params = (cg, cu, shape)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gate2d, up2d = ctx.saved_tensors
        cg, cu, shape = ctx.params
        n_rows, width = gate2d.shape
        dgate = torch.empty((n_rows, width), device=gate2d.device, dtype=gate2d.dtype)
        dup = torch.empty((n_rows, width), device=up2d.device, dtype=up2d.dtype)
        if n_rows > 0:
            dout2d = grad_out.contiguous().view(n_rows, width)
            grid, tile = _swiglu_launch(n_rows, width)
            _softcapped_swiglu_bwd_kernel[grid](
                gate2d,
                up2d,
                dout2d,
                dgate,
                dup,
                n_rows,
                width,
                gate2d.stride(0),
                up2d.stride(0),
                dgate.stride(0),
                dup.stride(0),
                cg,
                1.0 / cg,
                cu,
                1.0 / cu,
                **tile,
            )
        return dgate.view(shape), dup.view(shape), None, None


def softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """Fused ``(tanh(gate/cg)*cg) * sigmoid(gate) * (tanh(up/cu)*cu)`` computed in fp32, stored in ``gate.dtype``."""
    return _SoftcappedSwiGLU.apply(gate, up, float(gate_softcap), float(up_softcap))


# ---------------------------------------------------------------------------
# 2. Fused 2-pass Block / Message Attention Residual (NUM_Q in {1, 2, 3, 4})
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_tokens", "b_fin", "hidden"])
def _block_attn_res_fwd_kernel(
    bs_ptr,
    part_ptr,
    q_ptr,
    y_ptr,
    inv_rms_ptr,
    w_ptr,
    logit_ptr,
    n_tokens,
    b_fin,
    hidden,
    eps,
    scale,
    M_PAD: tl.constexpr,
    NUM_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    m_total = b_fin + 1
    offs_m = tl.arange(0, M_PAD)
    valid_m = offs_m < m_total
    is_fin = offs_m < b_fin
    is_part = offs_m == b_fin

    bs_row = t * b_fin * hidden
    part_row = t * hidden

    sum_sq = tl.zeros((M_PAD,), dtype=tl.float32)
    dot0 = tl.zeros((M_PAD,), dtype=tl.float32)
    dot1 = tl.zeros((M_PAD,), dtype=tl.float32)
    dot2 = tl.zeros((M_PAD,), dtype=tl.float32)
    dot3 = tl.zeros((M_PAD,), dtype=tl.float32)

    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        valid_h = offs_h < hidden
        x_fin = tl.load(
            bs_ptr + bs_row + offs_m[:, None] * hidden + offs_h[None, :],
            mask=is_fin[:, None] & valid_h[None, :],
            other=0.0,
        ).to(tl.float32)
        x_part = tl.load(part_ptr + part_row + offs_h, mask=valid_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_fin)
        sum_sq += tl.sum(x * x, axis=1)

        q0 = tl.load(q_ptr + offs_h, mask=valid_h, other=0.0).to(tl.float32)
        dot0 += tl.sum(x * q0[None, :], axis=1)
        if NUM_Q >= 2:
            q1 = tl.load(q_ptr + hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            dot1 += tl.sum(x * q1[None, :], axis=1)
        if NUM_Q >= 3:
            q2 = tl.load(q_ptr + 2 * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            dot2 += tl.sum(x * q2[None, :], axis=1)
        if NUM_Q >= 4:
            q3 = tl.load(q_ptr + 3 * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            dot3 += tl.sum(x * q3[None, :], axis=1)

    inv_rms = tl.where(valid_m, tl.rsqrt(sum_sq / hidden + eps), 0.0)
    tl.store(inv_rms_ptr + t * m_total + offs_m, inv_rms, mask=valid_m)

    raw0 = tl.where(valid_m, dot0 * inv_rms * scale, 0.0)
    m_l0 = tl.where(valid_m, raw0, float("-inf"))
    e0 = tl.exp(m_l0 - tl.max(m_l0, axis=0))
    w0 = tl.where(valid_m, e0 / tl.sum(e0, axis=0), 0.0)
    c0 = w0 * inv_rms
    tl.store(w_ptr + (t * m_total + offs_m) * NUM_Q + 0, w0, mask=valid_m)
    tl.store(logit_ptr + (t * m_total + offs_m) * NUM_Q + 0, raw0, mask=valid_m)

    if NUM_Q >= 2:
        raw1 = tl.where(valid_m, dot1 * inv_rms * scale, 0.0)
        m_l1 = tl.where(valid_m, raw1, float("-inf"))
        e1 = tl.exp(m_l1 - tl.max(m_l1, axis=0))
        w1 = tl.where(valid_m, e1 / tl.sum(e1, axis=0), 0.0)
        c1 = w1 * inv_rms
        tl.store(w_ptr + (t * m_total + offs_m) * NUM_Q + 1, w1, mask=valid_m)
        tl.store(logit_ptr + (t * m_total + offs_m) * NUM_Q + 1, raw1, mask=valid_m)

    if NUM_Q >= 3:
        raw2 = tl.where(valid_m, dot2 * inv_rms * scale, 0.0)
        m_l2 = tl.where(valid_m, raw2, float("-inf"))
        e2 = tl.exp(m_l2 - tl.max(m_l2, axis=0))
        w2 = tl.where(valid_m, e2 / tl.sum(e2, axis=0), 0.0)
        c2 = w2 * inv_rms
        tl.store(w_ptr + (t * m_total + offs_m) * NUM_Q + 2, w2, mask=valid_m)
        tl.store(logit_ptr + (t * m_total + offs_m) * NUM_Q + 2, raw2, mask=valid_m)

    if NUM_Q >= 4:
        raw3 = tl.where(valid_m, dot3 * inv_rms * scale, 0.0)
        m_l3 = tl.where(valid_m, raw3, float("-inf"))
        e3 = tl.exp(m_l3 - tl.max(m_l3, axis=0))
        w3 = tl.where(valid_m, e3 / tl.sum(e3, axis=0), 0.0)
        c3 = w3 * inv_rms
        tl.store(w_ptr + (t * m_total + offs_m) * NUM_Q + 3, w3, mask=valid_m)
        tl.store(logit_ptr + (t * m_total + offs_m) * NUM_Q + 3, raw3, mask=valid_m)

    y_stride_q = n_tokens * hidden
    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        valid_h = offs_h < hidden
        x_fin = tl.load(
            bs_ptr + bs_row + offs_m[:, None] * hidden + offs_h[None, :],
            mask=is_fin[:, None] & valid_h[None, :],
            other=0.0,
        ).to(tl.float32)
        x_part = tl.load(part_ptr + part_row + offs_h, mask=valid_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_fin)

        y0 = tl.sum(c0[:, None] * x, axis=0)
        tl.store(y_ptr + t * hidden + offs_h, y0, mask=valid_h)
        if NUM_Q >= 2:
            y1 = tl.sum(c1[:, None] * x, axis=0)
            tl.store(y_ptr + y_stride_q + t * hidden + offs_h, y1, mask=valid_h)
        if NUM_Q >= 3:
            y2 = tl.sum(c2[:, None] * x, axis=0)
            tl.store(y_ptr + 2 * y_stride_q + t * hidden + offs_h, y2, mask=valid_h)
        if NUM_Q >= 4:
            y3 = tl.sum(c3[:, None] * x, axis=0)
            tl.store(y_ptr + 3 * y_stride_q + t * hidden + offs_h, y3, mask=valid_h)


@triton.jit(do_not_specialize=["n_tokens", "b_fin", "hidden"])
def _block_attn_res_bwd_kernel(
    bs_ptr,
    part_ptr,
    q_ptr,
    dy_ptr,
    inv_rms_ptr,
    w_ptr,
    logit_ptr,
    dbs_ptr,
    dpart_ptr,
    dlogit_out_ptr,
    n_tokens,
    b_fin,
    hidden,
    scale,
    M_PAD: tl.constexpr,
    NUM_Q: tl.constexpr,
    NEED_DLOGIT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    m_total = b_fin + 1
    offs_m = tl.arange(0, M_PAD)
    valid_m = offs_m < m_total
    is_fin = offs_m < b_fin
    is_part = offs_m == b_fin

    bs_row = t * b_fin * hidden
    part_row = t * hidden
    y_stride_q = n_tokens * hidden

    inv_rms = tl.load(inv_rms_ptr + t * m_total + offs_m, mask=valid_m, other=0.0)
    w0 = tl.load(w_ptr + (t * m_total + offs_m) * NUM_Q + 0, mask=valid_m, other=0.0)
    l0 = tl.load(logit_ptr + (t * m_total + offs_m) * NUM_Q + 0, mask=valid_m, other=0.0)
    if NUM_Q >= 2:
        w1 = tl.load(w_ptr + (t * m_total + offs_m) * NUM_Q + 1, mask=valid_m, other=0.0)
        l1 = tl.load(logit_ptr + (t * m_total + offs_m) * NUM_Q + 1, mask=valid_m, other=0.0)
    if NUM_Q >= 3:
        w2 = tl.load(w_ptr + (t * m_total + offs_m) * NUM_Q + 2, mask=valid_m, other=0.0)
        l2 = tl.load(logit_ptr + (t * m_total + offs_m) * NUM_Q + 2, mask=valid_m, other=0.0)
    if NUM_Q >= 4:
        w3 = tl.load(w_ptr + (t * m_total + offs_m) * NUM_Q + 3, mask=valid_m, other=0.0)
        l3 = tl.load(logit_ptr + (t * m_total + offs_m) * NUM_Q + 3, mask=valid_m, other=0.0)

    dy_dot0 = tl.zeros((M_PAD,), dtype=tl.float32)
    dy_dot1 = tl.zeros((M_PAD,), dtype=tl.float32)
    dy_dot2 = tl.zeros((M_PAD,), dtype=tl.float32)
    dy_dot3 = tl.zeros((M_PAD,), dtype=tl.float32)

    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        valid_h = offs_h < hidden
        x_fin = tl.load(
            bs_ptr + bs_row + offs_m[:, None] * hidden + offs_h[None, :],
            mask=is_fin[:, None] & valid_h[None, :],
            other=0.0,
        ).to(tl.float32)
        x_part = tl.load(part_ptr + part_row + offs_h, mask=valid_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_fin)

        dy0 = tl.load(dy_ptr + t * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
        dy_dot0 += tl.sum(x * dy0[None, :], axis=1)
        if NUM_Q >= 2:
            dy1 = tl.load(dy_ptr + y_stride_q + t * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            dy_dot1 += tl.sum(x * dy1[None, :], axis=1)
        if NUM_Q >= 3:
            dy2 = tl.load(dy_ptr + 2 * y_stride_q + t * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            dy_dot2 += tl.sum(x * dy2[None, :], axis=1)
        if NUM_Q >= 4:
            dy3 = tl.load(dy_ptr + 3 * y_stride_q + t * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            dy_dot3 += tl.sum(x * dy3[None, :], axis=1)

    dw0 = inv_rms * dy_dot0
    dl0 = tl.where(valid_m, w0 * (dw0 - tl.sum(w0 * dw0, axis=0)), 0.0)
    dot_norm = w0 * dw0 + dl0 * l0
    if NEED_DLOGIT:
        tl.store(dlogit_out_ptr + (t * m_total + offs_m) * NUM_Q + 0, dl0, mask=valid_m)

    if NUM_Q >= 2:
        dw1 = inv_rms * dy_dot1
        dl1 = tl.where(valid_m, w1 * (dw1 - tl.sum(w1 * dw1, axis=0)), 0.0)
        dot_norm += w1 * dw1 + dl1 * l1
        if NEED_DLOGIT:
            tl.store(dlogit_out_ptr + (t * m_total + offs_m) * NUM_Q + 1, dl1, mask=valid_m)

    if NUM_Q >= 3:
        dw2 = inv_rms * dy_dot2
        dl2 = tl.where(valid_m, w2 * (dw2 - tl.sum(w2 * dw2, axis=0)), 0.0)
        dot_norm += w2 * dw2 + dl2 * l2
        if NEED_DLOGIT:
            tl.store(dlogit_out_ptr + (t * m_total + offs_m) * NUM_Q + 2, dl2, mask=valid_m)

    if NUM_Q >= 4:
        dw3 = inv_rms * dy_dot3
        dl3 = tl.where(valid_m, w3 * (dw3 - tl.sum(w3 * dw3, axis=0)), 0.0)
        dot_norm += w3 * dw3 + dl3 * l3
        if NEED_DLOGIT:
            tl.store(dlogit_out_ptr + (t * m_total + offs_m) * NUM_Q + 3, dl3, mask=valid_m)

    norm_coeff = (inv_rms * inv_rms / hidden) * dot_norm

    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        valid_h = offs_h < hidden
        x_fin = tl.load(
            bs_ptr + bs_row + offs_m[:, None] * hidden + offs_h[None, :],
            mask=is_fin[:, None] & valid_h[None, :],
            other=0.0,
        ).to(tl.float32)
        x_part = tl.load(part_ptr + part_row + offs_h, mask=valid_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_fin)

        dy0 = tl.load(dy_ptr + t * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
        q0 = tl.load(q_ptr + offs_h, mask=valid_h, other=0.0).to(tl.float32)
        d_u = w0[:, None] * dy0[None, :] + (scale * dl0)[:, None] * q0[None, :]
        if NUM_Q >= 2:
            dy1 = tl.load(dy_ptr + y_stride_q + t * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            q1 = tl.load(q_ptr + hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            d_u += w1[:, None] * dy1[None, :] + (scale * dl1)[:, None] * q1[None, :]
        if NUM_Q >= 3:
            dy2 = tl.load(dy_ptr + 2 * y_stride_q + t * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            q2 = tl.load(q_ptr + 2 * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            d_u += w2[:, None] * dy2[None, :] + (scale * dl2)[:, None] * q2[None, :]
        if NUM_Q >= 4:
            dy3 = tl.load(dy_ptr + 3 * y_stride_q + t * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            q3 = tl.load(q_ptr + 3 * hidden + offs_h, mask=valid_h, other=0.0).to(tl.float32)
            d_u += w3[:, None] * dy3[None, :] + (scale * dl3)[:, None] * q3[None, :]

        dx = inv_rms[:, None] * d_u - norm_coeff[:, None] * x
        if b_fin > 0:
            tl.store(
                dbs_ptr + bs_row + offs_m[:, None] * hidden + offs_h[None, :],
                dx.to(dbs_ptr.dtype.element_ty),
                mask=is_fin[:, None] & valid_h[None, :],
            )
        dx_part = tl.sum(tl.where(is_part[:, None], dx, 0.0), axis=0)
        tl.store(dpart_ptr + part_row + offs_h, dx_part.to(dpart_ptr.dtype.element_ty), mask=valid_h)


class _BlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float
    ) -> torch.Tensor:
        lead_shape = partial.shape[:-1]
        hidden = partial.shape[-1]
        b_fin = block_states.shape[-2]
        m_total = b_fin + 1
        n_tokens = partial.numel() // hidden
        q_fp32 = query.float().contiguous().view(-1, hidden)
        num_q = q_fp32.shape[0]
        bs_flat = block_states.contiguous().view(n_tokens, b_fin, hidden)
        part_flat = partial.contiguous().view(n_tokens, hidden)

        y = torch.empty((num_q, n_tokens, hidden), device=partial.device, dtype=torch.float32)
        inv_rms = torch.empty((n_tokens, m_total), device=partial.device, dtype=torch.float32)
        weights = torch.empty((n_tokens, m_total, num_q), device=partial.device, dtype=torch.float32)
        logits = torch.empty((n_tokens, m_total, num_q), device=partial.device, dtype=torch.float32)

        m_pad = max(2, triton.next_power_of_2(m_total))
        scale = hidden**-0.5
        bs_arg = bs_flat if b_fin > 0 else part_flat.new_empty((1,), dtype=block_states.dtype)
        if n_tokens > 0:
            _block_attn_res_fwd_kernel[(n_tokens,)](
                bs_arg,
                part_flat,
                q_fp32,
                y,
                inv_rms,
                weights,
                logits,
                n_tokens,
                b_fin,
                hidden,
                eps,
                scale,
                M_PAD=m_pad,
                NUM_Q=num_q,
                BLOCK_H=_BLOCK_RES_BLOCK_H,
            )
        ctx.save_for_backward(bs_flat, part_flat, q_fp32, inv_rms, weights, logits)
        ctx.meta = (lead_shape, b_fin, hidden, num_q, query.shape, query.dtype, block_states.shape)
        return y.view(num_q, *lead_shape, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        bs_flat, part_flat, q_fp32, inv_rms, weights, logits = ctx.saved_tensors
        lead_shape, b_fin, hidden, num_q, query_shape, query_dtype, bs_shape = ctx.meta
        n_tokens = part_flat.shape[0]
        m_total = b_fin + 1
        m_pad = max(2, triton.next_power_of_2(m_total))
        scale = hidden**-0.5

        dy = grad_out.contiguous().view(num_q, n_tokens, hidden)
        dbs = torch.empty_like(bs_flat)
        dpart = torch.empty_like(part_flat)
        need_dq = ctx.needs_input_grad[2]
        dlogit = (
            torch.empty((n_tokens, m_total, num_q), device=part_flat.device, dtype=torch.float32)
            if need_dq
            else logits
        )
        bs_arg = bs_flat if b_fin > 0 else part_flat.new_empty((1,), dtype=bs_flat.dtype)
        dbs_arg = dbs if b_fin > 0 else part_flat.new_empty((1,), dtype=dbs.dtype)
        if n_tokens > 0:
            _block_attn_res_bwd_kernel[(n_tokens,)](
                bs_arg,
                part_flat,
                q_fp32,
                dy,
                inv_rms,
                weights,
                logits,
                dbs_arg,
                dpart,
                dlogit,
                n_tokens,
                b_fin,
                hidden,
                scale,
                M_PAD=m_pad,
                NUM_Q=num_q,
                NEED_DLOGIT=need_dq,
                BLOCK_H=_BLOCK_RES_BLOCK_H,
            )
        dquery = None
        if need_dq:
            if b_fin == 0:
                dquery = torch.zeros(query_shape, device=part_flat.device, dtype=query_dtype)
            else:
                coeff = dlogit * inv_rms.unsqueeze(-1) * scale  # [N, M, Q]
                dq_acc = coeff[:, b_fin, :].T @ part_flat.float()
                dq_acc = dq_acc + coeff[:, :b_fin, :].reshape(-1, num_q).T @ bs_flat.reshape(-1, hidden).float()
                dquery = dq_acc.view(query_shape).to(query_dtype)
        return dbs.view(bs_shape), dpart.view(*lead_shape, hidden), dquery, None


def block_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, ...]:
    """Fused 2-pass block/message attention residual without materializing the ``[..., M, H]`` fp32 stack."""
    hidden = partial_block_states.shape[-1]
    num_q = query.numel() // hidden
    m_total = block_states.shape[-2] + 1
    if not partial_block_states.is_cuda or num_q not in (1, 2, 3, 4) or m_total > 16:
        stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
        q = query.float().view(-1, hidden)
        w = (stacked @ q.T * hidden**-0.5).softmax(dim=-2)
        return (w.transpose(-1, -2) @ stacked).unbind(-2)
    return _BlockAttentionResidual.apply(block_states, partial_block_states, query, eps).unbind(0)


# ---------------------------------------------------------------------------
# 2b. Fused Hybrid cuBLAS + Triton MessageGate (fwd + exact RMSNorm bwd)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_tokens", "hidden"])
def _msg_gate_norm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    n_tokens,
    hidden,
    eps,
    BLOCK_H: tl.constexpr,
):
    """Fuses fp32 RMSNorm of ``h`` and ``m`` + concat into ``[T, 2H]`` cast to ``w_down.dtype`` in one pass."""
    t = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < hidden
    if which == 0:
        x = tl.load(h_ptr + t * hidden + offs_h, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
        tl.store(rstd_h_ptr + t, rstd)
        tl.store(out_ptr + t * (2 * hidden) + offs_h, (x * rstd).to(out_ptr.dtype.element_ty), mask=mask)
    else:
        x = tl.load(m_ptr + t * hidden + offs_h, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
        tl.store(rstd_m_ptr + t, rstd)
        tl.store(out_ptr + t * (2 * hidden) + hidden + offs_h, (x * rstd).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elems"])
def _msg_gate_apply_fwd_kernel(
    h_ptr,
    m_ptr,
    f_pre_ptr,
    m_pre_ptr,
    y_ptr,
    n_elems,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    fp = tl.load(f_pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mp = tl.load(m_pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (1.0 - tanh(fp)) * h + tanh(mp) * m
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit(do_not_specialize=["n_elems"])
def _msg_gate_apply_bwd_kernel(
    h_ptr,
    m_ptr,
    dy_ptr,
    f_pre_ptr,
    m_pre_ptr,
    df_pre_ptr,
    dm_pre_ptr,
    dh_dir_ptr,
    dm_dir_ptr,
    n_elems,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    fg = tanh(tl.load(f_pre_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    mg = tanh(tl.load(m_pre_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    df_pre = (-dy * h) * (1.0 - fg * fg)
    dm_pre = (dy * m) * (1.0 - mg * mg)
    tl.store(df_pre_ptr + offs, df_pre.to(df_pre_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_pre_ptr + offs, dm_pre.to(dm_pre_ptr.dtype.element_ty), mask=mask)
    tl.store(dh_dir_ptr + offs, dy * (1.0 - fg), mask=mask)
    tl.store(dm_dir_ptr + offs, dy * mg, mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "hidden"])
def _msg_gate_norm_add_bwd_kernel(
    h_ptr,
    m_ptr,
    d_nh_nm_ptr,
    dh_dir_ptr,
    dm_dir_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    dh_ptr,
    dm_ptr,
    n_tokens,
    hidden,
    BLOCK_H: tl.constexpr,
):
    """Fuses RMSNorm backward for ``h`` and ``m`` with the direct gate-residual gradients in one pass."""
    t = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < hidden
    if which == 0:
        x = tl.load(h_ptr + t * hidden + offs_h, mask=mask, other=0.0).to(tl.float32)
        d_n = tl.load(d_nh_nm_ptr + t * (2 * hidden) + offs_h, mask=mask, other=0.0).to(tl.float32)
        d_dir = tl.load(dh_dir_ptr + t * hidden + offs_h, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_h_ptr + t)
        coeff = (rstd * rstd * rstd / hidden) * tl.sum(d_n * x, axis=0)
        dx = d_dir + d_n * rstd - coeff * x
        tl.store(dh_ptr + t * hidden + offs_h, dx.to(dh_ptr.dtype.element_ty), mask=mask)
    else:
        x = tl.load(m_ptr + t * hidden + offs_h, mask=mask, other=0.0).to(tl.float32)
        d_n = tl.load(d_nh_nm_ptr + t * (2 * hidden) + hidden + offs_h, mask=mask, other=0.0).to(tl.float32)
        d_dir = tl.load(dm_dir_ptr + t * hidden + offs_h, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_m_ptr + t)
        coeff = (rstd * rstd * rstd / hidden) * tl.sum(d_n * x, axis=0)
        dx = d_dir + d_n * rstd - coeff * x
        tl.store(dm_ptr + t * hidden + offs_h, dx.to(dm_ptr.dtype.element_ty), mask=mask)


class _FusedMessageGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        w_down: torch.Tensor,
        w_f: torch.Tensor,
        w_m: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        shape = hidden_states.shape
        hidden = shape[-1]
        h_flat = hidden_states.contiguous().view(-1, hidden)
        m_flat = message.contiguous().view(-1, hidden)
        w_down_c = w_down.contiguous()
        w_f_c = w_f.contiguous()
        w_m_c = w_m.contiguous()
        n_tokens = h_flat.shape[0]
        n_elems = n_tokens * hidden

        rstd_h = torch.empty((n_tokens,), device=hidden_states.device, dtype=torch.float32)
        rstd_m = torch.empty((n_tokens,), device=hidden_states.device, dtype=torch.float32)
        y = torch.empty((n_tokens, hidden), device=hidden_states.device, dtype=torch.float32)

        if n_tokens > 0:
            nh_nm = torch.empty((n_tokens, 2 * hidden), device=hidden_states.device, dtype=w_down_c.dtype)
            block_h = max(64, triton.next_power_of_2(hidden))
            num_warps = 8 if block_h >= 2048 else 4
            _msg_gate_norm_cat_fwd_kernel[(n_tokens, 2)](
                h_flat, m_flat, nh_nm, rstd_h, rstd_m, n_tokens, hidden, eps, BLOCK_H=block_h, num_warps=num_warps
            )
            g = F.linear(nh_nm, w_down_c).float()
            g_f = g if g.dtype == w_f_c.dtype else g.to(w_f_c.dtype)
            g_m = g_f if w_m_c.dtype == w_f_c.dtype else g.to(w_m_c.dtype)
            f_pre = F.linear(g_f, w_f_c)
            m_pre = F.linear(g_m, w_m_c)
            _msg_gate_apply_fwd_kernel[(triton.cdiv(n_elems, _MSG_GATE_ELEM_BLOCK),)](
                h_flat, m_flat, f_pre, m_pre, y, n_elems, BLOCK=_MSG_GATE_ELEM_BLOCK, num_warps=4
            )
        else:
            g = torch.empty((0, w_down_c.shape[0]), device=hidden_states.device, dtype=torch.float32)

        ctx.save_for_backward(h_flat, m_flat, g, rstd_h, rstd_m, w_down_c, w_f_c, w_m_c)
        ctx.meta = (shape, hidden_states.dtype, message.dtype)
        return y.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h_flat, m_flat, g, rstd_h, rstd_m, w_down_c, w_f_c, w_m_c = ctx.saved_tensors
        shape, h_dtype, m_dtype = ctx.meta
        n_tokens, hidden = h_flat.shape
        n_elems = n_tokens * hidden
        dh = torch.empty((n_tokens, hidden), device=h_flat.device, dtype=h_dtype)
        dm = torch.empty((n_tokens, hidden), device=m_flat.device, dtype=m_dtype)
        if n_tokens > 0:
            dy_flat = grad_out.contiguous().view(n_tokens, hidden)
            g_f = g if g.dtype == w_f_c.dtype else g.to(w_f_c.dtype)
            g_m = g_f if w_m_c.dtype == w_f_c.dtype else g.to(w_m_c.dtype)
            f_pre = F.linear(g_f, w_f_c)
            m_pre = F.linear(g_m, w_m_c)

            df_pre = torch.empty((n_tokens, hidden), device=h_flat.device, dtype=w_f_c.dtype)
            dm_pre = torch.empty((n_tokens, hidden), device=h_flat.device, dtype=w_m_c.dtype)
            dh_dir = torch.empty((n_tokens, hidden), device=h_flat.device, dtype=torch.float32)
            dm_dir = torch.empty((n_tokens, hidden), device=h_flat.device, dtype=torch.float32)
            _msg_gate_apply_bwd_kernel[(triton.cdiv(n_elems, _MSG_GATE_ELEM_BLOCK),)](
                h_flat,
                m_flat,
                dy_flat,
                f_pre,
                m_pre,
                df_pre,
                dm_pre,
                dh_dir,
                dm_dir,
                n_elems,
                BLOCK=_MSG_GATE_ELEM_BLOCK,
                num_warps=4,
            )
            dg = torch.mm(df_pre, w_f_c).float() + torch.mm(dm_pre, w_m_c).float()
            dg_d = dg if dg.dtype == w_down_c.dtype else dg.to(w_down_c.dtype)
            d_nh_nm = torch.mm(dg_d, w_down_c)
            block_h = max(64, triton.next_power_of_2(hidden))
            num_warps = 8 if block_h >= 2048 else 4
            _msg_gate_norm_add_bwd_kernel[(n_tokens, 2)](
                h_flat,
                m_flat,
                d_nh_nm,
                dh_dir,
                dm_dir,
                rstd_h,
                rstd_m,
                dh,
                dm,
                n_tokens,
                hidden,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        return dh.view(shape), dm.view(shape), None, None, None, None


def fused_message_gate(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_message: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused ``Inkling2LoopMessageGate`` for frozen plain weights using cuBLAS GEMMs + fused norm/gate Triton kernels."""
    hidden = hidden_states.shape[-1]
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype == torch.float64
        or w_down.requires_grad
        or w_forget.requires_grad
        or w_message.requires_grad
        or hidden > 8192
    ):
        hf, mf = hidden_states.float(), message.float()
        nh = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
        nm = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
        gh = F.linear(torch.cat([nh, nm], dim=-1).to(w_down.dtype), w_down).float()
        fg = torch.tanh(F.linear(gh.to(w_forget.dtype), w_forget).float())
        mg = torch.tanh(F.linear(gh.to(w_message.dtype), w_message).float())
        return (1.0 - fg) * hf + mg * mf
    return _FusedMessageGate.apply(hidden_states, message, w_down, w_forget, w_message, float(eps))


# ---------------------------------------------------------------------------
# 2c. Fused 1-pass RMSNorm + output dtype cast (frozen weight)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_tokens", "hidden"])
def _rms_norm_cast_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_tokens,
    hidden,
    eps,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < hidden
    x = tl.load(x_ptr + row * hidden + offs_h, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs_h, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * hidden + offs_h, (x * rstd * w).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "hidden"])
def _rms_norm_cast_bwd_kernel(
    x_ptr,
    w_ptr,
    dz_ptr,
    rstd_ptr,
    dx_ptr,
    n_tokens,
    hidden,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < hidden
    x = tl.load(x_ptr + row * hidden + offs_h, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs_h, mask=mask, other=0.0).to(tl.float32)
    dz = tl.load(dz_ptr + row * hidden + offs_h, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    ds = dz * w
    coeff = (rstd * rstd * rstd / hidden) * tl.sum(ds * x, axis=0)
    dx = ds * rstd - x * coeff
    tl.store(dx_ptr + row * hidden + offs_h, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _RMSNormCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        shape = x.shape
        hidden = shape[-1]
        x_flat = x.contiguous().view(-1, hidden)
        w_c = weight.contiguous()
        n_tokens = x_flat.shape[0]
        out = torch.empty((n_tokens, hidden), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_tokens,), device=x.device, dtype=torch.float32)
        block_h = max(64, triton.next_power_of_2(hidden))
        num_warps = 8 if block_h >= 2048 else 4
        if n_tokens > 0:
            _rms_norm_cast_fwd_kernel[(n_tokens,)](
                x_flat, w_c, out, rstd, n_tokens, hidden, eps, BLOCK_H=block_h, num_warps=num_warps
            )
        ctx.save_for_backward(x_flat, w_c, rstd)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_flat, w_c, rstd = ctx.saved_tensors
        n_tokens, hidden = x_flat.shape
        dz_flat = grad_out.contiguous().view(n_tokens, hidden)
        dx = torch.empty_like(x_flat)
        block_h = max(64, triton.next_power_of_2(hidden))
        num_warps = 8 if block_h >= 2048 else 4
        if n_tokens > 0:
            _rms_norm_cast_bwd_kernel[(n_tokens,)](
                x_flat, w_c, dz_flat, rstd, dx, n_tokens, hidden, BLOCK_H=block_h, num_warps=num_warps
            )
        return dx.view(ctx.shape), None, None, None


def rms_norm_cast(x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """Fused 1-pass fp32 RMSNorm + ``out_dtype`` cast for frozen ``weight`` without casting ``weight`` or outputs."""
    hidden = x.shape[-1]
    if not x.is_cuda or weight.requires_grad or hidden > 8192:
        if weight.dtype != x.dtype:
            return F.rms_norm(x.float(), (hidden,), weight.float(), eps).to(out_dtype)
        return F.rms_norm(x, (hidden,), weight, eps).to(out_dtype)
    return _RMSNormCast.apply(x, weight, float(eps), out_dtype)


# ---------------------------------------------------------------------------
# 3. Fused [B, T, C] Short Causal Convolution (+ optional residual & rounding)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["seq_len", "channels"])
def _short_conv4_fwd_kernel(
    x_ptr,
    w_ptr,
    res_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    channels,
    inv_scale,
    HAS_RES: tl.constexpr,
    HAS_POS: tl.constexpr,
    ROUND_CONV_BF16: tl.constexpr,
    TILE_T: tl.constexpr,
    TILE_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_block = tl.program_id(1).to(tl.int64) * TILE_T
    c_offs = tl.program_id(2) * TILE_C + tl.arange(0, TILE_C)
    c_mask = c_offs < channels

    w0 = tl.load(w_ptr + c_offs * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + c_offs * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + c_offs * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + c_offs * 4 + 3, mask=c_mask, other=0.0).to(tl.float32) + 1.0

    base = b * seq_len * channels
    xm3 = tl.load(x_ptr + base + (t_block - 3) * channels + c_offs, mask=c_mask & (t_block >= 3), other=0.0).to(
        tl.float32
    )
    xm2 = tl.load(x_ptr + base + (t_block - 2) * channels + c_offs, mask=c_mask & (t_block >= 2), other=0.0).to(
        tl.float32
    )
    xm1 = tl.load(x_ptr + base + (t_block - 1) * channels + c_offs, mask=c_mask & (t_block >= 1), other=0.0).to(
        tl.float32
    )

    for dt in range(TILE_T):
        t = t_block + dt
        if t < seq_len:
            x0 = tl.load(x_ptr + base + t * channels + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            if HAS_POS:
                pos = tl.load(pos_ptr + t)
                acc = w3 * x0
                acc += tl.where(pos >= 1, w2 * xm1, 0.0)
                acc += tl.where(pos >= 2, w1 * xm2, 0.0)
                acc += tl.where(pos >= 3, w0 * xm3, 0.0)
            else:
                acc = w3 * x0 + w2 * xm1 + w1 * xm2 + w0 * xm3
            val = acc * inv_scale
            if ROUND_CONV_BF16:
                val = val.to(tl.bfloat16).to(tl.float32)
            if HAS_RES:
                r = tl.load(res_ptr + base + t * channels + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                val = val + r
            tl.store(out_ptr + base + t * channels + c_offs, val.to(out_ptr.dtype.element_ty), mask=c_mask)
            xm3 = xm2
            xm2 = xm1
            xm1 = x0


@triton.jit(do_not_specialize=["seq_len", "channels"])
def _short_conv4_bwd_kernel(
    dy_ptr,
    w_ptr,
    pos_ptr,
    dx_ptr,
    dres_ptr,
    seq_len,
    channels,
    inv_scale,
    HAS_POS: tl.constexpr,
    WRITE_DRES: tl.constexpr,
    TILE_T: tl.constexpr,
    TILE_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_block = tl.program_id(1).to(tl.int64) * TILE_T
    c_offs = tl.program_id(2) * TILE_C + tl.arange(0, TILE_C)
    c_mask = c_offs < channels

    w0 = tl.load(w_ptr + c_offs * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + c_offs * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + c_offs * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + c_offs * 4 + 3, mask=c_mask, other=0.0).to(tl.float32) + 1.0

    base = b * seq_len * channels
    t_end = tl.minimum(t_block + TILE_T, seq_len)

    dp1 = tl.load(dy_ptr + base + t_end * channels + c_offs, mask=c_mask & (t_end < seq_len), other=0.0).to(tl.float32)
    dp2 = tl.load(dy_ptr + base + (t_end + 1) * channels + c_offs, mask=c_mask & (t_end + 1 < seq_len), other=0.0).to(
        tl.float32
    )
    dp3 = tl.load(dy_ptr + base + (t_end + 2) * channels + c_offs, mask=c_mask & (t_end + 2 < seq_len), other=0.0).to(
        tl.float32
    )
    if HAS_POS:
        pp1 = tl.load(pos_ptr + t_end, mask=t_end < seq_len, other=0)
        pp2 = tl.load(pos_ptr + t_end + 1, mask=t_end + 1 < seq_len, other=0)
        pp3 = tl.load(pos_ptr + t_end + 2, mask=t_end + 2 < seq_len, other=0)

    count = t_end - t_block
    for step in range(TILE_T):
        if step < count:
            t = t_end - 1 - step
            d0 = tl.load(dy_ptr + base + t * channels + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            if WRITE_DRES:
                tl.store(dres_ptr + base + t * channels + c_offs, d0.to(dres_ptr.dtype.element_ty), mask=c_mask)
            if HAS_POS:
                acc = w3 * d0
                acc += tl.where(pp1 >= 1, w2 * dp1, 0.0)
                acc += tl.where(pp2 >= 2, w1 * dp2, 0.0)
                acc += tl.where(pp3 >= 3, w0 * dp3, 0.0)
                p0 = tl.load(pos_ptr + t)
                pp3 = pp2
                pp2 = pp1
                pp1 = p0
            else:
                acc = w3 * d0 + w2 * dp1 + w1 * dp2 + w0 * dp3
            dx = acc * inv_scale
            tl.store(dx_ptr + base + t * channels + c_offs, dx.to(dx_ptr.dtype.element_ty), mask=c_mask)
            dp3 = dp2
            dp2 = dp1
            dp1 = d0


def _short_conv4_dw(
    x: torch.Tensor, dy: torch.Tensor, inv_scale: float, pos: torch.Tensor | None, weight_dtype: torch.dtype
) -> torch.Tensor:
    seq_len = x.shape[1]
    xf, dyf = x.float(), dy.float()
    dw_cols = []
    for lag in (3, 2, 1, 0):
        if lag == 0:
            term = (dyf * xf).sum(dim=(0, 1))
        elif lag < seq_len:
            src = xf[:, :-lag]
            dst = dyf[:, lag:]
            if pos is not None:
                valid = (pos[lag:] >= lag).float().view(1, -1, 1)
                dst = dst * valid
            term = (dst * src).sum(dim=(0, 1))
        else:
            term = torch.zeros(x.shape[2], device=x.device, dtype=torch.float32)
        dw_cols.append(term * inv_scale)
    return torch.stack(dw_cols, dim=-1).to(weight_dtype)


class _ShortConv4(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight_2d: torch.Tensor,
        residual: torch.Tensor | None,
        pos_1d: torch.Tensor | None,
        out_dtype: torch.dtype,
        round_conv_bf16: bool,
    ) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        x_c = x.contiguous()
        w_c = weight_2d.contiguous()
        has_res = residual is not None
        res_c = residual.contiguous() if has_res else x_c
        has_pos = pos_1d is not None
        pos_c = pos_1d.contiguous() if has_pos else x_c
        out = torch.empty((batch, seq_len, channels), device=x.device, dtype=out_dtype)
        inv_scale = 1.0 / math.sqrt(_CONV_KERNEL_SIZE + 1)
        if batch > 0 and seq_len > 0:
            grid = (batch, triton.cdiv(seq_len, _CONV_TILE_T), triton.cdiv(channels, _CONV_TILE_C))
            _short_conv4_fwd_kernel[grid](
                x_c,
                w_c,
                res_c,
                pos_c,
                out,
                seq_len,
                channels,
                inv_scale,
                HAS_RES=has_res,
                HAS_POS=has_pos,
                ROUND_CONV_BF16=round_conv_bf16,
                TILE_T=_CONV_TILE_T,
                TILE_C=_CONV_TILE_C,
            )
        save_x = x_c if weight_2d.requires_grad else None
        ctx.save_for_backward(w_c, pos_1d if has_pos else None, save_x)
        ctx.meta = (inv_scale, x.dtype, residual.dtype if has_res else None, weight_2d.dtype)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        w_c, pos_c, x_c = ctx.saved_tensors
        inv_scale, x_dtype, res_dtype, w_dtype = ctx.meta
        dy_c = grad_out.contiguous()
        batch, seq_len, channels = dy_c.shape
        dx = torch.empty((batch, seq_len, channels), device=dy_c.device, dtype=x_dtype)
        has_pos = pos_c is not None
        pos_arg = pos_c if has_pos else dy_c
        need_dres = res_dtype is not None and ctx.needs_input_grad[2]
        write_dres = need_dres and res_dtype != dy_c.dtype
        dres = torch.empty((batch, seq_len, channels), device=dy_c.device, dtype=res_dtype) if write_dres else None
        dres_arg = dres if write_dres else dx
        if batch > 0 and seq_len > 0:
            grid = (batch, triton.cdiv(seq_len, _CONV_TILE_T), triton.cdiv(channels, _CONV_TILE_C))
            _short_conv4_bwd_kernel[grid](
                dy_c,
                w_c,
                pos_arg,
                dx,
                dres_arg,
                seq_len,
                channels,
                inv_scale,
                HAS_POS=has_pos,
                WRITE_DRES=write_dres,
                TILE_T=_CONV_TILE_T,
                TILE_C=_CONV_TILE_C,
            )
        dw = _short_conv4_dw(x_c, dy_c, inv_scale, pos_c, w_dtype) if ctx.needs_input_grad[1] else None
        if need_dres and not write_dres:
            dres = grad_out
        return dx, dw, dres, None, None, None


def short_conv4_residual(
    x: torch.Tensor,
    weight_2d: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    position_ids_1d: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    round_conv_bf16: bool = False,
) -> torch.Tensor:
    """Fused 4-tap causal depthwise conv + residual + ``1/sqrt(5)`` directly in ``[B, T, C]`` layout."""
    return _ShortConv4.apply(
        x,
        weight_2d,
        residual,
        position_ids_1d,
        x.dtype if out_dtype is None else out_dtype,
        round_conv_bf16,
    )


# ---------------------------------------------------------------------------
# 4. Fused [B, T, H, D] Dynamic Short Causal Convolution (K = 4)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["seq_len"])
def _dyn_short_conv4_fwd_kernel(
    x_ptr,
    dyn_w_ptr,
    static_w_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    num_heads,
    head_dim,
    inv_scale,
    HAS_POS: tl.constexpr,
    TILE_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    t_block = tl.program_id(1).to(tl.int64) * TILE_T
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    c_total = num_heads * head_dim
    c_offs = h * head_dim + d_offs
    sw0 = tl.load(static_w_ptr + 0 * c_total + c_offs, mask=d_mask, other=0.0).to(tl.float32) + 1.0
    sw1 = tl.load(static_w_ptr + 1 * c_total + c_offs, mask=d_mask, other=0.0).to(tl.float32)
    sw2 = tl.load(static_w_ptr + 2 * c_total + c_offs, mask=d_mask, other=0.0).to(tl.float32)
    sw3 = tl.load(static_w_ptr + 3 * c_total + c_offs, mask=d_mask, other=0.0).to(tl.float32)

    x_base = b * seq_len * c_total + h * head_dim
    dw_base = b * seq_len * num_heads * 4 + h * 4

    xm3 = tl.load(x_ptr + x_base + (t_block - 3) * c_total + d_offs, mask=d_mask & (t_block >= 3), other=0.0).to(
        tl.float32
    )
    xm2 = tl.load(x_ptr + x_base + (t_block - 2) * c_total + d_offs, mask=d_mask & (t_block >= 2), other=0.0).to(
        tl.float32
    )
    xm1 = tl.load(x_ptr + x_base + (t_block - 1) * c_total + d_offs, mask=d_mask & (t_block >= 1), other=0.0).to(
        tl.float32
    )

    for dt in range(TILE_T):
        t = t_block + dt
        if t < seq_len:
            x0 = tl.load(x_ptr + x_base + t * c_total + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dw_t = dw_base + t * num_heads * 4
            dw0 = tl.load(dyn_w_ptr + dw_t + 0).to(tl.float32)
            dw1 = tl.load(dyn_w_ptr + dw_t + 1).to(tl.float32)
            dw2 = tl.load(dyn_w_ptr + dw_t + 2).to(tl.float32)
            dw3 = tl.load(dyn_w_ptr + dw_t + 3).to(tl.float32)
            acc = (sw0 + dw0) * x0
            if HAS_POS:
                pos = tl.load(pos_ptr + t)
                acc += tl.where(pos >= 1, (sw1 + dw1) * xm1, 0.0)
                acc += tl.where(pos >= 2, (sw2 + dw2) * xm2, 0.0)
                acc += tl.where(pos >= 3, (sw3 + dw3) * xm3, 0.0)
            else:
                acc += (sw1 + dw1) * xm1 + (sw2 + dw2) * xm2 + (sw3 + dw3) * xm3
            out = acc * inv_scale
            tl.store(out_ptr + x_base + t * c_total + d_offs, out.to(out_ptr.dtype.element_ty), mask=d_mask)
            xm3 = xm2
            xm2 = xm1
            xm1 = x0


@triton.jit(do_not_specialize=["seq_len"])
def _dyn_short_conv4_bwd_kernel(
    x_ptr,
    dy_ptr,
    dyn_w_ptr,
    static_w_ptr,
    pos_ptr,
    dx_ptr,
    ddyn_w_ptr,
    seq_len,
    num_heads,
    head_dim,
    inv_scale,
    HAS_POS: tl.constexpr,
    TILE_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    t_block = tl.program_id(1).to(tl.int64) * TILE_T
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    c_total = num_heads * head_dim
    c_offs = h * head_dim + d_offs
    sw0 = tl.load(static_w_ptr + 0 * c_total + c_offs, mask=d_mask, other=0.0).to(tl.float32) + 1.0
    sw1 = tl.load(static_w_ptr + 1 * c_total + c_offs, mask=d_mask, other=0.0).to(tl.float32)
    sw2 = tl.load(static_w_ptr + 2 * c_total + c_offs, mask=d_mask, other=0.0).to(tl.float32)
    sw3 = tl.load(static_w_ptr + 3 * c_total + c_offs, mask=d_mask, other=0.0).to(tl.float32)

    x_base = b * seq_len * c_total + h * head_dim
    dw_base = b * seq_len * num_heads * 4 + h * 4

    xm3 = tl.load(x_ptr + x_base + (t_block - 3) * c_total + d_offs, mask=d_mask & (t_block >= 3), other=0.0).to(
        tl.float32
    )
    xm2 = tl.load(x_ptr + x_base + (t_block - 2) * c_total + d_offs, mask=d_mask & (t_block >= 2), other=0.0).to(
        tl.float32
    )
    xm1 = tl.load(x_ptr + x_base + (t_block - 1) * c_total + d_offs, mask=d_mask & (t_block >= 1), other=0.0).to(
        tl.float32
    )

    for dt in range(TILE_T):
        t = t_block + dt
        if t < seq_len:
            x0 = tl.load(x_ptr + x_base + t * c_total + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dy0 = tl.load(dy_ptr + x_base + t * c_total + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dy0_s = dy0 * inv_scale
            dw_t = dw_base + t * num_heads * 4
            g0 = tl.sum(dy0_s * x0, axis=0)
            g1 = tl.sum(dy0_s * xm1, axis=0)
            g2 = tl.sum(dy0_s * xm2, axis=0)
            g3 = tl.sum(dy0_s * xm3, axis=0)
            if HAS_POS:
                pos_t = tl.load(pos_ptr + t)
                g1 = tl.where(pos_t >= 1, g1, 0.0)
                g2 = tl.where(pos_t >= 2, g2, 0.0)
                g3 = tl.where(pos_t >= 3, g3, 0.0)
            tl.store(ddyn_w_ptr + dw_t + 0, g0.to(ddyn_w_ptr.dtype.element_ty))
            tl.store(ddyn_w_ptr + dw_t + 1, g1.to(ddyn_w_ptr.dtype.element_ty))
            tl.store(ddyn_w_ptr + dw_t + 2, g2.to(ddyn_w_ptr.dtype.element_ty))
            tl.store(ddyn_w_ptr + dw_t + 3, g3.to(ddyn_w_ptr.dtype.element_ty))

            dw0_t = tl.load(dyn_w_ptr + dw_t + 0).to(tl.float32)
            dx_acc = (sw0 + dw0_t) * dy0
            if t + 1 < seq_len:
                dy1 = tl.load(dy_ptr + x_base + (t + 1) * c_total + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dw1_p1 = tl.load(dyn_w_ptr + dw_t + num_heads * 4 + 1).to(tl.float32)
                term1 = (sw1 + dw1_p1) * dy1
                if HAS_POS:
                    term1 = tl.where(tl.load(pos_ptr + t + 1) >= 1, term1, 0.0)
                dx_acc += term1
            if t + 2 < seq_len:
                dy2 = tl.load(dy_ptr + x_base + (t + 2) * c_total + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dw2_p2 = tl.load(dyn_w_ptr + dw_t + 2 * num_heads * 4 + 2).to(tl.float32)
                term2 = (sw2 + dw2_p2) * dy2
                if HAS_POS:
                    term2 = tl.where(tl.load(pos_ptr + t + 2) >= 2, term2, 0.0)
                dx_acc += term2
            if t + 3 < seq_len:
                dy3 = tl.load(dy_ptr + x_base + (t + 3) * c_total + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dw3_p3 = tl.load(dyn_w_ptr + dw_t + 3 * num_heads * 4 + 3).to(tl.float32)
                term3 = (sw3 + dw3_p3) * dy3
                if HAS_POS:
                    term3 = tl.where(tl.load(pos_ptr + t + 3) >= 3, term3, 0.0)
                dx_acc += term3
            tl.store(
                dx_ptr + x_base + t * c_total + d_offs, (dx_acc * inv_scale).to(dx_ptr.dtype.element_ty), mask=d_mask
            )

            xm3 = xm2
            xm2 = xm1
            xm1 = x0


def _dyn_short_conv4_dstatic(
    x: torch.Tensor, dy: torch.Tensor, inv_scale: float, pos: torch.Tensor | None, sw_dtype: torch.dtype
) -> torch.Tensor:
    seq_len = x.shape[1]
    xf, dyf = x.float(), dy.float()
    rows = []
    for lag in range(_CONV_KERNEL_SIZE):
        if lag == 0:
            term = (dyf * xf).sum(dim=(0, 1))
        elif lag < seq_len:
            src = xf[:, :-lag]
            dst = dyf[:, lag:]
            if pos is not None:
                dst = dst * (pos[lag:] >= lag).float().view(1, -1, 1)
            term = (dst * src).sum(dim=(0, 1))
        else:
            term = torch.zeros(x.shape[2], device=x.device, dtype=torch.float32)
        rows.append(term * inv_scale)
    return torch.stack(rows, dim=0).to(sw_dtype)


class _DynamicShortConv4(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dyn_weights: torch.Tensor,
        static_weight: torch.Tensor,
        num_heads: int,
        pos_1d: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        head_dim = channels // num_heads
        x_c = x.contiguous()
        dw_c = dyn_weights.contiguous().view(batch, seq_len, num_heads, _CONV_KERNEL_SIZE)
        sw_c = static_weight.contiguous()
        has_pos = pos_1d is not None
        pos_c = pos_1d.contiguous() if has_pos else x_c
        out = torch.empty_like(x_c)
        inv_scale = 1.0 / math.sqrt(2 * _CONV_KERNEL_SIZE + 1)
        block_d = triton.next_power_of_2(head_dim)
        if batch > 0 and seq_len > 0:
            grid = (batch * num_heads, triton.cdiv(seq_len, _CONV_TILE_T))
            _dyn_short_conv4_fwd_kernel[grid](
                x_c,
                dw_c,
                sw_c,
                pos_c,
                out,
                seq_len,
                num_heads,
                head_dim,
                inv_scale,
                HAS_POS=has_pos,
                TILE_T=_CONV_TILE_T,
                BLOCK_D=block_d,
            )
        ctx.save_for_backward(x_c, dw_c, sw_c, pos_1d if has_pos else None)
        ctx.meta = (num_heads, head_dim, inv_scale, dyn_weights.shape, static_weight.dtype)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, dw_c, sw_c, pos_c = ctx.saved_tensors
        num_heads, head_dim, inv_scale, dw_shape, sw_dtype = ctx.meta
        dy_c = grad_out.contiguous()
        batch, seq_len, _ = dy_c.shape
        dx = torch.empty_like(x_c)
        ddyn_w = torch.empty_like(dw_c)
        has_pos = pos_c is not None
        pos_arg = pos_c if has_pos else dy_c
        block_d = triton.next_power_of_2(head_dim)
        if batch > 0 and seq_len > 0:
            grid = (batch * num_heads, triton.cdiv(seq_len, _CONV_TILE_T))
            _dyn_short_conv4_bwd_kernel[grid](
                x_c,
                dy_c,
                dw_c,
                sw_c,
                pos_arg,
                dx,
                ddyn_w,
                seq_len,
                num_heads,
                head_dim,
                inv_scale,
                HAS_POS=has_pos,
                TILE_T=_CONV_TILE_T,
                BLOCK_D=block_d,
            )
        dsw = _dyn_short_conv4_dstatic(x_c, dy_c, inv_scale, pos_c, sw_dtype) if ctx.needs_input_grad[2] else None
        return dx, ddyn_w.view(dw_shape), dsw, None, None


def dynamic_short_conv4(
    x: torch.Tensor,
    dyn_weights: torch.Tensor,
    static_weight: torch.Tensor,
    num_heads: int,
    *,
    position_ids_1d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused 4-tap per-token dynamic short convolution directly in ``[B, T, C]`` layout."""
    return _DynamicShortConv4.apply(x, dyn_weights, static_weight, num_heads, position_ids_1d)


# ---------------------------------------------------------------------------
# 5. Fused ScaledL2Clip (+ optional LogScale + optional [B,T,H,D]->[B,H,T,D])
# ---------------------------------------------------------------------------


def _head_tile_t(block_d: int) -> int:
    return 16 if block_d <= 32 else 4


@triton.jit(do_not_specialize=["seq_len", "pos_stride_b"])
def _scaled_l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    num_heads,
    head_dim,
    pos_stride_b,
    threshold,
    log_alpha,
    inv_n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    TRANSPOSE_BHTD: tl.constexpr,
    TILE_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_offs = tl.program_id(1).to(tl.int64) * TILE_T + tl.arange(0, TILE_T)
    h = tl.program_id(2).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < head_dim
    mask = t_mask[:, None] & d_mask[None, :]

    bt_offs = b * seq_len + t_offs[:, None]
    in_off = (bt_offs * num_heads + h) * head_dim + d_offs[None, :]
    x = tl.load(x_ptr + in_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        s = tl.load(scale_ptr + h * head_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        u = x * s[None, :]
    else:
        u = x
    norm = tl.sqrt(tl.sum(u * u, axis=1))
    factor = tl.minimum(threshold / (norm + _L2_CLIP_EPS), 1.0)
    out = (u * factor[:, None]).to(out_ptr.dtype.element_ty)
    if HAS_LOG_SCALE:
        pos = tl.load(pos_ptr + b * pos_stride_b + t_offs, mask=t_mask, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
        tau = 1.0 + log_alpha * tl.log(ratio)
        out = (out.to(tl.float32) * tau[:, None]).to(out_ptr.dtype.element_ty)

    out_off = (
        ((b * num_heads + h) * seq_len + t_offs[:, None]) * head_dim + d_offs[None, :] if TRANSPOSE_BHTD else in_off
    )
    tl.store(out_ptr + out_off, out, mask=mask)


@triton.jit(do_not_specialize=["seq_len", "pos_stride_b"])
def _scaled_l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    dy_ptr,
    dx_ptr,
    du_out_ptr,
    seq_len,
    num_heads,
    head_dim,
    pos_stride_b,
    threshold,
    log_alpha,
    inv_n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    TRANSPOSE_BHTD: tl.constexpr,
    SAVE_DU: tl.constexpr,
    TILE_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_offs = tl.program_id(1).to(tl.int64) * TILE_T + tl.arange(0, TILE_T)
    h = tl.program_id(2).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < head_dim
    mask = t_mask[:, None] & d_mask[None, :]

    bt_offs = b * seq_len + t_offs[:, None]
    in_off = (bt_offs * num_heads + h) * head_dim + d_offs[None, :]
    out_off = (
        ((b * num_heads + h) * seq_len + t_offs[:, None]) * head_dim + d_offs[None, :] if TRANSPOSE_BHTD else in_off
    )

    x = tl.load(x_ptr + in_off, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + out_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_LOG_SCALE:
        pos = tl.load(pos_ptr + b * pos_stride_b + t_offs, mask=t_mask, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
        tau = 1.0 + log_alpha * tl.log(ratio)
        dy = dy * tau[:, None]

    if HAS_SCALE:
        s = tl.load(scale_ptr + h * head_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        u = x * s[None, :]
    else:
        u = x

    norm = tl.sqrt(tl.sum(u * u, axis=1))
    raw_factor = threshold / (norm + _L2_CLIP_EPS)
    clipped = raw_factor < 1.0
    dy_dot_u = tl.sum(dy * u, axis=1)
    inv_denom = tl.where(clipped, raw_factor / (norm * (norm + _L2_CLIP_EPS)), 0.0)
    du = tl.where(clipped[:, None], raw_factor[:, None] * dy - (inv_denom * dy_dot_u)[:, None] * u, dy)

    if SAVE_DU:
        tl.store(du_out_ptr + in_off, du, mask=mask)
    dx = du * s[None, :] if HAS_SCALE else du
    tl.store(dx_ptr + in_off, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _ScaledL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        pos: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_n_floor: float,
        transpose_bhtd: bool,
    ) -> torch.Tensor:
        batch, seq_len, num_heads, head_dim = x.shape
        x_c = x.contiguous()
        has_scale = scale is not None
        scale_c = scale.contiguous() if has_scale else x_c
        has_log = log_alpha != 0.0 and pos is not None
        pos_c = pos.contiguous() if has_log else x_c
        pos_stride_b = (pos_c.stride(0) if pos_c.shape[0] > 1 else 0) if has_log else 0

        out_shape = (batch, num_heads, seq_len, head_dim) if transpose_bhtd else (batch, seq_len, num_heads, head_dim)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        block_d = triton.next_power_of_2(head_dim)
        tile_t = _head_tile_t(block_d)
        if batch > 0 and seq_len > 0:
            _scaled_l2_clip_fwd_kernel[(batch, triton.cdiv(seq_len, tile_t), num_heads)](
                x_c,
                scale_c,
                pos_c,
                out,
                seq_len,
                num_heads,
                head_dim,
                pos_stride_b,
                threshold,
                log_alpha,
                1.0 / log_n_floor,
                HAS_SCALE=has_scale,
                HAS_LOG_SCALE=has_log,
                TRANSPOSE_BHTD=transpose_bhtd,
                TILE_T=tile_t,
                BLOCK_D=block_d,
            )
        ctx.save_for_backward(x_c, scale_c if has_scale else None, pos_c if has_log else None)
        ctx.meta = (threshold, log_alpha, log_n_floor, transpose_bhtd, pos_stride_b)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, scale_c, pos_c = ctx.saved_tensors
        threshold, log_alpha, log_n_floor, transpose_bhtd, pos_stride_b = ctx.meta
        batch, seq_len, num_heads, head_dim = x_c.shape
        dy_c = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        has_scale = scale_c is not None
        has_log = pos_c is not None
        need_ds = has_scale and ctx.needs_input_grad[1]
        du_out = torch.empty(x_c.shape, device=x_c.device, dtype=torch.float32) if need_ds else dx
        block_d = triton.next_power_of_2(head_dim)
        tile_t = _head_tile_t(block_d)
        if batch > 0 and seq_len > 0:
            _scaled_l2_clip_bwd_kernel[(batch, triton.cdiv(seq_len, tile_t), num_heads)](
                x_c,
                scale_c if has_scale else x_c,
                pos_c if has_log else x_c,
                dy_c,
                dx,
                du_out,
                seq_len,
                num_heads,
                head_dim,
                pos_stride_b,
                threshold,
                log_alpha,
                1.0 / log_n_floor,
                HAS_SCALE=has_scale,
                HAS_LOG_SCALE=has_log,
                TRANSPOSE_BHTD=transpose_bhtd,
                SAVE_DU=need_ds,
                TILE_T=tile_t,
                BLOCK_D=block_d,
            )
        dscale = (du_out * x_c.float()).sum(dim=(0, 1)).to(scale_c.dtype) if need_ds else None
        return dx, dscale, None, None, None, None, None


def scaled_l2_clip(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    *,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 128000.0,
    transpose_bhtd: bool = True,
) -> torch.Tensor:
    """Fused per-head scale, L2 norm clip, optional log position scale, and optional ``[B,T,H,D]->[B,H,T,D]``."""
    return _ScaledL2Clip.apply(
        x, scale, position_ids, float(threshold), float(log_scaling_alpha), float(log_scaling_n_floor), transpose_bhtd
    )


# ---------------------------------------------------------------------------
# 6. Fused Unweighted RMSNorm + [B, T, H, D] -> [B, H, T, D] (2D tiled)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["seq_len"])
def _unweighted_rms_norm_t_fwd_kernel(
    x_ptr,
    out_ptr,
    rstd_ptr,
    seq_len,
    num_heads,
    head_dim,
    eps,
    TILE_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_offs = tl.program_id(1).to(tl.int64) * TILE_T + tl.arange(0, TILE_T)
    h = tl.program_id(2).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < head_dim
    mask = t_mask[:, None] & d_mask[None, :]

    bt_offs = b * seq_len + t_offs
    in_off = (bt_offs[:, None] * num_heads + h) * head_dim + d_offs[None, :]
    x = tl.load(x_ptr + in_off, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / head_dim + eps)
    tl.store(rstd_ptr + bt_offs * num_heads + h, rstd, mask=t_mask)
    out_off = ((b * num_heads + h) * seq_len + t_offs[:, None]) * head_dim + d_offs[None, :]
    tl.store(out_ptr + out_off, (x * rstd[:, None]).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["seq_len"])
def _unweighted_rms_norm_t_bwd_kernel(
    x_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    seq_len,
    num_heads,
    head_dim,
    TILE_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_offs = tl.program_id(1).to(tl.int64) * TILE_T + tl.arange(0, TILE_T)
    h = tl.program_id(2).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < head_dim
    mask = t_mask[:, None] & d_mask[None, :]

    bt_offs = b * seq_len + t_offs
    in_off = (bt_offs[:, None] * num_heads + h) * head_dim + d_offs[None, :]
    out_off = ((b * num_heads + h) * seq_len + t_offs[:, None]) * head_dim + d_offs[None, :]
    x = tl.load(x_ptr + in_off, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + out_off, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + bt_offs * num_heads + h, mask=t_mask, other=0.0)
    coeff = (rstd * rstd * rstd / head_dim) * tl.sum(dy * x, axis=1)
    dx = dy * rstd[:, None] - x * coeff[:, None]
    tl.store(dx_ptr + in_off, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _UnweightedRMSNormTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        batch, seq_len, num_heads, head_dim = x.shape
        x_c = x.contiguous()
        out = torch.empty((batch, num_heads, seq_len, head_dim), device=x.device, dtype=x.dtype)
        rstd = torch.empty((batch * seq_len, num_heads), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(head_dim)
        tile_t = _head_tile_t(block_d)
        if batch > 0 and seq_len > 0:
            _unweighted_rms_norm_t_fwd_kernel[(batch, triton.cdiv(seq_len, tile_t), num_heads)](
                x_c, out, rstd, seq_len, num_heads, head_dim, eps, TILE_T=tile_t, BLOCK_D=block_d
            )
        ctx.save_for_backward(x_c, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, rstd = ctx.saved_tensors
        batch, seq_len, num_heads, head_dim = x_c.shape
        dy_c = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        block_d = triton.next_power_of_2(head_dim)
        tile_t = _head_tile_t(block_d)
        if batch > 0 and seq_len > 0:
            _unweighted_rms_norm_t_bwd_kernel[(batch, triton.cdiv(seq_len, tile_t), num_heads)](
                x_c, rstd, dy_c, dx, seq_len, num_heads, head_dim, TILE_T=tile_t, BLOCK_D=block_d
            )
        return dx, None


def unweighted_rms_norm_transpose(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused ``Inkling2UnweightedRMSNorm`` + ``transpose(1, 2).contiguous()`` on ``[B, T, H, D]``."""
    return _UnweightedRMSNormTranspose.apply(x, float(eps))


# ---------------------------------------------------------------------------
# 7. Fused Sink-Scale + Sigmoid Output Gate + [B, H, T, D] -> [B, T, H*D]
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["seq_len"])
def _sink_gate_t_fwd_kernel(
    flex_out_ptr,
    lse_ptr,
    sinks_ptr,
    gate_ptr,
    out_ptr,
    seq_len,
    num_heads,
    head_dim,
    TILE_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_offs = tl.program_id(1).to(tl.int64) * TILE_T + tl.arange(0, TILE_T)
    h = tl.program_id(2).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < head_dim
    mask = t_mask[:, None] & d_mask[None, :]

    bt_offs = b * seq_len + t_offs
    bht = (b * num_heads + h) * seq_len + t_offs
    lse = tl.load(lse_ptr + bht, mask=t_mask, other=0.0).to(tl.float32)
    sink = tl.load(sinks_ptr + bt_offs * num_heads + h, mask=t_mask, other=0.0).to(tl.float32)
    sink_share = tl.sigmoid(lse - sink)

    flex_off = bht[:, None] * head_dim + d_offs[None, :]
    out_off = (bt_offs[:, None] * num_heads + h) * head_dim + d_offs[None, :]

    y = tl.load(flex_out_ptr + flex_off, mask=mask, other=0.0).to(tl.float32)
    sunk = (y * sink_share[:, None]).to(out_ptr.dtype.element_ty).to(tl.float32)
    gate_logit = tl.load(gate_ptr + out_off, mask=mask, other=0.0).to(tl.float32)
    gated = sunk * tl.sigmoid(gate_logit)
    tl.store(out_ptr + out_off, gated.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["seq_len"])
def _sink_gate_t_bwd_kernel(
    flex_out_ptr,
    lse_ptr,
    sinks_ptr,
    gate_ptr,
    dout_ptr,
    dflex_ptr,
    dlse_ptr,
    dsinks_ptr,
    dgate_ptr,
    seq_len,
    num_heads,
    head_dim,
    TILE_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_offs = tl.program_id(1).to(tl.int64) * TILE_T + tl.arange(0, TILE_T)
    h = tl.program_id(2).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < head_dim
    mask = t_mask[:, None] & d_mask[None, :]

    bt_offs = b * seq_len + t_offs
    bht = (b * num_heads + h) * seq_len + t_offs
    lse = tl.load(lse_ptr + bht, mask=t_mask, other=0.0).to(tl.float32)
    sink = tl.load(sinks_ptr + bt_offs * num_heads + h, mask=t_mask, other=0.0).to(tl.float32)
    sink_share = tl.sigmoid(lse - sink)

    flex_off = bht[:, None] * head_dim + d_offs[None, :]
    out_off = (bt_offs[:, None] * num_heads + h) * head_dim + d_offs[None, :]

    y = tl.load(flex_out_ptr + flex_off, mask=mask, other=0.0).to(tl.float32)
    sunk = (y * sink_share[:, None]).to(dout_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.sigmoid(tl.load(gate_ptr + out_off, mask=mask, other=0.0).to(tl.float32))
    dout = tl.load(dout_ptr + out_off, mask=mask, other=0.0).to(tl.float32)

    d_sunk = dout * gate
    d_gate = dout * sunk * gate * (1.0 - gate)
    d_flex = d_sunk * sink_share[:, None]
    d_share = tl.sum(d_sunk * y, axis=1)
    d_diff = tl.where(sink_share > 0.0, d_share * sink_share * (1.0 - sink_share), 0.0)

    tl.store(dflex_ptr + flex_off, d_flex.to(dflex_ptr.dtype.element_ty), mask=mask)
    tl.store(dgate_ptr + out_off, d_gate.to(dgate_ptr.dtype.element_ty), mask=mask)
    tl.store(dlse_ptr + bht, d_diff, mask=t_mask)
    tl.store(dsinks_ptr + bt_offs * num_heads + h, (-d_diff).to(dsinks_ptr.dtype.element_ty), mask=t_mask)


class _SinkGateTranspose(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        flex_out: torch.Tensor,
        lse: torch.Tensor,
        sinks: torch.Tensor,
        gate_logits: torch.Tensor,
    ) -> torch.Tensor:
        batch, num_heads, seq_len, head_dim = flex_out.shape
        flex_c = flex_out.contiguous()
        lse_c = lse.contiguous()
        sinks_c = sinks.contiguous()
        gate_c = gate_logits.contiguous()
        out = torch.empty((batch, seq_len, num_heads * head_dim), device=flex_out.device, dtype=flex_out.dtype)
        block_d = triton.next_power_of_2(head_dim)
        tile_t = _head_tile_t(block_d)
        if batch > 0 and seq_len > 0:
            _sink_gate_t_fwd_kernel[(batch, triton.cdiv(seq_len, tile_t), num_heads)](
                flex_c, lse_c, sinks_c, gate_c, out, seq_len, num_heads, head_dim, TILE_T=tile_t, BLOCK_D=block_d
            )
        ctx.save_for_backward(flex_c, lse_c, sinks_c, gate_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        flex_c, lse_c, sinks_c, gate_c = ctx.saved_tensors
        batch, num_heads, seq_len, head_dim = flex_c.shape
        dout_c = grad_out.contiguous()
        dflex = torch.empty_like(flex_c)
        dlse = torch.empty_like(lse_c)
        dsinks = torch.empty_like(sinks_c)
        dgate = torch.empty_like(gate_c)
        block_d = triton.next_power_of_2(head_dim)
        tile_t = _head_tile_t(block_d)
        if batch > 0 and seq_len > 0:
            _sink_gate_t_bwd_kernel[(batch, triton.cdiv(seq_len, tile_t), num_heads)](
                flex_c,
                lse_c,
                sinks_c,
                gate_c,
                dout_c,
                dflex,
                dlse,
                dsinks,
                dgate,
                seq_len,
                num_heads,
                head_dim,
                TILE_T=tile_t,
                BLOCK_D=block_d,
            )
        return dflex, dlse, dsinks, dgate


def sink_gate_transpose(
    flex_out: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    """Fused sink scaling + sigmoid output gate + ``[B, H, T, D] -> [B, T, H*D]`` layout transpose."""
    return _SinkGateTranspose.apply(flex_out, lse, sinks, gate_logits)


# ---------------------------------------------------------------------------
# 8. Collapsed Graph-Safe EP1 Frozen-Expert Adjoint MoE
# ---------------------------------------------------------------------------


def _sort_routing_ep1_no_assert(
    experts: torch.Tensor, weights: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """3-kernel counting sort at ``ep_size=1`` without ``torch._assert_async`` so whole-backbone CUDA Graph capture
    succeeds. ``topk`` over ``[0, num_experts)`` guarantees every id is local."""
    n_rows, top_k = experts.shape
    device = experts.device
    k_pad = triton.next_power_of_2(top_k)
    rows = _BLOCK_SLOTS // k_pad
    e_pad = max(2, triton.next_power_of_2(num_experts))
    n_blocks = triton.cdiv(n_rows, rows)
    n_valid = n_rows * top_k
    experts_c, weights_c = experts.contiguous(), weights.contiguous()
    hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
    shift = torch.empty_like(hist)
    offs = torch.empty(num_experts, dtype=torch.int32, device=device)
    ok = torch.empty(1, dtype=torch.int32, device=device)
    dest = torch.empty(n_valid, dtype=torch.int32, device=device)
    sorted_token_idx = torch.empty(n_valid, dtype=torch.long, device=device)
    sorted_weights = torch.empty(n_valid, dtype=weights_c.dtype, device=device)
    sorted_expert_ids = torch.empty(n_valid, dtype=experts_c.dtype, device=device)
    inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
    block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
    if n_rows > 0:
        _histogram_kernel[(n_blocks,)](experts_c, hist, n_rows, num_experts, **block)
        _scan_kernel[(1,)](
            hist, offs, shift, ok, n_blocks, num_experts, n_valid, E_PAD=e_pad, CHUNK=max(1, _SCAN_TILE // e_pad)
        )
        _place_kernel[(n_blocks,)](
            experts_c,
            weights_c,
            shift,
            dest,
            sorted_token_idx,
            sorted_weights,
            sorted_expert_ids,
            inv_map,
            n_rows,
            num_experts,
            n_valid,
            LANE_BITS=_LANE_BITS,
            **block,
        )
    else:
        offs.zero_()
    return sorted_token_idx, sorted_weights, offs, inv_map, dest


def _can_use_grouped_mm(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> bool:
    if not supports_grouped_mm() or x.dtype != torch.bfloat16:
        return False
    elem = x.element_size()
    hidden = x.shape[-1]
    inter = w2.shape[1]
    return (hidden * elem) % GROUPED_MM_STRIDE_ALIGNMENT_BYTES == 0 and (
        inter * elem
    ) % GROUPED_MM_STRIDE_ALIGNMENT_BYTES == 0


@triton.jit(
    do_not_specialize=[
        "hidden_k",
        "out_n",
        "m_workers",
        "stride_am",
        "stride_ak",
        "stride_be",
        "stride_bk",
        "stride_bn",
    ]
)
def _triton_grouped_mm_kernel(
    a_ptr,
    b_ptr,
    offs_ptr,
    out_ptr,
    hidden_k,
    out_n,
    m_workers,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    IS_FP32: tl.constexpr,
    INPUT_PREC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Sync-free M-parallel grouped GEMM ``out[start:end] = a[start:end] @ b[e]`` for SM89/fp32 (CUDA Graph safe)."""
    pid0 = tl.program_id(0).to(tl.int64)
    e = pid0 // m_workers
    m_worker = pid0 % m_workers
    n0 = tl.program_id(1).to(tl.int64) * BLOCK_N
    prev_e = tl.where(e > 0, e - 1, 0)
    start_m = tl.where(e > 0, tl.load(offs_ptr + prev_e), 0).to(tl.int64)
    end_m = tl.load(offs_ptr + e).to(tl.int64)
    n_m_tiles = (end_m - start_m + BLOCK_M - 1) // BLOCK_M
    if m_worker >= n_m_tiles:
        return

    n_offs = n0 + tl.arange(0, BLOCK_N)
    n_mask = n_offs < out_n
    b_base = e * stride_be

    for mt in range(m_worker, n_m_tiles, m_workers):
        m0 = start_m + mt * BLOCK_M
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < end_m
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, hidden_k, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_offs < hidden_k
            a_tile = tl.load(
                a_ptr + m_offs[:, None] * stride_am + k_offs[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b_ptr + b_base + k_offs[:, None] * stride_bk + n_offs[None, :] * stride_bn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if IS_FP32:
                acc += tl.dot(a_tile.to(tl.float32), b_tile.to(tl.float32), input_precision=INPUT_PREC)
            else:
                acc += tl.dot(a_tile, b_tile, out_dtype=tl.float32)
        tl.store(
            out_ptr + m_offs[:, None] * out_n + n_offs[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def _expert_grouped_matmul(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, use_grouped: bool) -> torch.Tensor:
    """``F.grouped_mm`` on SM90+ bf16 aligned tensors, else sync-free M-parallel Triton grouped GEMM on CUDA."""
    if use_grouped:
        return F.grouped_mm(a, b, offs=offs)
    n_rows, hidden_k = a.shape
    num_experts, _, out_n = b.shape
    out = torch.empty((n_rows, out_n), device=a.device, dtype=a.dtype)
    if n_rows == 0:
        return out
    if a.is_cuda:
        is_fp32 = a.dtype == torch.float32
        input_prec = "tf32" if torch.backends.cuda.matmul.allow_tf32 else "ieee"
        if is_fp32:
            block_m, block_n, block_k, warps, stages = 32, 32, 32, 4, 1
        else:
            block_m, block_n, block_k, warps, stages = 64, 128, 64, 8, 2
        m_workers = max(1, min(16, triton.cdiv(n_rows, max(num_experts * block_m, 1))))
        grid = (num_experts * m_workers, triton.cdiv(out_n, block_n))
        _triton_grouped_mm_kernel[grid](
            a,
            b,
            offs,
            out,
            hidden_k,
            out_n,
            m_workers,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            b.stride(2),
            IS_FP32=is_fp32,
            INPUT_PREC=input_prec,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=warps,
            num_stages=stages,
        )
        return out
    ends = offs.tolist()
    start = 0
    for expert_idx, end in enumerate(ends):
        if end > start:
            torch.mm(a[start:end], b[expert_idx], out=out[start:end])
            start = end
    return out


class _CollapsedFrozenEP1MoE(torch.autograd.Function):
    """Single-node EP1 MoE for frozen router and expert weights: saves ONLY packed ``gu [M, 2I]`` and tiny routing
    indices (~7.5x less activation memory than stock), and runs a graph-safe adjoint backward with no ``_assert_async``."""

    @staticmethod
    def forward(
        ctx,
        x_flat: torch.Tensor,
        w_gate: torch.Tensor,
        e_bias: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        top_k: int,
        route_scale: float,
        cg: float,
        cu: float,
    ) -> torch.Tensor:
        n_tokens, hidden = x_flat.shape
        num_experts = w13.shape[0]
        inter = w2.shape[1]
        use_grouped = _can_use_grouped_mm(x_flat, w13, w2)

        # Router in fp32 (matches EPInkling2MoELayer._router_logits + route_tokens_to_experts).
        logits = F.linear(x_flat.float(), w_gate.float())
        scores = logits.sigmoid()
        topk_idx = torch.topk(scores + e_bias.float(), top_k, dim=-1, sorted=False).indices
        raw_w = scores.gather(1, topk_idx)
        topk_w = (raw_w / (raw_w.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)) * route_scale

        sorted_token_idx, sorted_weights, offs, inv_map, dest = _sort_routing_ep1_no_assert(
            topk_idx, topk_w, num_experts
        )
        n_sorted = sorted_token_idx.shape[0]
        x_sorted = x_flat.index_select(0, sorted_token_idx)
        gu = _expert_grouped_matmul(x_sorted, w13, offs, use_grouped)

        act = torch.empty((n_sorted, inter), device=x_flat.device, dtype=x_flat.dtype)
        if n_sorted > 0:
            grid, tile = _swiglu_launch(n_sorted, inter)
            _softcapped_swiglu_fwd_kernel[grid](
                gu[:, :inter],
                gu[:, inter:],
                act,
                n_sorted,
                inter,
                gu.stride(0),
                gu.stride(0),
                cg,
                1.0 / cg,
                cu,
                1.0 / cu,
                **tile,
            )

        expert_out = _expert_grouped_matmul(act, w2, offs, use_grouped)
        out = gather_reduce_rows(expert_out, inv_map, sorted_weights.to(x_flat.dtype))

        ctx.save_for_backward(
            gu, raw_w, topk_idx, sorted_token_idx, sorted_weights, offs, inv_map, dest, w_gate, w13, w2
        )
        ctx.meta = (n_tokens, hidden, num_experts, top_k, route_scale, cg, cu, use_grouped, x_flat.dtype)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return (None,) * 9
        gu, raw_w, topk_idx, sorted_token_idx, sorted_weights, offs, inv_map, dest, w_gate, w13, w2 = ctx.saved_tensors
        n_tokens, hidden, num_experts, top_k, route_scale, cg, cu, use_grouped, x_dtype = ctx.meta
        n_sorted = gu.shape[0]
        inter = w2.shape[1]

        grad_c = grad_out.contiguous()
        grad_sorted = grad_c.index_select(0, sorted_token_idx)
        u_grad = _expert_grouped_matmul(grad_sorted, w2.transpose(-2, -1), offs, use_grouped)

        d_gu = torch.empty_like(gu)
        d_sorted_weights = torch.empty((n_sorted,), device=gu.device, dtype=torch.float32)
        if n_sorted > 0:
            _softcapped_swiglu_bwd_adjoint_kernel[(n_sorted,)](
                gu,
                u_grad,
                sorted_weights,
                d_gu,
                d_sorted_weights,
                n_sorted,
                inter,
                cg,
                1.0 / cg,
                cu,
                1.0 / cu,
                BLOCK_I=_SWIGLU_ADJOINT_BLOCK_I,
            )

        dx_sorted = _expert_grouped_matmul(d_gu, w13.transpose(-2, -1), offs, use_grouped)
        dx = gather_reduce_rows(dx_sorted, inv_map)

        # Router gradient: exact adjoint through sigmoid -> topk gather -> normalize -> route_scale.
        if n_tokens > 0:
            d_topk_w = d_sorted_weights.gather(0, dest.long()).view(n_tokens, top_k)
            d_norm_w = d_topk_w * route_scale
            denom = raw_w.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS
            d_raw_w = (d_norm_w - (d_norm_w * raw_w).sum(dim=-1, keepdim=True) / denom) / denom
            d_sel_logits = d_raw_w * raw_w * (1.0 - raw_w)
            d_logits = torch.zeros((n_tokens, num_experts), device=gu.device, dtype=torch.float32)
            d_logits.scatter_(1, topk_idx, d_sel_logits)
            dx_router = torch.mm(d_logits, w_gate.float())
            dx = (dx.float() + dx_router).to(x_dtype)

        return dx, None, None, None, None, None, None, None, None


def collapsed_frozen_ep1_moe(
    hidden_states: torch.Tensor,
    w_gate: torch.Tensor,
    e_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    """Single-autograd-node EP1 MoE for frozen Inkling 2 / Mini experts."""
    orig_shape = hidden_states.shape
    out = _CollapsedFrozenEP1MoE.apply(
        hidden_states.contiguous().view(-1, orig_shape[-1]),
        w_gate,
        e_bias,
        w13,
        w2,
        int(top_k),
        float(route_scale),
        float(gate_softcap),
        float(up_softcap),
    )
    return out.view(orig_shape)


# ---------------------------------------------------------------------------
# 9. Fused Chunked Supervised Softcapped Cross-Entropy + Argmax (Frozen Head)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["vocab_size", "logits_stride"])
def _softcapped_ce_chunk_kernel(
    logits_ptr,
    targets_ptr,
    scale_ptr,
    loss_out_ptr,
    hit_out_ptr,
    vocab_size,
    logits_stride,
    softcap,
    inv_softcap,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Per supervised row: Pass 1 computes online LSE, CE loss, and argmax hit over softcapped logits; Pass 2 (when
    ``COMPUTE_GRAD``) overwrites ``logits`` in place with ``d_raw_logits`` in ``logits_ptr``'s dtype."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    target = tl.load(targets_ptr + row).to(tl.int64)
    valid_t = (target >= 0) & (target < vocab_size)

    raw_t = tl.load(row_ptr + tl.where(valid_t, target, 0), mask=valid_t, other=0.0).to(tl.float32)
    z_t = softcap * tanh(raw_t * inv_softcap) if HAS_SOFTCAP else raw_t

    m = tl.full((), float("-inf"), dtype=tl.float32)
    l_acc = tl.full((), 0.0, dtype=tl.float32)
    best_val = tl.full((), float("-inf"), dtype=tl.float32)
    best_idx = tl.full((), 0, dtype=tl.int32)

    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        z = softcap * tanh(raw * inv_softcap) if HAS_SOFTCAP else raw
        z_masked = tl.where(mask, z, float("-inf"))

        tile_max = tl.max(z_masked, axis=0)
        tile_arg = tl.argmax(z_masked, axis=0).to(tl.int32)
        better = tile_max > best_val
        best_idx = tl.where(better, (v0 + tile_arg).to(tl.int32), best_idx)
        best_val = tl.where(better, tile_max, best_val)

        m_new = tl.maximum(m, tile_max)
        prev_scaled = tl.where(m > float("-inf"), l_acc * tl.exp(m - m_new), 0.0)
        l_acc = prev_scaled + tl.sum(tl.where(mask, tl.exp(z_masked - m_new), 0.0), axis=0)
        m = m_new

    lse = m + tl.log(l_acc)
    tl.store(loss_out_ptr + row, tl.where(valid_t, lse - z_t, 0.0))
    tl.store(hit_out_ptr + row, (valid_t & (best_idx.to(tl.int64) == target)).to(tl.int32))

    if COMPUTE_GRAD:
        grad_scale = tl.load(scale_ptr).to(tl.float32)
        eff_scale = tl.where(valid_t, grad_scale, 0.0)
        for v0 in range(0, vocab_size, BLOCK_V):
            cols = v0 + tl.arange(0, BLOCK_V)
            mask = cols < vocab_size
            raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                t = tanh(raw * inv_softcap)
                z = softcap * t
                p = tl.exp(z - lse)
                dz = tl.where(cols.to(tl.int64) == target, p - 1.0, p) * eff_scale
                draw = dz * (1.0 - t * t)
            else:
                p = tl.exp(raw - lse)
                draw = tl.where(cols.to(tl.int64) == target, p - 1.0, p) * eff_scale
            tl.store(row_ptr + cols, draw.to(logits_ptr.dtype.element_ty), mask=mask)


def _ce_chunk_rows(vocab_size: int, elem_bytes: int) -> int:
    return max(128, min(2048, (_CE_TARGET_CHUNK_ELEMS // max(elem_bytes, 1)) // max(vocab_size, 1)))


class _ChunkedSoftcappedCELoss(torch.autograd.Function):
    """Fused supervised-only softcapped CE sum + argmax hits over a frozen ``lm_head`` weight, computing ``dhidden``
    in the same pass via in-place logit overwrite (~400 MB peak instead of 50-100 GB)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        rows: torch.Tensor,
        targets: torch.Tensor,
        scale: torch.Tensor,
        head_weight: torch.Tensor,
        softcap: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_sup = rows.numel()
        vocab_size = head_weight.shape[0]
        hidden_dim = hidden.shape[-1]
        wants_grad = ctx.needs_input_grad[0]
        w_dtype = head_weight.dtype
        grads = torch.empty((n_sup, hidden_dim), device=hidden.device, dtype=hidden.dtype) if wants_grad else None
        total = hidden.new_zeros((), dtype=torch.float32)
        correct = torch.zeros((), dtype=torch.long, device=hidden.device)

        has_softcap = softcap > 0.0
        inv_softcap = (1.0 / softcap) if has_softcap else 0.0
        chunk_rows = _ce_chunk_rows(vocab_size, head_weight.element_size())
        scale_fp32 = scale.float().contiguous()
        w_t = head_weight.T

        for start in range(0, n_sup, chunk_rows):
            stop = min(start + chunk_rows, n_sup)
            count = stop - start
            part = hidden.index_select(0, rows[start:stop])
            part_w = part if part.dtype == w_dtype else part.to(w_dtype)
            logits = torch.mm(part_w, w_t)
            chunk_targets = targets[start:stop].contiguous()

            loss_buf = torch.empty((count,), device=hidden.device, dtype=torch.float32)
            hit_buf = torch.empty((count,), device=hidden.device, dtype=torch.int32)
            _softcapped_ce_chunk_kernel[(count,)](
                logits,
                chunk_targets,
                scale_fp32,
                loss_buf,
                hit_buf,
                vocab_size,
                logits.stride(0),
                softcap,
                inv_softcap,
                HAS_SOFTCAP=has_softcap,
                COMPUTE_GRAD=wants_grad,
                BLOCK_V=_CE_BLOCK_V,
                num_warps=8,
            )
            total = total + loss_buf.sum()
            correct = correct + hit_buf.sum(dtype=torch.long)
            if wants_grad:
                dpart = torch.mm(logits, head_weight)
                grads[start:stop] = dpart if dpart.dtype == hidden.dtype else dpart.to(hidden.dtype)

        ctx.mark_non_differentiable(correct)
        ctx.save_for_backward(rows, grads, scale_fp32)
        ctx.hidden_shape = hidden.shape
        return total, correct

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_total: torch.Tensor, _grad_correct):
        rows, grads, scale_fp32 = ctx.saved_tensors
        factor = (grad_total.float() / scale_fp32).to(grads.dtype)
        hidden_grad = grads.new_zeros(ctx.hidden_shape)
        if rows.numel() > 0:
            hidden_grad.index_copy_(0, rows, grads * factor)
        return hidden_grad, None, None, None, None, None


def chunked_softcapped_ce_loss(
    hidden_2d: torch.Tensor,
    rows: torch.Tensor,
    targets: torch.Tensor,
    scale: torch.Tensor,
    head_weight: torch.Tensor,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Supervised-only ``(ce_sum_fp32, argmax_hits_int64)`` over a frozen ``lm_head`` weight with optional tanh softcap."""
    if not hidden_2d.is_cuda or head_weight.requires_grad or hidden_2d.dtype == torch.float64:
        selected = hidden_2d.index_select(0, rows)
        logits = F.linear(selected.to(head_weight.dtype), head_weight).float()
        if softcap > 0.0:
            logits = torch.tanh(logits / softcap) * softcap
        with torch.no_grad():
            correct = (logits.argmax(dim=-1) == targets).sum(dtype=torch.long)
        ce_sum = F.cross_entropy(logits, targets, reduction="sum")
        return ce_sum, correct
    return _ChunkedSoftcappedCELoss.apply(hidden_2d, rows, targets, scale, head_weight, float(softcap))


# ---------------------------------------------------------------------------
# 10. Load-time warmup (precompiles every Triton variant before step 1)
# ---------------------------------------------------------------------------


def warm_inkling2_fused_kernels(
    *,
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int,
    head_configs: tuple[tuple[int, int, int, int], ...],
    moe_intermediate: int,
    max_blocks: int,
    loop_gate_rank: int = 0,
    num_experts: int = 0,
    top_k: int = 0,
    vocab_size: int = 0,
    final_softcap: float = 0.0,
) -> None:
    """Compile every Triton kernel variant used by Inkling 2 / Inkling-2-Mini so no JIT runs mid-step."""
    seq = 16
    with torch.inference_mode(False), torch.enable_grad():
        # 1. Softcapped SwiGLU (both standalone and packed stride) + adjoint backward
        if moe_intermediate > 0:
            gu = torch.zeros((seq, 2 * moe_intermediate), device=device, dtype=dtype, requires_grad=True)
            g, u = gu.chunk(2, dim=-1)
            torch.autograd.grad(softcapped_swiglu(g, u, 4.0, 25.0).sum(), gu)
            if num_experts > 0 and top_k > 0:
                u_g = torch.zeros((seq, moe_intermediate), device=device, dtype=dtype)
                sw = torch.ones((seq,), device=device, dtype=torch.float32)
                d_gu = torch.empty_like(gu.detach())
                dw = torch.empty((seq,), device=device, dtype=torch.float32)
                _softcapped_swiglu_bwd_adjoint_kernel[(seq,)](
                    gu.detach(),
                    u_g,
                    sw,
                    d_gu,
                    dw,
                    seq,
                    moe_intermediate,
                    4.0,
                    0.25,
                    25.0,
                    0.04,
                    BLOCK_I=_SWIGLU_ADJOINT_BLOCK_I,
                )
                exp = torch.zeros((seq, top_k), device=device, dtype=torch.long)
                wts = torch.ones((seq, top_k), device=device, dtype=torch.float32)
                _, _, w_offs, _, _ = _sort_routing_ep1_no_assert(exp, wts, num_experts)
                if not supports_grouped_mm() or dtype != torch.bfloat16:
                    a_w = torch.zeros((seq * top_k, hidden_size), device=device, dtype=dtype)
                    b_w = torch.zeros((num_experts, hidden_size, 2 * moe_intermediate), device=device, dtype=dtype)
                    _expert_grouped_matmul(a_w, b_w, w_offs, False)

        # 2. Block and message attention residuals across M_PAD up to max_blocks + 1
        m_pads: set[int] = set()
        for m in range(1, min(max_blocks + 2, 17)):
            m_pads.add(max(2, triton.next_power_of_2(m)))
        num_qs = (1, 3, 4) if loop_gate_rank > 0 else (1, 3)
        for m_pad in sorted(m_pads):
            b_fin = max(0, m_pad - 1)
            for num_q in num_qs:
                bs = torch.zeros((1, seq, b_fin, hidden_size), device=device, dtype=dtype, requires_grad=True)
                for p_dtype in dict.fromkeys((dtype, torch.float32)):
                    part = torch.zeros((1, seq, hidden_size), device=device, dtype=p_dtype, requires_grad=True)
                    q_w = torch.zeros((num_q, hidden_size), device=device, dtype=torch.float32)
                    ys = block_attention_residual(bs, part, q_w, 1e-6)
                    torch.autograd.grad(sum(y.sum() for y in ys), (bs, part))

        # 3. Fused MessageGate (Mini looped layers)
        if loop_gate_rank > 0:
            h_fp32 = torch.zeros((1, seq, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            m_fp32 = torch.zeros((1, seq, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            w_down = torch.zeros((loop_gate_rank, 2 * hidden_size), device=device, dtype=dtype)
            for g_dtype in dict.fromkeys((torch.float32, dtype)):
                w_f = torch.zeros((hidden_size, loop_gate_rank), device=device, dtype=g_dtype)
                w_m = torch.zeros((hidden_size, loop_gate_rank), device=device, dtype=g_dtype)
                y_mg = fused_message_gate(h_fp32, m_fp32, w_down, w_f, w_m, 1e-6)
                torch.autograd.grad(y_mg.sum(), (h_fp32, m_fp32))

        # 4. Fused RMSNorm + cast (both fp32 and run dtype inputs)
        ln_w = torch.ones((hidden_size,), device=device, dtype=dtype)
        for x_dtype in dict.fromkeys((dtype, torch.float32)):
            x_ln = torch.zeros((1, seq, hidden_size), device=device, dtype=x_dtype, requires_grad=True)
            torch.autograd.grad(rms_norm_cast(x_ln, ln_w, 1e-6, dtype).sum(), x_ln)

        # 5. Short conv4 (post-attn & post-mlp with/without residual, with/without packed pos, bf16 rounding)
        pos_1d = torch.arange(seq, device=device, dtype=torch.long)
        w_h = torch.zeros((hidden_size, _CONV_KERNEL_SIZE), device=device, dtype=torch.float32)
        for pos_arg in (None, pos_1d):
            x_h = torch.zeros((1, seq, hidden_size), device=device, dtype=dtype, requires_grad=True)
            res_f = torch.zeros((1, seq, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            res_d = torch.zeros((1, seq, hidden_size), device=device, dtype=dtype, requires_grad=True)
            rb = dtype == torch.bfloat16
            y1 = short_conv4_residual(x_h, w_h, position_ids_1d=pos_arg, out_dtype=torch.float32, round_conv_bf16=rb)
            torch.autograd.grad(y1.sum(), x_h)
            y2 = short_conv4_residual(
                x_h, w_h, residual=res_d, position_ids_1d=pos_arg, out_dtype=torch.float32, round_conv_bf16=rb
            )
            torch.autograd.grad(y2.sum(), (x_h, res_d))
            y3 = short_conv4_residual(
                x_h, w_h, residual=res_f, position_ids_1d=pos_arg, out_dtype=dtype, round_conv_bf16=rb
            )
            torch.autograd.grad(y3.sum(), (x_h, res_f))

        # 6. Per-head kernels (static KV conv, dynamic KV conv, L2 clip, V RMSNorm, sink-gate)
        pos_2d = pos_1d.unsqueeze(0)
        for num_heads, kv_heads, head_dim, d_rel in head_configs:
            kv_dim = kv_heads * head_dim
            w_kv = torch.zeros((kv_dim, _CONV_KERNEL_SIZE), device=device, dtype=torch.float32)
            sw_kv = torch.zeros((_CONV_KERNEL_SIZE, kv_dim), device=device, dtype=dtype)
            for pos_arg in (None, pos_1d):
                x_kv = torch.zeros((1, seq, kv_dim), device=device, dtype=dtype, requires_grad=True)
                y_sc = short_conv4_residual(x_kv, w_kv, position_ids_1d=pos_arg)
                torch.autograd.grad(y_sc.sum(), x_kv)
                dw_kv = torch.zeros(
                    (1, seq, kv_heads * _CONV_KERNEL_SIZE), device=device, dtype=dtype, requires_grad=True
                )
                y_dc = dynamic_short_conv4(x_kv, dw_kv, sw_kv, kv_heads, position_ids_1d=pos_arg)
                torch.autograd.grad(y_dc.sum(), (x_kv, dw_kv))

            q_in = torch.zeros((1, seq, num_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
            q_s = torch.ones((num_heads, head_dim), device=device, dtype=dtype)
            for alpha in (0.0, 0.1):
                y_q = scaled_l2_clip(
                    q_in,
                    q_s,
                    100.0,
                    position_ids=pos_2d if alpha else None,
                    log_scaling_alpha=alpha,
                    transpose_bhtd=True,
                )
                torch.autograd.grad(y_q.sum(), q_in)

            k_in = torch.zeros((1, seq, kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
            torch.autograd.grad(scaled_l2_clip(k_in, None, 100.0, transpose_bhtd=True).sum(), k_in)
            torch.autograd.grad(unweighted_rms_norm_transpose(k_in, 1e-6).sum(), k_in)

            r_in = torch.zeros((1, seq, num_heads, d_rel), device=device, dtype=dtype, requires_grad=True)
            r_s = torch.ones((num_heads, d_rel), device=device, dtype=dtype)
            for alpha in (0.0, 0.1):
                y_r = scaled_l2_clip(
                    r_in,
                    r_s,
                    100.0,
                    position_ids=pos_2d if alpha else None,
                    log_scaling_alpha=alpha,
                    transpose_bhtd=False,
                )
                torch.autograd.grad(y_r.sum(), r_in)

            flex_o = torch.zeros((1, num_heads, seq, head_dim), device=device, dtype=dtype, requires_grad=True)
            lse = torch.zeros((1, num_heads, seq), device=device, dtype=torch.float32, requires_grad=True)
            sinks = torch.zeros((1, seq, num_heads), device=device, dtype=dtype, requires_grad=True)
            gate = torch.zeros((1, seq, num_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
            torch.autograd.grad(sink_gate_transpose(flex_o, lse, sinks, gate).sum(), (flex_o, lse, sinks, gate))

        # 7. Fused chunked softcapped CE kernel
        if vocab_size > 0:
            v_warm = min(vocab_size, _CE_BLOCK_V + 17)
            logits_w = torch.zeros((4, v_warm), device=device, dtype=dtype)
            t_w = torch.zeros((4,), device=device, dtype=torch.long)
            sc_w = torch.ones((), device=device, dtype=torch.float32)
            l_buf = torch.empty((4,), device=device, dtype=torch.float32)
            h_buf = torch.empty((4,), device=device, dtype=torch.int32)
            has_cap = final_softcap > 0.0
            inv_cap = (1.0 / final_softcap) if has_cap else 0.0
            for compute_grad in (True, False):
                _softcapped_ce_chunk_kernel[(4,)](
                    logits_w,
                    t_w,
                    sc_w,
                    l_buf,
                    h_buf,
                    v_warm,
                    logits_w.stride(0),
                    final_softcap,
                    inv_cap,
                    HAS_SOFTCAP=has_cap,
                    COMPUTE_GRAD=compute_grad,
                    BLOCK_V=_CE_BLOCK_V,
                    num_warps=8,
                )
