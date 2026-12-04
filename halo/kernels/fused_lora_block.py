"""Kernels of the fused LoRA decoder block for Muse Glimmer: Triton passes with fp32 math for the eager chains of
``MuseGlimmerTextDecoderLayer`` (the norms and residual junctions, the QK norm and RoPE, the output gate), each beside
the eager form it replaces, and variants that also write a frozen-base FP8 GEMM's input as 1x128 E4M3 groups. They run
on CUDA tensors, or on CPU tensors under ``TRITON_INTERPRET=1``; elsewhere, or under ``HALO_FUSED_LORA_BLOCK_KERNELS=0``,
each function runs its eager form."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.frozen_fp8_linear import BLOCK_SIZE as FP8_BLOCK_SIZE
from halo.kernels.frozen_fp8_linear import empty_fp8_rows, quantize_activation_1x128, quantize_row_groups

# ``HALO_FUSED_LORA_BLOCK_KERNELS=0`` runs every chain eagerly on CUDA too, for a GPU where a kernel fails to build.
_KERNELS_ENABLED = env_flag("HALO_FUSED_LORA_BLOCK_KERNELS", True)
_INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
_ELEMENTWISE_BLOCK = 1024


def kernels_apply(t: torch.Tensor) -> bool:
    """Whether the Triton kernels run for a tensor on ``t``'s device."""
    return _KERNELS_ENABLED and (t.is_cuda or _INTERPRETED)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    return t.view(-1, t.shape[-1])


# --- CenteredRMSNorm ---------------------------------------------------------------------------------------------


def centered_rms_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``MuseGlimmerTextCenteredRMSNorm.forward``: fp32 math, ``(x * w)`` scaled before the cast."""
    x32 = x.float()
    out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).type_as(x)


def _norm_launch(width: int, *, quant_fp8: bool = False) -> dict:
    """One row per program, the whole row in one block; Glimmer's 6,656 hidden width takes an 8,192-wide block. A row
    quantized in 1x128 groups takes at least one group's block."""
    block = max(triton.next_power_of_2(width), FP8_BLOCK_SIZE if quant_fp8 else 1)
    return {"BLOCK": block, "num_warps": 16 if block >= 8192 else 8 if block >= 2048 else 4}


@triton.jit
def _store_row_fp8(val, mask, row, m_pad, width, k_blocks, q_ptr, scale_t_ptr, BLOCK: tl.constexpr):
    """One rounded row's 1x128 E4M3 codes and decoding scales (the scales transposed, ``[KB, M]``) from registers."""
    groups = tl.arange(0, BLOCK // 128)
    codes, decode = quantize_row_groups(tl.reshape(tl.where(mask, val.to(tl.float32), 0.0), (BLOCK // 128, 128)))
    tl.store(q_ptr + row * width + tl.arange(0, BLOCK), tl.reshape(codes, (BLOCK,)), mask=mask)
    tl.store(scale_t_ptr + groups * m_pad + row, decode, mask=groups < k_blocks)


# ``norm(x)``; with HAS_RES ``residual + norm(x)``, rounding where eager rounds (the norm, then the sum); with HAS_NEXT
# also the next norm of that sum into ``y``; with QUANT_FP8 also the 1x128 E4M3 groups of the row it ends with (``y``,
# else ``out``) as rounded. The row count changes with every micro-batch shape; specialized, each class of it would
# compile its own binary.
@triton.jit(do_not_specialize=["n_rows", "m_pad"])
def _norm_fwd_kernel(
    x_ptr, res_ptr, w_ptr, next_w_ptr, out_ptr, y_ptr, rstd_ptr, next_rstd_ptr, q_ptr, scale_t_ptr, n_rows, m_pad,
    width, k_blocks, eps, next_eps, HAS_RES: tl.constexpr, HAS_NEXT: tl.constexpr, QUANT_FP8: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    out = x * rstd * (1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32))
    if HAS_RES:
        res = tl.load(res_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        out = (out.to(out_ptr.dtype.element_ty).to(tl.float32) + res).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * width + cols, out, mask=mask)
    tl.store(rstd_ptr + row, rstd)
    if HAS_NEXT:
        h = out.to(tl.float32)
        next_rstd = tl.rsqrt(tl.sum(h * h, axis=0) / width + next_eps)
        next_scale = 1.0 + tl.load(next_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = h * next_rstd * next_scale
        tl.store(y_ptr + row * width + cols, y, mask=mask)
        tl.store(next_rstd_ptr + row, next_rstd)
        if QUANT_FP8:
            _store_row_fp8(y.to(y_ptr.dtype.element_ty), mask, row, m_pad, width, k_blocks, q_ptr, scale_t_ptr, BLOCK)
    elif QUANT_FP8:
        _store_row_fp8(out.to(out_ptr.dtype.element_ty), mask, row, m_pad, width, k_blocks, q_ptr, scale_t_ptr, BLOCK)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_bwd_kernel(
    x_ptr, w_ptr, rstd_ptr, dout_ptr, dx_ptr, n_rows, width, stride_x, stride_dout, stride_dx, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
    scale = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    x_hat = x * rstd
    g = dout * scale
    # d/dx of x * rstd(x): rstd * (g - x_hat * mean(g * x_hat)).
    dx = rstd * (g - x_hat * (tl.sum(g * x_hat, axis=0) / width))
    tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


class _CenteredRMSNorm(torch.autograd.Function):
    """Saves the input and one fp32 ``rstd`` per row; the frozen weight gets no gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        rows = _as_rows(x)
        n_rows, width = rows.shape
        out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _norm_fwd_kernel[(n_rows,)](
            rows, rows, weight, weight, out, out, rstd, rstd, rstd, rstd, n_rows, n_rows, width, 0, eps, eps,
            HAS_RES=False, HAS_NEXT=False, QUANT_FP8=False, **_norm_launch(width),
        )  # fmt: skip
        ctx.save_for_backward(rows, weight, rstd)
        ctx.shape = x.shape
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows, weight, rstd = ctx.saved_tensors
        n_rows, width = rows.shape
        dout = _as_rows(grad_out)
        dx = torch.empty_like(rows, memory_format=torch.contiguous_format)
        _centered_rms_norm_bwd_kernel[(n_rows,)](
            rows,
            weight,
            rstd,
            dout,
            dx,
            n_rows,
            width,
            rows.stride(0),
            dout.stride(0),
            dx.stride(0),
            **_norm_launch(width),
        )
        return dx.view(ctx.shape), None, None


class _CenteredRMSNormFP8(torch.autograd.Function):
    """:class:`_CenteredRMSNorm`, also returning its output's 1x128 E4M3 codes and scales (no gradient)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        rows = _as_rows(x)
        n_rows, width = rows.shape
        out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        qdata, scale_t = empty_fp8_rows(n_rows, width, x.device)
        _norm_fwd_kernel[(n_rows,)](
            rows, rows, weight, weight, out, out, rstd, rstd, qdata, scale_t, n_rows, scale_t.shape[1], width,
            scale_t.shape[0], eps, eps, HAS_RES=False, HAS_NEXT=False, QUANT_FP8=True,
            **_norm_launch(width, quant_fp8=True),
        )  # fmt: skip
        scale = scale_t.t()
        ctx.save_for_backward(rows, weight, rstd)
        ctx.shape = x.shape
        ctx.mark_non_differentiable(qdata, scale)
        return out.view(x.shape), qdata, scale

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_fp8, _grad_scale):
        return _CenteredRMSNorm.backward(ctx, grad_out)


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The fused norm for a frozen weight where the kernels apply; the eager math otherwise."""
    if kernels_apply(x) and not weight.requires_grad:
        return _CenteredRMSNorm.apply(x, weight, eps)
    return centered_rms_norm_eager(x, weight, eps)


def centered_rms_norm_quant_fp8(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`centered_rms_norm` and its output's 1x128 E4M3 codes and scales (no gradient), in one pass where the
    kernels apply."""
    if kernels_apply(x) and not weight.requires_grad:
        return _CenteredRMSNormFP8.apply(x, weight, eps)
    out = centered_rms_norm_eager(x, weight, eps)
    return out, *quantize_activation_1x128(out)


# --- the residual junctions ---------------------------------------------------------------------------------------
# The layer adds each sub-block's normed output to the residual stream: ``h = residual + post_attention_norm(o)``, then
# ``pre_feedforward_norm(h)``; and ``residual + post_feedforward_norm(mlp_out)``. Each junction is one pass that rounds
# where eager rounds: the norm's output and the sum to the stream's dtype, and in the backward the norm's input gradient
# and the stream's summed gradient.


@triton.jit(do_not_specialize=["n_rows"])
def _norm_residual_norm_bwd_kernel(
    x_ptr, h_ptr, w_ptr, next_w_ptr, rstd_ptr, next_rstd_ptr, dh_ptr, dy_ptr, dres_ptr, dx_ptr, n_rows, width,
    HAS_DH: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    h = tl.load(h_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    next_rstd = tl.load(next_rstd_ptr + row)
    g = dy * (1.0 + tl.load(next_w_ptr + cols, mask=mask, other=0.0).to(tl.float32))
    h_hat = h * next_rstd
    dh = (next_rstd * (g - h_hat * (tl.sum(g * h_hat, axis=0) / width))).to(dres_ptr.dtype.element_ty)
    if HAS_DH:
        dh = (dh.to(tl.float32) + tl.load(dh_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)).to(
            dres_ptr.dtype.element_ty
        )
    tl.store(dres_ptr + row * width + cols, dh, mask=mask)
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    g = dh.to(tl.float32) * (1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32))
    x_hat = x * rstd
    dx = rstd * (g - x_hat * (tl.sum(g * x_hat, axis=0) / width))
    tl.store(dx_ptr + row * width + cols, dx, mask=mask)


class _NormResidual(torch.autograd.Function):
    """``residual + norm(x)``; the residual's gradient is the incoming one, the input's the norm's backward."""

    @staticmethod
    def forward(ctx, x, residual, weight, eps: float):
        rows, res = _as_rows(x), _as_rows(residual)
        n_rows, width = rows.shape
        out = torch.empty_like(rows)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _norm_fwd_kernel[(n_rows,)](
            rows, res, weight, weight, out, out, rstd, rstd, rstd, rstd, n_rows, n_rows, width, 0, eps, eps,
            HAS_RES=True, HAS_NEXT=False, QUANT_FP8=False, **_norm_launch(width),
        )  # fmt: skip
        ctx.save_for_backward(rows, weight, rstd)
        ctx.shape = x.shape
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out):
        rows, weight, rstd = ctx.saved_tensors
        n_rows, width = rows.shape
        dout = _as_rows(grad_out)
        dx = torch.empty_like(rows)
        _centered_rms_norm_bwd_kernel[(n_rows,)](
            rows, weight, rstd, dout, dx, n_rows, width, width, dout.stride(0), width, **_norm_launch(width)
        )
        return dx.view(ctx.shape), grad_out, None, None


class _NormResidualNorm(torch.autograd.Function):
    """``h = residual + norm(x)`` and ``next_norm(h)``; saves ``x``, ``h`` and both ``rstd`` rows."""

    @staticmethod
    def forward(ctx, x, residual, weight, eps: float, next_weight, next_eps: float):
        rows, res = _as_rows(x), _as_rows(residual)
        n_rows, width = rows.shape
        h, y = torch.empty_like(rows), torch.empty_like(rows)
        rstd, next_rstd = (torch.empty(n_rows, device=x.device, dtype=torch.float32) for _ in range(2))
        _norm_fwd_kernel[(n_rows,)](
            rows, res, weight, next_weight, h, y, rstd, next_rstd, rstd, rstd, n_rows, n_rows, width, 0, eps,
            next_eps, HAS_RES=True, HAS_NEXT=True, QUANT_FP8=False, **_norm_launch(width),
        )  # fmt: skip
        ctx.save_for_backward(rows, h, weight, next_weight, rstd, next_rstd)
        ctx.shape = x.shape
        return h.view(x.shape), y.view(x.shape)

    @staticmethod
    def backward(ctx, grad_h, grad_y):
        rows, h, weight, next_weight, rstd, next_rstd = ctx.saved_tensors
        n_rows, width = rows.shape
        dy = _as_rows(grad_y) if grad_y is not None else torch.zeros_like(rows)
        dh = _as_rows(grad_h) if grad_h is not None else dy
        dres, dx = torch.empty_like(rows), torch.empty_like(rows)
        _norm_residual_norm_bwd_kernel[(n_rows,)](
            rows, h, weight, next_weight, rstd, next_rstd, dh, dy, dres, dx, n_rows, width,
            HAS_DH=grad_h is not None, **_norm_launch(width),
        )  # fmt: skip
        return dx.view(ctx.shape), dres.view(ctx.shape), None, None, None, None


class _NormResidualNormFP8(torch.autograd.Function):
    """:class:`_NormResidualNorm`, also returning ``next_norm(h)``'s 1x128 E4M3 codes and scales (no gradient)."""

    @staticmethod
    def forward(ctx, x, residual, weight, eps: float, next_weight, next_eps: float):
        rows, res = _as_rows(x), _as_rows(residual)
        n_rows, width = rows.shape
        h, y = torch.empty_like(rows), torch.empty_like(rows)
        rstd, next_rstd = (torch.empty(n_rows, device=x.device, dtype=torch.float32) for _ in range(2))
        qdata, scale_t = empty_fp8_rows(n_rows, width, x.device)
        _norm_fwd_kernel[(n_rows,)](
            rows, res, weight, next_weight, h, y, rstd, next_rstd, qdata, scale_t, n_rows, scale_t.shape[1], width,
            scale_t.shape[0], eps, next_eps, HAS_RES=True, HAS_NEXT=True, QUANT_FP8=True,
            **_norm_launch(width, quant_fp8=True),
        )  # fmt: skip
        scale = scale_t.t()
        ctx.save_for_backward(rows, h, weight, next_weight, rstd, next_rstd)
        ctx.shape = x.shape
        ctx.mark_non_differentiable(qdata, scale)
        return h.view(x.shape), y.view(x.shape), qdata, scale

    @staticmethod
    def backward(ctx, grad_h, grad_y, _grad_fp8, _grad_scale):
        return _NormResidualNorm.backward(ctx, grad_h, grad_y)


def _junction_applies(x: torch.Tensor, residual: torch.Tensor, *weights: torch.Tensor) -> bool:
    return (
        kernels_apply(x)
        and x.shape == residual.shape
        and x.dtype == residual.dtype
        and not any(w.requires_grad for w in weights)
    )


def norm_residual_add(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``residual + CenteredRMSNorm(x)`` in one pass where the kernels apply; the eager ops otherwise."""
    if _junction_applies(x, residual, weight):
        return _NormResidual.apply(x, residual, weight, eps)
    return residual + centered_rms_norm_eager(x, weight, eps)


def norm_residual_add_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    next_weight: torch.Tensor,
    next_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``h = residual + CenteredRMSNorm(x)`` and the next ``CenteredRMSNorm(h)`` in one pass where the kernels apply;
    the eager ops otherwise."""
    if _junction_applies(x, residual, weight, next_weight):
        return _NormResidualNorm.apply(x, residual, weight, eps, next_weight, next_eps)
    h = residual + centered_rms_norm_eager(x, weight, eps)
    return h, centered_rms_norm_eager(h, next_weight, next_eps)


def norm_residual_add_norm_quant_fp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    next_weight: torch.Tensor,
    next_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`norm_residual_add_norm` and the next norm's 1x128 E4M3 codes and scales (no gradient), in one pass where
    the kernels apply."""
    if _junction_applies(x, residual, weight, next_weight):
        return _NormResidualNormFP8.apply(x, residual, weight, eps, next_weight, next_eps)
    h, y = norm_residual_add_norm(x, residual, weight, eps, next_weight, next_eps)
    return h, y, *quantize_activation_1x128(y)


# --- QK norm, scale and RoPE -------------------------------------------------------------------------------------


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def qk_norm_rope_eager(
    x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None, scale: float | None, eps: float
) -> torch.Tensor:
    """Glimmer's attention on its ``[batch, heads, seq, head_dim]`` query or key, op for op: ``MuseGlimmerRMSNorm``
    without a weight (fp32 math, cast back), ``* qk_scale_factor`` in the input dtype for the query (``scale`` None
    for the key: no product), then ``apply_rotary_pos_emb``'s terms in the input dtype with ``cos``/``sin`` of
    ``[batch, seq, head_dim]``."""
    x32 = x.float()
    normed = (x32 * torch.pow(x32.pow(2).mean(-1, keepdim=True) + eps, -0.5)).type_as(x)
    if scale is not None:
        normed = normed * scale
    if cos is None:
        return normed
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return (normed * cos) + (rotate_half(normed) * sin)


def qk_norm_rope(
    x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None, scale: float | None, eps: float
) -> torch.Tensor:
    """The fused per-head path where the kernels apply (fp32 inside, one rounding), :func:`qk_norm_rope_eager`
    otherwise. ``x`` is ``[batch, heads, seq, head_dim]`` (the projection's ``[batch, seq, heads, head_dim]``
    transposed, as the attention holds it); ``cos``/``sin`` are ``[batch, seq, head_dim]``, or None in a NoPE
    layer."""
    tables_fit = cos is None or (cos.shape[0] in (1, x.shape[0]) and cos.shape[1:] == sin.shape[1:] == x.shape[2:])
    if kernels_apply(x) and tables_fit:
        return _QKNormRope.apply(x, cos, sin, 1.0 if scale is None else scale, eps)
    return qk_norm_rope_eager(x, cos, sin, scale, eps)


# Each program takes one token's BLOCK_H heads as a [BLOCK_H, head_dim] tile (eight of Glimmer's 32 query heads, both
# key heads); the token count changes with every micro-batch shape, so it is not specialized.
@triton.jit(do_not_specialize=["n_tokens", "seq", "cos_stride", "sin_stride"])
def _qk_norm_rope_fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, n_tokens, seq, cos_stride, sin_stride, heads, scale, eps,
    HEAD_DIM: tl.constexpr, BLOCK_H: tl.constexpr, HAS_ROPE: tl.constexpr,
):  # fmt: skip
    token = tl.program_id(0).to(tl.int64)  # of a contiguous [tokens, heads, head_dim]
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, HEAD_DIM)
    mask = (h < heads)[:, None]
    rows = (token * heads + h)[:, None] * HEAD_DIM
    x = tl.load(x_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
    factor = scale * tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)
    if HAS_ROPE:
        half: tl.constexpr = HEAD_DIM // 2
        partner = tl.where(d < half, d + half, d - half)
        sign = tl.where(d < half, -1.0, 1.0)  # rotate_half(x)[d] = sign[d] * x[partner[d]]
        x_partner = tl.load(x_ptr + rows + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        position = (token % seq) * HEAD_DIM + d
        cos = tl.load(cos_ptr + (token // seq) * cos_stride + position).to(tl.float32)[None, :]
        sin = tl.load(sin_ptr + (token // seq) * sin_stride + position).to(tl.float32)[None, :]
        out = (x * cos + sign[None, :] * x_partner * sin) * factor[:, None]
    else:
        out = x * factor[:, None]
    tl.store(out_ptr + rows + d[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "seq", "cos_stride", "sin_stride"])
def _qk_norm_rope_bwd_kernel(
    x_ptr, cos_ptr, sin_ptr, dout_ptr, dx_ptr, n_tokens, seq, cos_stride, sin_stride, heads, scale, eps,
    HEAD_DIM: tl.constexpr, BLOCK_H: tl.constexpr, HAS_ROPE: tl.constexpr,
):  # fmt: skip
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, HEAD_DIM)
    mask = (h < heads)[:, None]
    rows = (token * heads + h)[:, None] * HEAD_DIM
    x = tl.load(x_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)
    if HAS_ROPE:
        half: tl.constexpr = HEAD_DIM // 2
        partner = tl.where(d < half, d + half, d - half)
        sign = tl.where(d < half, -1.0, 1.0)
        position = (token % seq) * HEAD_DIM
        cos = tl.load(cos_ptr + (token // seq) * cos_stride + position + d).to(tl.float32)[None, :]
        sin_partner = tl.load(sin_ptr + (token // seq) * sin_stride + position + partner).to(tl.float32)[None, :]
        dout_partner = tl.load(dout_ptr + rows + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        # RoPE's adjoint: dout * cos + rotate_half_transposed(dout * sin), the second term -sign[d] * (dout * sin)[p].
        g = (dout * cos - sign[None, :] * dout_partner * sin_partner) * scale
    else:
        g = dout * scale
    x_hat = x * rstd[:, None]
    dx = rstd[:, None] * (g - x_hat * (tl.sum(g * x_hat, axis=1) / HEAD_DIM)[:, None])
    tl.store(dx_ptr + rows + d[None, :], dx, mask=mask)


def _qk_launch(tokens: int, heads: int) -> tuple[tuple[int, int], dict]:
    block_h = min(triton.next_power_of_2(heads), 8)
    return (tokens, triton.cdiv(heads, block_h)), {"BLOCK_H": block_h, "num_warps": 4}


def _rope_table(table: torch.Tensor) -> tuple[torch.Tensor, int]:
    """A ``[batch or 1, seq, head_dim]`` table with contiguous rows, and its batch stride: 0 for one row serving the
    whole batch, so it is read in place, neither copied nor saved per call."""
    if table.stride(-1) != 1 or table.stride(-2) != table.shape[-1]:
        table = table.contiguous()
    return table, table.stride(0) if table.shape[0] > 1 else 0


class _QKNormRope(torch.autograd.Function):
    """On ``[batch, heads, seq, head_dim]``, run as the ``[batch, seq, heads, head_dim]`` rows it transposes back to;
    saves that input and the RoPE tables, and the backward recomputes ``rstd`` per row."""

    @staticmethod
    def forward(ctx, x, cos, sin, scale: float, eps: float):
        x = x.transpose(1, 2).contiguous()
        batch, seq, heads, head_dim = x.shape
        tokens = batch * seq
        has_rope = cos is not None
        (cos, cos_stride), (sin, sin_stride) = (_rope_table(cos), _rope_table(sin)) if has_rope else ((x, 0), (x, 0))
        out = torch.empty_like(x)
        grid, launch = _qk_launch(tokens, heads)
        _qk_norm_rope_fwd_kernel[grid](
            x, cos, sin, out, tokens, seq, cos_stride, sin_stride, heads, scale, eps,
            HEAD_DIM=head_dim, HAS_ROPE=has_rope, **launch,
        )  # fmt: skip
        ctx.save_for_backward(x, cos, sin)
        ctx.scale, ctx.eps, ctx.has_rope, ctx.strides = scale, eps, has_rope, (cos_stride, sin_stride)
        return out.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad_out):
        x, cos, sin = ctx.saved_tensors
        batch, seq, heads, head_dim = x.shape
        tokens = batch * seq
        dx = torch.empty_like(x)
        grid, launch = _qk_launch(tokens, heads)
        _qk_norm_rope_bwd_kernel[grid](
            x, cos, sin, grad_out.transpose(1, 2).contiguous(), dx, tokens, seq, *ctx.strides, heads, ctx.scale,
            ctx.eps, HEAD_DIM=head_dim, HAS_ROPE=ctx.has_rope, **launch,
        )  # fmt: skip
        return dx.transpose(1, 2), None, None, None, None


# --- the attention's sigmoid output gate -------------------------------------------------------------------------


def sigmoid_gate_eager(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return attn * torch.sigmoid(gate)


@triton.jit(do_not_specialize=["numel"])
def _sigmoid_gate_fwd_kernel(attn_ptr, gate_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    attn = tl.load(attn_ptr + offsets, mask=mask).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask).to(tl.float32)
    tl.store(out_ptr + offsets, attn * tl.sigmoid(gate), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "m_pad"])
def _sigmoid_gate_fp8_fwd_kernel(
    attn_ptr, gate_ptr, out_ptr, q_ptr, scale_t_ptr, n_rows, m_pad, width, k_blocks, BLOCK_K: tl.constexpr,
    ROWS: tl.constexpr,
):  # fmt: skip
    """The forward kernel's product by rows, also writing the rounded output's 1x128 E4M3 groups."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    groups = tl.program_id(1).to(tl.int64) * (BLOCK_K // 128) + tl.arange(0, BLOCK_K // 128)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < width) & (row < n_rows)
        attn = tl.load(attn_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        out = (attn * tl.sigmoid(gate)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * width + cols, out, mask=mask)
        codes, decode = quantize_row_groups(tl.reshape(out.to(tl.float32), (BLOCK_K // 128, 128)))
        tl.store(q_ptr + row * width + cols, tl.reshape(codes, (BLOCK_K,)), mask=mask)
        tl.store(scale_t_ptr + groups * m_pad + row, decode, mask=(groups < k_blocks) & (row < n_rows))


@triton.jit(do_not_specialize=["numel"])
def _sigmoid_gate_bwd_kernel(attn_ptr, gate_ptr, dout_ptr, dattn_ptr, dgate_ptr, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    attn = tl.load(attn_ptr + offsets, mask=mask).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask).to(tl.float32)
    dout = tl.load(dout_ptr + offsets, mask=mask).to(tl.float32)
    s = tl.sigmoid(gate)
    tl.store(dattn_ptr + offsets, dout * s, mask=mask)
    tl.store(dgate_ptr + offsets, dout * attn * s * (1.0 - s), mask=mask)


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn, gate):
        attn, gate = attn.contiguous(), gate.contiguous()
        out = torch.empty_like(attn)
        numel = attn.numel()
        grid = (triton.cdiv(numel, _ELEMENTWISE_BLOCK),)
        _sigmoid_gate_fwd_kernel[grid](attn, gate, out, numel, BLOCK=_ELEMENTWISE_BLOCK)
        ctx.save_for_backward(attn, gate)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        attn, gate = ctx.saved_tensors
        dattn, dgate = torch.empty_like(attn), torch.empty_like(gate)
        numel = attn.numel()
        grid = (triton.cdiv(numel, _ELEMENTWISE_BLOCK),)
        _sigmoid_gate_bwd_kernel[grid](
            attn, gate, grad_out.contiguous(), dattn, dgate, numel, BLOCK=_ELEMENTWISE_BLOCK
        )
        return dattn, dgate


class _SigmoidGateFP8(torch.autograd.Function):
    """:class:`_SigmoidGate`, also returning its output's 1x128 E4M3 codes and scales (no gradient)."""

    @staticmethod
    def forward(ctx, attn, gate):
        attn, gate = attn.contiguous(), gate.contiguous()
        width = attn.shape[-1]
        n_rows, block_k, row_tile = attn.numel() // width, 512, 4
        out = torch.empty_like(attn)
        qdata, scale_t = empty_fp8_rows(n_rows, width, attn.device)
        _sigmoid_gate_fp8_fwd_kernel[(triton.cdiv(n_rows, row_tile), triton.cdiv(width, block_k))](
            attn, gate, out, qdata, scale_t, n_rows, scale_t.shape[1], width, scale_t.shape[0], BLOCK_K=block_k,
            ROWS=row_tile, num_warps=4,
        )  # fmt: skip
        scale = scale_t.t()
        ctx.save_for_backward(attn, gate)
        ctx.mark_non_differentiable(qdata, scale)
        return out, qdata, scale

    @staticmethod
    def backward(ctx, grad_out, _grad_fp8, _grad_scale):
        return _SigmoidGate.backward(ctx, grad_out)


def sigmoid_gate(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``attn * sigmoid(gate)`` in one pass (fp32 inside) where the kernels apply."""
    if kernels_apply(attn) and attn.shape == gate.shape:
        return _SigmoidGate.apply(attn, gate)
    return sigmoid_gate_eager(attn, gate)


def sigmoid_gate_quant_fp8(attn: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`sigmoid_gate` and its output's 1x128 E4M3 codes and scales (no gradient), in one pass where the kernels
    apply."""
    if kernels_apply(attn) and attn.shape == gate.shape and attn.dtype == gate.dtype:
        return _SigmoidGateFP8.apply(attn, gate)
    out = sigmoid_gate_eager(attn, gate)
    return out, *quantize_activation_1x128(out)
