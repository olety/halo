"""Kernels of the fused LoRA decoder block for Muse Glimmer: Triton passes with fp32 math for the eager chains of
``MuseGlimmerTextDecoderLayer`` and PEFT's LoRA Linear (the norms and residual junctions, the QK norm and RoPE, the
output gate, the LoRA sum), each beside the eager form it replaces. They run on CUDA tensors, or on CPU tensors under
``TRITON_INTERPRET=1``; elsewhere, or under ``HALO_FUSED_LORA_BLOCK_KERNELS=0``, each function runs its eager form."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from halo.env import env_flag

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


def _norm_launch(width: int) -> dict:
    """One row per program, the whole row in one block; Glimmer's 6,656 hidden width takes an 8,192-wide block."""
    block = triton.next_power_of_2(width)
    return {"BLOCK": block, "num_warps": 16 if block >= 8192 else 8 if block >= 2048 else 4}


# The row count changes with every micro-batch shape; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_fwd_kernel(
    x_ptr, w_ptr, out_ptr, rstd_ptr, n_rows, width, stride_x, stride_out, eps, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / width + eps)
    scale = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_out + cols, x * rstd * scale, mask=mask)
    tl.store(rstd_ptr + row, rstd)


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
        _centered_rms_norm_fwd_kernel[(n_rows,)](
            rows, weight, out, rstd, n_rows, width, rows.stride(0), out.stride(0), eps, **_norm_launch(width)
        )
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


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The fused norm for a frozen weight where the kernels apply; the eager math otherwise."""
    if kernels_apply(x) and not weight.requires_grad:
        return _CenteredRMSNorm.apply(x, weight, eps)
    return centered_rms_norm_eager(x, weight, eps)


# --- the residual junctions ---------------------------------------------------------------------------------------
# The layer adds each sub-block's normed output to the residual stream: ``h = residual + post_attention_norm(o)``, then
# ``pre_feedforward_norm(h)``; and ``residual + post_feedforward_norm(mlp_out)``. Each junction is one pass that rounds
# where eager rounds: the norm's output and the sum to the stream's dtype, and in the backward the norm's input gradient
# and the stream's summed gradient.


@triton.jit(do_not_specialize=["n_rows"])
def _norm_residual_fwd_kernel(x_ptr, res_ptr, w_ptr, out_ptr, rstd_ptr, n_rows, width, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / width + eps)
    scale = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (x * rstd * scale).to(out_ptr.dtype.element_ty).to(tl.float32)
    res = tl.load(res_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * width + cols, res + normed, mask=mask)
    tl.store(rstd_ptr + row, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _norm_residual_norm_fwd_kernel(
    x_ptr, res_ptr, w_ptr, next_w_ptr, h_ptr, y_ptr, rstd_ptr, next_rstd_ptr, n_rows, width, eps, next_eps,
    BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / width + eps)
    scale = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (x * rstd * scale).to(h_ptr.dtype.element_ty).to(tl.float32)
    res = tl.load(res_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    h = (res + normed).to(h_ptr.dtype.element_ty)
    tl.store(h_ptr + row * width + cols, h, mask=mask)
    h = h.to(tl.float32)
    next_rstd = 1.0 / tl.sqrt(tl.sum(h * h, axis=0) / width + next_eps)
    next_scale = 1.0 + tl.load(next_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * width + cols, h * next_rstd * next_scale, mask=mask)
    tl.store(rstd_ptr + row, rstd)
    tl.store(next_rstd_ptr + row, next_rstd)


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
        _norm_residual_fwd_kernel[(n_rows,)](rows, res, weight, out, rstd, n_rows, width, eps, **_norm_launch(width))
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
        _norm_residual_norm_fwd_kernel[(n_rows,)](
            rows, res, weight, next_weight, h, y, rstd, next_rstd, n_rows, width, eps, next_eps,
            **_norm_launch(width),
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


# --- QK norm, scale and RoPE -------------------------------------------------------------------------------------


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rotate_half_transposed(x: torch.Tensor) -> torch.Tensor:
    """The adjoint of :func:`rotate_half`: ``<rotate_half(a), b> == <a, rotate_half_transposed(b)>``."""
    half = x.shape[-1] // 2
    return torch.cat((x[..., half:], -x[..., :half]), dim=-1)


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
    if kernels_apply(x):
        return _QKNormRope.apply(x, cos, sin, 1.0 if scale is None else scale, eps)
    return qk_norm_rope_eager(x, cos, sin, scale, eps)


def qk_norm_rope_reference(
    x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None, scale: float, eps: float
) -> torch.Tensor:
    """The fused path's math in one dtype (``cos``/``sin`` broadcast against ``x`` as given), for the closed-form
    backward's tests."""
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * scale
    if cos is None:
        return normed
    return normed * cos + rotate_half(normed) * sin


def qk_norm_rope_backward(
    x: torch.Tensor,
    grad_out: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    eps: float,
) -> torch.Tensor:
    """The gradient of :func:`qk_norm_rope_reference` with respect to ``x``, in closed form from ``x`` alone (nothing
    but the input is saved): RoPE's adjoint, the scale, then the weightless RMSNorm's ``rstd * (g - x_hat * mean(g *
    x_hat))``. The Triton backward computes the same per row."""
    grad_normed = grad_out if cos is None else grad_out * cos + rotate_half_transposed(grad_out * sin)
    rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    x_hat = x * rstd
    g = grad_normed * scale
    return rstd * (g - x_hat * (g * x_hat).mean(-1, keepdim=True))


# Each program takes one token's BLOCK_H heads as a [BLOCK_H, head_dim] tile (eight of Glimmer's 32 query heads, both
# key heads); the token count changes with every micro-batch shape, so it is not specialized.
@triton.jit(do_not_specialize=["n_tokens"])
def _qk_norm_rope_fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, n_tokens, heads, scale, eps,
    HEAD_DIM: tl.constexpr, BLOCK_H: tl.constexpr, HAS_ROPE: tl.constexpr,
):  # fmt: skip
    token = tl.program_id(0).to(tl.int64)  # of a contiguous [tokens, heads, head_dim]
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, HEAD_DIM)
    mask = (h < heads)[:, None]
    rows = (token * heads + h)[:, None] * HEAD_DIM
    x = tl.load(x_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
    factor = scale / tl.sqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)
    if HAS_ROPE:
        half: tl.constexpr = HEAD_DIM // 2
        partner = tl.where(d < half, d + half, d - half)
        sign = tl.where(d < half, -1.0, 1.0)  # rotate_half(x)[d] = sign[d] * x[partner[d]]
        x_partner = tl.load(x_ptr + rows + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        cos = tl.load(cos_ptr + token * HEAD_DIM + d).to(tl.float32)[None, :]
        sin = tl.load(sin_ptr + token * HEAD_DIM + d).to(tl.float32)[None, :]
        out = (x * cos + sign[None, :] * x_partner * sin) * factor[:, None]
    else:
        out = x * factor[:, None]
    tl.store(out_ptr + rows + d[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _qk_norm_rope_bwd_kernel(
    x_ptr, cos_ptr, sin_ptr, dout_ptr, dx_ptr, n_tokens, heads, scale, eps,
    HEAD_DIM: tl.constexpr, BLOCK_H: tl.constexpr, HAS_ROPE: tl.constexpr,
):  # fmt: skip
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, HEAD_DIM)
    mask = (h < heads)[:, None]
    rows = (token * heads + h)[:, None] * HEAD_DIM
    x = tl.load(x_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)
    if HAS_ROPE:
        half: tl.constexpr = HEAD_DIM // 2
        partner = tl.where(d < half, d + half, d - half)
        sign = tl.where(d < half, -1.0, 1.0)
        cos = tl.load(cos_ptr + token * HEAD_DIM + d).to(tl.float32)[None, :]
        sin_partner = tl.load(sin_ptr + token * HEAD_DIM + partner).to(tl.float32)[None, :]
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


def _rope_tables(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``[batch, seq, head_dim]`` contiguous, broadcast over the batch when the table holds one row."""
    return table.expand(x.shape[0], x.shape[1], x.shape[3]).contiguous()


class _QKNormRope(torch.autograd.Function):
    """On ``[batch, heads, seq, head_dim]``, run as the ``[batch, seq, heads, head_dim]`` rows it transposes back to;
    saves that input and the RoPE tables, and the backward recomputes ``rstd`` per row."""

    @staticmethod
    def forward(ctx, x, cos, sin, scale: float, eps: float):
        x = x.transpose(1, 2).contiguous()
        batch, seq, heads, head_dim = x.shape
        tokens = batch * seq
        has_rope = cos is not None
        if has_rope:
            cos, sin = _rope_tables(x, cos), _rope_tables(x, sin)
        out = torch.empty_like(x)
        grid, launch = _qk_launch(tokens, heads)
        _qk_norm_rope_fwd_kernel[grid](
            x, cos if has_rope else x, sin if has_rope else x, out, tokens, heads, scale, eps,
            HEAD_DIM=head_dim, HAS_ROPE=has_rope, **launch,
        )  # fmt: skip
        ctx.save_for_backward(x, *((cos, sin) if has_rope else ()))
        ctx.scale, ctx.eps, ctx.has_rope = scale, eps, has_rope
        return out.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad_out):
        x, *tables = ctx.saved_tensors
        cos, sin = tables if ctx.has_rope else (x, x)
        batch, seq, heads, head_dim = x.shape
        tokens = batch * seq
        dx = torch.empty_like(x)
        grid, launch = _qk_launch(tokens, heads)
        _qk_norm_rope_bwd_kernel[grid](
            x, cos, sin, grad_out.transpose(1, 2).contiguous(), dx, tokens, heads, ctx.scale, ctx.eps,
            HEAD_DIM=head_dim, HAS_ROPE=ctx.has_rope, **launch,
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


def sigmoid_gate(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``attn * sigmoid(gate)`` in one pass (fp32 inside) where the kernels apply."""
    if kernels_apply(attn) and attn.shape == gate.shape:
        return _SigmoidGate.apply(attn, gate)
    return sigmoid_gate_eager(attn, gate)


# --- PEFT's LoRA sum -----------------------------------------------------------------------------------------------


def lora_add_eager(base: torch.Tensor, lora: torch.Tensor, scaling: float) -> torch.Tensor:
    """PEFT's ``Linear.forward`` tail: ``result = result + lora_B(...) * scaling``, then ``result.to(result dtype)``."""
    return (base + lora * scaling).to(base.dtype)


@triton.jit(do_not_specialize=["numel"])
def _lora_add_fwd_kernel(
    base_ptr, lora_ptr, out_ptr, numel, scaling, LORA_BF16: tl.constexpr, SUM_BF16: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    base = tl.load(base_ptr + offsets, mask=mask).to(tl.float32)
    term = tl.load(lora_ptr + offsets, mask=mask).to(tl.float32) * scaling
    if LORA_BF16:  # torch rounds ``lora * scaling`` to the lora dtype
        term = term.to(tl.bfloat16).to(tl.float32)
    total = base + term
    if SUM_BF16:
        total = total.to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + offsets, total, mask=mask)


@triton.jit(do_not_specialize=["numel"])
def _scaled_cast_kernel(src_ptr, out_ptr, numel, scaling, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    value = tl.load(src_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, value.to(out_ptr.dtype.element_ty).to(tl.float32) * scaling, mask=mask)


class _LoRAAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, lora, scaling: float):
        base, lora = base.contiguous(), lora.contiguous()
        out = torch.empty_like(base)
        numel = base.numel()
        grid = (triton.cdiv(numel, _ELEMENTWISE_BLOCK),)
        sum_dtype = torch.promote_types(base.dtype, lora.dtype)
        _lora_add_fwd_kernel[grid](
            base, lora, out, numel, scaling,
            LORA_BF16=lora.dtype == torch.bfloat16, SUM_BF16=sum_dtype == torch.bfloat16, BLOCK=_ELEMENTWISE_BLOCK,
        )  # fmt: skip
        ctx.scaling, ctx.lora_dtype = scaling, lora.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        # Eager: the cast's backward and the sum's give the base the gradient unchanged (exact, as it came in the base
        # dtype) and ``grad.to(lora dtype) * scaling`` to the lora term.
        grad_out = grad_out.contiguous()
        dlora = torch.empty(grad_out.shape, device=grad_out.device, dtype=ctx.lora_dtype)
        numel = grad_out.numel()
        grid = (triton.cdiv(numel, _ELEMENTWISE_BLOCK),)
        _scaled_cast_kernel[grid](grad_out, dlora, numel, ctx.scaling, BLOCK=_ELEMENTWISE_BLOCK)
        return grad_out, dlora, None


def lora_add(base: torch.Tensor, lora: torch.Tensor, scaling: float) -> torch.Tensor:
    """:func:`lora_add_eager` in one pass where the kernels apply (bf16 or fp32 operands of one shape)."""
    supported = {torch.bfloat16, torch.float32}
    if kernels_apply(base) and base.shape == lora.shape and {base.dtype, lora.dtype} <= supported:
        return _LoRAAdd.apply(base, lora, scaling)
    return lora_add_eager(base, lora, scaling)
