"""Kernels of the fused LoRA decoder block for Muse Glimmer's text layers, in bf16 with fp32 math.

``centered_rms_norm`` is one Triton pass per row for ``MuseGlimmerTextCenteredRMSNorm`` (``x * rsqrt(mean(x^2) + eps)
* (1 + w)``, cast back to the input dtype) with a frozen weight, as a LoRA run keeps it, so its backward writes only the
input's gradient. ``qk_norm_rope_backward`` is the closed-form backward of the attention's weightless QK RMSNorm, its
scale and RoPE, the math a fused QK kernel's backward computes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_FUSED_LORA_BLOCK_NORM=0`` runs the norm eagerly on CUDA too, for a GPU where the kernel fails to build.
_FUSED_NORM_ENABLED = env_flag("HALO_FUSED_LORA_BLOCK_NORM", True)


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


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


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
    """The fused norm on CUDA for a frozen weight; the eager math otherwise (CPU, a trainable weight, or the kernel
    disabled)."""
    if x.is_cuda and not weight.requires_grad and _FUSED_NORM_ENABLED:
        return _CenteredRMSNorm.apply(x, weight, eps)
    return centered_rms_norm_eager(x, weight, eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rotate_half_transposed(x: torch.Tensor) -> torch.Tensor:
    """The adjoint of :func:`rotate_half`: ``<rotate_half(a), b> == <a, rotate_half_transposed(b)>``."""
    half = x.shape[-1] // 2
    return torch.cat((x[..., half:], -x[..., :half]), dim=-1)


def qk_norm_rope(
    x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None, scale: float, eps: float
) -> torch.Tensor:
    """The attention's per-head path in one dtype: weightless RMSNorm over ``head_dim``, times ``scale``
    (``qk_scale_factor`` for queries, 1 for keys), then RoPE when ``cos``/``sin`` are given (a NoPE layer passes
    None). Upstream rounds to the input dtype after the norm and after each RoPE term; a fused kernel keeps fp32."""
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
    """The gradient of :func:`qk_norm_rope` with respect to ``x``, in closed form from ``x`` alone (nothing but the
    input is saved): RoPE's adjoint, the scale, then the weightless RMSNorm's ``rstd * (g - x_hat * mean(g *
    x_hat))``."""
    grad_normed = grad_out if cos is None else grad_out * cos + rotate_half_transposed(grad_out * sin)
    rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    x_hat = x * rstd
    g = grad_normed * scale
    return rstd * (g - x_hat * (g * x_hat).mean(-1, keepdim=True))
