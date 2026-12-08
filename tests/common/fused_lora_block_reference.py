"""References for the fused LoRA block's tests: RoPE's adjoint, the QK path in one dtype and its closed-form backward,
the packed GEMM's output split, and the whole model's refusal."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from halo.kernels.fused_lora_block import rotate_half
from halo.models.fused_lora_block import _decoder_layers, layer_refusal, model_refusal


def rotate_half_transposed(x: torch.Tensor) -> torch.Tensor:
    """The adjoint of ``rotate_half``: ``<rotate_half(a), b> == <a, rotate_half_transposed(b)>``."""
    half = x.shape[-1] // 2
    return torch.cat((x[..., half:], -x[..., :half]), dim=-1)


def qk_norm_rope_reference(
    x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None, scale: float, eps: float
) -> torch.Tensor:
    """The fused QK path's math in one dtype (``cos``/``sin`` broadcast against ``x`` as given)."""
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
    """The gradient of :func:`qk_norm_rope_reference` with respect to ``x`` in closed form from ``x`` alone, as the
    Triton backward computes it per row: RoPE's adjoint, the scale, then the weightless RMSNorm's backward."""
    grad_normed = grad_out if cos is None else grad_out * cos + rotate_half_transposed(grad_out * sin)
    rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    x_hat = x * rstd
    g = grad_normed * scale
    return rstd * (g - x_hat * (g * x_hat).mean(-1, keepdim=True))


def split_packed_output(packed: torch.Tensor, widths: Sequence[int]) -> tuple[torch.Tensor, ...]:
    """Each projection's columns of a packed GEMM's ``[..., sum(widths)]`` output, as views."""
    return packed.split(tuple(widths), dim=-1)


def fused_lora_block_refusal(model: nn.Module, *, use_liger_kernel: bool, use_fp8: bool) -> str | None:
    """Why the block would refuse ``model`` at install or at any layer's first call, or None."""
    if reason := model_refusal(model, use_liger_kernel=use_liger_kernel, use_fp8=use_fp8):
        return reason
    return next((r for name, layer in _decoder_layers(model) if (r := layer_refusal(name, layer))), None)
