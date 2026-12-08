"""BF16 kernels of the opt-in fused LoRA decoder block for Qwen3 dense models: Llama-mode RMSNorm and fused
residual+RMSNorm, weighted QK-norm + RoPE (matching stock BF16 intermediate rounding boundaries), and guarded
activation-free Philox-recomputed LoRA dropout + ``lora_A``. Every kernel runs on CUDA tensors (or on CPU under
``TRITON_INTERPRET=1``) and falls back to exact eager ops elsewhere or when ``HALO_FUSED_LORA_BLOCK_KERNELS=0``."""

from __future__ import annotations

import os
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.stock_dropout import dropout_rows, replica_matches_device

KERNELS_SWITCH = "HALO_FUSED_LORA_BLOCK_KERNELS"
_INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"


def kernels_apply(t: torch.Tensor) -> bool:
    """Whether the Triton kernels run for a tensor on ``t``'s device."""
    return env_flag(KERNELS_SWITCH, True) and (t.is_cuda or _INTERPRETED)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    return t.view(-1, t.shape[-1])


def _norm_launch(width: int) -> dict:
    block = max(16, triton.next_power_of_2(width))
    return {"BLOCK": block, "num_warps": 16 if block >= 8192 else 8 if block >= 2048 else 4}


def _qk_launch(tokens: int, heads: int) -> tuple[tuple[int, int], dict]:
    block_h = min(triton.next_power_of_2(heads), 8)
    return (tokens, triton.cdiv(heads, block_h)), {"BLOCK_H": block_h, "num_warps": 4}


def _rope_table(table: torch.Tensor) -> tuple[torch.Tensor, int]:
    """A ``[batch or 1, seq, head_dim]`` table with contiguous rows and its batch stride (0 when broadcast)."""
    if table.stride(-1) != 1 or table.stride(-2) != table.shape[-1]:
        table = table.contiguous()
    return table, table.stride(0) if table.shape[0] > 1 else 0


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


# --- Llama-mode RMSNorm and residual + RMSNorm ---------------------------------------------------------------------


def llama_rms_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``Qwen3RMSNorm.forward``: fp32 variance and rsqrt, cast back to ``x.dtype``, then multiply by ``weight``."""
    x32 = x.float()
    normed = (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)
    return weight * normed


@triton.jit(do_not_specialize=["n_rows"])
def _llama_rms_norm_fwd_kernel(
    x_ptr, res_ptr, w_ptr, h_ptr, y_ptr, rstd_ptr, n_rows, width, eps, HAS_RES: tl.constexpr, BLOCK: tl.constexpr
):
    """``LlamaRMSNorm(x)`` when ``HAS_RES=False``, or ``h = residual + x; y = LlamaRMSNorm(h)`` when ``HAS_RES=True``.
    Rounds the residual sum and the normalized activations to the output dtype before the weight multiply, matching
    ``Qwen3RMSNorm`` rounding boundaries."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=0.0)
    if HAS_RES:
        res = tl.load(res_ptr + row * width + cols, mask=mask, other=0.0)
        h = (x.to(tl.float32) + res.to(tl.float32)).to(h_ptr.dtype.element_ty)
        tl.store(h_ptr + row * width + cols, h, mask=mask)
    else:
        h = x
    h32 = h.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(h32 * h32, axis=0) / width + eps)
    normed = (h32 * rstd).to(y_ptr.dtype.element_ty)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    y = (normed.to(tl.float32) * w.to(tl.float32)).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + row * width + cols, y, mask=mask)
    tl.store(rstd_ptr + row, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _llama_rms_norm_bwd_kernel(
    h_ptr, w_ptr, rstd_ptr, dy_ptr, dh_ptr, dx_ptr, n_rows, width, stride_h, stride_dy, stride_dh,
    HAS_DH: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """Backward of Llama-mode RMSNorm for a frozen weight, matching stock rounding at the weight-multiply gradient
    boundary; with ``HAS_DH=True``, adds the incoming residual gradient ``dh`` onto the norm's input gradient."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    dx_ty = dx_ptr.dtype.element_ty
    h = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    h_hat = h * rstd
    g = (dy * w).to(dx_ty).to(tl.float32)
    dx = (rstd * (g - h_hat * (tl.sum(g * h_hat, axis=0) / width))).to(dx_ty)
    if HAS_DH:
        dh = tl.load(dh_ptr + row * stride_dh + cols, mask=mask, other=0.0).to(tl.float32)
        dx = (dx.to(tl.float32) + dh).to(dx_ty)
    tl.store(dx_ptr + row * width + cols, dx, mask=mask)


class _LlamaRMSNorm(torch.autograd.Function):
    """Saves the input and one fp32 ``rstd`` per row; the frozen weight gets no gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        rows = _as_rows(x)
        w = weight.contiguous()
        n_rows, width = rows.shape
        out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _llama_rms_norm_fwd_kernel[(n_rows,)](
            rows, rows, w, out, out, rstd, n_rows, width, eps, HAS_RES=False, **_norm_launch(width)
        )
        ctx.save_for_backward(rows, w, rstd)
        ctx.shape = x.shape
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        rows, weight, rstd = ctx.saved_tensors
        n_rows, width = rows.shape
        dy = _as_rows(grad_out)
        dx = torch.empty_like(rows, memory_format=torch.contiguous_format)
        _llama_rms_norm_bwd_kernel[(n_rows,)](
            rows, weight, rstd, dy, dy, dx, n_rows, width, rows.stride(0), dy.stride(0), dy.stride(0),
            HAS_DH=False, **_norm_launch(width),
        )  # fmt: skip
        return dx.view(ctx.shape), None, None


class _ResidualAddLlamaRMSNorm(torch.autograd.Function):
    """``h = residual + x`` and ``y = LlamaRMSNorm(h)`` in one pass. Since ``dh/dx == dh/dresidual == 1``, the fused
    backward computes ``d_total = grad_h + rms_norm_bwd(h, grad_y)`` once and returns it for each branch needing it."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        rows, res = _as_rows(x), _as_rows(residual)
        w = weight.contiguous()
        n_rows, width = rows.shape
        h = torch.empty_like(rows)
        y = torch.empty_like(rows)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _llama_rms_norm_fwd_kernel[(n_rows,)](
            rows, res, w, h, y, rstd, n_rows, width, eps, HAS_RES=True, **_norm_launch(width)
        )
        ctx.save_for_backward(h, w, rstd)
        ctx.shape = x.shape
        return h.view(x.shape), y.view(x.shape)

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor | None, grad_y: torch.Tensor | None):
        need_x, need_res = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_x or need_res):
            return None, None, None, None
        h, weight, rstd = ctx.saved_tensors
        n_rows, width = h.shape
        if grad_y is None:
            return (grad_h if need_x else None), (grad_h if need_res else None), None, None
        dy = _as_rows(grad_y)
        dh = _as_rows(grad_h) if grad_h is not None else dy
        d_total = torch.empty_like(h, memory_format=torch.contiguous_format)
        _llama_rms_norm_bwd_kernel[(n_rows,)](
            h, weight, rstd, dy, dh, d_total, n_rows, width, h.stride(0), dy.stride(0), dh.stride(0),
            HAS_DH=grad_h is not None, **_norm_launch(width),
        )  # fmt: skip
        d_view = d_total.view(ctx.shape)
        return (d_view if need_x else None), (d_view if need_res else None), None, None


def llama_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused Llama-mode RMSNorm for a frozen same-dtype weight where the kernels apply; exact eager math otherwise."""
    if (
        kernels_apply(x)
        and x.numel() > 0
        and x.dtype == weight.dtype
        and weight.ndim == 1
        and weight.shape[0] == x.shape[-1]
        and not weight.requires_grad
    ):
        return _LlamaRMSNorm.apply(x, weight, eps)
    return llama_rms_norm_eager(x, weight, eps)


def residual_add_llama_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(h = residual + x, LlamaRMSNorm(h))`` in one pass where the kernels apply; exact eager ops otherwise."""
    if (
        kernels_apply(x)
        and x.numel() > 0
        and x.shape == residual.shape
        and x.dtype == residual.dtype == weight.dtype
        and weight.ndim == 1
        and weight.shape[0] == x.shape[-1]
        and not weight.requires_grad
    ):
        return _ResidualAddLlamaRMSNorm.apply(x, residual, weight, eps)
    h = residual + x
    return h, llama_rms_norm_eager(h, weight, eps)


# --- Weighted QK-norm + RoPE (Qwen3Attention) ----------------------------------------------------------------------


def weighted_qk_norm_rope_eager(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    """``Qwen3Attention``'s per-head RMSNorm and RoPE on ``x`` of shape ``[batch, seq, heads, head_dim]``, returning
    ``[batch, heads, seq, head_dim]``."""
    normed = llama_rms_norm_eager(x, weight, eps).transpose(1, 2)
    cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)
    return (normed * cos_u) + (rotate_half(normed) * sin_u)


@triton.jit(do_not_specialize=["n_tokens", "seq", "cos_stride", "sin_stride"])
def _weighted_qk_norm_rope_fwd_kernel(
    x_ptr, w_ptr, cos_ptr, sin_ptr, out_ptr, n_tokens, seq, cos_stride, sin_stride, heads, eps,
    HEAD_DIM: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Fused Llama-mode per-head RMSNorm (frozen weight ``w``) + RoPE on contiguous ``[tokens, heads, D]``, rounding
    each RoPE product to output dtype before adding to match stock eager ``(normed * cos) + (rotate_half * sin)``."""
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, HEAD_DIM)
    mask = (h < heads)[:, None]
    rows = (token * heads + h)[:, None] * HEAD_DIM
    half: tl.constexpr = HEAD_DIM // 2
    partner = tl.where(d < half, d + half, d - half)
    sign = tl.where(d < half, -1.0, 1.0)

    x = tl.load(x_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
    x_p = tl.load(x_ptr + rows + partner[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)[:, None]

    w = tl.load(w_ptr + d).to(tl.float32)[None, :]
    w_p = tl.load(w_ptr + partner).to(tl.float32)[None, :]
    out_ty = out_ptr.dtype.element_ty
    normed = ((x * rstd).to(out_ty).to(tl.float32) * w).to(out_ty).to(tl.float32)
    normed_p = ((x_p * rstd).to(out_ty).to(tl.float32) * w_p).to(out_ty).to(tl.float32)

    position = (token % seq) * HEAD_DIM + d
    cos = tl.load(cos_ptr + (token // seq) * cos_stride + position).to(tl.float32)[None, :]
    sin = tl.load(sin_ptr + (token // seq) * sin_stride + position).to(tl.float32)[None, :]
    prod_cos = (normed * cos).to(out_ty).to(tl.float32)
    prod_sin = (sign[None, :] * normed_p * sin).to(out_ty).to(tl.float32)
    out = (prod_cos + prod_sin).to(out_ty)
    tl.store(out_ptr + rows + d[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "seq", "cos_stride", "sin_stride"])
def _weighted_qk_norm_rope_bwd_kernel(
    x_ptr, w_ptr, cos_ptr, sin_ptr, dout_ptr, dx_ptr, n_tokens, seq, cos_stride, sin_stride, heads, eps,
    HEAD_DIM: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Backward of :func:`_weighted_qk_norm_rope_fwd_kernel` for a frozen weight ``w``, preserving stock dtype
    rounding boundaries at the RoPE products, their sum, and the RMSNorm weight gradient."""
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, HEAD_DIM)
    mask = (h < heads)[:, None]
    rows = (token * heads + h)[:, None] * HEAD_DIM
    half: tl.constexpr = HEAD_DIM // 2
    partner = tl.where(d < half, d + half, d - half)
    sign = tl.where(d < half, -1.0, 1.0)

    dx_ty = dx_ptr.dtype.element_ty
    x = tl.load(x_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
    dout_p = tl.load(dout_ptr + rows + partner[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)[:, None]

    position = (token % seq) * HEAD_DIM
    cos = tl.load(cos_ptr + (token // seq) * cos_stride + position + d).to(tl.float32)[None, :]
    sin_p = tl.load(sin_ptr + (token // seq) * sin_stride + position + partner).to(tl.float32)[None, :]
    w = tl.load(w_ptr + d).to(tl.float32)[None, :]

    g_cos = (dout * cos).to(dx_ty).to(tl.float32)
    g_sin = (-sign[None, :] * dout_p * sin_p).to(dx_ty).to(tl.float32)
    d_normed = (g_cos + g_sin).to(dx_ty).to(tl.float32)
    g = (d_normed * w).to(dx_ty).to(tl.float32)
    x_hat = x * rstd
    dx = (rstd * (g - x_hat * (tl.sum(g * x_hat, axis=1) / HEAD_DIM)[:, None])).to(dx_ty)
    tl.store(dx_ptr + rows + d[None, :], dx, mask=mask)


class _WeightedQKNormRope(torch.autograd.Function):
    """Fused QK-norm + RoPE on ``[batch, seq, heads, head_dim]``, returning ``[batch, heads, seq, head_dim]``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float):
        x = x.contiguous()
        w = weight.contiguous()
        batch, seq, heads, head_dim = x.shape
        tokens = batch * seq
        (cos, cos_stride), (sin, sin_stride) = _rope_table(cos), _rope_table(sin)
        out = torch.empty_like(x)
        grid, launch = _qk_launch(tokens, heads)
        _weighted_qk_norm_rope_fwd_kernel[grid](
            x, w, cos, sin, out, tokens, seq, cos_stride, sin_stride, heads, eps, HEAD_DIM=head_dim, **launch
        )
        ctx.save_for_backward(x, w, cos, sin)
        ctx.eps, ctx.strides = eps, (cos_stride, sin_stride)
        return out.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        x, weight, cos, sin = ctx.saved_tensors
        batch, seq, heads, head_dim = x.shape
        tokens = batch * seq
        dout = grad_out.transpose(1, 2).contiguous()
        dx = torch.empty_like(x)
        grid, launch = _qk_launch(tokens, heads)
        _weighted_qk_norm_rope_bwd_kernel[grid](
            x, weight, cos, sin, dout, dx, tokens, seq, *ctx.strides, heads, ctx.eps, HEAD_DIM=head_dim, **launch
        )
        return dx, None, None, None, None


def weighted_qk_norm_rope(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    """Fused Qwen3 QK-norm + RoPE on ``[batch, seq, heads, head_dim]`` -> ``[batch, heads, seq, head_dim]``."""
    tables_fit = (
        x.ndim == 4
        and cos.ndim == 3
        and sin.ndim == 3
        and cos.shape[0] in (1, x.shape[0])
        and cos.shape[1:] == sin.shape[1:] == (x.shape[1], x.shape[3])
    )
    head_dim = x.shape[-1]
    power_of_two = head_dim >= 2 and (head_dim & (head_dim - 1)) == 0
    same_dtype = x.dtype == weight.dtype == cos.dtype == sin.dtype
    if (
        kernels_apply(x)
        and x.numel() > 0
        and tables_fit
        and power_of_two
        and same_dtype
        and weight.ndim == 1
        and weight.shape[0] == head_dim
        and not weight.requires_grad
    ):
        return _WeightedQKNormRope.apply(x, weight, cos, sin, eps)
    return weighted_qk_norm_rope_eager(x, weight, cos, sin, eps)


# --- Activation-free Philox-recomputed LoRA dropout + lora_A -------------------------------------------------------


def _draw(x: torch.Tensor, p: float, numel: int, first: int, seed: int, offset: int, drawn: bool) -> torch.Tensor:
    """The dropped input: ``x``'s rows of the larger draw by the replica when ``drawn``, else ``native_dropout`` (which
    advances the generator by the spec's own increment)."""
    if drawn:
        return dropout_rows(x, p, numel=numel, first=first, seed=seed, offset=offset)[0]
    return torch.ops.aten.native_dropout(x, p, True)[0]


class _RecomputedDropoutLoraA(torch.autograd.Function):
    """``F.linear(dropout(x), lora_a_weight)`` without saving ``drop_x`` or the bool dropout mask across the layer:
    saves only the shared input ``x`` and the Philox4x32-10 ``(numel, first, seed, offset)`` draw spec, recomputing the
    bit-exact mask and dropped input in backward via :func:`~halo.kernels.stock_dropout.dropout_rows`. ``drawn``: the
    forward draws its rows of a larger draw by the same replica (a micro-batch under ``StockDropoutStream``)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        lora_a_weight: torch.Tensor,
        p: float,
        numel: int,
        first: int,
        seed: int,
        offset: int,
        drawn: bool,
    ) -> torch.Tensor:
        drop_x = _draw(x, p, numel, first, seed, offset, drawn)
        h = F.linear(drop_x, lora_a_weight)
        ctx.save_for_backward(x, lora_a_weight)
        ctx.spec = (p, numel, first, seed, offset)
        return h

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor):
        x, lora_a_weight = ctx.saved_tensors
        p, numel, first, seed, offset = ctx.spec
        drop_x, mask = dropout_rows(x, p, numel=numel, first=first, seed=seed, offset=offset)
        gh2d = grad_h.to(lora_a_weight.dtype).reshape(-1, grad_h.shape[-1])
        dx = d_weight = None
        if ctx.needs_input_grad[1]:
            d_weight = torch.mm(gh2d.t(), drop_x.reshape(-1, drop_x.shape[-1]))
        del drop_x
        if ctx.needs_input_grad[0]:
            d_drop = torch.mm(gh2d, lora_a_weight).view(x.shape)
            dx = torch.ops.aten.native_dropout_backward(d_drop, mask, 1.0 / (1.0 - p))
        return dx, d_weight, None, None, None, None, None, None


class _SwiGLURecomputedDropoutLoraA(torch.autograd.Function):
    """``F.linear(dropout(act), lora_a_weight)`` for ``mlp.down_proj`` where ``act = swiglu_combine(gate, up)``: saves
    only ``(gate, up)`` (already retained by SwiGLU) instead of ``act``, ``drop_act``, or the bool mask, recomputing
    ``act`` through the exact same ``swiglu_combine`` callable and its exact Philox mask in backward."""

    @staticmethod
    def forward(
        ctx,
        act: torch.Tensor,
        gate: torch.Tensor,
        up: torch.Tensor,
        lora_a_weight: torch.Tensor,
        p: float,
        numel: int,
        first: int,
        seed: int,
        offset: int,
        drawn: bool,
        swiglu_combine: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        drop_act = _draw(act, p, numel, first, seed, offset, drawn)
        h = F.linear(drop_act, lora_a_weight)
        ctx.save_for_backward(gate, up, lora_a_weight)
        ctx.spec = (p, numel, first, seed, offset)
        ctx.swiglu_combine = swiglu_combine
        return h

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor):
        gate, up, lora_a_weight = ctx.saved_tensors
        p, numel, first, seed, offset = ctx.spec
        with torch.no_grad():
            act = ctx.swiglu_combine(gate, up)
            if not act.is_contiguous():
                act = act.contiguous()
        drop_act, mask = dropout_rows(act, p, numel=numel, first=first, seed=seed, offset=offset)
        del act
        gh2d = grad_h.to(lora_a_weight.dtype).reshape(-1, grad_h.shape[-1])
        d_act = d_weight = None
        if ctx.needs_input_grad[3]:
            d_weight = torch.mm(gh2d.t(), drop_act.reshape(-1, drop_act.shape[-1]))
        del drop_act
        if ctx.needs_input_grad[0]:
            d_drop = torch.mm(gh2d, lora_a_weight).view(gate.shape)
            d_act = torch.ops.aten.native_dropout_backward(d_drop, mask, 1.0 / (1.0 - p))
        return d_act, None, None, d_weight, None, None, None, None, None, None, None


def _has_hooks(module: nn.Module) -> bool:
    hooks = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    return any(getattr(module, h) for h in hooks)


def _has_hooks_or_instance_forward(module: nn.Module) -> bool:
    return "forward" in vars(module) or _has_hooks(module)


def _dropout_stream(module: nn.Module):
    """The ``StockDropoutStream`` owning ``module.forward`` now, or None (duck-typed to keep kernels below models)."""
    bound = vars(module).get("forward")
    owner = getattr(getattr(bound, "func", None), "__self__", None)
    return owner if getattr(owner, "_halo_dropout_stream", False) and bound.args[:1] == (module,) else None


def _recompute_dropout_module_ok(dropout: nn.Module, lora_a: nn.Module, x: torch.Tensor) -> bool:
    """Device-independent guards for :func:`_can_recompute_dropout`: plain unhooked ``nn.Dropout`` + bias-free
    ``nn.Linear``, contiguous 16-byte-aligned input matching ``lora_a.weight.dtype`` and any active autocast dtype."""
    if not (
        type(dropout) is nn.Dropout
        and type(lora_a) is nn.Linear
        and lora_a.bias is None
        and dropout.training
        and 0.0 < dropout.p < 1.0
        and not dropout.inplace
        and x.numel() > 0
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and x.dtype == lora_a.weight.dtype
        and not _has_hooks(dropout)
        and ("forward" not in vars(dropout) or _dropout_stream(dropout) is not None)
        and not _has_hooks_or_instance_forward(lora_a)
    ):
        return False
    device = x.device.type
    return not torch.is_autocast_enabled(device) or torch.get_autocast_dtype(device) == lora_a.weight.dtype


def _can_recompute_dropout(dropout: nn.Module, lora_a: nn.Module, x: torch.Tensor) -> bool:
    """Only plain, unhooked ``nn.Dropout`` + bias-free ``nn.Linear`` on a contiguous, 16-byte-aligned CUDA tensor
    matching ``lora_a.weight.dtype`` (and any active autocast dtype) on a device where ``dropout_rows`` matches
    ``native_dropout`` bit-for-bit. Under ``StockDropoutStream`` (which binds ``dropout.forward``) it recomputes the
    stream's own rows of the step's one draw."""
    return x.is_cuda and _recompute_dropout_module_ok(dropout, lora_a, x) and replica_matches_device(x.device.index)


def lora_a_with_dropout(
    x: torch.Tensor,
    dropout: nn.Module,
    lora_a: nn.Linear,
    *,
    recompute_dropout: bool = False,
    swiglu_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
    swiglu_combine: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """``lora_a(dropout(x))``; under ``recompute_dropout`` on CUDA when :func:`_can_recompute_dropout` passes, avoids
    saving ``drop_x`` and the bool mask across the layer while keeping bit-exact Philox dropout masks."""
    if recompute_dropout and _can_recompute_dropout(dropout, lora_a, x):
        stream = _dropout_stream(dropout)
        if stream is not None:
            spec = (*stream.draw(dropout, x), True)
        else:
            gen = torch.cuda.default_generators[x.device.index]
            spec = (x.numel(), 0, gen.initial_seed(), gen.get_offset(), False)
        if swiglu_inputs is not None and swiglu_combine is not None:
            gate, up = swiglu_inputs
            if gate.dtype == up.dtype == x.dtype and gate.shape == up.shape == x.shape:
                return _SwiGLURecomputedDropoutLoraA.apply(
                    x, gate, up, lora_a.weight, dropout.p, *spec, swiglu_combine
                )
        return _RecomputedDropoutLoraA.apply(x, lora_a.weight, dropout.p, *spec)
    return lora_a(dropout(x))
