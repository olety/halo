"""Triton kernels and 2-D LoRA ops for Qwen3 host collapse: Llama RMSNorm, fused residual + RMSNorm, fused weighted
Q+K RMSNorm + RoPE, zero-sync chunked bf16-in/fp32-math cross-entropy with token accuracy, in-place LoRA up projection,
and multi-output frozen linear with in-place input-gradient accumulation."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_up_accumulate import LoRATerm

_INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
# Target bf16 chunk size (~297 MiB at V=151,936, ~1k rows) so chunked CE stays small and static-shaped for CUDA graphs.
_CE_CHUNK_ELEMENTS = 1024 * 151936


def qwen3_kernels_apply(t: torch.Tensor) -> bool:
    """Whether Qwen3 Triton kernels run on ``t``'s device."""
    return t.is_cuda or _INTERPRETED


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    return t.view(-1, t.shape[-1])


def _norm_launch(width: int) -> dict:
    block = triton.next_power_of_2(width)
    return {"BLOCK": block, "num_warps": 16 if block >= 8192 else 8 if block >= 2048 else 4}


# --- Llama RMSNorm and fused residual + Llama RMSNorm --------------------------------------------------------------


def llama_rms_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``Qwen3RMSNorm`` / Llama-mode ``LigerRMSNorm``: fp32 variance, cast ``x * rstd`` to input dtype, then ``* w``."""
    x32 = x.float()
    normed = (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
    return normed * weight


@triton.jit(do_not_specialize=["n_rows"])
def _llama_rms_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    h_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    width,
    eps,
    HAS_RES: tl.constexpr,
    STORE_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        res = tl.load(res_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        h_cast = (res + x).to(y_ptr.dtype.element_ty)
        if STORE_H:
            tl.store(h_ptr + row * width + cols, h_cast, mask=mask)
        h32 = h_cast.to(tl.float32)
    else:
        h32 = x
    rstd = tl.rsqrt(tl.sum(h32 * h32, axis=0) / width + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    h_hat = (h32 * rstd).to(y_ptr.dtype.element_ty)
    y = (h_hat.to(tl.float32) * w).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + row * width + cols, y, mask=mask)
    tl.store(rstd_ptr + row, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _llama_rms_norm_bwd_kernel(
    h_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dh_in_ptr,
    dx_ptr,
    n_rows,
    width,
    HAS_DH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    h = tl.load(h_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    h_hat = h * rstd
    g = dy * w
    dx = (rstd * (g - h_hat * (tl.sum(g * h_hat, axis=0) / width))).to(dx_ptr.dtype.element_ty)
    if HAS_DH:
        dh_in = tl.load(dh_in_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        dx = (dx.to(tl.float32) + dh_in).to(dx_ptr.dtype.element_ty)
    tl.store(dx_ptr + row * width + cols, dx, mask=mask)


class _LlamaRMSNorm(torch.autograd.Function):
    """Frozen-weight Llama RMSNorm on 2-D/3-D rows."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        rows = _as_rows(x)
        n_rows, width = rows.shape
        out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _llama_rms_norm_fwd_kernel[(n_rows,)](
            rows,
            rows,
            weight,
            out,
            out,
            rstd,
            n_rows,
            width,
            eps,
            HAS_RES=False,
            STORE_H=False,
            **_norm_launch(width),
        )
        ctx.save_for_backward(rows, weight, rstd)
        ctx.shape = x.shape
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows, weight, rstd = ctx.saved_tensors
        n_rows, width = rows.shape
        dy = _as_rows(grad_out)
        dx = torch.empty_like(rows)
        _llama_rms_norm_bwd_kernel[(n_rows,)](
            rows,
            weight,
            rstd,
            dy,
            dy,
            dx,
            n_rows,
            width,
            HAS_DH=False,
            **_norm_launch(width),
        )
        return dx.view(ctx.shape), None, None


class _ResidualLlamaRMSNorm(torch.autograd.Function):
    """``h = residual + delta`` and ``y = LlamaRMSNorm(h, w, eps)`` in one pass; both inputs share ``dh``."""

    @staticmethod
    def forward(
        ctx, residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res_rows, delta_rows = _as_rows(residual), _as_rows(delta)
        n_rows, width = res_rows.shape
        h = torch.empty((n_rows, width), device=residual.device, dtype=residual.dtype)
        y = torch.empty((n_rows, width), device=residual.device, dtype=residual.dtype)
        rstd = torch.empty(n_rows, device=residual.device, dtype=torch.float32)
        _llama_rms_norm_fwd_kernel[(n_rows,)](
            delta_rows,
            res_rows,
            weight,
            h,
            y,
            rstd,
            n_rows,
            width,
            eps,
            HAS_RES=True,
            STORE_H=True,
            **_norm_launch(width),
        )
        ctx.save_for_backward(h, weight, rstd)
        ctx.shape = residual.shape
        return h.view(residual.shape), y.view(residual.shape)

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor | None, grad_y: torch.Tensor | None):
        h, weight, rstd = ctx.saved_tensors
        n_rows, width = h.shape
        if grad_y is None:
            return grad_h, grad_h, None, None
        dy = _as_rows(grad_y)
        dh_in = _as_rows(grad_h) if grad_h is not None else dy
        dx = torch.empty_like(h)
        _llama_rms_norm_bwd_kernel[(n_rows,)](
            h,
            weight,
            rstd,
            dy,
            dh_in,
            dx,
            n_rows,
            width,
            HAS_DH=grad_h is not None,
            **_norm_launch(width),
        )
        dx_view = dx.view(ctx.shape)
        return dx_view, dx_view, None, None


def llama_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Llama RMSNorm through Triton for a frozen weight on CUDA, else eager."""
    if qwen3_kernels_apply(x) and not weight.requires_grad:
        return _LlamaRMSNorm.apply(x, weight, eps)
    return llama_rms_norm_eager(x, weight, eps)


def residual_llama_rms_norm(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(h = residual + delta, LlamaRMSNorm(h, weight, eps))`` in one pass where Triton applies."""
    if (
        qwen3_kernels_apply(residual)
        and residual.shape == delta.shape
        and residual.dtype == delta.dtype
        and not weight.requires_grad
    ):
        return _ResidualLlamaRMSNorm.apply(residual, delta, weight, eps)
    h = residual + delta
    return h, llama_rms_norm_eager(h, weight, eps)


# --- Fused weighted Q+K RMSNorm + RoPE (single launch for Q and K) -------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def qwen3_qk_norm_rope_pair_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_eps: float,
    k_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager ``q_norm`` / ``k_norm`` + transpose + ``apply_rotary_pos_emb`` on ``[B, S, H, D]`` inputs."""
    q_n = llama_rms_norm_eager(q, q_weight, q_eps).transpose(1, 2)
    k_n = llama_rms_norm_eager(k, k_weight, k_eps).transpose(1, 2)
    cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)
    q_rot = (q_n * cos_u) + (_rotate_half(q_n) * sin_u)
    k_rot = (k_n * cos_u) + (_rotate_half(k_n) * sin_u)
    return q_rot, k_rot


def _rope_table(table: torch.Tensor) -> tuple[torch.Tensor, int]:
    if table.stride(-1) != 1 or table.stride(-2) != table.shape[-1]:
        table = table.contiguous()
    return table, table.stride(0) if table.shape[0] > 1 else 0


@triton.jit(do_not_specialize=["n_tokens", "seq", "cos_stride", "sin_stride"])
def _qk_norm_rope_pair_fwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    n_tokens,
    seq,
    cos_stride,
    sin_stride,
    q_heads,
    k_heads,
    q_blocks,
    q_eps,
    k_eps,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    block_id = tl.program_id(1)
    d = tl.arange(0, HEAD_DIM)
    half: tl.constexpr = HEAD_DIM // 2
    partner = tl.where(d < half, d + half, d - half)
    sign = tl.where(d < half, -1.0, 1.0)
    pos = (token % seq) * HEAD_DIM + d
    batch = token // seq
    cos = tl.load(cos_ptr + batch * cos_stride + pos).to(tl.float32)[None, :]
    sin = tl.load(sin_ptr + batch * sin_stride + pos).to(tl.float32)[None, :]
    if block_id < q_blocks:
        h = block_id * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = (h < q_heads)[:, None]
        rows = (token * q_heads + h)[:, None] * HEAD_DIM
        x = tl.load(q_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        x_p = tl.load(q_ptr + rows + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + q_eps)
        w = tl.load(qw_ptr + d).to(tl.float32)[None, :]
        w_p = tl.load(qw_ptr + partner).to(tl.float32)[None, :]
        u = ((x * rstd[:, None]).to(q_out_ptr.dtype.element_ty).to(tl.float32) * w).to(q_out_ptr.dtype.element_ty)
        u_p = ((x_p * rstd[:, None]).to(q_out_ptr.dtype.element_ty).to(tl.float32) * w_p).to(
            q_out_ptr.dtype.element_ty
        )
        out = u.to(tl.float32) * cos + sign[None, :] * u_p.to(tl.float32) * sin
        tl.store(q_out_ptr + rows + d[None, :], out.to(q_out_ptr.dtype.element_ty), mask=mask)
    else:
        h = (block_id - q_blocks) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = (h < k_heads)[:, None]
        rows = (token * k_heads + h)[:, None] * HEAD_DIM
        x = tl.load(k_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        x_p = tl.load(k_ptr + rows + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + k_eps)
        w = tl.load(kw_ptr + d).to(tl.float32)[None, :]
        w_p = tl.load(kw_ptr + partner).to(tl.float32)[None, :]
        u = ((x * rstd[:, None]).to(k_out_ptr.dtype.element_ty).to(tl.float32) * w).to(k_out_ptr.dtype.element_ty)
        u_p = ((x_p * rstd[:, None]).to(k_out_ptr.dtype.element_ty).to(tl.float32) * w_p).to(
            k_out_ptr.dtype.element_ty
        )
        out = u.to(tl.float32) * cos + sign[None, :] * u_p.to(tl.float32) * sin
        tl.store(k_out_ptr + rows + d[None, :], out.to(k_out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "seq", "cos_stride", "sin_stride"])
def _qk_norm_rope_pair_bwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    dq_out_ptr,
    dk_out_ptr,
    dq_ptr,
    dk_ptr,
    n_tokens,
    seq,
    cos_stride,
    sin_stride,
    q_heads,
    k_heads,
    q_blocks,
    q_eps,
    k_eps,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    block_id = tl.program_id(1)
    d = tl.arange(0, HEAD_DIM)
    half: tl.constexpr = HEAD_DIM // 2
    partner = tl.where(d < half, d + half, d - half)
    sign = tl.where(d < half, -1.0, 1.0)
    pos = (token % seq) * HEAD_DIM
    batch = token // seq
    cos = tl.load(cos_ptr + batch * cos_stride + pos + d).to(tl.float32)[None, :]
    sin_p = tl.load(sin_ptr + batch * sin_stride + pos + partner).to(tl.float32)[None, :]
    if block_id < q_blocks:
        h = block_id * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = (h < q_heads)[:, None]
        rows = (token * q_heads + h)[:, None] * HEAD_DIM
        x = tl.load(q_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dq_out_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        dout_p = tl.load(dq_out_ptr + rows + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        w = tl.load(qw_ptr + d).to(tl.float32)[None, :]
        du = dout * cos - sign[None, :] * dout_p * sin_p
        g = du * w
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + q_eps)
        x_hat = x * rstd[:, None]
        dx = rstd[:, None] * (g - x_hat * (tl.sum(g * x_hat, axis=1) / HEAD_DIM)[:, None])
        tl.store(dq_ptr + rows + d[None, :], dx.to(dq_ptr.dtype.element_ty), mask=mask)
    else:
        h = (block_id - q_blocks) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = (h < k_heads)[:, None]
        rows = (token * k_heads + h)[:, None] * HEAD_DIM
        x = tl.load(k_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dk_out_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        dout_p = tl.load(dk_out_ptr + rows + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        w = tl.load(kw_ptr + d).to(tl.float32)[None, :]
        du = dout * cos - sign[None, :] * dout_p * sin_p
        g = du * w
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + k_eps)
        x_hat = x * rstd[:, None]
        dx = rstd[:, None] * (g - x_hat * (tl.sum(g * x_hat, axis=1) / HEAD_DIM)[:, None])
        tl.store(dk_ptr + rows + d[None, :], dx.to(dk_ptr.dtype.element_ty), mask=mask)


class _QKNormRopePair(torch.autograd.Function):
    """Fused weighted Q+K RMSNorm + RoPE on contiguous ``[B, S, H, D]`` -> transposed ``[B, H, S, D]`` views."""

    @staticmethod
    def forward(ctx, q, k, q_weight, k_weight, cos, sin, q_eps: float, k_eps: float):
        q = q.contiguous()
        k = k.contiguous()
        batch, seq, q_heads, head_dim = q.shape
        k_heads = k.shape[2]
        tokens = batch * seq
        (cos, cos_stride), (sin, sin_stride) = _rope_table(cos), _rope_table(sin)
        block_h = min(triton.next_power_of_2(max(q_heads, k_heads)), 8)
        q_blocks = triton.cdiv(q_heads, block_h)
        k_blocks = triton.cdiv(k_heads, block_h)
        q_out, k_out = torch.empty_like(q), torch.empty_like(k)
        _qk_norm_rope_pair_fwd_kernel[(tokens, q_blocks + k_blocks)](
            q,
            k,
            q_weight,
            k_weight,
            cos,
            sin,
            q_out,
            k_out,
            tokens,
            seq,
            cos_stride,
            sin_stride,
            q_heads,
            k_heads,
            q_blocks,
            q_eps,
            k_eps,
            HEAD_DIM=head_dim,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(q, k, q_weight, k_weight, cos, sin)
        ctx.meta = (tokens, seq, cos_stride, sin_stride, q_heads, k_heads, q_blocks, k_blocks, head_dim, block_h)
        ctx.eps = (q_eps, k_eps)
        return q_out.transpose(1, 2), k_out.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        q, k, q_weight, k_weight, cos, sin = ctx.saved_tensors
        tokens, seq, cos_stride, sin_stride, q_heads, k_heads, q_blocks, k_blocks, head_dim, block_h = ctx.meta
        q_eps, k_eps = ctx.eps
        dq_out = grad_q.transpose(1, 2).contiguous()
        dk_out = grad_k.transpose(1, 2).contiguous()
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        _qk_norm_rope_pair_bwd_kernel[(tokens, q_blocks + k_blocks)](
            q,
            k,
            q_weight,
            k_weight,
            cos,
            sin,
            dq_out,
            dk_out,
            dq,
            dk,
            tokens,
            seq,
            cos_stride,
            sin_stride,
            q_heads,
            k_heads,
            q_blocks,
            q_eps,
            k_eps,
            HEAD_DIM=head_dim,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return dq, dk, None, None, None, None, None, None


def qwen3_qk_norm_rope_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_eps: float,
    k_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused weighted Q+K RMSNorm and RoPE in one Triton kernel when frozen weights and power-of-two ``head_dim``."""
    head_dim = q.shape[-1]
    tables_fit = cos.shape[0] in (1, q.shape[0]) and cos.shape[1:] == sin.shape[1:] == (q.shape[1], head_dim)
    if (
        qwen3_kernels_apply(q)
        and tables_fit
        and head_dim >= 2
        and (head_dim & (head_dim - 1)) == 0
        and q.dtype == k.dtype
        and not q_weight.requires_grad
        and not k_weight.requires_grad
    ):
        return _QKNormRopePair.apply(q, k, q_weight, k_weight, cos, sin, q_eps, k_eps)
    return qwen3_qk_norm_rope_pair_eager(q, k, q_weight, k_weight, cos, sin, q_eps, k_eps)


# --- 2-D multi-output frozen linear & in-place LoRA up projection --------------------------------------------------


class FrozenLinears2D(torch.autograd.Function):
    """Frozen bias-free linears sharing one 2-D input: separate ``aten.mm`` forward (preserves selective-checkpointing
    shapes) and in-place ``addmm_`` input-gradient accumulation in backward."""

    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, *weights: torch.Tensor):
        outputs = tuple(torch.mm(x_2d, w.t()) for w in weights)
        ctx.save_for_backward(*weights)
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        n_weights = len(grads)
        if not ctx.needs_input_grad[0]:
            return (None,) * (1 + n_weights)
        weights = ctx.saved_tensors
        dx = None
        for g, w in zip(grads, weights, strict=True):
            if g is None:
                continue
            g_c = g if g.is_contiguous() else g.contiguous()
            if dx is None:
                dx = torch.mm(g_c, w)
            else:
                dx.addmm_(g_c, w)
        return (dx, *(None for _ in range(n_weights)))


class InPlaceLoRAUp(torch.autograd.Function):
    """``base_2d += scaling * h_2d @ lora_b^T`` in place (0 extra alloc/copy) with rank-scaled backward GEMMs."""

    @staticmethod
    def forward(ctx, base_2d: torch.Tensor, h_2d: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> torch.Tensor:
        base_2d.addmm_(h_2d, lora_b.t(), alpha=scaling)
        ctx.mark_dirty(base_2d)
        ctx.save_for_backward(h_2d, lora_b)
        ctx.scaling = scaling
        return base_2d

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        h_2d, lora_b = ctx.saved_tensors
        grad_c = grad if grad.is_contiguous() else grad.contiguous()
        h_grad = torch.addmm(h_2d, grad_c, lora_b, beta=0, alpha=ctx.scaling) if ctx.needs_input_grad[1] else None
        b_grad = torch.addmm(lora_b, grad_c.t(), h_2d, beta=0, alpha=ctx.scaling) if ctx.needs_input_grad[2] else None
        return grad if ctx.needs_input_grad[0] else None, h_grad, b_grad, None


def lora_up_2d(
    base_2d: torch.Tensor,
    h_2d: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    *,
    in_place: bool,
) -> torch.Tensor:
    """``base_2d + scaling * h_2d @ lora_b^T``: in-place ``addmm_`` when uncheckpointed, out-of-place :class:`LoRATerm`
    when checkpointed (selective checkpointing refuses in-place writes to cached matmul outputs)."""
    if qwen3_kernels_apply(base_2d) and base_2d.dtype == h_2d.dtype == lora_b.dtype:
        if in_place:
            return InPlaceLoRAUp.apply(base_2d, h_2d, lora_b, scaling)
        return LoRATerm.apply(base_2d, h_2d, lora_b, scaling)
    return (base_2d + F.linear(h_2d, lora_b) * scaling).to(base_2d.dtype)


# --- Zero-sync chunked bf16-in / fp32-math fused cross-entropy + token accuracy ------------------------------------


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_row"])
def _ce_fwd_bwd_inplace_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    correct_ptr,
    denom_ptr,
    n_rows,
    vocab_size,
    stride_row,
    ignore_index,
    WRITE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(targets_ptr + row)
    row_ptr = logits_ptr + row * stride_row
    valid = (y != ignore_index) & (y >= 0) & (y < vocab_size)
    if not valid:
        if WRITE_GRAD:
            zero = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
            for col_start in range(0, vocab_size, BLOCK_V):
                cols = col_start + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + cols, zero, mask=cols < vocab_size)
        tl.store(loss_ptr + row, 0.0)
        tl.store(correct_ptr + row, 0.0)
    else:
        m = -float("inf")
        d = 0.0
        best_val = -float("inf")
        best_idx = 0
        for col_start in range(0, vocab_size, BLOCK_V):
            cols = col_start + tl.arange(0, BLOCK_V)
            mask = cols < vocab_size
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            tile_max = tl.max(x, axis=0)
            tile_argmax = tl.argmax(x, axis=0)
            better = tile_max > best_val
            best_val = tl.where(better, tile_max, best_val)
            best_idx = tl.where(better, col_start + tile_argmax, best_idx)
            new_m = tl.maximum(m, tile_max)
            d = tl.where(d > 0.0, d * tl.exp(m - new_m), 0.0) + tl.sum(tl.exp(x - new_m), axis=0)
            m = new_m
        target_logit = tl.load(row_ptr + y).to(tl.float32)
        lse = m + tl.log(d)
        tl.store(loss_ptr + row, lse - target_logit)
        tl.store(correct_ptr + row, tl.where(best_idx == y, 1.0, 0.0))
        if WRITE_GRAD:
            denom = tl.load(denom_ptr).to(tl.float32)
            inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            for col_start in range(0, vocab_size, BLOCK_V):
                cols = col_start + tl.arange(0, BLOCK_V)
                mask = cols < vocab_size
                x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                p = tl.exp(x - lse)
                grad = (p - tl.where(cols == y, 1.0, 0.0)) * inv_denom
                tl.store(row_ptr + cols, grad.to(logits_ptr.dtype.element_ty), mask=mask)


def _ce_chunk_rows(n_rows: int, vocab_size: int) -> int:
    return max(1, min(n_rows, max(1024, _CE_CHUNK_ELEMENTS // max(vocab_size, 1))))


def _ce_block_and_warps(vocab_size: int) -> tuple[int, int]:
    block_v = min(8192, max(128, triton.next_power_of_2(vocab_size)))
    warps = 16 if block_v >= 4096 else 8 if block_v >= 1024 else 4
    return block_v, warps


class _ZeroSyncChunkedHeadCE(torch.autograd.Function):
    """Frozen bias-free ``lm_head`` + fp32 cross-entropy + token accuracy in fixed static-size chunks with zero host
    synchronizations: 100% CUDA-graphable, peak logits ~297 MiB regardless of sequence length."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        targets: torch.Tensor,
        denom: torch.Tensor,
        supervised_count: torch.Tensor,
        ignore_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_flat = _as_rows(hidden)
        n_rows, _ = h_flat.shape
        vocab_size = lm_head_weight.shape[0]
        wants_grad = ctx.needs_input_grad[0]
        chunk_rows = _ce_chunk_rows(n_rows, vocab_size)
        block_v, num_warps = _ce_block_and_warps(vocab_size)
        loss_1d = torch.empty(n_rows, dtype=torch.float32, device=hidden.device)
        correct_1d = torch.empty(n_rows, dtype=torch.float32, device=hidden.device)
        d_h = torch.empty_like(h_flat) if wants_grad else None
        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            logits_chunk = torch.mm(h_flat[start:end], lm_head_weight.t())
            _ce_fwd_bwd_inplace_kernel[(end - start,)](
                logits_chunk,
                targets[start:end],
                loss_1d[start:end],
                correct_1d[start:end],
                denom,
                end - start,
                vocab_size,
                logits_chunk.stride(0),
                ignore_index,
                WRITE_GRAD=wants_grad,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )
            if wants_grad:
                torch.mm(logits_chunk, lm_head_weight, out=d_h[start:end])
        loss = torch.where(denom > 0.0, loss_1d.sum() / denom.clamp(min=1.0), loss_1d.new_zeros(()))
        accuracy = correct_1d.sum() / supervised_count.clamp(min=1.0)
        ctx.mark_non_differentiable(accuracy)
        ctx.save_for_backward(d_h)
        ctx.hidden_shape = hidden.shape
        return loss, accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_accuracy):
        (d_h,) = ctx.saved_tensors
        if d_h is None:
            return None, None, None, None, None, None
        scale = grad_loss.to(d_h.dtype)
        return (d_h * scale).view(ctx.hidden_shape), None, None, None, None, None


def fused_chunked_head_ce(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    *,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-token fp32 cross-entropy and token accuracy over a frozen bias-free ``lm_head``, matching
    ``ForCausalLMLoss`` with zero host syncs (CUDA-graphable)."""
    targets = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].reshape(-1)
    if targets.device != hidden.device:
        targets = targets.to(hidden.device, non_blocking=True)
    supervised_count = (targets != ignore_index).sum().to(torch.float32)
    if num_items_in_batch is None:
        denom = supervised_count
    elif torch.is_tensor(num_items_in_batch):
        denom = num_items_in_batch.to(device=hidden.device, dtype=torch.float32).reshape(())
    else:
        denom = torch.full((), float(num_items_in_batch), dtype=torch.float32, device=hidden.device)
    if qwen3_kernels_apply(hidden) and not lm_head_weight.requires_grad:
        return _ZeroSyncChunkedHeadCE.apply(hidden, lm_head_weight, targets, denom, supervised_count, ignore_index)
    logits = F.linear(hidden, lm_head_weight).float().reshape(-1, lm_head_weight.shape[0])
    loss_sum = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum")
    loss = torch.where(denom > 0.0, loss_sum / denom.clamp(min=1.0), loss_sum.new_zeros(()))
    with torch.no_grad():
        mask = targets != ignore_index
        correct = ((logits.argmax(dim=-1) == targets) & mask).sum().to(torch.float32)
        accuracy = correct / supervised_count.clamp(min=1.0)
    return loss, accuracy
