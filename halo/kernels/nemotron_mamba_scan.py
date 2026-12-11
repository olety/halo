"""Fused BF16 Tensor-Core Nemotron-H MoE router, addmm shared-MLP residual epilogue, collapsed non-bf16 grouped
MoE FFN, and cuBLAS addmm residual projection used by ``HALO_NEMOTRON_FAST_PATH``."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.nemotron_h_moe import (
    relu2_mlp_backward,
    relu2_square_readonly,
    sparse_router_grad_x,
    warm_nemotron_moe_kernels,
    warm_nemotron_moe_readonly_kernels,
)


def _tile_dim(dim: int, max_block: int) -> int:
    return min(max_block, max(16, triton.next_power_of_2(dim)))


# ---------------------------------------------------------------------------
# 1. Fused Triton Nemotron Router (n_group == 1: GEMM + sigmoid + bias + topk)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_tokens", "stride_x_t", "stride_w_e"])
def _router_gemm_sigmoid_topk_fwd_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    topk_idx_ptr,
    topk_w_ptr,
    raw_scores_ptr,
    denom_ptr,
    n_tokens,
    stride_x_t,
    stride_w_e,
    scale_factor,
    H: tl.constexpr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK: tl.constexpr,
    USE_BF16: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    offs_t = pid_t * BM + tl.arange(0, BM)
    mask_t = offs_t < n_tokens
    offs_e = tl.arange(0, E_PAD)
    mask_e = offs_e < E

    # BF16 inputs run exact BF16xBF16->FP32 Tensor-Core dots; fp32 inputs stay IEEE fp32.
    acc = tl.zeros((BM, E_PAD), dtype=tl.float32)
    for k0 in range(0, H, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < H
        x_blk = tl.load(
            x_ptr + offs_t[:, None] * stride_x_t + offs_k[None, :],
            mask=mask_t[:, None] & mask_k[None, :],
            other=0.0,
        )
        w_blk = tl.load(
            w_ptr + offs_e[:, None] * stride_w_e + offs_k[None, :],
            mask=mask_e[:, None] & mask_k[None, :],
            other=0.0,
        )
        if USE_BF16:
            acc = tl.dot(x_blk, tl.trans(w_blk), acc, out_dtype=tl.float32)
        else:
            acc += tl.dot(x_blk.to(tl.float32), tl.trans(w_blk.to(tl.float32)), input_precision="ieee")

    scores = tl.sigmoid(acc)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        choice_scores = tl.where(mask_e[None, :], scores + bias[None, :], float("-inf"))
    else:
        choice_scores = tl.where(mask_e[None, :], scores, float("-inf"))

    # Iterative top-K extraction directly in registers (E <= 256, K = 6).
    sum_raw = tl.zeros((BM,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(choice_scores, axis=1)
        is_best = offs_e[None, :] == best_idx[:, None]
        raw_val = tl.sum(tl.where(is_best, scores, 0.0), axis=1)
        sum_raw += raw_val
        choice_scores = tl.where(is_best, float("-inf"), choice_scores)
        tl.store(topk_idx_ptr + offs_t * TOP_K + k, best_idx.to(tl.int64), mask=mask_t)
        tl.store(raw_scores_ptr + offs_t * TOP_K + k, raw_val, mask=mask_t)

    denom = (sum_raw + 1e-20) if NORM_TOPK else tl.full((BM,), 1.0, dtype=tl.float32)
    tl.store(denom_ptr + offs_t, denom, mask=mask_t)
    inv_denom = scale_factor / denom
    for k in tl.static_range(TOP_K):
        raw_val = tl.load(raw_scores_ptr + offs_t * TOP_K + k, mask=mask_t, other=0.0)
        tl.store(topk_w_ptr + offs_t * TOP_K + k, raw_val * inv_denom, mask=mask_t)


@triton.jit(do_not_specialize=["n_tokens"])
def _router_bwd_scatter_kernel(
    dtopk_w_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    denom_ptr,
    dlogits_ptr,
    n_tokens,
    scale_factor,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM_TOPK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < n_tokens

    denom = tl.load(denom_ptr + offs_t, mask=mask_t, other=1.0)
    dot = tl.zeros((BLOCK_T,), dtype=tl.float32)
    if NORM_TOPK:
        for k in tl.static_range(TOP_K):
            dw = tl.load(dtopk_w_ptr + offs_t * TOP_K + k, mask=mask_t, other=0.0).to(tl.float32) * scale_factor
            rw = tl.load(raw_scores_ptr + offs_t * TOP_K + k, mask=mask_t, other=0.0)
            dot += dw * (rw / denom)

    for k in tl.static_range(TOP_K):
        idx = tl.load(topk_idx_ptr + offs_t * TOP_K + k, mask=mask_t, other=0).to(tl.int64)
        dw = tl.load(dtopk_w_ptr + offs_t * TOP_K + k, mask=mask_t, other=0.0).to(tl.float32) * scale_factor
        rw = tl.load(raw_scores_ptr + offs_t * TOP_K + k, mask=mask_t, other=0.0)
        d_raw = (dw - dot) / denom if NORM_TOPK else dw
        d_logit = d_raw * rw * (1.0 - rw)
        tl.store(dlogits_ptr + offs_t * E + idx, d_logit, mask=mask_t)


class _FusedNemotronRouterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        gate_weight: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
    ):
        n_tokens, hidden = flat.shape
        num_experts = gate_weight.shape[0]
        e_pad = max(16, triton.next_power_of_2(num_experts))
        flat_c = flat if flat.stride(-1) == 1 else flat.contiguous()
        w_c = gate_weight if gate_weight.stride(-1) == 1 else gate_weight.contiguous()
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else flat_c

        device = flat.device
        topk_idx = torch.empty((n_tokens, top_k), device=device, dtype=torch.int64)
        topk_w = torch.empty((n_tokens, top_k), device=device, dtype=torch.float32)
        raw_scores = torch.empty((n_tokens, top_k), device=device, dtype=torch.float32)
        denom = torch.empty((n_tokens,), device=device, dtype=torch.float32)

        if n_tokens == 0:
            ctx.save_for_backward(flat_c, w_c, topk_idx, raw_scores, denom)
            ctx.top_k = top_k
            ctx.norm_topk_prob = norm_topk_prob
            ctx.routed_scaling_factor = routed_scaling_factor
            ctx.mark_non_differentiable(topk_idx)
            ctx.set_materialize_grads(False)
            return topk_idx, topk_w

        use_bf16 = flat_c.dtype == torch.bfloat16 and w_c.dtype == torch.bfloat16
        bm = 32
        bk = _tile_dim(hidden, 64)
        _router_gemm_sigmoid_topk_fwd_kernel[(triton.cdiv(n_tokens, bm),)](
            flat_c,
            w_c,
            bias_c,
            topk_idx,
            topk_w,
            raw_scores,
            denom,
            n_tokens,
            flat_c.stride(0),
            w_c.stride(0),
            routed_scaling_factor,
            H=hidden,
            E=num_experts,
            E_PAD=e_pad,
            TOP_K=top_k,
            HAS_BIAS=has_bias,
            NORM_TOPK=norm_topk_prob,
            USE_BF16=use_bf16,
            BM=bm,
            BK=bk,
        )
        ctx.save_for_backward(flat_c, w_c, topk_idx, raw_scores, denom)
        ctx.top_k = top_k
        ctx.norm_topk_prob = norm_topk_prob
        ctx.routed_scaling_factor = routed_scaling_factor
        ctx.mark_non_differentiable(topk_idx)
        ctx.set_materialize_grads(False)
        return topk_idx, topk_w

    @staticmethod
    def backward(ctx, _grad_idx, grad_topk_w: torch.Tensor | None):
        if grad_topk_w is None:
            return None, None, None, None, None, None
        flat_c, w_c, topk_idx, raw_scores, denom = ctx.saved_tensors
        n_tokens = flat_c.shape[0]
        num_experts = w_c.shape[0]
        needs_x, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if n_tokens == 0:
            dflat = torch.zeros_like(flat_c) if needs_x else None
            dw = torch.zeros_like(w_c) if needs_w else None
            return dflat, dw, None, None, None, None

        if flat_c.dtype == torch.bfloat16 and w_c.dtype == torch.bfloat16:
            g = grad_topk_w.float() * ctx.routed_scaling_factor
            if ctx.norm_topk_prob:
                inv_denom = (1.0 / denom).unsqueeze(-1)
                dot = (g * raw_scores).sum(dim=-1, keepdim=True)
                ds = inv_denom * (g - inv_denom * dot)
            else:
                ds = g
            dz = ds * raw_scores * (1.0 - raw_scores)
            dflat = sparse_router_grad_x(dz, topk_idx, w_c) if needs_x else None
            dw = None
            if needs_w:
                grad_logits = torch.zeros((n_tokens, num_experts), device=w_c.device, dtype=w_c.dtype)
                grad_logits.scatter_(1, topk_idx, dz.to(w_c.dtype))
                dw = grad_logits.t() @ flat_c
            return dflat, dw, None, None, None, None

        gtw = grad_topk_w.contiguous()
        dlogits = torch.zeros((n_tokens, num_experts), device=flat_c.device, dtype=torch.float32)
        block_t = 64
        _router_bwd_scatter_kernel[(triton.cdiv(n_tokens, block_t),)](
            gtw,
            topk_idx,
            raw_scores,
            denom,
            dlogits,
            n_tokens,
            ctx.routed_scaling_factor,
            E=num_experts,
            TOP_K=ctx.top_k,
            NORM_TOPK=ctx.norm_topk_prob,
            BLOCK_T=block_t,
        )
        with torch.amp.autocast("cuda", enabled=False):
            dflat = torch.mm(dlogits, w_c.float()).to(flat_c.dtype) if needs_x else None
            dw = torch.mm(dlogits.t(), flat_c.float()).to(w_c.dtype) if needs_w else None
        return dflat, dw, None, None, None, None


def fused_nemotron_router(
    flat: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused GEMM + sigmoid + bias + top-k + renormalize + scale router (``n_group == 1``)."""
    return _FusedNemotronRouterFn.apply(flat, gate_weight, bias, top_k, norm_topk_prob, routed_scaling_factor)


# ---------------------------------------------------------------------------
# 2. Fused Triton ReLU-squared + Collapsed Gateless MoE FFN & Shared MLP Add
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["numel"])
def _relu2_fwd_kernel(x_ptr, y_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    tl.store(y_ptr + offs, r * r, mask=mask)


@triton.jit(do_not_specialize=["numel"])
def _relu2_bwd_recompute_kernel(u_ptr, da_ptr, a_ptr, du_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    da = tl.load(da_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(u, 0.0)
    tl.store(a_ptr + offs, r * r, mask=mask)
    tl.store(du_ptr + offs, 2.0 * r * da, mask=mask)


def _relu2_fwd(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    y = torch.empty_like(x_c)
    numel = x_c.numel()
    if numel > 0:
        block = 1024
        _relu2_fwd_kernel[(triton.cdiv(numel, block),)](x_c, y, numel, BLOCK=block)
    return y


def _relu2_bwd_recompute(u: torch.Tensor, da: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    u_c = u.contiguous()
    da_c = da.contiguous()
    act = torch.empty_like(u_c)
    du = torch.empty_like(u_c)
    numel = u_c.numel()
    if numel > 0:
        block = 1024
        _relu2_bwd_recompute_kernel[(triton.cdiv(numel, block),)](u_c, da_c, act, du, numel, BLOCK=block)
    return act, du


class _CollapsedGatelessMoEFFNFn(torch.autograd.Function):
    """``down(relu2(up(sorted_tokens)))`` through ``F.grouped_mm`` saving only ``up_out`` (1 copy instead of 3)."""

    @staticmethod
    def forward(
        ctx,
        sorted_tokens: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        offs: torch.Tensor,
        output_dtype: torch.dtype,
    ):
        offs_i32 = offs.to(torch.int32)
        up_w = up_proj.to(output_dtype) if up_proj.dtype != output_dtype else up_proj
        down_w = down_proj.to(output_dtype) if down_proj.dtype != output_dtype else down_proj
        tok = sorted_tokens.to(output_dtype) if sorted_tokens.dtype != output_dtype else sorted_tokens

        up_out = F.grouped_mm(tok, up_w, offs=offs_i32)
        act = _relu2_fwd(up_out)
        out = F.grouped_mm(act, down_w, offs=offs_i32)

        ctx.save_for_backward(tok, up_out, up_proj, down_proj, offs_i32)
        ctx.output_dtype = output_dtype
        ctx.tok_dtype = sorted_tokens.dtype
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        tok, up_out, up_proj, down_proj, offs_i32 = ctx.saved_tensors
        out_dtype = ctx.output_dtype
        grad_out = grad_output.to(out_dtype) if grad_output.dtype != out_dtype else grad_output
        up_w = up_proj.to(out_dtype) if up_proj.dtype != out_dtype else up_proj
        down_w = down_proj.to(out_dtype) if down_proj.dtype != out_dtype else down_proj

        if any(s == 0 for s in grad_out.stride()):
            if grad_out.numel() == 0:
                grad_out = torch.empty(grad_out.shape, dtype=grad_out.dtype, device=grad_out.device)
            else:
                grad_out = grad_out.contiguous()

        needs_tok, needs_up, needs_down = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        da = F.grouped_mm(grad_out, down_w.transpose(-2, -1), offs=offs_i32) if (needs_tok or needs_up) else None

        if needs_down and (needs_tok or needs_up):
            act, du = _relu2_bwd_recompute(up_out, da)
            d_down = F.grouped_mm(act.transpose(-2, -1), grad_out, offs=offs_i32)
        elif needs_down:
            act = _relu2_fwd(up_out)
            du = None
            d_down = F.grouped_mm(act.transpose(-2, -1), grad_out, offs=offs_i32)
        elif needs_tok or needs_up:
            _, du = _relu2_bwd_recompute(up_out, da)
            d_down = None
        else:
            du = None
            d_down = None

        if du is not None:
            d_tok, d_up = grouped_mm_grads(tok, up_w, du, offs_i32, needs_tok, needs_up)
        else:
            d_tok, d_up = None, None

        if d_tok is not None and d_tok.dtype != ctx.tok_dtype:
            d_tok = d_tok.to(ctx.tok_dtype)
        if d_up is not None and d_up.dtype != up_proj.dtype:
            d_up = d_up.to(up_proj.dtype)
        if d_down is not None and d_down.dtype != down_proj.dtype:
            d_down = d_down.to(down_proj.dtype)
        return d_tok, d_up, d_down, None, None


def collapsed_gateless_moe_ffn(
    sorted_tokens: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    offs: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Collapsed ``grouped_mm(up) -> fused relu2 -> grouped_mm(down)`` with 1/3 activation memory."""
    return _CollapsedGatelessMoEFFNFn.apply(sorted_tokens, up_proj, down_proj, offs, output_dtype)


class _CollapsedSharedMLPAddFn(torch.autograd.Function):
    """``residual + routed + down_proj(relu2(up_proj(x_norm)))`` with read-only ReLU^2 and cuBLAS ``addmm``."""

    @staticmethod
    def forward(
        ctx,
        x_norm: torch.Tensor,
        up_w: torch.Tensor,
        down_w: torch.Tensor,
        residual: torch.Tensor,
        routed: torch.Tensor | None,
    ):
        orig_shape = x_norm.shape
        x_2d = x_norm.reshape(-1, orig_shape[-1])
        dtype = x_2d.dtype
        uw = up_w.to(dtype) if up_w.dtype != dtype else up_w
        dw = down_w.to(dtype) if down_w.dtype != dtype else down_w
        up_out = F.linear(x_2d, uw)
        use_compact_relu2 = dtype == torch.bfloat16 and x_2d.is_cuda
        if use_compact_relu2:
            saved_h, act = relu2_square_readonly(up_out)
        else:
            saved_h = up_out
            act = _relu2_fwd(up_out)
        base = residual.reshape(-1, orig_shape[-1])
        if routed is not None:
            base = base + routed.reshape(-1, orig_shape[-1])
        if base.dtype != dtype:
            base = base.to(dtype)
        out_2d = torch.addmm(base, act, dw.t())
        del act
        ctx.save_for_backward(x_2d, saved_h, up_w, down_w)
        ctx.orig_shape = orig_shape
        ctx.has_routed = routed is not None
        ctx.use_compact_relu2 = use_compact_relu2
        ctx.res_dtype = residual.dtype
        ctx.routed_dtype = routed.dtype if routed is not None else residual.dtype
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, saved_h, up_w, down_w = ctx.saved_tensors
        dtype = x_2d.dtype
        do_2d = grad_output.reshape(-1, x_2d.shape[-1])
        if do_2d.dtype != dtype:
            do_2d = do_2d.to(dtype)
        if not do_2d.is_contiguous():
            do_2d = do_2d.contiguous()

        uw = up_w.to(dtype) if up_w.dtype != dtype else up_w
        dw = down_w.to(dtype) if down_w.dtype != dtype else down_w

        needs_x, needs_up, needs_down = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        needs_res = ctx.needs_input_grad[3]
        needs_routed = ctx.has_routed and ctx.needs_input_grad[4]

        da = torch.mm(do_2d, dw) if (needs_x or needs_up) else None
        if ctx.use_compact_relu2:
            if da is not None:
                du, act = relu2_mlp_backward(saved_h, da, need_a=needs_down, apply_relu=True)
                d_down = torch.mm(do_2d.t(), act) if needs_down else None
            elif needs_down:
                _, act = relu2_square_readonly(saved_h)
                du = None
                d_down = torch.mm(do_2d.t(), act)
            else:
                du = None
                d_down = None
        elif needs_down and (needs_x or needs_up):
            act, du = _relu2_bwd_recompute(saved_h, da)
            d_down = torch.mm(do_2d.t(), act)
        elif needs_down:
            act = _relu2_fwd(saved_h)
            du = None
            d_down = torch.mm(do_2d.t(), act)
        elif needs_x or needs_up:
            _, du = _relu2_bwd_recompute(saved_h, da)
            d_down = None
        else:
            du = None
            d_down = None

        dx = torch.mm(du, uw).view(ctx.orig_shape) if (needs_x and du is not None) else None
        d_up = torch.mm(du.t(), x_2d) if (needs_up and du is not None) else None
        if d_up is not None and d_up.dtype != up_w.dtype:
            d_up = d_up.to(up_w.dtype)
        if d_down is not None and d_down.dtype != down_w.dtype:
            d_down = d_down.to(down_w.dtype)
        d_res = (
            (grad_output.to(ctx.res_dtype) if grad_output.dtype != ctx.res_dtype else grad_output)
            if needs_res
            else None
        )
        d_routed = (
            (grad_output.to(ctx.routed_dtype) if grad_output.dtype != ctx.routed_dtype else grad_output)
            if needs_routed
            else None
        )
        return dx, d_up, d_down, d_res, d_routed


def collapsed_shared_mlp_add(
    x_norm: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    residual: torch.Tensor,
    routed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused ``residual + routed + down_proj(relu2(up_proj(x_norm)))`` in one autograd node."""
    return _CollapsedSharedMLPAddFn.apply(x_norm, up_w, down_w, residual, routed)


def linear_add_residual(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """``residual + x @ weight.T`` via cuBLAS ``addmm`` epilogue (no separate add launch or HBM pass)."""
    orig_shape = residual.shape
    x_2d = x.reshape(-1, x.shape[-1])
    w = weight.to(x_2d.dtype) if weight.dtype != x_2d.dtype else weight
    res_2d = residual.reshape(-1, orig_shape[-1])
    if res_2d.dtype != x_2d.dtype:
        res_2d = res_2d.to(x_2d.dtype)
    return torch.addmm(res_2d, x_2d, w.t()).view(orig_shape)


# ---------------------------------------------------------------------------
# 3. Load-time kernel warmup (compiles every binary before any collective)
# ---------------------------------------------------------------------------


def warm_nemotron_fast_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    hidden_size: int,
    num_experts: int | None = None,
    top_k: int | None = None,
) -> None:
    """Rank-local warmup compiling fused router and read-only ReLU^2 binaries ahead of training."""
    if device.type != "cuda":
        return
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        warm_nemotron_moe_readonly_kernels(device)
        if num_experts is not None and top_k is not None and 0 < num_experts <= 256 and top_k <= num_experts:
            warm_nemotron_moe_kernels(device, top_k)
            flat = torch.zeros((32, hidden_size), device=device, dtype=dtype, requires_grad=True)
            gw = torch.zeros((num_experts, hidden_size), device=device, dtype=dtype, requires_grad=True)
            bias = torch.zeros((num_experts,), device=device, dtype=torch.float32)
            _, tw = fused_nemotron_router(flat, gw, bias, top_k=top_k, norm_topk_prob=True, routed_scaling_factor=2.5)
            torch.autograd.grad(tw.sum(), (flat, gw))
        elif dtype != torch.bfloat16:
            u = torch.zeros((64, 64), device=device, dtype=dtype)
            _relu2_fwd(u)
            _relu2_bwd_recompute(u, u)


def get_nemotron_router_triton_kernels() -> dict[str, Any]:
    """Return fused Nemotron router and non-bf16 ReLU^2 Triton JIT kernels for offline precompilation."""
    return {
        "router_fwd": _router_gemm_sigmoid_topk_fwd_kernel,
        "router_bwd_scatter": _router_bwd_scatter_kernel,
        "relu2_fwd": _relu2_fwd_kernel,
        "relu2_bwd_recompute": _relu2_bwd_recompute_kernel,
    }
