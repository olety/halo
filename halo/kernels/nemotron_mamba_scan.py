"""Fused BF16 Tensor-Core Nemotron-H MoE router, addmm shared-MLP residual epilogue, collapsed non-bf16 grouped
MoE FFN, and cuBLAS addmm residual projection used by ``HALO_NEMOTRON_FAST_PATH``."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.blockwise_fp8_sm90 import (
    BlockwiseFP8Mode,
    fp8_mm_dgrad,
    fp8_mm_fwd,
    fp8_mm_wgrad,
)
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.mamba2_scan.backward import chunk_scan_backward
from halo.kernels.mamba2_scan.forward import chunk_scan_forward
from halo.kernels.nemotron_h_moe import (
    relu2_mlp_backward,
    relu2_mlp_backward_fp8_r,
    relu2_square_fp8_r,
    relu2_square_readonly,
    resolve_nemotron_fp8_mode,
    sparse_router_grad_x,
    warm_nemotron_moe_fp8_kernels,
    warm_nemotron_moe_kernels,
    warm_nemotron_moe_readonly_kernels,
)
from halo.kernels.nemotron_tunable_gemm import (
    cuda_relu2_fwd_bf16,
    cuda_relu2_mlp_bwd_bf16,
    nemotron_tunable_gemm_enabled,
    tuned_addmm_bf16,
    tuned_dgrad_2d,
    tuned_linear_add_residual,
    tuned_mm_bf16,
    tuned_wgrad_2d,
)

try:
    from causal_conv1d import causal_conv1d_fn as _cuda_causal_conv1d_fn
except ImportError:
    _cuda_causal_conv1d_fn = None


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
    if not x.is_cuda:
        r = F.relu(x.float())
        return (r * r).to(x.dtype)
    x_c = x.contiguous()
    y = torch.empty_like(x_c)
    numel = x_c.numel()
    if numel > 0:
        block = 1024
        _relu2_fwd_kernel[(triton.cdiv(numel, block),)](x_c, y, numel, BLOCK=block)
    return y


def _relu2_bwd_recompute(u: torch.Tensor, da: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not u.is_cuda:
        r = F.relu(u.float())
        return (r * r).to(u.dtype), (2.0 * r * da.float()).to(u.dtype)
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
        fp8_saved_r: bool = False,
        fp8_mode: BlockwiseFP8Mode = "off",
    ):
        orig_shape = x_norm.shape
        x_2d = x_norm.reshape(-1, orig_shape[-1])
        dtype = x_2d.dtype
        uw = up_w.to(dtype) if up_w.dtype != dtype else up_w
        dw = down_w.to(dtype) if down_w.dtype != dtype else down_w
        use_fp8 = (
            fp8_mode != "off" and dtype == torch.bfloat16 and resolve_nemotron_fp8_mode(x_2d.device, fp8_mode) != 0
        )
        use_tg = nemotron_tunable_gemm_enabled() and dtype == torch.bfloat16 and x_2d.is_cuda
        if use_fp8:
            up_out = fp8_mm_fwd(x_2d, uw, mode=fp8_mode)
        elif use_tg:
            up_out = tuned_mm_bf16(x_2d, uw)
        else:
            up_out = F.linear(x_2d, uw)
        use_compact_relu2 = dtype == torch.bfloat16 and x_2d.is_cuda
        use_fp8_r = bool(fp8_saved_r) and use_compact_relu2
        if use_fp8_r:
            saved_h, saved_scale, act = relu2_square_fp8_r(up_out)
            del up_out
        elif use_compact_relu2:
            fast_r2 = cuda_relu2_fwd_bf16(up_out, readonly_h=True) if use_tg else None
            saved_h, act = fast_r2 if fast_r2 is not None else relu2_square_readonly(up_out)
            saved_scale = None
        else:
            saved_h = up_out
            saved_scale = None
            act = _relu2_fwd(up_out)
        base = residual.reshape(-1, orig_shape[-1])
        fresh_base = routed is not None
        if routed is not None:
            base = base + routed.reshape(-1, orig_shape[-1])
        if base.dtype != dtype:
            base = base.to(dtype)
            fresh_base = True
        if use_fp8:
            out_2d = fp8_mm_fwd(act, dw, mode=fp8_mode)
            out_2d.add_(base)
        elif use_tg:
            out_2d = tuned_addmm_bf16(act, dw, base, in_place_c=fresh_base)
        else:
            out_2d = torch.addmm(base, act, dw.t())
        del act
        ctx.save_for_backward(x_2d, saved_h, saved_scale, up_w, down_w)
        ctx.orig_shape = orig_shape
        ctx.has_routed = routed is not None
        ctx.use_compact_relu2 = use_compact_relu2
        ctx.use_fp8_r = use_fp8_r
        ctx.use_tunable_gemm = use_tg
        ctx.fp8_mode = fp8_mode if use_fp8 else "off"
        ctx.res_dtype = residual.dtype
        ctx.routed_dtype = routed.dtype if routed is not None else residual.dtype
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, saved_h, saved_scale, up_w, down_w = ctx.saved_tensors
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
        fp8_mode = ctx.fp8_mode
        use_fp8 = fp8_mode != "off"
        use_tg = ctx.use_tunable_gemm

        if needs_x or needs_up:
            if use_fp8:
                da = fp8_mm_dgrad(do_2d, dw, mode=fp8_mode)
            elif use_tg:
                da = tuned_dgrad_2d(do_2d, dw)
            else:
                da = torch.mm(do_2d, dw)
        else:
            da = None
        if ctx.use_fp8_r:
            if da is not None:
                du, act = relu2_mlp_backward_fp8_r(saved_h, saved_scale, da, need_a=needs_down)
                if needs_down:
                    if use_fp8:
                        d_down = fp8_mm_wgrad(do_2d, act, mode=fp8_mode)
                    elif use_tg:
                        d_down = tuned_wgrad_2d(do_2d, act)
                    else:
                        d_down = torch.mm(do_2d.t(), act)
                else:
                    d_down = None
            elif needs_down:
                dummy_da = torch.zeros(saved_h.shape, device=saved_h.device, dtype=dtype)
                _, act = relu2_mlp_backward_fp8_r(saved_h, saved_scale, dummy_da, need_a=True)
                du = None
                if use_fp8:
                    d_down = fp8_mm_wgrad(do_2d, act, mode=fp8_mode)
                elif use_tg:
                    d_down = tuned_wgrad_2d(do_2d, act)
                else:
                    d_down = torch.mm(do_2d.t(), act)
            else:
                du = None
                d_down = None
        elif ctx.use_compact_relu2:
            if da is not None:
                fast_mb = cuda_relu2_mlp_bwd_bf16(saved_h, da, need_a=needs_down, apply_relu=True) if use_tg else None
                du, act = (
                    fast_mb
                    if fast_mb is not None
                    else relu2_mlp_backward(saved_h, da, need_a=needs_down, apply_relu=True)
                )
                if needs_down:
                    if use_fp8:
                        d_down = fp8_mm_wgrad(do_2d, act, mode=fp8_mode)
                    elif use_tg:
                        d_down = tuned_wgrad_2d(do_2d, act)
                    else:
                        d_down = torch.mm(do_2d.t(), act)
                else:
                    d_down = None
            elif needs_down:
                fast_r2 = cuda_relu2_fwd_bf16(saved_h, readonly_h=True) if use_tg else None
                _, act = fast_r2 if fast_r2 is not None else relu2_square_readonly(saved_h)
                du = None
                if use_fp8:
                    d_down = fp8_mm_wgrad(do_2d, act, mode=fp8_mode)
                elif use_tg:
                    d_down = tuned_wgrad_2d(do_2d, act)
                else:
                    d_down = torch.mm(do_2d.t(), act)
            else:
                du = None
                d_down = None
        elif needs_down and (needs_x or needs_up):
            act, du = _relu2_bwd_recompute(saved_h, da)
            d_down = fp8_mm_wgrad(do_2d, act, mode=fp8_mode) if use_fp8 else torch.mm(do_2d.t(), act)
        elif needs_down:
            act = _relu2_fwd(saved_h)
            du = None
            d_down = fp8_mm_wgrad(do_2d, act, mode=fp8_mode) if use_fp8 else torch.mm(do_2d.t(), act)
        elif needs_x or needs_up:
            _, du = _relu2_bwd_recompute(saved_h, da)
            d_down = None
        else:
            du = None
            d_down = None

        if needs_x and du is not None:
            if use_fp8:
                dx_2d = fp8_mm_dgrad(du, uw, mode=fp8_mode)
            elif use_tg:
                dx_2d = tuned_dgrad_2d(du, uw)
            else:
                dx_2d = torch.mm(du, uw)
            dx = dx_2d.view(ctx.orig_shape)
        else:
            dx = None
        if needs_up and du is not None:
            if use_fp8:
                d_up = fp8_mm_wgrad(du, x_2d, mode=fp8_mode)
            elif use_tg:
                d_up = tuned_wgrad_2d(du, x_2d)
            else:
                d_up = torch.mm(du.t(), x_2d)
        else:
            d_up = None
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
        return dx, d_up, d_down, d_res, d_routed, None, None


def collapsed_shared_mlp_add(
    x_norm: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    residual: torch.Tensor,
    routed: torch.Tensor | None = None,
    *,
    fp8_saved_r: bool = False,
    fp8_mode: BlockwiseFP8Mode = "off",
) -> torch.Tensor:
    """Fused ``residual + routed + down_proj(relu2(up_proj(x_norm)))`` in one autograd node."""
    return _CollapsedSharedMLPAddFn.apply(x_norm, up_w, down_w, residual, routed, fp8_saved_r, fp8_mode)


class _CompactConvChunkScanFn(torch.autograd.Function):
    """Fused ``causal_conv1d(silu) + mamba2_chunk_scan`` that drops ``xbc_conv`` (12 MiB/1k/L) and optionally
    ``states`` + ``cb`` (18 MiB/1k/L), recomputing them bit-exact in backward."""

    @staticmethod
    def forward(
        ctx,
        xbc: torch.Tensor,
        dt: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor | None,
        A_log: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        conv_split: tuple[int, int, int],
        mamba_heads: int,
        mamba_head_dim: int,
        mamba_groups: int,
        ssm_state_size: int,
        chunk_size: int,
        dt_limit: tuple[float, float] | None,
        activation: str,
        fast_bf16: bool,
        save_states_cb: bool,
    ) -> torch.Tensor:
        bs, slen, _ = xbc.shape
        cw = conv_w if conv_w.dtype == xbc.dtype else conv_w.to(xbc.dtype)
        cb_t = None if conv_b is None else (conv_b if conv_b.dtype == xbc.dtype else conv_b.to(xbc.dtype))
        with torch.no_grad():
            xbc_conv = _cuda_causal_conv1d_fn(xbc.transpose(1, 2), cw, cb_t, seq_idx=seq_idx, activation=activation)
            x_ssm, b_ssm, c_ssm = xbc_conv.transpose(1, 2).split(conv_split, dim=-1)
            A = -torch.exp(A_log.float())
            with torch.autocast(device_type=xbc.device.type, enabled=False):
                out, _, dt_out, dA_cumsum, states, cb = chunk_scan_forward(
                    x_ssm.view(bs, slen, mamba_heads, mamba_head_dim),
                    dt,
                    A,
                    b_ssm.view(bs, slen, mamba_groups, ssm_state_size),
                    c_ssm.view(bs, slen, mamba_groups, ssm_state_size),
                    chunk_size,
                    D,
                    dt_bias,
                    True,
                    dt_limit,
                    seq_idx=seq_idx,
                    initial_states=None,
                    return_final_states=False,
                    raise_on_multi_doc_final_state=True,
                    fast_bf16=fast_bf16,
                )
            del xbc_conv, x_ssm, b_ssm, c_ssm

        ctx.save_for_backward(
            xbc,
            dt,
            conv_w,
            conv_b,
            A_log,
            D,
            dt_bias,
            seq_idx,
            dt_out,
            dA_cumsum,
            states if save_states_cb else None,
            cb if save_states_cb else None,
        )
        ctx.conv_split = conv_split
        ctx.mamba_heads = mamba_heads
        ctx.mamba_head_dim = mamba_head_dim
        ctx.mamba_groups = mamba_groups
        ctx.ssm_state_size = ssm_state_size
        ctx.chunk_size = chunk_size
        ctx.dt_limit = dt_limit
        ctx.activation = activation
        ctx.fast_bf16 = bool(fast_bf16)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (
            xbc,
            dt,
            conv_w,
            conv_b,
            A_log,
            D,
            dt_bias,
            seq_idx,
            dt_out,
            dA_cumsum,
            states,
            cb,
        ) = ctx.saved_tensors
        needs_xbc, needs_dt, needs_cw, needs_cb, needs_alog, needs_d, needs_dtbias = ctx.needs_input_grad[:7]
        bs, slen, _ = xbc.shape
        cw_in = conv_w if conv_w.dtype == xbc.dtype else conv_w.to(xbc.dtype)
        cb_in = None if conv_b is None else (conv_b if conv_b.dtype == xbc.dtype else conv_b.to(xbc.dtype))
        need_conv_bwd = needs_xbc or needs_cw or (conv_b is not None and needs_cb)
        with torch.enable_grad():
            xbc_leaf = xbc.detach().requires_grad_(needs_xbc)
            cw_leaf = cw_in.detach().requires_grad_(needs_cw)
            cb_leaf = cb_in.detach().requires_grad_(needs_cb) if cb_in is not None else None
            xbc_conv = _cuda_causal_conv1d_fn(
                xbc_leaf.transpose(1, 2), cw_leaf, cb_leaf, seq_idx=seq_idx, activation=ctx.activation
            )
        x_ssm, b_ssm, c_ssm = xbc_conv.detach().transpose(1, 2).split(ctx.conv_split, dim=-1)
        A = -torch.exp(A_log.float())
        with torch.autocast(device_type=xbc.device.type, enabled=False):
            dx, ddt, dA, dB, dC, dD, ddt_bias, _ = chunk_scan_backward(
                dout,
                x_ssm.view(bs, slen, ctx.mamba_heads, ctx.mamba_head_dim),
                dt,
                A,
                b_ssm.view(bs, slen, ctx.mamba_groups, ctx.ssm_state_size),
                c_ssm.view(bs, slen, ctx.mamba_groups, ctx.ssm_state_size),
                ctx.chunk_size,
                D,
                dt_bias,
                True,
                ctx.dt_limit,
                seq_idx=seq_idx,
                initial_states=None,
                dfinal_states=None,
                dt_out=dt_out,
                dA_cumsum=dA_cumsum,
                states=states,
                cb=cb,
                compute_dinitial_states=False,
                fast_bf16=ctx.fast_bf16,
            )
        dxbc = dcw = dcb = None
        if need_conv_bwd:
            d_xbc_conv = torch.cat(
                [dx.reshape(bs, slen, -1), dB.reshape(bs, slen, -1), dC.reshape(bs, slen, -1)], dim=-1
            ).transpose(1, 2)
            del dx, dB, dC
            with torch.enable_grad():
                torch.autograd.backward(xbc_conv, d_xbc_conv)
            del d_xbc_conv
            dxbc = xbc_leaf.grad if needs_xbc else None
            if needs_cw and cw_leaf.grad is not None:
                dcw = cw_leaf.grad if cw_leaf.grad.dtype == conv_w.dtype else cw_leaf.grad.to(conv_w.dtype)
            if cb_leaf is not None and needs_cb and cb_leaf.grad is not None:
                dcb = cb_leaf.grad if cb_leaf.grad.dtype == conv_b.dtype else cb_leaf.grad.to(conv_b.dtype)
        del xbc_conv
        dA_log = (dA * A).to(A_log.dtype) if needs_alog else None
        return (
            dxbc,
            ddt if needs_dt else None,
            dcw,
            dcb,
            dA_log,
            dD if (D is not None and needs_d) else None,
            ddt_bias if (dt_bias is not None and needs_dtbias) else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def compact_conv_chunk_scan(
    xbc: torch.Tensor,
    dt: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    A_log: torch.Tensor,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    *,
    conv_split: tuple[int, int, int],
    mamba_heads: int,
    mamba_head_dim: int,
    mamba_groups: int,
    ssm_state_size: int,
    chunk_size: int,
    dt_limit: tuple[float, float] | None,
    activation: str = "silu",
    fast_bf16: bool = True,
    save_states_cb: bool = False,
) -> torch.Tensor:
    """Differentiable ``causal_conv1d + mamba2_chunk_scan`` dropping ``xbc_conv`` and optionally ``states``/``cb``."""
    return _CompactConvChunkScanFn.apply(
        xbc,
        dt,
        conv_w,
        conv_b,
        A_log,
        D,
        dt_bias,
        seq_idx,
        conv_split,
        mamba_heads,
        mamba_head_dim,
        mamba_groups,
        ssm_state_size,
        chunk_size,
        dt_limit,
        activation,
        fast_bf16,
        save_states_cb,
    )


class _FP8LinearAddResidualFn(torch.autograd.Function):
    """``residual + fp8_mm(x, weight)`` avoiding an extra intermediate output buffer."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor,
        fp8_mode: BlockwiseFP8Mode,
    ) -> torch.Tensor:
        orig_shape = residual.shape
        x_2d = x.reshape(-1, x.shape[-1])
        w = weight.to(x_2d.dtype) if weight.dtype != x_2d.dtype else weight
        out_2d = fp8_mm_fwd(x_2d, w, mode=fp8_mode)
        res_2d = residual.reshape(-1, orig_shape[-1])
        if res_2d.dtype != out_2d.dtype:
            res_2d = res_2d.to(out_2d.dtype)
        out_2d.add_(res_2d)
        ctx.save_for_backward(x_2d, weight)
        ctx.x_shape = x.shape
        ctx.res_dtype = residual.dtype
        ctx.fp8_mode = fp8_mode
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        needs_x, needs_w, needs_res = ctx.needs_input_grad[:3]
        dtype = x_2d.dtype
        go_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if go_2d.dtype != dtype:
            go_2d = go_2d.to(dtype)
        if not go_2d.is_contiguous():
            go_2d = go_2d.contiguous()
        w = weight.to(dtype) if weight.dtype != dtype else weight
        dx = fp8_mm_dgrad(go_2d, w, mode=ctx.fp8_mode).view(ctx.x_shape) if needs_x else None
        dw = fp8_mm_wgrad(go_2d, x_2d, mode=ctx.fp8_mode) if needs_w else None
        if dw is not None and dw.dtype != weight.dtype:
            dw = dw.to(weight.dtype)
        d_res = (grad_out.to(ctx.res_dtype) if grad_out.dtype != ctx.res_dtype else grad_out) if needs_res else None
        return dx, dw, d_res, None


def linear_add_residual(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    *,
    fp8_mode: BlockwiseFP8Mode = "off",
) -> torch.Tensor:
    """``residual + x @ weight.T`` via SM90 blockwise FP8, cuBLASLt tuned BF16, or cuBLAS ``addmm``."""
    if (
        fp8_mode != "off"
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and resolve_nemotron_fp8_mode(x.device, fp8_mode) != 0
    ):
        return _FP8LinearAddResidualFn.apply(x, weight, residual, fp8_mode)
    if nemotron_tunable_gemm_enabled() and x.is_cuda and x.dtype == torch.bfloat16:
        return tuned_linear_add_residual(x, weight, residual)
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
    include_fp8: bool = False,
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
        if include_fp8:
            warm_nemotron_moe_fp8_kernels(device)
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
