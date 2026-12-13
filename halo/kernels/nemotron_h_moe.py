"""Compact BF16 Triton kernels for Nemotron-H MoE: read-only ReLU^2, linear-adjoint routed expert FFN, fused
shared-MLP backward, and sparse top-k router input-gradient accumulation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.moe_permute import gather_reduce_rows

_RELU2_BLOCK_M = 1024
_RELU2_ROWS = 4
_ADJOINT_BLOCK_M = 1024
_SPARSE_BWD_BLOCK_H = 1024
_WARMUP_ROWS = 16
_WARMUP_HIDDEN = 64
_WARMUP_INTER = 64

# (device_index, top_k) pairs whose Triton binaries are already compiled in this process.
_warmed_device_topk: set[tuple[int, int]] = set()
_warmed_readonly_devices: set[int] = set()


@triton.jit(do_not_specialize=["n_rows", "width"])
def _relu2_fwd_kernel(
    h_ptr,
    a_ptr,
    n_rows,
    width,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    WRITE_R: tl.constexpr = False,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        offset = row * width + cols
        h_val = tl.load(h_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        r_bf16 = tl.maximum(h_val, 0.0).to(tl.bfloat16)
        r_f32 = r_bf16.to(tl.float32)
        a_bf16 = (r_f32 * r_f32).to(tl.bfloat16)
        if WRITE_R:
            tl.store(h_ptr + offset, r_bf16, mask=mask)
        tl.store(a_ptr + offset, a_bf16, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "width", "need_dh", "need_wa", "need_dw"])
def _relu2_adjoint_bwd_kernel(
    r_ptr,
    u_ptr,
    w_ptr,
    dh_ptr,
    wa_ptr,
    dw_ptr,
    n_rows,
    width,
    need_dh,
    need_wa,
    need_dw,
    BLOCK_M: tl.constexpr,
    APPLY_RELU: tl.constexpr = True,
):
    """One program per sorted row: computes dw = <u, a>, dh = 2*w*r*u, wa = w*a with a = bf16(r^2)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    w_val = tl.load(w_ptr + row).to(tl.float32)
    two_w = 2.0 * w_val
    row_base = row * width
    dot_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start in range(0, width, BLOCK_M):
        cols = start + tl.arange(0, BLOCK_M)
        mask = cols < width
        offset = row_base + cols
        r_val = tl.load(r_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        if APPLY_RELU:
            r_val = tl.maximum(r_val, 0.0)
        u_val = tl.load(u_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        a_val = (r_val * r_val).to(tl.bfloat16).to(tl.float32)
        if need_dw:
            dot_acc += u_val * a_val
        if need_dh:
            tl.store(dh_ptr + offset, (two_w * r_val * u_val).to(tl.bfloat16), mask=mask)
        if need_wa:
            tl.store(wa_ptr + offset, (w_val * a_val).to(tl.bfloat16), mask=mask)
    if need_dw:
        tl.store(dw_ptr + row, tl.sum(dot_acc, axis=0))


@triton.jit(do_not_specialize=["n_rows", "width", "need_a"])
def _relu2_mlp_bwd_kernel(
    r_ptr,
    da_ptr,
    dh_ptr,
    a_ptr,
    n_rows,
    width,
    need_a,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    APPLY_RELU: tl.constexpr = True,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        offset = row * width + cols
        r_val = tl.load(r_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        if APPLY_RELU:
            r_val = tl.maximum(r_val, 0.0)
        da_val = tl.load(da_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + offset, (2.0 * r_val * da_val).to(tl.bfloat16), mask=mask)
        if need_a:
            tl.store(a_ptr + offset, (r_val * r_val).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "hidden", "stride_w"])
def _sparse_router_bwd_dx_kernel(
    dz_ptr,
    idx_ptr,
    w_ptr,
    dx_ptr,
    n_tokens,
    hidden,
    stride_w,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Accumulate d_flat[t] = sum_{k=0..TOP_K-1} dz[t, k] * W[idx[t, k]] in fp32, writing bf16."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        slot = row * TOP_K + k
        expert_id = tl.load(idx_ptr + slot).to(tl.int64)
        dz_k = tl.load(dz_ptr + slot).to(tl.float32)
        w_row = tl.load(w_ptr + expert_id * stride_w + cols, mask=col_mask, other=0.0).to(tl.float32)
        acc += dz_k * w_row
    tl.store(dx_ptr + row * hidden + cols, acc.to(tl.bfloat16), mask=col_mask)


def relu2_square_readonly(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(h_contiguous, bf16(relu(h)^2))`` without writing back to ``h`` (1.5x less forward HBM traffic)."""
    h = h.contiguous()
    a = torch.empty_like(h)
    n_rows, width = h.shape
    if n_rows == 0 or width == 0:
        return h, a
    if h.is_cuda and h.dtype == torch.bfloat16:
        grid = (triton.cdiv(n_rows, _RELU2_ROWS), triton.cdiv(width, _RELU2_BLOCK_M))
        _relu2_fwd_kernel[grid](
            h, a, n_rows, width, BLOCK_M=_RELU2_BLOCK_M, ROWS=_RELU2_ROWS, WRITE_R=False, num_warps=8
        )
        return h, a
    a.copy_(h.relu().square())
    return h, a


def _relu2_adjoint_backward(
    r: torch.Tensor,
    u: torch.Tensor,
    weights: torch.Tensor,
    *,
    need_dh: bool,
    need_wa: bool,
    need_dw: bool,
    apply_relu: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``(dh, wa, dw)`` in one pass; overwrites ``u`` in place as ``dh`` when ``need_dh``."""
    n_rows, width = r.shape
    dh = u if need_dh else None
    wa = torch.empty_like(r) if need_wa else None
    dw = torch.empty((n_rows,), device=r.device, dtype=torch.float32) if need_dw else None
    if n_rows == 0:
        return dh, wa, dw
    if r.is_cuda and r.dtype == torch.bfloat16:
        dummy_2d = u
        dummy_1d = dw if dw is not None else weights
        _relu2_adjoint_bwd_kernel[(n_rows,)](
            r,
            u,
            weights.contiguous(),
            dh if dh is not None else dummy_2d,
            wa if wa is not None else dummy_2d,
            dummy_1d,
            n_rows,
            width,
            int(need_dh),
            int(need_wa),
            int(need_dw),
            BLOCK_M=_ADJOINT_BLOCK_M,
            APPLY_RELU=apply_relu,
            num_warps=8,
        )
        return dh, wa, dw
    r_f = r.float().relu() if apply_relu else r.float()
    u_f = u.float()
    w_f = weights.float().unsqueeze(-1)
    a_f = (r_f * r_f).to(r.dtype).float()
    if need_dw:
        dw = (u_f * a_f).sum(dim=-1)
    if need_dh:
        dh = (2.0 * w_f * r_f * u_f).to(r.dtype)
    if need_wa:
        wa = (w_f * a_f).to(r.dtype)
    return dh, wa, dw


def relu2_adjoint_backward(
    r: torch.Tensor,
    u: torch.Tensor,
    weights: torch.Tensor,
    *,
    need_dh: bool,
    need_wa: bool,
    need_dw: bool,
    apply_relu: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``(dh, wa, dw)`` in one pass; overwrites ``u`` in place as ``dh`` when ``need_dh``."""
    return _relu2_adjoint_backward(
        r, u, weights, need_dh=need_dh, need_wa=need_wa, need_dw=need_dw, apply_relu=apply_relu
    )


def relu2_mlp_backward(
    r: torch.Tensor, da: torch.Tensor, *, need_a: bool, apply_relu: bool = True
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Overwrite ``da`` in place with ``dh = bf16(2*r*da)`` and emit ``a = bf16(r^2)`` when ``need_a``."""
    da = da.contiguous()
    a = torch.empty_like(r) if need_a else None
    n_rows, width = r.shape
    if n_rows == 0 or width == 0:
        return da, a
    if r.is_cuda and r.dtype == torch.bfloat16:
        grid = (triton.cdiv(n_rows, _RELU2_ROWS), triton.cdiv(width, _RELU2_BLOCK_M))
        _relu2_mlp_bwd_kernel[grid](
            r,
            da,
            da,
            a if a is not None else da,
            n_rows,
            width,
            int(need_a),
            BLOCK_M=_RELU2_BLOCK_M,
            ROWS=_RELU2_ROWS,
            APPLY_RELU=apply_relu,
            num_warps=8,
        )
        return da, a
    r_f = r.float().relu() if apply_relu else r.float()
    dh = (2.0 * r_f * da.float()).to(r.dtype)
    if need_a:
        a = (r_f * r_f).to(r.dtype)
    return dh, a


def sparse_router_grad_x(dz: torch.Tensor, topk_indices: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``grad_flat[t] = sum_k dz[t, k] * weight[topk_indices[t, k]]`` in fp32, writing weight's dtype."""
    n_tokens, top_k = topk_indices.shape
    hidden = weight.shape[1]
    if n_tokens == 0:
        return torch.empty((0, hidden), device=weight.device, dtype=weight.dtype)
    if dz.is_cuda and weight.dtype == torch.bfloat16:
        dx = torch.empty((n_tokens, hidden), device=weight.device, dtype=torch.bfloat16)
        dz_c = dz.contiguous()
        idx_c = topk_indices.contiguous()
        w_c = weight.contiguous()
        grid = (n_tokens, triton.cdiv(hidden, _SPARSE_BWD_BLOCK_H))
        _sparse_router_bwd_dx_kernel[grid](
            dz_c,
            idx_c,
            w_c,
            dx,
            n_tokens,
            hidden,
            w_c.stride(0),
            TOP_K=top_k,
            BLOCK_H=_SPARSE_BWD_BLOCK_H,
            num_warps=8,
        )
        return dx
    grad_logits = torch.zeros((n_tokens, weight.shape[0]), device=weight.device, dtype=torch.float32)
    grad_logits.scatter_(1, topk_indices, dz.float())
    return (grad_logits @ weight.float()).to(weight.dtype)


def _normalize_grad_out(grad_out: torch.Tensor) -> torch.Tensor:
    """Materialize broadcast (zero-stride) or non-unit-inner-stride incoming gradients."""
    if any(s == 0 for s in grad_out.stride()):
        if grad_out.numel() == 0:
            return torch.empty(grad_out.shape, dtype=grad_out.dtype, device=grad_out.device)
        return grad_out.contiguous()
    if grad_out.stride(-1) != 1:
        return grad_out.contiguous()
    return grad_out


class _CompactAdjointMoEFunction(torch.autograd.Function):
    """Gateless ReLU^2 grouped-GEMM MoE using linear adjoint ``<g, aW> == <gW^T, a>``: saves only ``h`` and
    ``recv_x``, eliminating saved ``sorted_tokens``, ``a``, and ``expert_out``."""

    @staticmethod
    def forward(
        ctx,
        recv_x: torch.Tensor,
        sorted_weights: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        n_sorted = sorted_token_idx.shape[0]
        dtype = recv_x.dtype
        ctx.x_dtype = dtype
        if n_sorted == 0:
            ctx.n_sorted = 0
            ctx.save_for_backward(recv_x, sorted_weights, up_proj, down_proj, sorted_token_idx, inv_map, offs_i32)
            return torch.zeros((inv_map.shape[0], down_proj.shape[-1]), device=recv_x.device, dtype=recv_x.dtype)

        up_w = up_proj if up_proj.dtype == dtype else up_proj.to(dtype)
        down_w = down_proj if down_proj.dtype == dtype else down_proj.to(dtype)

        sorted_tokens = recv_x.index_select(0, sorted_token_idx)
        h = F.grouped_mm(sorted_tokens, up_w, offs=offs_i32)
        del sorted_tokens

        r, a = relu2_square_readonly(h)
        expert_out = F.grouped_mm(a, down_w, offs=offs_i32)
        del a

        w_out = sorted_weights if sorted_weights.dtype == dtype else sorted_weights.to(dtype)
        out = gather_reduce_rows(expert_out, inv_map, w_out)
        del expert_out

        ctx.n_sorted = n_sorted
        ctx.save_for_backward(recv_x, r, sorted_weights, up_proj, down_proj, sorted_token_idx, inv_map, offs_i32)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_w, needs_up, needs_down = ctx.needs_input_grad[:4]
        if ctx.n_sorted == 0:
            recv_x, sorted_weights, up_proj, down_proj, _, _, _ = ctx.saved_tensors
            return (
                torch.zeros_like(recv_x) if needs_x else None,
                torch.zeros_like(sorted_weights) if needs_w else None,
                torch.zeros_like(up_proj) if needs_up else None,
                torch.zeros_like(down_proj) if needs_down else None,
                None,
                None,
                None,
            )

        saved_x, r, sorted_weights, up_proj, down_proj, sorted_token_idx, inv_map, offs_i32 = ctx.saved_tensors
        grad_out = _normalize_grad_out(grad_out)
        dtype = ctx.x_dtype
        if grad_out.dtype != dtype:
            grad_out = grad_out.to(dtype)
        up_w = up_proj if up_proj.dtype == dtype else up_proj.to(dtype)
        down_w = down_proj if down_proj.dtype == dtype else down_proj.to(dtype)

        g_sorted = grad_out.index_select(0, sorted_token_idx)
        need_dh = needs_x or needs_up
        need_u = need_dh or needs_w

        if need_u:
            u = F.grouped_mm(g_sorted, down_w.transpose(-2, -1), offs=offs_i32)
        else:
            u = torch.empty(r.shape, device=r.device, dtype=dtype)

        dh, wa, dw = _relu2_adjoint_backward(
            r,
            u,
            sorted_weights,
            need_dh=need_dh,
            need_wa=needs_down,
            need_dw=needs_w,
            apply_relu=True,
        )
        del u

        grad_down = None
        if needs_down:
            grad_down = F.grouped_mm(wa.transpose(-2, -1), g_sorted, offs=offs_i32)
            if grad_down.dtype != down_proj.dtype:
                grad_down = grad_down.to(down_proj.dtype)
        del wa, g_sorted

        grad_x = None
        if needs_x:
            dx_sorted = F.grouped_mm(dh, up_w.transpose(-2, -1), offs=offs_i32)
            grad_x = gather_reduce_rows(dx_sorted, inv_map)
            del dx_sorted

        grad_up = None
        if needs_up:
            x_sorted = saved_x.index_select(0, sorted_token_idx)
            grad_up = F.grouped_mm(x_sorted.transpose(-2, -1), dh, offs=offs_i32)
            del x_sorted
            if grad_up.dtype != up_proj.dtype:
                grad_up = grad_up.to(up_proj.dtype)
        del dh

        grad_weights = dw.to(sorted_weights.dtype) if needs_w and dw is not None else None
        return grad_x, grad_weights, grad_up, grad_down, None, None, None


def compact_adjoint_moe(
    recv_x: torch.Tensor,
    sorted_weights: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Grouped-GEMM ReLU^2 MoE expert forward+backward with exact linear adjoint."""
    return _CompactAdjointMoEFunction.apply(
        recv_x,
        sorted_weights,
        up_proj,
        down_proj,
        sorted_token_idx,
        inv_map,
        offs,
    )


def warm_nemotron_moe_kernels(device: torch.device, top_k: int) -> None:
    """Precompile every live Nemotron MoE Triton binary for ``(device, top_k)`` before any EP dispatch."""
    if device.type != "cuda":
        return
    key = (device.index if device.index is not None else torch.cuda.current_device(), top_k)
    if key in _warmed_device_topk:
        return
    _warmed_device_topk.add(key)
    warm_nemotron_moe_readonly_kernels(device)
    n_experts = max(top_k + 2, 8)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        rw = torch.zeros((n_experts, _WARMUP_HIDDEN), device=device, dtype=torch.bfloat16)
        dz = torch.zeros((_WARMUP_ROWS, top_k), device=device, dtype=torch.float32)
        idx = torch.zeros((_WARMUP_ROWS, top_k), device=device, dtype=torch.long)
        sparse_router_grad_x(dz, idx, rw)


def warm_nemotron_moe_readonly_kernels(device: torch.device) -> None:
    """Precompile the read-only-``h`` ReLU^2 forward and backward Triton variants for ``device``."""
    if device.type != "cuda":
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if dev_idx in _warmed_readonly_devices:
        return
    _warmed_readonly_devices.add(dev_idx)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        h = torch.zeros((_WARMUP_ROWS, _WARMUP_INTER), device=device, dtype=torch.bfloat16)
        h_ro, _ = relu2_square_readonly(h)
        u = torch.zeros_like(h_ro)
        w = torch.zeros((_WARMUP_ROWS,), device=device, dtype=torch.float32)
        _relu2_adjoint_backward(h_ro, u, w, need_dh=True, need_wa=True, need_dw=True, apply_relu=True)
        relu2_mlp_backward(h_ro, torch.zeros_like(h_ro), need_a=True, apply_relu=True)


def mark_nemotron_moe_warmed(
    device: torch.device,
    *,
    top_k: int | None = None,
    readonly: bool = False,
) -> None:
    """Record that offline precompilation has populated the Nemotron compact-MoE Triton cache for ``device``."""
    if device.type != "cuda":
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if top_k is not None:
        _warmed_device_topk.add((dev_idx, int(top_k)))
    if readonly:
        _warmed_readonly_devices.add(dev_idx)


def get_nemotron_moe_triton_kernels() -> dict[str, Any]:
    """Return compact-MoE Triton JIT kernels and launch constants for offline precompilation."""
    return {
        "relu2_fwd": _relu2_fwd_kernel,
        "relu2_adjoint_bwd": _relu2_adjoint_bwd_kernel,
        "relu2_mlp_bwd": _relu2_mlp_bwd_kernel,
        "sparse_router_bwd_dx": _sparse_router_bwd_dx_kernel,
        "relu2_block_m": _RELU2_BLOCK_M,
        "relu2_rows": _RELU2_ROWS,
        "adjoint_block_m": _ADJOINT_BLOCK_M,
        "sparse_bwd_block_h": _SPARSE_BWD_BLOCK_H,
    }
