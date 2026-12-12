"""Compact BF16 Triton kernels for Nemotron-H MoE: fused ReLU^2, linear-adjoint routed expert FFN, fused shared-MLP
backward, FP32-output Tensor-Core router GEMM, and sparse top-k router input-gradient accumulation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.blockwise_fp8_sm90 import (
    BlockwiseFP8Mode,
    fp8_grouped_mm_dgrad,
    fp8_grouped_mm_fwd,
    fp8_grouped_mm_wgrad,
    fp8_mm_dgrad,
    fp8_mm_fwd,
    fp8_mm_wgrad,
    parse_blockwise_fp8_mode,
    resolve_effective_fp8_mode,
)
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.nemotron_tunable_gemm import (
    cuda_relu2_adjoint_bwd_bf16,
    cuda_relu2_fwd_bf16,
    gather_bf16_i32,
    gather_reduce_bf16_i32,
    nemotron_grouped_mm_dgrad,
    nemotron_grouped_mm_fwd,
    nemotron_grouped_mm_wgrad,
)

NEMOTRON_FP8_GEMM_ENV = "HALO_NEMOTRON_FP8_GEMM"

_RELU2_BLOCK_M = 1024
_RELU2_ROWS = 4
_ADJOINT_BLOCK_M = 1024
_ROUTER_BLOCK_M = 64
_ROUTER_BLOCK_N = 64
_ROUTER_BLOCK_K = 64
_SPARSE_BWD_BLOCK_H = 1024
RMSNORM_MAX_HIDDEN = 4096
_RMSNORM_BLOCK_H = 4096
_RMSNORM_BWD_PROGRAMS = 128
_TOPK_NORM_EPS = 1e-20
_WARMUP_ROWS = 16
_WARMUP_HIDDEN = 64
_WARMUP_INTER = 64
_FP8_GROUP_SIZE = 128
_FP8_E4M3_MAX = 448.0

# (device_index, top_k) pairs whose Triton binaries are already compiled in this process.
_warmed_device_topk: set[tuple[int, int]] = set()
_warmed_readonly_devices: set[int] = set()
_warmed_fp8_devices: set[int] = set()
_fp8_gemm_mode_override: BlockwiseFP8Mode | None = None


def nemotron_fp8_gemm_mode() -> BlockwiseFP8Mode:
    """Active SM90 blockwise FP8 GEMM mode from ``HALO_NEMOTRON_FP8_GEMM`` (default ``'off'``)."""
    if _fp8_gemm_mode_override is not None:
        return _fp8_gemm_mode_override
    return parse_blockwise_fp8_mode(NEMOTRON_FP8_GEMM_ENV)


def set_nemotron_fp8_gemm_mode(mode: BlockwiseFP8Mode | None) -> None:
    """Pin Nemotron FP8 GEMM mode in-process for paired benchmarks/tests; ``None`` restores reading the env var."""
    global _fp8_gemm_mode_override
    if mode is not None and mode not in ("off", "native", "emulate"):
        raise ValueError(f"Invalid Nemotron FP8 GEMM mode {mode!r}; expected 'off', 'native', 'emulate', or None")
    _fp8_gemm_mode_override = mode


def resolve_nemotron_fp8_mode(device: torch.device, mode: BlockwiseFP8Mode | None = None) -> int:
    """Resolve effective C++ FP8 mode (``0`` exact BF16, ``1`` SM90 native, ``2`` emulate) for ``device``."""
    requested = nemotron_fp8_gemm_mode() if mode is None else mode
    return resolve_effective_fp8_mode(device, requested, owner="nemotron_h_moe")


@triton.jit(do_not_specialize=["n_rows", "width"])
def _relu2_fwd_kernel(
    h_ptr,
    a_ptr,
    n_rows,
    width,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    WRITE_R: tl.constexpr = True,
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
    APPLY_RELU: tl.constexpr = False,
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
    APPLY_RELU: tl.constexpr = False,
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


@triton.jit(do_not_specialize=["n_rows", "width", "n_groups"])
def _relu2_fwd_fp8_r_kernel(
    h_ptr,
    a_ptr,
    r_fp8_ptr,
    r_scale_ptr,
    n_rows,
    width,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Exact BF16 ``a = relu(h)^2`` forward fused with 1x128 FP8 E4M3 quantization of saved ``r = relu(h)``."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    pid_g = tl.program_id(1).to(tl.int64)
    cols = pid_g * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_valid = row < n_rows
        mask = col_mask & row_valid
        offset = row * width + cols
        h_val = tl.load(h_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        r_bf16 = tl.maximum(h_val, 0.0).to(tl.bfloat16)
        r_f32 = r_bf16.to(tl.float32)
        a_bf16 = (r_f32 * r_f32).to(tl.bfloat16)
        tl.store(a_ptr + offset, a_bf16, mask=mask)
        amax = tl.max(r_f32, axis=0)
        scale = tl.where(amax > 0.0, amax / 448.0, 1.0)
        inv_scale = tl.where(amax > 0.0, 448.0 / amax, 0.0)
        r_q = tl.minimum(r_f32 * inv_scale, 448.0).to(tl.float8e4nv)
        tl.store(r_fp8_ptr + offset, r_q, mask=mask)
        tl.store(r_scale_ptr + row * n_groups + pid_g, scale, mask=row_valid)


@triton.jit(do_not_specialize=["n_rows", "width", "n_groups", "need_dh", "need_wa", "need_dw"])
def _relu2_adjoint_bwd_fp8_r_kernel(
    r_fp8_ptr,
    r_scale_ptr,
    u_ptr,
    w_ptr,
    dh_ptr,
    wa_ptr,
    dw_ptr,
    n_rows,
    width,
    n_groups,
    need_dh,
    need_wa,
    need_dw,
    BLOCK_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Adjoint backward reading 1x128 FP8 ``r`` (2x less HBM read traffic than bf16) and fp32 group scales."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    w_val = tl.load(w_ptr + row).to(tl.float32)
    two_w = 2.0 * w_val
    row_base = row * width
    scale_base = row * n_groups
    dot_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start in range(0, width, BLOCK_M):
        cols = start + tl.arange(0, BLOCK_M)
        mask = cols < width
        offset = row_base + cols
        g_idx = cols // GROUP_SIZE
        r_q = tl.load(r_fp8_ptr + offset, mask=mask).to(tl.float32)
        scale = tl.load(r_scale_ptr + scale_base + g_idx, mask=mask, other=0.0).to(tl.float32)
        r_val = tl.where(mask, r_q * scale, 0.0)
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


@triton.jit(do_not_specialize=["n_rows", "width", "n_groups", "need_a"])
def _relu2_mlp_bwd_fp8_r_kernel(
    r_fp8_ptr,
    r_scale_ptr,
    da_ptr,
    dh_ptr,
    a_ptr,
    n_rows,
    width,
    n_groups,
    need_a,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    g_idx = cols // GROUP_SIZE
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        offset = row * width + cols
        r_q = tl.load(r_fp8_ptr + offset, mask=mask).to(tl.float32)
        scale = tl.load(r_scale_ptr + row * n_groups + g_idx, mask=mask, other=0.0).to(tl.float32)
        r_val = tl.where(mask, r_q * scale, 0.0)
        da_val = tl.load(da_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + offset, (2.0 * r_val * da_val).to(tl.bfloat16), mask=mask)
        if need_a:
            tl.store(a_ptr + offset, (r_val * r_val).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "width", "n_groups", "stride_x"])
def _quantize_1x128_fp8_kernel(
    x_ptr,
    x_fp8_ptr,
    x_scale_ptr,
    n_rows,
    width,
    n_groups,
    stride_x,
    GROUP_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Signed 1x128 blockwise FP8 E4M3 quantization for saved activations (e.g. MoE ``recv_x``)."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    pid_g = tl.program_id(1).to(tl.int64)
    cols = pid_g * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_valid = row < n_rows
        mask = col_mask & row_valid
        x_val = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x_val), axis=0)
        scale = tl.where(amax > 0.0, amax / 448.0, 1.0)
        inv_scale = tl.where(amax > 0.0, 448.0 / amax, 0.0)
        q = tl.maximum(tl.minimum(x_val * inv_scale, 448.0), -448.0).to(tl.float8e4nv)
        tl.store(x_fp8_ptr + row * width + cols, q, mask=mask)
        tl.store(x_scale_ptr + row * n_groups + pid_g, scale, mask=row_valid)


@triton.jit(do_not_specialize=["n_sorted", "width", "n_groups"])
def _dequant_gather_1x128_fp8_kernel(
    x_fp8_ptr,
    x_scale_ptr,
    idx_ptr,
    out_ptr,
    n_sorted,
    width,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Fused dequantize + row gather: ``out[i] = dequant(x_fp8[idx[i]], x_scale[idx[i]])`` in one pass."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    pid_g = tl.program_id(1).to(tl.int64)
    cols = pid_g * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        out_row = row0 + r
        row_valid = out_row < n_sorted
        mask = col_mask & row_valid
        src_row = tl.load(idx_ptr + out_row, mask=row_valid, other=0).to(tl.int64)
        q = tl.load(x_fp8_ptr + src_row * width + cols, mask=mask).to(tl.float32)
        scale = tl.load(x_scale_ptr + src_row * n_groups + pid_g, mask=row_valid, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_row * width + cols, (q * scale).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "n_experts", "hidden", "stride_am", "stride_bn", "stride_cm"])
def _tc_router_fwd_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    n_tokens,
    n_experts,
    hidden,
    stride_am,
    stride_bn,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Exact BF16 Tensor-Core GEMM with FP32 accumulation and FP32 output: C[M, N] = A[M, K] @ B[N, K]^T."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < n_tokens
    mask_n = offs_n < n_experts
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, hidden, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < hidden
        a_tile = tl.load(
            a_ptr + offs_m[:, None] * stride_am + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b_tile = tl.load(
            b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None],
            mask=mask_n[None, :] & mask_k[:, None],
            other=0.0,
        )
        acc = tl.dot(a_tile, b_tile, acc, out_dtype=tl.float32)
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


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


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    eps,
    BLOCK_H: tl.constexpr,
):
    """Exact NemotronHRMSNorm forward in fp32, single pass over x and w."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    offset = row * hidden + cols
    x_f = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x_f * x_f, axis=0) / hidden
    rstd = tl.math.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + offset, (x_f * rstd * w_f).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden", "num_programs", "need_dx", "need_dw"])
def _rmsnorm_bwd_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    hidden,
    num_programs,
    need_dx,
    need_dw,
    BLOCK_H: tl.constexpr,
):
    """Persistent-SM deterministic RMSNorm backward: single pass over x and dy, partial dW without atomics."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    w_f = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    inv_h = 1.0 / hidden
    row = pid
    while row < n_rows:
        offset = row * hidden + cols
        x_f = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        dy_f = tl.load(dy_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_norm = x_f * rstd
        if need_dw:
            dw_acc += dy_f * x_norm
        if need_dx:
            dy_w = dy_f * w_f
            c = tl.sum(dy_w * x_norm, axis=0) * inv_h
            dx_f = rstd * (dy_w - x_norm * c)
            tl.store(dx_ptr + offset, dx_f.to(tl.bfloat16), mask=mask)
        row += num_programs
    if need_dw:
        tl.store(partial_dw_ptr + pid * hidden + cols, dw_acc, mask=mask)


def relu2_inplace_and_square(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Overwrite ``h`` in place with ``r = relu(h)`` and return ``(r, bf16(r^2))``."""
    h = h.contiguous()
    a = torch.empty_like(h)
    n_rows, width = h.shape
    if n_rows == 0 or width == 0:
        return h, a
    if h.is_cuda and h.dtype == torch.bfloat16:
        grid = (triton.cdiv(n_rows, _RELU2_ROWS), triton.cdiv(width, _RELU2_BLOCK_M))
        _relu2_fwd_kernel[grid](h, a, n_rows, width, BLOCK_M=_RELU2_BLOCK_M, ROWS=_RELU2_ROWS, num_warps=8)
        return h, a
    h.relu_()
    a.copy_(h.square())
    return h, a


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


def _pad_width_for_fp8_groups(x_2d: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Pad trailing dim to a multiple of ``_FP8_GROUP_SIZE`` for the CPU reference path."""
    width = x_2d.shape[-1]
    n_groups = (width + _FP8_GROUP_SIZE - 1) // _FP8_GROUP_SIZE
    pad = n_groups * _FP8_GROUP_SIZE - width
    if pad > 0:
        x_2d = F.pad(x_2d, (0, pad))
    return x_2d, width, n_groups


def relu2_square_fp8_r(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact bf16 ``a = relu(h)^2`` and return ``(r_fp8, r_scale, a)`` in 1x128 FP8 E4M3."""
    h = h.contiguous()
    n_rows, width = h.shape
    n_groups = (width + _FP8_GROUP_SIZE - 1) // _FP8_GROUP_SIZE if width > 0 else 0
    a = torch.empty_like(h)
    r_fp8 = torch.empty((n_rows, width), device=h.device, dtype=torch.float8_e4m3fn)
    r_scale = torch.empty((n_rows, n_groups), device=h.device, dtype=torch.float32)
    if n_rows == 0 or width == 0:
        return r_fp8, r_scale, a
    if h.is_cuda and h.dtype == torch.bfloat16:
        grid = (triton.cdiv(n_rows, _RELU2_ROWS), n_groups)
        _relu2_fwd_fp8_r_kernel[grid](
            h,
            a,
            r_fp8,
            r_scale,
            n_rows,
            width,
            n_groups,
            GROUP_SIZE=_FP8_GROUP_SIZE,
            ROWS=_RELU2_ROWS,
            num_warps=4,
        )
        return r_fp8, r_scale, a
    r_val = h.relu()
    a.copy_(r_val.square())
    padded, _, ng = _pad_width_for_fp8_groups(r_val.float())
    blocks = padded.view(n_rows, ng, _FP8_GROUP_SIZE)
    amax = blocks.amax(dim=-1)
    scale = torch.where(amax > 0.0, amax / _FP8_E4M3_MAX, torch.ones_like(amax))
    inv_scale = torch.where(amax > 0.0, _FP8_E4M3_MAX / amax, torch.zeros_like(amax))
    q = (blocks * inv_scale.unsqueeze(-1)).clamp(0.0, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    r_fp8.copy_(q.view(n_rows, ng * _FP8_GROUP_SIZE)[:, :width])
    r_scale.copy_(scale)
    return r_fp8, r_scale, a


def _dequantize_1x128_fp8_cpu(x_fp8: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
    n_rows, width = x_fp8.shape
    padded, _, ng = _pad_width_for_fp8_groups(x_fp8.float())
    deq = (padded.view(n_rows, ng, _FP8_GROUP_SIZE) * x_scale.unsqueeze(-1)).view(n_rows, ng * _FP8_GROUP_SIZE)
    return deq[:, :width]


def quantize_1x128_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor to signed 1x128 FP8 E4M3 ``(x_fp8, x_scale)``."""
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    n_rows, width = x_c.shape
    n_groups = (width + _FP8_GROUP_SIZE - 1) // _FP8_GROUP_SIZE if width > 0 else 0
    x_fp8 = torch.empty((n_rows, width), device=x_c.device, dtype=torch.float8_e4m3fn)
    x_scale = torch.empty((n_rows, n_groups), device=x_c.device, dtype=torch.float32)
    if n_rows == 0 or width == 0:
        return x_fp8, x_scale
    if x_c.is_cuda and x_c.dtype == torch.bfloat16:
        grid = (triton.cdiv(n_rows, _RELU2_ROWS), n_groups)
        _quantize_1x128_fp8_kernel[grid](
            x_c,
            x_fp8,
            x_scale,
            n_rows,
            width,
            n_groups,
            x_c.stride(0),
            GROUP_SIZE=_FP8_GROUP_SIZE,
            ROWS=_RELU2_ROWS,
            num_warps=4,
        )
        return x_fp8, x_scale
    padded, _, ng = _pad_width_for_fp8_groups(x_c.float())
    blocks = padded.view(n_rows, ng, _FP8_GROUP_SIZE)
    amax = blocks.abs().amax(dim=-1)
    scale = torch.where(amax > 0.0, amax / _FP8_E4M3_MAX, torch.ones_like(amax))
    inv_scale = torch.where(amax > 0.0, _FP8_E4M3_MAX / amax, torch.zeros_like(amax))
    q = (blocks * inv_scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    x_fp8.copy_(q.view(n_rows, ng * _FP8_GROUP_SIZE)[:, :width])
    x_scale.copy_(scale)
    return x_fp8, x_scale


def dequant_gather_1x128_fp8(
    x_fp8: torch.Tensor, x_scale: torch.Tensor, sorted_token_idx: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Fused dequantize + row gather returning ``[n_sorted, width]`` in ``dtype``."""
    n_sorted = sorted_token_idx.shape[0]
    width = x_fp8.shape[1]
    n_groups = x_scale.shape[1]
    out = torch.empty((n_sorted, width), device=x_fp8.device, dtype=dtype)
    if n_sorted == 0 or width == 0:
        return out
    if x_fp8.is_cuda and dtype == torch.bfloat16:
        idx_c = sorted_token_idx.contiguous()
        grid = (triton.cdiv(n_sorted, _RELU2_ROWS), n_groups)
        _dequant_gather_1x128_fp8_kernel[grid](
            x_fp8,
            x_scale,
            idx_c,
            out,
            n_sorted,
            width,
            n_groups,
            GROUP_SIZE=_FP8_GROUP_SIZE,
            ROWS=_RELU2_ROWS,
            num_warps=4,
        )
        return out
    deq = _dequantize_1x128_fp8_cpu(x_fp8, x_scale).to(dtype)
    out.copy_(deq.index_select(0, sorted_token_idx.to(torch.long)))
    return out


def _relu2_adjoint_backward_fp8_r(
    r_fp8: torch.Tensor,
    r_scale: torch.Tensor,
    u: torch.Tensor,
    weights: torch.Tensor,
    *,
    need_dh: bool,
    need_wa: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``(dh, wa, dw)`` in one pass reading 1x128 FP8 ``r``; overwrites ``u`` in place as ``dh``."""
    n_rows, width = r_fp8.shape
    n_groups = r_scale.shape[1]
    dh = u if need_dh else None
    wa = torch.empty_like(u) if need_wa else None
    dw = torch.empty((n_rows,), device=u.device, dtype=torch.float32) if need_dw else None
    if n_rows == 0:
        return dh, wa, dw
    if r_fp8.is_cuda and u.dtype == torch.bfloat16:
        dummy_2d = u
        dummy_1d = dw if dw is not None else weights
        _relu2_adjoint_bwd_fp8_r_kernel[(n_rows,)](
            r_fp8,
            r_scale,
            u,
            weights.contiguous(),
            dh if dh is not None else dummy_2d,
            wa if wa is not None else dummy_2d,
            dummy_1d,
            n_rows,
            width,
            n_groups,
            int(need_dh),
            int(need_wa),
            int(need_dw),
            BLOCK_M=_ADJOINT_BLOCK_M,
            GROUP_SIZE=_FP8_GROUP_SIZE,
            num_warps=8,
        )
        return dh, wa, dw
    r_f = _dequantize_1x128_fp8_cpu(r_fp8, r_scale)
    u_f = u.float()
    w_f = weights.float().unsqueeze(-1)
    a_f = (r_f * r_f).to(u.dtype).float()
    if need_dw:
        dw = (u_f * a_f).sum(dim=-1)
    if need_dh:
        dh = (2.0 * w_f * r_f * u_f).to(u.dtype)
    if need_wa:
        wa = (w_f * a_f).to(u.dtype)
    return dh, wa, dw


def relu2_mlp_backward_fp8_r(
    r_fp8: torch.Tensor, r_scale: torch.Tensor, da: torch.Tensor, *, need_a: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Overwrite ``da`` in place with ``dh = bf16(2*r*da)`` from 1x128 FP8 ``r`` and emit ``a = bf16(r^2)``."""
    da = da.contiguous()
    a = torch.empty_like(da) if need_a else None
    n_rows, width = r_fp8.shape
    n_groups = r_scale.shape[1]
    if n_rows == 0 or width == 0:
        return da, a
    if r_fp8.is_cuda and da.dtype == torch.bfloat16:
        grid = (triton.cdiv(n_rows, _RELU2_ROWS), triton.cdiv(width, _RELU2_BLOCK_M))
        _relu2_mlp_bwd_fp8_r_kernel[grid](
            r_fp8,
            r_scale,
            da,
            da,
            a if a is not None else da,
            n_rows,
            width,
            n_groups,
            int(need_a),
            BLOCK_M=_RELU2_BLOCK_M,
            ROWS=_RELU2_ROWS,
            GROUP_SIZE=_FP8_GROUP_SIZE,
            num_warps=8,
        )
        return da, a
    r_f = _dequantize_1x128_fp8_cpu(r_fp8, r_scale)
    dh = (2.0 * r_f * da.float()).to(da.dtype)
    if need_a:
        a = (r_f * r_f).to(da.dtype)
    return dh, a


def _relu2_adjoint_backward(
    r: torch.Tensor,
    u: torch.Tensor,
    weights: torch.Tensor,
    *,
    need_dh: bool,
    need_wa: bool,
    need_dw: bool,
    apply_relu: bool = False,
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
    apply_relu: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute ``(dh, wa, dw)`` in one pass; overwrites ``u`` in place as ``dh`` when ``need_dh``."""
    return _relu2_adjoint_backward(
        r, u, weights, need_dh=need_dh, need_wa=need_wa, need_dw=need_dw, apply_relu=apply_relu
    )


def relu2_mlp_backward(
    r: torch.Tensor, da: torch.Tensor, *, need_a: bool, apply_relu: bool = False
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


def tc_bf16_linear_fp32_out(flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``F.linear(flat.float(), weight.float())`` on BF16 Tensor Cores with FP32 output."""
    n_tokens, hidden = flat.shape
    n_experts = weight.shape[0]
    if flat.is_cuda and flat.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16 and n_tokens > 0:
        flat_c = flat.contiguous()
        weight_c = weight.contiguous()
        out = torch.empty((n_tokens, n_experts), device=flat.device, dtype=torch.float32)
        grid = (triton.cdiv(n_tokens, _ROUTER_BLOCK_M), triton.cdiv(n_experts, _ROUTER_BLOCK_N))
        _tc_router_fwd_kernel[grid](
            flat_c,
            weight_c,
            out,
            n_tokens,
            n_experts,
            hidden,
            flat_c.stride(0),
            weight_c.stride(0),
            out.stride(0),
            BLOCK_M=_ROUTER_BLOCK_M,
            BLOCK_N=_ROUTER_BLOCK_N,
            BLOCK_K=_ROUTER_BLOCK_K,
            num_warps=4,
            num_stages=3,
        )
        return out
    with torch.amp.autocast("cuda", enabled=False):
        return F.linear(flat.float(), weight.float())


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
    # CPU / non-bf16 reference path.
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
    """Gateless ReLU^2 grouped-GEMM MoE using linear adjoint ``<g, aW> == <gW^T, a>``: saves only ``r = relu(h)`` and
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
        readonly_h: bool = False,
        fp8_saved_r: bool = False,
        fp8_saved_x: bool = False,
        fp8_mode: BlockwiseFP8Mode = "off",
        offs_cpu: torch.Tensor | None = None,
        use_tunable_gemm: bool = False,
        host_offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        n_sorted = sorted_token_idx.shape[0]
        ctx.readonly_h = bool(readonly_h)
        ctx.fp8_saved_r = bool(fp8_saved_r)
        ctx.fp8_saved_x = bool(fp8_saved_x)
        ctx.use_tunable_gemm = bool(use_tunable_gemm)
        dtype = recv_x.dtype
        ctx.x_dtype = dtype
        use_fp8 = (
            fp8_mode != "off" and dtype == torch.bfloat16 and resolve_nemotron_fp8_mode(recv_x.device, fp8_mode) != 0
        )
        ctx.fp8_mode = fp8_mode if use_fp8 else "off"
        effective_host_offs = offs_cpu if offs_cpu is not None else host_offs
        if n_sorted == 0:
            ctx.n_sorted = 0
            ctx.offs_cpu = None
            ctx.host_offs = effective_host_offs
            ctx.save_for_backward(recv_x, sorted_weights, up_proj, down_proj, sorted_token_idx, inv_map, offs_i32)
            return torch.zeros((inv_map.shape[0], down_proj.shape[-1]), device=recv_x.device, dtype=recv_x.dtype)

        up_w = up_proj if up_proj.dtype == dtype else up_proj.to(dtype)
        down_w = down_proj if down_proj.dtype == dtype else down_proj.to(dtype)

        use_tg = ctx.use_tunable_gemm
        sorted_tokens = (
            gather_bf16_i32(recv_x, sorted_token_idx) if use_tg else recv_x.index_select(0, sorted_token_idx)
        )
        if use_fp8:
            # Reuse host-side expert offsets across all 6 grouped GEMMs (0 D2H syncs at EP > 1).
            cached_offs_cpu = effective_host_offs if effective_host_offs is not None else offs_i32.to("cpu")
            h = fp8_grouped_mm_fwd(
                sorted_tokens, up_w, offs_i32, offs_cpu=cached_offs_cpu, mode=fp8_mode, use_grouped_mm_bf16=True
            )
        elif use_tg:
            cached_offs_cpu = None
            h = nemotron_grouped_mm_fwd(sorted_tokens, up_w, offs_i32, effective_host_offs)
        else:
            cached_offs_cpu = None
            h = F.grouped_mm(sorted_tokens, up_w, offs=offs_i32)
        del sorted_tokens

        if fp8_saved_r:
            r, r_scale, a = relu2_square_fp8_r(h)
            del h
        else:
            fast_r2 = cuda_relu2_fwd_bf16(h, readonly_h=readonly_h) if use_tg else None
            if fast_r2 is not None:
                r, a = fast_r2
            else:
                r, a = relu2_square_readonly(h) if readonly_h else relu2_inplace_and_square(h)
            r_scale = None
        if use_fp8:
            expert_out = fp8_grouped_mm_fwd(
                a, down_w, offs_i32, offs_cpu=cached_offs_cpu, mode=fp8_mode, use_grouped_mm_bf16=True
            )
        elif use_tg:
            expert_out = nemotron_grouped_mm_fwd(a, down_w, offs_i32, effective_host_offs)
        else:
            expert_out = F.grouped_mm(a, down_w, offs=offs_i32)
        del a

        w_out = sorted_weights if sorted_weights.dtype == dtype else sorted_weights.to(dtype)
        out = (
            gather_reduce_bf16_i32(expert_out, inv_map, w_out)
            if use_tg
            else gather_reduce_rows(expert_out, inv_map, w_out)
        )
        del expert_out

        if fp8_saved_x:
            saved_x, x_scale = quantize_1x128_fp8(recv_x)
        else:
            saved_x, x_scale = recv_x, None

        ctx.n_sorted = n_sorted
        ctx.offs_cpu = cached_offs_cpu
        ctx.host_offs = effective_host_offs
        ctx.save_for_backward(
            saved_x, x_scale, r, r_scale, sorted_weights, up_proj, down_proj, sorted_token_idx, inv_map, offs_i32
        )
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
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        (
            saved_x,
            x_scale,
            r,
            r_scale,
            sorted_weights,
            up_proj,
            down_proj,
            sorted_token_idx,
            inv_map,
            offs_i32,
        ) = ctx.saved_tensors
        grad_out = _normalize_grad_out(grad_out)
        dtype = ctx.x_dtype
        if grad_out.dtype != dtype:
            grad_out = grad_out.to(dtype)
        up_w = up_proj if up_proj.dtype == dtype else up_proj.to(dtype)
        down_w = down_proj if down_proj.dtype == dtype else down_proj.to(dtype)

        use_tg = ctx.use_tunable_gemm
        host_offs = ctx.host_offs
        fp8_mode = ctx.fp8_mode
        use_fp8 = fp8_mode != "off"
        offs_cpu = ctx.offs_cpu

        g_sorted = (
            gather_bf16_i32(grad_out, sorted_token_idx) if use_tg else grad_out.index_select(0, sorted_token_idx)
        )
        need_dh = needs_x or needs_up
        need_u = need_dh or needs_w

        if need_u:
            if use_fp8:
                u = fp8_grouped_mm_dgrad(
                    g_sorted, down_w, offs_i32, offs_cpu=offs_cpu, mode=fp8_mode, use_grouped_mm_bf16=True
                )
            elif use_tg:
                u = nemotron_grouped_mm_dgrad(g_sorted, down_w, offs_i32, host_offs)
            else:
                u = F.grouped_mm(g_sorted, down_w.transpose(-2, -1), offs=offs_i32)
        else:
            u = torch.empty(r.shape, device=r.device, dtype=dtype)

        if ctx.fp8_saved_r:
            dh, wa, dw = _relu2_adjoint_backward_fp8_r(
                r, r_scale, u, sorted_weights, need_dh=need_dh, need_wa=needs_down, need_dw=needs_w
            )
        else:
            fast_bwd = (
                cuda_relu2_adjoint_bwd_bf16(
                    r,
                    u,
                    sorted_weights,
                    need_dh=need_dh,
                    need_wa=needs_down,
                    need_dw=needs_w,
                    apply_relu=ctx.readonly_h,
                )
                if use_tg
                else None
            )
            if fast_bwd is not None:
                dh, wa, dw = fast_bwd
            else:
                dh, wa, dw = _relu2_adjoint_backward(
                    r,
                    u,
                    sorted_weights,
                    need_dh=need_dh,
                    need_wa=needs_down,
                    need_dw=needs_w,
                    apply_relu=ctx.readonly_h,
                )
        del u

        grad_down = None
        if needs_down:
            if use_fp8:
                grad_down = fp8_grouped_mm_wgrad(
                    wa,
                    g_sorted,
                    offs_i32,
                    offs_cpu=offs_cpu,
                    num_experts=down_w.shape[0],
                    mode=fp8_mode,
                    use_grouped_mm_bf16=True,
                )
            elif use_tg:
                grad_down = nemotron_grouped_mm_wgrad(wa, g_sorted, offs_i32, host_offs)
            else:
                grad_down = F.grouped_mm(wa.transpose(-2, -1), g_sorted, offs=offs_i32)
            if grad_down.dtype != down_proj.dtype:
                grad_down = grad_down.to(down_proj.dtype)
        del wa, g_sorted

        grad_x = None
        if needs_x:
            if use_fp8:
                dx_sorted = fp8_grouped_mm_dgrad(
                    dh, up_w, offs_i32, offs_cpu=offs_cpu, mode=fp8_mode, use_grouped_mm_bf16=True
                )
            elif use_tg:
                dx_sorted = nemotron_grouped_mm_dgrad(dh, up_w, offs_i32, host_offs)
            else:
                dx_sorted = F.grouped_mm(dh, up_w.transpose(-2, -1), offs=offs_i32)
            grad_x = gather_reduce_bf16_i32(dx_sorted, inv_map) if use_tg else gather_reduce_rows(dx_sorted, inv_map)
            del dx_sorted

        grad_up = None
        if needs_up:
            if ctx.fp8_saved_x:
                x_sorted = dequant_gather_1x128_fp8(saved_x, x_scale, sorted_token_idx, dtype)
            else:
                x_sorted = (
                    gather_bf16_i32(saved_x, sorted_token_idx) if use_tg else saved_x.index_select(0, sorted_token_idx)
                )
            if use_fp8:
                grad_up = fp8_grouped_mm_wgrad(
                    x_sorted,
                    dh,
                    offs_i32,
                    offs_cpu=offs_cpu,
                    num_experts=up_w.shape[0],
                    mode=fp8_mode,
                    use_grouped_mm_bf16=True,
                )
            elif use_tg:
                grad_up = nemotron_grouped_mm_wgrad(x_sorted, dh, offs_i32, host_offs)
            else:
                grad_up = F.grouped_mm(x_sorted.transpose(-2, -1), dh, offs=offs_i32)
            del x_sorted
            if grad_up.dtype != up_proj.dtype:
                grad_up = grad_up.to(up_proj.dtype)
        del dh

        grad_weights = dw.to(sorted_weights.dtype) if needs_w and dw is not None else None
        return grad_x, grad_weights, grad_up, grad_down, None, None, None, None, None, None, None, None, None, None


class _CompactReLU2MLPFunction(torch.autograd.Function):
    """Biasless ``down_proj(relu(up_proj(x))^2)`` saving only ``r = relu(h)`` (optionally 1x128 FP8 E4M3)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        fp8_saved_r: bool = False,
        fp8_mode: BlockwiseFP8Mode = "off",
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        use_fp8 = (
            fp8_mode != "off"
            and x_2d.dtype == torch.bfloat16
            and up_weight.dtype == torch.bfloat16
            and down_weight.dtype == torch.bfloat16
            and resolve_nemotron_fp8_mode(x_2d.device, fp8_mode) != 0
        )
        h = fp8_mm_fwd(x_2d, up_weight, mode=fp8_mode) if use_fp8 else F.linear(x_2d, up_weight)
        if fp8_saved_r:
            r, r_scale, a = relu2_square_fp8_r(h)
            del h
        else:
            r, a = relu2_inplace_and_square(h)
            r_scale = None
        out = fp8_mm_fwd(a, down_weight, mode=fp8_mode) if use_fp8 else F.linear(a, down_weight)
        del a
        ctx.orig_shape = orig_shape
        ctx.fp8_saved_r = bool(fp8_saved_r)
        ctx.fp8_mode = fp8_mode if use_fp8 else "off"
        ctx.save_for_backward(x_2d, r, r_scale, up_weight, down_weight)
        return out.view(*orig_shape[:-1], down_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_up, needs_down = ctx.needs_input_grad[:3]
        x_2d, r, r_scale, up_weight, down_weight = ctx.saved_tensors
        dy_2d = _normalize_grad_out(grad_out).reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != up_weight.dtype:
            dy_2d = dy_2d.to(up_weight.dtype)

        fp8_mode = ctx.fp8_mode
        use_fp8 = fp8_mode != "off"
        da = fp8_mm_dgrad(dy_2d, down_weight, mode=fp8_mode) if use_fp8 else F.linear(dy_2d, down_weight.t())
        if ctx.fp8_saved_r:
            dh, a = relu2_mlp_backward_fp8_r(r, r_scale, da, need_a=needs_down)
        else:
            dh, a = relu2_mlp_backward(r, da, need_a=needs_down)

        grad_down = (fp8_mm_wgrad(dy_2d, a, mode=fp8_mode) if use_fp8 else dy_2d.t() @ a) if needs_down else None
        del a, dy_2d

        if needs_x:
            dx = fp8_mm_dgrad(dh, up_weight, mode=fp8_mode) if use_fp8 else (dh @ up_weight)
            grad_x = dx.view(*ctx.orig_shape)
        else:
            grad_x = None
        grad_up = (fp8_mm_wgrad(dh, x_2d, mode=fp8_mode) if use_fp8 else dh.t() @ x_2d) if needs_up else None
        del dh
        return grad_x, grad_up, grad_down, None, None


class _TCRouterLinearFunction(torch.autograd.Function):
    """Exact FP32-output BF16 Tensor-Core router linear without materializing or saving ``flat.float()``."""

    @staticmethod
    def forward(ctx, flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(flat, weight)
        return tc_bf16_linear_fp32_out(flat, weight)

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        flat, weight = ctx.saved_tensors
        needs_x, needs_w = ctx.needs_input_grad
        gl = grad_logits.to(weight.dtype)
        grad_x = F.linear(gl, weight.t()) if needs_x else None
        grad_w = gl.t() @ flat.to(weight.dtype) if needs_w else None
        return grad_x, grad_w


class _CompactTCRouterTopKFunction(torch.autograd.Function):
    """Fused TC router GEMM + sigmoid + bias + top-k + renorm with sparse backward; saves only ``(flat, weight,
    topk_indices, topk_scores)``."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = tc_bf16_linear_fp32_out(flat, weight)
        scores = logits.sigmoid()
        del logits
        selection_scores = scores + bias if bias is not None else scores
        topk_indices = torch.topk(selection_scores, k=top_k, dim=-1, sorted=False).indices
        del selection_scores
        topk_scores = scores.gather(1, topk_indices)
        del scores
        if norm_topk_prob:
            denom = topk_scores.sum(dim=-1, keepdim=True) + _TOPK_NORM_EPS
            topk_weights = (topk_scores / denom) * routed_scaling_factor
        else:
            topk_weights = topk_scores * routed_scaling_factor
        ctx.norm_topk_prob = norm_topk_prob
        ctx.routed_scaling_factor = routed_scaling_factor
        ctx.mark_non_differentiable(topk_indices)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(flat, weight, topk_indices, topk_scores)
        return topk_indices, topk_weights

    @staticmethod
    def backward(ctx, _grad_indices, grad_weights: torch.Tensor | None):
        if grad_weights is None:
            return None, None, None, None, None, None
        flat, weight, topk_indices, topk_scores = ctx.saved_tensors
        needs_x, needs_w = ctx.needs_input_grad[:2]
        g = grad_weights.float() * ctx.routed_scaling_factor
        if ctx.norm_topk_prob:
            inv_denom = 1.0 / (topk_scores.sum(dim=-1, keepdim=True) + _TOPK_NORM_EPS)
            dot = (g * topk_scores).sum(dim=-1, keepdim=True)
            ds = inv_denom * (g - inv_denom * dot)
        else:
            ds = g
        dz = ds * topk_scores * (1.0 - topk_scores)  # [T, K] fp32

        grad_flat = sparse_router_grad_x(dz, topk_indices, weight) if needs_x else None
        grad_weight = None
        if needs_w:
            grad_logits = torch.zeros((flat.shape[0], weight.shape[0]), device=weight.device, dtype=weight.dtype)
            grad_logits.scatter_(1, topk_indices, dz.to(weight.dtype))
            grad_weight = grad_logits.t() @ flat.to(weight.dtype)
        return grad_flat, grad_weight, None, None, None, None


class _CompactRMSNormFunction(torch.autograd.Function):
    """Fused NemotronHRMSNorm saving only ``(x_2d, weight, rstd)`` instead of eager fp32 intermediates."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        hidden = orig_shape[-1]
        x_2d = x.reshape(-1, hidden).contiguous()
        n_rows = x_2d.shape[0]
        if (
            x_2d.is_cuda
            and x_2d.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and hidden <= RMSNORM_MAX_HIDDEN
        ):
            y = torch.empty_like(x_2d)
            rstd = torch.empty((n_rows,), device=x_2d.device, dtype=torch.float32)
            if n_rows > 0:
                _rmsnorm_fwd_kernel[(n_rows,)](
                    x_2d, weight.contiguous(), y, rstd, n_rows, hidden, eps, BLOCK_H=_RMSNORM_BLOCK_H, num_warps=8
                )
            ctx.orig_shape = orig_shape
            ctx.eps = eps
            ctx.save_for_backward(x_2d, weight, rstd)
            return y.view(*orig_shape)
        x_f = x_2d.float()
        rstd = torch.rsqrt(x_f.pow(2).mean(-1) + eps)
        y = (x_f * rstd.unsqueeze(-1) * weight.float()).to(x_2d.dtype)
        ctx.orig_shape = orig_shape
        ctx.eps = eps
        ctx.save_for_backward(x_2d, weight, rstd)
        return y.view(*orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_w = ctx.needs_input_grad[:2]
        x_2d, weight, rstd = ctx.saved_tensors
        n_rows, hidden = x_2d.shape
        dy_2d = grad_out.reshape(-1, hidden).contiguous()
        if n_rows == 0:
            return (
                torch.empty_like(x_2d).view(*ctx.orig_shape) if needs_x else None,
                torch.zeros_like(weight) if needs_w else None,
                None,
            )
        if (
            x_2d.is_cuda
            and x_2d.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and hidden <= RMSNORM_MAX_HIDDEN
        ):
            num_progs = min(n_rows, _RMSNORM_BWD_PROGRAMS)
            dx = torch.empty_like(x_2d) if needs_x else x_2d
            partial_dw = (
                torch.empty((num_progs, hidden), device=x_2d.device, dtype=torch.float32)
                if needs_w
                else torch.empty((1, hidden), device=x_2d.device, dtype=torch.float32)
            )
            _rmsnorm_bwd_kernel[(num_progs,)](
                x_2d,
                dy_2d.to(torch.bfloat16) if dy_2d.dtype != torch.bfloat16 else dy_2d,
                weight.contiguous(),
                rstd,
                dx,
                partial_dw,
                n_rows,
                hidden,
                num_progs,
                int(needs_x),
                int(needs_w),
                BLOCK_H=_RMSNORM_BLOCK_H,
                num_warps=8,
            )
            grad_x = dx.view(*ctx.orig_shape) if needs_x else None
            grad_w = partial_dw.sum(dim=0).to(weight.dtype) if needs_w else None
            return grad_x, grad_w, None
        x_f = x_2d.float()
        dy_f = dy_2d.float()
        w_f = weight.float()
        x_norm = x_f * rstd.unsqueeze(-1)
        grad_w = (dy_f * x_norm).sum(dim=0).to(weight.dtype) if needs_w else None
        grad_x = None
        if needs_x:
            dy_w = dy_f * w_f
            c = (dy_w * x_norm).mean(dim=-1, keepdim=True)
            grad_x = (rstd.unsqueeze(-1) * (dy_w - x_norm * c)).to(x_2d.dtype).view(*ctx.orig_shape)
        return grad_x, grad_w, None


def compact_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused NemotronHRMSNorm matching fp32 weight multiply with bf16 output."""
    return _CompactRMSNormFunction.apply(x, weight, eps)


def compact_adjoint_moe(
    recv_x: torch.Tensor,
    sorted_weights: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    offs: torch.Tensor,
    *,
    readonly_h: bool = False,
    fp8_saved_r: bool = False,
    fp8_saved_x: bool = False,
    fp8_mode: BlockwiseFP8Mode = "off",
    offs_cpu: torch.Tensor | None = None,
    use_tunable_gemm: bool = False,
    host_offs: torch.Tensor | None = None,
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
        readonly_h,
        fp8_saved_r,
        fp8_saved_x,
        fp8_mode,
        offs_cpu,
        use_tunable_gemm,
        host_offs,
    )


def compact_relu2_mlp(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    fp8_saved_r: bool = False,
    fp8_mode: BlockwiseFP8Mode = "off",
) -> torch.Tensor:
    """Biasless ReLU^2 MLP saving only ``relu(up_proj(x))`` (optionally 1x128 FP8 E4M3)."""
    return _CompactReLU2MLPFunction.apply(x, up_weight, down_weight, fp8_saved_r, fp8_mode)


def tc_router_linear(flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """FP32-output BF16 Tensor-Core router projection."""
    return _TCRouterLinearFunction.apply(flat, weight)


def compact_tc_router_topk(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 Tensor-Core router linear + sigmoid + bias + top-k + renorm with sparse backward."""
    return _CompactTCRouterTopKFunction.apply(flat, weight, bias, top_k, norm_topk_prob, routed_scaling_factor)


def warm_nemotron_moe_kernels(device: torch.device, top_k: int) -> None:
    """Precompile every Nemotron compact-MoE Triton binary for ``(device, top_k)`` before any EP dispatch."""
    if device.type != "cuda":
        return
    key = (device.index if device.index is not None else torch.cuda.current_device(), top_k)
    if key in _warmed_device_topk:
        return
    _warmed_device_topk.add(key)
    n_experts = max(top_k + 2, 8)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        h = torch.zeros((_WARMUP_ROWS, _WARMUP_INTER), device=device, dtype=torch.bfloat16)
        r, _ = relu2_inplace_and_square(h)
        u = torch.zeros_like(r)
        w = torch.zeros((_WARMUP_ROWS,), device=device, dtype=torch.float32)
        _relu2_adjoint_backward(r, u, w, need_dh=True, need_wa=True, need_dw=True)
        relu2_mlp_backward(r, torch.zeros_like(r), need_a=True)
        flat = torch.zeros((_WARMUP_ROWS, _WARMUP_HIDDEN), device=device, dtype=torch.bfloat16)
        rw = torch.zeros((n_experts, _WARMUP_HIDDEN), device=device, dtype=torch.bfloat16)
        tc_bf16_linear_fp32_out(flat, rw)
        dz = torch.zeros((_WARMUP_ROWS, top_k), device=device, dtype=torch.float32)
        idx = torch.zeros((_WARMUP_ROWS, top_k), device=device, dtype=torch.long)
        sparse_router_grad_x(dz, idx, rw)
        norm_w = torch.ones((_WARMUP_HIDDEN,), device=device, dtype=torch.bfloat16, requires_grad=True)
        norm_x = flat.detach().clone().requires_grad_(True)
        torch.autograd.grad(compact_rmsnorm(norm_x, norm_w, 1e-5).sum(), (norm_x, norm_w))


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


def warm_nemotron_moe_fp8_kernels(device: torch.device) -> None:
    """Precompile the 1x128 FP8 saved-activation Triton kernels for ``device`` ahead of any collective."""
    if device.type != "cuda":
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if dev_idx in _warmed_fp8_devices:
        return
    _warmed_fp8_devices.add(dev_idx)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        h = torch.zeros((_WARMUP_ROWS, _FP8_GROUP_SIZE), device=device, dtype=torch.bfloat16)
        r_fp8, r_scale, _ = relu2_square_fp8_r(h)
        u = torch.zeros_like(h)
        w = torch.zeros((_WARMUP_ROWS,), device=device, dtype=torch.float32)
        _relu2_adjoint_backward_fp8_r(r_fp8, r_scale, u, w, need_dh=True, need_wa=True, need_dw=True)
        relu2_mlp_backward_fp8_r(r_fp8, r_scale, torch.zeros_like(h), need_a=True)
        x_fp8, x_scale = quantize_1x128_fp8(h)
        idx = torch.zeros((_WARMUP_ROWS,), device=device, dtype=torch.long)
        dequant_gather_1x128_fp8(x_fp8, x_scale, idx, torch.bfloat16)


def mark_nemotron_moe_warmed(
    device: torch.device,
    *,
    top_k: int | None = None,
    readonly: bool = False,
    fp8: bool = False,
) -> None:
    """Record that offline precompilation has populated the Nemotron compact-MoE Triton cache for ``device``."""
    if device.type != "cuda":
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if top_k is not None:
        _warmed_device_topk.add((dev_idx, int(top_k)))
    if readonly:
        _warmed_readonly_devices.add(dev_idx)
    if fp8:
        _warmed_fp8_devices.add(dev_idx)


def get_nemotron_moe_triton_kernels() -> dict[str, Any]:
    """Return compact-MoE Triton JIT kernels and launch constants for offline precompilation."""
    return {
        "relu2_fwd": _relu2_fwd_kernel,
        "relu2_adjoint_bwd": _relu2_adjoint_bwd_kernel,
        "relu2_mlp_bwd": _relu2_mlp_bwd_kernel,
        "relu2_fwd_fp8_r": _relu2_fwd_fp8_r_kernel,
        "relu2_adjoint_bwd_fp8_r": _relu2_adjoint_bwd_fp8_r_kernel,
        "relu2_mlp_bwd_fp8_r": _relu2_mlp_bwd_fp8_r_kernel,
        "quantize_1x128_fp8": _quantize_1x128_fp8_kernel,
        "dequant_gather_1x128_fp8": _dequant_gather_1x128_fp8_kernel,
        "tc_router_fwd": _tc_router_fwd_kernel,
        "sparse_router_bwd_dx": _sparse_router_bwd_dx_kernel,
        "rmsnorm_fwd": _rmsnorm_fwd_kernel,
        "rmsnorm_bwd": _rmsnorm_bwd_kernel,
        "relu2_block_m": _RELU2_BLOCK_M,
        "relu2_rows": _RELU2_ROWS,
        "adjoint_block_m": _ADJOINT_BLOCK_M,
        "router_block_m": _ROUTER_BLOCK_M,
        "router_block_n": _ROUTER_BLOCK_N,
        "router_block_k": _ROUTER_BLOCK_K,
        "sparse_bwd_block_h": _SPARSE_BWD_BLOCK_H,
        "rmsnorm_block_h": _RMSNORM_BLOCK_H,
        "fp8_group_size": _FP8_GROUP_SIZE,
    }
