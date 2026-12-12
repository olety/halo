"""Fused Triton wire-padding, padded gather-reduce, and chunk-combine epilogue kernels for overlapped Nemotron-H EP."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from halo.env import nemotron_cold_step1_opt_enabled
from halo.kernels.moe_permute import padded_gather_reduce

_BLOCK_H = 1024
_PAD_ROWS = 4
_EPILOGUE_ROWS = 4
_UNSORT_ROWS = 128
_WARMUP_ROWS = 16
_WARMUP_HIDDEN = 64

# (device_index, dtype, top_k, padded_hidden) tuples whose Triton binaries are already compiled in this process.
_warmed_wire_keys: set[tuple[int, torch.dtype, int, int]] = set()


@triton.jit(do_not_specialize=["n_rows", "hidden", "padded_hidden", "stride_x"])
def _pad_wire_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    hidden,
    padded_hidden,
    stride_x,
    BLOCK_H: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    out_col_mask = cols < padded_hidden
    in_col_mask = cols < hidden
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_ok = row < n_rows
        vals = tl.load(x_ptr + row * stride_x + cols, mask=row_ok & in_col_mask, other=0.0)
        tl.store(out_ptr + row * padded_hidden + cols, vals, mask=row_ok & out_col_mask)


@triton.jit(do_not_specialize=["n_src", "hidden", "padded_hidden"])
def _gather_reduce_padded_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    padded_hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    out_col_mask = cols < padded_hidden
    src_col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=src_col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * padded_hidden + cols, acc, mask=out_col_mask)


@triton.jit(do_not_specialize=["n_a", "n_total", "hidden", "stride_a", "stride_b", "stride_s", "stride_r"])
def _chunk_epilogue_add_kernel(
    a_ptr,
    b_ptr,
    shared_ptr,
    res_ptr,
    out_ptr,
    n_a,
    n_total,
    hidden,
    stride_a,
    stride_b,
    stride_s,
    stride_r,
    HAS_B: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    HAS_RES: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_ok = row < n_total
        mask = row_ok & col_mask
        if HAS_B:
            is_a = row < n_a
            val_a = tl.load(a_ptr + row * stride_a + cols, mask=mask & is_a, other=0.0).to(tl.float32)
            val_b = tl.load(b_ptr + (row - n_a) * stride_b + cols, mask=mask & (~is_a), other=0.0).to(tl.float32)
            acc = tl.where(is_a, val_a, val_b)
        else:
            acc = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_SHARED:
            acc += tl.load(shared_ptr + row * stride_s + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_RES:
            acc += tl.load(res_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * hidden + cols, acc, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_valid", "num_local_experts"])
def _unsort_weight_grad_kernel(
    dw_ptr,
    sorted_experts_ptr,
    inv_map_ptr,
    recv_idx_ptr,
    out_ptr,
    n_rows,
    n_valid,
    num_local_experts,
    TOP_K: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_ok = rows < n_rows
    base = rows * TOP_K
    used_mask = tl.zeros((ROWS,), dtype=tl.int32)
    for k in tl.static_range(TOP_K):
        target_e = tl.load(recv_idx_ptr + base + k, mask=row_ok, other=-1).to(tl.int64)
        target_ok = row_ok & (target_e >= 0) & (target_e < num_local_experts)
        val = tl.zeros((ROWS,), dtype=tl.float32)
        matched = tl.zeros((ROWS,), dtype=tl.int32)
        for j in tl.static_range(TOP_K):
            bit = 1 << j
            pos = tl.load(inv_map_ptr + base + j, mask=row_ok, other=n_valid).to(tl.int64)
            pos_ok = target_ok & (pos >= 0) & (pos < n_valid)
            cand_e = tl.load(sorted_experts_ptr + pos, mask=pos_ok, other=-1).to(tl.int64)
            hit = pos_ok & (matched == 0) & ((used_mask & bit) == 0) & (cand_e == target_e)
            cand_dw = tl.load(dw_ptr + pos, mask=hit, other=0.0).to(tl.float32)
            val = tl.where(hit, cand_dw, val)
            used_mask = tl.where(hit, used_mask | bit, used_mask)
            matched = tl.where(hit, 1, matched)
        tl.store(out_ptr + base + k, val, mask=row_ok)


@triton.jit(do_not_specialize=["n_rows", "n_valid", "num_local_experts"])
def _unsort_weight_grad_dyn_kernel(
    dw_ptr,
    sorted_experts_ptr,
    inv_map_ptr,
    recv_idx_ptr,
    out_ptr,
    n_rows,
    n_valid,
    num_local_experts,
    TOP_K: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_ok = rows < n_rows
    base = rows * TOP_K
    used_mask = tl.zeros((ROWS,), dtype=tl.int32)
    for k in range(TOP_K):
        target_e = tl.load(recv_idx_ptr + base + k, mask=row_ok, other=-1).to(tl.int64)
        target_ok = row_ok & (target_e >= 0) & (target_e < num_local_experts)
        val = tl.zeros((ROWS,), dtype=tl.float32)
        matched = tl.zeros((ROWS,), dtype=tl.int32)
        for j in range(TOP_K):
            bit = 1 << j
            pos = tl.load(inv_map_ptr + base + j, mask=row_ok, other=n_valid).to(tl.int64)
            pos_ok = target_ok & (pos >= 0) & (pos < n_valid)
            cand_e = tl.load(sorted_experts_ptr + pos, mask=pos_ok, other=-1).to(tl.int64)
            hit = pos_ok & (matched == 0) & ((used_mask & bit) == 0) & (cand_e == target_e)
            cand_dw = tl.load(dw_ptr + pos, mask=hit, other=0.0).to(tl.float32)
            val = tl.where(hit, cand_dw, val)
            used_mask = tl.where(hit, used_mask | bit, used_mask)
            matched = tl.where(hit, 1, matched)
        tl.store(out_ptr + base + k, val, mask=row_ok)


def pad_wire_bf16(x: torch.Tensor, padded_hidden: int) -> torch.Tensor:
    """Zero-pad ``x [N, H]`` to ``[N, padded_hidden]`` in one coalesced Triton launch (no-op when already wide)."""
    n_rows, hidden = x.shape
    if padded_hidden <= hidden:
        return x.contiguous()
    if n_rows == 0:
        return torch.empty((0, padded_hidden), device=x.device, dtype=x.dtype)
    if x.stride(-1) != 1:
        x = x.contiguous()
    out = torch.empty((n_rows, padded_hidden), device=x.device, dtype=x.dtype)
    if x.is_cuda:
        grid = (triton.cdiv(n_rows, _PAD_ROWS), triton.cdiv(padded_hidden, _BLOCK_H))
        _pad_wire_kernel[grid](
            x,
            out,
            n_rows,
            hidden,
            padded_hidden,
            x.stride(0),
            BLOCK_H=_BLOCK_H,
            ROWS=_PAD_ROWS,
            num_warps=8,
        )
        return out
    out[:, :hidden].copy_(x)
    out[:, hidden:].zero_()
    return out


def gather_reduce_rows_padded(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None,
    padded_hidden: int,
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows through ``inv_map`` and zero-pad directly to ``padded_hidden``."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    wire_hidden = max(hidden, padded_hidden)
    out = torch.empty((n_out, wire_hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    if src.is_cuda:
        src_c = src.contiguous()
        w_c = weight.contiguous() if weight is not None else src_c
        inv_c = inv_map.contiguous()
        grid = (n_out, triton.cdiv(wire_hidden, _BLOCK_H))
        _gather_reduce_padded_kernel[grid](
            src_c,
            w_c,
            inv_c,
            out,
            src_c.shape[0],
            hidden,
            wire_hidden,
            TOP_K=top_k,
            HAS_WEIGHT=weight is not None,
            BLOCK_H=_BLOCK_H,
        )
        return out
    reduced = padded_gather_reduce(src, inv_map, weight)
    if wire_hidden == hidden:
        return reduced
    out[:, :hidden].copy_(reduced)
    out[:, hidden:].zero_()
    return out


def chunk_epilogue_add(
    part_a: torch.Tensor,
    part_b: torch.Tensor | None,
    shared: torch.Tensor | None,
    residual: torch.Tensor | None,
    hidden: int,
) -> torch.Tensor:
    """Stitch ``part_a[:H]`` (and optional ``part_b[:H]``) with optional ``shared`` and ``residual`` in one pass."""
    n_a = part_a.shape[0]
    n_b = part_b.shape[0] if part_b is not None else 0
    n_total = n_a + n_b
    dtype = part_a.dtype
    out = torch.empty((n_total, hidden), device=part_a.device, dtype=dtype)
    if n_total == 0:
        return out
    if part_a.is_cuda:
        a = part_a if part_a.stride(-1) == 1 else part_a.contiguous()
        b = part_b if (part_b is None or part_b.stride(-1) == 1) else part_b.contiguous()
        sh = shared
        if sh is not None:
            sh = sh.reshape(n_total, hidden)
            if sh.stride(-1) != 1:
                sh = sh.contiguous()
        res = residual
        if res is not None:
            res = res.reshape(n_total, hidden)
            if res.stride(-1) != 1:
                res = res.contiguous()
        grid = (triton.cdiv(n_total, _EPILOGUE_ROWS), triton.cdiv(hidden, _BLOCK_H))
        _chunk_epilogue_add_kernel[grid](
            a,
            b if b is not None else a,
            sh if sh is not None else a,
            res if res is not None else a,
            out,
            n_a,
            n_total,
            hidden,
            a.stride(0),
            b.stride(0) if b is not None else a.stride(0),
            sh.stride(0) if sh is not None else a.stride(0),
            res.stride(0) if res is not None else a.stride(0),
            HAS_B=b is not None,
            HAS_SHARED=sh is not None,
            HAS_RES=res is not None,
            BLOCK_H=_BLOCK_H,
            ROWS=_EPILOGUE_ROWS,
            num_warps=8,
        )
        return out

    routed = part_a[:, :hidden] if part_b is None else torch.cat([part_a[:, :hidden], part_b[:, :hidden]], dim=0)
    acc = routed.float()
    if shared is not None:
        acc = acc + shared.reshape(n_total, hidden).float()
    if residual is not None:
        acc = acc + residual.reshape(n_total, hidden).float()
    return acc.to(dtype)


def unsort_weight_grad(
    dw: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    inv_map: torch.Tensor,
    recv_topk_idx: torch.Tensor,
    num_local_experts: int,
) -> torch.Tensor:
    """Scatter per-sorted-slot weight grads ``dw [n_valid]`` back into ``[n_rows, top_k]`` fp32 without autograd."""
    n_rows, top_k = recv_topk_idx.shape
    n_valid = dw.shape[0]
    out = torch.zeros((n_rows, top_k), device=dw.device, dtype=torch.float32)
    if n_rows == 0 or n_valid == 0:
        return out
    if dw.is_cuda and top_k <= 30:
        dw_c = dw.contiguous().to(torch.float32)
        se_c = sorted_expert_ids.contiguous()
        inv_c = inv_map.contiguous()
        idx_c = recv_topk_idx.contiguous()
        grid = (triton.cdiv(n_rows, _UNSORT_ROWS),)
        unsort_kernel = (
            _unsort_weight_grad_dyn_kernel if nemotron_cold_step1_opt_enabled() else _unsort_weight_grad_kernel
        )
        unsort_kernel[grid](
            dw_c,
            se_c,
            inv_c,
            idx_c,
            out,
            n_rows,
            n_valid,
            num_local_experts,
            TOP_K=top_k,
            ROWS=_UNSORT_ROWS,
            num_warps=4,
        )
        return out
    dw_f = dw.float()
    for r in range(n_rows):
        used = [False] * top_k
        for k in range(top_k):
            e = int(recv_topk_idx[r, k].item())
            if 0 <= e < num_local_experts:
                for j in range(top_k):
                    if used[j]:
                        continue
                    pos = int(inv_map[r, j].item())
                    if 0 <= pos < n_valid and int(sorted_expert_ids[pos].item()) == e:
                        out[r, k] = dw_f[pos]
                        used[j] = True
                        break
    return out


def warm_nemotron_ep_wire_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    top_k: int,
    padded_hidden: int,
) -> None:
    """Precompile every EP wire-padding, padded gather-reduce, and chunk-epilogue Triton binary on ``device``."""
    if device.type != "cuda":
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, dtype, int(top_k), int(padded_hidden))
    if key in _warmed_wire_keys:
        return
    _warmed_wire_keys.add(key)
    h = _WARMUP_HIDDEN
    pad_h = max(h + 16, min(padded_hidden, h + 128))
    x = torch.zeros((_WARMUP_ROWS, h), device=device, dtype=dtype)
    pad_wire_bf16(x, pad_h)
    src = torch.zeros((_WARMUP_ROWS * top_k, h), device=device, dtype=dtype)
    inv_map = torch.zeros((_WARMUP_ROWS, top_k), device=device, dtype=torch.long)
    w = torch.ones((_WARMUP_ROWS * top_k,), device=device, dtype=dtype)
    gather_reduce_rows_padded(src, inv_map, w, pad_h)
    gather_reduce_rows_padded(src, inv_map, None, pad_h)
    a = torch.zeros((_WARMUP_ROWS // 2, pad_h), device=device, dtype=dtype)
    b = torch.zeros((_WARMUP_ROWS - _WARMUP_ROWS // 2, pad_h), device=device, dtype=dtype)
    full = torch.zeros((_WARMUP_ROWS, pad_h), device=device, dtype=dtype)
    sh = torch.zeros((_WARMUP_ROWS, h), device=device, dtype=dtype)
    for part_a, part_b in ((full, None), (a, b)):
        chunk_epilogue_add(part_a, part_b, None, None, h)
        chunk_epilogue_add(part_a, part_b, sh, None, h)
        chunk_epilogue_add(part_a, part_b, None, sh, h)
        chunk_epilogue_add(part_a, part_b, sh, sh, h)
    dw = torch.zeros((_WARMUP_ROWS * top_k,), device=device, dtype=torch.float32)
    se = torch.zeros((_WARMUP_ROWS * top_k,), device=device, dtype=torch.long)
    ridx = torch.zeros((_WARMUP_ROWS, top_k), device=device, dtype=torch.long)
    unsort_weight_grad(dw, se, inv_map, ridx, 1)


def mark_nemotron_ep_wire_warmed(device: torch.device, dtype: torch.dtype, *, top_k: int, padded_hidden: int) -> None:
    """Record that offline precompilation has populated the EP wire Triton cache for ``(device, dtype, top_k)``."""
    if device.type != "cuda":
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    _warmed_wire_keys.add((dev_idx, dtype, int(top_k), int(padded_hidden)))


def get_nemotron_ep_wire_triton_kernels() -> dict[str, Any]:
    """Return EP wire-padding, gather-reduce, epilogue, and unsort Triton JIT kernels for offline precompilation."""
    return {
        "pad_wire": _pad_wire_kernel,
        "gather_reduce_padded": _gather_reduce_padded_kernel,
        "chunk_epilogue_add": _chunk_epilogue_add_kernel,
        "unsort_weight_grad": (
            _unsort_weight_grad_dyn_kernel if nemotron_cold_step1_opt_enabled() else _unsort_weight_grad_kernel
        ),
        "block_h": _BLOCK_H,
        "pad_rows": _PAD_ROWS,
        "epilogue_rows": _EPILOGUE_ROWS,
        "unsort_rows": _UNSORT_ROWS,
    }
