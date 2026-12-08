"""Fused EP1 frozen-expert adjoint MoE for Inkling 2's softcapped SwiGLU experts: skips saving mat_a on frozen
projections, fuses bf16 unpermute and weighted reduction in fp32 registers, and computes exact router-weight gradients
via the linear adjoint <g @ W2^T, act> in one Triton backward pass without saving down_proj's output."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

logger = logging.getLogger(__name__)

# Opt-in switch (off by default = exact base behavior).
_FROZEN_MOE_ENABLED = env_flag("HALO_INKLING2_FROZEN_MOE", False)

_BLOCK_SLOTS = 1024
_LANE_BITS = (_BLOCK_SLOTS - 1).bit_length()
_SCAN_TILE = 2048
# 256 divides Inkling-2-Mini (H=2304) and Inkling-2-Small (H=4608) with zero tail lanes.
_GATHER_BLOCK_H = 256
_GATHER_ROWS = 4
_REDUCE_BLOCK_H = 256
# 256 gives 2x wider vectorized loads on Inkling-2-Mini (I=1152, 5 tiles) and exact fit on Small (I=2304, 9 tiles).
_SWIGLU_FWD_BLOCK_N = 256
_SWIGLU_FWD_ROWS = 8
_SWIGLU_BWD_BLOCK_N = 256
_STRIDE_ALIGNMENT_BYTES = 16
_MAX_INT32_SLOTS = 2**31 - 1
_WARMUP_TOKENS = 16
# Reserve 12% of VRAM (floor 2 GiB), 3x gate_up backward workspace, plus 4 MiB/token for Inkling 2's eager
# 201k-vocab softcapped CE head (agent-docs/models/inkling2.md) so caching never OOMs at max-batch points.
_RECOMPUTE_CACHE_MIN_FREE_FRAC = 0.12
_RECOMPUTE_CACHE_MIN_FREE_BYTES = 2 * 2**30
_RECOMPUTE_CACHE_HEAD_BYTES_PER_TOKEN = 4 * 2**20

_cuda_grouped_mm_support: dict[int, bool] = {}
_device_total_mem_bytes: dict[int, int] = {}
_warmed_signatures: set[tuple[int, int, int, int, int, torch.dtype]] = set()


def inkling2_frozen_moe_enabled() -> bool:
    """Whether ``HALO_INKLING2_FROZEN_MOE`` is enabled for this process."""
    return _FROZEN_MOE_ENABLED


def supports_cuda_grouped_mm(device: torch.device) -> bool:
    """Whether ``F.grouped_mm`` executes bf16 grouped GEMMs on ``device``, probed once per CUDA device."""
    if device.type != "cuda" or not hasattr(F, "grouped_mm"):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _cuda_grouped_mm_support.get(idx)
    if cached is not None:
        return cached
    try:
        with torch.no_grad():
            a = torch.zeros((8, 16), device=device, dtype=torch.bfloat16)
            b = torch.zeros((1, 16, 16), device=device, dtype=torch.bfloat16)
            offs = torch.tensor([8], device=device, dtype=torch.int32)
            F.grouped_mm(a, b, offs=offs)
        supported = True
    except Exception:
        supported = False
    _cuda_grouped_mm_support[idx] = supported
    return supported


def _can_run_grouped_mm_shapes(
    tokens: torch.Tensor,
    top_k: int,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    weights_transposed: bool,
) -> bool:
    if tokens.ndim != 2 or top_k < 1 or top_k > _BLOCK_SLOTS:
        return False
    if tokens.shape[0] * top_k > _MAX_INT32_SLOTS:
        return False
    if gate_up_proj.ndim != 3 or down_proj.ndim != 3:
        return False
    hidden = tokens.shape[1]
    intermediate = down_proj.shape[1] if weights_transposed else down_proj.shape[2]
    elem_bytes = tokens.element_size()
    if (hidden * elem_bytes) % _STRIDE_ALIGNMENT_BYTES != 0:
        return False
    if (intermediate * elem_bytes) % _STRIDE_ALIGNMENT_BYTES != 0:
        return False
    if not (gate_up_proj.is_contiguous() and down_proj.is_contiguous()):
        return False
    return supports_cuda_grouped_mm(tokens.device)


def can_use_frozen_moe_ep_layer(
    layer,
    tokens: torch.Tensor,
    experts: torch.Tensor,
    output_dtype: torch.dtype,
    recv_counts: tuple[int, ...] | None,
) -> bool:
    """Whether an ``EPInkling2*MoELayer`` call can run on the fused EP1 frozen-expert adjoint kernel."""
    if not tokens.is_cuda or output_dtype != torch.bfloat16 or tokens.dtype != torch.bfloat16:
        return False
    if layer.ep_size != 1 or layer.expert_tp_size != 1 or recv_counts is not None:
        return False
    if not layer.ep_config.use_grouped_gemm:
        return False
    if layer._lowp is not None or layer.has_frozen_banks:
        return False
    if layer._expert_lora_attrs and layer._expert_adapters_enabled:
        return False
    if not (hasattr(layer, "gate_up_proj") and hasattr(layer, "down_proj")):
        return False
    act_fn = getattr(layer, "act_fn", None)
    if not (hasattr(act_fn, "gate_softcap") and hasattr(act_fn, "up_softcap")):
        return False
    w1, w2 = layer.gate_up_proj, layer.down_proj
    if w1.requires_grad or w2.requires_grad:
        return False
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return False
    if type(w1.data) is not torch.Tensor or type(w2.data) is not torch.Tensor:
        return False
    return _can_run_grouped_mm_shapes(tokens, experts.shape[1], w1, w2, weights_transposed=True)


def can_use_frozen_moe_hf_experts(
    module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
) -> bool:
    """Whether an unwrapped HF ``Inkling2*Experts`` call can run on the fused EP1 frozen-expert adjoint kernel."""
    if not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16:
        return False
    if getattr(module, "_is_expert_parallel", False):
        return False
    if getattr(module, "has_bias", False) or getattr(module, "has_post_expert_norm", False):
        return False
    if not getattr(module, "has_gate", True) or not getattr(module, "is_concatenated", True):
        return False
    act_fn = getattr(module, "act_fn", None)
    if not (hasattr(act_fn, "gate_softcap") and hasattr(act_fn, "up_softcap")):
        return False
    w1, w2 = module.gate_up_proj, module.down_proj
    if w1.requires_grad or w2.requires_grad:
        return False
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return False
    if type(w1.data) is not torch.Tensor or type(w2.data) is not torch.Tensor:
        return False
    weights_transposed = bool(getattr(module, "is_transposed", False))
    return _can_run_grouped_mm_shapes(
        hidden_states, top_k_index.shape[1], w1, w2, weights_transposed=weights_transposed
    )


@triton.jit
def _block_slots(experts_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr):
    lane = tl.arange(0, ROWS * K_PAD)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
    k = lane % K_PAD
    exists = (row < n_rows) & (k < TOP_K)
    slot = row * TOP_K + k
    expert = tl.load(experts_ptr + slot, mask=exists, other=-1)
    local = exists & (expert >= 0) & (expert < n_local)
    return lane, slot, exists, expert, local


@triton.jit(do_not_specialize=["n_rows"])
def _route_histogram_kernel(
    experts_ptr,
    hist_ptr,
    n_rows,
    n_local,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
):
    _, _, _, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    counts = tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)
    tl.store(hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD), counts)


@triton.jit(do_not_specialize=["n_blocks"])
def _route_scan_kernel(
    hist_ptr,
    offs_ptr,
    shift_ptr,
    n_blocks,
    n_local,
    E_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None].to(tl.int64) * E_PAD + e[None, :]
        h = tl.load(hist_ptr + tile, mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    end = tl.cumsum(totals, axis=0)
    tl.store(offs_ptr + e, end, mask=e < n_local)
    running = end - totals
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None].to(tl.int64) * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)


@triton.jit(do_not_specialize=["n_rows", "n_valid"])
def _route_place_kernel(
    experts_ptr,
    weights_ptr,
    shift_ptr,
    sorted_weight_ptr,
    sorted_slot_ptr,
    inv_map_ptr,
    n_rows,
    n_local,
    n_valid,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
):
    lane, slot, exists, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    pid = tl.program_id(0).to(tl.int64)
    key = tl.where(local, expert, n_local).to(tl.int64)
    packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
    s_key = packed >> LANE_BITS
    s_lane = packed - (s_key << LANE_BITS)
    s_local = s_key < n_local
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
    s_dest = tl.where(s_local, shift + lane, n_valid)
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot = s_row * TOP_K + s_lane % K_PAD
    tl.store(
        sorted_weight_ptr + s_dest,
        tl.load(weights_ptr + s_slot, mask=s_local, other=0.0).to(tl.float32),
        mask=s_local,
    )
    tl.store(sorted_slot_ptr + s_dest, s_slot.to(tl.int32), mask=s_local)
    # Invert back to original slot order: inv_map[row, k] is the sorted row j where slot (row, k) landed.
    inv_packed = tl.sort((s_lane << 32) | s_dest)
    dest = inv_packed - (lane.to(tl.int64) << 32)
    tl.store(inv_map_ptr + slot, dest.to(tl.int32), mask=exists)


def _can_cache_recompute_state(gate_up: torch.Tensor, n_tokens: int) -> bool:
    """Whether keeping ``gate_up`` across a reentrant checkpoint's forward->recompute boundary fits HBM headroom."""
    device = gate_up.device
    if device.type != "cuda":
        return True
    idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _device_total_mem_bytes.get(idx)
    if total is None:
        total = int(torch.cuda.get_device_properties(idx).total_memory)
        _device_total_mem_bytes[idx] = total
    state_bytes = gate_up.numel() * gate_up.element_size()
    head_reserve = n_tokens * _RECOMPUTE_CACHE_HEAD_BYTES_PER_TOKEN
    base_reserve = max(int(total * _RECOMPUTE_CACHE_MIN_FREE_FRAC), _RECOMPUTE_CACHE_MIN_FREE_BYTES)
    return torch.cuda.memory_allocated(idx) + base_reserve + head_reserve + 3 * state_bytes <= total


@triton.jit(do_not_specialize=["n_rows", "stride_src_row"])
def _gather_rows_kernel(
    src_ptr,
    sorted_slot_ptr,
    out_ptr,
    n_rows,
    hidden,
    stride_src_row,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    for r in tl.static_range(ROWS):
        row = row0 + r
        valid = row < n_rows
        tok = (tl.load(sorted_slot_ptr + row, mask=valid, other=0) // TOP_K).to(tl.int64)
        mask = col_mask & valid
        vals = tl.load(src_ptr + tok * stride_src_row + cols, mask=mask)
        tl.store(out_ptr + row * hidden + cols, vals, mask=mask)


@triton.jit
def _tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit(do_not_specialize=["n_rows", "stride_gu"])
def _softcapped_swiglu_fwd_kernel(
    gate_up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gu,
    g_cap,
    u_cap,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        base = row * stride_gu
        g = tl.load(gate_up_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gate_up_ptr + base + width + cols, mask=mask, other=0.0).to(tl.float32)
        act = (_tanh(g / g_cap) * g_cap) * tl.sigmoid(g) * (_tanh(u / u_cap) * u_cap)
        tl.store(out_ptr + row * width + cols, act, mask=mask)


@triton.jit(do_not_specialize=["n_src"])
def _unpermute_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


@triton.jit(do_not_specialize=["n_rows", "stride_gu"])
def _adjoint_softcapped_swiglu_bwd_kernel(
    gate_up_ptr,
    u_ptr,
    weights_ptr,
    sorted_slot_ptr,
    dgate_up_ptr,
    grad_weights_ptr,
    n_rows,
    width,
    stride_gu,
    g_cap,
    u_cap,
    COMPUTE_XGRAD: tl.constexpr,
    COMPUTE_WGRAD: tl.constexpr,
    ROUND_ACT_BF16: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program per sorted row j: computes exact grad_w[slot(j)] = <u_j, act_j> and dgate_up[j] in one pass.
    row = tl.program_id(0).to(tl.int64)
    w = tl.load(weights_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_N,), dtype=tl.float32)
    gu_base = row * stride_gu
    u_base = row * width
    dgu_base = row * (2 * width)
    for start in range(0, width, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < width
        g = tl.load(gate_up_ptr + gu_base + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + gu_base + width + cols, mask=mask, other=0.0).to(tl.float32)
        u_val = tl.load(u_ptr + u_base + cols, mask=mask, other=0.0).to(tl.float32)
        tg = _tanh(g / g_cap)
        tu = _tanh(up / u_cap)
        g_cap_val = tg * g_cap
        u_cap_val = tu * u_cap
        sig = tl.sigmoid(g)
        gs = g_cap_val * sig
        if COMPUTE_WGRAD:
            act = gs * u_cap_val
            if ROUND_ACT_BF16:
                act = act.to(tl.bfloat16).to(tl.float32)
            dot += tl.where(mask, u_val * act, 0.0)
        if COMPUTE_XGRAD:
            dout = u_val * w
            dgate = dout * u_cap_val * (sig * ((1.0 - tg * tg) + g_cap_val * (1.0 - sig)))
            dup = dout * gs * (1.0 - tu * tu)
            tl.store(dgate_up_ptr + dgu_base + cols, dgate, mask=mask)
            tl.store(dgate_up_ptr + dgu_base + width + cols, dup, mask=mask)
    if COMPUTE_WGRAD:
        slot = tl.load(sorted_slot_ptr + row).to(tl.int64)
        tl.store(grad_weights_ptr + slot, tl.sum(dot, axis=0))


def _route_sort_ep1(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, top_k = experts.shape
    device = experts.device
    k_pad = triton.next_power_of_2(top_k)
    rows = _BLOCK_SLOTS // k_pad
    e_pad = triton.next_power_of_2(max(2, num_experts))
    n_blocks = triton.cdiv(n_rows, rows)
    n_valid = n_rows * top_k

    experts_c = experts.contiguous()
    weights_c = weights.contiguous()
    hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
    shift = torch.empty_like(hist)
    offs = torch.empty(num_experts, dtype=torch.int32, device=device)
    sorted_weights = torch.empty(n_valid, dtype=torch.float32, device=device)
    sorted_slot = torch.empty(n_valid, dtype=torch.int32, device=device)
    inv_map = torch.empty((n_rows, top_k), dtype=torch.int32, device=device)

    block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
    _route_histogram_kernel[(n_blocks,)](experts_c, hist, n_rows, num_experts, **block)
    _route_scan_kernel[(1,)](hist, offs, shift, n_blocks, num_experts, E_PAD=e_pad, CHUNK=max(1, _SCAN_TILE // e_pad))
    _route_place_kernel[(n_blocks,)](
        experts_c,
        weights_c,
        shift,
        sorted_weights,
        sorted_slot,
        inv_map,
        n_rows,
        num_experts,
        n_valid,
        LANE_BITS=_LANE_BITS,
        **block,
    )
    return offs, sorted_weights, sorted_slot, inv_map


def _gather_rows(src: torch.Tensor, sorted_slot: torch.Tensor, top_k: int) -> torch.Tensor:
    n_rows = sorted_slot.shape[0]
    hidden = src.shape[1]
    out = torch.empty((n_rows, hidden), device=src.device, dtype=src.dtype)
    if n_rows == 0:
        return out
    grid = (triton.cdiv(n_rows, _GATHER_ROWS), triton.cdiv(hidden, _GATHER_BLOCK_H))
    _gather_rows_kernel[grid](
        src,
        sorted_slot,
        out,
        n_rows,
        hidden,
        src.stride(0),
        TOP_K=top_k,
        BLOCK_H=_GATHER_BLOCK_H,
        ROWS=_GATHER_ROWS,
    )
    return out


def _softcapped_swiglu_fwd(gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    n_rows = gate_up.shape[0]
    width = gate_up.shape[1] // 2
    out = torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
    if n_rows == 0:
        return out
    grid = (triton.cdiv(n_rows, _SWIGLU_FWD_ROWS), triton.cdiv(width, _SWIGLU_FWD_BLOCK_N))
    _softcapped_swiglu_fwd_kernel[grid](
        gate_up,
        out,
        n_rows,
        width,
        gate_up.stride(0),
        float(gate_softcap),
        float(up_softcap),
        BLOCK_N=_SWIGLU_FWD_BLOCK_N,
        ROWS=_SWIGLU_FWD_ROWS,
    )
    return out


def _unpermute_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    n_out, top_k = inv_map.shape
    hidden = src.shape[1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    grid = (n_out, triton.cdiv(hidden, _REDUCE_BLOCK_H))
    _unpermute_reduce_kernel[grid](
        src,
        weight if weight is not None else src,
        inv_map,
        out,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        BLOCK_H=_REDUCE_BLOCK_H,
    )
    return out


def _adjoint_softcapped_swiglu_bwd(
    gate_up: torch.Tensor,
    u: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_slot: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
    *,
    compute_xgrad: bool,
    compute_wgrad: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows = gate_up.shape[0]
    width = gate_up.shape[1] // 2
    dgate_up = torch.empty((n_rows, 2 * width), device=gate_up.device, dtype=gate_up.dtype) if compute_xgrad else None
    grad_weights = torch.empty(n_rows, device=gate_up.device, dtype=torch.float32) if compute_wgrad else None
    if n_rows == 0:
        return dgate_up, grad_weights
    _adjoint_softcapped_swiglu_bwd_kernel[(n_rows,)](
        gate_up,
        u,
        sorted_weights,
        sorted_slot,
        dgate_up if compute_xgrad else gate_up,
        grad_weights if compute_wgrad else sorted_weights,
        n_rows,
        width,
        gate_up.stride(0),
        float(gate_softcap),
        float(up_softcap),
        COMPUTE_XGRAD=compute_xgrad,
        COMPUTE_WGRAD=compute_wgrad,
        ROUND_ACT_BF16=gate_up.dtype == torch.bfloat16,
        BLOCK_N=_SWIGLU_BWD_BLOCK_N,
    )
    return dgate_up, grad_weights


def _fused_frozen_moe_nograd(
    tokens: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    gate_softcap: float,
    up_softcap: float,
    weights_transposed: bool,
    cache_slot: dict | None = None,
) -> torch.Tensor:
    """No-grad forward (also Pass 1 of reentrant GC): caches ``gate_up`` in ``cache_slot`` when HBM headroom permits,
    otherwise frees it immediately before ``down_proj``."""
    if tokens.shape[0] == 0:
        return torch.empty_like(tokens)
    w1 = gate_up_proj if weights_transposed else gate_up_proj.transpose(-2, -1)
    w2 = down_proj if weights_transposed else down_proj.transpose(-2, -1)
    tokens_c = tokens if tokens.stride(-1) == 1 else tokens.contiguous()
    offs, sorted_weights, sorted_slot, inv_map = _route_sort_ep1(topk_indices, topk_weights, gate_up_proj.shape[0])
    sorted_tokens = _gather_rows(tokens_c, sorted_slot, topk_indices.shape[1])
    gate_up = F.grouped_mm(sorted_tokens, w1, offs=offs)
    del sorted_tokens
    act = _softcapped_swiglu_fwd(gate_up, gate_softcap, up_softcap)
    if cache_slot is not None and _can_cache_recompute_state(gate_up, tokens.shape[0]):
        cache_slot["state"] = (gate_up, sorted_weights, sorted_slot, inv_map, offs)
    else:
        del gate_up, sorted_slot
    down_out = F.grouped_mm(act, w2, offs=offs)
    del act
    return _unpermute_reduce(down_out, inv_map, sorted_weights)


class _FusedFrozenAdjointMoE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        gate_softcap: float,
        up_softcap: float,
        weights_transposed: bool,
        skip_output: bool,
        cached_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        n_tokens, hidden = tokens.shape
        top_k = topk_indices.shape[1]
        if n_tokens == 0:
            ctx.empty = True
            ctx.topk_weights_shape = topk_weights.shape
            ctx.topk_weights_dtype = topk_weights.dtype
            return torch.empty_like(tokens)

        ctx.empty = False
        if cached_state is not None:
            gate_up, sorted_weights, sorted_slot, inv_map, offs = cached_state
        else:
            w1 = gate_up_proj if weights_transposed else gate_up_proj.transpose(-2, -1)
            tokens_c = tokens if tokens.stride(-1) == 1 else tokens.contiguous()
            offs, sorted_weights, sorted_slot, inv_map = _route_sort_ep1(
                topk_indices, topk_weights, gate_up_proj.shape[0]
            )
            sorted_tokens = _gather_rows(tokens_c, sorted_slot, top_k)
            gate_up = F.grouped_mm(sorted_tokens, w1, offs=offs)
            del sorted_tokens

        if skip_output:
            # In a checkpoint recompute whose post-MLP tail is frozen & affine, no backward op reads the numerical
            # value of out; finite zeros attach the exact grad_fn while skipping SwiGLU fwd, down_proj, and unpermute.
            out = torch.zeros_like(tokens)
        else:
            w2 = down_proj if weights_transposed else down_proj.transpose(-2, -1)
            act = _softcapped_swiglu_fwd(gate_up, gate_softcap, up_softcap)
            down_out = F.grouped_mm(act, w2, offs=offs)
            del act
            out = _unpermute_reduce(down_out, inv_map, sorted_weights)
            del down_out

        # Only gate_up (bf16) and routing metadata stay live for backward; sorted_tokens, act, and down_out are freed.
        ctx.save_for_backward(gate_up, sorted_weights, sorted_slot, inv_map, offs, gate_up_proj, down_proj)
        ctx.top_k = top_k
        ctx.hidden = hidden
        ctx.gate_softcap = gate_softcap
        ctx.up_softcap = up_softcap
        ctx.weights_transposed = weights_transposed
        ctx.topk_weights_shape = topk_weights.shape
        ctx.topk_weights_dtype = topk_weights.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        needs_x = ctx.needs_input_grad[0]
        needs_w = ctx.needs_input_grad[2]
        if ctx.empty:
            grad_x = torch.empty_like(grad_out) if needs_x else None
            grad_w = (
                torch.empty(ctx.topk_weights_shape, device=grad_out.device, dtype=ctx.topk_weights_dtype)
                if needs_w
                else None
            )
            return grad_x, None, grad_w, None, None, None, None, None, None, None
        if not (needs_x or needs_w):
            return None, None, None, None, None, None, None, None, None, None

        gate_up, sorted_weights, sorted_slot, inv_map, offs, gate_up_proj, down_proj = ctx.saved_tensors
        w1_t = gate_up_proj.transpose(-2, -1) if ctx.weights_transposed else gate_up_proj
        w2_t = down_proj.transpose(-2, -1) if ctx.weights_transposed else down_proj

        grad_out_2d = grad_out.reshape(-1, ctx.hidden)
        if grad_out_2d.stride(-1) != 1:
            grad_out_2d = grad_out_2d.contiguous()
        if grad_out_2d.dtype != gate_up.dtype:
            grad_out_2d = grad_out_2d.to(gate_up.dtype)
        g_sorted = _gather_rows(grad_out_2d, sorted_slot, ctx.top_k)

        u = F.grouped_mm(g_sorted, w2_t, offs=offs)
        del g_sorted

        dgate_up, grad_topk_weights = _adjoint_softcapped_swiglu_bwd(
            gate_up,
            u,
            sorted_weights,
            sorted_slot,
            ctx.gate_softcap,
            ctx.up_softcap,
            compute_xgrad=needs_x,
            compute_wgrad=needs_w,
        )
        del u

        grad_x = None
        if needs_x:
            grad_sorted_tokens = F.grouped_mm(dgate_up, w1_t, offs=offs)
            del dgate_up
            grad_x = _unpermute_reduce(grad_sorted_tokens, inv_map, None)
            del grad_sorted_tokens

        grad_w = None
        if needs_w:
            grad_w = grad_topk_weights.view(ctx.topk_weights_shape).to(ctx.topk_weights_dtype)

        return grad_x, None, grad_w, None, None, None, None, None, None, None


def fused_frozen_adjoint_moe(
    tokens: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    gate_softcap: float,
    up_softcap: float,
    weights_transposed: bool,
    skip_output: bool = False,
    cache_slot: dict | None = None,
) -> torch.Tensor:
    """EP1 frozen-expert Inkling-2 MoE forward with adjoint backward when gradients are enabled."""
    if not torch.is_grad_enabled() or not (tokens.requires_grad or topk_weights.requires_grad):
        return _fused_frozen_moe_nograd(
            tokens,
            topk_indices,
            topk_weights,
            gate_up_proj,
            down_proj,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            weights_transposed=weights_transposed,
            cache_slot=cache_slot if not torch.is_grad_enabled() else None,
        )
    cached_state = cache_slot.pop("state", None) if cache_slot is not None else None
    return _FusedFrozenAdjointMoE.apply(
        tokens,
        topk_indices,
        topk_weights,
        gate_up_proj,
        down_proj,
        gate_softcap,
        up_softcap,
        weights_transposed,
        skip_output,
        cached_state,
    )


def warm_inkling2_frozen_moe_kernels(
    num_experts: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    *,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> None:
    """Compile every Triton binary once per shape signature so no compilation lands mid-step."""
    if device.type != "cuda" or dtype != torch.bfloat16 or not supports_cuda_grouped_mm(device):
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sig = (dev_idx, num_experts, top_k, hidden, intermediate, dtype)
    if sig in _warmed_signatures:
        return
    _warmed_signatures.add(sig)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        tokens = torch.zeros((_WARMUP_TOKENS, hidden), device=device, dtype=dtype, requires_grad=True)
        experts = (
            torch.arange(_WARMUP_TOKENS * top_k, device=device, dtype=torch.long).view(_WARMUP_TOKENS, top_k)
            % num_experts
        )
        weights = torch.zeros((_WARMUP_TOKENS, top_k), device=device, dtype=torch.float32, requires_grad=True)
        w1 = torch.zeros((num_experts, hidden, 2 * intermediate), device=device, dtype=dtype)
        w2 = torch.zeros((num_experts, intermediate, hidden), device=device, dtype=dtype)
        out = fused_frozen_adjoint_moe(
            tokens,
            experts,
            weights,
            w1,
            w2,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            weights_transposed=True,
        )
        torch.autograd.grad(out.sum(), (tokens, weights))
