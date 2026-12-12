"""Two-group prompt-once attention plan, boundary-safe supervised row gather, and FA3/FA2/SDPA execution for SMPO.
Each preference pair runs its prompt once in ``[P_0, C_0, ..., P_{B-1}, C_{B-1}, R_0, ..., R_{B-1}]``: Group A
attends ``[P_i, C_i]`` zero-copy and Group B attends ``R_i`` over ``[tail(P_i), R_i]`` with FP32 prompt-grad merge."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

PROMPT_ONCE_PLAN_KEY = "smpo_prompt_once_plan"

PROMPT_ONCE_BACKEND_FA2 = 0
PROMPT_ONCE_BACKEND_FA3 = 1
PROMPT_ONCE_BACKEND_SDPA = 2

_SDPA_MASK_CACHE_MAX = 256
_sdpa_mask_cache: OrderedDict[tuple[torch.device, int, int, int], torch.Tensor] = OrderedDict()
_fa2_cuda_mod: Any = None
_fa3_ops: tuple[Any, Any] | None = None


@dataclass(frozen=True)
class PromptOnceWindowPart:
    """Group-B KV gather and atomic-free backward scatter plan for one attention window budget."""

    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    kv_gather_idx: torch.Tensor
    prompt_src_idx: torch.Tensor
    prompt_dst_idx: torch.Tensor
    rej_src_idx: torch.Tensor
    pair_q_lens: tuple[int, ...]
    pair_p_lens: tuple[int, ...]
    pair_p_starts: tuple[int, ...]
    pair_r_starts: tuple[int, ...]


@dataclass(frozen=True)
class PromptOncePlan:
    """Per-batch prompt-once geometry shared across all decoder layers with zero per-layer host syncs."""

    total_tokens: int
    group_a_tokens: int
    group_b_tokens: int
    cu_seqlens_a: torch.Tensor
    max_seqlen_a: int
    group_a_lens: tuple[int, ...]
    full: PromptOnceWindowPart
    sliding: PromptOnceWindowPart | None
    sliding_window: int | None
    expert_load_weights: torch.Tensor | None = None


def _build_window_part(
    prompt_lens: Sequence[int],
    rejected_lens: Sequence[int],
    prompt_starts: Sequence[int],
    rejected_starts: Sequence[int],
    *,
    window_budget: int | None,
    device: torch.device,
) -> PromptOnceWindowPart:
    cu_q = [0]
    cu_k = [0]
    max_q = 0
    max_k = 0
    kv_parts: list[torch.Tensor] = []
    p_src_parts: list[torch.Tensor] = []
    p_dst_parts: list[torch.Tensor] = []
    r_src_parts: list[torch.Tensor] = []
    pair_q_lens: list[int] = []
    pair_p_lens: list[int] = []
    pair_p_starts: list[int] = []
    pair_r_starts: list[int] = []

    q_off = 0
    k_off = 0
    for p_len, r_len, p_start, r_start in zip(prompt_lens, rejected_lens, prompt_starts, rejected_starts, strict=True):
        if r_len <= 0:
            continue
        p_keep = p_len if window_budget is None else min(p_len, window_budget)
        p_tail_start = p_start + (p_len - p_keep)
        if p_keep > 0:
            p_dst = torch.arange(p_tail_start, p_tail_start + p_keep, dtype=torch.long)
            p_src = torch.arange(k_off, k_off + p_keep, dtype=torch.long)
            kv_parts.append(p_dst)
            p_dst_parts.append(p_dst)
            p_src_parts.append(p_src)
        r_dst = torch.arange(r_start, r_start + r_len, dtype=torch.long)
        r_src = torch.arange(k_off + p_keep, k_off + p_keep + r_len, dtype=torch.long)
        kv_parts.append(r_dst)
        r_src_parts.append(r_src)

        seq_k = p_keep + r_len
        q_off += r_len
        k_off += seq_k
        cu_q.append(q_off)
        cu_k.append(k_off)
        if r_len > max_q:
            max_q = r_len
        if seq_k > max_k:
            max_k = seq_k
        pair_q_lens.append(r_len)
        pair_p_lens.append(p_keep)
        pair_p_starts.append(p_tail_start)
        pair_r_starts.append(r_start)

    empty_long = torch.empty((0,), dtype=torch.long)
    kv_gather_idx = (torch.cat(kv_parts, dim=0) if kv_parts else empty_long).to(device, non_blocking=True)
    prompt_src_idx = (torch.cat(p_src_parts, dim=0) if p_src_parts else empty_long).to(device, non_blocking=True)
    prompt_dst_idx = (torch.cat(p_dst_parts, dim=0) if p_dst_parts else empty_long).to(device, non_blocking=True)
    rej_src_idx = (torch.cat(r_src_parts, dim=0) if r_src_parts else empty_long).to(device, non_blocking=True)

    return PromptOnceWindowPart(
        cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32).to(device, non_blocking=True),
        cu_seqlens_k=torch.tensor(cu_k, dtype=torch.int32).to(device, non_blocking=True),
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        kv_gather_idx=kv_gather_idx,
        prompt_src_idx=prompt_src_idx,
        prompt_dst_idx=prompt_dst_idx,
        rej_src_idx=rej_src_idx,
        pair_q_lens=tuple(pair_q_lens),
        pair_p_lens=tuple(pair_p_lens),
        pair_p_starts=tuple(pair_p_starts),
        pair_r_starts=tuple(pair_r_starts),
    )


def build_prompt_once_plan(
    prompt_lens: Sequence[int],
    chosen_lens: Sequence[int],
    rejected_lens: Sequence[int],
    *,
    device: torch.device,
    sliding_window: int | None = None,
    need_load_weights: bool = False,
) -> PromptOncePlan:
    """Build the two-group prompt-once attention plan for ``[P_0, C_0, ..., P_{B-1}, C_{B-1}, R_0, ..., R_{B-1}]``."""
    prompt_starts: list[int] = []
    group_a_lens: list[int] = []
    cu_a = [0]
    offset_a = 0
    max_a = 0
    weight_parts: list[torch.Tensor] = []

    for p_len, c_len in zip(prompt_lens, chosen_lens, strict=True):
        prompt_starts.append(offset_a)
        seq_a = p_len + c_len
        if seq_a > 0:
            group_a_lens.append(seq_a)
            offset_a += seq_a
            cu_a.append(offset_a)
            if seq_a > max_a:
                max_a = seq_a
        if need_load_weights:
            if p_len > 0:
                weight_parts.append(torch.full((p_len,), 2.0, dtype=torch.float32))
            if c_len > 0:
                weight_parts.append(torch.ones((c_len,), dtype=torch.float32))

    group_a_tokens = offset_a
    rejected_starts: list[int] = []
    offset_b = group_a_tokens
    for r_len in rejected_lens:
        rejected_starts.append(offset_b)
        offset_b += r_len
        if need_load_weights and r_len > 0:
            weight_parts.append(torch.ones((r_len,), dtype=torch.float32))

    total_tokens = offset_b
    group_b_tokens = total_tokens - group_a_tokens

    full_part = _build_window_part(
        prompt_lens,
        rejected_lens,
        prompt_starts,
        rejected_starts,
        window_budget=None,
        device=device,
    )
    sliding_part = None
    if sliding_window is not None and sliding_window > 0:
        sliding_part = _build_window_part(
            prompt_lens,
            rejected_lens,
            prompt_starts,
            rejected_starts,
            window_budget=sliding_window - 1,
            device=device,
        )

    load_weights = None
    if need_load_weights and weight_parts:
        load_weights = torch.cat(weight_parts, dim=0).to(device, non_blocking=True)

    return PromptOncePlan(
        total_tokens=total_tokens,
        group_a_tokens=group_a_tokens,
        group_b_tokens=group_b_tokens,
        cu_seqlens_a=torch.tensor(cu_a, dtype=torch.int32).to(device, non_blocking=True),
        max_seqlen_a=max_a,
        group_a_lens=tuple(group_a_lens),
        full=full_part,
        sliding=sliding_part,
        sliding_window=sliding_window,
        expert_load_weights=load_weights,
    )


class _GatherPromptOnceRows(torch.autograd.Function):
    """Gather supervised rows allowing the <= B shared prompt-last-token positions to appear twice without atomic
    scatter or gradient overwrite: ``index_copy_`` for all unique slots, then fp32 merge on shared boundary slots."""

    @staticmethod
    def forward(
        ctx,
        hidden_flat: torch.Tensor,
        positions: torch.Tensor,
        unique_slots: torch.Tensor,
        dup_slots: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(positions, unique_slots, dup_slots)
        ctx.num_rows = hidden_flat.shape[0]
        return hidden_flat.index_select(0, positions)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        positions, unique_slots, dup_slots = ctx.saved_tensors
        grad_hidden = torch.zeros((ctx.num_rows, grad_out.shape[1]), device=grad_out.device, dtype=grad_out.dtype)
        if positions.numel() == 0:
            return grad_hidden, None, None, None
        if dup_slots.numel() == 0:
            grad_hidden.index_copy_(0, positions, grad_out)
            return grad_hidden, None, None, None
        u_pos = positions.index_select(0, unique_slots)
        grad_hidden.index_copy_(0, u_pos, grad_out.index_select(0, unique_slots))
        d_pos = positions.index_select(0, dup_slots)
        merged = (grad_hidden.index_select(0, d_pos).float() + grad_out.index_select(0, dup_slots).float()).to(
            grad_out.dtype
        )
        grad_hidden.index_copy_(0, d_pos, merged)
        return grad_hidden, None, None, None


def gather_prompt_once_rows(
    hidden_flat: torch.Tensor,
    positions: torch.Tensor,
    unique_slots: torch.Tensor,
    dup_slots: torch.Tensor,
) -> torch.Tensor:
    """Gather ``hidden_flat[positions]`` with exact fp32 accumulation on the shared prompt boundary rows."""
    return _GatherPromptOnceRows.apply(hidden_flat, positions, unique_slots, dup_slots)


def _get_fa2_cuda():
    global _fa2_cuda_mod
    if _fa2_cuda_mod is None:
        import flash_attn_2_cuda  # noqa: PLC0415

        _fa2_cuda_mod = flash_attn_2_cuda
    return _fa2_cuda_mod


def _get_fa3_ops():
    global _fa3_ops
    if _fa3_ops is None:
        import flash_attn_interface  # noqa: PLC0415

        fa3_gpu = flash_attn_interface.flash_attn_3_gpu
        _fa3_ops = (fa3_gpu.fwd, fa3_gpu.bwd)
    return _fa3_ops


def _select_window_part(plan: PromptOncePlan, sliding_window: int | None) -> PromptOnceWindowPart:
    if sliding_window is not None and plan.sliding is not None and plan.sliding_window == sliding_window:
        return plan.sliding
    return plan.full


def _resolved_sliding_window(window_left: int) -> int | None:
    return window_left + 1 if window_left >= 0 else None


def _cached_sdpa_mask(device: torch.device, q_len: int, p_len: int, window_left: int) -> torch.Tensor:
    """Cached ``[q_len, p_len + q_len]`` boolean mask: bottom-right causal, optionally banded by ``window_left``."""
    key = (device, q_len, p_len, window_left)
    cached = _sdpa_mask_cache.get(key)
    if cached is not None:
        _sdpa_mask_cache.move_to_end(key)
        return cached
    row = torch.arange(q_len, device=device).unsqueeze(1)
    col = torch.arange(p_len + q_len, device=device).unsqueeze(0)
    upper = p_len + row
    mask = (col <= upper) & (col >= upper - window_left) if window_left >= 0 else col <= upper
    _sdpa_mask_cache[key] = mask
    if len(_sdpa_mask_cache) > _SDPA_MASK_CACHE_MAX:
        _sdpa_mask_cache.popitem(last=False)
    return mask


def _repeat_kv_bhsd(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def _sdpa_single(
    q_i: torch.Tensor,
    k_i: torch.Tensor,
    v_i: torch.Tensor,
    *,
    softmax_scale: float,
    mask: torch.Tensor | None,
    n_qh: int,
    n_kh: int,
) -> torch.Tensor:
    expand_kv = mask is not None and n_qh != n_kh
    enable_gqa = (n_qh != n_kh) and not expand_kv
    k_t = _repeat_kv_bhsd(k_i, n_qh // n_kh) if expand_kv else k_i
    v_t = _repeat_kv_bhsd(v_i, n_qh // n_kh) if expand_kv else v_i
    return F.scaled_dot_product_attention(
        q_i,
        k_t,
        v_t,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=(mask is None),
        scale=softmax_scale,
        enable_gqa=enable_gqa,
    )


def _prompt_once_sdpa_bhsd(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    plan: PromptOncePlan,
    *,
    softmax_scale: float,
    window_left: int,
) -> torch.Tensor:
    """Exact two-group SDPA over ``[1, n_h, T_once, hd]`` returning ``[1, n_qh, T_once, hd]``."""
    n_qh = q_bhsd.size(1)
    n_kh = k_bhsd.size(1)
    sw = _resolved_sliding_window(window_left)
    part = _select_window_part(plan, sw)
    device = q_bhsd.device

    out_parts: list[torch.Tensor] = []
    off = 0
    for seq_a in plan.group_a_lens:
        q_i = q_bhsd[:, :, off : off + seq_a, :]
        k_i = k_bhsd[:, :, off : off + seq_a, :]
        v_i = v_bhsd[:, :, off : off + seq_a, :]
        mask_a = _cached_sdpa_mask(device, seq_a, 0, window_left) if (sw is not None and seq_a > sw) else None
        out_parts.append(_sdpa_single(q_i, k_i, v_i, softmax_scale=softmax_scale, mask=mask_a, n_qh=n_qh, n_kh=n_kh))
        off += seq_a

    for r_len, p_len, p_start, r_start in zip(
        part.pair_q_lens, part.pair_p_lens, part.pair_p_starts, part.pair_r_starts, strict=True
    ):
        q_i = q_bhsd[:, :, r_start : r_start + r_len, :]
        if p_len == 0:
            k_i = k_bhsd[:, :, r_start : r_start + r_len, :]
            v_i = v_bhsd[:, :, r_start : r_start + r_len, :]
            mask_b = _cached_sdpa_mask(device, r_len, 0, window_left) if (sw is not None and r_len > sw) else None
        else:
            k_i = torch.cat(
                [k_bhsd[:, :, p_start : p_start + p_len, :], k_bhsd[:, :, r_start : r_start + r_len, :]],
                dim=2,
            )
            v_i = torch.cat(
                [v_bhsd[:, :, p_start : p_start + p_len, :], v_bhsd[:, :, r_start : r_start + r_len, :]],
                dim=2,
            )
            eff_wl = window_left if (sw is not None and p_len + r_len > sw) else -1
            mask_b = _cached_sdpa_mask(device, r_len, p_len, eff_wl)
        out_parts.append(_sdpa_single(q_i, k_i, v_i, softmax_scale=softmax_scale, mask=mask_b, n_qh=n_qh, n_kh=n_kh))

    return torch.cat(out_parts, dim=2)


def _can_use_aten_flash_varlen(q: torch.Tensor) -> bool:
    if not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16):
        return False
    hd = q.size(-1)
    if hd == 0 or hd > 256 or (hd & 7) != 0:
        return False
    if not hasattr(torch.ops.aten, "_flash_attention_forward"):
        return False
    return torch.cuda.get_device_capability(q.device)[0] >= 8


def prompt_once_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: PromptOncePlan,
    *,
    softmax_scale: float,
    window_left: int,
    window_right: int,
    attn_backend: int,
    need_bwd: bool = True,
) -> tuple[torch.Tensor, Any]:
    """Run two-group prompt-once attention on BSHD ``[1, T_once, n_h, hd]``; returns ``(out, state)``."""
    del window_right
    if attn_backend == PROMPT_ONCE_BACKEND_SDPA and not _can_use_aten_flash_varlen(q):
        if not need_bwd:
            out_bhsd = _prompt_once_sdpa_bhsd(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                plan,
                softmax_scale=softmax_scale,
                window_left=window_left,
            )
            return out_bhsd.transpose(1, 2).contiguous(), None
        with torch.enable_grad():
            q_l = q.detach().requires_grad_(True)
            k_l = k.detach().requires_grad_(True)
            v_l = v.detach().requires_grad_(True)
            out_bhsd = _prompt_once_sdpa_bhsd(
                q_l.transpose(1, 2),
                k_l.transpose(1, 2),
                v_l.transpose(1, 2),
                plan,
                softmax_scale=softmax_scale,
                window_left=window_left,
            )
        return out_bhsd.detach().transpose(1, 2).contiguous(), ("sdpa_graph", out_bhsd, q_l, k_l, v_l)

    t_total = plan.total_tokens
    t_a = plan.group_a_tokens
    t_b = plan.group_b_tokens
    n_qh = q.size(2)
    n_kh = k.size(2)
    hd = q.size(3)
    q_v = q.view(t_total, n_qh, hd)
    k_v = k.view(t_total, n_kh, hd)
    v_v = v.view(t_total, n_kh, hd)

    sw = _resolved_sliding_window(window_left)
    part = _select_window_part(plan, sw)
    wl_a, wr_a = (sw - 1, sw - 1) if (sw is not None and plan.max_seqlen_a > sw) else (-1, -1)
    wl_b, wr_b = (sw - 1, sw - 1) if (sw is not None and part.max_seqlen_k > sw) else (-1, -1)

    if attn_backend == PROMPT_ONCE_BACKEND_SDPA:
        out_a = out_b = lse_a = lse_b = rng_a = rng_b = unused_a = unused_b = None
        if t_a > 0:
            out_a, lse_a, rng_a, unused_a, _ = torch.ops.aten._flash_attention_forward(
                q_v[:t_a],
                k_v[:t_a],
                v_v[:t_a],
                plan.cu_seqlens_a,
                plan.cu_seqlens_a,
                plan.max_seqlen_a,
                plan.max_seqlen_a,
                0.0,
                wl_a < 0,
                False,
                scale=softmax_scale,
                window_size_left=wl_a,
                window_size_right=0,
            )
        if t_b > 0:
            k_b = k_v.index_select(0, part.kv_gather_idx)
            v_b = v_v.index_select(0, part.kv_gather_idx)
            out_b, lse_b, rng_b, unused_b, _ = torch.ops.aten._flash_attention_forward(
                q_v[t_a:],
                k_b,
                v_b,
                part.cu_seqlens_q,
                part.cu_seqlens_k,
                part.max_seqlen_q,
                part.max_seqlen_k,
                0.0,
                wl_b < 0,
                False,
                scale=softmax_scale,
                window_size_left=wl_b,
                window_size_right=0,
            )
        out = torch.cat([out_a, out_b], dim=0) if t_a > 0 and t_b > 0 else (out_a if t_a > 0 else out_b)
        state = ("aten_flash", lse_a, lse_b, rng_a, rng_b, unused_a, unused_b, part, wl_a, wl_b)
        return out.unsqueeze(0), state

    out = torch.empty((t_total, n_qh, hd), device=q.device, dtype=q.dtype)
    lse_a = lse_b = rng_a = rng_b = None

    if attn_backend == PROMPT_ONCE_BACKEND_FA3:
        fa3_fwd, _ = _get_fa3_ops()
        if t_a > 0:
            _, lse_a, *_ = fa3_fwd(
                q_v[:t_a],
                k_v[:t_a],
                v_v[:t_a],
                None,
                None,
                None,
                out[:t_a],
                plan.cu_seqlens_a,
                plan.cu_seqlens_a,
                None,
                None,
                None,
                plan.max_seqlen_a,
                plan.max_seqlen_a,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                softmax_scale,
                True,
                wl_a,
                wr_a,
                0,
                0.0,
                False,
                None,
                1,
                None,
                0,
            )
        if t_b > 0:
            k_b = k_v.index_select(0, part.kv_gather_idx)
            v_b = v_v.index_select(0, part.kv_gather_idx)
            _, lse_b, *_ = fa3_fwd(
                q_v[t_a:],
                k_b,
                v_b,
                None,
                None,
                None,
                out[t_a:],
                part.cu_seqlens_q,
                part.cu_seqlens_k,
                None,
                None,
                None,
                part.max_seqlen_q,
                part.max_seqlen_k,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                softmax_scale,
                True,
                wl_b,
                wr_b,
                0,
                0.0,
                False,
                None,
                1,
                None,
                0,
            )
    else:
        fa2 = _get_fa2_cuda()
        if t_a > 0:
            _, lse_a, _, rng_a = fa2.varlen_fwd(
                q_v[:t_a],
                k_v[:t_a],
                v_v[:t_a],
                out[:t_a],
                plan.cu_seqlens_a,
                plan.cu_seqlens_a,
                None,
                None,
                None,
                None,
                plan.max_seqlen_a,
                plan.max_seqlen_a,
                0.0,
                softmax_scale,
                False,
                True,
                wl_a,
                wr_a,
                0.0,
                False,
                None,
            )
        if t_b > 0:
            k_b = k_v.index_select(0, part.kv_gather_idx)
            v_b = v_v.index_select(0, part.kv_gather_idx)
            _, lse_b, _, rng_b = fa2.varlen_fwd(
                q_v[t_a:],
                k_b,
                v_b,
                out[t_a:],
                part.cu_seqlens_q,
                part.cu_seqlens_k,
                None,
                None,
                None,
                None,
                part.max_seqlen_q,
                part.max_seqlen_k,
                0.0,
                softmax_scale,
                False,
                True,
                wl_b,
                wr_b,
                0.0,
                False,
                None,
            )

    state = (lse_a, lse_b, rng_a, rng_b, part, wl_a, wr_a, wl_b, wr_b)
    return out.unsqueeze(0), state


def prompt_once_attn_bwd(
    d_attn_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_out: torch.Tensor,
    plan: PromptOncePlan,
    state: Any,
    *,
    softmax_scale: float,
    attn_backend: int,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward for :func:`prompt_once_attn_fwd`, returning BSHD ``(dq, dk, dv)`` matching ``q, k, v``."""
    if attn_backend == PROMPT_ONCE_BACKEND_SDPA:
        if state[0] == "sdpa_graph":
            _, out_bhsd, q_l, k_l, v_l = state
            dq, dk, dv = torch.autograd.grad(
                out_bhsd,
                (q_l, k_l, v_l),
                d_attn_out.view(q_l.shape).transpose(1, 2),
            )
            return dq.contiguous(), dk.contiguous(), dv.contiguous()
        _, lse_a, lse_b, rng_a, rng_b, unused_a, unused_b, part, wl_a, wl_b = state
        t_total = plan.total_tokens
        t_a = plan.group_a_tokens
        t_b = plan.group_b_tokens
        n_qh = q.size(2)
        n_kh = k.size(2)
        hd = q.size(3)
        q_v = q.view(t_total, n_qh, hd)
        k_v = k.view(t_total, n_kh, hd)
        v_v = v.view(t_total, n_kh, hd)
        out_v = attn_out.view(t_total, n_qh, hd)
        dout_v = d_attn_out.view(t_total, n_qh, hd)

        dq_a = dk_a = dv_a = dq_b = dk_b = dv_b = None
        if t_a > 0:
            dq_a, dk_a, dv_a = torch.ops.aten._flash_attention_backward(
                dout_v[:t_a],
                q_v[:t_a],
                k_v[:t_a],
                v_v[:t_a],
                out_v[:t_a],
                lse_a,
                plan.cu_seqlens_a,
                plan.cu_seqlens_a,
                plan.max_seqlen_a,
                plan.max_seqlen_a,
                0.0,
                wl_a < 0,
                rng_a,
                unused_a,
                scale=softmax_scale,
                window_size_left=wl_a,
                window_size_right=0,
            )
        if t_b > 0:
            k_b = k_v.index_select(0, part.kv_gather_idx)
            v_b = v_v.index_select(0, part.kv_gather_idx)
            dq_b, dk_b, dv_b = torch.ops.aten._flash_attention_backward(
                dout_v[t_a:],
                q_v[t_a:],
                k_b,
                v_b,
                out_v[t_a:],
                lse_b,
                part.cu_seqlens_q,
                part.cu_seqlens_k,
                part.max_seqlen_q,
                part.max_seqlen_k,
                0.0,
                wl_b < 0,
                rng_b,
                unused_b,
                scale=softmax_scale,
                window_size_left=wl_b,
                window_size_right=0,
            )
        if t_a > 0 and t_b > 0:
            if part.prompt_dst_idx.numel() > 0:
                p_dst = part.prompt_dst_idx
                p_src = part.prompt_src_idx
                dk_a.index_copy_(
                    0,
                    p_dst,
                    (dk_a.index_select(0, p_dst).float() + dk_b.index_select(0, p_src).float()).to(dk_a.dtype),
                )
                dv_a.index_copy_(
                    0,
                    p_dst,
                    (dv_a.index_select(0, p_dst).float() + dv_b.index_select(0, p_src).float()).to(dv_a.dtype),
                )
            dq = torch.cat([dq_a, dq_b], dim=0)
            dk = torch.cat([dk_a, dk_b.index_select(0, part.rej_src_idx)], dim=0)
            dv = torch.cat([dv_a, dv_b.index_select(0, part.rej_src_idx)], dim=0)
        elif t_a > 0:
            dq, dk, dv = dq_a, dk_a, dv_a
        else:
            dq = dq_b
            dk = dk_b.index_select(0, part.rej_src_idx)
            dv = dv_b.index_select(0, part.rej_src_idx)
        return dq.unsqueeze(0), dk.unsqueeze(0), dv.unsqueeze(0)

    lse_a, lse_b, rng_a, rng_b, part, wl_a, wr_a, wl_b, wr_b = state
    t_total = plan.total_tokens
    t_a = plan.group_a_tokens
    t_b = plan.group_b_tokens
    n_qh = q.size(2)
    n_kh = k.size(2)
    hd = q.size(3)

    q_v = q.view(t_total, n_qh, hd)
    k_v = k.view(t_total, n_kh, hd)
    v_v = v.view(t_total, n_kh, hd)
    out_v = attn_out.view(t_total, n_qh, hd)
    dout_v = d_attn_out.view(t_total, n_qh, hd)

    dq = torch.empty_like(q_v)
    dk = torch.empty_like(k_v)
    dv = torch.empty_like(v_v)

    if attn_backend == PROMPT_ONCE_BACKEND_FA3:
        _, fa3_bwd = _get_fa3_ops()
        if t_a > 0:
            fa3_bwd(
                dout_v[:t_a],
                q_v[:t_a],
                k_v[:t_a],
                v_v[:t_a],
                out_v[:t_a],
                lse_a,
                dq[:t_a],
                dk[:t_a],
                dv[:t_a],
                plan.cu_seqlens_a,
                plan.cu_seqlens_a,
                None,
                None,
                plan.max_seqlen_a,
                plan.max_seqlen_a,
                softmax_scale,
                True,
                wl_a,
                wr_a,
                0.0,
                deterministic,
                0,
            )
        if t_b > 0:
            k_b = k_v.index_select(0, part.kv_gather_idx)
            v_b = v_v.index_select(0, part.kv_gather_idx)
            dk_b = torch.empty_like(k_b)
            dv_b = torch.empty_like(v_b)
            fa3_bwd(
                dout_v[t_a:],
                q_v[t_a:],
                k_b,
                v_b,
                out_v[t_a:],
                lse_b,
                dq[t_a:],
                dk_b,
                dv_b,
                part.cu_seqlens_q,
                part.cu_seqlens_k,
                None,
                None,
                part.max_seqlen_q,
                part.max_seqlen_k,
                softmax_scale,
                True,
                wl_b,
                wr_b,
                0.0,
                deterministic,
                0,
            )
            dk[t_a:].copy_(dk_b.index_select(0, part.rej_src_idx))
            dv[t_a:].copy_(dv_b.index_select(0, part.rej_src_idx))
            if part.prompt_dst_idx.numel() > 0:
                p_dst = part.prompt_dst_idx
                p_src = part.prompt_src_idx
                dk.index_copy_(
                    0, p_dst, (dk.index_select(0, p_dst).float() + dk_b.index_select(0, p_src).float()).to(dk.dtype)
                )
                dv.index_copy_(
                    0, p_dst, (dv.index_select(0, p_dst).float() + dv_b.index_select(0, p_src).float()).to(dv.dtype)
                )
    else:
        fa2 = _get_fa2_cuda()
        if t_a > 0:
            fa2.varlen_bwd(
                dout_v[:t_a],
                q_v[:t_a],
                k_v[:t_a],
                v_v[:t_a],
                out_v[:t_a],
                lse_a,
                dq[:t_a],
                dk[:t_a],
                dv[:t_a],
                plan.cu_seqlens_a,
                plan.cu_seqlens_a,
                None,
                plan.max_seqlen_a,
                plan.max_seqlen_a,
                0.0,
                softmax_scale,
                False,
                True,
                wl_a,
                wr_a,
                0.0,
                deterministic,
                None,
                rng_a,
            )
        if t_b > 0:
            k_b = k_v.index_select(0, part.kv_gather_idx)
            v_b = v_v.index_select(0, part.kv_gather_idx)
            dk_b = torch.empty_like(k_b)
            dv_b = torch.empty_like(v_b)
            fa2.varlen_bwd(
                dout_v[t_a:],
                q_v[t_a:],
                k_b,
                v_b,
                out_v[t_a:],
                lse_b,
                dq[t_a:],
                dk_b,
                dv_b,
                part.cu_seqlens_q,
                part.cu_seqlens_k,
                None,
                part.max_seqlen_q,
                part.max_seqlen_k,
                0.0,
                softmax_scale,
                False,
                True,
                wl_b,
                wr_b,
                0.0,
                deterministic,
                None,
                rng_b,
            )
            dk[t_a:].copy_(dk_b.index_select(0, part.rej_src_idx))
            dv[t_a:].copy_(dv_b.index_select(0, part.rej_src_idx))
            if part.prompt_dst_idx.numel() > 0:
                p_dst = part.prompt_dst_idx
                p_src = part.prompt_src_idx
                dk.index_copy_(
                    0, p_dst, (dk.index_select(0, p_dst).float() + dk_b.index_select(0, p_src).float()).to(dk.dtype)
                )
                dv.index_copy_(
                    0, p_dst, (dv.index_select(0, p_dst).float() + dv_b.index_select(0, p_src).float()).to(dv.dtype)
                )

    return dq.unsqueeze(0), dk.unsqueeze(0), dv.unsqueeze(0)


class _PromptOnceFlashAttentionFunction(torch.autograd.Function):
    """Autograd bridge around :func:`prompt_once_attn_fwd` / :func:`prompt_once_attn_bwd` for stock HF forwards."""

    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        v_bshd: torch.Tensor,
        plan: PromptOncePlan,
        softmax_scale: float,
        window_left: int,
        attn_backend: int,
        deterministic: bool,
    ) -> torch.Tensor:
        out, state = prompt_once_attn_fwd(
            q_bshd,
            k_bshd,
            v_bshd,
            plan,
            softmax_scale=softmax_scale,
            window_left=window_left,
            window_right=window_left,
            attn_backend=attn_backend,
            need_bwd=ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2],
        )
        ctx.save_for_backward(q_bshd, k_bshd, v_bshd, out)
        ctx.plan = plan
        ctx.state = state
        ctx.softmax_scale = softmax_scale
        ctx.attn_backend = attn_backend
        ctx.deterministic = deterministic
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_bshd, k_bshd, v_bshd, out = ctx.saved_tensors
        dq, dk, dv = prompt_once_attn_bwd(
            grad_out.contiguous(),
            q_bshd,
            k_bshd,
            v_bshd,
            out,
            ctx.plan,
            ctx.state,
            softmax_scale=ctx.softmax_scale,
            attn_backend=ctx.attn_backend,
            deterministic=ctx.deterministic,
        )
        ctx.state = None
        return dq, dk, dv, None, None, None, None, None


def prompt_once_attention(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    plan: PromptOncePlan,
    *,
    softmax_scale: float,
    sliding_window: int | None,
    attn_backend: int,
    deterministic: bool = False,
) -> torch.Tensor:
    """HF attention-interface entry point: BHSD ``[1, n_h, T_once, hd]`` -> BSHD ``[1, T_once, n_qh, hd]``."""
    window_left = sliding_window - 1 if (sliding_window is not None and sliding_window > 0) else -1
    if attn_backend == PROMPT_ONCE_BACKEND_SDPA and not _can_use_aten_flash_varlen(q_bhsd):
        out_bhsd = _prompt_once_sdpa_bhsd(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            plan,
            softmax_scale=softmax_scale,
            window_left=window_left,
        )
        return out_bhsd.transpose(1, 2).contiguous()
    q_bshd = q_bhsd.transpose(1, 2).contiguous()
    k_bshd = k_bhsd.transpose(1, 2).contiguous()
    v_bshd = v_bhsd.transpose(1, 2).contiguous()
    return _PromptOnceFlashAttentionFunction.apply(
        q_bshd,
        k_bshd,
        v_bshd,
        plan,
        softmax_scale,
        window_left,
        attn_backend,
        deterministic,
    )
