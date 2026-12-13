"""Single-pass replay, EP byte-accounting, and routing selection-bias helpers shared by Nemotron-H's fast path."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

# Skew multiplier on expected local tokens under ep_size > 1 when budgeting per-rank single-pass retention.
_EP_SKEW_SAFETY_FACTOR = 1.25
# Skew multiplier on expected unique received rows per token under ep_size > 1 (capped at min(ep_size, top_k)).
_EP_RECV_ROWS_SKEW_FACTOR = 1.20


def supports_single_pass_retention(mixer: nn.Module) -> bool:
    """Single-pass keeps ``mixer``'s autograd graph from forward to backward; unsafe only if FSDP2 shards ``mixer``."""
    ep_config = getattr(mixer, "ep_config", None)
    if ep_config is None:
        return True
    return not (getattr(ep_config, "experts_fsdp_managed", False) and getattr(ep_config, "stage_world_size", 1) > 1)


def resolve_selection_bias(mixer: nn.Module, ref: torch.Tensor) -> torch.Tensor | None:
    """Combined native + transient fp32 routing selection bias, preserving ``_selection_scores`` absence checks."""
    target = mixer._native_balancing_target()
    if target is None and mixer._native_balancing_attr and not mixer._native_slot_absence_is_legal():
        raise AttributeError(
            f"{type(mixer).__name__} declares the balancing slot '{mixer._native_balancing_attr}' as the bias its own "
            f"selection applies, but this instance carries no such tensor."
        )
    native = getattr(*target) if target is not None else None
    transient = mixer._transient_balancing_bias(ref)
    if native is not None and transient is not None:
        return native.float() + transient.float()
    if native is not None:
        return native.float()
    if transient is not None:
        return transient.float()
    return None


def estimate_ep_recv_rows_per_token(mixer: nn.Module) -> float:
    """Conservative unique received rows per local token under EP routing skew (``1.0`` at ``ep_size == 1``)."""
    ep_size = int(getattr(mixer, "ep_size", 1))
    if ep_size <= 1:
        return 1.0
    top_k = int(getattr(mixer, "top_k", 1))
    num_experts = int(getattr(mixer, "num_experts", 0))
    experts_per_rank = int(getattr(mixer, "experts_per_rank", 0))
    cap = float(min(ep_size, top_k))
    if num_experts <= 0 or experts_per_rank <= 0 or experts_per_rank > num_experts or top_k <= 0:
        return cap
    if num_experts - experts_per_rank < top_k:
        expected = float(ep_size)
    else:
        expected = float(ep_size) * (
            1.0 - math.comb(num_experts - experts_per_rank, top_k) / math.comb(num_experts, top_k)
        )
    return min(cap, expected * _EP_RECV_ROWS_SKEW_FACTOR)


def estimate_spilled_moe_layer_bytes(mixer: nn.Module, tokens: int, hidden: int) -> int:
    """Bytes retained across forward by a checkpointed (spilled) MoE layer, including DeepEP ``RecomputeScope`` caches."""
    block_input = tokens * hidden * 2
    ep_size = int(getattr(mixer, "ep_size", 1))
    if ep_size <= 1:
        return block_input
    top_k = int(getattr(mixer, "top_k", 1))
    recv_rows = estimate_ep_recv_rows_per_token(mixer) * tokens
    deepep_cache = int(math.ceil(recv_rows * (hidden * 2 + top_k * 12))) + tokens * hidden * 2
    return block_input + deepep_cache


def estimate_compact_layer_bytes(mixer: nn.Module, tokens: int, hidden: int) -> int:
    """Conservative bytes retained by one compact MoE layer from forward to backward (exact EP accounting)."""
    ep_size = getattr(mixer, "ep_size", 1)
    top_k = mixer.top_k
    inter = mixer.down_proj.shape[1]
    routed_tokens = int(tokens * top_k * (_EP_SKEW_SAFETY_FACTOR if ep_size > 1 else 1.0))
    routed_r_bytes = routed_tokens * inter * 2

    shared_attr = getattr(mixer, "_shared_expert_attr", "shared_experts")
    shared = getattr(mixer, shared_attr, None)
    shared_inter = shared.up_proj.weight.shape[0] if shared is not None and hasattr(shared, "up_proj") else 0
    shared_r_bytes = tokens * shared_inter * 2

    router_and_sort = tokens * (top_k * 16 + 4) + routed_tokens * 12
    hidden_copies = 4 if ep_size > 1 else 3
    if ep_size > 1:
        recv_rows = estimate_ep_recv_rows_per_token(mixer) * tokens
        ep_wire = int(math.ceil(recv_rows * (hidden * 2 + top_k * 20))) + hidden_copies * tokens * hidden * 2
        return routed_r_bytes + shared_r_bytes + router_and_sort + ep_wire
    local_wire = hidden_copies * tokens * hidden * 2 + tokens * top_k * 8
    return routed_r_bytes + shared_r_bytes + router_and_sort + local_wire


class SinglePassReplay(torch.autograd.Function):
    """Connects a checkpoint recompute's input to the Pass-1 graph held in a mutable box, freeing the box as soon as
    this block's backward runs."""

    @staticmethod
    def forward(ctx, normed: torch.Tensor, box: list[torch.Tensor]) -> torch.Tensor:
        ctx.box = box
        return box[1].detach()

    @staticmethod
    def backward(ctx, grad_mixed: torch.Tensor):
        box = ctx.box
        ctx.box = None
        leaf, mixed = box[0], box[1]
        box.clear()
        if mixed.requires_grad:
            with torch.enable_grad():
                torch.autograd.backward(mixed, grad_mixed)
        grad_normed = leaf.grad
        leaf.grad = None
        del mixed, leaf
        return grad_normed, None
