"""Static resolved layer plan, collapsed autograd projections, dynamic memory-budgeted checkpointing, whole-backbone
CUDA Graph capture, and fused supervised head loss for Inkling 2 / Inkling-2-Mini (``HALO_INKLING2_FAST_PATH``)."""

from __future__ import annotations

import functools
import gc
import logging
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, make_dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopCausalLMOutputWithPast

from halo.kernels.inkling2_frozen_moe import inkling2_frozen_moe_enabled
from halo.kernels.inkling2_fused import (
    block_attention_residual,
    chunked_softcapped_ce_loss,
    collapsed_frozen_ep1_moe,
    dynamic_short_conv4,
    fused_message_gate,
    inkling2_fast_path_enabled,
    rms_norm_cast,
    scaled_l2_clip,
    short_conv4_residual,
    sink_gate_transpose,
    unweighted_rms_norm_transpose,
    warm_inkling2_fused_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.inkling2_relative_flex import (
    _PLAIN_CAUSAL_ATTR,
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_raw,
)
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.models.segment_markers import positions_restart
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

_PLAN_ATTR = "_inkling2_resolved_plan"
_RESTARTS_ATTR = "_inkling2_restarts"
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_MONOTONIC_POSITIONS_ATTR = "_inkling2_monotonic_positions"
_UNPADDED_MASK_ATTR = "_inkling2_unpadded_mask"
_GRAPH_CACHE_ATTR = "_inkling2_backbone_graph_cache"
_GC_CACHE_ATTR = "_inkling2_gc_schedule_cache"
_CONV_KERNEL_SIZE = 4
_MAX_MONOTONIC_CACHE = 32
_MAX_GC_CACHE = 16
_DEFAULT_GRAPH_WARMUP_CALLS = 0
_CAPTURE_WARMUP_ITERS = 2

_monotonic_position_cache: OrderedDict[tuple[int, torch.device], torch.Tensor] = OrderedDict()

_BLOCKING_HOOK_ATTRS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
_AROUND_FORWARD_HOOK_ATTRS = ("_forward_hooks", "_forward_pre_hooks")
_NATIVE_LOSS_KWARGS = ("ignore_index", "shift_labels")
_GRAPH_UNSUPPORTED_KWARGS = (
    "output_hidden_states",
    "output_attentions",
    "output_router_logits",
    "seq_idx",
    "cu_seq_lens_q",
    "cu_seq_lens_k",
)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_pre_hooks or module._forward_hooks or module._backward_pre_hooks or module._backward_hooks
    )


def _is_plain_frozen_linear(module: nn.Module) -> bool:
    return (
        isinstance(module, nn.Linear)
        and type(module).forward is nn.Linear.forward
        and module.bias is None
        and not module.weight.requires_grad
        and not _has_hooks(module)
        and type(module.weight).__name__ != "DTensor"
    )


def is_fast_message_gate(module: nn.Module) -> bool:
    """Whether ``Inkling2LoopMessageGate`` can execute in one fused Triton kernel."""
    return (
        not _has_hooks(module)
        and _is_plain_frozen_linear(module.down_proj)
        and _is_plain_frozen_linear(module.forget_gate_proj)
        and _is_plain_frozen_linear(module.message_gate_proj)
        and module.forget_gate_proj.weight.dtype == module.message_gate_proj.weight.dtype
    )


def _run_message_gate(gate_mod: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    if is_fast_message_gate(gate_mod) and hidden_states.is_cuda:
        return fused_message_gate(
            hidden_states,
            message,
            gate_mod.down_proj.weight,
            gate_mod.forget_gate_proj.weight,
            gate_mod.message_gate_proj.weight,
            float(gate_mod.norm.eps),
        )
    return gate_mod(hidden_states, message)


def _can_run_collapsed_ep1_moe(mlp: nn.Module, input_dtype: torch.dtype) -> bool:
    """Duck-typed eligibility check for single-node collapsed EP1 frozen-expert MoE (no ``halo.distributed`` import)."""
    if not (
        hasattr(mlp, "gate_up_proj")
        and hasattr(mlp, "down_proj")
        and hasattr(mlp, "gate")
        and hasattr(mlp, "act_fn")
        and getattr(mlp, "ep_size", 0) == 1
        and getattr(mlp, "expert_tp_size", 0) == 1
    ):
        return False
    if (
        getattr(mlp, "has_frozen_banks", False)
        or getattr(mlp, "_expert_lora_attrs", ())
        or getattr(mlp, "_lowp", None) is not None
        or getattr(mlp, "_forced_topk_indices", None) is not None
        or getattr(mlp, "_capture_routing", False)
        or getattr(mlp, "n_group", 1) != 1
        or not getattr(mlp, "norm_topk_prob", True)
        or getattr(mlp, "balancing_biases", None) is not None
        or _has_hooks(mlp)
        or _has_hooks(mlp.gate)
    ):
        return False
    w13, w2, gate = mlp.gate_up_proj, mlp.down_proj, mlp.gate
    if not (hasattr(gate, "weight") and hasattr(gate, "e_score_correction_bias")):
        return False
    if not (hasattr(mlp.act_fn, "gate_softcap") and hasattr(mlp.act_fn, "up_softcap")):
        return False
    if w13.requires_grad or w2.requires_grad or gate.weight.requires_grad:
        return False
    if w13.dtype != input_dtype or w2.dtype != input_dtype:
        return False
    return not any(type(t).__name__ == "DTensor" for t in (w13, w2, gate.weight))


def _is_sync_free_grouped_mlp(mlp: nn.Module, input_dtype: torch.dtype) -> bool:
    return _can_run_collapsed_ep1_moe(mlp, input_dtype)


def _frozen_moe_installed_target(mlp: nn.Module) -> nn.Module | None:
    if getattr(getattr(mlp, "_compute_experts", None), "_inkling2_frozen_moe", False):
        return mlp
    experts = getattr(mlp, "experts", None)
    if experts is not None and getattr(getattr(type(experts), "forward", None), "_inkling2_frozen_moe", False):
        return experts
    return None


def _run_mlp(layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    mlp = layer.mlp
    if inkling2_frozen_moe_enabled() and hidden_states.is_cuda:
        scope = active_recompute_scope()
        is_ckpt = scope is not None or (
            layer.gradient_checkpointing and layer.training and (not torch.is_grad_enabled() or in_backward_pass())
        )
        target = _frozen_moe_installed_target(mlp) if is_ckpt else None
        if target is not None:
            is_recompute = scope.is_recompute if scope is not None else in_backward_pass()
            conv = getattr(layer, "post_mlp_convolution", None)
            skip_output = (
                is_recompute
                and conv is not None
                and not _has_hooks(layer)
                and not _has_hooks(mlp)
                and not _has_hooks(conv)
                and not nn.modules.module._global_forward_hooks
                and not any(p.requires_grad for p in conv.parameters())
            )
            if skip_output:
                target._skip_frozen_moe_output = True
            try:
                return mlp(hidden_states)
            finally:
                if skip_output:
                    target._skip_frozen_moe_output = False
    if hidden_states.is_cuda and _can_run_collapsed_ep1_moe(mlp, hidden_states.dtype):
        return collapsed_frozen_ep1_moe(
            hidden_states,
            mlp.gate.weight,
            mlp.gate.e_score_correction_bias,
            mlp.gate_up_proj,
            mlp.down_proj,
            top_k=mlp.top_k,
            route_scale=mlp.routed_scaling_factor,
            gate_softcap=mlp.act_fn.gate_softcap.softcap,
            up_softcap=mlp.act_fn.up_softcap.softcap,
        )
    return mlp(hidden_states)


# ---------------------------------------------------------------------------
# Static resolved layer plan (Inkling 2 Small + Mini non-looped & looped)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LinearSlot:
    """Live references to a plain ``nn.Linear`` or a PEFT LoRA wrapper (reads live ``.weight`` each call for FSDP2)."""

    owner: nn.Module
    base: nn.Linear
    is_peft: bool


def _resolve_linear_slot(module: nn.Module) -> _LinearSlot | None:
    if _has_hooks(module):
        return None
    if isinstance(module, nn.Linear) and type(module).forward is nn.Linear.forward:
        if module.bias is not None:
            return None
        return _LinearSlot(owner=module, base=module, is_peft=False)
    base = getattr(module, "base_layer", None)
    if (
        isinstance(base, nn.Linear)
        and base.bias is None
        and not _has_hooks(base)
        and hasattr(module, "lora_A")
        and hasattr(module, "lora_B")
        and hasattr(module, "scaling")
        and hasattr(module, "active_adapters")
    ):
        return _LinearSlot(owner=module, base=base, is_peft=True)
    return None


def _extract_linear_tensors(
    slot: _LinearSlot,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float] | None:
    """Live ``(base_w, lora_a_w, lora_b_w, scaling)`` or ``None`` if PEFT state requires stock fallback."""
    if not slot.is_peft:
        return slot.base.weight, None, None, 0.0
    owner = slot.owner
    if getattr(owner, "merged", False):
        return None
    if getattr(owner, "disable_adapters", False):
        return slot.base.weight, None, None, 0.0
    active = owner.active_adapters
    if len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in owner.lora_A or adapter not in owner.lora_B:
        return slot.base.weight, None, None, 0.0
    dropout = owner.lora_dropout[adapter]
    if not isinstance(dropout, nn.Identity) and getattr(dropout, "p", 0.0) != 0.0:
        return None
    lora_a = owner.lora_A[adapter]
    lora_b = owner.lora_B[adapter]
    if _has_hooks(lora_a) or _has_hooks(lora_b) or lora_a.bias is not None or lora_b.bias is not None:
        return None
    if getattr(owner, "use_dora", {}).get(adapter, False) or adapter in (
        getattr(owner, "lora_magnitude_vector", None) or ()
    ):
        return None
    return slot.base.weight, lora_a.weight, lora_b.weight, float(owner.scaling[adapter])


@dataclass(frozen=True)
class _ResolvedLayerPlan:
    """Static submodule references for one Inkling 2 / Inkling-2-Mini decoder layer; live weights read per call."""

    is_full: bool
    is_loop: bool
    is_block_boundary: bool
    num_heads: int
    kv_heads: int
    head_dim: int
    d_rel: int
    rel_extent: int
    scaling: float
    sliding_window: int | None
    qk_clip: float
    rel_clip: float
    log_alpha: float
    log_n_floor: float
    v_norm_eps: float
    attn_res_eps: float
    mlp_res_eps: float
    q_slot: _LinearSlot
    k_slot: _LinearSlot
    v_slot: _LinearSlot
    r_slot: _LinearSlot
    sink_slot: _LinearSlot
    gate_slot: _LinearSlot
    o_slot: _LinearSlot
    k_dyn_slot: _LinearSlot | None
    v_dyn_slot: _LinearSlot | None
    bypass_modules: tuple[nn.Module, ...]


def _build_layer_plan(layer: nn.Module) -> _ResolvedLayerPlan | None:
    """Resolve static module structure for an Inkling 2 / Mini decoder layer; ``None`` if any precondition fails."""
    attn = layer.self_attn
    is_full = layer.attention_type == "full_attention"
    is_loop = hasattr(layer, "mlp_message_gate")
    if (
        getattr(attn.k_proj.sconv, "conv_kernel_size", None) != _CONV_KERNEL_SIZE
        or getattr(attn.v_proj.sconv, "conv_kernel_size", None) != _CONV_KERNEL_SIZE
        or getattr(layer.post_attention_convolution, "conv_kernel_size", None) != _CONV_KERNEL_SIZE
        or getattr(layer.post_mlp_convolution, "conv_kernel_size", None) != _CONV_KERNEL_SIZE
    ):
        return None
    if getattr(attn, "attention_dropout", 0.0) != 0.0:
        return None
    if (
        layer.post_attention_convolution.conv1d.bias is not None
        or layer.post_mlp_convolution.conv1d.bias is not None
        or (not is_full and (attn.k_proj.sconv.conv1d.bias is not None or attn.v_proj.sconv.conv1d.bias is not None))
    ):
        return None

    q_slot = _resolve_linear_slot(attn.q_proj.linear)
    k_slot = _resolve_linear_slot(attn.k_proj.linear)
    v_slot = _resolve_linear_slot(attn.v_proj.linear)
    r_slot = _resolve_linear_slot(attn.relative_position_bias.linear)
    sink_slot = _resolve_linear_slot(attn.sink_proj)
    gate_slot = _resolve_linear_slot(attn.o_proj.gate_proj)
    o_slot = _resolve_linear_slot(attn.o_proj.linear)
    k_dyn_slot = _resolve_linear_slot(attn.k_proj.sconv.weight_proj) if is_full else None
    v_dyn_slot = _resolve_linear_slot(attn.v_proj.sconv.weight_proj) if is_full else None

    required_slots = [q_slot, k_slot, v_slot, r_slot, sink_slot, gate_slot, o_slot]
    if is_full:
        required_slots.extend([k_dyn_slot, v_dyn_slot])
    if any(slot is None for slot in required_slots):
        return None

    bypass = [
        attn,
        attn.q_proj,
        attn.q_proj.norm,
        attn.k_proj,
        attn.k_proj.sconv,
        attn.k_proj.norm,
        attn.v_proj,
        attn.v_proj.sconv,
        attn.v_proj.norm,
        attn.relative_position_bias,
        attn.relative_position_bias.norm,
        attn.o_proj,
        layer.post_attention_convolution,
        layer.post_mlp_convolution,
        layer.mlp_input,
        layer.post_attention_layernorm,
    ]
    if layer.attention_input is not None:
        bypass.append(layer.attention_input)
    if is_full:
        bypass.extend([layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm])
    else:
        bypass.append(layer.input_layernorm)

    q_norm = attn.q_proj.norm
    r_norm = attn.relative_position_bias.norm
    qk_clip = float(q_norm.l2_clip.threshold if is_full else q_norm.threshold)
    rel_clip = float(r_norm.l2_clip.threshold if is_full else r_norm.threshold)
    log_alpha = float(q_norm.log_scale.log_scaling_alpha) if is_full else 0.0
    log_n_floor = float(q_norm.log_scale.log_scaling_n_floor) if is_full else 128000.0
    d_rel = attn.relative_position_bias.proj.shape[0]
    attn_res_eps = float(layer.attention_input.norm.eps) if layer.attention_input is not None else 1e-6

    return _ResolvedLayerPlan(
        is_full=is_full,
        is_loop=is_loop,
        is_block_boundary=layer.is_block_boundary,
        num_heads=attn.num_heads,
        kv_heads=attn.num_key_value_heads,
        head_dim=attn.head_dim,
        d_rel=d_rel,
        rel_extent=attn.rel_extent,
        scaling=float(attn.scaling),
        sliding_window=attn.sliding_window,
        qk_clip=qk_clip,
        rel_clip=rel_clip,
        log_alpha=log_alpha,
        log_n_floor=log_n_floor,
        v_norm_eps=float(attn.v_proj.norm.eps),
        attn_res_eps=attn_res_eps,
        mlp_res_eps=float(layer.mlp_input.norm.eps),
        q_slot=q_slot,
        k_slot=k_slot,
        v_slot=v_slot,
        r_slot=r_slot,
        sink_slot=sink_slot,
        gate_slot=gate_slot,
        o_slot=o_slot,
        k_dyn_slot=k_dyn_slot,
        v_dyn_slot=v_dyn_slot,
        bypass_modules=tuple(bypass),
    )


def _get_layer_plan(layer: nn.Module) -> _ResolvedLayerPlan | None:
    plan = getattr(layer, _PLAN_ATTR, False)
    if plan is False:
        plan = _build_layer_plan(layer)
        setattr(layer, _PLAN_ATTR, plan)
    if plan is None:
        return None
    if any(_has_hooks(m) for m in plan.bypass_modules):
        return None
    return plan


# ---------------------------------------------------------------------------
# Collapsed autograd projection functions (direct LoRA + shared-input batching)
# ---------------------------------------------------------------------------


def _add_lora_out(out: torch.Tensor, h: torch.Tensor, b: torch.Tensor, scaling: float) -> None:
    if h.dtype == out.dtype and b.dtype == out.dtype:
        out.addmm_(h, b.T, alpha=scaling)
    else:
        out.add_(torch.mm(h, b.T).to(out.dtype), alpha=scaling)


def _lora_backward_single(
    dout: torch.Tensor,
    h: torch.Tensor,
    b: torch.Tensor,
    scaling: float,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    dout_b = dout if dout.dtype == b.dtype else dout.to(b.dtype)
    dh = torch.mm(dout_b, b)
    dh.mul_(scaling)
    db = None
    if need_db:
        db = torch.mm(dout_b.T, h)
        db.mul_(scaling)
        if db.dtype != b.dtype:
            db = db.to(b.dtype)
    return dh, db


class _DirectLoraLinear(torch.autograd.Function):
    """Single-autograd-node ``x @ W.T + scaling * (x @ A.T) @ B.T`` with in-place ``addmm_``."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        w: torch.Tensor,
        a: torch.Tensor | None,
        b: torch.Tensor | None,
        scaling: float,
    ) -> torch.Tensor:
        out = torch.mm(x_2d, w.T)
        h = None
        if a is not None and b is not None:
            x_a = x_2d if x_2d.dtype == a.dtype else x_2d.to(a.dtype)
            h = torch.mm(x_a, a.T)
            _add_lora_out(out, h, b, scaling)
        ctx.save_for_backward(x_2d if (w.requires_grad or (a is not None and a.requires_grad)) else None, w, a, b, h)
        ctx.scaling = scaling
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w, a, b, h = ctx.saved_tensors
        dout = grad_out.contiguous()
        dx = torch.mm(dout, w) if ctx.needs_input_grad[0] else None
        dw = torch.mm(dout.T, x_2d) if ctx.needs_input_grad[1] else None
        da = db = None
        if a is not None and b is not None:
            dh, db = _lora_backward_single(dout, h, b, ctx.scaling, ctx.needs_input_grad[3])
            if ctx.needs_input_grad[2]:
                x_a = x_2d if x_2d.dtype == a.dtype else x_2d.to(a.dtype)
                dh_a = dh if dh.dtype == a.dtype else dh.to(a.dtype)
                da = torch.mm(dh_a.T, x_a)
            if dx is not None:
                dx.addmm_(
                    dh if dh.dtype == dx.dtype else dh.to(dx.dtype), a if a.dtype == dx.dtype else a.to(dx.dtype)
                )
        return dx, dw, da, db, None


class _SlidingInputProjections(torch.autograd.Function):
    """Collapses all 6 sliding-attention input projections (Q, K, V, Rel, Sink, Gate) and their 4 LoRA adapters into
    one autograd node, batching the 4 LoRA ``lora_A`` GEMMs (fwd, dA, and LoRA dx) and accumulating ``dx`` in place."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        w_r: torch.Tensor,
        w_sink: torch.Tensor,
        w_gate: torch.Tensor,
        a_q: torch.Tensor | None,
        b_q: torch.Tensor | None,
        a_k: torch.Tensor | None,
        b_k: torch.Tensor | None,
        a_v: torch.Tensor | None,
        b_v: torch.Tensor | None,
        a_r: torch.Tensor | None,
        b_r: torch.Tensor | None,
        scales: tuple[float, float, float, float],
    ):
        q = torch.mm(x_2d, w_q.T)
        k = torch.mm(x_2d, w_k.T)
        v = torch.mm(x_2d, w_v.T)
        r = torch.mm(x_2d, w_r.T)
        sink = torch.mm(x_2d, w_sink.T)
        gate = torch.mm(x_2d, w_gate.T)

        batched_a = (
            a_q is not None
            and a_k is not None
            and a_v is not None
            and a_r is not None
            and a_q.dtype == a_k.dtype == a_v.dtype == a_r.dtype
        )
        if batched_a:
            ranks = (a_q.shape[0], a_k.shape[0], a_v.shape[0], a_r.shape[0])
            a_cat = torch.cat((a_q, a_k, a_v, a_r), dim=0)
            x_a = x_2d if x_2d.dtype == a_cat.dtype else x_2d.to(a_cat.dtype)
            h_cat = torch.mm(x_a, a_cat.T)
            h_q, h_k, h_v, h_r = h_cat.split(ranks, dim=-1)
            _add_lora_out(q, h_q, b_q, scales[0])
            _add_lora_out(k, h_k, b_k, scales[1])
            _add_lora_out(v, h_v, b_v, scales[2])
            _add_lora_out(r, h_r, b_r, scales[3])
            ctx.save_for_backward(x_2d, w_q, w_k, w_v, w_r, w_sink, w_gate, a_cat, h_cat, b_q, b_k, b_v, b_r)
            ctx.meta = (True, scales, ranks)
        else:
            hs = []
            for out_t, a_t, b_t, sc in (
                (q, a_q, b_q, scales[0]),
                (k, a_k, b_k, scales[1]),
                (v, a_v, b_v, scales[2]),
                (r, a_r, b_r, scales[3]),
            ):
                if a_t is not None and b_t is not None:
                    x_a = x_2d if x_2d.dtype == a_t.dtype else x_2d.to(a_t.dtype)
                    h_t = torch.mm(x_a, a_t.T)
                    _add_lora_out(out_t, h_t, b_t, sc)
                    hs.append(h_t)
                else:
                    hs.append(None)
            ctx.save_for_backward(
                x_2d, w_q, w_k, w_v, w_r, w_sink, w_gate, a_q, b_q, a_k, b_k, a_v, b_v, a_r, b_r, *hs
            )
            ctx.meta = (False, scales, ())
        return q, k, v, r, sink, gate

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk, dv, dr, dsink, dgate):
        batched_a, scales, ranks = ctx.meta
        dq, dk, dv, dr, dsink, dgate = (
            dq.contiguous(),
            dk.contiguous(),
            dv.contiguous(),
            dr.contiguous(),
            dsink.contiguous(),
            dgate.contiguous(),
        )
        saved = ctx.saved_tensors
        x_2d, w_q, w_k, w_v, w_r, w_sink, w_gate = saved[:7]
        need = ctx.needs_input_grad

        dx = None
        if need[0]:
            dx = torch.mm(dq, w_q)
            dx.addmm_(dk, w_k)
            dx.addmm_(dv, w_v)
            dx.addmm_(dr, w_r)
            dx.addmm_(dsink, w_sink)
            dx.addmm_(dgate, w_gate)

        dw_q = torch.mm(dq.T, x_2d) if need[1] else None
        dw_k = torch.mm(dk.T, x_2d) if need[2] else None
        dw_v = torch.mm(dv.T, x_2d) if need[3] else None
        dw_r = torch.mm(dr.T, x_2d) if need[4] else None
        dw_sink = torch.mm(dsink.T, x_2d) if need[5] else None
        dw_gate = torch.mm(dgate.T, x_2d) if need[6] else None

        if batched_a:
            a_cat, h_cat, b_q, b_k, b_v, b_r = saved[7:]
            h_q, h_k, h_v, h_r = h_cat.split(ranks, dim=-1)
            dh_q, db_q = _lora_backward_single(dq, h_q, b_q, scales[0], need[8])
            dh_k, db_k = _lora_backward_single(dk, h_k, b_k, scales[1], need[10])
            dh_v, db_v = _lora_backward_single(dv, h_v, b_v, scales[2], need[12])
            dh_r, db_r = _lora_backward_single(dr, h_r, b_r, scales[3], need[14])

            dh_cat = torch.cat(
                (
                    dh_q if dh_q.dtype == a_cat.dtype else dh_q.to(a_cat.dtype),
                    dh_k if dh_k.dtype == a_cat.dtype else dh_k.to(a_cat.dtype),
                    dh_v if dh_v.dtype == a_cat.dtype else dh_v.to(a_cat.dtype),
                    dh_r if dh_r.dtype == a_cat.dtype else dh_r.to(a_cat.dtype),
                ),
                dim=-1,
            )
            if need[7] or need[9] or need[11] or need[13]:
                x_a = x_2d if x_2d.dtype == a_cat.dtype else x_2d.to(a_cat.dtype)
                da_all = torch.mm(dh_cat.T, x_a).split(ranks, dim=0)
                da_q = da_all[0] if need[7] else None
                da_k = da_all[1] if need[9] else None
                da_v = da_all[2] if need[11] else None
                da_r = da_all[3] if need[13] else None
            else:
                da_q = da_k = da_v = da_r = None
            if dx is not None:
                dx.addmm_(
                    dh_cat if dh_cat.dtype == dx.dtype else dh_cat.to(dx.dtype),
                    a_cat if a_cat.dtype == dx.dtype else a_cat.to(dx.dtype),
                )
        else:
            a_q, b_q, a_k, b_k, a_v, b_v, a_r, b_r, h_q, h_k, h_v, h_r = saved[7:]
            da_list, db_list = [], []
            for d_out, a_t, b_t, h_t, sc, need_a, need_b in (
                (dq, a_q, b_q, h_q, scales[0], need[7], need[8]),
                (dk, a_k, b_k, h_k, scales[1], need[9], need[10]),
                (dv, a_v, b_v, h_v, scales[2], need[11], need[12]),
                (dr, a_r, b_r, h_r, scales[3], need[13], need[14]),
            ):
                if a_t is not None and b_t is not None:
                    dh_t, db_t = _lora_backward_single(d_out, h_t, b_t, sc, need_b)
                    da_t = None
                    if need_a:
                        x_a = x_2d if x_2d.dtype == a_t.dtype else x_2d.to(a_t.dtype)
                        da_t = torch.mm((dh_t if dh_t.dtype == a_t.dtype else dh_t.to(a_t.dtype)).T, x_a)
                    if dx is not None:
                        dx.addmm_(
                            dh_t if dh_t.dtype == dx.dtype else dh_t.to(dx.dtype),
                            a_t if a_t.dtype == dx.dtype else a_t.to(dx.dtype),
                        )
                    da_list.append(da_t)
                    db_list.append(db_t)
                else:
                    da_list.append(None)
                    db_list.append(None)
            da_q, da_k, da_v, da_r = da_list
            db_q, db_k, db_v, db_r = db_list

        return (
            dx,
            dw_q,
            dw_k,
            dw_v,
            dw_r,
            dw_sink,
            dw_gate,
            da_q,
            db_q,
            da_k,
            db_k,
            da_v,
            db_v,
            da_r,
            db_r,
            None,
        )


class _FullQProjections(torch.autograd.Function):
    """Collapses Q-input projections (Q, Rel, Sink, Gate) and their 2 LoRA adapters."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        w_q: torch.Tensor,
        w_r: torch.Tensor,
        w_sink: torch.Tensor,
        w_gate: torch.Tensor,
        a_q: torch.Tensor | None,
        b_q: torch.Tensor | None,
        a_r: torch.Tensor | None,
        b_r: torch.Tensor | None,
        scales: tuple[float, float],
    ):
        q = torch.mm(x_2d, w_q.T)
        r = torch.mm(x_2d, w_r.T)
        sink = torch.mm(x_2d, w_sink.T)
        gate = torch.mm(x_2d, w_gate.T)

        batched_a = a_q is not None and a_r is not None and a_q.dtype == a_r.dtype
        if batched_a:
            ranks = (a_q.shape[0], a_r.shape[0])
            a_cat = torch.cat((a_q, a_r), dim=0)
            x_a = x_2d if x_2d.dtype == a_cat.dtype else x_2d.to(a_cat.dtype)
            h_cat = torch.mm(x_a, a_cat.T)
            h_q, h_r = h_cat.split(ranks, dim=-1)
            _add_lora_out(q, h_q, b_q, scales[0])
            _add_lora_out(r, h_r, b_r, scales[1])
            ctx.save_for_backward(x_2d, w_q, w_r, w_sink, w_gate, a_cat, h_cat, b_q, b_r)
            ctx.meta = (True, scales, ranks)
        else:
            h_q = h_r = None
            if a_q is not None and b_q is not None:
                x_a = x_2d if x_2d.dtype == a_q.dtype else x_2d.to(a_q.dtype)
                h_q = torch.mm(x_a, a_q.T)
                _add_lora_out(q, h_q, b_q, scales[0])
            if a_r is not None and b_r is not None:
                x_a = x_2d if x_2d.dtype == a_r.dtype else x_2d.to(a_r.dtype)
                h_r = torch.mm(x_a, a_r.T)
                _add_lora_out(r, h_r, b_r, scales[1])
            ctx.save_for_backward(x_2d, w_q, w_r, w_sink, w_gate, a_q, b_q, a_r, b_r, h_q, h_r)
            ctx.meta = (False, scales, ())
        return q, r, sink, gate

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dr, dsink, dgate):
        batched_a, scales, ranks = ctx.meta
        dq, dr, dsink, dgate = dq.contiguous(), dr.contiguous(), dsink.contiguous(), dgate.contiguous()
        saved = ctx.saved_tensors
        x_2d, w_q, w_r, w_sink, w_gate = saved[:5]
        need = ctx.needs_input_grad

        dx = None
        if need[0]:
            dx = torch.mm(dq, w_q)
            dx.addmm_(dr, w_r)
            dx.addmm_(dsink, w_sink)
            dx.addmm_(dgate, w_gate)

        dw_q = torch.mm(dq.T, x_2d) if need[1] else None
        dw_r = torch.mm(dr.T, x_2d) if need[2] else None
        dw_sink = torch.mm(dsink.T, x_2d) if need[3] else None
        dw_gate = torch.mm(dgate.T, x_2d) if need[4] else None

        if batched_a:
            a_cat, h_cat, b_q, b_r = saved[5:]
            h_q, h_r = h_cat.split(ranks, dim=-1)
            dh_q, db_q = _lora_backward_single(dq, h_q, b_q, scales[0], need[6])
            dh_r, db_r = _lora_backward_single(dr, h_r, b_r, scales[1], need[8])
            dh_cat = torch.cat(
                (
                    dh_q if dh_q.dtype == a_cat.dtype else dh_q.to(a_cat.dtype),
                    dh_r if dh_r.dtype == a_cat.dtype else dh_r.to(a_cat.dtype),
                ),
                dim=-1,
            )
            if need[5] or need[7]:
                x_a = x_2d if x_2d.dtype == a_cat.dtype else x_2d.to(a_cat.dtype)
                da_all = torch.mm(dh_cat.T, x_a).split(ranks, dim=0)
                da_q = da_all[0] if need[5] else None
                da_r = da_all[1] if need[7] else None
            else:
                da_q = da_r = None
            if dx is not None:
                dx.addmm_(
                    dh_cat if dh_cat.dtype == dx.dtype else dh_cat.to(dx.dtype),
                    a_cat if a_cat.dtype == dx.dtype else a_cat.to(dx.dtype),
                )
        else:
            a_q, b_q, a_r, b_r, h_q, h_r = saved[5:]
            da_q = db_q = da_r = db_r = None
            if a_q is not None and b_q is not None:
                dh_q, db_q = _lora_backward_single(dq, h_q, b_q, scales[0], need[6])
                if need[5]:
                    x_a = x_2d if x_2d.dtype == a_q.dtype else x_2d.to(a_q.dtype)
                    da_q = torch.mm((dh_q if dh_q.dtype == a_q.dtype else dh_q.to(a_q.dtype)).T, x_a)
                if dx is not None:
                    dx.addmm_(
                        dh_q if dh_q.dtype == dx.dtype else dh_q.to(dx.dtype),
                        a_q if a_q.dtype == dx.dtype else a_q.to(dx.dtype),
                    )
            if a_r is not None and b_r is not None:
                dh_r, db_r = _lora_backward_single(dr, h_r, b_r, scales[1], need[8])
                if need[7]:
                    x_a = x_2d if x_2d.dtype == a_r.dtype else x_2d.to(a_r.dtype)
                    da_r = torch.mm((dh_r if dh_r.dtype == a_r.dtype else dh_r.to(a_r.dtype)).T, x_a)
                if dx is not None:
                    dx.addmm_(
                        dh_r if dh_r.dtype == dx.dtype else dh_r.to(dx.dtype),
                        a_r if a_r.dtype == dx.dtype else a_r.to(dx.dtype),
                    )
        return dx, dw_q, dw_r, dw_sink, dw_gate, da_q, db_q, da_r, db_r, None


class _FullKVProjections(torch.autograd.Function):
    """Collapses full-attention K (or V) linear + LoRA + dynamic conv ``weight_proj`` into one autograd node."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        w_kv: torch.Tensor,
        w_dyn: torch.Tensor,
        a_kv: torch.Tensor | None,
        b_kv: torch.Tensor | None,
        scaling: float,
    ):
        kv = torch.mm(x_2d, w_kv.T)
        dyn = torch.mm(x_2d, w_dyn.T)
        h_kv = None
        if a_kv is not None and b_kv is not None:
            x_a = x_2d if x_2d.dtype == a_kv.dtype else x_2d.to(a_kv.dtype)
            h_kv = torch.mm(x_a, a_kv.T)
            _add_lora_out(kv, h_kv, b_kv, scaling)
        ctx.save_for_backward(x_2d, w_kv, w_dyn, a_kv, b_kv, h_kv)
        ctx.scaling = scaling
        return kv, dyn

    @staticmethod
    @once_differentiable
    def backward(ctx, dkv, ddyn):
        x_2d, w_kv, w_dyn, a_kv, b_kv, h_kv = ctx.saved_tensors
        dkv, ddyn = dkv.contiguous(), ddyn.contiguous()
        need = ctx.needs_input_grad
        dx = None
        if need[0]:
            dx = torch.mm(dkv, w_kv)
            dx.addmm_(ddyn, w_dyn)
        dw_kv = torch.mm(dkv.T, x_2d) if need[1] else None
        dw_dyn = torch.mm(ddyn.T, x_2d) if need[2] else None
        da_kv = db_kv = None
        if a_kv is not None and b_kv is not None:
            dh, db_kv = _lora_backward_single(dkv, h_kv, b_kv, ctx.scaling, need[4])
            if need[3]:
                x_a = x_2d if x_2d.dtype == a_kv.dtype else x_2d.to(a_kv.dtype)
                da_kv = torch.mm((dh if dh.dtype == a_kv.dtype else dh.to(a_kv.dtype)).T, x_a)
            if dx is not None:
                dx.addmm_(
                    dh if dh.dtype == dx.dtype else dh.to(dx.dtype),
                    a_kv if a_kv.dtype == dx.dtype else a_kv.to(dx.dtype),
                )
        return dx, dw_kv, dw_dyn, da_kv, db_kv, None


# ---------------------------------------------------------------------------
# Fast decoder-layer execution (all 6 Inkling-2 & Inkling-2-Mini classes)
# ---------------------------------------------------------------------------


def _rms_norm_cast(x: torch.Tensor, ln_mod: nn.Module, out_dtype: torch.dtype) -> torch.Tensor:
    return rms_norm_cast(x, ln_mod.weight, ln_mod.variance_epsilon, out_dtype)


def _packed_pos_1d(position_ids: torch.Tensor | None, batch_size: int) -> torch.Tensor | None:
    """1D ``position_ids`` when packed documents restart on a ``[1, T]`` row, ``None`` for single-document rows."""
    if position_ids is None or position_ids.dim() != 2:
        return None
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    if not restarts:
        return None
    if position_ids.shape[0] != 1:
        raise ValueError(
            f"position_ids of shape {tuple(position_ids.shape)} restart inside a row: the short convolutions stop "
            "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
        )
    if batch_size != 1:
        raise ValueError(
            f"A batch of {batch_size} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return position_ids[0]


def try_fast_decoder_layer_forward(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    *,
    messages: torch.Tensor | None = None,
    messages_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    cache,
    kwargs: dict,
) -> torch.Tensor | None:
    """Run Inkling 2 / Inkling-2-Mini's collapsed decoder layer when ``HALO_INKLING2_FAST_PATH=1`` and preconditions
    hold; returns ``None`` to signal stock fallback."""
    if (
        not inkling2_fast_path_enabled()
        or not hidden_states.is_cuda
        or hidden_states.dtype == torch.float64
        or cache is not None
        or conv_mask is not None
        or layer.self_attn.config._attn_implementation != INKLING2_RELATIVE_FLEX
        or kwargs.get("output_attentions", False)
    ):
        return None
    if relative_distance is not None and relative_distance.shape[-2] != relative_distance.shape[-1]:
        return None
    plan = _get_layer_plan(layer)
    if plan is None:
        return None

    q_t = _extract_linear_tensors(plan.q_slot)
    k_t = _extract_linear_tensors(plan.k_slot)
    v_t = _extract_linear_tensors(plan.v_slot)
    r_t = _extract_linear_tensors(plan.r_slot)
    sink_t = _extract_linear_tensors(plan.sink_slot)
    gate_t = _extract_linear_tensors(plan.gate_slot)
    o_t = _extract_linear_tensors(plan.o_slot)
    if q_t is None or k_t is None or v_t is None or r_t is None or sink_t is None or gate_t is None or o_t is None:
        return None

    if plan.is_full:
        k_dyn_t = _extract_linear_tensors(plan.k_dyn_slot)
        v_dyn_t = _extract_linear_tensors(plan.v_dyn_slot)
        if k_dyn_t is None or v_dyn_t is None or k_dyn_t[1] is not None or v_dyn_t[1] is not None:
            return None

    has_msg = messages_tuple is not None or messages is not None
    if has_msg:
        if not plan.is_loop:
            return None
        if messages_tuple is not None:
            q_msg, k_msg, v_msg, mlp_msg = messages_tuple
        else:
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)

    batch, seq_len, hidden = hidden_states.shape
    dtype = hidden_states.dtype
    position_ids = kwargs.get("position_ids")
    pos_1d = _packed_pos_1d(position_ids, batch)
    attn = layer.self_attn
    block_residual = hidden_states

    if plan.is_full:
        if layer.attention_input is None:
            q_h = k_h = v_h = hidden_states
        else:
            q_h, k_h, v_h = block_attention_residual(
                block_states, hidden_states, layer.attention_input.query, plan.attn_res_eps
            )
        if has_msg:
            q_h = _run_message_gate(layer.q_message_gate, q_h, q_msg)
            k_h = _run_message_gate(layer.k_message_gate, k_h, k_msg)
            v_h = _run_message_gate(layer.v_message_gate, v_h, v_msg)

        qx = _rms_norm_cast(q_h, layer.q_input_layernorm, dtype).reshape(batch * seq_len, hidden)
        kx = _rms_norm_cast(k_h, layer.k_input_layernorm, dtype).reshape(batch * seq_len, hidden)
        vx = _rms_norm_cast(v_h, layer.v_input_layernorm, dtype).reshape(batch * seq_len, hidden)

        q_flat, r_flat, sink_flat, gate_flat = _FullQProjections.apply(
            qx, q_t[0], r_t[0], sink_t[0], gate_t[0], q_t[1], q_t[2], r_t[1], r_t[2], (q_t[3], r_t[3])
        )
        k_flat, k_dyn_flat = _FullKVProjections.apply(kx, k_t[0], k_dyn_t[0], k_t[1], k_t[2], k_t[3])
        v_flat, v_dyn_flat = _FullKVProjections.apply(vx, v_t[0], v_dyn_t[0], v_t[1], v_t[2], v_t[3])

        q = scaled_l2_clip(
            q_flat.view(batch, seq_len, plan.num_heads, plan.head_dim),
            attn.q_proj.norm.scale,
            plan.qk_clip,
            position_ids=position_ids,
            log_scaling_alpha=plan.log_alpha,
            log_scaling_n_floor=plan.log_n_floor,
            transpose_bhtd=True,
        )
        k_conv = dynamic_short_conv4(
            k_flat.view(batch, seq_len, plan.kv_heads * plan.head_dim),
            k_dyn_flat.view(batch, seq_len, plan.kv_heads * _CONV_KERNEL_SIZE),
            attn.k_proj.sconv.static_weight,
            plan.kv_heads,
            position_ids_1d=pos_1d,
        )
        k = scaled_l2_clip(
            k_conv.view(batch, seq_len, plan.kv_heads, plan.head_dim), None, plan.qk_clip, transpose_bhtd=True
        )
        v_conv = dynamic_short_conv4(
            v_flat.view(batch, seq_len, plan.kv_heads * plan.head_dim),
            v_dyn_flat.view(batch, seq_len, plan.kv_heads * _CONV_KERNEL_SIZE),
            attn.v_proj.sconv.static_weight,
            plan.kv_heads,
            position_ids_1d=pos_1d,
        )
        v = unweighted_rms_norm_transpose(v_conv.view(batch, seq_len, plan.kv_heads, plan.head_dim), plan.v_norm_eps)
        r = scaled_l2_clip(
            r_flat.view(batch, seq_len, plan.num_heads, plan.d_rel),
            attn.relative_position_bias.norm.scale,
            plan.rel_clip,
            position_ids=position_ids,
            log_scaling_alpha=plan.log_alpha,
            log_scaling_n_floor=plan.log_n_floor,
            transpose_bhtd=False,
        )
    else:
        if layer.attention_input is not None:
            attn_in = block_attention_residual(
                block_states, hidden_states, layer.attention_input.query, plan.attn_res_eps
            )[0]
        else:
            attn_in = hidden_states
        if has_msg:
            q_h = _run_message_gate(layer.q_message_gate, attn_in, q_msg)
            k_h = _run_message_gate(layer.k_message_gate, attn_in, k_msg)
            v_h = _run_message_gate(layer.v_message_gate, attn_in, v_msg)
            qx = _rms_norm_cast(q_h, layer.input_layernorm, dtype).reshape(batch * seq_len, hidden)
            kx = _rms_norm_cast(k_h, layer.input_layernorm, dtype).reshape(batch * seq_len, hidden)
            vx = _rms_norm_cast(v_h, layer.input_layernorm, dtype).reshape(batch * seq_len, hidden)
            q_flat, r_flat, sink_flat, gate_flat = _FullQProjections.apply(
                qx, q_t[0], r_t[0], sink_t[0], gate_t[0], q_t[1], q_t[2], r_t[1], r_t[2], (q_t[3], r_t[3])
            )
            k_flat = _DirectLoraLinear.apply(kx, k_t[0], k_t[1], k_t[2], k_t[3])
            v_flat = _DirectLoraLinear.apply(vx, v_t[0], v_t[1], v_t[2], v_t[3])
        else:
            x_2d = _rms_norm_cast(attn_in, layer.input_layernorm, dtype).reshape(batch * seq_len, hidden)
            q_flat, k_flat, v_flat, r_flat, sink_flat, gate_flat = _SlidingInputProjections.apply(
                x_2d,
                q_t[0],
                k_t[0],
                v_t[0],
                r_t[0],
                sink_t[0],
                gate_t[0],
                q_t[1],
                q_t[2],
                k_t[1],
                k_t[2],
                v_t[1],
                v_t[2],
                r_t[1],
                r_t[2],
                (q_t[3], k_t[3], v_t[3], r_t[3]),
            )
        q = scaled_l2_clip(
            q_flat.view(batch, seq_len, plan.num_heads, plan.head_dim),
            attn.q_proj.norm.scale,
            plan.qk_clip,
            transpose_bhtd=True,
        )
        k_conv = short_conv4_residual(
            k_flat.view(batch, seq_len, plan.kv_heads * plan.head_dim),
            attn.k_proj.sconv.conv1d.weight.squeeze(1),
            position_ids_1d=pos_1d,
        )
        k = scaled_l2_clip(
            k_conv.view(batch, seq_len, plan.kv_heads, plan.head_dim), None, plan.qk_clip, transpose_bhtd=True
        )
        v_conv = short_conv4_residual(
            v_flat.view(batch, seq_len, plan.kv_heads * plan.head_dim),
            attn.v_proj.sconv.conv1d.weight.squeeze(1),
            position_ids_1d=pos_1d,
        )
        v = unweighted_rms_norm_transpose(v_conv.view(batch, seq_len, plan.kv_heads, plan.head_dim), plan.v_norm_eps)
        r = scaled_l2_clip(
            r_flat.view(batch, seq_len, plan.num_heads, plan.d_rel),
            attn.relative_position_bias.norm.scale,
            plan.rel_clip,
            transpose_bhtd=False,
        )

    r_proj = attn.relative_position_bias.proj
    if r_proj.dtype != r.dtype:
        r_proj = r_proj.to(r.dtype)
    rel_logits = torch.matmul(r, r_proj).transpose(1, 2)

    flex_out, lse = inkling2_relative_flex_raw(
        q, k, v, attention_mask, plan.scaling, plan.sliding_window, rel_logits, position_ids
    )
    attn_gated = sink_gate_transpose(
        flex_out,
        lse,
        sink_flat.view(batch, seq_len, plan.num_heads),
        gate_flat.view(batch, seq_len, plan.num_heads * plan.head_dim),
    )
    attn_out = _DirectLoraLinear.apply(
        attn_gated.view(batch * seq_len, plan.num_heads * plan.head_dim), o_t[0], o_t[1], o_t[2], o_t[3]
    ).view(batch, seq_len, hidden)

    post_attn_w = layer.post_attention_convolution.conv1d.weight.squeeze(1)
    round_bf16 = dtype == torch.bfloat16
    if plan.is_block_boundary:
        residual = short_conv4_residual(
            attn_out, post_attn_w, position_ids_1d=pos_1d, out_dtype=torch.float32, round_conv_bf16=round_bf16
        )
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = short_conv4_residual(
            attn_out,
            post_attn_w,
            residual=block_residual,
            position_ids_1d=pos_1d,
            out_dtype=torch.float32,
            round_conv_bf16=round_bf16,
        )

    mlp_in = block_attention_residual(block_states, residual, layer.mlp_input.query, plan.mlp_res_eps)[0]
    if has_msg:
        mlp_in = _run_message_gate(layer.mlp_message_gate, mlp_in, mlp_msg)
    mlp_out = _run_mlp(layer, _rms_norm_cast(mlp_in, layer.post_attention_layernorm, dtype))
    post_mlp_w = layer.post_mlp_convolution.conv1d.weight.squeeze(1)
    return short_conv4_residual(
        mlp_out,
        post_mlp_w,
        residual=residual,
        position_ids_1d=pos_1d,
        out_dtype=dtype,
        round_conv_bf16=round_bf16,
    )


# ---------------------------------------------------------------------------
# Zero-sync input classification & dynamic per-call checkpoint relaxation
# ---------------------------------------------------------------------------


def monotonic_position_ids(length: int, device: torch.device) -> torch.Tensor:
    """Cached ``[1, length]`` int64 ``arange`` pre-stamped as plain-causal and restart-free (zero device syncs)."""
    key = (int(length), torch.device(device))
    cached = _monotonic_position_cache.get(key)
    if cached is not None:
        _monotonic_position_cache.move_to_end(key)
        return cached
    tensor = torch.arange(length, device=key[1], dtype=torch.long).unsqueeze(0)
    setattr(tensor, _MONOTONIC_POSITIONS_ATTR, True)
    setattr(tensor, _PLAIN_CAUSAL_ATTR, True)
    setattr(tensor, _RESTARTS_ATTR, False)
    setattr(tensor, _CROSSING_TAPS_ATTR, {})
    _monotonic_position_cache[key] = tensor
    while len(_monotonic_position_cache) > _MAX_MONOTONIC_CACHE:
        _monotonic_position_cache.popitem(last=False)
    return tensor


def clear_fast_path_caches() -> None:
    """Drop cached monotonic position tensors (for tests)."""
    _monotonic_position_cache.clear()


def classify_unpadded_monotonic_inputs(
    attention_mask: torch.Tensor | dict[str, torch.Tensor | None] | None,
    position_ids: torch.Tensor | None,
    seq_len: int,
    device: torch.device,
) -> tuple[bool, bool, torch.Tensor | dict[str, torch.Tensor | None] | None, torch.Tensor]:
    """Resolve ``(unpadded, monotonic, resolved_attention_mask, resolved_position_ids)`` once per forward."""
    if attention_mask is None:
        unpadded = True
        resolved_mask: Any = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
    elif isinstance(attention_mask, dict):
        unpadded = all(value is None for value in attention_mask.values())
        resolved_mask = attention_mask
    elif (
        isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 2 and attention_mask.shape[-1] == seq_len
    ):
        cached_unpadded = getattr(attention_mask, _UNPADDED_MASK_ATTR, None)
        if cached_unpadded is None:
            cached_unpadded = bool(attention_mask.all())
            setattr(attention_mask, _UNPADDED_MASK_ATTR, cached_unpadded)
        unpadded = cached_unpadded
        resolved_mask = (
            {"full_attention": None, "sliding_attention": None, "linear_attention": None}
            if unpadded
            else attention_mask
        )
    else:
        unpadded = False
        resolved_mask = attention_mask

    if position_ids is None:
        return unpadded, True, resolved_mask, monotonic_position_ids(seq_len, device)

    cached_mono = getattr(position_ids, _MONOTONIC_POSITIONS_ATTR, None)
    if cached_mono is None:
        if position_ids.dim() == 2 and position_ids.shape[-1] == seq_len:
            ref = monotonic_position_ids(seq_len, position_ids.device)
            cached_mono = bool((position_ids == ref).all())
        else:
            cached_mono = False
        setattr(position_ids, _MONOTONIC_POSITIONS_ATTR, cached_mono)
        if cached_mono:
            setattr(position_ids, _PLAIN_CAUSAL_ATTR, True)
            setattr(position_ids, _RESTARTS_ATTR, False)

    if cached_mono:
        return unpadded, True, resolved_mask, monotonic_position_ids(seq_len, position_ids.device)
    return unpadded, False, resolved_mask, position_ids


def _call_schedule_entries(config) -> list[tuple[int, int]]:
    """Ordered ``(layer_idx, pass_idx)`` list for all logical calls of ``Inkling2LoopTextModel``."""
    loop_start = config.loop_layer_index_start
    loop_end = config.loop_layer_index_end
    entries = [(i, 0) for i in range(loop_start)]
    for loop_idx in range(config.loop_num_passes):
        entries.extend((i, loop_idx) for i in range(loop_start, loop_end))
    entries.extend((i, 0) for i in range(loop_end, config.num_hidden_layers))
    return entries


def _estimate_call_activation_bytes(
    layer: nn.Module, batch: int, seq_len: int, hidden: int, elem_bytes: int, pass_idx: int, dtype: torch.dtype
) -> int:
    """Conservative upper bound (with 1.35x allocator headroom) on saved activation bytes of one uncheckpointed call."""
    n_tok = batch * seq_len
    plan = _get_layer_plan(layer)
    if plan is not None:
        attn_b = n_tok * (
            plan.num_heads * plan.rel_extent * elem_bytes
            + 5 * plan.num_heads * plan.head_dim * elem_bytes
            + 6 * plan.kv_heads * plan.head_dim * elem_bytes
            + 6 * hidden * 4
        )
    else:
        attn_b = n_tok * 32 * hidden * 4
    mlp = layer.mlp
    if _can_run_collapsed_ep1_moe(mlp, dtype):
        inter = mlp.down_proj.shape[1]
        moe_b = n_tok * (mlp.top_k * 2 * inter * elem_bytes + mlp.top_k * 64)
    else:
        inter = mlp.down_proj.shape[1] if hasattr(mlp, "down_proj") else hidden
        top_k = getattr(mlp, "top_k", 8)
        moe_b = n_tok * (top_k * (6 * inter * 4 + 3 * hidden * elem_bytes))
    loop_b = n_tok * (7 * hidden * 4) if pass_idx >= 1 else 0
    return int(1.35 * (attn_b + moe_b + loop_b))


def resolve_dynamic_gc_schedule(
    backbone: nn.Module,
    batch: int,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[tuple[bool, ...], bool]:
    """Per-call ``(checkpoint_flags, graph_headroom_ok)`` for ``Inkling2LoopTextModel``. Relaxes checkpointing on as
    many calls as safely fit free CUDA VRAM (single-GPU, no layer/mlp hooks), never mutating layer flags."""
    entries = _call_schedule_entries(backbone.config)
    grad_active = backbone.training and torch.is_grad_enabled()
    default_flags = tuple(
        bool(backbone.layers[layer_idx].gradient_checkpointing and grad_active) for layer_idx, _ in entries
    )
    if not grad_active or device.type != "cuda" or is_multi_rank_run():
        return default_flags, (not any(default_flags))
    if any(_has_hooks(layer) or _has_hooks(layer.mlp) for layer in backbone.layers):
        return default_flags, False

    cache: OrderedDict[tuple[Any, ...], tuple[tuple[bool, ...], bool]] | None = getattr(backbone, _GC_CACHE_ATTR, None)
    if cache is None:
        cache = OrderedDict()
        setattr(backbone, _GC_CACHE_ATTR, cache)
    key = (batch, seq_len, dtype, default_flags)
    if key in cache:
        cache.move_to_end(key)
        return cache[key]

    hidden = backbone.config.hidden_size
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    call_bytes = [
        _estimate_call_activation_bytes(
            backbone.layers[layer_idx], batch, seq_len, hidden, elem_bytes, pass_idx, dtype
        )
        for layer_idx, pass_idx in entries
    ]
    free_cuda, total_cuda = torch.cuda.mem_get_info(device)
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    usable_free = free_cuda + cached_free
    trainable_bytes = sum(p.numel() * p.element_size() for p in backbone.parameters() if p.requires_grad)
    any_unstepped = any(p.requires_grad and p.grad is None for p in backbone.parameters())
    opt_reserve = (3 * trainable_bytes) if any_unstepped else 0
    head_ws = 1024 * 1024 * 1024
    safety = max(int(0.20 * total_cuda), 2 * 1024**3) + 2 * max(call_bytes, default=0) + head_ws + opt_reserve
    budget = max(0, usable_free - safety)

    if not any(default_flags):
        total_act = sum(call_bytes)
        graph_ok = (usable_free - total_act - safety) >= int(0.10 * total_cuda)
        result = (default_flags, graph_ok)
    else:
        ckpt = list(default_flags)
        candidates = [idx for idx, flag in enumerate(ckpt) if flag]
        candidates.sort(key=lambda idx: (call_bytes[idx], idx))
        used = sum(call_bytes[idx] for idx, flag in enumerate(ckpt) if not flag)
        for idx in candidates:
            if used + call_bytes[idx] <= budget:
                ckpt[idx] = False
                used += call_bytes[idx]
        flags_t = tuple(ckpt)
        graph_ok = (not any(flags_t)) and ((usable_free - used - safety) >= int(0.10 * total_cuda))
        result = (flags_t, graph_ok)

    cache[key] = result
    while len(cache) > _MAX_GC_CACHE:
        cache.popitem(last=False)
    return result


# ---------------------------------------------------------------------------
# Whole-backbone paired (fwd_graph, bwd_graph) CUDA Graph capture & replay
# ---------------------------------------------------------------------------


def _blocking_hook(backbone: nn.Module) -> str | None:
    outside = {id(backbone)}
    embed = getattr(backbone, "embed_tokens", None)
    if isinstance(embed, nn.Module):
        outside.add(id(embed))
    for name, module in backbone.named_modules():
        for attr in _BLOCKING_HOOK_ATTRS:
            hooks = getattr(module, attr, None)
            if not hooks or (id(module) in outside and attr in _AROUND_FORWARD_HOOK_ATTRS):
                continue
            hook = next(iter(hooks.values()))
            label = getattr(hook, "__qualname__", None) or getattr(getattr(hook, "func", None), "__qualname__", None)
            return f"{name or 'the backbone'}: {attr} {label or type(hook).__name__}"
    return None


def backbone_graph_refusal(
    backbone: nn.Module,
    inputs_embeds: torch.Tensor,
    *,
    unpadded: bool,
    monotonic: bool,
    all_uncheckpointed: bool,
    graph_headroom_ok: bool,
    kwargs: dict[str, Any],
) -> str | None:
    """Why paired forward/backward CUDA Graph capture does not run for this call, or ``None``."""
    if not inputs_embeds.is_cuda:
        return "inputs_embeds is not on CUDA"
    if is_multi_rank_run():
        return "multi-rank distributed run"
    if not backbone.training or not torch.is_grad_enabled():
        return "not in grad-enabled training mode"
    if torch.compiler.is_compiling():
        return "inside torch.compile trace"
    if not unpadded or not monotonic:
        return "batch has padding or packed document restarts"
    if not all_uncheckpointed:
        return "at least one layer call is checkpointed"
    if not graph_headroom_ok:
        return "insufficient free VRAM headroom for private graph pool"
    for key in _GRAPH_UNSUPPORTED_KWARGS:
        if kwargs.get(key):
            return f"call requests {key}"
    for module in backbone.modules():
        if isinstance(module, nn.Dropout) and module.p > 0.0:
            return f"active dropout p={module.p}"
    for idx, layer in enumerate(getattr(backbone, "layers", ())):
        if not _is_sync_free_grouped_mlp(layer.mlp, inputs_embeds.dtype):
            return f"layers.{idx}.mlp is not collapsed sync-free EP1 MoE"
    if hook := _blocking_hook(backbone):
        return f"blocking hook on {hook}"
    if any(type(p).__name__ == "DTensor" for p in backbone.parameters()):
        return "sharded DTensor parameter inside backbone"
    if not any(p.requires_grad for p in backbone.parameters()):
        return "no trainable parameters inside backbone"
    return None


@dataclass
class _GraphSlot:
    signature: tuple[Any, ...]
    trainable_params: tuple[nn.Parameter, ...]
    embeds_requires_grad: bool
    warmup_seen: int = 0
    captured: bool = False
    stream: torch.cuda.Stream | None = None
    pool: Any = None
    fwd_graph: torch.cuda.CUDAGraph | None = None
    bwd_graph: torch.cuda.CUDAGraph | None = None
    static_embeds: torch.Tensor | None = None
    static_hidden: torch.Tensor | None = None
    static_grad_hidden: torch.Tensor | None = None
    static_grad_embeds: torch.Tensor | None = None
    static_param_grads: tuple[torch.Tensor, ...] = ()


def _detach_aliasing_param_grads(slot: _GraphSlot) -> None:
    """Clone any ``param.grad`` still aliasing ``slot.static_param_grads`` before replay overwrites the private pool."""
    for param, static_grad in zip(slot.trainable_params, slot.static_param_grads, strict=True):
        if param.grad is not None and param.grad.data_ptr() == static_grad.data_ptr():
            param.grad = param.grad.clone()


class _GraphedBackboneReplayFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, slot: _GraphSlot, inputs_embeds: torch.Tensor, *trainable_params: torch.Tensor):
        # Detach any micro-step grads aliasing the shared pool before fwd_graph.replay() touches pool memory.
        _detach_aliasing_param_grads(slot)
        slot.static_embeds.detach().copy_(inputs_embeds.detach())
        slot.fwd_graph.replay()
        ctx.slot = slot
        return slot.static_hidden.detach().clone()

    @staticmethod
    def backward(ctx, grad_hidden: torch.Tensor):
        slot: _GraphSlot = ctx.slot
        _detach_aliasing_param_grads(slot)
        slot.static_grad_hidden.detach().copy_(grad_hidden.detach())
        slot.bwd_graph.replay()
        return (
            None,
            slot.static_grad_embeds.clone() if slot.embeds_requires_grad else None,
            *slot.static_param_grads,
        )


class _BackboneGraphCache:
    """Paired forward/backward CUDA Graph lifecycle with warmup, capture, replay, and automatic eager fallback."""

    def __init__(self, warmup_calls: int = _DEFAULT_GRAPH_WARMUP_CALLS) -> None:
        self.warmup_calls = warmup_calls
        self._slot: _GraphSlot | None = None
        self._declined: set[tuple[Any, ...]] = set()
        self._logged_refusals: set[str] = set()

    def _log_once(self, reason: str) -> None:
        if reason not in self._logged_refusals:
            self._logged_refusals.add(reason)
            logger.info("Inkling-2 fast-path CUDA Graph declined (%s); running eager fast path.", reason)

    def release(self) -> None:
        if self._slot is not None:
            self._slot = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _decline_signature(self, signature: tuple[Any, ...], reason: str) -> None:
        self._declined.add(signature)
        if self._slot is not None and self._slot.signature == signature:
            self._slot = None
        self._log_once(reason)
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    def run_checked(
        self,
        raw_forward: Callable[[torch.Tensor], MoeModelOutputWithPast],
        inputs_embeds: torch.Tensor,
        trainable_params: tuple[nn.Parameter, ...],
    ) -> MoeModelOutputWithPast:
        signature = (
            tuple(inputs_embeds.shape),
            inputs_embeds.dtype,
            inputs_embeds.device,
            inputs_embeds.requires_grad,
            tuple(p.data_ptr() for p in trainable_params),
        )
        if signature in self._declined:
            return raw_forward(inputs_embeds)

        if self._slot is None or self._slot.signature != signature:
            if self._slot is not None:
                self._slot = None
                gc.collect()
                torch.cuda.empty_cache()
            self._slot = _GraphSlot(
                signature=signature,
                trainable_params=trainable_params,
                embeds_requires_grad=inputs_embeds.requires_grad,
            )

        slot = self._slot
        if slot.captured:
            hidden = _GraphedBackboneReplayFn.apply(slot, inputs_embeds, *trainable_params)
            return MoeModelOutputWithPast(last_hidden_state=hidden, cache=None)

        if slot.warmup_seen < self.warmup_calls:
            slot.warmup_seen += 1
            return raw_forward(inputs_embeds)

        try:
            gc.collect()
            torch.cuda.synchronize()
            capture_stream = torch.cuda.Stream(device=inputs_embeds.device)
            # Warm both forward and backward on capture_stream via autograd.grad (matches make_graphed_callables).
            with torch.cuda.stream(capture_stream):
                warm_embeds = inputs_embeds.detach().clone().requires_grad_(slot.embeds_requires_grad)
                warm_targets = (warm_embeds, *trainable_params) if slot.embeds_requires_grad else trainable_params
                for _ in range(_CAPTURE_WARMUP_ITERS):
                    warm_hidden = raw_forward(warm_embeds).last_hidden_state
                    warm_grads = torch.autograd.grad(
                        warm_hidden, warm_targets, torch.ones_like(warm_hidden), only_inputs=True, allow_unused=True
                    )
                    del warm_hidden, warm_grads
                del warm_embeds
            torch.cuda.synchronize()

            pool = torch.cuda.graphs.graph_pool_handle()
            static_embeds = inputs_embeds.detach().clone().requires_grad_(slot.embeds_requires_grad)
            fwd_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(fwd_graph, pool=pool, stream=capture_stream):
                static_hidden = raw_forward(static_embeds).last_hidden_state

            static_grad_hidden = torch.empty_like(static_hidden)
            capture_targets = (static_embeds, *trainable_params) if slot.embeds_requires_grad else trainable_params
            bwd_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bwd_graph, pool=pool, stream=capture_stream):
                raw_grads = torch.autograd.grad(
                    static_hidden, capture_targets, static_grad_hidden, only_inputs=True, allow_unused=True
                )
                static_grads = tuple(
                    g if g is not None else torch.zeros_like(target)
                    for g, target in zip(raw_grads, capture_targets, strict=True)
                )
            torch.cuda.synchronize()

            slot.stream = capture_stream
            slot.pool = pool
            slot.fwd_graph = fwd_graph
            slot.bwd_graph = bwd_graph
            slot.static_embeds = static_embeds
            slot.static_hidden = static_hidden.detach()
            slot.static_grad_hidden = static_grad_hidden
            if slot.embeds_requires_grad:
                slot.static_grad_embeds = static_grads[0]
                slot.static_param_grads = static_grads[1:]
            else:
                slot.static_grad_embeds = None
                slot.static_param_grads = static_grads
            slot.captured = True
            hidden = _GraphedBackboneReplayFn.apply(slot, inputs_embeds, *trainable_params)
            return MoeModelOutputWithPast(last_hidden_state=hidden, cache=None)
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            self._decline_signature(signature, f"CUDA Graph capture failed: {exc}")
            return raw_forward(inputs_embeds)


def get_backbone_graph_cache(backbone: nn.Module) -> _BackboneGraphCache:
    cache = getattr(backbone, _GRAPH_CACHE_ATTR, None)
    if cache is None:
        cache = _BackboneGraphCache()
        setattr(backbone, _GRAPH_CACHE_ATTR, cache)
    return cache


# ---------------------------------------------------------------------------
# Fast Inkling2LoopTextModel.forward
# ---------------------------------------------------------------------------


def _make_reentrant_grad_input(hidden_states: torch.Tensor, layer: nn.Module) -> torch.Tensor:
    if hidden_states.requires_grad:
        return hidden_states
    if any(p.requires_grad for p in layer.parameters()):
        return hidden_states.detach().requires_grad_()
    return hidden_states


def try_fast_loop_text_model_forward(
    backbone: nn.Module,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | dict[str, torch.Tensor | None] | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    kwargs: dict[str, Any] | None = None,
) -> MoeModelOutputWithPast | None:
    """Fast ``Inkling2LoopTextModel.forward`` with zero-sync mask/position setup, deferred checkpointed message
    attention residuals, dynamic per-call GC relaxation, and optional paired CUDA Graph capture."""
    kwargs = kwargs or {}
    if (
        not inkling2_fast_path_enabled()
        or getattr(backbone.config, "_attn_implementation", None) != INKLING2_RELATIVE_FLEX
        or cache is not None
        or use_cache
        or (input_ids is None) ^ (inputs_embeds is not None)
        or kwargs.get("output_hidden_states")
        or kwargs.get("output_attentions")
        or kwargs.get("output_router_logits")
        or getattr(backbone.config, "output_hidden_states", False)
        or getattr(backbone.config, "output_attentions", False)
        or getattr(backbone.config, "output_router_logits", False)
        or _has_hooks(backbone.final_input)
        or _has_hooks(backbone.norm)
        or _has_hooks(backbone.message_input)
    ):
        return None

    probe = inputs_embeds if inputs_embeds is not None else input_ids
    if not probe.is_cuda:
        return None
    if inputs_embeds is None:
        if backbone.embed_tokens.weight.dtype == torch.float64:
            return None
        inputs_embeds = backbone.embed_tokens(input_ids)
    if inputs_embeds.dtype == torch.float64:
        return None

    batch, seq_len, _ = inputs_embeds.shape
    device = inputs_embeds.device
    unpadded, monotonic, resolved_mask, resolved_pos = classify_unpadded_monotonic_inputs(
        attention_mask, position_ids, seq_len, device
    )
    if isinstance(resolved_mask, dict):
        causal_mask_mapping = resolved_mask
    else:
        mask_kwargs = {
            "config": backbone.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": resolved_mask,
            "cache": None,
            "position_ids": resolved_pos,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }

    graph_cache = get_backbone_graph_cache(backbone)
    if graph_cache._slot is not None and graph_cache._slot.signature[0] != tuple(inputs_embeds.shape):
        graph_cache.release()

    zero_dist = torch.zeros((), dtype=torch.long, device=device).expand(seq_len, seq_len)
    checkpoint_flags, graph_headroom_ok = resolve_dynamic_gc_schedule(
        backbone, batch, seq_len, inputs_embeds.dtype, device
    )

    loop_start = backbone.config.loop_layer_index_start
    loop_end = backbone.config.loop_layer_index_end
    num_loop_layers = loop_end - loop_start
    msg_eps = float(backbone.message_input.norm.eps)
    final_eps = float(backbone.final_input.norm.eps)
    conv_mask = causal_mask_mapping["linear_attention"]
    extra_kwargs = {**kwargs, "position_ids": resolved_pos}

    def _run_backbone(embeds: torch.Tensor) -> MoeModelOutputWithPast:
        hidden_states = embeds
        block_states = embeds.new_zeros(*embeds.shape[:-1], 0, embeds.shape[-1])
        call_idx = 0

        def _exec_layer(
            decoder_layer: nn.Module,
            h_in: torch.Tensor,
            bs_in: torch.Tensor,
            *,
            ckpt: bool,
            cache_offset: int = 0,
            deferred_msg: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        ) -> torch.Tensor:
            attn_mask = causal_mask_mapping[decoder_layer.attention_type]
            layer_kwargs = extra_kwargs if cache_offset == 0 else {**extra_kwargs, "cache_offset": cache_offset}
            can_fast = (
                conv_mask is None
                and decoder_layer.self_attn.config._attn_implementation == INKLING2_RELATIVE_FLEX
                and _get_layer_plan(decoder_layer) is not None
                and not _has_hooks(decoder_layer)
            )
            if not ckpt:
                if can_fast:
                    msg_t = (
                        block_attention_residual(deferred_msg[0], deferred_msg[1], deferred_msg[2], msg_eps)
                        if deferred_msg is not None
                        else None
                    )
                    out = try_fast_decoder_layer_forward(
                        decoder_layer,
                        h_in,
                        bs_in,
                        messages_tuple=msg_t,
                        attention_mask=attn_mask,
                        relative_distance=zero_dist,
                        conv_mask=conv_mask,
                        cache=None,
                        kwargs=layer_kwargs,
                    )
                    if out is not None:
                        return out
                if deferred_msg is not None:
                    msgs = torch.stack(
                        block_attention_residual(deferred_msg[0], deferred_msg[1], deferred_msg[2], msg_eps), dim=-2
                    )
                    return decoder_layer(
                        h_in,
                        bs_in,
                        msgs,
                        attention_mask=attn_mask,
                        relative_distance=zero_dist,
                        conv_mask=conv_mask,
                        cache=None,
                        **layer_kwargs,
                    )
                return decoder_layer(
                    h_in,
                    bs_in,
                    attention_mask=attn_mask,
                    relative_distance=zero_dist,
                    conv_mask=conv_mask,
                    cache=None,
                    **layer_kwargs,
                )

            # Checkpointed call: defer message_input inside the checkpoint frame to drop 29 GB of messages at 32k.
            if deferred_msg is not None:
                if can_fast and getattr(decoder_layer, "_gradient_checkpointing_func", None) is not None:
                    prev_bs, prev_h, msg_q = deferred_msg
                    h_arg = _make_reentrant_grad_input(h_in, decoder_layer)

                    def _ckpt_loop_fn(h_c, bs_c, p_bs_c, p_h_c, mq_c):
                        msgs_t = block_attention_residual(p_bs_c, p_h_c, mq_c, msg_eps)
                        res = try_fast_decoder_layer_forward(
                            decoder_layer,
                            h_c,
                            bs_c,
                            messages_tuple=msgs_t,
                            attention_mask=attn_mask,
                            relative_distance=zero_dist,
                            conv_mask=conv_mask,
                            cache=None,
                            kwargs=layer_kwargs,
                        )
                        if res is None:
                            raise RuntimeError("fast decoder layer returned None inside deferred checkpoint")
                        return res

                    return decoder_layer._gradient_checkpointing_func(
                        _ckpt_loop_fn, h_arg, bs_in, prev_bs, prev_h, msg_q
                    )
                msgs = torch.stack(
                    block_attention_residual(deferred_msg[0], deferred_msg[1], deferred_msg[2], msg_eps), dim=-2
                )
                return decoder_layer(
                    h_in,
                    bs_in,
                    msgs,
                    attention_mask=attn_mask,
                    relative_distance=zero_dist,
                    conv_mask=conv_mask,
                    cache=None,
                    **layer_kwargs,
                )

            return decoder_layer(
                h_in,
                bs_in,
                attention_mask=attn_mask,
                relative_distance=zero_dist,
                conv_mask=conv_mask,
                cache=None,
                **layer_kwargs,
            )

        for decoder_layer in backbone.layers[:loop_start]:
            new_h = _exec_layer(decoder_layer, hidden_states, block_states, ckpt=checkpoint_flags[call_idx])
            call_idx += 1
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h

        pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
        num_pre_loop_blocks = pre_loop_block_states.shape[-2]

        for decoder_layer in backbone.layers[loop_start:loop_end]:
            new_h = _exec_layer(decoder_layer, hidden_states, block_states, ckpt=checkpoint_flags[call_idx])
            call_idx += 1
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h

        for loop_idx in range(1, backbone.config.loop_num_passes):
            previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
            previous_hidden_states = hidden_states
            hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
            cache_offset = backbone.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
            for loop_layer_idx, decoder_layer in enumerate(backbone.layers[loop_start:loop_end]):
                msg_q = backbone.message_input.query[loop_layer_idx]
                new_h = _exec_layer(
                    decoder_layer,
                    hidden_states,
                    block_states,
                    ckpt=checkpoint_flags[call_idx],
                    cache_offset=cache_offset,
                    deferred_msg=(previous_block_states, previous_hidden_states, msg_q),
                )
                call_idx += 1
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
                hidden_states = new_h

        for decoder_layer in backbone.layers[loop_end:]:
            new_h = _exec_layer(decoder_layer, hidden_states, block_states, ckpt=checkpoint_flags[call_idx])
            call_idx += 1
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h

        hidden_states = block_attention_residual(block_states, hidden_states, backbone.final_input.query, final_eps)[0]
        hidden_states = _rms_norm_cast(hidden_states, backbone.norm, embeds.dtype)
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=None)

    refusal = backbone_graph_refusal(
        backbone,
        inputs_embeds,
        unpadded=unpadded,
        monotonic=monotonic,
        all_uncheckpointed=not any(checkpoint_flags),
        graph_headroom_ok=graph_headroom_ok,
        kwargs=kwargs,
    )
    if refusal is not None:
        graph_cache.release()
        graph_cache._log_once(refusal)
        return _run_backbone(inputs_embeds)

    trainable_params = tuple(p for p in backbone.parameters() if p.requires_grad)
    return graph_cache.run_checked(_run_backbone, inputs_embeds, trainable_params)


# ---------------------------------------------------------------------------
# Fast CausalLM / ConditionalGeneration forward (fused supervised head loss)
# ---------------------------------------------------------------------------


@functools.cache
def _with_token_accuracy(output_type: type) -> type:
    """Subclass ``output_type`` with a ``token_accuracy`` field so ``DistributedSFTTrainer`` skips ``entropy_from_logits``."""
    return make_dataclass(
        f"{output_type.__name__}WithTokenAccuracy",
        [("token_accuracy", torch.Tensor | None, field(default=None))],
        bases=(output_type,),
        namespace={"__module__": __name__},
    )


def _queue_count_to_host(mask: torch.Tensor) -> Callable[[], int]:
    """Queue async copy of ``mask.sum()`` to pinned host memory before backbone launches (zero GPU stall)."""
    count = mask.sum()
    if not count.is_cuda:
        return functools.partial(int, count)
    host = torch.empty((), dtype=count.dtype, pin_memory=True)
    host.copy_(count, non_blocking=True)
    copied = torch.cuda.Event()
    copied.record()

    def read() -> int:
        copied.synchronize()
        return int(host.item())

    return read


def try_fast_causal_lm_forward(
    model: nn.Module,
    *,
    is_conditional_generation: bool,
    labels: torch.LongTensor | None,
    logits_to_keep: int | torch.Tensor,
    model_kwargs: dict[str, Any],
    loss_kwargs: dict[str, Any],
) -> Inkling2LoopCausalLMOutputWithPast | None:
    """Supervised-only fused chunked softcapped CE + argmax over frozen ``lm_head``; returns ``None`` to fall back."""
    if not inkling2_fast_path_enabled() or labels is None or not model.training:
        return None
    return_dict = loss_kwargs.get("return_dict")
    if return_dict is None:
        return_dict = getattr(model.config, "return_dict", True)
    if (
        not return_dict
        or logits_to_keep != 0
        or model_kwargs.get("cache") is not None
        or model_kwargs.get("use_cache")
        or loss_kwargs.get("past_key_values") is not None
        or any(name in loss_kwargs for name in _NATIVE_LOSS_KWARGS)
        or model.loss_function is not ForCausalLMLoss
        or not _is_plain_frozen_linear(model.lm_head)
        or not model.lm_head.weight.is_cuda
    ):
        return None

    targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].reshape(-1)
    supervised = targets != LABEL_IGNORE_INDEX
    supervised_count = _queue_count_to_host(supervised)

    outputs = model.model(**model_kwargs)
    hidden = outputs.last_hidden_state
    count = supervised_count()
    extra = (
        {"image_outputs": outputs.image_outputs, "video_outputs": outputs.video_outputs}
        if is_conditional_generation
        else {}
    )
    if count == 0:
        logits = model.lm_head(hidden).float()
        if hasattr(model, "logit_softcap"):
            logits = model.logit_softcap(logits)
        loss = model.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **loss_kwargs)
        return Inkling2LoopCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            **extra,
        )

    hidden_2d = hidden.reshape(-1, hidden.size(-1))
    rows = torch.nonzero_static(supervised, size=count).squeeze(1).to(hidden.device)
    targets_dev = targets.to(hidden.device)
    denominator = loss_kwargs.get("num_items_in_batch")
    if denominator is None:
        denominator = count
    elif torch.is_tensor(denominator):
        denominator = denominator.to(hidden.device)
    scale = torch.ones((), dtype=torch.float32, device=hidden.device) / denominator
    softcap = float(model.logit_softcap.softcap) if hasattr(model, "logit_softcap") else 0.0
    loss_sum, correct = chunked_softcapped_ce_loss(
        hidden_2d, rows, targets_dev.index_select(0, rows), scale, model.lm_head.weight, softcap
    )
    out_cls = _with_token_accuracy(Inkling2LoopCausalLMOutputWithPast)
    return out_cls(
        loss=loss_sum / denominator,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
        token_accuracy=correct / max(count, 1),
        **extra,
    )


# ---------------------------------------------------------------------------
# Load-time kernel warmup
# ---------------------------------------------------------------------------


def warm_inkling2_fast_model(model: nn.Module) -> None:
    """Registered load-time warmup for Inkling 2 / Mini fused Triton kernels; no-op when switch is off or off CUDA."""
    if not inkling2_fast_path_enabled():
        return
    cfg = getattr(model, "config", None)
    text = getattr(cfg, "text_config", cfg)
    model_type = getattr(text, "model_type", None)
    if model_type not in ("inkling2_text", "inkling2_loop_text"):
        return
    first_param = next(model.parameters(), None)
    if first_param is None or first_param.device.type != "cuda":
        return
    dtype = first_param.dtype if first_param.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    per_block = max(1, int(getattr(text, "n_layers_per_attn_res_block", 6)))
    max_blocks = max(1, (int(getattr(text, "num_hidden_layers", 48)) + per_block - 1) // per_block)
    head_configs_set: set[tuple[int, int, int, int]] = {
        (int(text.num_attention_heads), int(text.num_key_value_heads), int(text.head_dim), int(text.d_rel))
    }
    if hasattr(text, "swa_num_attention_heads"):
        head_configs_set.add(
            (
                int(text.swa_num_attention_heads),
                int(text.swa_num_key_value_heads),
                int(text.swa_head_dim),
                int(text.d_rel),
            )
        )
    loop_gate_rank = int(getattr(text, "loop_gate_rank", 0)) if model_type == "inkling2_loop_text" else 0
    num_experts = int(getattr(text, "n_routed_experts", getattr(text, "num_local_experts", 0)))
    top_k = int(getattr(text, "num_experts_per_tok", 0))
    vocab_size = int(getattr(text, "unpadded_vocab_size", getattr(text, "vocab_size", 0)))
    final_softcap = float(getattr(text, "final_logit_softcapping", 0.0) or 0.0)
    warm_inkling2_fused_kernels(
        device=first_param.device,
        dtype=dtype,
        hidden_size=int(text.hidden_size),
        head_configs=tuple(sorted(head_configs_set)),
        moe_intermediate=int(text.moe_intermediate_size),
        max_blocks=max_blocks,
        loop_gate_rank=loop_gate_rank,
        num_experts=num_experts,
        top_k=top_k,
        vocab_size=vocab_size,
        final_softcap=final_softcap,
    )
