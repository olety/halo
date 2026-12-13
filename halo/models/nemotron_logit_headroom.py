"""Opt-in physical headroom budgeting and deferred per-chunk fp32 logit casting for Nemotron-H
(``HALO_NEMOTRON_LOGIT_HEADROOM``). Eliminates whole-plane fp32 logit materialization when downstream
loss kernels upcast per chunk and reserves device memory for downstream spilled layers, live non-PyTorch
arenas, and materialized logits before retaining single-pass first-pass graphs."""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.utils.deprecation import deprecate_kwarg

from halo.env import env_float, nemotron_logit_headroom_enabled
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.nemotron_h_compact_moe import estimate_compact_layer_bytes, estimate_spilled_moe_layer_bytes
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_nemotron_logit_headroom"
# Share of total device memory reserved for live allocations + downstream/head peak; the remainder stays
# free for CUDA caching allocator fragmentation and routing skew.
USABLE_HBM_FRACTION = 0.82
_DEFAULT_MEMORY_FRACTION = 0.6
_MIN_WORKSPACE_BYTES = 2 * 1024**3
_MIN_WORKSPACE_DEVICE_FRACTION = 0.08
_EP_PER_TOKEN_WORKSPACE_BYTES = 180 * 1024
_LOCAL_PER_TOKEN_WORKSPACE_BYTES = 96 * 1024
_MAX_CHUNK_RECOMPUTE_MARGIN_BYTES = 1024**3

_thread_state = threading.local()
_installed_originals: dict[type, Callable] = {}
_stats: dict[str, int] = {
    "bf16_logits_kept": 0,
    "precheck_spilled": 0,
    "postcheck_spilled": 0,
    "retained": 0,
}


@dataclass(frozen=True)
class LogitMaterialization:
    """Whether the enclosing CausalLM forward materializes a raw logits plane and its geometry."""

    materializes_logits: bool
    vocab_size: int
    logit_elem_bytes: int
    kept_tokens: int | None = None


@dataclass(frozen=True)
class HeadroomBudget:
    """Per-step physical memory budget for single-pass first-pass graph retention."""

    total_bytes: int
    non_torch_bytes: int
    workspace_bytes: int
    logits_reserve_bytes: int
    backbone_end_cap_bytes: int
    downstream_spilled_by_id: dict[int, int]


def get_nemotron_logit_headroom_stats() -> dict[str, int]:
    """Snapshot of headroom guard and deferred-logit counters."""
    return dict(_stats)


def reset_nemotron_logit_headroom_stats() -> None:
    """Reset headroom guard and deferred-logit counters to zero."""
    for key in _stats:
        _stats[key] = 0


def _logit_stack() -> list[LogitMaterialization]:
    stack = getattr(_thread_state, "logit_specs", None)
    if stack is None:
        stack = _thread_state.logit_specs = []
    return stack


def _budget_stack() -> list[HeadroomBudget]:
    stack = getattr(_thread_state, "budgets", None)
    if stack is None:
        stack = _thread_state.budgets = []
    return stack


def get_active_logit_materialization() -> LogitMaterialization | None:
    """Innermost active CausalLM logit-materialization declaration on this thread, or ``None``."""
    stack = getattr(_thread_state, "logit_specs", None)
    return stack[-1] if stack else None


def get_active_headroom_budget() -> HeadroomBudget | None:
    """Innermost active single-pass headroom budget on this thread, or ``None``."""
    stack = getattr(_thread_state, "budgets", None)
    return stack[-1] if stack else None


def should_keep_bf16_logits(
    model: nn.Module,
    logits: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
) -> bool:
    """Whether to defer whole-plane fp32 upcasting of ``logits`` during training when no internal loss runs.

    Downstream chunked log-prob kernels upcast each chunk to fp32 before ``log_softmax`` and cast chunk gradients
    back to bf16 before ``lm_head`` backward, keeping loss and parameter gradients bit-exact while halving logit
    and ``UnbindBackward0`` memory."""
    keep = (
        nemotron_logit_headroom_enabled()
        and model.training
        and torch.is_grad_enabled()
        and labels is None
        and shift_labels is None
        and logits.dtype == torch.bfloat16
    )
    if keep:
        _stats["bf16_logits_kept"] += 1
    return keep


def estimate_materialized_logits_reserve_bytes(tokens: int, vocab_size: int, logit_elem_bytes: int) -> int:
    """Peak live and backward-assembly HBM needed after the backbone when a ``[tokens, vocab_size]`` logits plane
    is materialized and consumed by chunked row-wise log-prob backward."""
    if tokens <= 0 or vocab_size <= 0 or logit_elem_bytes <= 0:
        return 0
    logit_plane = tokens * vocab_size * logit_elem_bytes
    chunk_margin = min(_MAX_CHUNK_RECOMPUTE_MARGIN_BYTES, logit_plane // 4)
    # Backward holds per-row grad slices (1x) while UnbindBackward0 stacks the contiguous plane (1x),
    # plus the forward plane (1x) across the row-wise recompute boundary; an fp32 upcast also frees a 0.5x bf16 hole.
    if logit_elem_bytes <= 2:
        return 3 * logit_plane + chunk_margin
    return (7 * logit_plane) // 2 + chunk_margin


def resolve_active_logits_reserve_bytes(tokens: int) -> int:
    """Deterministic rank-symmetric logit headroom reserve for the active CausalLM scope, or ``0`` when fused CE
    skips logit materialization or the switch is off."""
    if not nemotron_logit_headroom_enabled() or tokens <= 0:
        return 0
    spec = get_active_logit_materialization()
    if spec is None or not spec.materializes_logits:
        return 0
    eff_tokens = tokens if spec.kept_tokens is None else min(tokens, spec.kept_tokens)
    return estimate_materialized_logits_reserve_bytes(eff_tokens, spec.vocab_size, spec.logit_elem_bytes)


def estimate_mixer_graph_bytes(mixer: nn.Module, hidden_states: torch.Tensor) -> int:
    """Conservative retained first-pass autograd bytes for one Nemotron-H mixer from its live module geometry."""
    hidden = int(hidden_states.shape[-1]) if hidden_states.ndim >= 1 else 0
    tokens = hidden_states.numel() // max(1, hidden)
    if tokens <= 0 or hidden <= 0:
        return 0

    if isinstance(mixer, nemotron_modeling.NemotronHMamba2Mixer):
        num_heads = int(getattr(mixer, "num_heads", 0) or 0)
        head_dim = int(getattr(mixer, "head_dim", 0) or 0)
        state_size = int(getattr(mixer, "ssm_state_size", 0) or 0)
        n_groups = int(getattr(mixer, "n_groups", 0) or 0)
        chunk_size = max(1, int(getattr(mixer, "chunk_size", 128) or 128))
        d_inner = int(getattr(mixer, "intermediate_size", num_heads * head_dim) or 0)
        conv_dim = int(getattr(mixer, "conv_dim", d_inner + 2 * n_groups * state_size) or 0)
        in_proj = getattr(mixer, "in_proj", None)
        in_w = getattr(in_proj, "weight", None)
        in_dim = (
            int(in_w.shape[0])
            if isinstance(in_w, torch.Tensor) and in_w.ndim == 2
            else (d_inner + conv_dim + num_heads)
        )
        nchunks = (tokens + chunk_size - 1) // chunk_size
        # Upstream mixer retains in_proj, masked x/B/C, conv1d, fp32 scan out, gated norm, and fp32 states/cb.
        token_bytes = tokens * (2 * hidden + 2 * in_dim + 4 * conv_dim + 8 * d_inner + 8 * num_heads)
        chunk_bytes = nchunks * (4 * num_heads * head_dim * state_size + 4 * n_groups * chunk_size * chunk_size)
        return token_bytes + chunk_bytes

    if hasattr(mixer, "q_proj") and hasattr(mixer, "k_proj"):
        head_dim = int(getattr(mixer, "head_dim", 0) or 0)
        q_w = getattr(mixer.q_proj, "weight", None)
        k_w = getattr(mixer.k_proj, "weight", None)
        q_dim = int(q_w.shape[0]) if isinstance(q_w, torch.Tensor) and q_w.ndim == 2 else hidden
        kv_dim = int(k_w.shape[0]) if isinstance(k_w, torch.Tensor) and k_w.ndim == 2 else hidden
        num_heads = int(getattr(mixer, "num_heads", q_dim // max(1, head_dim)) or (q_dim // max(1, head_dim)))
        return tokens * (4 * hidden + 4 * q_dim + 4 * kv_dim + 4 * num_heads)

    if hasattr(mixer, "down_proj") and hasattr(mixer, "top_k"):
        return estimate_compact_layer_bytes(mixer, tokens, hidden, exact_ep_accounting=True)

    return tokens * hidden * 12


def _live_device_memory_bytes(device: torch.device) -> tuple[int, int]:
    """Read ``(total_bytes, non_torch_bytes)`` live from CUDA so post-growth arenas are reflected immediately."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    total = int(torch.cuda.get_device_properties(dev_idx).total_memory)
    free_dev, _ = torch.cuda.mem_get_info(dev_idx)
    reserved = int(torch.cuda.memory_reserved(dev_idx))
    non_torch = max(0, (total - int(free_dev)) - reserved)
    return total, non_torch


def build_headroom_budget(
    backbone: nn.Module,
    tokens: int,
    hidden_size: int,
    device: torch.device,
    *,
    total_memory_bytes: int | None = None,
    non_torch_bytes: int | None = None,
    memory_fraction: float | None = None,
    logit_spec: LogitMaterialization | None = None,
) -> HeadroomBudget:
    """Compute per-layer single-pass allocation caps reserving live non-PyTorch HBM, downstream spilled-layer
    floors (including DeepEP recompute caches), backward workspace, and materialized logit backward peak."""
    if total_memory_bytes is None or non_torch_bytes is None:
        live_total, live_non_torch = _live_device_memory_bytes(device)
        total_mem = live_total if total_memory_bytes is None else int(total_memory_bytes)
        non_torch = live_non_torch if non_torch_bytes is None else int(non_torch_bytes)
    else:
        total_mem = int(total_memory_bytes)
        non_torch = int(non_torch_bytes)

    layers = getattr(backbone, "layers", ())
    has_ep = False
    downstream_by_id: dict[int, int] = {}
    running_downstream = 0
    for layer in reversed(layers):
        downstream_by_id[id(layer)] = running_downstream
        mixer = getattr(layer, "mixer", None)
        if mixer is not None:
            downstream_by_id[id(mixer)] = running_downstream
        if getattr(layer, "block_type", None) == "moe" and int(getattr(mixer, "ep_size", 1)) > 1:
            has_ep = True
            spilled = estimate_spilled_moe_layer_bytes(mixer, tokens, hidden_size)
        else:
            spilled = tokens * hidden_size * 2
        running_downstream += spilled

    per_tok_ws = _EP_PER_TOKEN_WORKSPACE_BYTES if has_ep else _LOCAL_PER_TOKEN_WORKSPACE_BYTES
    min_ws = min(_MIN_WORKSPACE_BYTES, int(_MIN_WORKSPACE_DEVICE_FRACTION * total_mem))
    workspace_bytes = max(min_ws, tokens * per_tok_ws)

    spec = logit_spec if logit_spec is not None else get_active_logit_materialization()
    if spec is not None and spec.materializes_logits:
        eff_tokens = tokens if spec.kept_tokens is None else min(tokens, spec.kept_tokens)
        logits_reserve = estimate_materialized_logits_reserve_bytes(eff_tokens, spec.vocab_size, spec.logit_elem_bytes)
    else:
        logits_reserve = 0

    fraction = (
        env_float("HALO_NEMOTRON_SINGLE_PASS_MEMORY", _DEFAULT_MEMORY_FRACTION)
        if memory_fraction is None
        else float(memory_fraction)
    )
    physical_end_cap = int(total_mem * USABLE_HBM_FRACTION) - non_torch - workspace_bytes - logits_reserve
    fraction_end_cap = int(total_mem * fraction) - non_torch - workspace_bytes
    backbone_end_cap = max(0, min(physical_end_cap, fraction_end_cap))

    return HeadroomBudget(
        total_bytes=total_mem,
        non_torch_bytes=non_torch,
        workspace_bytes=workspace_bytes,
        logits_reserve_bytes=logits_reserve,
        backbone_end_cap_bytes=backbone_end_cap,
        downstream_spilled_by_id=downstream_by_id,
    )


def has_headroom_for_mixer(
    mixer: nn.Module,
    hidden_states: torch.Tensor,
    *,
    include_estimate: bool,
    allocated_bytes: int | None = None,
) -> bool:
    """Whether retaining ``mixer``'s first-pass autograd graph fits inside the active physical headroom budget.

    Called both before entering ``torch.enable_grad()`` (with ``include_estimate=True``, preventing build-then-discard
    memory spikes and allocator fragmentation) and after building the graph (with ``include_estimate=False``)."""
    budget = get_active_headroom_budget()
    if hidden_states.device.type != "cuda" and allocated_bytes is None:
        return True

    alloc = int(torch.cuda.memory_allocated(hidden_states.device)) if allocated_bytes is None else int(allocated_bytes)

    est = estimate_mixer_graph_bytes(mixer, hidden_states) if include_estimate else 0
    if budget is None:
        total_mem, non_torch = _live_device_memory_bytes(hidden_states.device)
        fraction = env_float("HALO_NEMOTRON_SINGLE_PASS_MEMORY", _DEFAULT_MEMORY_FRACTION)
        hidden = int(hidden_states.shape[-1]) if hidden_states.ndim >= 1 else 0
        tokens = hidden_states.numel() // max(1, hidden)
        min_ws = min(_MIN_WORKSPACE_BYTES, int(_MIN_WORKSPACE_DEVICE_FRACTION * total_mem))
        workspace = max(min_ws, tokens * _LOCAL_PER_TOKEN_WORKSPACE_BYTES)
        cap = max(0, int(total_mem * min(fraction, USABLE_HBM_FRACTION)) - non_torch - workspace)
    else:
        downstream = budget.downstream_spilled_by_id.get(id(mixer), 0)
        cap = max(0, budget.backbone_end_cap_bytes - downstream)

    fits = (alloc + est) <= cap
    if not fits:
        if include_estimate:
            _stats["precheck_spilled"] += 1
        else:
            _stats["postcheck_spilled"] += 1
    elif not include_estimate:
        _stats["retained"] += 1
    return fits


def _resolve_input_geometry(
    backbone: nn.Module,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
) -> tuple[int, int, int, torch.device] | None:
    """Extract ``(batch, seq_len, hidden_size, device)`` from CausalLM/backbone inputs, or ``None`` if unavailable."""
    if inputs_embeds is not None:
        if inputs_embeds.ndim < 2:
            return None
        batch = int(inputs_embeds.shape[0])
        seq_len = int(inputs_embeds.shape[1])
        hidden = int(inputs_embeds.shape[-1])
        return batch, seq_len, hidden, inputs_embeds.device
    if input_ids is not None:
        if input_ids.ndim < 2:
            return None
        batch = int(input_ids.shape[0])
        seq_len = int(input_ids.shape[1])
        cfg = getattr(backbone, "config", None)
        hidden = int(getattr(cfg, "hidden_size", 0) or 0)
        return batch, seq_len, hidden, input_ids.device
    return None


def _resolve_kept_tokens(batch: int, seq_len: int, logits_to_keep: int | torch.Tensor) -> int:
    if isinstance(logits_to_keep, int):
        return batch * (min(seq_len, logits_to_keep) if logits_to_keep > 0 else seq_len)
    if isinstance(logits_to_keep, torch.Tensor):
        return batch * int(logits_to_keep.numel())
    return batch * seq_len


def _head_output_dtype(model: nn.Module, inputs_embeds: torch.Tensor | None) -> torch.dtype:
    lm_head = getattr(model, "lm_head", None)
    weight = getattr(lm_head, "weight", None)
    if isinstance(weight, torch.Tensor):
        return weight.dtype
    if inputs_embeds is not None:
        return inputs_embeds.dtype
    return torch.bfloat16


@contextlib.contextmanager
def causal_lm_headroom_scope(
    model: nn.Module,
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    skip_logits: bool,
    logits_to_keep: int | torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    fp32_logits: bool,
) -> Iterator[None]:
    """Publish the enclosing CausalLM's logit-materialization state and per-step headroom budget to the backbone."""
    if not nemotron_logit_headroom_enabled():
        yield
        return

    backbone = getattr(model, "model", None)
    cfg = getattr(model, "config", None)
    vocab_size = int(getattr(cfg, "vocab_size", 0) or 0)
    geom = _resolve_input_geometry(backbone if backbone is not None else model, input_ids, inputs_embeds)

    head_dtype = _head_output_dtype(model, inputs_embeds)
    will_defer_bf16 = (
        not skip_logits
        and model.training
        and torch.is_grad_enabled()
        and labels is None
        and shift_labels is None
        and head_dtype == torch.bfloat16
    )
    logit_elem_bytes = 2 if (will_defer_bf16 or not fp32_logits) else 4
    kept_tokens = _resolve_kept_tokens(geom[0], geom[1], logits_to_keep) if geom is not None else None
    spec = LogitMaterialization(
        materializes_logits=not skip_logits,
        vocab_size=vocab_size,
        logit_elem_bytes=logit_elem_bytes,
        kept_tokens=kept_tokens,
    )

    lstack = _logit_stack()
    lstack.append(spec)
    pushed_budget = False
    if (
        backbone is not None
        and geom is not None
        and model.training
        and torch.is_grad_enabled()
        and geom[3].type == "cuda"
        and geom[2] > 0
    ):
        batch, seq_len, hidden, device = geom
        budget = build_headroom_budget(backbone, batch * seq_len, hidden, device, logit_spec=spec)
        _budget_stack().append(budget)
        pushed_budget = True
    try:
        yield
    finally:
        if pushed_budget:
            _budget_stack().pop()
        lstack.pop()


@contextlib.contextmanager
def backbone_headroom_scope(
    backbone: nn.Module,
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
) -> Iterator[None]:
    """Ensure a per-step headroom budget is active for a direct backbone forward when no CausalLM scope is present."""
    if not nemotron_logit_headroom_enabled() or get_active_headroom_budget() is not None:
        yield
        return
    if not (backbone.training and torch.is_grad_enabled()):
        yield
        return
    geom = _resolve_input_geometry(backbone, input_ids, inputs_embeds)
    if geom is None or geom[3].type != "cuda" or geom[2] <= 0:
        yield
        return
    batch, seq_len, hidden, device = geom
    budget = build_headroom_budget(backbone, batch * seq_len, hidden, device)
    bstack = _budget_stack()
    bstack.append(budget)
    try:
        yield
    finally:
        bstack.pop()


def install_nemotron_logit_headroom() -> None:
    """Idempotently wrap upstream ``NemotronHForCausalLM.forward`` (when not already replaced by Liger's
    ``lce_forward``) so ``use_liger_kernel=False`` runs also publish headroom scopes and defer whole-plane fp32
    logit casting during raw-logit training."""
    causal_cls = nemotron_modeling.NemotronHForCausalLM
    current = causal_cls.forward
    if getattr(current, _PATCHED_ATTR, False) or getattr(current, "_halo_lce_forward", False):
        return

    verify_upstream_parameters(
        current,
        (
            "self",
            "input_ids",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "kwargs",
        ),
        "install_nemotron_logit_headroom",
    )
    _installed_originals[causal_cls] = current

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @functools.wraps(current)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        original = _installed_originals[causal_cls]
        if not nemotron_logit_headroom_enabled():
            return original(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        shift_labels = kwargs.get("shift_labels")
        want_cache = bool(use_cache) if use_cache is not None else bool(getattr(self.config, "use_cache", False))
        can_defer = (
            self.training
            and torch.is_grad_enabled()
            and labels is None
            and shift_labels is None
            and not want_cache
            and cache is None
            and kwargs.get("return_dict") is not False
        )
        with causal_lm_headroom_scope(
            self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            skip_logits=False,
            logits_to_keep=logits_to_keep,
            labels=labels,
            shift_labels=shift_labels,
            fp32_logits=True,
        ):
            if not can_defer:
                return original(
                    self,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                    **kwargs,
                )
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
            hidden_states = outputs[0]
            slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            hidden_states = hidden_states[:, slice_indices, :]
            logits = self.lm_head(hidden_states)
            if not should_keep_bf16_logits(self, logits, labels, shift_labels):
                logits = logits.float()
            return MoeCausalLMOutputWithPast(
                loss=None,
                logits=logits,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                router_logits=outputs.router_logits,
            )

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(causal_cls, forward)
    if is_global_main_process():
        logger.info(
            "Enabled HALO_NEMOTRON_LOGIT_HEADROOM: deferred per-chunk fp32 logits and physical headroom budgeting"
        )
