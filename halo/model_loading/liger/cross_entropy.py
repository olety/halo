"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import weakref
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.blockwise_fp8_sm90 import fp8_fused_linear_cross_entropy
from halo.kernels.exact_chunked_ce import exact_chunked_linear_ce, shift_causal_labels
from halo.kernels.logprobs import (
    LABEL_IGNORE_INDEX,
    LOGIT_CHUNK_ELEMENTS,
    chunked_token_sum,
    cross_entropy_sum,
    logit_chunk_rows,
)
from halo.kernels.nemotron_h_moe import nemotron_fp8_gemm_mode
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field, model_type_matches
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.nemotron_block_graph import nemotron_sync_graph_opt_enabled
from halo.models.nemotron_logit_headroom import causal_lm_headroom_scope, should_keep_bf16_logits
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
# 512 MiB logits cap (2048 rows at V=131072 bf16): hits power-of-2 cuBLAS M/K tiles across 8k-48k without the
# 1.5 GiB transient peak or cuBLAS slowdown measured at 4992-row chunks.
_NEMOTRON_CE_CHUNK_BYTES = 512 * 1024 * 1024
_async_count_buffers: weakref.WeakKeyDictionary[nn.Module, _AsyncCountBuffer] = weakref.WeakKeyDictionary()


class _AsyncCountBuffer:
    """Pinned scalar + CUDA event overlapping the supervised-row count D2H copy with the backbone forward."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.host_scalar = torch.empty((), dtype=torch.int64, pin_memory=True)
        self.ready_event = torch.cuda.Event(enable_timing=False)

    def prefetch(self, valid_mask: torch.Tensor) -> None:
        count_gpu = valid_mask.sum(dtype=torch.int64)
        self.host_scalar.copy_(count_gpu, non_blocking=True)
        self.ready_event.record(torch.cuda.current_stream(valid_mask.device))

    def read_count(self) -> int:
        self.ready_event.synchronize()
        return int(self.host_scalar.item())


def _prefetch_supervised_count(
    model: nn.Module, labels: torch.Tensor | None, shift_labels: torch.Tensor | None, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor | None, _AsyncCountBuffer | int] | None:
    """Schedule the supervised-token count before the backbone runs so the post-backbone head has zero pipeline stall."""
    if shift_labels is None:
        if labels is None:
            return None
        flat_targets = shift_causal_labels(labels, ignore_index=ignore_index).reshape(-1)
    else:
        flat_targets = shift_labels.reshape(-1)
    valid_mask = flat_targets != ignore_index
    if not flat_targets.is_cuda:
        return flat_targets, valid_mask, int(valid_mask.sum().item())
    buf = _async_count_buffers.get(model)
    if buf is None or buf.device != flat_targets.device:
        buf = _AsyncCountBuffer(flat_targets.device)
        _async_count_buffers[model] = buf
    buf.prefetch(valid_mask)
    return flat_targets, valid_mask, buf


def _resolve_prefetched_compaction(
    prefetched: tuple[torch.Tensor, torch.Tensor | None, _AsyncCountBuffer | int] | None,
    total_rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, int] | None:
    """Resolve a prefetched supervised count into ``(flat_targets, valid_idx, num_supervised)`` with zero GPU sync."""
    if prefetched is None:
        return None
    flat_targets, valid_mask, count_or_buf = prefetched
    if flat_targets.numel() != total_rows:
        return None
    num_supervised = count_or_buf if isinstance(count_or_buf, int) else count_or_buf.read_count()
    if flat_targets.device != device:
        flat_targets = flat_targets.to(device)
        valid_mask = None if valid_mask is None else valid_mask.to(device)
    valid_idx = None
    if 0 < num_supervised < total_rows and valid_mask is not None:
        valid_idx = torch.nonzero_static(valid_mask, size=num_supervised).squeeze(1)
    return flat_targets, valid_idx, num_supervised


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _supervised_rows(
    hidden_states: torch.Tensor, labels, shift_labels, hidden_size: int, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows of ``hidden_states`` a shifted label supervises, ``[N, hidden_size]``, with those labels, ``[N]``. The
    other rows add nothing to the loss or its gradients, so the head's GEMMs skip them. All rows when every row or no
    row is supervised (Liger's chunking divides by the row count). The shift is LigerForCausalLMLoss's own; counting
    the rows syncs the host once, as Liger's own count of them does."""
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    rows = hidden_states.reshape(-1, hidden_size)
    targets = shift_labels.reshape(-1).to(rows.device)
    supervised = (targets != ignore_index).nonzero().squeeze(1)
    if supervised.numel() in (0, targets.numel()):
        return rows, targets
    return rows.index_select(0, supervised), targets.index_select(0, supervised)


def _fused_loss_chunk_mem_const(rows: int, hidden_size: int) -> int:
    """Liger's ``chunk_mem_const`` for ``rows`` hidden states: its chunk holds about that many times rows x hidden_size
    logits, by default once, so a 131,072-token vocabulary over a 2,688-wide head splits 1,024 rows into 32 chunks that
    each re-read the head's weight and add into its gradient. This sizes a chunk to :data:`LOGIT_CHUNK_ELEMENTS`, the
    other chunked logit paths' budget, up to Liger's rounding of its chunk rows to a power of two."""
    return max(1, -(-LOGIT_CHUNK_ELEMENTS // max(rows * hidden_size, 1)))


def _fused_causal_lm_loss(
    model: nn.Module,
    transform,
    hidden_states: torch.Tensor,
    labels,
    shift_labels,
    kwargs: dict,
    prefetched: tuple[torch.Tensor, torch.Tensor | None, _AsyncCountBuffer | int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean would
    # normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
    hidden_size = model.lm_head.weight.shape[-1]
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    is_nemotron = model_type_matches(getattr(model, "config", None), "nemotron_h")
    standard_ce = (
        kwargs.get("ce_weight") is None
        and kwargs.get("weight") is None
        and not kwargs.get("return_z_loss", False)
        and not kwargs.get("use_token_scaling", False)
        and float(kwargs.get("lse_square_scale", 0.0)) == 0.0
        and float(kwargs.get("label_smoothing", 0.0)) == 0.0
    )
    fp8_mode = nemotron_fp8_gemm_mode()
    sync_opt = is_nemotron and nemotron_sync_graph_opt_enabled()
    resolved = (
        _resolve_prefetched_compaction(
            prefetched, fused_hidden_states.numel() // hidden_size, fused_hidden_states.device
        )
        if sync_opt
        else None
    )

    if sync_opt and fp8_mode == "off" and standard_ce:
        num_items_in_batch = kwargs.get("num_items_in_batch")
        reduction = kwargs.get("reduction", "mean")
        if num_items_in_batch is not None or reduction in ("mean", "sum"):
            eff_num_items = (
                num_items_in_batch if num_items_in_batch is not None else (1.0 if reduction == "sum" else None)
            )
            flat_targets_arg = resolved[0] if resolved is not None else shift_labels
            valid_idx_arg = resolved[1] if resolved is not None else None
            num_sup_arg = resolved[2] if resolved is not None else None
            return exact_chunked_linear_ce(
                fused_hidden_states,
                model.lm_head.weight,
                labels=None if flat_targets_arg is not None else labels,
                bias=None,
                shift_labels=flat_targets_arg,
                valid_idx=valid_idx_arg,
                num_supervised=num_sup_arg,
                num_items_in_batch=eff_num_items,
                ignore_index=ignore_index,
                softcap=kwargs.get("final_logit_softcapping", transform.softcap),
                return_token_accuracy=bool(kwargs.get("return_token_accuracy", False)),
                max_chunk_bytes=_NEMOTRON_CE_CHUNK_BYTES,
            )

    if resolved is not None:
        flat_targets, valid_idx, num_sup = resolved
        all_rows = fused_hidden_states.reshape(-1, hidden_size)
        if valid_idx is not None and 0 < num_sup < flat_targets.numel():
            rows, targets = all_rows.index_select(0, valid_idx), flat_targets.index_select(0, valid_idx)
        else:
            rows, targets = all_rows, flat_targets
    else:
        rows, targets = _supervised_rows(fused_hidden_states, labels, shift_labels, hidden_size, ignore_index)
    chunk_mem_const = _fused_loss_chunk_mem_const(rows.shape[0], hidden_size)
    if fp8_mode != "off" and is_nemotron and standard_ce:
        num_items_in_batch = kwargs.get("num_items_in_batch")
        reduction = "sum" if num_items_in_batch is not None else kwargs.get("reduction", "mean")
        softcap = kwargs.get("final_logit_softcapping", transform.softcap)
        fp8_res = fp8_fused_linear_cross_entropy(
            rows,
            model.lm_head.weight,
            targets,
            bias=None,
            ignore_index=ignore_index,
            reduction=reduction,
            softcap=softcap,
            accum_dtype=kwargs.get("accum_dtype"),
            chunk_mem_const=chunk_mem_const,
            mode=fp8_mode,
        )
        if fp8_res is not None:
            raw_loss, predicted = fp8_res
            if num_items_in_batch is not None:
                denom = (
                    num_items_in_batch.to(raw_loss.device)
                    if torch.is_tensor(num_items_in_batch)
                    else num_items_in_batch
                )
                loss = raw_loss / denom
            else:
                loss = raw_loss
            token_accuracy = (
                (predicted == targets).sum() / (targets != ignore_index).sum().clamp(min=1)
                if kwargs.get("return_token_accuracy", False)
                else None
            )
            return loss, token_accuracy
    result = LigerForCausalLMLoss(
        hidden_states=rows,
        lm_head_weight=model.lm_head.weight,
        labels=None,
        shift_labels=targets,
        hidden_size=hidden_size,
        chunk_mem_const=chunk_mem_const,
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        halo_all_attended = kwargs.pop("halo_all_attended", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        is_nemotron = model_type_matches(getattr(self, "config", None), "nemotron_h")
        sync_opt = is_nemotron and nemotron_sync_graph_opt_enabled()
        prefetched = (
            _prefetch_supervised_count(self, labels, shift_labels, kwargs.get("ignore_index", LABEL_IGNORE_INDEX))
            if sync_opt and skip_logits and isinstance(logits_to_keep, int) and logits_to_keep == 0
            else None
        )

        cache_name = resolve_cache_name(self.model.forward)
        model_fwd = getattr(type(self.model), "forward", None)
        can_consume_flag = getattr(model_fwd, "_halo_nemotron_fast", False) or getattr(
            model_fwd, "_halo_nemotron_fast_attn", False
        )
        model_extra = (
            {"halo_all_attended": halo_all_attended}
            if sync_opt and halo_all_attended is not None and can_consume_flag
            else {}
        )
        if is_nemotron:
            with causal_lm_headroom_scope(
                self,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                skip_logits=skip_logits,
                logits_to_keep=logits_to_keep,
                labels=labels,
                shift_labels=shift_labels,
                fp32_logits=fp32_logits,
            ):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **{cache_name: cache},
                    **model_extra,
                    **kwargs,
                )
        else:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **{cache_name: cache},
                **model_extra,
                **kwargs,
            )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs, prefetched=prefetched
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits and not (is_nemotron and should_keep_bf16_logits(self, logits, labels, shift_labels)):
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    lce_forward._halo_lce_forward = True
    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
