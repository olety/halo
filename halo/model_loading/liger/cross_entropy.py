"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import CrossEntropyOutput, liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.env import env_flag, gptoss_fixed_step_fast_enabled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
# `0` hands the fused causal-LM loss every row of the hidden state, prompt rows included (see causal_lm_loss).
SUPERVISED_ROWS_ENV = "HALO_SUPERVISED_ROWS_LOSS"
# A fused-loss chunk holds at least about this many logits (2 GiB in bf16): every chunk adds its head gradient into the
# whole [vocab, hidden] fp32 accumulator, so at GptOss's 201,088 x 2,880 a chunk of 128 rows costs 4.6 GB of traffic.
HEAD_CHUNK_ELEMENTS = 1 << 30
# Active precomputed (ref_tensor, ref_version, supervised_idx, supervised_targets, total_targets, is_shift_labels)
# transferred asynchronously alongside the batch under HALO_GPTOSS_FIXED_STEP_FAST=1.
_precomputed_supervised_state: tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, int, bool] | None = None


@contextmanager
def precomputed_supervised_rows(
    ref_tensor: torch.Tensor | None,
    supervised_idx: torch.Tensor | None,
    supervised_targets: torch.Tensor | None,
    total_targets: int,
    *,
    is_shift_labels: bool,
):
    """Supply host-precomputed supervised row indices and targets for the active step, removing the mid-forward
    ``nonzero()`` host sync inside :func:`supervised_rows_causal_lm_loss`."""
    global _precomputed_supervised_state
    prev = _precomputed_supervised_state
    if (
        isinstance(ref_tensor, torch.Tensor)
        and isinstance(supervised_idx, torch.Tensor)
        and isinstance(supervised_targets, torch.Tensor)
        and total_targets > 0
    ):
        _precomputed_supervised_state = (
            ref_tensor,
            ref_tensor._version,
            supervised_idx,
            supervised_targets,
            int(total_targets),
            bool(is_shift_labels),
        )
    else:
        _precomputed_supervised_state = None
    try:
        yield
    finally:
        _precomputed_supervised_state = prev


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


def supervised_rows_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    hidden_size: int | None = None,
    num_items_in_batch=None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    shift_labels: torch.Tensor | None = None,
    **kwargs,
):
    """``LigerForCausalLMLoss`` over the rows a shifted label supervises: the fused kernel runs its head GEMMs (the
    logits, the hidden state's gradient, the head's gradient) once per row it is handed, ignored rows included, so a
    prompt row costs as much as a scored one. The loss, its normalisation and the token accuracy are those of the
    same rows; predicted tokens come back at full length, ``-1`` where ignored. All rows when every row or none is
    supervised. Chunks hold at least :data:`HEAD_CHUNK_ELEMENTS` logits (never fewer rows than the caller's
    ``chunk_mem_const`` gives). Counting the rows syncs the host once, right before the kernel's own count does."""
    width = hidden_size if hidden_size is not None else hidden_states.shape[-1]
    rows = hidden_states.reshape(-1, width)
    precomputed = _precomputed_supervised_state if gptoss_fixed_step_fast_enabled() else None
    if precomputed is not None and ignore_index == LABEL_IGNORE_INDEX:
        ref_t, ref_ver, sup_idx, sup_targets, total_targets, from_shift = precomputed
        matched = (from_shift and shift_labels is ref_t and shift_labels._version == ref_ver) or (
            not from_shift and shift_labels is None and labels is ref_t and labels._version == ref_ver
        )
        if matched and rows.shape[0] == total_targets and 0 < sup_idx.numel() < total_targets:
            scored = sup_idx.numel()
            kwargs["chunk_mem_const"] = max(
                kwargs.get("chunk_mem_const", 1), -(-HEAD_CHUNK_ELEMENTS // max(scored * width, 1))
            )
            sup_idx_dev = sup_idx if sup_idx.device == rows.device else sup_idx.to(rows.device)
            sup_targets_dev = sup_targets if sup_targets.device == rows.device else sup_targets.to(rows.device)
            sub_rows = rows.index_select(0, sup_idx_dev)
            result = LigerForCausalLMLoss(
                hidden_states=sub_rows,
                lm_head_weight=lm_head_weight,
                labels=None,
                hidden_size=width,
                num_items_in_batch=num_items_in_batch,
                ignore_index=ignore_index,
                shift_labels=sup_targets_dev,
                **kwargs,
            )
            loss, z_loss, token_accuracy, predicted = unpack_cross_entropy_result(result)
            if predicted is None:
                return result
            full = torch.full((total_targets,), -1, dtype=predicted.dtype, device=predicted.device)
            full.index_copy_(0, sup_idx_dev, predicted)
            return CrossEntropyOutput(loss=loss, z_loss=z_loss, token_accuracy=token_accuracy, predicted_tokens=full)

    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    targets = shift_labels.reshape(-1).to(rows.device)
    supervised = (targets != ignore_index).nonzero().squeeze(1)
    scored = supervised.numel() if supervised.numel() else targets.numel()
    kwargs["chunk_mem_const"] = max(
        kwargs.get("chunk_mem_const", 1), -(-HEAD_CHUNK_ELEMENTS // max(scored * width, 1))
    )
    if 0 < supervised.numel() < targets.numel():
        rows, targets = rows.index_select(0, supervised), targets.index_select(0, supervised)
    result = LigerForCausalLMLoss(
        hidden_states=rows,
        lm_head_weight=lm_head_weight,
        labels=None,
        hidden_size=width,
        num_items_in_batch=num_items_in_batch,
        ignore_index=ignore_index,
        shift_labels=targets,
        **kwargs,
    )
    if rows.shape[0] == shift_labels.numel():
        return result
    loss, z_loss, token_accuracy, predicted = unpack_cross_entropy_result(result)
    if predicted is None:
        return result
    full = torch.full((shift_labels.numel(),), -1, dtype=predicted.dtype, device=predicted.device)
    full.index_copy_(0, supervised, predicted)
    return CrossEntropyOutput(loss=loss, z_loss=z_loss, token_accuracy=token_accuracy, predicted_tokens=full)


def causal_lm_loss() -> Callable:
    """The fused causal-LM loss a forward runs now: over the supervised rows alone unless
    ``HALO_SUPERVISED_ROWS_LOSS=0``, read per call."""
    return supervised_rows_causal_lm_loss if env_flag(SUPERVISED_ROWS_ENV, True) else LigerForCausalLMLoss


def _upstream_supervised_rows_loss(*args, **kwargs):
    return causal_lm_loss()(*args, **kwargs)


def install_supervised_rows_loss() -> None:
    """Point every loaded upstream Liger model module's ``LigerForCausalLMLoss`` (the name its fused ``forward``
    calls, as GptOss's does) at :func:`causal_lm_loss`. Idempotent; a module imported later keeps its own."""
    for name, module in list(sys.modules.items()):
        if name.startswith("liger_kernel.transformers.model.") and getattr(module, "LigerForCausalLMLoss", None) in (
            LigerForCausalLMLoss,
            _upstream_supervised_rows_loss,
        ):
            module.LigerForCausalLMLoss = _upstream_supervised_rows_loss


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


def _fused_causal_lm_loss(
    model: nn.Module, transform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = causal_lm_loss()(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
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
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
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
