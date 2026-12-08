"""A causal LM's training loss scored over its frozen head's logits in row chunks of the supervised rows only, so a
labelled training forward never holds the ``[tokens, vocab]`` logits plane and never projects a prompt row: the forward
a no-Liger SFT run on a GPU takes when its micro-batch is large (:func:`install_chunked_head_loss`), for the model types
whose labelled forward adds nothing to the causal LM loss."""

from __future__ import annotations

import functools
import gc
import inspect
import os
import weakref
from collections.abc import Callable, Iterator
from dataclasses import field, make_dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.env import env_flag
from halo.kernels.fused_chunked_ce import fused_chunked_head_ce, supports_fused_chunked_ce
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform
from halo.models.introspection.module_tree import find_module_path, hidden_state_backbone
from halo.models.micro_batch_dropout import StockDropoutStream
from halo.models.segment_markers import SegmentMarkers, segment_marker_kwargs

# The model types whose labelled forward, read in transformers 5.24.1, is the head and then ``loss_function(logits,
# labels, ...)``, nothing more: no router aux loss, z-loss or other labelled term the chunks would leave out.
PLAIN_CAUSAL_LOSS_MODEL_TYPES = frozenset({"muse_glimmer", "qwen3"})
# Loss keywords whose contract the chunks do not implement; a call passing one takes the model's own forward.
_NATIVE_LOSS_KWARGS = ("ignore_index", "shift_labels")
# The fewest chunks of ``logit_chunk_rows`` rows a run's micro-batch must be able to hold for the run to take the
# chunks. Below it the logits plane is small and the chunks' own cost outweighs what freeing it buys; one run keeps
# one head path, so a smaller micro-batch never meets a dense head the plan did not price.
MIN_LOGIT_CHUNKS = 8
# ``1`` replaces the chunk loop's fp32 cross-entropy and separate argmax with the fused in-place Triton kernel, drops
# the ``MIN_LOGIT_CHUNKS`` install floor, and asks the backbone forward for zero logit positions. Read once at install.
FUSED_CHUNKED_HEAD_LOSS_ENV = "HALO_FUSED_CHUNKED_HEAD_LOSS"
# The most tokens one forward of a labelled training forward runs: a micro-batch holding at least MIN_BOUNDS_PER_BATCH
# such bounds of rows no longer than the bound runs as consecutive forward and backward passes of whole rows inside the
# step (:func:`micro_batch_splits`, :class:`_MicroBatchedLoss`). 0: one forward, the model's own shape. Unset: the
# checkpointing plan's bound (:func:`apply_planned_micro_batch_tokens`), one forward until it sets one.
MICRO_BATCH_TOKENS_ENV = "HALO_SFT_MICRO_BATCH_TOKENS"
# The fewest bounds' worth of tokens a batch must hold to run as micro-batches. Measured on the 30B LoRA row (one H200,
# FP8 on, a bound of 4,096): every batch of 16,384 tokens or more won (1024x16, 2048x8, 4096x5: 1.07-1.10x), and no
# batch under four bounds won outside the run-to-run spread (2048x5, split 2 + 2 + 1, lost at every step). Lowered only
# where a smaller batch is measured to win.
MIN_BOUNDS_PER_BATCH_ENV = "HALO_SFT_MICRO_BATCH_MIN_BOUNDS"
MIN_BOUNDS_PER_BATCH = 4
# On CUDA the first micro-batched step moves every object alive then to the cyclic collector's permanent generation
# (:func:`_freeze_long_lived_objects`): a full collection between micro-batches otherwise walks the whole process (the
# libraries, the model, the trainer) with the GPU idle. ``0`` leaves the collector as it is.
GC_FREEZE_ENV = "HALO_SFT_MICRO_BATCH_GC_FREEZE"
GC_FREEZE = env_flag(GC_FREEZE_ENV, True)
# The bound the checkpointing plan sets under an unset MICRO_BATCH_TOKENS_ENV, held on the model whose forward
# :func:`install_chunked_head_loss` swaps; it needs no MIN_BOUNDS_PER_BATCH, as the plan splits only a step whose one
# forward it would checkpoint.
# Opt-in switch for checkpointing-plan-driven micro-batching (off by default; on automatically under the Qwen3 fused
# LoRA switches unless explicitly disabled).
PLANNED_MICRO_BATCH_ENV = "HALO_SFT_PLANNED_MICRO_BATCH"
_PLANNED_TOKENS_ATTR = "_halo_planned_micro_batch_tokens"
# Keyword arguments that hold one entry per row of the batch, sliced with the labels; a call passing any other tensor
# (pixels, a cache, packed-sequence boundaries) runs as one forward.
_ROW_KWARGS = ("input_ids", "inputs_embeds", "attention_mask", "position_ids", "token_type_ids")
# Keyword arguments whose truthy value asks for an output the micro-batches do not assemble.
_WHOLE_BATCH_OUTPUT_KWARGS = ("output_hidden_states", "output_attentions", "past_key_values")


@functools.cache
def _with_token_accuracy(output_type: type) -> type:
    """``output_type`` with a ``token_accuracy`` field, so Accelerate's and torch's rebuilds of the output keep it."""
    return make_dataclass(
        f"{output_type.__name__}WithTokenAccuracy",
        [("token_accuracy", torch.Tensor | None, field(default=None))],
        bases=(output_type,),
        namespace={"__module__": __name__},
    )


def _chunk_loss(head: nn.Module, transform: HeadTransform, hidden: torch.Tensor, targets: torch.Tensor):
    """The chunk's fp32 cross-entropy sum under the model's own head path, and how many of its targets (all supervised)
    the argmax hits."""
    logits = transform.project(head, hidden)
    with torch.no_grad():
        correct = (logits.argmax(dim=-1) == targets).sum()
    return cross_entropy_sum(logits, targets), correct


def _can_use_supervised_flce(hidden: torch.Tensor, head: nn.Module, transform: HeadTransform) -> bool:
    """Whether ``_SupervisedHeadLoss`` can run Liger's fused linear CE on supervised rows only (under v2)."""
    return (
        env_flag("HALO_QWEN3_FUSED_LORA_V2", False)
        and hidden.is_cuda
        and isinstance(head, nn.Linear)
        and type(head).forward is nn.Linear.forward
        and not (transform.logit_scale is not None and head.bias is not None)
    )


class _SupervisedHeadLoss(torch.autograd.Function):
    """The supervised rows' fp32 cross-entropy sum and argmax hits, each chunk's gradient to the hidden state taken in
    the same pass: two head GEMMs per supervised row (logits, then their gradient), where checkpointed chunks over every
    row took three (logits, their recompute, the gradient). ``scale`` is 1 / the loss's denominator, so the gradient is
    autograd's own when the loss's gradient is one (backward multiplies by 1.0); any other gradient rescales it."""

    @staticmethod
    def forward(ctx, hidden, rows, targets, scale, head, transform, fused=False):
        chunk_rows, wants_grad = logit_chunk_rows(head.out_features), ctx.needs_input_grad[0]
        if fused and supports_fused_chunked_ce(hidden, head):
            weight, bias = transform.kept_rows(head.weight, head.bias)
            total, correct, grads = fused_chunked_head_ce(
                hidden,
                rows,
                targets,
                scale,
                weight,
                bias,
                hidden_scale=transform.hidden_scale,
                logit_scale=transform.logit_scale,
                softcap=transform.softcap,
                wants_grad=wants_grad,
                ignore_index=LABEL_IGNORE_INDEX,
            )
            ctx.mark_non_differentiable(correct)
            ctx.save_for_backward(rows, grads, scale)
            ctx.hidden_shape = hidden.shape
            return total, correct

        if rows.numel() >= 2 * chunk_rows and _can_use_supervised_flce(hidden, head, transform):
            part = hidden.index_select(0, rows).requires_grad_(wants_grad)
            weight, bias = transform.kept_rows(head.weight, head.bias)
            weight = weight.detach()
            bias = None if bias is None else bias.detach()
            with torch.enable_grad():
                fused_h = transform.scale_hidden(part)
                if transform.logit_scale is not None:
                    fused_h = fused_h * transform.logit_scale
                result = liger_fused_linear_cross_entropy(
                    fused_h,
                    weight,
                    targets,
                    bias,
                    ignore_index=LABEL_IGNORE_INDEX,
                    reduction="sum",
                    softcap=transform.softcap,
                    accum_dtype=torch.float32,
                    return_predicted_tokens=True,
                )
            grads = torch.autograd.grad(result.loss, part, scale)[0] if wants_grad else None
            total = result.loss.detach().to(torch.float32)
            correct = (result.predicted_tokens == targets).sum()
            ctx.mark_non_differentiable(correct)
            ctx.save_for_backward(rows, grads, scale)
            ctx.hidden_shape = hidden.shape
            return total, correct

        grads = hidden.new_empty(rows.numel(), hidden.size(-1)) if wants_grad else None
        total = hidden.new_zeros((), dtype=torch.float32)
        correct = torch.zeros((), dtype=torch.long, device=hidden.device)
        for start in range(0, rows.numel(), chunk_rows):
            part = hidden.index_select(0, rows[start : start + chunk_rows]).requires_grad_(wants_grad)
            with torch.enable_grad():
                chunk_sum, chunk_correct = _chunk_loss(head, transform, part, targets[start : start + chunk_rows])
            if wants_grad:
                grads[start : start + chunk_rows] = torch.autograd.grad(chunk_sum, part, scale)[0]
            total, correct = total + chunk_sum.detach(), correct + chunk_correct
        ctx.mark_non_differentiable(correct)
        ctx.save_for_backward(rows, grads, scale)
        ctx.hidden_shape = hidden.shape
        return total, correct

    @staticmethod
    def backward(ctx, grad_total, _grad_correct):
        rows, grads, scale = ctx.saved_tensors
        hidden_grad = grads.new_zeros(ctx.hidden_shape).index_copy_(0, rows, grads * (grad_total / scale))
        return hidden_grad, None, None, None, None, None, None


def _takes_native_forward(model: nn.Module, args: tuple, labels, kwargs: dict) -> bool:
    """Every call but a labelled training forward by keyword that returns a dict, passes no loss keyword the chunks
    leave out, and meets a head with no trainable parameter. A trainable head (a full fine-tune, an adapter on the
    head) keeps the dense projection: its gradient summed over bf16 chunks, or a dropout drawn per chunk, would not be
    the model's own."""
    return_dict = kwargs.get("return_dict")
    if return_dict is None:
        return_dict = getattr(model.config, "return_dict", True)
    return (
        labels is None
        or bool(args)
        or not model.training
        or not return_dict
        or any(name in kwargs for name in _NATIVE_LOSS_KWARGS)
        or any(parameter.requires_grad for parameter in model.get_output_embeddings().parameters())
    )


def _queue_count_to_host(mask: torch.Tensor) -> Callable[[], int]:
    """A call that returns how many elements of ``mask`` are set. On CUDA the count's copy to pinned host memory is
    queued here, so the call waits for the work queued before this point only, never for any queued after it."""
    count = mask.sum()
    if not count.is_cuda:
        return functools.partial(int, count)
    host = count.to("cpu", non_blocking=True)
    copied = torch.cuda.Event()
    copied.record()

    def read() -> int:
        copied.synchronize()
        return int(host)

    return read


class _MicroBatchedLoss(torch.autograd.Function):
    """A labelled training forward run as consecutive micro-batches of whole rows: each micro-batch's forward and its
    backward to the trainable ``parameters`` run here, its gradient taken with ``scale`` (1 / the loss's denominator)
    as the loss sum's gradient, as :class:`_SupervisedHeadLoss` takes the head's, and added into one fp32 buffer per
    parameter. Returns the loss sum and argmax hits over every micro-batch; backward hands each parameter its buffer
    rescaled by the loss's gradient over ``scale`` (1.0 when the loss's gradient is one), cast to the parameter's dtype.
    A micro-batch's activations are freed before the next one runs, so the step holds one micro-batch's graph."""

    @staticmethod
    def forward(ctx, micro_batches, scale, *parameters):
        sums: list[torch.Tensor | None] = [None] * len(parameters)
        total = scale.new_zeros(())
        correct = torch.zeros((), dtype=torch.long, device=scale.device)
        use_foreach = env_flag("HALO_QWEN3_FUSED_LORA_V2", False)
        for score in micro_batches:
            with torch.enable_grad():
                micro_sum, micro_correct = score()
            grads = torch.autograd.grad(micro_sum, parameters, scale, allow_unused=True)
            if use_foreach:
                dsts: list[torch.Tensor] = []
                srcs: list[torch.Tensor] = []
                for index, grad in enumerate(grads):
                    if grad is None:
                        continue
                    if sums[index] is None:
                        sums[index] = grad.to(torch.float32, copy=True)
                    else:
                        dsts.append(sums[index])
                        srcs.append(grad)
                if dsts:
                    torch._foreach_add_(dsts, srcs)
            else:
                for index, grad in enumerate(grads):
                    if grad is None:
                        continue
                    if sums[index] is None:
                        sums[index] = grad.to(torch.float32, copy=True)
                    else:
                        sums[index].add_(grad)
            total, correct = total + micro_sum.detach(), correct + micro_correct
            del micro_sum, grads
        ctx.mark_non_differentiable(correct)
        ctx.sums, ctx.dtypes = sums, [parameter.dtype for parameter in parameters]
        ctx.save_for_backward(scale)
        return total, correct

    @staticmethod
    def backward(ctx, grad_total, _grad_correct):
        (scale,) = ctx.saved_tensors
        factor = grad_total / scale
        grads = tuple(
            None if summed is None else (summed * factor).to(dtype)
            for summed, dtype in zip(ctx.sums, ctx.dtypes, strict=True)
        )
        ctx.sums = None
        return (None, None, *grads)


def micro_batch_splits(
    micro_batch_tokens: int, batch_rows: int, length: int, min_bounds: int | None = None
) -> list[tuple[int, int]] | None:
    """The row ranges a batch of ``batch_rows`` rows of ``length`` tokens runs as under a bound of
    ``micro_batch_tokens`` tokens per forward, or None for one forward. One forward when the bound is unset, when one
    row is over it (a micro-batch could not get under it, and would give up the batch's larger GEMMs), or when the
    batch holds fewer than ``min_bounds`` bounds' tokens (unset: :data:`MIN_BOUNDS_PER_BATCH`, which
    ``HALO_SFT_MICRO_BATCH_MIN_BOUNDS`` overrides). Otherwise the fewest micro-batches of at most
    ``micro_batch_tokens // length`` rows, their sizes as equal as whole rows allow. The rule is on tokens per forward
    and per batch, never on a batch's shape."""
    if min_bounds is None:
        min_bounds = int(os.environ.get(MIN_BOUNDS_PER_BATCH_ENV) or MIN_BOUNDS_PER_BATCH)
    if micro_batch_tokens <= 0 or length > micro_batch_tokens or batch_rows * length < min_bounds * micro_batch_tokens:
        return None
    count = -(-batch_rows // (micro_batch_tokens // length))
    base, extra = divmod(batch_rows, count)
    splits, start = [], 0
    for index in range(count):
        stop = start + base + (index < extra)
        splits.append((start, stop))
        start = stop
    return splits


def micro_batch_forward_tokens(batch_tokens: int | None, batch_rows: int, length: int | None) -> int | None:
    """The most tokens one forward holds when a micro-batch of ``batch_rows`` rows of ``length`` tokens
    (``batch_tokens`` in all, after any sequence split) runs under :data:`MICRO_BATCH_TOKENS_ENV`
    (:func:`micro_batch_splits`): ``batch_tokens`` when the rule keeps one forward. The checkpointing plan is sized for
    this many tokens; a step that runs one forward after all measures more and is sized from its own measurement."""
    micro_batch_tokens = int(os.environ.get(MICRO_BATCH_TOKENS_ENV) or 0)
    if batch_tokens is None or not length:
        return batch_tokens
    splits = micro_batch_splits(micro_batch_tokens, batch_rows, length)
    if splits is None:
        return batch_tokens
    return batch_tokens * max(stop - start for start, stop in splits) // batch_rows


def _micro_batch_rows(
    micro_batch_tokens: int, labels: torch.Tensor, kwargs: dict, min_bounds: int | None = None
) -> list[tuple[int, int]] | None:
    """The row ranges this labelled training forward runs as (:func:`micro_batch_splits`), else None: gradients are
    on, one process trains, and every tensor argument holds one entry per row."""
    if micro_batch_tokens <= 0 or labels.dim() != 2 or not torch.is_grad_enabled():
        return None
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    if distributed and torch.distributed.get_world_size() > 1:
        return None
    splits = micro_batch_splits(micro_batch_tokens, *labels.shape, min_bounds)
    if splits is None:
        return None
    for name, value in kwargs.items():
        if name in _ROW_KWARGS:
            if value is not None and (not torch.is_tensor(value) or value.shape[:2] != labels.shape):
                return None
        elif name in _WHOLE_BATCH_OUTPUT_KWARGS:
            if value:
                return None
        elif torch.is_tensor(value) and name != "num_items_in_batch":
            return None
    return splits


def _queue_row_counts_to_host(mask: torch.Tensor) -> Callable[[], list[int]]:
    """A call that returns how many elements of each row of ``mask`` are set, its copy queued as
    :func:`_queue_count_to_host` queues one count."""
    counts = mask.sum(dim=1)
    if not counts.is_cuda:
        return counts.tolist
    host = counts.to("cpu", non_blocking=True)
    copied = torch.cuda.Event()
    copied.record()

    def read() -> list[int]:
        copied.synchronize()
        return host.tolist()

    return read


# Each model's backbone as (its path in the model, its type): hidden_state_backbone peels wrappers by walking every
# module of the model (on the 30B row's 52 layers ~17 ms of host time on a CPU of the fleet), and a step looks the
# backbone up once per forward, while the GPU waits.
_backbone_paths: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _backbone(model: nn.Module) -> nn.Module:
    """:func:`hidden_state_backbone` of ``model``, looked up once and then read along its path, which touches only the
    modules on it; a module of another type at that path (a wrapper put there since) is looked up again."""
    known = _backbone_paths.get(model)
    if known is not None:
        path, kind = known
        try:
            module = model.get_submodule(path)
        except AttributeError:
            module = None
        if type(module) is kind:
            return module
    backbone = hidden_state_backbone(model)
    path = find_module_path(model, backbone)
    if path is not None:
        _backbone_paths[model] = (path, type(backbone))
    return backbone


def _backbone_hidden(model: nn.Module, forward: Callable, kwargs: dict, *, zero_logits: bool = False):
    """The model's own forward for its backbone with one (or zero under ``zero_logits``) position of logits, and its
    last hidden state as rows."""
    captured = {}

    def keep_last_hidden_state(_module, _inputs, output) -> None:
        captured["hidden"] = output[0] if isinstance(output, tuple) else output.last_hidden_state

    hook = _backbone(model).register_forward_hook(keep_last_hidden_state)
    try:
        outputs = forward(**{**kwargs, "logits_to_keep": slice(0, 0) if zero_logits else 1})
    finally:
        hook.remove()
    return outputs, captured["hidden"].reshape(-1, captured["hidden"].size(-1))


def freezes_collector(device: torch.device) -> bool:
    """Whether a micro-batched step on ``device`` freezes the collector's long-lived objects: on CUDA, where the host's
    time between micro-batches leaves the GPU idle, unless :data:`GC_FREEZE_ENV` is ``0``."""
    return GC_FREEZE and device.type == "cuda"


@functools.cache
def _freeze_long_lived_objects() -> None:
    """Once per process: collect, then move every surviving object to the cyclic collector's permanent generation
    (``gc.freeze``), so later collections walk only the objects made since. Reference counting still frees a frozen
    object; only a reference cycle among objects frozen here outlives its last outside reference."""
    gc.collect()
    gc.freeze()


def _one_document_rows(kwargs: dict, rows: int, device: torch.device) -> list[bool]:
    """Per row of the batch, whether it is one document without padding: no position it does not attend and no position
    that restarts at 0 (:func:`halo.models.segment_markers.single_row_varlen_kwargs`'s rule for a ``[1, S]`` batch),
    read back to the host in one copy."""
    one_document = torch.ones(rows, dtype=torch.bool, device=device)
    attention_mask, position_ids = kwargs.get("attention_mask"), kwargs.get("position_ids")
    if attention_mask is not None:
        one_document &= attention_mask.to(device).bool().all(dim=1)
    if position_ids is not None:
        one_document &= ~(position_ids.to(device)[:, 1:] == 0).any(dim=1)
    return one_document.tolist()


@functools.cache
def _one_document_varlen_set(length: int, device: torch.device) -> dict[str, torch.Tensor | int]:
    """The varlen set of one ``[1, length]`` document without padding on ``device``, the one the collator hands such a
    batch; made once per length and device, as the attention only reads it."""
    kwargs = segment_marker_kwargs(torch.arange(length).unsqueeze(0), SegmentMarkers(cu_seq_lens=True))
    on_device = {id(value): value.to(device) for value in kwargs.values() if isinstance(value, torch.Tensor)}
    return {key: on_device.get(id(value), value) for key, value in kwargs.items()}


def _micro_batched_loss_forward(
    model,
    forward,
    transform,
    splits: list[tuple[int, int]],
    labels: torch.Tensor,
    targets: torch.Tensor,
    kwargs: dict,
    dropout: StockDropoutStream,
    one_document_varlen: bool,
    fused: bool,
):
    """:func:`_chunked_loss_forward`'s loss and token accuracy for a batch run as micro-batches of
    whole rows ``splits`` (:class:`_MicroBatchedLoss`). The denominator is the whole batch's, so the loss
    and its gradient are the one forward's up to the order of the sums, and ``dropout`` draws the one forward's masks.
    Each row's supervised count is copied to the host ahead of the first backbone and read after it, so the host never
    waits for a backbone's forward. Under ``one_document_varlen`` a micro-batch of one row that is one document without
    padding takes that document's varlen set, as the collator hands a one-row batch: a flash attention then runs its
    varlen kernel instead of testing the row for packing in every layer, a read back to the host each (one host read
    ahead of the first backbone tells the rows apart)."""
    batch_rows, length = labels.shape
    head = model.get_output_embeddings()
    device = head.weight.device
    supervised = (targets != LABEL_IGNORE_INDEX).view(batch_rows, length).to(device)
    row_counts = _queue_row_counts_to_host(supervised)
    varlen_sets = [{} for _ in splits]
    if one_document_varlen and any(stop - start == 1 for start, stop in splits):
        one_document = _one_document_rows(kwargs, batch_rows, device)
        varlen_sets = [
            _one_document_varlen_set(length, device) if stop - start == 1 and one_document[start] else {}
            for start, stop in splits
        ]
    targets = targets.to(device)
    supervised_count = supervised.sum()
    denominator = kwargs.get("num_items_in_batch")
    if denominator is None:
        denominator = supervised_count
    elif torch.is_tensor(denominator):
        denominator = denominator.to(device)
    scale = torch.ones((), dtype=torch.float32, device=device) / denominator
    outputs_type = []

    def micro_batches() -> Iterator[Callable]:
        for (start, stop), varlen_set in zip(splits, varlen_sets, strict=True):

            def score(start=start, stop=stop, varlen_set=varlen_set):
                micro = {
                    name: value[start:stop] if name in _ROW_KWARGS and value is not None else value
                    for name, value in kwargs.items()
                } | varlen_set
                dropout.micro_batch(start, stop)
                outputs, hidden = _backbone_hidden(model, forward, micro, zero_logits=fused)
                outputs_type.append(type(outputs))
                count = sum(row_counts()[start:stop])
                rows = torch.nonzero_static(supervised[start:stop].reshape(-1), size=count).squeeze(1)
                micro_targets = targets[start * length : stop * length]
                return _SupervisedHeadLoss.apply(hidden, rows, micro_targets[rows], scale, head, transform, fused)

            yield score

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if freezes_collector(device):
        _freeze_long_lived_objects()
    with dropout:
        loss_sum, correct = _MicroBatchedLoss.apply(micro_batches(), scale, *parameters)
    return _with_token_accuracy(outputs_type[0])(
        loss=loss_sum / denominator, logits=None, token_accuracy=correct / supervised_count.clamp(min=1)
    )


def _chunked_loss_forward(
    model: nn.Module,
    forward: Callable,
    transform: HeadTransform,
    micro_batch_tokens: int,
    one_document_varlen: bool,
    fused: bool,
    *args,
    labels=None,
    **kwargs,
):
    """A labelled training forward runs the model's own forward for its backbone with one position of logits (zero when
    ``fused``), then scores the next-token loss as ``ForCausalLMLoss`` does (a sum over ``num_items_in_batch`` when
    given, else the mean) and the token accuracy over the supervised positions only. Their count is the one value read
    back to the host, its copy queued ahead of the backbone, so the host never waits for the backbone's forward. A batch
    the ``micro_batch_tokens`` bound splits runs as micro-batches of whole rows (:func:`micro_batch_splits`) when
    its dropout can keep the one forward's stream (:class:`StockDropoutStream`), a one-row micro-batch of one document
    with its varlen set under ``one_document_varlen``. Any other call
    (:func:`_takes_native_forward`) is the model's own, with its arguments as given."""
    if _takes_native_forward(model, args, labels, kwargs):
        return forward(*args, **kwargs) if labels is None else forward(*args, labels=labels, **kwargs)
    targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].reshape(-1)
    planned = vars(model).get(_PLANNED_TOKENS_ATTR)
    if planned is None:
        splits = _micro_batch_rows(micro_batch_tokens, labels, kwargs)
    else:
        splits = _micro_batch_rows(planned, labels, kwargs, min_bounds=1)
    dropout = None if splits is None else StockDropoutStream.for_model(model, labels.size(0))
    if dropout is not None:
        return _micro_batched_loss_forward(
            model, forward, transform, splits, labels, targets, kwargs, dropout, one_document_varlen, fused
        )
    supervised = targets != LABEL_IGNORE_INDEX
    supervised_count = _queue_count_to_host(supervised)
    outputs, hidden = _backbone_hidden(model, forward, kwargs, zero_logits=fused)
    # nonzero's rows in its order, sized by the count already on the host: finding them syncs nothing.
    rows = torch.nonzero_static(supervised, size=supervised_count()).squeeze(1).to(hidden.device)
    targets = targets.to(hidden.device)
    denominator = kwargs.get("num_items_in_batch")
    if denominator is None:
        denominator = rows.numel()
    elif torch.is_tensor(denominator):
        denominator = denominator.to(hidden.device)
    scale = torch.ones((), dtype=torch.float32, device=hidden.device) / denominator
    head = model.get_output_embeddings()
    loss_sum, correct = _SupervisedHeadLoss.apply(hidden, rows, targets[rows], scale, head, transform, fused)
    return _with_token_accuracy(type(outputs))(
        **{
            **outputs,
            "loss": loss_sum / denominator,
            "logits": None,
            "token_accuracy": correct / max(rows.numel(), 1),
        }
    )


def install_chunked_head_loss(
    model: nn.Module, *, max_micro_batch_rows: int | None, one_document_varlen: bool = False
) -> bool:
    """Swap ``model``'s ``forward`` for :func:`_chunked_loss_forward` on this instance, returning whether it is
    installed (a second call changes nothing). The model must be of a type in :data:`PLAIN_CAUSAL_LOSS_MODEL_TYPES`
    whose ``loss_function`` is ``ForCausalLMLoss``, take ``labels`` and ``logits_to_keep``, and have a head path
    :func:`resolve_head_transform` verifies, and the run's micro-batch must be able to hold at least
    :data:`MIN_LOGIT_CHUNKS` chunks of rows (``max_micro_batch_rows``, None when unknown); anything else keeps its own
    forward. :data:`MICRO_BATCH_TOKENS_ENV`, read here once, bounds the tokens of one forward. ``one_document_varlen``: the
    model takes a one-document row's varlen set (``supports_one_document_varlen_set``, the collator's rule), so a
    micro-batch of one such row is handed it too."""
    if getattr(model.forward, "func", None) is _chunked_loss_forward:
        return True
    if getattr(getattr(model, "config", None), "model_type", None) not in PLAIN_CAUSAL_LOSS_MODEL_TYPES:
        return False
    head = model.get_output_embeddings()
    if head is None or not hasattr(head, "out_features") or model.loss_function is not ForCausalLMLoss:
        return False
    fused = env_flag(FUSED_CHUNKED_HEAD_LOSS_ENV, False)
    floor_rows = MIN_LOGIT_CHUNKS * logit_chunk_rows(head.out_features)
    if not fused and max_micro_batch_rows is not None and max_micro_batch_rows < floor_rows:
        return False
    if not {"labels", "logits_to_keep"} <= inspect.signature(model.forward).parameters.keys():
        return False
    try:
        transform = resolve_head_transform(model)
    except (TypeError, ValueError):
        return False
    forward = model.forward
    micro_batch_tokens = os.environ.get(MICRO_BATCH_TOKENS_ENV)
    planned_default = env_flag("HALO_QWEN3_FUSED_LORA_V2", False) or env_flag("HALO_SFT_QWEN3_FUSED_LORA_BLOCK", False)
    if not micro_batch_tokens and env_flag(PLANNED_MICRO_BATCH_ENV, planned_default):
        setattr(model, _PLANNED_TOKENS_ATTR, 0)
    model.forward = functools.update_wrapper(
        functools.partial(
            _chunked_loss_forward, model, forward, transform, int(micro_batch_tokens or 0), one_document_varlen, fused
        ),
        forward,
        updated=(),
    )
    return True


def find_planned_micro_batch_model(model: nn.Module) -> nn.Module | None:
    """The module of ``model`` whose labelled forward takes the checkpointing plan's micro-batch bound: the one
    :func:`install_chunked_head_loss` swapped under an unset :data:`MICRO_BATCH_TOKENS_ENV`; None when there is none."""
    return next((module for module in model.modules() if _PLANNED_TOKENS_ATTR in vars(module)), None)


def apply_planned_micro_batch_tokens(model: nn.Module, tokens: int) -> None:
    """Bound each later labelled forward of ``model`` (:func:`find_planned_micro_batch_model`'s) at ``tokens``: a batch
    holding more, of rows no longer than that, runs as micro-batches of whole rows (:func:`micro_batch_splits`, with no
    fewest count of bounds)."""
    setattr(model, _PLANNED_TOKENS_ATTR, tokens)
