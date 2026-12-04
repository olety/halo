"""A causal LM's training loss scored over its frozen head's logits in row chunks of the supervised rows only, so a
labelled training forward never holds the ``[tokens, vocab]`` logits plane and never projects a prompt row: the forward
a no-Liger SFT run on a GPU takes when its micro-batch is large (:func:`install_chunked_head_loss`), for the model types
whose labelled forward adds nothing to the causal LM loss."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from dataclasses import field, make_dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone

# The model types whose labelled forward, read in transformers 5.24.1, is the head and then ``loss_function(logits,
# labels, ...)``, nothing more: no router aux loss, z-loss or other labelled term the chunks would leave out.
PLAIN_CAUSAL_LOSS_MODEL_TYPES = frozenset({"muse_glimmer", "qwen3"})
# Loss keywords whose contract the chunks do not implement; a call passing one takes the model's own forward.
_NATIVE_LOSS_KWARGS = ("ignore_index", "shift_labels")
# The fewest chunks of ``logit_chunk_rows`` rows a run's micro-batch must be able to hold for the run to take the
# chunks. Below it the logits plane is small and the chunks' own cost outweighs what freeing it buys; one run keeps
# one head path, so a smaller micro-batch never meets a dense head the plan did not price.
MIN_LOGIT_CHUNKS = 8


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


class _SupervisedHeadLoss(torch.autograd.Function):
    """The supervised rows' fp32 cross-entropy sum and argmax hits, each chunk's gradient to the hidden state taken in
    the same pass: two head GEMMs per supervised row (logits, then their gradient), where checkpointed chunks over every
    row took three (logits, their recompute, the gradient). ``scale`` is 1 / the loss's denominator, so the gradient is
    autograd's own when the loss's gradient is one (backward multiplies by 1.0); any other gradient rescales it."""

    @staticmethod
    def forward(ctx, hidden, rows, targets, scale, head, transform):
        chunk_rows, wants_grad = logit_chunk_rows(head.out_features), ctx.needs_input_grad[0]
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
        return hidden_grad, None, None, None, None, None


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


def _chunked_loss_forward(model: nn.Module, forward: Callable, transform: HeadTransform, *args, labels=None, **kwargs):
    """A labelled training forward runs the model's own forward for its backbone with one position of logits, then
    scores the next-token loss as ``ForCausalLMLoss`` does (a sum over ``num_items_in_batch`` when given, else the
    mean) and the token accuracy over the supervised positions only. Their count is the one value read back to the
    host, its copy queued ahead of the backbone, so the host never waits for the backbone's forward. Any other call
    (:func:`_takes_native_forward`) is the model's own, with its arguments as given."""
    if _takes_native_forward(model, args, labels, kwargs):
        return forward(*args, **kwargs) if labels is None else forward(*args, labels=labels, **kwargs)
    targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].reshape(-1)
    supervised = targets != LABEL_IGNORE_INDEX
    supervised_count = _queue_count_to_host(supervised)
    captured = {}

    def keep_last_hidden_state(_module, _inputs, output) -> None:
        captured["hidden"] = output[0] if isinstance(output, tuple) else output.last_hidden_state

    hook = hidden_state_backbone(model).register_forward_hook(keep_last_hidden_state)
    try:
        outputs = forward(**{**kwargs, "logits_to_keep": 1})
    finally:
        hook.remove()
    hidden = captured["hidden"].reshape(-1, captured["hidden"].size(-1))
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
    loss_sum, correct = _SupervisedHeadLoss.apply(hidden, rows, targets[rows], scale, head, transform)
    return _with_token_accuracy(type(outputs))(
        **{
            **outputs,
            "loss": loss_sum / denominator,
            "logits": None,
            "token_accuracy": correct / max(rows.numel(), 1),
        }
    )


def install_chunked_head_loss(model: nn.Module, *, max_micro_batch_rows: int | None) -> bool:
    """Swap ``model``'s ``forward`` for :func:`_chunked_loss_forward` on this instance, returning whether it is
    installed (a second call changes nothing). The model must be of a type in :data:`PLAIN_CAUSAL_LOSS_MODEL_TYPES`
    whose ``loss_function`` is ``ForCausalLMLoss``, take ``labels`` and ``logits_to_keep``, and have a head path
    :func:`resolve_head_transform` verifies, and the run's micro-batch must be able to hold at least
    :data:`MIN_LOGIT_CHUNKS` chunks of rows (``max_micro_batch_rows``, None when unknown); anything else keeps its own
    forward."""
    if getattr(model.forward, "func", None) is _chunked_loss_forward:
        return True
    if getattr(getattr(model, "config", None), "model_type", None) not in PLAIN_CAUSAL_LOSS_MODEL_TYPES:
        return False
    head = model.get_output_embeddings()
    if head is None or not hasattr(head, "out_features") or model.loss_function is not ForCausalLMLoss:
        return False
    floor_rows = MIN_LOGIT_CHUNKS * logit_chunk_rows(head.out_features)
    if max_micro_batch_rows is not None and max_micro_batch_rows < floor_rows:
        return False
    if not {"labels", "logits_to_keep"} <= inspect.signature(model.forward).parameters.keys():
        return False
    try:
        transform = resolve_head_transform(model)
    except (TypeError, ValueError):
        return False
    forward = model.forward
    model.forward = functools.update_wrapper(
        functools.partial(_chunked_loss_forward, model, forward, transform), forward, updated=()
    )
    return True
