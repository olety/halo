"""A causal LM's training loss scored over its head's logits in row chunks, so no ``[tokens, vocab]`` plane exists:
the forward a no-Liger SFT run takes on a GPU (:func:`install_chunked_head_loss`)."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, checkpointed_chunks, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.moe.config_fields import resolve_active_router_aux_loss_coef


def _chunk_loss(head: nn.Module, transform: HeadTransform, hidden: torch.Tensor, targets: torch.Tensor):
    """The chunk's fp32 cross-entropy sum under the model's own head path, and how many of its supervised targets the
    argmax hits."""
    logits = transform.project(head, hidden)
    with torch.no_grad():
        correct = ((logits.argmax(dim=-1) == targets) & (targets != LABEL_IGNORE_INDEX)).sum()
    return cross_entropy_sum(logits, targets), correct


def _chunked_cross_entropy(
    head: nn.Module, transform: HeadTransform, hidden: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each chunk under a non-reentrant checkpoint, so backward holds no chunk's logits; a single chunk needs none."""
    fn = functools.partial(_chunk_loss, head, transform)
    chunk_rows = logit_chunk_rows(head.out_features)
    if targets.numel() <= chunk_rows:
        return fn(hidden, targets)
    total = hidden.new_zeros((), dtype=torch.float32)
    correct = torch.zeros((), dtype=torch.long, device=hidden.device)
    for chunk_sum, chunk_correct in checkpointed_chunks(fn, hidden, targets, chunk_rows=chunk_rows):
        total, correct = total + chunk_sum, correct + chunk_correct
    return total, correct


def _chunked_loss_forward(model: nn.Module, forward: Callable, transform: HeadTransform, *args, labels=None, **kwargs):
    """A training forward with labels runs the model's own forward for its backbone with ``labels=None`` and one
    position of logits, then scores every position's next-token loss as ``ForCausalLMLoss`` does (unsupervised targets
    ignored; a sum over ``num_items_in_batch`` when given, else the mean) and the token accuracy, reading nothing back
    to the host. Any other call is the model's own."""
    if labels is None or not model.training or args or kwargs.get("return_dict") is False:
        return forward(*args, labels=labels, **kwargs)
    hidden_states = []

    def keep_hidden_states(_module, _inputs, output) -> None:
        hidden_states.append(output[0] if isinstance(output, tuple) else output.last_hidden_state)

    hook = hidden_state_backbone(model).register_forward_hook(keep_hidden_states)
    try:
        outputs = forward(**{**kwargs, "labels": None, "logits_to_keep": 1})
    finally:
        hook.remove()
    shift_labels = kwargs.get("shift_labels")
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:]
    hidden = hidden_states[-1].reshape(-1, hidden_states[-1].size(-1))
    targets = shift_labels.reshape(-1).to(hidden.device)
    loss_sum, correct = _chunked_cross_entropy(model.get_output_embeddings(), transform, hidden, targets)
    supervised = (targets != LABEL_IGNORE_INDEX).sum()
    num_items = kwargs.get("num_items_in_batch")
    outputs["loss"] = loss_sum / (supervised if num_items is None else num_items)
    outputs["logits"] = None
    outputs.token_accuracy = correct / supervised.clamp(min=1)
    return outputs


def install_chunked_head_loss(model: nn.Module) -> bool:
    """Swap ``model``'s ``forward`` for :func:`_chunked_loss_forward` on this instance, returning whether it did. The
    model must be a causal LM whose forward takes ``labels`` and ``logits_to_keep``, whose head
    path :func:`resolve_head_transform` verifies, and whose forward adds no router aux loss (that term needs the
    logits the swap never builds); anything else keeps its own forward."""
    parameters = inspect.signature(model.forward).parameters
    if not {"labels", "logits_to_keep"} <= parameters.keys() or model.get_output_embeddings() is None:
        return False
    if resolve_active_router_aux_loss_coef(model) > 0:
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

