"""A labelled training forward run as consecutive micro-batches of whole rows (:class:`MicroBatchedForward`): every
micro-batch but the last runs its forward and its backward inside the call, the last its forward only, which the
trainer's backward finishes. A step holds one micro-batch's activations, so a recompute budget sized for one
micro-batch keeps more layers' activations than it could for the whole batch."""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable, Mapping

import torch
import torch.nn as nn

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# The most tokens one micro-batch of a labelled training forward holds, in whole rows of the run's max_length (a
# longer row runs alone). Unset or 0: one forward.
MICRO_BATCH_TOKENS_ENV = "HALO_SFT_MICRO_BATCH_TOKENS"
# The output fields the micro-batches assemble into the whole batch's; any other one refuses the split.
_MERGED_FIELDS = frozenset({"loss", "logits", "token_accuracy"})


def micro_batch_row_ranges(rows: int, row_tokens: int, bound: int) -> list[tuple[int, int]] | None:
    """The row ranges a batch of ``rows`` rows of ``row_tokens`` tokens runs as: the fewest ranges of at most ``bound``
    tokens (one row each when a row holds more), their sizes within one row of each other. None for one range."""
    count = -(-rows // max(1, bound // row_tokens))
    if count < 2:
        return None
    size, extra = divmod(rows, count)
    stops = [size * index + min(index, extra) for index in range(1, count + 1)]
    return list(zip([0, *stops[:-1]], stops, strict=True))


def _supervised_targets(labels: torch.Tensor) -> torch.Tensor:
    """How many next-token targets of ``labels`` the loss scores, on the device."""
    return (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()


def _reject_unmerged_output(output) -> None:
    if not isinstance(output, Mapping):
        raise TypeError(
            f"{MICRO_BATCH_TOKENS_ENV} splits a labelled forward that returns a ModelOutput; this one returned "
            f"{type(output).__name__} (return_dict off). Unset {MICRO_BATCH_TOKENS_ENV}."
        )
    unmerged = sorted(key for key, value in output.items() if value is not None and key not in _MERGED_FIELDS)
    if unmerged or output.get("loss") is None:
        raise ValueError(
            f"{MICRO_BATCH_TOKENS_ENV} assembles a micro-batched forward's {sorted(_MERGED_FIELDS)} only; this "
            f"labelled forward returns {unmerged or 'no loss'}, which its micro-batches cannot rebuild. Unset "
            f"{MICRO_BATCH_TOKENS_ENV} for this run."
        )


class _LossGradient(torch.autograd.Function):
    """Identity on a step's loss. Its backward records the gradient the trainer gives the loss on ``forward_state``,
    where every inner backward of the next split step starts from it, and checks a split step's ``used`` gradient
    against it on the device, so a trainer whose loss scale changed between steps fails instead of training on it."""

    @staticmethod
    def forward(ctx, loss, forward_state, used):
        ctx.forward_state, ctx.used = forward_state, used
        # Clone the scalar so callers such as Trainer.compute_loss can scale it in-place without autograd view errors.
        return loss.clone()

    @staticmethod
    def backward(ctx, grad):
        if ctx.used is not None:
            torch._assert_async(
                grad == ctx.used,
                f"the loss gradient changed between steps, so {MICRO_BATCH_TOKENS_ENV}'s inner micro-batches took a "
                "stale scale",
            )
        ctx.forward_state.loss_gradient = grad.detach()
        return grad, None, None


class MicroBatchedForward:
    """``forward`` with a labelled training call (keywords only, ``num_items_in_batch`` given, every tensor row-shaped
    or a scalar) of more rows than one micro-batch holds run as :func:`micro_batch_row_ranges`. Each micro-batch's loss
    is its share of the whole batch's sum over ``num_items_in_batch``, so the losses and gradients add up to one
    forward's. An inner backward starts from the gradient the trainer gave the previous step's loss, so the first such
    call runs whole to read it; it runs under ``hold_gradient_sync``, which keeps gradient reduction for the trainer's
    own backward."""

    def __init__(
        self,
        model: nn.Module,
        forward: Callable,
        bound: int,
        row_tokens: int,
        hold_gradient_sync: Callable[[], contextlib.AbstractContextManager],
        *,
        trigger_tokens: int | None = None,
    ):
        self.model = model
        self.forward = forward
        self.bound = bound
        self.row_tokens = row_tokens
        self.hold_gradient_sync = hold_gradient_sync
        self.trigger_tokens = trigger_tokens
        self.loss_gradient: torch.Tensor | None = None
        # Callers read the forward's signature and module (the skip-logits and fused-head checks) off model.forward.
        functools.update_wrapper(self, forward)

    def __call__(self, *args, **kwargs):
        ranges = None if args else self._row_ranges(kwargs)
        if ranges is None:
            return self.forward(*args, **kwargs)
        if self.loss_gradient is None:
            output = self.forward(**kwargs)
            _reject_unmerged_output(output)
            output["loss"] = _LossGradient.apply(output["loss"], self, None)
            return output
        inner_loss = inner_correct = inner_targets = None
        inner_logits = []
        for start, stop in ranges[:-1]:
            part = _rows(kwargs, start, stop)
            output = self.forward(**part)
            _reject_unmerged_output(output)
            with self.hold_gradient_sync():
                torch.autograd.backward(output["loss"], self.loss_gradient)
            loss = output["loss"].detach()
            inner_loss = loss if inner_loss is None else inner_loss + loss
            if output.get("token_accuracy") is not None:
                targets = _supervised_targets(part["labels"])
                correct = output["token_accuracy"].detach() * targets
                inner_correct = correct if inner_correct is None else inner_correct + correct
                inner_targets = targets if inner_targets is None else inner_targets + targets
            if output.get("logits") is not None:
                inner_logits.append(output["logits"].detach())
            del output, part
        start, stop = ranges[-1]
        part = _rows(kwargs, start, stop)
        output = self.forward(**part)
        _reject_unmerged_output(output)
        output["loss"] = _LossGradient.apply(output["loss"] + inner_loss, self, self.loss_gradient)
        if inner_correct is not None and output.get("token_accuracy") is not None:
            targets = _supervised_targets(part["labels"])
            correct = inner_correct + output["token_accuracy"] * targets
            output["token_accuracy"] = correct / (inner_targets + targets).clamp(min=1)
        if inner_logits and output.get("logits") is not None:
            output["logits"] = torch.cat([*inner_logits, output["logits"]])
        return output

    def _row_ranges(self, kwargs: dict) -> list[tuple[int, int]] | None:
        """The micro-batches of a call this wrapper splits, or None for one forward."""
        labels = kwargs.get("labels")
        if (
            not self.model.training
            or not torch.is_grad_enabled()
            or not isinstance(labels, torch.Tensor)
            or labels.dim() != 2
            or not isinstance(kwargs.get("num_items_in_batch"), torch.Tensor | int)
        ):
            return None
        for value in kwargs.values():
            if isinstance(value, torch.Tensor) and value.dim() != 0 and value.shape[:2] != labels.shape:
                return None
        if self.trigger_tokens is not None and labels.shape[0] * self.row_tokens <= self.trigger_tokens:
            return None
        return micro_batch_row_ranges(labels.shape[0], self.row_tokens, self.bound)


def _rows(kwargs: dict, start: int, stop: int) -> dict:
    """``kwargs`` with every row-shaped tensor cut to rows ``start`` to ``stop``."""
    return {
        key: value[start:stop] if isinstance(value, torch.Tensor) and value.dim() != 0 else value
        for key, value in kwargs.items()
    }


def install_micro_batched_forward(
    model: nn.Module,
    bound: int,
    row_tokens: int,
    hold_gradient_sync: Callable[[], contextlib.AbstractContextManager],
    *,
    trigger_tokens: int | None = None,
) -> MicroBatchedForward:
    """Wrap ``model``'s forward in :class:`MicroBatchedForward`, once; returns the wrapper."""
    forward = model.forward
    if isinstance(forward, MicroBatchedForward):
        return forward
    wrapped = MicroBatchedForward(model, forward, bound, row_tokens, hold_gradient_sync, trigger_tokens=trigger_tokens)
    model.forward = wrapped
    return wrapped
