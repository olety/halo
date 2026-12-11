"""``HALO_SFT_MICRO_BATCH_TOKENS``: install the micro-batched labelled forward on the trained model at train begin, with
the hold that keeps an inner micro-batch's backward from reducing or resharding what the step's last backward will."""

from __future__ import annotations

import contextlib
import functools
import logging

import torch.nn as nn
from accelerate.state import GradientState
from transformers import TrainerCallback

from halo.distributed.fsdp import fsdp2_param_groups
from halo.env import env_int
from halo.models.introspection.unwrapping import unwrap_framework_wrappers
from halo.models.micro_batched_forward import MICRO_BATCH_TOKENS_ENV, install_micro_batched_forward
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def hold_gradient_sync(model: nn.Module):
    """Inside: accelerate's gradient state reads as a window's inner micro-step, so the EP router and replicated
    parameters' all-reduce hooks wait, and every FSDP2 group of ``model`` keeps its parameters gathered and its
    gradient unreduced, as ``set_requires_gradient_sync(False)`` and ``set_reshard_after_backward(False)`` set them.
    Every setting is restored on exit, so the last backward reduces the summed gradient once."""
    state = GradientState()
    groups = fsdp2_param_groups(model)
    sync_gradients = state.sync_gradients
    saved = [(group.reduce_grads, group.all_reduce_grads, group.reshard_after_backward) for group in groups]
    state._set_sync_gradients(False)
    for group in groups:
        group.reduce_grads = group.all_reduce_grads = group.reshard_after_backward = False
    try:
        yield
    finally:
        state._set_sync_gradients(sync_gradients)
        for group, (reduce_grads, all_reduce_grads, reshard_after_backward) in zip(groups, saved, strict=True):
            group.reduce_grads, group.all_reduce_grads = reduce_grads, all_reduce_grads
            group.reshard_after_backward = reshard_after_backward


class MicroBatchedForwardCallback(TrainerCallback):
    """At train begin, after every wrap and forward patch, the trained model's forward runs a labelled training batch
    as micro-batches of at most ``bound`` tokens in whole rows of ``row_tokens`` (the run's max_length, the same on
    every rank, so the ranks of an EP group run the same micro-batches)."""

    def __init__(self, bound: int, row_tokens: int):
        self.bound = bound
        self.row_tokens = row_tokens

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        target = unwrap_framework_wrappers(model)
        install_micro_batched_forward(
            target, self.bound, self.row_tokens, functools.partial(hold_gradient_sync, target)
        )
        if is_global_main_process():
            logger.info(
                f"{MICRO_BATCH_TOKENS_ENV}={self.bound}: a labelled training batch of rows of {self.row_tokens} "
                f"tokens runs as micro-batches of at most {max(1, self.bound // self.row_tokens)} rows from its "
                "second step on"
            )


def build_micro_batched_forward_callback(training_config) -> MicroBatchedForwardCallback | None:
    """The callback ``HALO_SFT_MICRO_BATCH_TOKENS`` asks for, or None when it is unset or 0. Raises without a
    ``max_length``, the row width the micro-batches are counted in."""
    bound = env_int(MICRO_BATCH_TOKENS_ENV, 0)
    if bound <= 0:
        return None
    if not training_config.max_length:
        raise ValueError(
            f"{MICRO_BATCH_TOKENS_ENV} counts a micro-batch in rows of max_length tokens, and this run sets no "
            f"max_length. Set max_length, or unset {MICRO_BATCH_TOKENS_ENV}."
        )
    return MicroBatchedForwardCallback(bound, training_config.max_length)
