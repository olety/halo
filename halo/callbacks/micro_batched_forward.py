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
from halo.models.introspection.config_access import model_type_matches
from halo.models.introspection.unwrapping import unwrap_framework_wrappers
from halo.models.micro_batched_forward import MICRO_BATCH_TOKENS_ENV, install_micro_batched_forward
from halo.models.nemotron_h_compact_moe import COMPACT_SINGLE_PASS_ENV, is_nemotron_compact_single_pass_enabled
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Auto micro-batch parameters for Nemotron-H under HALO_NEMOTRON_COMPACT_SINGLE_PASS=1 (T > 32768 -> MB <= 24576).
_NEMOTRON_AUTO_MB_BOUND = 24576
_NEMOTRON_AUTO_MB_TRIGGER = 32768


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

    def __init__(self, bound: int, row_tokens: int, *, trigger_tokens: int | None = None):
        self.bound = bound
        self.row_tokens = row_tokens
        self.trigger_tokens = trigger_tokens

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        target = unwrap_framework_wrappers(model)
        install_micro_batched_forward(
            target,
            self.bound,
            self.row_tokens,
            functools.partial(hold_gradient_sync, target),
            trigger_tokens=self.trigger_tokens,
        )
        if is_global_main_process():
            source = (
                f"{COMPACT_SINGLE_PASS_ENV}=1 auto micro-batch (trigger>{self.trigger_tokens}, bound={self.bound})"
                if self.trigger_tokens is not None
                else f"{MICRO_BATCH_TOKENS_ENV}={self.bound}"
            )
            logger.info(
                f"{source}: a labelled training batch of rows of {self.row_tokens} "
                f"tokens runs as micro-batches of at most {max(1, self.bound // self.row_tokens)} rows from its "
                "second step on"
            )


def build_micro_batched_forward_callback(training_config, model=None) -> MicroBatchedForwardCallback | None:
    """The callback ``HALO_SFT_MICRO_BATCH_TOKENS`` (or ``HALO_NEMOTRON_COMPACT_SINGLE_PASS=1`` auto micro-batching
    on Nemotron-H for ``T > 32768``) asks for, or None when unset/off. Raises without ``max_length``."""
    bound = env_int(MICRO_BATCH_TOKENS_ENV, 0)
    if bound > 0:
        if not training_config.max_length:
            raise ValueError(
                f"{MICRO_BATCH_TOKENS_ENV} counts a micro-batch in rows of max_length tokens, and this run sets no "
                f"max_length. Set max_length, or unset {MICRO_BATCH_TOKENS_ENV}."
            )
        return MicroBatchedForwardCallback(bound, training_config.max_length)
    if (
        is_nemotron_compact_single_pass_enabled()
        and model is not None
        and model_type_matches(getattr(model, "config", None), "nemotron_h")
        and training_config.max_length
    ):
        return MicroBatchedForwardCallback(
            _NEMOTRON_AUTO_MB_BOUND,
            training_config.max_length,
            trigger_tokens=_NEMOTRON_AUTO_MB_TRIGGER,
        )
    return None
