"""``gradient_checkpointing_plan``: measure one fully checkpointed step, agree a lighter per-layer plan across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import functools
import gc
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.data.collators.collator_rules import rank_micro_batch_tokens
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_flag
from halo.hardware import detect_gpu_model
from halo.kernels.frozen_fp8_linear import kept_transpose_bytes, release_kept_transposes
from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation
from halo.models.chunked_head_loss import (
    apply_planned_micro_batch_tokens,
    find_planned_micro_batch_model,
    micro_batch_forward_tokens,
    micro_batch_splits,
)
from halo.models.gradient_checkpointing import _declares_non_reentrant, in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    FLOOR_BUDGET_SCALES,
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    SELECTIVE_MODES,
    GradientCheckpointingPlan,
    LayerCheckpointingMode,
    MatmulOutputBytes,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    describe_layer_modes,
    fingerprint_mismatches,
    layer_extra_bytes,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    refusal_reasons,
    reject_unplannable_run,
    resolve_largest_micro_batch_memory,
    resolve_layer_modes,
    resolve_micro_batch_rows,
)
from halo.models.introspection.loops import is_looped
from halo.models.moe.config_fields import resolve_active_router_aux_loss_coef
from halo.runtime.consensus import (
    DeferredRankFailure,
    agree_across_ranks,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)
# On unpacked rows the plan prices the largest micro-batch from the measured one. An explicit ``auto`` takes a measured
# step holding at least this share of it; the default takes only a step that held all of it, so a run base trains with
# full checkpointing never rests on a stretched price.
UNPACKED_MIN_MEASURED_SHARE = 0.5

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Before the measured step the plan collects Python's garbage and returns the caching allocator's free cached blocks to
# the device, so the step's reservation does not depend on where step 1 left its free blocks: on the 30B LoRA row at
# 4096x1 (one H200) the measured reservation spread over four launches fell from 3.07 to 0.196 GiB. ``0`` turns it off.
RELEASE_CACHE_BEFORE_MEASURE_ENV = "HALO_GRADIENT_CHECKPOINTING_PLAN_RELEASE_CACHE"
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6
# A rank with no unfinished record bounds the relaunch cap's world MIN from above.
_NO_EXTRA_CAP = 2**62


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def release_cached_blocks() -> None:
    """Collect Python's garbage, then return the caching allocator's free cached blocks to the device."""
    gc.collect()
    torch.cuda.empty_cache()


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and token count, the bytes held before the
    step and the peak before the optimizer step. transformers checkpoints a layer's ``forward``, inside its module
    hooks, so only the checkpointed function runs again in the recompute. Early stop is off for the step, so a
    non-reentrant recompute runs to its layer's end. Under ``count_matmuls`` each non-reentrant layer's forward also
    runs under :class:`MatmulOutputBytes`, for the bytes a selective mode would keep; otherwise those read 0, which
    leaves the plan whole-layer modes only."""

    def __init__(self, model, reader: MemoryReader, *, count_matmuls: bool = True):
        self._reader = reader
        self._resident = reader.allocated()
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._tokens = 0
        self._kept = dict.fromkeys(SELECTIVE_MODES, 0)
        self._in_backward_recompute = False
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        self._non_reentrant = all(_declares_non_reentrant(func) for func in self._checkpoint_funcs.values())
        self._count_matmuls = count_matmuls and self._non_reentrant
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = self._measuring(checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        peak = self._reader.peak()
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
            matmul_bytes=self._kept[LayerCheckpointingMode.SAVE_MATMULS],
            high_k_matmul_bytes=self._kept[LayerCheckpointingMode.SAVE_HIGH_K_MATMULS],
            non_reentrant=self._non_reentrant,
            resident_bytes=self._resident,
            micro_batch_tokens=self._tokens,
        )

    def _measuring(self, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, function), *args, **kwargs)

        return measuring

    def _measure(self, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._layer_input = args[0].untyped_storage().nbytes()
                if args[0].dim() > 1:
                    self._tokens = max(self._tokens, args[0].numel() // args[0].shape[-1])
            if not self._count_matmuls:
                return function(*args, **kwargs)
            with MatmulOutputBytes() as counter:
                output = function(*args, **kwargs)
            for mode, kept in counter.kept.items():
                self._kept[mode] = max(self._kept[mode], kept)
            return output
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        self._recompute.append(self._reader.allocated() - start)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input and the non-reentrant flag take the world MIN and the rest the MAX, since
    the prediction shrinks with the input and grows with the peaks, recompute and kept bytes, and the budget shrinks
    with non-torch bytes and the reserved ratio. The ratio is each rank's own; the world's reserved peak is the world
    peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch, matmuls, high_k, reentrant = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
            local.matmul_bytes,
            local.high_k_matmul_bytes,
            int(not local.non_reentrant),
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(
        peak, head, backward, recompute, -neg_input, reserved, non_torch, matmuls, high_k, non_reentrant=not reentrant
    )


def without_resident_bytes(step: StepMemory, n: int) -> StepMemory:
    """``step`` without ``n`` bytes it held from before its forward to its end: out of every peak and the reserve."""
    return replace(
        step,
        peak=step.peak - n,
        head_phase_peak=step.head_phase_peak - n,
        backward_peak=step.backward_peak - n,
        reserved_peak=step.reserved_peak - n,
        resident_bytes=max(0, step.resident_bytes - n),
    )


def resolve_plan_with_kept_memory(
    world: StepMemory, kept_bytes: int, plan: Callable[[StepMemory], tuple[tuple[int, ...], int, int]]
) -> tuple[StepMemory, tuple[int, ...], int, int, bool]:
    """``world`` and its plan (modes, predicted peak, budget), and whether the run releases ``kept_bytes`` of resident
    memory it holds only to save work (the frozen FP8 weights' kept transposes): they stay only where the plan priced
    without them is the same plan, so keeping them never moves a layer to more recompute. Released, the plan is the
    one priced without them."""
    modes, predicted, budget = plan(world)
    if kept_bytes <= 0:
        return world, modes, predicted, budget, False
    freed = without_resident_bytes(world, kept_bytes)
    freed_modes, freed_predicted, freed_budget = plan(freed)
    if freed_modes == modes:
        return world, modes, predicted, budget, False
    return freed, freed_modes, freed_predicted, freed_budget, True


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**{**raw, "layer_modes": tuple(raw["layer_modes"])})


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> tuple[int, tuple[int, ...] | None]:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan, and the layer modes of that
    unfinished plan on this rank (None where this rank's copy sets no floor). Each rank reads its own node's copy and
    the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run plans in {FLOOR_BUDGET_SCALES[world_floor]:.0%} of the budget "
                f"and holds less than that plan held. Delete the file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor, (record.layer_modes if floor else None)


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
    sized_rows: bool = False,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them;
    ``sized_rows``: the script drops every row over ``max_length``, which holds once ``max_length`` is set."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
        preserves_rng_state=bool(gc_kwargs.get("preserve_rng_state", True)),
        sized_rows=sized_rows
        and rank_micro_batch_tokens(1, getattr(training_config, "max_length", None), parallelism_config.cp_size)
        is not None,
        router_aux_loss=resolve_active_router_aux_loss_coef(model) > 0,
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint each layer only as much as
    the budget needs from the next step on, at ``floor_index``'s budget share and holding less than
    ``failed_layer_modes`` held, the step priced for a micro-batch of ``largest_micro_batch_tokens`` (its attention
    scores spanning the pack under ``dense_attention``). ``selective_modes`` lets it keep a layer's matmul outputs.
    ``release_cache_before_measure`` runs :func:`release_cached_blocks` as the measured step begins. On one process
    whose labelled forward takes the plan's bound, a measured step of ``step_rows`` rows that one forward would
    checkpoint runs as micro-batches from the next step (:func:`resolve_micro_batch_rows`), which is measured instead.
    The record is written unfinished and train end marks it finished, so the next run knows whether this one survived
    its plan. A step in which no checkpointed layer recomputed raises under ``refuse_unplannable`` and otherwise keeps
    the configured checkpointing."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        failed_layer_modes: tuple[int, ...] | None = None,
        largest_micro_batch_tokens: int | None = None,
        dense_attention: bool = False,
        selective_modes: bool = True,
        refuse_unplannable: bool = True,
        release_cache_before_measure: bool = True,
        step_rows: int | None = None,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.refuse_unplannable = refuse_unplannable
        self.total_device_bytes = total_device_bytes
        self.largest_micro_batch_tokens = largest_micro_batch_tokens
        self.dense_attention = dense_attention
        self.selective_modes = selective_modes
        self.floor_index = floor_index
        self.failed_layer_modes = failed_layer_modes
        self.release_cache_before_measure = release_cache_before_measure
        self.step_rows = step_rows
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._measure_step = MEASURE_STEP
        self._split_resolved = False
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == self._measure_step:
            if self.release_cache_before_measure:
                release_cached_blocks()
            self._probe = StepMemoryProbe(model, self.reader, count_matmuls=self.selective_modes)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        unmeasured = self._unmeasured_reason(reading)
        # COLLECTIVE: whichever rank read too little, every rank keeps its policy or raises.
        if not self.refuse_unplannable and rank_max([int(unmeasured is not None)])[0]:
            if is_global_main_process():
                logger.info(
                    "Gradient checkpointing keeps its configured policy, no plan: "
                    f"{unmeasured or 'another rank measured too little'}."
                )
            return
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(unmeasured, "The checkpointing plan's measurement")
        priced = resolve_largest_micro_batch_memory(
            reading, self.largest_micro_batch_tokens, dense_attention=self.dense_attention
        )
        world = step_memory_across_ranks(priced)
        held = _NO_EXTRA_CAP
        if self.failed_layer_modes is not None:
            held = sum(layer_extra_bytes(world, mode) for mode in self.failed_layer_modes)
        # COLLECTIVE: a rank whose node kept no unfinished copy plans under the cap of one that did.
        held = rank_min([held])[0]

        def plan(step: StepMemory) -> tuple[tuple[int, ...], int, int]:
            budget = plan_budget_bytes(step, self.total_device_bytes, self.context.ep_group_size)
            modes, predicted = resolve_layer_modes(
                step, self.context.num_layers, budget, self.floor_index, None if held == _NO_EXTRA_CAP else held
            )
            return modes, predicted, budget

        if self._split_into_micro_batches(model, priced, plan, state.global_step):
            return
        # COLLECTIVE: every rank prices the largest kept copy, so the ranks release together or not at all.
        kept = rank_max([kept_transpose_bytes()])[0]
        world, modes, predicted, budget, release = resolve_plan_with_kept_memory(world, kept, plan)
        if release:
            release_kept_transposes()
        self.plan = GradientCheckpointingPlan(
            layer_modes=modes, fingerprint=self.context.fingerprint, floor_index=self.floor_index
        )
        agree_plan(self.plan)
        apply_checkpointing_policy(model, modes)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at {FLOOR_BUDGET_SCALES[self.floor_index]:.0%} of the budget" if self.floor_index else ""
            )
            verdict = "released: the plan without them differs" if release else "kept: the plan is the same"
            kept_note = f"; the kept FP8 transposes ({kept / gib:.2f} GiB) {verdict}" if kept else ""
            logger.info(
                f"Checkpointing plan at step {state.global_step}: {describe_layer_modes(modes)}{floor}{kept_note}; "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB, its dense matmul outputs "
                f"{world.matmul_bytes / gib:.3f} GiB; priced for {priced.micro_batch_tokens} tokens per micro-batch, "
                f"this rank measured {reading.micro_batch_tokens})."
            )

    def _split_into_micro_batches(self, model, priced: StepMemory, plan: Callable, step: int) -> bool:
        """Once per run, on one process whose labelled forward takes the plan's bound
        (:func:`find_planned_micro_batch_model`): whether the measured step, ``priced`` for one forward, now runs as the
        micro-batches :func:`resolve_micro_batch_rows` picks, its bound set and the next step measured instead."""
        if self._split_resolved or self.step_rows is None or get_global_world_size() > 1:
            return False
        self._split_resolved = True
        target = find_planned_micro_batch_model(model)
        if target is None:
            return False
        rows = resolve_micro_batch_rows(priced, self.step_rows, lambda step_memory: plan(step_memory)[0])
        if rows is None:
            return False
        length = priced.micro_batch_tokens // self.step_rows
        apply_planned_micro_batch_tokens(target, rows * length)
        splits = micro_batch_splits(rows * length, self.step_rows, length, min_bounds=1)
        self.largest_micro_batch_tokens = length * max(stop - start for start, stop in splits)
        self._measure_step = self._steps_begun + 1
        if is_global_main_process():
            logger.info(
                f"Checkpointing plan at step {step}: one forward of {priced.micro_batch_tokens} tokens would run "
                f"{describe_layer_modes(plan(priced)[0])}, so each step runs as {len(splits)} micro-batches of at most "
                f"{self.largest_micro_batch_tokens} tokens from the next, which the plan measures."
            )
        return True

    def _unmeasured_reason(self, reading: StepMemory | None) -> str | None:
        """Why this rank's measured step cannot price the run: no layer recomputed (a trunk holding no graph), or on
        unpacked rows a micro-batch short of the largest the rows can make: under the default any shortfall, under an
        explicit ``auto`` one below :data:`UNPACKED_MIN_MEASURED_SHARE` of it, which the price would stretch too
        far."""
        if reading is None:
            return "no checkpointed layer recomputed in the measured step (no decoder layer holds a graph)"
        largest = self.largest_micro_batch_tokens
        if self.context.packed_rows or largest is None:
            return None
        measured = reading.micro_batch_tokens or 0
        share = UNPACKED_MIN_MEASURED_SHARE if self.refuse_unplannable else 1.0
        if measured >= share * largest:
            return None
        return (
            f"the measured step's longest unpacked micro-batch held {measured} of the {largest} tokens a "
            f"micro-batch can reach, under {share:.0%} of it"
        )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def _trains_on_gpu(training_config) -> bool:
    """Whether this rank trains on a CUDA device: the host has one and the run is not placed on the CPU."""
    return torch.cuda.is_available() and not getattr(training_config, "use_cpu", False)


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
    sized_rows: bool = False,
    refuse_unplannable: bool = True,
) -> GradientCheckpointingPlanCallback | None:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ;
    without ``refuse_unplannable`` such a run keeps its own checkpointing and gets None on every rank, whichever
    rank found the reason."""
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        sized_rows=sized_rows,
    )
    on_gpu = _trains_on_gpu(training_config)
    if not refuse_unplannable:
        reasons = refusal_reasons(context) + ([] if on_gpu else ["no GPU"])
        if rank_max([int(bool(reasons))])[0]:
            if is_global_main_process() and context.gradient_checkpointing:
                logger.info(
                    "Gradient checkpointing keeps its configured policy, no plan: "
                    f"{'; '.join(reasons) or 'another rank cannot take one'}."
                )
            return None
    reject_across_ranks(
        None if on_gpu else "gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.",
        "The gradient-checkpointing plan",
        ValueError,
    )
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    if not refuse_unplannable and not agree_across_ranks(fingerprint):
        if is_global_main_process():
            logger.info(
                "Gradient checkpointing keeps its configured policy, no plan: the plan's inputs differ across "
                "ranks (a mixed cluster)."
            )
        return None
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index, failed_layer_modes = restore_recompute_floor(
        training_config.output_dir, fingerprint, context.num_layers
    )
    # sdpa can route a layer to flex attention, a higher-order op the matmul counter has no rule for, so only a flash
    # kernel's layers take the selective modes.
    flash_attention = is_flash_attn_implementation(effective_attn_implementation(model.config))
    return GradientCheckpointingPlanCallback(
        context,
        total_device_bytes=total_device_bytes,
        floor_index=floor_index,
        failed_layer_modes=failed_layer_modes,
        largest_micro_batch_tokens=micro_batch_forward_tokens(
            rank_micro_batch_tokens(
                training_config.per_device_train_batch_size,
                getattr(training_config, "max_length", None),
                parallelism_config.cp_size,
            ),
            training_config.per_device_train_batch_size,
            getattr(training_config, "max_length", None),
        ),
        dense_attention=not flash_attention,
        selective_modes=flash_attention,
        refuse_unplannable=refuse_unplannable,
        release_cache_before_measure=env_flag(RELEASE_CACHE_BEFORE_MEASURE_ENV, True),
        step_rows=training_config.per_device_train_batch_size,
    )
