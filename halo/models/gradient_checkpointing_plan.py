"""The gradient-checkpointing plan: how each text decoder layer checkpoints, chosen from one fully checkpointed step.
A layer recomputes everything (full), keeps the outputs of its dense matmuls and recomputes the rest (selective), or
keeps its whole forward (uncheckpointed). Every mode replays the same forward under the recompute's restored RNG state,
so losses, dropout masks and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing import _declares_non_reentrant
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 2
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)
# A matmul whose inner or output width is below this is not kept: LoRA's rank-r up projection (K = r <= 64 in Halo's
# recipes) costs little to recompute, and a power of two four times that rank leaves room for larger ones.
SELECTIVE_MIN_WIDTH = 256
# Except an output this narrow (a LoRA rank) of a contraction at least the floor wide: LoRA's down projection x A^T, whose
# recompute reads every input column to write r of them.
KEPT_RANK_MAX_WIDTH = SELECTIVE_MIN_WIDTH // 4
# Kept by the high-K mode: recompute saved per byte kept is K FLOPs for any `[S, K] @ [K, N]`, so a wide contraction
# into a narrow output (an MLP down projection, GQA's k and v) returns the most per byte.
HIGH_K_RATIO = 2.0
# The budget share each relaunch after an unfinished plan may fill; the last rung checkpoints every layer fully.
FLOOR_BUDGET_SCALES = (1.0, 0.9, 0.8, 0.65, 0.5, 0.0)
# The fewest tokens a micro-batch of a step the plan splits holds (:func:`resolve_micro_batch_rows`): under it a step
# waits on the host (Qwen3-4B's LoRA row on an H200: 0.20 s a step at 1,024 to 4,096 tokens, 0.45 s at 8,192), so its
# extra forwards cost more than the recompute they remove.
MIN_SPLIT_TOKENS = 8192
# The checkpoint function a layer had before its first policy, so switching modes never stacks wrappers.
_BASE_CHECKPOINT_FUNC_ATTR = "_halo_base_gradient_checkpointing_func"


class LayerCheckpointingMode(IntEnum):
    """From least recompute (most memory) to most."""

    UNCHECKPOINTED = 0
    SAVE_MATMULS = 1
    SAVE_HIGH_K_MATMULS = 2
    FULL = 3


SELECTIVE_MODES = (LayerCheckpointingMode.SAVE_MATMULS, LayerCheckpointingMode.SAVE_HIGH_K_MATMULS)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers). The matmul
    bytes are the most one layer's forward writes as kept matmul outputs in each selective mode; ``non_reentrant``
    is whether every layer checkpoints non-reentrantly, which the selective modes need. ``resident_bytes`` is what
    the step held before its forward (weights, optimizer state) and ``micro_batch_tokens`` the most tokens a layer
    took in one forward, 0 where unread."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int
    matmul_bytes: int = 0
    high_k_matmul_bytes: int = 0
    non_reentrant: bool = False
    resident_bytes: int = 0
    micro_batch_tokens: int = 0


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    preserves_rng_state: bool = True
    # Unpacked rows of at most max_length tokens, so a micro-batch holds at most batch x max_length (SFT's rows).
    sized_rows: bool = False
    # The forward weighs a router aux loss: router logits on and a positive router_aux_loss_coef.
    router_aux_loss: bool = False
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    """One :class:`LayerCheckpointingMode` per text decoder layer, and the floor rung it was planned on."""

    layer_modes: tuple[int, ...]
    fingerprint: dict[str, Any]
    floor_index: int = 0
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if not ctx.preserves_rng_state:
        reasons.append(
            "gradient_checkpointing_kwargs sets preserve_rng_state: false: a checkpointed layer's recompute draws new "
            "dropout masks and an unchecked layer does not, so a plan would change the gradients"
        )
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows and not ctx.sized_rows:
        reasons.append(
            "the collator does not pack the rows and no max_length bounds them, so micro-batches vary in token count "
            "with no largest to price (SFT packs them under packing: true or from a corpus pre-processed packed, and "
            "bounds its rows by max_length)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    if ctx.router_aux_loss:
        reasons.append(
            "the model weighs a router aux loss (output_router_logits with router_aux_loss_coef > 0, as moe_balancing: "
            "aux_loss sets): a checkpointed layer's adds a router gradient only where the family carries the "
            "router-logits hand-off, and an unchecked layer's always does, so a plan could change the gradients"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def _matmul_widths(op, args: tuple) -> tuple[int, int] | None:
    """``(K, N)`` of a 2-D ``aten.mm`` or ``aten.addmm``, the ops a linear layer dispatches to, or of the block-scaled
    ``aten._scaled_mm_v2`` a frozen-base FP8 linear runs (``x [M, K]``, ``w [K, N]`` first, as ``aten.mm``)."""
    if op is torch.ops.aten.mm.default or op is torch.ops.aten._scaled_mm_v2.default:
        operands = args[:2]
    elif op is torch.ops.aten.addmm.default:
        operands = args[1:3]
    else:
        return None
    if len(operands) < 2 or not all(isinstance(t, torch.Tensor) and t.ndim == 2 for t in operands):
        return None
    return operands[0].shape[1], operands[1].shape[1]


def is_kept_matmul(widths: tuple[int, int] | None, mode: LayerCheckpointingMode) -> bool:
    """Whether a selective ``mode`` keeps a matmul of these ``(K, N)`` widths; a function of the shapes alone, so the
    forward and its recompute select the same ops. Both modes keep a rank-wide output of a wide contraction (LoRA's
    ``x A^T``): the most recompute saved per byte kept."""
    if widths is None or mode not in SELECTIVE_MODES:
        return False
    k, n = widths
    if k >= SELECTIVE_MIN_WIDTH and n <= KEPT_RANK_MAX_WIDTH:
        return True
    if min(k, n) < SELECTIVE_MIN_WIDTH:
        return False
    return mode is LayerCheckpointingMode.SAVE_MATMULS or k >= HIGH_K_RATIO * n


def _selective_policy(mode: LayerCheckpointingMode) -> Callable:
    def policy(ctx, op, *args, **kwargs) -> CheckpointPolicy:
        if is_kept_matmul(_matmul_widths(op, args), mode):
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return policy


class MatmulOutputBytes(TorchDispatchMode):
    """Counts, over the ops it sees, the output bytes each selective mode would keep. The probe runs it around one
    layer's forward in the measured step only."""

    def __init__(self):
        super().__init__()
        self.kept = dict.fromkeys(SELECTIVE_MODES, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        widths = _matmul_widths(func, args)
        if widths is not None and isinstance(out, torch.Tensor):
            for mode in SELECTIVE_MODES:
                if is_kept_matmul(widths, mode):
                    self.kept[mode] += out.numel() * out.element_size()
        return out


def build_selective_checkpoint_func(inner: Callable, mode: LayerCheckpointingMode) -> Callable:
    """``inner`` (the layer's non-reentrant checkpoint function, scoped or bare) under ``mode``'s selective policy.
    The kept outputs come back unchanged on recompute; a later in-place write to one raises there, as the contexts
    refuse a mutated cache entry."""
    if not _declares_non_reentrant(inner):
        raise ValueError(
            f"{mode.name} needs use_reentrant=False: torch's selective checkpoint contexts run on the non-reentrant "
            f"checkpoint only."
        )
    context_fn = functools.partial(create_selective_checkpoint_contexts, _selective_policy(mode))

    @functools.wraps(inner)
    def selective(function: Callable, *args, **kwargs):
        return inner(function, *args, context_fn=context_fn, **kwargs)

    if getattr(inner, "_ep_scoped", False):
        selective._ep_scoped = True
    return selective


def layer_extra_bytes(step: StepMemory, mode: int) -> int:
    """What one layer in ``mode`` holds from its forward to its backward beyond a fully checkpointed one."""
    mode = LayerCheckpointingMode(mode)
    if mode is LayerCheckpointingMode.UNCHECKPOINTED:
        return step.layer_recompute_bytes - step.layer_input_bytes
    if mode is LayerCheckpointingMode.SAVE_MATMULS:
        return step.matmul_bytes
    if mode is LayerCheckpointingMode.SAVE_HIGH_K_MATMULS:
        return step.high_k_matmul_bytes
    return 0


def predict_peak(step: StepMemory, layer_modes: Sequence[int]) -> int:
    """The head phase holds every layer's extra; the backward runs from the last layer down, so at layer ``i`` layers
    ``0..i`` still hold theirs. A checkpointed layer recomputes at the fully checkpointed backward peak (its kept
    matmuls count among what the recompute would allocate; only a surplus over that adds), and an uncheckpointed one
    runs its backward without that recompute. The optimizer phase, after the activations are freed, is the same under
    every plan."""
    extras = [layer_extra_bytes(step, mode) for mode in layer_modes]
    peak = max(step.peak, step.head_phase_peak + sum(extras))
    below = 0
    for mode, extra in zip(layer_modes, extras, strict=True):
        if mode == LayerCheckpointingMode.UNCHECKPOINTED:
            peak = max(peak, step.backward_peak - step.layer_recompute_bytes + below + extra)
        else:
            peak = max(peak, step.backward_peak + below + max(0, extra - step.layer_recompute_bytes))
        below += extra
    return peak


def resolve_largest_micro_batch_memory(
    step: StepMemory, largest_tokens: int | None, *, dense_attention: bool = False
) -> StepMemory:
    """``step`` priced for a micro-batch of ``largest_tokens`` (:func:`resolve_micro_batch_memory`), as packs fill
    unevenly and the measured step need not hold the run's largest. ``step`` itself when it held at least that many
    tokens or the size is unknown."""
    measured = step.micro_batch_tokens
    if not largest_tokens or not measured or largest_tokens <= measured:
        return step
    return resolve_micro_batch_memory(step, largest_tokens, dense_attention=dense_attention)


def resolve_micro_batch_memory(step: StepMemory, tokens: int, *, dense_attention: bool = False) -> StepMemory:
    """``step`` priced for a micro-batch of ``tokens``, more or fewer than it measured: every activation term, and every
    forward and backward peak over ``resident_bytes``, scales by the token ratio, or by its square under
    ``dense_attention``, whose scores span the whole flattened pack. An optimizer-phase step peak holds no activations
    and stays; the reserved peak keeps its ratio to the peak."""
    measured = step.micro_batch_tokens
    power = 2 if dense_attention else 1

    def scaled(value: int) -> int:
        return value * tokens**power // measured**power

    def scaled_over_resident(value: int) -> int:
        return step.resident_bytes + scaled(max(0, value - step.resident_bytes))

    backward_peak = scaled_over_resident(step.backward_peak)
    peak = max(step.peak, backward_peak) if step.peak > step.backward_peak else scaled_over_resident(step.peak)
    return replace(
        step,
        peak=peak,
        head_phase_peak=scaled_over_resident(step.head_phase_peak),
        backward_peak=backward_peak,
        layer_recompute_bytes=scaled(step.layer_recompute_bytes),
        layer_input_bytes=scaled(step.layer_input_bytes),
        reserved_peak=step.reserved_peak * peak // max(step.peak, 1),
        matmul_bytes=scaled(step.matmul_bytes),
        high_k_matmul_bytes=scaled(step.high_k_matmul_bytes),
        micro_batch_tokens=tokens,
    )


def resolve_micro_batch_rows(step: StepMemory, rows: int, plan: Callable[[StepMemory], tuple[int, ...]]) -> int | None:
    """The most rows one forward runs when a step of ``rows`` equal rows, measured in one forward as ``step``, runs as
    micro-batches of whole rows, or None for one forward. Only a step whose one forward ``plan`` checkpoints splits:
    into the largest micro-batches it prices with every layer uncheckpointed, else into the smallest, when their
    layers recompute no more than the one forward's and some less. A micro-batch holds at least
    :data:`MIN_SPLIT_TOKENS` tokens. Priced linear in rows, as each row's attention scores are its own."""
    length, remainder = divmod(step.micro_batch_tokens, rows)
    if remainder or not length:
        return None
    fewest = max(1, -(-MIN_SPLIT_TOKENS // length))
    one_forward = plan(step)
    if fewest >= rows or all(mode == LayerCheckpointingMode.UNCHECKPOINTED for mode in one_forward):
        return None
    for micro_rows in range(rows - 1, fewest - 1, -1):
        modes = plan(resolve_micro_batch_memory(step, micro_rows * length))
        if all(mode == LayerCheckpointingMode.UNCHECKPOINTED for mode in modes):
            return micro_rows
    lighter = zip(sorted(modes), sorted(one_forward), strict=True)
    return fewest if modes != one_forward and all(split <= one for split, one in lighter) else None


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def layer_modes_by_count(num_layers: int, *, uncheckpointed: int, matmuls: int, high_k: int) -> tuple[int, ...]:
    """The lighter modes on the last layers, whose saved state the backward frees first."""
    full = num_layers - uncheckpointed - matmuls - high_k
    if min(full, uncheckpointed, matmuls, high_k) < 0:
        raise ValueError(f"{uncheckpointed} + {matmuls} + {high_k} modes for {num_layers} layers")
    return (
        (LayerCheckpointingMode.FULL,) * full
        + (LayerCheckpointingMode.SAVE_HIGH_K_MATMULS,) * high_k
        + (LayerCheckpointingMode.SAVE_MATMULS,) * matmuls
        + (LayerCheckpointingMode.UNCHECKPOINTED,) * uncheckpointed
    )


def _selective_modes_pay(step: StepMemory) -> bool:
    """The selective modes need a non-reentrant checkpoint, and keep less than an uncheckpointed layer holds."""
    return step.non_reentrant and 0 < step.matmul_bytes < layer_extra_bytes(
        step, LayerCheckpointingMode.UNCHECKPOINTED
    )


def _most_layers_that_fit(limit: int, build: Callable[[int], tuple[int, ...]], fits: Callable) -> int:
    """The largest ``k <= limit`` whose plan fits, scanning down: a layer leaving recompute drops its scratch as it
    raises the head phase, so the fit is not monotone in ``k`` near zero."""
    return next((k for k in range(limit, 0, -1) if fits(build(k))), 0)


def resolve_layer_modes(
    step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0, max_extra_bytes: int | None = None
) -> tuple[tuple[int, ...], int]:
    """The least-recompute plan whose predicted peak fits ``FLOOR_BUDGET_SCALES[floor_index]`` of the budget, with that
    prediction. Layers move up by the most recompute saved per byte held: full to high-K matmuls kept, to every dense
    matmul kept, to uncheckpointed. ``max_extra_bytes`` (from a relaunch after an unfinished plan) bounds what the
    plan may hold beyond full checkpointing from above, exclusive."""
    full = (LayerCheckpointingMode.FULL,) * num_layers
    budget = int(budget_bytes * FLOOR_BUDGET_SCALES[min(floor_index, len(FLOOR_BUDGET_SCALES) - 1)])

    def fits(modes: tuple[int, ...]) -> bool:
        extra = sum(layer_extra_bytes(step, mode) for mode in modes)
        return (max_extra_bytes is None or extra < max_extra_bytes) and predict_peak(step, modes) <= budget

    def resolved(modes: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
        return tuple(int(mode) for mode in modes), predict_peak(step, modes)

    if num_layers == 0 or budget == 0:
        return resolved(full)
    unchecked = (LayerCheckpointingMode.UNCHECKPOINTED,) * num_layers
    if fits(unchecked):
        # No selective layer: its dispatch mode costs host time per op, which a short row cannot hide.
        return resolved(unchecked)
    if not _selective_modes_pay(step):
        count = _most_layers_that_fit(
            num_layers, lambda k: layer_modes_by_count(num_layers, uncheckpointed=k, matmuls=0, high_k=0), fits
        )
        return resolved(layer_modes_by_count(num_layers, uncheckpointed=count, matmuls=0, high_k=0))
    high_k = num_layers
    if step.high_k_matmul_bytes > 0:
        high_k = _most_layers_that_fit(
            num_layers, lambda k: layer_modes_by_count(num_layers, uncheckpointed=0, matmuls=0, high_k=k), fits
        )
    if step.high_k_matmul_bytes > 0:
        matmuls = _most_layers_that_fit(
            high_k,
            lambda k: layer_modes_by_count(num_layers, uncheckpointed=0, matmuls=k, high_k=high_k - k),
            fits,
        )
    else:
        matmuls = _most_layers_that_fit(
            num_layers, lambda k: layer_modes_by_count(num_layers, uncheckpointed=0, matmuls=k, high_k=0), fits
        )
        high_k = matmuls
    uncheckpointed = _most_layers_that_fit(
        matmuls,
        lambda k: layer_modes_by_count(num_layers, uncheckpointed=k, matmuls=matmuls - k, high_k=high_k - matmuls),
        fits,
    )
    return resolved(
        layer_modes_by_count(
            num_layers, uncheckpointed=uncheckpointed, matmuls=matmuls - uncheckpointed, high_k=high_k - matmuls
        )
    )


def describe_layer_modes(layer_modes: Sequence[int]) -> str:
    counts = {mode: 0 for mode in LayerCheckpointingMode}
    for mode in layer_modes:
        counts[LayerCheckpointingMode(mode)] += 1
    return ", ".join(f"{mode.name.lower()}={counts[mode]}" for mode in reversed(LayerCheckpointingMode))


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One rung below a plan the previous run ended before finishing on (an OOM, a crash or a preemption), so a plan
    never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    if len(record.layer_modes) != num_layers:
        raise ValueError(
            f"The checkpointing plan record holds {len(record.layer_modes)} layer modes, not one per each of the "
            f"{num_layers} layers."
        )
    return min(record.floor_index + 1, len(FLOOR_BUDGET_SCALES) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def _base_checkpoint_func(layer: GradientCheckpointingLayer) -> Callable:
    base = getattr(layer, _BASE_CHECKPOINT_FUNC_ATTR, None)
    if base is None:
        base = layer._gradient_checkpointing_func
        setattr(layer, _BASE_CHECKPOINT_FUNC_ATTR, base)
    return base


def apply_checkpointing_policy(model: torch.nn.Module, layer_modes: Sequence[int]) -> int:
    """Only the flags and the layers' own checkpoint functions move, as ``gradient_checkpointing_disable``/``enable``
    would replace the installed scoped checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    if len(layer_modes) != len(layers):
        raise ValueError(f"{len(layer_modes)} layer modes for {len(layers)} text decoder layers")
    for layer, raw in zip(layers, layer_modes, strict=True):
        mode = LayerCheckpointingMode(raw)
        base = _base_checkpoint_func(layer)
        selective = mode in SELECTIVE_MODES
        layer._gradient_checkpointing_func = build_selective_checkpoint_func(base, mode) if selective else base
        layer.gradient_checkpointing = mode is not LayerCheckpointingMode.UNCHECKPOINTED
    return sum(layer.gradient_checkpointing for layer in layers)
