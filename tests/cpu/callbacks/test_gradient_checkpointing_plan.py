"""``gradient_checkpointing_plan``: the per-layer prediction, mode switch, refusals, consensus and record, and the
bitwise training under every mode. Exact live bytes come from a ``TorchDispatchMode`` ledger, the CPU stand-in for
``torch.cuda.memory_allocated``."""

import dataclasses
import functools
import gc
import json
import os
import sys
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig, get_peft_model
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.modeling_layers import GradientCheckpointingLayer
from trl import SFTConfig

from halo.callbacks import gradient_checkpointing_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
    StepMemoryProbe,
    agree_plan,
    build_gradient_checkpointing_plan_callback,
    build_plan_context,
    build_plan_fingerprint,
    restore_recompute_floor,
    save_gradient_checkpointing_plan,
    step_memory_across_ranks,
)
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.data.collators.collator_rules import rank_micro_batch_tokens
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints import script as script_entry
from halo.entrypoints.script import ScriptContext, configure_balancing_and_build_callbacks
from halo.models import chunked_head_loss
from halo.models import gradient_checkpointing_plan as plan_model
from halo.models.chunked_head_loss import find_planned_micro_batch_model, install_chunked_head_loss
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    DENSE_BUDGET_FRACTION,
    FLOOR_BUDGET_SCALES,
    GradientCheckpointingPlan,
    LayerCheckpointingMode,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    layer_extra_bytes,
    layer_modes_by_count,
    plan_budget_bytes,
    plan_layers,
    predict_peak,
    recompute_floor_index,
    refusal_reasons,
    reject_unplannable_run,
    resolve_largest_micro_batch_memory,
    resolve_layer_modes,
    resolve_micro_batch_memory,
    resolve_micro_batch_rows,
)
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.moe.router_aux_gradient import install_router_aux_gradient
from tests.common.gloo import run_gloo_ranks
from tests.common.repo import load_script_module
from tests.common.tiny_models import (
    TINY_BAILING_LING3_MLA_FAMILY,
    TINY_BAILING_RING_FAMILY,
    TINY_DENSE_ATTENTION_FAMILIES,
    TINY_DENSE_FAMILIES,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    TINY_QWEN3_VL_FAMILY,
    TINY_SLIDING_DENSE_FAMILIES,
    TINY_UNWRAPPED_COMPOSITE_FAMILIES,
    TINY_UNWRAPPED_MOE_FAMILY,
    tiny_family_model,
)

LAYERS = 8
WORLD = 4
VOCAB = 4096
SEQ = 512
FINGERPRINT = {"model": "tiny", "max_length": SEQ, "world_size": WORLD}
# Above any tiny step's peak: the allocator peak a transient allocation leaves before the measured step.
SPIKE_BYTES = 256 * 2**20
# The Bailing remote code checkpoints at the model level, so no plan applies.
ROSTER = {
    **{f"moe/{name}": family for name, family in TINY_MOE_FAMILIES.items()},
    **{f"vlm/{name}": family for name, family in TINY_MOE_VLM_FAMILIES.items()},
    **{f"dense/{name}": family for name, family in TINY_DENSE_FAMILIES.items()},
    **{f"sliding/{name}": family for name, family in TINY_SLIDING_DENSE_FAMILIES.items()},
    **{f"attn/{name}": family for name, family in TINY_DENSE_ATTENTION_FAMILIES.items()},
    "moe/mixtral": TINY_UNWRAPPED_MOE_FAMILY,
    "moe/bailing_ring": TINY_BAILING_RING_FAMILY,
    "moe/bailing_ling3_mla": TINY_BAILING_LING3_MLA_FAMILY,
    "vlm/qwen3_vl": TINY_QWEN3_VL_FAMILY,
}
MODEL_LEVEL_CHECKPOINTING = {"moe/bailing_moe", "moe/bailing_ring", "moe/bailing_ling3_mla"}
# Every text projection of Muse Glimmer's decoder layers, the recipe's LoRA targets.
GLIMMER_TEXT_PROJECTIONS = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))"
# The tiny models' projections are 64 to 256 wide: this width lets the selective modes keep some and skip others.
TINY_SELECTIVE_MIN_WIDTH = 128
FULL, HIGH_K, MATMULS, UNCHECKED = (
    LayerCheckpointingMode.FULL,
    LayerCheckpointingMode.SAVE_HIGH_K_MATMULS,
    LayerCheckpointingMode.SAVE_MATMULS,
    LayerCheckpointingMode.UNCHECKPOINTED,
)


def _modes(*counts: int) -> tuple[int, ...]:
    """``(uncheckpointed, matmuls, high_k)`` layers of :data:`LAYERS`, the rest full."""
    uncheckpointed, matmuls, high_k = (*counts, 0, 0)[:3]
    modes = layer_modes_by_count(LAYERS, uncheckpointed=uncheckpointed, matmuls=matmuls, high_k=high_k)
    return tuple(int(m) for m in modes)


def _every(k: int) -> tuple[int, ...]:
    """transformers' ``every_n_layers`` stride: layer ``i`` full when ``i % k == 0``."""
    return tuple(int(FULL if i % k == 0 else UNCHECKED) for i in range(LAYERS))


ALL_UNCHECKED = _modes(LAYERS)
ALL_FULL = _modes(0)


class _LiveBytes(TorchDispatchMode):
    """Exact live bytes of every op output (released by storage weakref)."""

    def __init__(self):
        super().__init__()
        self.live, self.cur, self.peak = {}, 0, 0

    def _add(self, t):
        if isinstance(t, torch.Tensor):
            storage = t.untyped_storage()
            key = storage.data_ptr()
            if key not in self.live and storage.nbytes():
                self.live[key] = storage.nbytes()
                self.cur += storage.nbytes()
                self.peak = max(self.peak, self.cur)
                weakref.finalize(storage, self._free, key)

    def _free(self, key):
        self.cur -= self.live.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tree_map(self._add, out)
        return out

    def reset_peak(self):
        self.peak = self.cur


def _reader(tracker: _LiveBytes) -> MemoryReader:
    # The ledger has no caching allocator, so reserved equals allocated.
    return MemoryReader(lambda: tracker.cur, lambda: tracker.peak, lambda: tracker.peak, tracker.reset_peak, lambda: 0)


def _tiny(kind: str, layers: int = LAYERS):
    torch.manual_seed(0)
    common = {
        "vocab_size": VOCAB,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "max_position_embeddings": 2048,
        "tie_word_embeddings": False,
        "attn_implementation": "sdpa",
    }
    if kind == "dense":
        return Qwen3ForCausalLM(Qwen3Config(**common)).train()
    aux = {"router_aux_loss_coef": 0.01, "output_router_logits": True} if kind == "moe_aux" else {}
    return Qwen3MoeForCausalLM(
        Qwen3MoeConfig(**common, moe_intermediate_size=64, num_experts=8, num_experts_per_tok=2, **aux)
    ).train()


def _enabled(kind: str, aux_gradient: bool = True):
    """Reentrant where Halo forces it (every MoE), HF's non-reentrant default otherwise. The aux-loss row carries the
    router aux gradient through the reentrant checkpoints, as balancing installs it."""
    model = _tiny(kind)
    reentrant = kind != "dense"
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    if reentrant:
        model.enable_input_require_grads()
    if kind == "moe_aux" and aux_gradient:
        assert install_router_aux_gradient(model) > 0
    return model


def _grads(model):
    model.zero_grad(set_to_none=True)
    ids = torch.randint(0, VOCAB, (1, SEQ), generator=torch.Generator().manual_seed(1))
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    return loss.item(), {n: p.grad.clone() for n, p in model.named_parameters()}


def _optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=True)


def _train_step(
    model,
    optimizer,
    tracker: _LiveBytes,
    before_optimizer=None,
    *,
    seed: int = 1,
    batch: int = 1,
    seq: int = SEQ,
    accumulation: int = 1,
    reset_peak: bool = True,
) -> int:
    """One optimizer step in the Trainer's order (``before_optimizer`` where ``on_pre_optimizer_step`` fires)."""
    if reset_peak:
        tracker.reset_peak()
    with tracker:
        for micro in range(accumulation):
            generator = torch.Generator().manual_seed(seed * accumulation + micro)
            ids = torch.randint(0, VOCAB, (batch, seq), generator=generator)
            (model(input_ids=ids, labels=ids).loss / accumulation).backward()
        if before_optimizer is not None:
            before_optimizer()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return tracker.peak


def _measured(kind: str, tracker: _LiveBytes, batch: int = 1, seq: int = SEQ, accumulation: int = 1):
    """See :func:`_measured_model`."""
    return _measured_model(_enabled(kind), tracker, batch=batch, seq=seq, accumulation=accumulation)


def _measured_model(
    model, tracker: _LiveBytes, batch: int = 1, seq: int = SEQ, accumulation: int = 1, count_matmuls: bool = True
):
    """Reads the second step, since the first allocates the optimizer's moments. A transient allocation before the
    probe sets the ledger's peak above the step's, and the measured step leaves it to the probe, as production does."""
    optimizer = _optimizer(model)
    _train_step(model, optimizer, tracker, batch=batch, seq=seq, accumulation=accumulation)
    with tracker:
        torch.empty(SPIKE_BYTES, dtype=torch.uint8).fill_(0)
    probe = StepMemoryProbe(model, _reader(tracker), count_matmuls=count_matmuls)
    peak = _train_step(
        model,
        optimizer,
        tracker,
        probe.mark_backward_end,
        batch=batch,
        seq=seq,
        accumulation=accumulation,
        reset_peak=False,
    )
    reading = probe.close()
    assert reading.peak == peak < SPIKE_BYTES
    return model, optimizer, reading


@pytest.fixture
def narrow_selective_width(monkeypatch):
    monkeypatch.setattr(plan_model, "SELECTIVE_MIN_WIDTH", TINY_SELECTIVE_MIN_WIDTH)


# Selective layers need the non-reentrant checkpoint, which Halo forces off on every MoE.
PLANS = {
    "unchecked": ALL_UNCHECKED,
    "every_4": _every(4),
    "every_2": _every(2),
    "top_3_unchecked": _modes(3),
}
SELECTIVE_PLANS = {
    "all_matmuls": _modes(0, LAYERS),
    "all_high_k": _modes(0, 0, LAYERS),
    "mixed": _modes(2, 2, 2),
}


@pytest.mark.parametrize("kind", ["dense", "moe", "moe_aux"])
def test_one_checkpointed_step_predicts_every_relaxed_plan_and_numerics_do_not_move(kind, narrow_selective_width):
    tracker = _LiveBytes()
    model, optimizer, reading = _measured(kind, tracker)
    plans = {**PLANS, **(SELECTIVE_PLANS if kind == "dense" else {})}
    assert reading.non_reentrant == (kind == "dense")
    if kind == "dense":
        # The all-matmuls mode keeps q, o, gate, up and down (128 and 256 wide); the high-K one only down (256 -> 128).
        assert 0 < reading.high_k_matmul_bytes < reading.matmul_bytes
    # The measuring step's early-stop-off recompute moves no peak.
    assert _train_step(model, optimizer, tracker) == reading.peak
    for name, modes in plans.items():
        apply_checkpointing_policy(model, modes)
        measured = _train_step(model, optimizer, tracker)
        predicted = predict_peak(reading, modes)
        assert measured <= predicted <= 1.005 * measured, (name, predicted, measured)
    # A switch that never reached the layers would read as full checkpointing.
    apply_checkpointing_policy(model, ALL_FULL)
    assert _train_step(model, optimizer, tracker) < 0.8 * predict_peak(reading, ALL_UNCHECKED)
    # Every plan replays the same forward, bitwise against a fully checkpointed copy.
    reference = _enabled(kind)
    reference.load_state_dict(model.state_dict())
    loss_full, grads_full = _grads(reference)
    for name, modes in plans.items():
        apply_checkpointing_policy(model, modes)
        loss, grads = _grads(model)
        assert loss == loss_full and all(torch.equal(grads[n], grads_full[n]) for n in grads_full), name


@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_the_prediction_holds_under_gradient_accumulation(kind, narrow_selective_width):
    """Each micro-step's backward starts on the gradients it accumulated, so the head phase is read at every
    micro-step's first recompute."""
    tracker = _LiveBytes()
    model, optimizer, reading = _measured(kind, tracker, accumulation=2)
    for name, modes in {**PLANS, **(SELECTIVE_PLANS if kind == "dense" else {})}.items():
        apply_checkpointing_policy(model, modes)
        measured = _train_step(model, optimizer, tracker, accumulation=2)
        predicted = predict_peak(reading, modes)
        assert measured <= predicted <= 1.005 * measured, (name, predicted, measured)


def test_a_probe_counting_no_matmuls_leaves_the_plan_whole_layer_modes(narrow_selective_width):
    """Behind attention that is no flash kernel the probe runs no dispatch mode around a layer (sdpa can route to flex
    attention, a higher-order op the counter has no rule for), so no selective mode can pay and the plan keeps none."""
    tracker = _LiveBytes()
    counted = _measured("dense", tracker)[2]
    _, _, uncounted = _measured_model(_enabled("dense"), tracker, count_matmuls=False)
    assert counted.matmul_bytes > 0 and plan_model._selective_modes_pay(counted)
    assert uncounted.matmul_bytes == uncounted.high_k_matmul_bytes == 0
    assert not plan_model._selective_modes_pay(uncounted)


def test_a_step_measured_on_a_short_micro_batch_is_priced_for_the_largest(narrow_selective_width):
    """Packs fill unevenly, so the measured micro-batch can be short of the run's largest: priced for the largest, every
    plan's prediction holds at it, which the reading as measured under-reads."""
    tracker = _LiveBytes()
    model, optimizer, reading = _measured("dense", tracker)
    assert reading.micro_batch_tokens == SEQ
    assert 0 < reading.resident_bytes < reading.head_phase_peak
    assert resolve_largest_micro_batch_memory(reading, SEQ) == reading
    assert resolve_largest_micro_batch_memory(reading, None) == reading
    priced = resolve_largest_micro_batch_memory(reading, 2 * SEQ)
    assert priced.micro_batch_tokens == 2 * SEQ and priced.resident_bytes == reading.resident_bytes
    for name, modes in {**PLANS, **SELECTIVE_PLANS}.items():
        apply_checkpointing_policy(model, modes)
        measured = _train_step(model, optimizer, tracker, batch=2)
        assert predict_peak(reading, modes) < measured <= predict_peak(priced, modes) <= 1.05 * measured, name


def test_pricing_grows_activations_with_the_tokens_dense_scores_with_their_square_and_keeps_the_optimizer_phase():
    gib = 2**30
    step = StepMemory(
        peak=50 * gib,
        head_phase_peak=30 * gib,
        backward_peak=40 * gib,
        layer_recompute_bytes=2 * gib,
        layer_input_bytes=gib,
        reserved_peak=55 * gib,
        non_torch_bytes=gib,
        matmul_bytes=gib,
        high_k_matmul_bytes=gib // 2,
        resident_bytes=20 * gib,
        micro_batch_tokens=1000,
    )
    linear = resolve_largest_micro_batch_memory(step, 2000)
    assert (linear.head_phase_peak, linear.backward_peak) == (40 * gib, 60 * gib)
    assert (linear.layer_recompute_bytes, linear.matmul_bytes, linear.layer_input_bytes) == (4 * gib, 2 * gib, 2 * gib)
    # The step peak was the optimizer phase (above the backward's), which holds no activations.
    assert linear.peak == 60 * gib and linear.reserved_peak == 66 * gib
    assert resolve_largest_micro_batch_memory(dataclasses.replace(step, peak=40 * gib), 2000).peak == 60 * gib
    dense = resolve_largest_micro_batch_memory(step, 2000, dense_attention=True)
    assert (dense.backward_peak, dense.layer_recompute_bytes, dense.peak) == (100 * gib, 8 * gib, 100 * gib)


def test_pricing_shrinks_a_step_to_fewer_tokens_and_keeps_the_optimizer_phase():
    gib = 2**30
    step = StepMemory(
        peak=50 * gib,
        head_phase_peak=30 * gib,
        backward_peak=40 * gib,
        layer_recompute_bytes=2 * gib,
        layer_input_bytes=gib,
        reserved_peak=55 * gib,
        non_torch_bytes=gib,
        matmul_bytes=gib,
        high_k_matmul_bytes=gib // 2,
        resident_bytes=20 * gib,
        micro_batch_tokens=1000,
    )
    half = resolve_micro_batch_memory(step, 500)
    assert (half.head_phase_peak, half.backward_peak, half.micro_batch_tokens) == (25 * gib, 30 * gib, 500)
    assert (half.layer_recompute_bytes, half.matmul_bytes, half.high_k_matmul_bytes) == (gib, gib // 2, gib // 4)
    assert half.peak == 50 * gib and half.reserved_peak == 55 * gib
    assert resolve_micro_batch_memory(dataclasses.replace(step, peak=40 * gib), 500).peak == 30 * gib
    assert resolve_largest_micro_batch_memory(step, 500) == step


def _plan_uncheckpointed_up_to(tokens: int):
    """A plan keeping every layer uncheckpointed in a micro-batch of up to ``tokens``, past it fewer the more it holds."""
    return lambda step: _modes(min(LAYERS, LAYERS * tokens // step.micro_batch_tokens))


@pytest.mark.parametrize(
    ("rows", "length", "uncheckpointed_tokens", "expected"),
    [
        (32, 1024, 19456, 19),
        (32, 2048, 19456, 9),
        (16, 4096, 19456, 4),
        (4, 16384, 19456, 1),
        (2, 32768, 19456, 1),
        (16, 1024, 19456, None),
        (1, 65536, 19456, None),
        (64, 256, 4096, 32),
        (32, 256, 4096, None),
    ],
    ids=[
        "1024x32",
        "2048x32",
        "4096x16",
        "16384x4",
        "a-row-over-the-bound-recomputes-less",
        "one-forward-fits",
        "one-row",
        "the-token-floor-recomputes-less",
        "under-the-token-floor",
    ],
)
def test_a_step_splits_into_the_largest_micro_batches_its_plan_keeps_uncheckpointed(
    rows, length, uncheckpointed_tokens, expected
):
    """The most whole rows priced with every layer uncheckpointed; failing that, the fewest rows the token floor
    allows when each of their layers recomputes no more than one forward's; one forward when that fits uncheckpointed,
    no split exists, or nothing recomputes less."""
    step = _memory(micro_batch_tokens=rows * length)
    plan = _plan_uncheckpointed_up_to(uncheckpointed_tokens)
    assert resolve_micro_batch_rows(step, rows, plan) == expected


def test_a_split_that_recomputes_no_less_or_a_step_of_unequal_rows_keeps_one_forward():
    step = _memory(micro_batch_tokens=2 * 32768)
    assert resolve_micro_batch_rows(step, 2, lambda _step: _modes(0, 4, 4)) is None
    unequal = _memory(micro_batch_tokens=2 * 32768 + 1)
    assert resolve_micro_batch_rows(unequal, 2, _plan_uncheckpointed_up_to(1)) is None


def _lora_with_chunked_loss():
    """A LoRA run's shape on the tiny dense model: the chunked head loss on the frozen head, non-reentrant checkpoints."""
    model = _tiny("dense")
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model.get_output_embeddings().requires_grad_(False)
    assert install_chunked_head_loss(model, max_micro_batch_rows=None)
    return get_peft_model(model, LoraConfig(r=8, target_modules=["q_proj", "v_proj", "gate_proj", "down_proj"]))


def _drive_rows(callback, tracker, output_dir: str, steps: int, batch: int):
    """:func:`_drive` on :func:`_lora_with_chunked_loss`: per step the loss and the plan, and the rows of each backbone
    forward."""
    gc.collect()
    model = _lora_with_chunked_loss()
    seen = []
    hidden_state_backbone(model).register_forward_hook(lambda _module, _inputs, output: seen.append(output[0].size(0)))
    optimizer = _optimizer(model)
    args, state = _Args(output_dir), _State()
    trace = []
    for _ in range(steps):
        callback.on_step_begin(args, state, None, model=model)
        tracker.reset_peak()
        with tracker:
            ids = torch.randint(0, VOCAB, (batch, SEQ), generator=torch.Generator().manual_seed(state.global_step))
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            callback.on_pre_optimizer_step(args, state, None)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        state.global_step += 1
        callback.on_step_end(args, state, None, model=model)
        trace.append((loss.item(), callback.plan.layer_modes if callback.plan else None))
    return trace, seen, model


def test_a_step_its_one_forward_would_checkpoint_runs_as_micro_batches_measured_again(tmp_path, monkeypatch):
    """A budget fitting every layer uncheckpointed at two rows a forward, not at four. Unset, the bound comes from the
    measured step: from step 3 each step runs as two micro-batches of two rows, step 3 is measured, and its plan
    keeps every layer uncheckpointed, with the one forward's losses. ``0`` keeps one forward and checkpoints."""
    monkeypatch.setattr(plan_model, "MIN_SPLIT_TOKENS", SEQ)
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, "0")
    peaks = {
        batch: predict_peak(_measured_model(_lora_with_chunked_loss(), _LiveBytes(), batch=batch)[2], ALL_UNCHECKED)
        for batch in (2, 4)
    }
    assert peaks[4] > 1.2 * peaks[2]
    # Between two rows' peak and three rows' (half way to four), so two rows are the most a micro-batch fits.
    total_device_bytes = int((peaks[2] + (peaks[4] - peaks[2]) / 4) / DENSE_BUDGET_FRACTION)

    def run(name: str):
        tracker = _LiveBytes()
        callback = GradientCheckpointingPlanCallback(
            _CLEAN, total_device_bytes=total_device_bytes, step_rows=4, reader=_reader(tracker)
        )
        return _drive_rows(callback, tracker, str(tmp_path / name), 4, batch=4)

    one_forward, one_forward_rows, model = run("one-forward")
    assert find_planned_micro_batch_model(model) is None
    assert one_forward_rows == [4] * 4 and one_forward[1][1] not in (None, ALL_UNCHECKED)
    monkeypatch.delenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV)
    monkeypatch.setenv(chunked_head_loss.PLANNED_MICRO_BATCH_ENV, "1")
    split, split_rows, model = run("split")
    assert vars(find_planned_micro_batch_model(model))["_halo_planned_micro_batch_tokens"] == 2 * SEQ
    assert split_rows == [4, 4, 2, 2, 2, 2]
    assert [modes for _, modes in split] == [None, None, ALL_UNCHECKED, ALL_UNCHECKED]
    for (loss, _), (expected, _) in zip(split, one_forward, strict=True):
        assert loss == pytest.approx(expected, rel=1e-5)


def test_the_callback_plans_for_the_largest_micro_batch_it_is_given(tmp_path):
    """A budget that fits every layer uncheckpointed at the measured micro-batch, and not at twice its tokens."""
    reading = _measured("dense", _LiveBytes())[2]
    measured = predict_peak(reading, ALL_UNCHECKED)
    largest = predict_peak(resolve_largest_micro_batch_memory(reading, 2 * SEQ), ALL_UNCHECKED)
    assert largest > 1.1 * measured
    total_device_bytes = int((measured + largest) / 2 / DENSE_BUDGET_FRACTION)
    plans = {}
    for largest_tokens in (None, SEQ, 2 * SEQ):
        tracker = _LiveBytes()
        callback = GradientCheckpointingPlanCallback(
            _CLEAN,
            total_device_bytes=total_device_bytes,
            largest_micro_batch_tokens=largest_tokens,
            reader=_reader(tracker),
        )
        _drive(callback, "dense", tracker, str(tmp_path / str(largest_tokens)), 3)
        plans[largest_tokens] = callback.plan.layer_modes
    assert plans[None] == plans[SEQ] == ALL_UNCHECKED
    assert plans[2 * SEQ] != ALL_UNCHECKED


def test_a_ranks_largest_micro_batch_is_the_batch_of_max_length_rows_split_over_its_cp_group():
    assert rank_micro_batch_tokens(4, 1024, 1) == 4096
    assert rank_micro_batch_tokens(4, 1024, 2) == 2048
    assert rank_micro_batch_tokens(4, None, 1) is None
    assert rank_micro_batch_tokens(4, 0, 1) is None


def test_the_backward_peak_keeps_the_optimizer_phase_out_of_the_relaxed_prediction():
    """Priced from the whole step's peak, the backward phase over-reads a relaxed plan once the optimizer phase is
    the fully checkpointed step's peak (short rows, few activations)."""
    tracker = _LiveBytes()
    model, optimizer, reading = _measured("dense", tracker, seq=SEQ // 4)
    assert reading.peak > reading.backward_peak
    unsplit = dataclasses.replace(reading, backward_peak=reading.peak)
    for modes in (ALL_UNCHECKED, _every(2)):
        apply_checkpointing_policy(model, modes)
        measured = _train_step(model, optimizer, tracker, seq=SEQ // 4)
        assert measured <= predict_peak(reading, modes) <= 1.005 * measured, modes
        assert predict_peak(unsplit, modes) > 1.02 * measured, modes


def test_aux_loss_row_needs_the_router_gradient_hand_off_to_stay_bitwise():
    """Without the hand-off, full checkpointing loses the aux gradient the uncheckpointed plan keeps."""
    model = _enabled("moe_aux", aux_gradient=False)
    _, grads_full = _grads(model)
    apply_checkpointing_policy(model, ALL_UNCHECKED)
    _, grads_off = _grads(model)
    router = [n for n in grads_full if n.endswith("gate.weight")]
    assert router and not all(torch.equal(grads_full[n], grads_off[n]) for n in router)


def test_mode_switch_keeps_the_scoped_checkpoint_function_hf_re_enable_drops():
    model = _enabled("moe")
    assert apply_checkpointing_policy(model, _every(2)) == LAYERS // 2
    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]
    assert [layer.gradient_checkpointing for layer in layers] == [i % 2 == 0 for i in range(LAYERS)]
    assert all(getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) for layer in layers)
    # The selective contexts exist on the non-reentrant checkpoint only, which Halo forces off on this MoE.
    with pytest.raises(ValueError, match="use_reentrant=False"):
        apply_checkpointing_policy(model, _modes(0, 1))
    # HF's own disable installs the bare torch checkpoint (the EP dispatch replay would be gone).
    model.gradient_checkpointing_disable()
    assert not any(getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) for layer in layers)


def test_selective_layers_keep_the_scope_and_a_switch_back_restores_the_layers_own_function():
    model = _enabled("dense")
    layers = plan_layers(model)
    own = [layer._gradient_checkpointing_func for layer in layers]
    assert apply_checkpointing_policy(model, _modes(2, 2, 2)) == LAYERS - 2
    selective = [layer._gradient_checkpointing_func for layer in layers[2:6]]
    assert all(func is not base for func, base in zip(selective, own[2:6], strict=True))
    assert all(getattr(func, "_ep_scoped", False) for func in selective)
    apply_checkpointing_policy(model, _modes(2, 2, 2))
    assert [layer._gradient_checkpointing_func.__wrapped__ for layer in layers[2:6]] == own[2:6]  # no stacking
    apply_checkpointing_policy(model, ALL_FULL)
    assert [layer._gradient_checkpointing_func for layer in layers] == own


def test_the_lighter_modes_go_to_the_last_layers():
    """The backward frees the last layers' saved state first, so they hold the most."""
    assert _modes(1, 2, 3) == (FULL, FULL, HIGH_K, HIGH_K, HIGH_K, MATMULS, MATMULS, UNCHECKED)
    with pytest.raises(ValueError):
        layer_modes_by_count(LAYERS, uncheckpointed=5, matmuls=4, high_k=0)


@pytest.mark.parametrize("name", sorted(ROSTER))
def test_the_plan_counts_and_sets_the_text_decoder_layers_on_every_family(name):
    """A multimodal checkpoint's vision blocks are GradientCheckpointingLayer too and come first in ``modules()``.
    Counted with the decoder layers they would be priced as text layers and take the plan's lighter modes."""
    torch.manual_seed(0)
    model = tiny_family_model(ROSTER[name])
    layers = plan_layers(model)
    if name in MODEL_LEVEL_CHECKPOINTING:
        assert layers == []
        return
    text_layers = model.config.get_text_config().num_hidden_layers
    assert len(layers) == text_layers, [type(layer).__name__ for layer in layers]
    model.gradient_checkpointing_enable()
    others = [
        m for m in model.modules() if isinstance(m, GradientCheckpointingLayer) and not any(m is x for x in layers)
    ]
    for unchecked in (text_layers, text_layers // 2, 0):
        modes = layer_modes_by_count(text_layers, uncheckpointed=unchecked, matmuls=0, high_k=0)
        assert apply_checkpointing_policy(model, modes) == text_layers - unchecked, unchecked
        assert [layer.gradient_checkpointing for layer in layers] == [m != UNCHECKED for m in modes], unchecked
        assert all(m.gradient_checkpointing for m in others)


def _glimmer_with_dropout_lora():
    """The tiny composite with LoRA on the text tower at a dropout that masks a third of every adapter input."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_UNWRAPPED_COMPOSITE_FAMILIES["muse_glimmer"])
    model.config.get_text_config()._attn_implementation = "sdpa"
    config = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.3,
        target_modules=GLIMMER_TEXT_PROJECTIONS,
        init_lora_weights=False,
    )
    model = get_peft_model(model, config).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def _glimmer_loss_and_grads(model, seed: int):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(1, model.config.get_text_config().vocab_size, (1, 24), generator=generator)
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads, torch.get_rng_state()


def test_every_mode_draws_the_same_dropout_masks_on_a_glimmer_lora(narrow_selective_width):
    """Dropout masks are training: a recompute restores the RNG state its forward drew under and leaves the stream
    where the forward left it, so loss, every adapter gradient and the RNG state after the step are bitwise those of
    full checkpointing, under every mode at once. Another seed moves them, so the masks are in play."""
    model = _glimmer_with_dropout_lora()
    layers = plan_layers(model)
    assert len(layers) == LAYERS and all(layer.gradient_checkpointing for layer in layers)
    loss_full, grads_full, rng_full = _glimmer_loss_and_grads(model, seed=7)
    for modes in (ALL_UNCHECKED, _modes(2, 2, 2), _modes(0, LAYERS), _modes(0, 0, LAYERS), _modes(4)):
        apply_checkpointing_policy(model, modes)
        loss, grads, rng = _glimmer_loss_and_grads(model, seed=7)
        assert loss == loss_full, modes
        assert grads.keys() == grads_full.keys() and all(torch.equal(grads[n], grads_full[n]) for n in grads), modes
        assert torch.equal(rng, rng_full), modes
    apply_checkpointing_policy(model, ALL_FULL)
    loss_other, grads_other, _ = _glimmer_loss_and_grads(model, seed=8)
    assert loss_other != loss_full
    assert not all(torch.equal(grads_other[n], grads_full[n]) for n in grads_full if "lora_A" in n)


def test_the_probe_reads_a_glimmer_micro_batchs_tokens():
    """The probe counts tokens from a layer's hidden states, so on the Glimmer composite two rows of 24 read 48; a
    count of 0 would leave the default's checkpointing in place on unpacked rows."""
    model = _glimmer_with_dropout_lora()
    tracker = _LiveBytes()
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(1, model.config.get_text_config().vocab_size, (2, 24), generator=generator)
    probe = StepMemoryProbe(model, _reader(tracker))
    with tracker:
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    reading = probe.close()
    assert reading is not None and reading.micro_batch_tokens == 2 * 24


def _memory(**fields) -> StepMemory:
    base = {
        "peak": 100,
        "head_phase_peak": 90,
        "backward_peak": 100,
        "layer_recompute_bytes": 11,
        "layer_input_bytes": 1,
        "reserved_peak": 100,
        "non_torch_bytes": 0,
    }
    return StepMemory(**{**base, **fields})


def test_resolve_layer_modes_takes_the_least_recompute_that_fits_a_reserved_and_non_torch_net_budget():
    step = _memory()
    # Each uncheckpointed layer holds 10 more: all eight lift the head phase to 170.
    assert resolve_layer_modes(step, LAYERS, 10**9) == (ALL_UNCHECKED, 170)
    # Seven fit at 160: the head phase at 160, the top layer's backward without its recompute at 159.
    assert resolve_layer_modes(step, LAYERS, 160) == (_modes(7), 160)
    assert resolve_layer_modes(step, LAYERS, 99) == (ALL_FULL, 100)  # nothing lighter fits
    # A floor rung plans in its share of the budget, the last in none.
    assert resolve_layer_modes(step, LAYERS, 170, floor_index=1) == (_modes(6), 150)
    assert resolve_layer_modes(step, LAYERS, 10**9, floor_index=len(FLOOR_BUDGET_SCALES) - 1)[0] == ALL_FULL
    # A relaunch holds strictly less than the unfinished plan held.
    held = sum(layer_extra_bytes(step, mode) for mode in ALL_UNCHECKED)
    assert resolve_layer_modes(step, LAYERS, 10**9, max_extra_bytes=held) == (_modes(7), 160)
    # The optimizer phase is the same under every plan, so it floors the prediction.
    assert predict_peak(_memory(peak=300), ALL_UNCHECKED) == 300
    assert plan_budget_bytes(step, 1000, ep_group_size=1) == 850
    assert plan_budget_bytes(step, 1000, ep_group_size=8) == 750
    assert plan_budget_bytes(_memory(non_torch_bytes=100), 1000, ep_group_size=1) == 750
    # 25% fragmentation at the measured step: the device holds reserved bytes, so the allocated budget shrinks.
    assert plan_budget_bytes(_memory(reserved_peak=125), 1000, ep_group_size=1) == 680


def test_selective_layers_fill_the_room_uncheckpointed_layers_do_not():
    """A layer keeping its dense matmuls holds 4, keeping only the high-K ones 2, against 10 uncheckpointed. Every layer
    moves to the mode that saves the most recompute per byte first, and short rows never run a selective layer."""
    step = _memory(matmul_bytes=4, high_k_matmul_bytes=2, non_reentrant=True)
    assert resolve_layer_modes(step, LAYERS, 10**9) == (ALL_UNCHECKED, 170)
    # All eight keep their matmuls (head phase 122), and one of them still fits uncheckpointed.
    assert resolve_layer_modes(step, LAYERS, 130) == (_modes(1, 7), 128)
    # Seven keep their high-K matmuls; the top layer fits uncheckpointed where a matmul-keeping one would not.
    assert resolve_layer_modes(step, LAYERS, 112) == (_modes(1, 0, 6), 112)
    # A reentrant checkpoint has no selective contexts: whole layers only.
    assert resolve_layer_modes(dataclasses.replace(step, non_reentrant=False), LAYERS, 130) == (_modes(4), 130)
    # A mode keeping as much as an uncheckpointed layer holds saves nothing over it.
    assert resolve_layer_modes(dataclasses.replace(step, matmul_bytes=10), LAYERS, 130) == (_modes(4), 130)


_CLEAN = PlanContext(
    num_layers=LAYERS,
    gradient_checkpointing=True,
    every_n_layers_configured=False,
    offload=False,
    pp_size=1,
    torch_compile=False,
    trains_on_generated_rollouts=False,
    auto_find_batch_size=False,
    packed_rows=True,
    multimodal_rows=False,
    ep_group_size=1,
    looped_layers=False,
    fingerprint=FINGERPRINT,
)


@pytest.mark.parametrize(
    "change",
    [
        {"gradient_checkpointing": False},
        {"num_layers": 0},
        {"every_n_layers_configured": True},
        {"offload": True},
        {"pp_size": 2},
        {"torch_compile": True},
        {"trains_on_generated_rollouts": True},
        {"auto_find_batch_size": True},
        {"packed_rows": False},
        {"multimodal_rows": True},
        {"looped_layers": True},
        {"preserves_rng_state": False},
        {"router_aux_loss": True},
    ],
)
def test_each_refusal_fires_alone(change):
    """The refusal names the setting that runs without a plan, since a reason can be a property of the user's run."""
    assert refusal_reasons(_CLEAN) == []
    reject_unplannable_run(_CLEAN)
    refused = dataclasses.replace(_CLEAN, **change)
    assert len(refusal_reasons(refused)) == 1
    with pytest.raises(ValueError, match="refused for this run") as refusal:
        reject_unplannable_run(refused)
    assert "Set gradient_checkpointing_plan: off" in str(refusal.value)


def _consensus_worker(rank: int, out_dir: str):
    # Routing skew: each rank's hot-rank receive count, hence its readings, differs.
    local = _memory(
        peak=2600 + 150 * rank,
        head_phase_peak=2500 + 150 * rank,
        backward_peak=2600 + 150 * rank,
        layer_recompute_bytes=60 + 10 * rank,
        layer_input_bytes=8 - rank % 2,
        reserved_peak=2600 + 150 * rank,
        non_torch_bytes=30 * rank,
    )
    naive = resolve_layer_modes(local, LAYERS, plan_budget_bytes(local, 4800, 8))[0]
    world = step_memory_across_ranks(local)
    modes = resolve_layer_modes(world, LAYERS, plan_budget_bytes(world, 4800, 8))[0]
    plan = GradientCheckpointingPlan(layer_modes=modes, fingerprint=FINGERPRINT)
    agree_plan(plan)  # passes: the inputs were world-reduced first
    try:
        agree_plan(dataclasses.replace(plan, layer_modes=ALL_FULL) if rank == 3 else plan)
        diverged = None
    except ValueError as error:
        diverged = str(error)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump({"naive": naive, "world": dataclasses.asdict(world), "plan": modes, "diverged": diverged}, f)


def test_world_reduced_readings_give_every_rank_one_plan_and_a_divergence_raises_everywhere(tmp_path):
    run_gloo_ranks(_consensus_worker, WORLD, str(tmp_path))
    results = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(WORLD)]
    assert len({tuple(r["plan"]) for r in results}) == 1
    assert len({tuple(r["naive"]) for r in results}) > 1  # without the reduction the ranks would disagree
    assert results[0]["world"]["peak"] == 2600 + 150 * (WORLD - 1)  # the hottest rank governs
    assert results[0]["world"]["layer_input_bytes"] == 7  # and the smallest checkpoint input
    assert results[0]["world"]["reserved_peak"] == 2600 + 150 * (WORLD - 1)
    # The most memory outside any rank's allocator: seven layers would fit a budget net of none, six fit this one.
    assert results[0]["world"]["non_torch_bytes"] == 30 * (WORLD - 1)
    assert results[0]["plan"] == list(_modes(6))  # relaxed, not the full-checkpointing fallback
    # It names the field and the bypass that works, since an explicit every_n_layers is itself refused under auto.
    assert all(r["diverged"] and "layer_modes" in r["diverged"] for r in results)
    assert all("gradient_checkpointing_plan: off" in r["diverged"] for r in results)


def _ratio_worker(rank: int, out_dir: str):
    # Rank 0 is the hottest; rank 1 allocates less but reserves the most per allocated byte (90 against 120).
    peak = 100 - 10 * rank
    local = _memory(peak=peak, head_phase_peak=peak, backward_peak=peak, reserved_peak=100 + 20 * rank)
    world = step_memory_across_ranks(local)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(
            {"peak": world.peak, "reserved": world.reserved_peak, "budget": plan_budget_bytes(world, 1000, 1)}, f
        )


def test_the_budget_takes_the_reserve_ratio_of_the_most_fragmented_rank(tmp_path):
    """The world view prices the hottest rank's peak at the largest reserved-to-allocated ratio any rank measured,
    since each device holds its own reserve."""
    run_gloo_ranks(_ratio_worker, 2, str(tmp_path))
    results = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]
    assert all(r == {"peak": 100, "reserved": 134, "budget": 850 * 100 // 134} for r in results)
    # At this budget the fragmented rank's reserve fits its 850-byte share; at max(peak) / max(reserved) it would not.
    assert results[0]["budget"] * 120 / 90 <= 850 < plan_budget_bytes(_memory(reserved_peak=120), 1000, 1) * 120 / 90


def test_an_unfinished_plan_floors_the_next_launch_one_rung_lower_and_a_finished_one_sets_none():
    assert recompute_floor_index(None, FINGERPRINT, LAYERS) == 0
    last = len(FLOOR_BUDGET_SCALES) - 1
    for index in range(len(FLOOR_BUDGET_SCALES)):
        unfinished = GradientCheckpointingPlan(layer_modes=ALL_UNCHECKED, fingerprint=FINGERPRINT, floor_index=index)
        assert recompute_floor_index(unfinished, FINGERPRINT, LAYERS) == min(index + 1, last)
        # A finished plan is no OOM evidence, and a record made for other inputs prices another footprint.
        assert recompute_floor_index(dataclasses.replace(unfinished, finished=True), FINGERPRINT, LAYERS) == 0
        assert recompute_floor_index(unfinished, {**FINGERPRINT, "max_length": 4096}, LAYERS) == 0
    with pytest.raises(ValueError, match="5 layer modes"):
        recompute_floor_index(
            GradientCheckpointingPlan(layer_modes=ALL_UNCHECKED[:5], fingerprint=FINGERPRINT), FINGERPRINT, LAYERS
        )


class _Args:
    def __init__(self, output_dir):
        self.output_dir = output_dir


class _State:
    def __init__(self, global_step: int = 0):
        self.global_step = global_step


def _drive(
    callback,
    kind: str,
    tracker,
    output_dir: str,
    steps: int,
    *,
    state=None,
    batch=1,
    seq=SEQ,
    finish=True,
    frozen_trunk=False,
):
    """One launch through the callback's hooks in the Trainer's order, with train end only when the run ``finish``es;
    a ``frozen_trunk`` trains the final norm only and drops the hook that makes the embeddings require grad, so no
    decoder layer holds a graph. The model dies with the call
    because the ledger counts the weights a forward views, and an earlier launch's would sit under this one's peaks."""
    gc.collect()
    model = _enabled(kind)
    if frozen_trunk:
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith("model.norm."))
        model.disable_input_require_grads()
    optimizer = _optimizer(model)
    args, state = _Args(output_dir), state or _State()
    callback.on_train_begin(args, state, None, model=model)
    trace = []
    for _ in range(steps):
        callback.on_step_begin(args, state, None, model=model)
        before_optimizer = functools.partial(callback.on_pre_optimizer_step, args, state, None)
        peak = _train_step(model, optimizer, tracker, before_optimizer, seed=state.global_step, batch=batch, seq=seq)
        state.global_step += 1
        callback.on_step_end(args, state, None, model=model)
        trace.append((peak, callback.plan.layer_modes if callback.plan else None))
    if finish:
        callback.on_train_end(args, state, None)
    return trace, [m.gradient_checkpointing for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]


def test_a_trunk_holding_no_graph_keeps_its_checkpointing_by_default_and_raises_under_auto(tmp_path):
    """A frozen trunk recomputes no checkpointed layer, so the measured step reads nothing: the default keeps the
    configured checkpointing, as base trains such a run, and only an explicit ``auto`` refuses it."""
    tracker = _LiveBytes()
    callback = GradientCheckpointingPlanCallback(
        _CLEAN, total_device_bytes=2**40, refuse_unplannable=False, reader=_reader(tracker)
    )
    trace, flags = _drive(callback, "dense", tracker, str(tmp_path), 3, frozen_trunk=True)
    assert [modes for _, modes in trace] == [None, None, None]
    assert flags and all(flags)
    assert not (tmp_path / RUN_PLAN_FILE).exists()
    explicit = GradientCheckpointingPlanCallback(_CLEAN, total_device_bytes=2**40, reader=_reader(tracker))
    with pytest.raises(RuntimeError, match="no checkpointed layer recomputed"):
        _drive(explicit, "dense", tracker, str(tmp_path), 3, frozen_trunk=True)


def test_unpacked_rows_take_a_default_plan_only_from_a_step_holding_their_largest_micro_batch(tmp_path):
    """Unpacked rows bounded by max_length are priced for batch x max_length tokens. By default a measured step short of
    that keeps the configured checkpointing; an explicit ``auto`` prices a step holding half of it and raises below,
    and packed rows price any measured size."""
    unpacked = dataclasses.replace(_CLEAN, packed_rows=False, sized_rows=True)
    tracker = _LiveBytes()

    def plan_trace(context, largest_tokens, name, refuse=False):
        callback = GradientCheckpointingPlanCallback(
            context,
            total_device_bytes=2**40,
            largest_micro_batch_tokens=largest_tokens,
            refuse_unplannable=refuse,
            reader=_reader(tracker),
        )
        trace, flags = _drive(callback, "dense", tracker, str(tmp_path / name), 3)
        return [modes for _, modes in trace], flags

    assert plan_trace(unpacked, SEQ, "full")[0][1:] == [ALL_UNCHECKED, ALL_UNCHECKED]
    modes, flags = plan_trace(unpacked, 4 * SEQ, "short")
    assert modes == [None, None, None] and flags and all(flags)
    modes, flags = plan_trace(unpacked, 2 * SEQ, "half")
    assert modes == [None, None, None] and flags and all(flags)
    assert plan_trace(unpacked, 2 * SEQ, "half-auto", refuse=True)[0][-1] is not None
    with pytest.raises(RuntimeError, match=f"held {SEQ} of the {4 * SEQ} tokens"):
        plan_trace(unpacked, 4 * SEQ, "short-auto", refuse=True)
    assert plan_trace(_CLEAN, 4 * SEQ, "packed")[0][-1] is not None


def _launch(tracker, output_dir: str, *, finish: bool, total_device_bytes: int = 2**40, steps: int = 3):
    floor_index, failed_layer_modes = restore_recompute_floor(output_dir, FINGERPRINT, LAYERS)
    callback = GradientCheckpointingPlanCallback(
        _CLEAN,
        total_device_bytes=total_device_bytes,
        floor_index=floor_index,
        failed_layer_modes=failed_layer_modes,
        reader=_reader(tracker),
    )
    _, flags = _drive(callback, "dense", tracker, output_dir, steps, finish=finish)
    modes = callback.plan.layer_modes
    assert flags == [mode != UNCHECKED for mode in modes]  # it reached the layers
    return modes


def test_restarts_after_unfinished_runs_tighten_to_full_and_a_finished_run_lifts_the_floor(tmp_path):
    """The OOM-loop guard: each launch after an unfinished plan holds less than it, down to full checkpointing."""
    tracker, out = _LiveBytes(), str(tmp_path)
    plans = [_launch(tracker, out, finish=False) for _ in range(7)]  # roomy: each measures all off, then crashes
    assert plans == [_modes(8), _modes(7), _modes(6), _modes(5), _modes(4), ALL_FULL, ALL_FULL]
    assert _launch(tracker, out, finish=True) == ALL_FULL
    assert json.loads((tmp_path / RUN_PLAN_FILE).read_text())["finished"]
    assert _launch(tracker, out, finish=False) == ALL_UNCHECKED
    # Negative control: without the record every launch replays the plan that crashed.
    replays = []
    for _ in range(3):
        os.remove(tmp_path / RUN_PLAN_FILE)
        replays.append(_launch(tracker, out, finish=False))
    assert replays == [ALL_UNCHECKED] * 3


def test_a_floor_never_relaxes_the_plan_the_launch_measures(tmp_path):
    """A relaunch whose own step needs more recompute than the floor allows gets what its budget needs, and each
    relaunch after an unfinished plan holds less than it. The fingerprint does not hold the optimizer, adapters or
    kernels."""
    reading = _measured("dense", _LiveBytes())[2]
    # Between the four- and five-uncheckpointed predictions, so four is what this launch's step fits.
    target = (predict_peak(reading, _modes(4)) + predict_peak(reading, _modes(5))) // 2
    tight = int(target / DENSE_BUDGET_FRACTION)
    budget = plan_budget_bytes(reading, tight, 1)
    tracker, out = _LiveBytes(), str(tmp_path)
    save_gradient_checkpointing_plan(
        out, GradientCheckpointingPlan(layer_modes=ALL_UNCHECKED, fingerprint=FINGERPRINT)
    )
    first = _launch(tracker, out, finish=False, total_device_bytes=tight)
    held = sum(layer_extra_bytes(reading, mode) for mode in ALL_UNCHECKED)
    assert first == resolve_layer_modes(reading, LAYERS, budget, 1, held)[0]
    assert first.count(UNCHECKED) <= 4  # not the record's eight
    second = _launch(tracker, out, finish=False, total_device_bytes=tight)
    held = sum(layer_extra_bytes(reading, mode) for mode in first)
    assert second == resolve_layer_modes(reading, LAYERS, budget, 2, held)[0]
    assert second.count(UNCHECKED) < first.count(UNCHECKED) or first == ALL_FULL
    # The same budget with no record measures four.
    os.remove(tmp_path / RUN_PLAN_FILE)
    assert _launch(tracker, out, finish=False, total_device_bytes=tight) == _modes(4)


def test_kept_memory_stays_only_where_the_plan_without_it_is_the_same():
    """Memory the run holds only to save work (the frozen FP8 weights' kept transposes) is priced out of every peak and
    the reserve: where the plan is the same without it, it stays; where it would move layers to recompute, it is
    released and the plan priced without it is the one taken."""
    step = _memory()

    def plan_at(budget):
        return lambda s: (*resolve_layer_modes(s, LAYERS, budget), budget)

    # Roomy: all eight uncheckpointed with or without the 10 kept bytes.
    assert plan_callback.resolve_plan_with_kept_memory(step, 10, plan_at(10**9)) == (
        step,
        ALL_UNCHECKED,
        170,
        10**9,
        False,
    )
    # Tight: with the 10 bytes seven layers fit at 160 of 165; without them all eight fit at 160.
    freed, modes, predicted, budget, released = plan_callback.resolve_plan_with_kept_memory(step, 10, plan_at(165))
    assert (modes, predicted, budget, released) == (ALL_UNCHECKED, 160, 165, True)
    assert (freed.peak, freed.head_phase_peak, freed.backward_peak, freed.reserved_peak) == (90, 80, 90, 90)
    # Nothing kept: the measured plan, nothing released.
    assert plan_callback.resolve_plan_with_kept_memory(step, 0, plan_at(165)) == (step, _modes(7), 160, 165, False)


@pytest.mark.parametrize(("kept_layers", "released"), [(0.01, False), (2, True)])
def test_the_callback_releases_the_kept_fp8_transposes_only_where_they_change_its_plan(
    tmp_path, monkeypatch, kept_layers, released
):
    """At a budget where the measured step fits four uncheckpointed layers, kept transposes worth a hundredth of a
    layer's activations leave that plan and stay; worth two layers', the plan priced without them holds more
    uncheckpointed layers, so the callback releases them and takes it."""
    reading = _measured("dense", _LiveBytes())[2]
    target = (predict_peak(reading, _modes(4)) + predict_peak(reading, _modes(5))) // 2
    tight = int(target / DENSE_BUDGET_FRACTION)
    kept = int(kept_layers * layer_extra_bytes(reading, UNCHECKED))
    calls = []
    monkeypatch.setattr(plan_callback, "kept_transpose_bytes", lambda: kept)
    monkeypatch.setattr(plan_callback, "release_kept_transposes", lambda: calls.append(kept) or kept)
    modes = _launch(_LiveBytes(), str(tmp_path), finish=True, total_device_bytes=tight)
    assert calls == ([kept] if released else [])
    assert (modes.count(UNCHECKED) > 4) == released and (modes == _modes(4)) != released


def _record_worker(rank: int, out_dir: str):
    outcome = {}
    writers = []
    staged_file = plan_callback.staged_file

    def counting_staged_file(*args, **kwargs):
        writers.append(args[1])
        return staged_file(*args, **kwargs)

    shared = os.path.join(out_dir, "shared")
    unfinished = GradientCheckpointingPlan(layer_modes=ALL_UNCHECKED, fingerprint=FINGERPRINT)
    with mock.patch.object(plan_callback, "staged_file", counting_staged_file):
        save_gradient_checkpointing_plan(shared, unfinished)
    outcome["writes"] = len(writers)
    outcome["floor"] = restore_recompute_floor(shared, FINGERPRINT, LAYERS)
    save_gradient_checkpointing_plan(shared, dataclasses.replace(unfinished, finished=True))
    outcome["finished"] = restore_recompute_floor(shared, FINGERPRINT, LAYERS)
    save_gradient_checkpointing_plan(shared, unfinished)
    outcome["other_inputs"] = restore_recompute_floor(shared, {**FINGERPRINT, "max_length": 4096}, LAYERS)
    outcome["absent"] = restore_recompute_floor(os.path.join(out_dir, "empty"), FINGERPRINT, LAYERS)
    # A record another version wrote sets no floor, and is not refused.
    other_version = os.path.join(out_dir, "other_version")
    if rank == 0:
        os.makedirs(other_version)
        with open(os.path.join(other_version, RUN_PLAN_FILE), "w") as f:
            json.dump({**dataclasses.asdict(unfinished), "version": 0, "field_of_another_version": 1}, f)
    torch.distributed.barrier()
    outcome["other_version"] = restore_recompute_floor(other_version, FINGERPRINT, LAYERS)
    # A per-node output filesystem where only node 0 kept an unfinished record: every rank takes its floor.
    node = os.path.join(out_dir, f"node{rank}")
    os.makedirs(node, exist_ok=True)
    if rank == 0:
        with open(os.path.join(node, RUN_PLAN_FILE), "w") as f:
            record = GradientCheckpointingPlan(layer_modes=_modes(4), fingerprint=FINGERPRINT, floor_index=2)
            json.dump(dataclasses.asdict(record), f)
    outcome["torn"] = restore_recompute_floor(node, FINGERPRINT, LAYERS)
    # A copy unreadable on one node raises on every rank instead of stranding the others in the reduce.
    if rank == 2:
        with open(os.path.join(node, RUN_PLAN_FILE), "w") as f:
            f.write("{not json")
    try:
        restore_recompute_floor(node, FINGERPRINT, LAYERS)
        outcome["unreadable"] = None
    except ValueError as error:
        outcome["unreadable"] = str(error)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(outcome, f)


def test_record_is_written_by_the_save_rank_read_on_every_rank_and_torn_copies_resolve_or_raise_everywhere(tmp_path):
    run_gloo_ranks(_record_worker, WORLD, str(tmp_path))
    assert sorted(os.listdir(tmp_path / "shared")) == [RUN_PLAN_FILE]  # no stage left
    for rank in range(WORLD):
        outcome = json.loads((tmp_path / f"rank{rank}.json").read_text())
        # The shared filesystem's one save rank writes; every other rank only joins the barrier.
        assert outcome["writes"] == (1 if rank == 0 else 0), rank
        assert outcome["floor"] == [1, list(ALL_UNCHECKED)] and outcome["finished"] == [0, None]
        assert outcome["other_inputs"] == outcome["absent"] == outcome["other_version"] == [0, None]
        # Node 0's rung 2, one lower on every rank; only node 0 knows what that plan held.
        assert outcome["torn"] == [3, list(_modes(4)) if rank == 0 else None]
        assert outcome["unreadable"] and "failed on 1 of 4 rank(s) [2]" in outcome["unreadable"]


class _PlainTrainer:
    SYNCS_TO_EXTERNAL_GENERATOR = False
    POLICY_GRADIENT_LOSS = False


class _RolloutTrainer:
    SYNCS_TO_EXTERNAL_GENERATOR = True
    POLICY_GRADIENT_LOSS = True


def test_run_context_refuses_what_the_config_and_trainer_rule_out(tmp_path):
    model = _enabled("moe")
    sft = functools.partial(
        SFTConfig, output_dir=str(tmp_path), bf16=False, use_cpu=True, gradient_checkpointing=True, max_length=SEQ
    )
    build = functools.partial(
        build_plan_context,
        model=model,
        parallelism_config=ParallelismConfig(),
        trainer_cls=_PlainTrainer,
        packed_rows=True,
        multimodal_rows=False,
    )
    clean = build(sft(packing=True))
    assert refusal_reasons(clean) == [] and clean.num_layers == LAYERS
    # The rows the collator builds decide: here a corpus pre-processed packed under packing: false.
    assert refusal_reasons(build(sft(packing=False))) == []
    # Unpacked rows a script bounds by max_length qualify; with no max_length nothing bounds them.
    assert refusal_reasons(build(sft(packing=False), packed_rows=False, sized_rows=True)) == []
    unbounded = build(sft(packing=False, max_length=None), packed_rows=False, sized_rows=True)
    assert any("does not pack" in reason for reason in refusal_reasons(unbounded))
    fingerprint = build_plan_fingerprint(
        sft(packing=True), model, ParallelismConfig(), num_layers=clean.num_layers, total_device_bytes=2**30
    )
    assert fingerprint["max_length"] == SEQ and fingerprint["num_layers"] == LAYERS
    assert fingerprint["model_type"] == "qwen3_moe" and fingerprint["total_device_bytes"] == 2**30
    refused = {
        # packing: true over a corpus pre-processed unpacked trains padded rows of varying length.
        "does not pack": build(sft(packing=True), packed_rows=False),
        "generation": build(sft(packing=True), trainer_cls=_RolloutTrainer),
        "explicit": build(sft(packing=True, gradient_checkpointing_kwargs={"every_n_layers": 2})),
        "offload": build(sft(packing=True, gradient_checkpointing_kwargs={"offload": True})),
        "multimodal": build(sft(packing=True), multimodal_rows=True),
        "is off": build(sft(packing=True, gradient_checkpointing=False)),
        "torch_compile": build(sft(packing=True, torch_compile=True)),
        "auto_find_batch_size": build(sft(packing=True, auto_find_batch_size=True)),
        "pipeline": build(
            sft(packing=True), parallelism_config=ParallelismConfig(pp_size=2, world_size=4, gpus_per_node=2)
        ),
        "loops": build(sft(packing=True), model=tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])),
        "preserve_rng_state": build(sft(packing=True, gradient_checkpointing_kwargs={"preserve_rng_state": False})),
        "router aux loss": build(sft(packing=True), model=_enabled("moe_aux")),
    }
    for word, context in refused.items():
        reasons = refusal_reasons(context)
        assert len(reasons) == 1 and word in reasons[0], (word, reasons)


def _callback_worker(rank: int, out_dir: str, budget_case: str):
    torch.set_num_threads(2)
    batch = 1 + rank  # rank 1 runs twice the rows, the hot rank of a skewed EP group
    # The world reading the callback's own second step takes: the same model, rows and seeds.
    world = step_memory_across_ranks(_measured("moe", _LiveBytes(), batch=batch)[2])
    if budget_case == "roomy":
        total_device_bytes = 2**40
    else:
        # Between the world's four- and five-uncheckpointed predictions, so four is the one answer that fits.
        target = (predict_peak(world, _modes(4)) + predict_peak(world, _modes(5))) // 2
        total_device_bytes = int(target / 0.75)
    context = dataclasses.replace(_CLEAN, ep_group_size=8)
    tracker = _LiveBytes()

    def callback(floor_index=0, failed_layer_modes=None):
        return GradientCheckpointingPlanCallback(
            context,
            total_device_bytes=total_device_bytes,
            floor_index=floor_index,
            failed_layer_modes=failed_layer_modes,
            reader=_reader(tracker),
        )

    measured = callback()
    trace, _ = _drive(measured, "moe", tracker, out_dir, 4, batch=batch)
    restarted = callback(*restore_recompute_floor(out_dir, FINGERPRINT, LAYERS))
    restarted_trace, _ = _drive(restarted, "moe", tracker, out_dir, 3, batch=batch)
    # A launch with no record measures at its own second step, wherever global_step stands.
    late_trace, _ = _drive(
        callback(), "moe", tracker, os.path.join(out_dir, "late"), 2, state=_State(100), batch=batch
    )
    plan = measured.plan.layer_modes
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(
            {
                "plan": plan,
                "restarted": restarted.plan.layer_modes,
                "restarted_floor": restarted.floor_index,
                "late": [modes for _peak, modes in late_trace],
                "predicted": predict_peak(world, plan),
                "budget": plan_budget_bytes(world, total_device_bytes, 8),
                "peaks": [peak for peak, _modes in trace],
                "restarted_peaks": [peak for peak, _modes in restarted_trace],
            },
            f,
        )


@pytest.mark.parametrize("budget_case", ["roomy", "tight"])
def test_callback_measures_step_two_relaxes_every_rank_alike_and_a_relaunch_after_it_finished_measures_the_same(
    tmp_path, budget_case
):
    run_gloo_ranks(_callback_worker, 2, str(tmp_path), budget_case)
    results = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(2)]
    print(json.dumps({"case": budget_case, "ranks": results}))
    plan = results[0]["plan"]
    assert plan == list(ALL_UNCHECKED if budget_case == "roomy" else _modes(4))
    assert all(r["plan"] == plan and r["restarted"] == plan and r["restarted_floor"] == 0 for r in results)
    assert all(r["late"][0] is None and len(r["late"][1]) == LAYERS for r in results)
    hot = results[1]
    # Steps 1-2 fully checkpointed, steps 3-4 at the plan. The hot rank stays under the world prediction.
    assert hot["peaks"][1] < hot["peaks"][2] <= hot["predicted"] <= hot["budget"]
    # The world view over-reads the hot rank only by the min-reduced checkpoint input.
    assert hot["peaks"][2] >= 0.97 * hot["predicted"]
    # The relaunch runs its first two steps fully checkpointed again, then the same plan.
    assert all(r["restarted_peaks"] == r["peaks"][:3] for r in results)


def test_the_callback_prices_the_backward_phase_at_its_own_pre_optimizer_mark(tmp_path):
    """On short rows the optimizer phase is the fully checkpointed step's peak, so a budget between the two
    uncheckpointed predictions relaxes every layer only when ``on_pre_optimizer_step`` marks the backward end."""
    seq = SEQ // 4
    reading = _measured("dense", _LiveBytes(), seq=seq)[2]
    marked = predict_peak(reading, ALL_UNCHECKED)
    unmarked = predict_peak(dataclasses.replace(reading, backward_peak=reading.peak), ALL_UNCHECKED)
    assert unmarked > 1.02 * marked
    tracker = _LiveBytes()
    callback = GradientCheckpointingPlanCallback(
        _CLEAN, total_device_bytes=int((marked + unmarked) / 2 / DENSE_BUDGET_FRACTION), reader=_reader(tracker)
    )
    _drive(callback, "dense", tracker, str(tmp_path), 3, seq=seq)
    assert callback.plan.layer_modes == ALL_UNCHECKED


def test_cuda_non_torch_bytes_are_the_device_bytes_the_allocator_does_not_reserve():
    gib = 2**30
    with (
        mock.patch.object(torch.cuda, "mem_get_info", return_value=(30 * gib, 100 * gib)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=50 * gib),
    ):
        assert plan_callback.CUDA_MEMORY.non_torch() == 20 * gib


def test_the_cache_is_released_once_as_the_measured_step_begins_and_the_switch_turns_it_off(tmp_path):
    """The release runs as the measured step begins, before the probe reads the bytes the step starts from, and at no
    other step; switched off, nothing is released. The ledger has no caching allocator, so the plans are equal."""
    tracker = _LiveBytes()
    plans = {}
    for release in (True, False):
        callback = GradientCheckpointingPlanCallback(
            _CLEAN, total_device_bytes=2**40, release_cache_before_measure=release, reader=_reader(tracker)
        )
        calls = []

        def record(callback=callback, calls=calls):
            calls.append((callback._steps_begun, callback._probe is None))

        with mock.patch.object(plan_callback, "release_cached_blocks", side_effect=record):
            trace, _ = _drive(callback, "dense", tracker, str(tmp_path / f"release-{release}"), 4)
        assert calls == ([(plan_callback.MEASURE_STEP, True)] if release else [])
        plans[release] = [modes for _, modes in trace]
    assert plans[True] == plans[False] == [None, ALL_UNCHECKED, ALL_UNCHECKED, ALL_UNCHECKED]


def test_releasing_the_cache_collects_garbage_before_the_allocator_returns_its_blocks():
    order = []
    with (
        mock.patch.object(plan_callback.gc, "collect", side_effect=lambda: order.append("collect")),
        mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: order.append("empty_cache")),
    ):
        plan_callback.release_cached_blocks()
    assert order == ["collect", "empty_cache"]


@pytest.mark.parametrize(("raw", "expected"), [(None, True), ("1", True), ("0", False)])
def test_the_builder_reads_the_cache_release_switch_on_by_default(tmp_path, monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(plan_callback.RELEASE_CACHE_BEFORE_MEASURE_ENV, raising=False)
    else:
        monkeypatch.setenv(plan_callback.RELEASE_CACHE_BEFORE_MEASURE_ENV, raw)
    config = SFTConfig(
        output_dir=str(tmp_path),
        bf16=False,
        use_cpu=True,
        gradient_checkpointing=True,
        max_length=SEQ,
        per_device_train_batch_size=2,
    )
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=2**34)),
        mock.patch.object(plan_callback, "detect_gpu_model", return_value="B300"),
        mock.patch.object(plan_callback, "_trains_on_gpu", return_value=True),
    ):
        callback = build_gradient_checkpointing_plan_callback(
            config, _enabled("dense"), ParallelismConfig(), _PlainTrainer, packed_rows=True, multimodal_rows=False
        )
    assert callback.release_cache_before_measure is expected


def _builder_worker(rank: int, out_dir: str, case: str):
    torch.set_num_threads(1)
    model = _enabled("dense")
    config = SFTConfig(
        output_dir=out_dir,
        bf16=False,
        use_cpu=True,
        gradient_checkpointing=True,
        max_length=SEQ,
        per_device_train_batch_size=2,
    )
    # One GPU model reporting two totals (ECC mode), or two GPU models.
    total = 2**34 - (2**30 if case == "mixed_memory" and rank == 1 else 0)
    gpu_model = "H100" if case == "mixed_model" and rank == 1 else "B300"
    # One rank placed on the CPU (or without a GPU) while the other trains on one.
    on_gpu = not (case == "split_device" and rank == 1)
    build = functools.partial(
        build_gradient_checkpointing_plan_callback,
        config,
        model,
        ParallelismConfig(),
        _PlainTrainer,
        packed_rows=case != "unpacked",
        multimodal_rows=False,
    )
    outcome = {}
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=total)),
        mock.patch.object(plan_callback, "detect_gpu_model", return_value=gpu_model),
        mock.patch.object(plan_callback, "_trains_on_gpu", return_value=on_gpu),
    ):
        try:
            # The default keeps the configured checkpointing on a run the plan refuses, on every rank alike, whichever
            # rank found the reason.
            outcome["default"] = build(refuse_unplannable=False) is None
            fresh = build()
        except ValueError as error:
            outcome["error"] = str(error)
        else:
            outcome["floor"] = fresh.floor_index
            outcome["layers"] = fresh.context.num_layers
            outcome["largest_tokens"] = fresh.largest_micro_batch_tokens
            outcome["dense_attention"] = fresh.dense_attention
            outcome["selective_modes"] = fresh.selective_modes
            outcome["total_device_bytes"] = [fresh.total_device_bytes, fresh.context.fingerprint["total_device_bytes"]]
            record = GradientCheckpointingPlan(layer_modes=_modes(4), fingerprint=fresh.context.fingerprint)
            save_gradient_checkpointing_plan(out_dir, record)
            after = build()
            outcome["after_unfinished"] = [after.floor_index, after.failed_layer_modes]
            save_gradient_checkpointing_plan(out_dir, dataclasses.replace(record, finished=True))
            after = build()
            outcome["after_finished"] = [after.floor_index, after.failed_layer_modes]
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(outcome, f)


@pytest.mark.parametrize("case", ["agreed", "mixed_memory", "mixed_model", "unpacked", "split_device"])
def test_the_builder_agrees_one_plan_input_across_ranks_and_floors_on_an_unfinished_record(tmp_path, case):
    run_gloo_ranks(_builder_worker, 2, str(tmp_path), case)
    results = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]
    if case in ("agreed", "mixed_memory"):
        # Every rank budgets on the smallest device, so one plan fits them all.
        smallest = 2**34 - (2**30 if case == "mixed_memory" else 0)
        for outcome in results:
            assert outcome["default"] is False
            assert outcome["floor"] == 0 and outcome["layers"] == LAYERS
            # The tiny model runs sdpa, whose scores span the flattened pack.
            assert outcome["largest_tokens"] == 2 * SEQ and outcome["dense_attention"] is True
            assert outcome["selective_modes"] is False
            assert outcome["total_device_bytes"] == [smallest, smallest]
            assert outcome["after_unfinished"] == [1, list(_modes(4))]
            assert outcome["after_finished"] == [0, None]
    elif case == "mixed_model":
        # The default keeps the configured checkpointing; auto raises on every rank, naming the field, instead of
        # resolving a plan for a cluster it does not describe.
        assert all(r["default"] for r in results)
        assert all("plan's inputs differs across ranks" in r["error"] and "gpu_model" in r["error"] for r in results)
    elif case == "split_device":
        assert all(r["default"] for r in results)
        assert all("needs a GPU" in r["error"] for r in results)
    else:
        assert all(r["default"] for r in results)
        assert all("refused for this run" in r["error"] and "does not pack" in r["error"] for r in results)


def test_the_builder_needs_a_gpu_unless_the_default_keeps_the_configured_checkpointing(tmp_path):
    config = SFTConfig(output_dir=str(tmp_path), bf16=False, use_cpu=True, gradient_checkpointing=True)
    build = functools.partial(
        build_gradient_checkpointing_plan_callback,
        config,
        _enabled("dense"),
        ParallelismConfig(),
        _PlainTrainer,
        packed_rows=True,
        multimodal_rows=False,
    )
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        assert build(refuse_unplannable=False) is None
        with pytest.raises(ValueError, match="GPU"):
            build()
    # A GPU on the host, the run placed on the CPU (use_cpu: true): the trainer's device decides.
    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        assert build(refuse_unplannable=False) is None
        with pytest.raises(ValueError, match="GPU"):
            build()


def test_the_default_keeps_an_aux_loss_runs_checkpointing_and_auto_refuses_it(tmp_path):
    """A checkpointed layer's router aux loss adds a router gradient only through the hand-off, so a model weighing
    one takes no plan, whatever set its flags: on a GPU the default returns before reading the device, and auto
    raises."""
    config = SFTConfig(output_dir=str(tmp_path), bf16=False, gradient_checkpointing=True)
    build = functools.partial(
        build_gradient_checkpointing_plan_callback,
        config,
        _enabled("moe_aux", aux_gradient=False),
        ParallelismConfig(),
        _PlainTrainer,
        packed_rows=True,
        multimodal_rows=False,
    )
    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        assert build(refuse_unplannable=False) is None
        with pytest.raises(ValueError, match="weighs a router aux loss"):
            build()


def test_the_script_hands_the_plan_the_rows_its_caller_names():
    context = ScriptContext(
        parallelism_config=ParallelismConfig(),
        local_rank=0,
        resume_checkpoint=None,
        model_source="model",
        trainer_cls=_PlainTrainer,
    )
    config = SimpleNamespace(gradient_checkpointing=True)
    with (
        mock.patch.object(script_entry, "configure_moe_balancing", return_value="none"),
        mock.patch.object(script_entry, "build_run_callbacks", side_effect=lambda *_args, **_kwargs: []),
        mock.patch.object(script_entry, "build_gradient_checkpointing_plan_callback", return_value="plan") as build,
    ):
        args = SimpleNamespace(gradient_checkpointing_plan="auto")
        assert configure_balancing_and_build_callbacks(
            args, config, "model", context, packed_rows=True, multimodal_rows=True
        ) == ["plan"]
        assert build.call_args.kwargs == {
            "packed_rows": True,
            "multimodal_rows": True,
            "sized_rows": False,
            "refuse_unplannable": True,
        }
        # A script that names no rows (every trainer but SFT) hands the plan unpacked text rows, which it refuses.
        configure_balancing_and_build_callbacks(args, config, "model", context)
        assert build.call_args.kwargs == {
            "packed_rows": False,
            "multimodal_rows": False,
            "sized_rows": False,
            "refuse_unplannable": True,
        }
        # The default reaches only a checkpointed run whose rows are packed or sized, and adds no callback where the
        # builder finds a refusal; any other run builds nothing, as under off.
        args.gradient_checkpointing_plan = "auto_if_eligible"
        build.return_value = None
        assert configure_balancing_and_build_callbacks(args, config, "model", context, sized_rows=True) == []
        assert build.call_count == 3 and build.call_args.kwargs["refuse_unplannable"] is False
        assert configure_balancing_and_build_callbacks(args, config, "model", context) == []
        unchecked = SimpleNamespace(gradient_checkpointing=False)
        assert configure_balancing_and_build_callbacks(args, unchecked, "model", context, packed_rows=True) == []
        args.gradient_checkpointing_plan = "off"
        assert configure_balancing_and_build_callbacks(args, config, "model", context, packed_rows=True) == []
        assert build.call_count == 3


class _Stop(Exception):
    """Raised by the stubbed callback builder, so ``main()`` runs only as far as it."""


_TURNS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]


def _sft_main_rows(tmp_path, yaml_body: str, *, preprocessed_packed: bool | None = None, vlm: bool = False) -> dict:
    """The rows ``sft.py:main()`` hands the callback builder; ``preprocessed_packed=None`` keeps the dataset raw."""
    module = load_script_module("scripts/training/sft.py", "halo_test_sft_checkpointing_plan")
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        f"model_name_or_path: stub/model\ndataset:\n- dummy/dataset\noutput_dir: {tmp_path / 'out'}\n"
        f"bf16: false\nuse_cpu: true\nmax_length: {SEQ}\ngradient_checkpointing_plan: auto\n{yaml_body}"
    )
    rows = {"prompt": [_TURNS]}
    dataset = DatasetDict({"train": Dataset.from_dict(rows), "test": Dataset.from_dict(rows)})
    runtime = SimpleNamespace(
        parallelism_config=ParallelismConfig(),
        model_source="stub/model",
        local_rank=0,
        resume_checkpoint=None,
        trainer_cls=_PlainTrainer,
    )
    policy = SimpleNamespace(model=mock.Mock(), tokenizer=mock.Mock(), processing_class=mock.Mock())
    captured = {}

    def build_callbacks(*_args, **kwargs):
        captured.update({key: kwargs[key] for key in ("packed_rows", "multimodal_rows", "sized_rows")})
        raise _Stop

    no_op = {
        name: mock.DEFAULT
        for name in (
            "reject_multi_document_rows",
            "reject_unsupported_vlm_sft_options",
            "install_resolved_tokenizer",
            "apply_text_path_padding_side",
            "apply_vision_options",
            "log_model_info",
            "log_script_dataset_examples",
        )
    }
    data = (dataset["train"], dataset["test"], None, mock.Mock())
    with (
        mock.patch.multiple(module, **no_op),
        mock.patch.object(module, "probe_checkpoint", return_value=(Qwen3Config(), vlm)),
        mock.patch.object(module, "has_dense_kernel_row_refusal", return_value=False),
        mock.patch.object(module, "init_training_script", return_value=runtime),
        mock.patch.object(
            module, "load_script_datasets", return_value=((dataset, preprocessed_packed is not None), False)
        ),
        mock.patch.object(module, "resolve_vlm_run", return_value=vlm),
        mock.patch.object(
            module, "load_preprocessed_metadata", return_value=SimpleNamespace(packed=preprocessed_packed, is_vlm=vlm)
        ),
        mock.patch.object(module, "plan_row_attention", return_value=SimpleNamespace(attn_default=None)),
        mock.patch.object(module, "load_policy_model", return_value=policy),
        mock.patch.object(module, "apply_max_length", return_value=policy.tokenizer),
        mock.patch.object(module, "configure_adapter_training", return_value=None),
        mock.patch.object(module, "_prepare_text_data", return_value=data),
        mock.patch.object(module, "_prepare_vlm_data", return_value=data),
        mock.patch.object(module.GenerateExamplesCallback, "from_config", return_value=None),
        mock.patch.object(module, "configure_balancing_and_build_callbacks", side_effect=build_callbacks),
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(config_file)]),
        pytest.raises(_Stop),
    ):
        module.main()
    return captured


@pytest.mark.parametrize(
    ("yaml_body", "preprocessed_packed", "vlm", "packed_rows"),
    [
        ("packing: true\n", None, False, True),
        ("", None, False, False),
        # The collator builds what the corpus was baked as, whatever ``packing`` says.
        ("", True, False, True),
        ("packing: true\n", False, False, False),
        ("packing: true\n", None, True, True),
    ],
    ids=["raw_packed", "raw_unpacked", "preprocessed_packed", "preprocessed_unpacked", "vlm"],
)
def test_sft_hands_the_plan_the_rows_its_collator_builds(tmp_path, yaml_body, preprocessed_packed, vlm, packed_rows):
    """No SFT row passes max_length, raw or pre-processed, so every row set here is sized."""
    captured = _sft_main_rows(tmp_path, yaml_body, preprocessed_packed=preprocessed_packed, vlm=vlm)
    assert captured == {"packed_rows": packed_rows, "multimodal_rows": vlm, "sized_rows": True}


def test_both_selective_modes_keep_a_rank_wide_output_of_a_wide_contraction():
    """LoRA's rank-r down projection ``x A^T`` (K = d_in, N = r) is kept by both selective modes, on both sides of each
    width limit; its up projection (K = r) and the full-width matmuls keep their rules."""
    floor, rank_max = plan_model.SELECTIVE_MIN_WIDTH, plan_model.KEPT_RANK_MAX_WIDTH
    for mode in plan_model.SELECTIVE_MODES:
        assert plan_model.is_kept_matmul((6656, 64), mode)
        assert plan_model.is_kept_matmul((floor, rank_max), mode)
        assert not plan_model.is_kept_matmul((floor - 1, rank_max), mode)
        assert not plan_model.is_kept_matmul((floor, rank_max + 1), mode)
        assert not plan_model.is_kept_matmul((64, 19968), mode)
        assert plan_model.is_kept_matmul((6656, 256), mode)
    assert plan_model.is_kept_matmul((6656, 4096), MATMULS)
    assert not plan_model.is_kept_matmul((6656, 4096), HIGH_K)
    for mode in (FULL, UNCHECKED):
        assert not plan_model.is_kept_matmul((6656, 64), mode)


def _recording_policy(mode: LayerCheckpointingMode, decisions: list) -> functools.partial:
    """The plan's selective contexts for ``mode``, appending each matmul's decision in the recompute to ``decisions``."""
    policy = plan_model._selective_policy(mode)

    def recorded(ctx, op, *args, **kwargs):
        decision = policy(ctx, op, *args, **kwargs)
        if ctx.is_recompute and op in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
            decisions.append((op, decision))
        return decision

    return functools.partial(create_selective_checkpoint_contexts, recorded)


def test_a_selective_recompute_replays_the_lora_up_projection_but_not_the_rank_product():
    """Under either selective policy, the backward's recompute of ``(base + (x A^T) B^T)^2`` takes the rank-r product
    from the selective checkpoint's cache and runs the up projection's addmm again (a cached op the forward did not
    store raises there). Gradients equal full recompute's."""
    torch.manual_seed(0)
    k, n, r = 2 * plan_model.SELECTIVE_MIN_WIDTH, 3 * plan_model.SELECTIVE_MIN_WIDTH, 16
    x = torch.randn(32, k, dtype=torch.float64, requires_grad=True)
    base = torch.randn(32, n, dtype=torch.float64, requires_grad=True)
    a = torch.randn(r, k, dtype=torch.float64, requires_grad=True)
    b = torch.randn(n, r, dtype=torch.float64, requires_grad=True)

    def layer(x, base):
        # square() saves y, as the block's consumers of a projection do, so the recompute reaches the up projection
        return torch.addmm(base, torch.mm(x, a.t()), b.t(), alpha=2.0).square()

    def grads(context_fn):
        for t in (x, base, a, b):
            t.grad = None
        checkpoint(
            layer, x, base, use_reentrant=False, **({"context_fn": context_fn} if context_fn else {})
        ).sum().backward()
        return [t.grad.clone() for t in (x, base, a, b)]

    reference = grads(None)
    for mode in plan_model.SELECTIVE_MODES:
        decisions = []
        got = grads(_recording_policy(mode, decisions))
        assert decisions == [
            (torch.ops.aten.mm.default, CheckpointPolicy.MUST_SAVE),
            (torch.ops.aten.addmm.default, CheckpointPolicy.PREFER_RECOMPUTE),
        ], mode
        assert all(torch.equal(g, e) for g, e in zip(got, reference, strict=True)), mode


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
