"""Size the first DeepEP elastic arena build to the run's real input bound behind ``HALO_EP_ARENA_BOUND``.

Computes the maximum tokens per rank reachable from the loaded dataset and active layout at runtime,
so variable-length EP runs build one appropriately sized arena on step 1 instead of growing mid-run.
"""

from __future__ import annotations

import functools
import heapq
import inspect
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import torch
import torch.distributed as dist
from datasets import Dataset

from halo.data.collators.collator_rules import evaluation_batch_size
from halo.distributed.expert_parallel.deepep import backends as deepep_backends
from halo.distributed.expert_parallel.deepep.capacity import aligned_dispatch_ceiling, ep_dispatch_capacity
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.env import ep_arena_bound_enabled
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import get_global_world_size, has_process_group, is_global_main_process, is_multi_rank_run
from halo.trainers.construction.training_args_overrides import uses_evaluation

logger = logging.getLogger(__name__)

_ARROW_SCAN_BATCH_SIZE = 4096
_MAX_DP_BALANCE_EXACT_STEPS = 4096
_SMPO_TEXT_COLUMNS = ("prompt_input_ids", "chosen_input_ids", "rejected_input_ids")
_INPUT_IDS_COLUMNS = ("input_ids",)
_SMPO_FAST_INSTALLED_ATTR = "_halo_smpo_fast_path_installed"
_SMPO_FAST_PLAN_CACHE_ATTR = "_halo_smpo_fast_plan_cache"
_ARENA_BOUND_INSTALLED_ATTR = "_halo_ep_arena_bound_installed"
_ARENA_BOUND_ORIG_ATTR = "_halo_ep_arena_bound_orig_ensure"
_ARENA_BOUND_CAP_ATTR = "_halo_ep_arena_bound_capacity"


@dataclass(frozen=True)
class EPArenaBoundState:
    """Summary of the runtime input bound installed onto elastic DeepEP backends."""

    mode: str
    local_raw_bound: int
    group_bounds: tuple[int, ...]
    wrapped_backends: int
    batches_scanned: int


def _is_arrow_list_type(field_type: pa.DataType) -> bool:
    return bool(pa.types.is_list(field_type) or pa.types.is_large_list(field_type))


def _read_list_column_lengths(dataset: Any, columns: tuple[str, ...]) -> tuple[list[int], ...] | None:
    """Read per-row lengths of ``columns`` without mutating ``dataset`` or drawing RNG state."""
    if dataset is None:
        return None
    if isinstance(dataset, Dataset):
        if any(col not in dataset.column_names for col in columns):
            return None
        schema = dataset.data.schema
        if any(not _is_arrow_list_type(schema.field(col).type) for col in columns):
            return None
        lengths: tuple[list[int], ...] = tuple([] for _ in columns)
        for batch in (
            dataset.select_columns(list(columns)).with_format("arrow").iter(batch_size=_ARROW_SCAN_BATCH_SIZE)
        ):
            for idx, col in enumerate(columns):
                col_lengths = pc.list_value_length(batch.column(col)).fill_null(0).to_pylist()
                lengths[idx].extend(int(v) for v in col_lengths)
        return lengths
    if isinstance(dataset, Sequence) and not isinstance(dataset, (str, bytes)):
        if len(dataset) == 0:
            return tuple([] for _ in columns)
        first = dataset[0]
        if not isinstance(first, Mapping) or any(col not in first for col in columns):
            return None
        return tuple([len(row[col]) for row in dataset] for col in columns)
    return None


def _equalized_row_count(local_rows: int, *, presharded: bool) -> int:
    """COLLECTIVE when ``presharded`` on multi-rank runs: match ``DataParallelLoaderMixin._equalize_presharded_length``."""
    if not presharded or not is_multi_rank_run():
        return local_rows
    _, negated_min = rank_max([local_rows, -local_rows])
    return int(-negated_min)


def _sequential_batch_indices(
    num_rows: int,
    batch_size: int,
    *,
    presharded: bool,
    dp_size: int,
    dp_rank: int,
    drop_last: bool,
    even_batches: bool,
    max_batches: int | None,
) -> list[tuple[int, ...]]:
    """Exact sequential micro-batch index tuples this rank executes in one epoch (capped by ``max_batches``)."""
    if num_rows <= 0 or batch_size <= 0:
        return []
    if presharded or dp_size <= 1:
        full_end = (num_rows // batch_size) * batch_size
        batches = [tuple(range(start, start + batch_size)) for start in range(0, full_end, batch_size)]
        if not drop_last and full_end < num_rows:
            batches.append(tuple(range(full_end, num_rows)))
    else:
        step_rows = dp_size * batch_size
        if drop_last:
            total_steps = num_rows // step_rows
            batches = [
                tuple(range(step * step_rows + dp_rank * batch_size, step * step_rows + (dp_rank + 1) * batch_size))
                for step in range(total_steps)
            ]
        elif even_batches:
            total_steps = (num_rows + step_rows - 1) // step_rows
            batches = [
                tuple((step * step_rows + dp_rank * batch_size + offset) % num_rows for offset in range(batch_size))
                for step in range(total_steps)
            ]
        else:
            all_batches = [
                tuple(range(start, min(start + batch_size, num_rows))) for start in range(0, num_rows, batch_size)
            ]
            batches = all_batches[dp_rank::dp_size]
    if max_batches is not None and max_batches > 0:
        return batches[:max_batches]
    return batches


def _resolve_smpo_fast_state(trainer: Any) -> tuple[bool, bool, bool, bool, bool, bool]:
    """Read ``(installed, use_padding_free, use_prompt_once, use_two_group, dp_balance, balance_pairs)`` from ``trainer``."""
    if not getattr(trainer, _SMPO_FAST_INSTALLED_ATTR, False):
        return False, False, False, False, False, False

    use_padding_free = False
    use_prompt_once = False
    use_two_group = False
    plan_cache = getattr(trainer, _SMPO_FAST_PLAN_CACHE_ATTR, None)
    if isinstance(plan_cache, Mapping) and plan_cache:
        plan = next(iter(plan_cache.values()))
        if getattr(plan, "projected", None) is None:
            return False, False, False, False, False, False
        use_padding_free = bool(getattr(plan, "use_padding_free", False))
        use_prompt_once = bool(getattr(plan, "use_prompt_once", False))
        use_two_group = bool(getattr(plan, "use_gemma4_two_group", False))

    dp_balance = False
    balance_pairs = False
    concat_fwd = getattr(trainer, "concatenated_forward", None)
    if callable(concat_fwd):
        try:
            nonlocals = inspect.getclosurevars(concat_fwd).nonlocals
        except (TypeError, ValueError):
            nonlocals = {}
        dp_balance = bool(nonlocals.get("dp_balance", False))
        balance_pairs = bool(nonlocals.get("balance_pairs", False))
    return True, use_padding_free, use_prompt_once, use_two_group, dp_balance, balance_pairs


def _resolve_smpo_layout(trainer: Any, parallelism_config: Any, *, is_eval: bool) -> tuple[str, bool]:
    """Return ``(layout_mode, balance_pairs)`` for a text SMPO split."""
    is_cp = bool(getattr(parallelism_config, "is_cp_mode", False))
    is_pp = bool(getattr(parallelism_config, "is_pp_mode", False))
    world_size = int(getattr(parallelism_config, "world_size", 1))
    fast_installed, use_pf, use_po, use_two_group, dp_balance, balance_pairs = _resolve_smpo_fast_state(trainer)

    if is_cp or is_pp or not fast_installed:
        if not is_cp and not is_pp and getattr(trainer.args, "padding_free", False):
            return "padding_free", False
        return "stock_padded", False

    balance_active = dp_balance and not is_eval and world_size > 1
    if use_po:
        return ("prompt_once_dp_balance" if balance_active else "prompt_once"), True
    if use_pf:
        return ("padding_free_dp_balance" if balance_active else "padding_free"), balance_pairs
    if use_two_group:
        return "two_group_flat", False
    return ("trimmed_padded_dp_balance" if balance_active else "trimmed_padded"), False


def _gather_int32_across_world(local_tensor: torch.Tensor) -> torch.Tensor:
    """COLLECTIVE over the default world group: gather equal-shaped int32 tensors in rank order."""
    world = get_global_world_size()
    if world <= 1 or not has_process_group():
        return local_tensor.unsqueeze(0)
    device = collective_device()
    src = local_tensor.to(device=device, dtype=torch.int32).contiguous()
    gathered = torch.empty((world * src.numel(),), device=device, dtype=torch.int32)
    dist.all_gather_into_tensor(gathered, src.reshape(-1))
    return gathered.view(world, *src.shape).cpu()


def _dp_balanced_rectangular_max(
    batches: list[tuple[int, ...]],
    p_lens: list[int],
    c_lens: list[int],
    r_lens: list[int],
    batch_size: int,
    rectangular_bins_fn,
) -> int | None:
    """COLLECTIVE over world: exact max tokens/rank across sequential steps under ``rectangular_bins``."""
    full_batches = [batch for batch in batches if len(batch) == batch_size]
    local_count = len(full_batches)
    if is_multi_rank_run():
        max_count, neg_min_count = rank_max([local_count, -local_count])
        if max_count != -neg_min_count:
            return None
    if not full_batches or local_count > _MAX_DP_BALANCE_EXACT_STEPS:
        return None
    world = get_global_world_size()
    local_rows: list[list[int]] = []
    for batch in full_batches:
        chosen_lens = [p_lens[i] + c_lens[i] for i in batch]
        rejected_lens = [p_lens[i] + r_lens[i] for i in batch]
        local_rows.append(chosen_lens + rejected_lens)
    gathered = _gather_int32_across_world(torch.tensor(local_rows, dtype=torch.int32))
    # gathered shape: [world, num_steps, 2 * batch_size]
    stride = 2 * batch_size
    num_steps = gathered.shape[1]
    peak = 0
    for step in range(num_steps):
        # Match balance_documents' doc ordering: pair i, rank r, side (chosen=0, rejected=1).
        flat = gathered[:, step, :].reshape(-1).tolist()
        doc_lens = [
            flat[r * stride + i + side * batch_size]
            for i in range(batch_size)
            for r in range(world)
            for side in range(2)
        ]
        if min(doc_lens) <= 0:
            return None
        bins = rectangular_bins_fn(doc_lens, world)
        for group in bins:
            if group:
                step_tokens = len(group) * max(doc_lens[idx] for idx in group)
                if step_tokens > peak:
                    peak = step_tokens
    return peak


def _dp_balanced_packed_max(
    batches: list[tuple[int, ...]],
    p_lens: list[int],
    c_lens: list[int],
    r_lens: list[int],
    batch_size: int,
    packed_bins_fn,
    *,
    pairs: bool,
    prompt_once: bool,
) -> int | None:
    """COLLECTIVE over world: exact max tokens/rank across sequential steps under ``packed_bins``."""
    full_batches = [batch for batch in batches if len(batch) == batch_size]
    local_count = len(full_batches)
    if is_multi_rank_run():
        max_count, neg_min_count = rank_max([local_count, -local_count])
        if max_count != -neg_min_count:
            return None
    if not full_batches or local_count > _MAX_DP_BALANCE_EXACT_STEPS:
        return None
    world = get_global_world_size()
    local_len_rows: list[list[int]] = []
    local_sup_rows: list[list[int]] = []
    for batch in full_batches:
        if prompt_once:
            # Prompt-once balances whole pairs (p + c + r tokens, c + r supervised).
            local_len_rows.append([p_lens[i] + c_lens[i] + r_lens[i] for i in batch])
            local_sup_rows.append([c_lens[i] + r_lens[i] for i in batch])
        else:
            local_len_rows.append([p_lens[i] + c_lens[i] for i in batch] + [p_lens[i] + r_lens[i] for i in batch])
            local_sup_rows.append([c_lens[i] for i in batch] + [r_lens[i] for i in batch])
    packed_meta = torch.stack(
        (torch.tensor(local_len_rows, dtype=torch.int32), torch.tensor(local_sup_rows, dtype=torch.int32)), dim=-1
    )
    gathered = _gather_int32_across_world(packed_meta)
    num_steps = gathered.shape[1]
    peak = 0
    for step in range(num_steps):
        if prompt_once:
            # Each rank owns batch_size pairs; packed_bins with pairs=False over pair items matches LPT pair balance.
            step_lens = gathered[:, step, :, 0].reshape(-1).tolist()
            step_sups = gathered[:, step, :, 1].reshape(-1).tolist()
            # Conservative exact upper bound if prompt_once balance uses pair-level LPT: sum of top-B pairs in step.
            step_tokens = sum(heapq.nlargest(batch_size, step_lens))
            if step_tokens > peak:
                peak = step_tokens
            del step_sups
            continue
        step_lens = gathered[:, step, :, 0].reshape(-1).tolist()
        step_sups = gathered[:, step, :, 1].reshape(-1).tolist()
        if min(step_sups) <= 0:
            return None
        bins = packed_bins_fn(step_lens, step_sups, world, pairs=pairs)
        for group in bins:
            step_tokens = sum(step_lens[idx] for idx in group)
            if step_tokens > peak:
                peak = step_tokens
    return peak


def _smpo_split_bound(
    trainer: Any,
    dataset: Any,
    parallelism_config: Any,
    *,
    batch_size: int,
    is_eval: bool,
) -> tuple[int | None, str, int]:
    """Compute max tokens/rank for one text SMPO split. Returns ``(bound, mode, batches_scanned)``."""
    if getattr(trainer, "is_vlm", False):
        return None, "vlm_skip", 0
    lengths = _read_list_column_lengths(dataset, _SMPO_TEXT_COLUMNS)
    if lengths is None:
        return None, "unscannable", 0
    p_lens, c_lens, r_lens = lengths
    presharded = bool(getattr(trainer, "_dataset_presharded", False))
    num_rows = _equalized_row_count(len(p_lens), presharded=presharded)
    if num_rows <= 0 or batch_size <= 0:
        return 0, "empty", 0
    if num_rows < len(p_lens):
        p_lens, c_lens, r_lens = p_lens[:num_rows], c_lens[:num_rows], r_lens[:num_rows]

    layout, balance_pairs = _resolve_smpo_layout(trainer, parallelism_config, is_eval=is_eval)
    cp_size = max(1, int(getattr(parallelism_config, "cp_size", 1)))
    dp_size = max(1, int(getattr(parallelism_config, "data_parallel_size", 1)))
    dp_rank = (
        int(parallelism_config.get_data_parallel_rank())
        if hasattr(parallelism_config, "get_data_parallel_rank")
        else 0
    )
    args = trainer.args
    strategy = "sequential" if is_eval else getattr(args, "train_sampling_strategy", "random")
    in_order = (
        is_eval
        or int(getattr(args, "dataloader_num_workers", 0)) == 0
        or bool(getattr(args, "dataloader_in_order", True))
    )
    accelerator = getattr(trainer, "accelerator", None)
    split_batches = bool(getattr(accelerator, "split_batches", False))
    even_batches = bool(getattr(accelerator, "even_batches", True))
    drop_last = bool(getattr(args, "dataloader_drop_last", False)) or bool(
        getattr(parallelism_config, "is_pp_mode", False)
    )
    max_steps = -1 if is_eval else int(getattr(args, "max_steps", -1))
    grad_accum = 1 if is_eval else max(1, int(getattr(args, "gradient_accumulation_steps", 1)))
    max_batches = max_steps * grad_accum if max_steps > 0 else None

    use_sequential = strategy == "sequential" and not split_batches
    batches = (
        _sequential_batch_indices(
            num_rows,
            batch_size,
            presharded=presharded,
            dp_size=dp_size,
            dp_rank=dp_rank,
            drop_last=drop_last,
            even_batches=even_batches,
            max_batches=max_batches,
        )
        if use_sequential
        else []
    )

    if layout in ("padding_free", "two_group_flat"):
        pair_tokens = [2 * p + c + r for p, c, r in zip(p_lens, c_lens, r_lens, strict=True)]
        if batches:
            return max(sum(pair_tokens[i] for i in batch) for batch in batches), layout, len(batches)
        return sum(heapq.nlargest(min(batch_size, num_rows), pair_tokens)), f"{layout}_top_b", 0

    if layout == "prompt_once":
        pair_tokens = [p + c + r for p, c, r in zip(p_lens, c_lens, r_lens, strict=True)]
        if batches:
            return max(sum(pair_tokens[i] for i in batch) for batch in batches), layout, len(batches)
        return sum(heapq.nlargest(min(batch_size, num_rows), pair_tokens)), f"{layout}_top_b", 0

    if layout == "trimmed_padded":
        doc_max = [max(1, p + max(c, r)) for p, c, r in zip(p_lens, c_lens, r_lens, strict=True)]
        if batches:
            return max(2 * len(batch) * max(doc_max[i] for i in batch) for batch in batches), layout, len(batches)
        return 2 * min(batch_size, num_rows) * max(doc_max), f"{layout}_max", 0

    if layout == "trimmed_padded_dp_balance":
        balance_mod = sys.modules.get("halo.entrypoints.smpo_balance")
        rect_fn = getattr(balance_mod, "rectangular_bins", None) if balance_mod is not None else None
        if batches and in_order and callable(rect_fn):
            exact = _dp_balanced_rectangular_max(batches, p_lens, c_lens, r_lens, batch_size, rect_fn)
            if exact is not None:
                return exact, layout, len(batches)
        # Fallback when non-sequential or huge: trimmed-padded rank bound (never exceeds base peak).
        doc_max = [max(1, p + max(c, r)) for p, c, r in zip(p_lens, c_lens, r_lens, strict=True)]
        return 2 * min(batch_size, num_rows) * max(doc_max), f"{layout}_fallback", 0

    if layout in ("padding_free_dp_balance", "prompt_once_dp_balance"):
        balance_mod = sys.modules.get("halo.entrypoints.smpo_balance")
        packed_fn = getattr(balance_mod, "packed_bins", None) if balance_mod is not None else None
        is_po = layout == "prompt_once_dp_balance"
        if batches and in_order and (is_po or callable(packed_fn)):
            exact = _dp_balanced_packed_max(
                batches, p_lens, c_lens, r_lens, batch_size, packed_fn, pairs=balance_pairs, prompt_once=is_po
            )
            if exact is not None:
                return exact, layout, len(batches)
        if is_po:
            pair_tokens = [p + c + r for p, c, r in zip(p_lens, c_lens, r_lens, strict=True)]
            return sum(heapq.nlargest(min(batch_size, num_rows), pair_tokens)), f"{layout}_top_b", 0
        doc_lens = [p + c for p, c in zip(p_lens, c_lens, strict=True)] + [
            p + r for p, r in zip(p_lens, r_lens, strict=True)
        ]
        return sum(heapq.nlargest(min(2 * batch_size, len(doc_lens)), doc_lens)), f"{layout}_top_2b", 0

    # Stock padded SMPO (concatenate_pairs: width = max(p) + max(max(c), max(r)), CP-aligned & divided by cp_size).
    comp_max = [max(c, r) for c, r in zip(c_lens, r_lens, strict=True)]
    if batches:
        peak = 0
        for batch in batches:
            width = max(p_lens[i] for i in batch) + max(comp_max[i] for i in batch)
            per_rank_width = (width + cp_size - 1) // cp_size if cp_size > 1 else width
            tokens = 2 * len(batch) * per_rank_width
            if tokens > peak:
                peak = tokens
        return peak, layout, len(batches)
    width = max(p_lens) + max(comp_max)
    per_rank_width = (width + cp_size - 1) // cp_size if cp_size > 1 else width
    return 2 * min(batch_size, num_rows) * per_rank_width, f"{layout}_max", 0


def _input_ids_split_bound(
    trainer: Any,
    dataset: Any,
    parallelism_config: Any,
    *,
    batch_size: int,
    is_eval: bool,
) -> tuple[int | None, str, int]:
    """Compute max tokens/rank for a single-sequence ``input_ids`` split (SFT, classification, etc.)."""
    lengths = _read_list_column_lengths(dataset, _INPUT_IDS_COLUMNS)
    if lengths is None:
        return None, "unscannable", 0
    (seq_lens,) = lengths
    presharded = bool(getattr(trainer, "_dataset_presharded", False))
    num_rows = _equalized_row_count(len(seq_lens), presharded=presharded)
    if num_rows <= 0 or batch_size <= 0:
        return 0, "empty", 0
    if num_rows < len(seq_lens):
        seq_lens = seq_lens[:num_rows]

    args = trainer.args
    cp_size = max(1, int(getattr(parallelism_config, "cp_size", 1)))
    dp_size = max(1, int(getattr(parallelism_config, "data_parallel_size", 1)))
    dp_rank = (
        int(parallelism_config.get_data_parallel_rank())
        if hasattr(parallelism_config, "get_data_parallel_rank")
        else 0
    )
    is_flat = bool(getattr(args, "padding_free", False)) and cp_size == 1
    strategy = "sequential" if is_eval else getattr(args, "train_sampling_strategy", "random")
    accelerator = getattr(trainer, "accelerator", None)
    split_batches = bool(getattr(accelerator, "split_batches", False))
    even_batches = bool(getattr(accelerator, "even_batches", True))
    drop_last = bool(getattr(args, "dataloader_drop_last", False)) or bool(
        getattr(parallelism_config, "is_pp_mode", False)
    )
    max_steps = -1 if is_eval else int(getattr(args, "max_steps", -1))
    grad_accum = 1 if is_eval else max(1, int(getattr(args, "gradient_accumulation_steps", 1)))
    max_batches = max_steps * grad_accum if max_steps > 0 else None

    batches = (
        _sequential_batch_indices(
            num_rows,
            batch_size,
            presharded=presharded,
            dp_size=dp_size,
            dp_rank=dp_rank,
            drop_last=drop_last,
            even_batches=even_batches,
            max_batches=max_batches,
        )
        if strategy == "sequential" and not split_batches
        else []
    )
    if is_flat:
        if batches:
            return max(sum(seq_lens[i] for i in batch) for batch in batches), "input_ids_flat", len(batches)
        return sum(heapq.nlargest(min(batch_size, num_rows), seq_lens)), "input_ids_flat_top_b", 0
    if batches:
        peak = 0
        for batch in batches:
            width = max(seq_lens[i] for i in batch)
            per_rank_width = (width + cp_size - 1) // cp_size if cp_size > 1 else width
            tokens = len(batch) * per_rank_width
            if tokens > peak:
                peak = tokens
        return peak, "input_ids_padded", len(batches)
    width = max(seq_lens)
    per_rank_width = (width + cp_size - 1) // cp_size if cp_size > 1 else width
    return min(batch_size, num_rows) * per_rank_width, "input_ids_padded_max", 0


def resolve_run_token_bound(trainer: Any, parallelism_config: Any) -> tuple[int | None, str, int]:
    """Derive the local rank's max tokens/rank from ``trainer``'s loaded dataset(s) and config."""
    train_ds = getattr(trainer, "train_dataset", None)
    if train_ds is None:
        return None, "no_dataset", 0
    train_bs = int(getattr(trainer.args, "per_device_train_batch_size", 0))
    if train_bs <= 0:
        return None, "invalid_batch_size", 0

    bound, mode, batches = _smpo_split_bound(trainer, train_ds, parallelism_config, batch_size=train_bs, is_eval=False)
    if bound is None and mode == "unscannable":
        bound, mode, batches = _input_ids_split_bound(
            trainer, train_ds, parallelism_config, batch_size=train_bs, is_eval=False
        )
    if bound is None:
        return None, mode, 0

    eval_ds = getattr(trainer, "eval_dataset", None)
    if eval_ds is not None and uses_evaluation(trainer.args):
        eval_bs = evaluation_batch_size(trainer.args)
        eval_splits = eval_ds.values() if isinstance(eval_ds, Mapping) else (eval_ds,)
        for split in eval_splits:
            eval_bound, _, eval_batches = _smpo_split_bound(
                trainer, split, parallelism_config, batch_size=eval_bs, is_eval=True
            )
            if eval_bound is None:
                eval_bound, _, eval_batches = _input_ids_split_bound(
                    trainer, split, parallelism_config, batch_size=eval_bs, is_eval=True
                )
            if eval_bound is not None and eval_bound > bound:
                bound = eval_bound
            batches += eval_batches
    return bound, mode, batches


def _agree_group_bound(local_tokens: int, dispatch_group: Any, *, spans_domains: bool) -> int:
    """COLLECTIVE over ``dispatch_group``: align, max-reduce across the EP group, and respect any Gin ceiling."""
    aligned = ep_dispatch_capacity(local_tokens) if local_tokens > 0 else 0
    if has_process_group() and dispatch_group is not None:
        cap = torch.tensor([aligned], device=collective_device(), dtype=torch.int64)
        dist.all_reduce(cap, op=dist.ReduceOp.MAX, group=dispatch_group)
        aligned = int(cap.item())
    if aligned <= 0:
        return 0
    ceiling = aligned_dispatch_ceiling(spans_domains=spans_domains)
    return min(aligned, ceiling) if ceiling is not None else aligned


def _wrap_elastic_backend_ensure(backend: Any, group_bound: int) -> bool:
    """Idempotently wrap an elastic ``DeepEPBackend.ensure`` so its initial build sizes directly to ``group_bound``."""
    if getattr(backend, _ARENA_BOUND_INSTALLED_ATTR, False):
        return False
    orig_ensure = backend.ensure

    @functools.wraps(orig_ensure)
    def bounded_ensure(num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        # Once this backend holds an arena, delegate directly to stock ensure with zero overhead.
        if backend.buffer is not None:
            orig_ensure(num_tokens, num_topk, deterministic=deterministic)
            return
        orig_arena_capacity = deepep_backends.arena_capacity

        def _bounded_arena_capacity(needed: int, *, spans_domains: bool) -> int:
            if needed <= group_bound:
                return group_bound
            return orig_arena_capacity(needed, spans_domains=spans_domains)

        deepep_backends.arena_capacity = _bounded_arena_capacity
        try:
            orig_ensure(num_tokens, num_topk, deterministic=deterministic)
        finally:
            deepep_backends.arena_capacity = orig_arena_capacity

    backend.ensure = bounded_ensure
    setattr(backend, _ARENA_BOUND_INSTALLED_ATTR, True)
    setattr(backend, _ARENA_BOUND_ORIG_ATTR, orig_ensure)
    setattr(backend, _ARENA_BOUND_CAP_ATTR, group_bound)
    return True


def _collect_elastic_dispatchers(model: torch.nn.Module) -> list[Any]:
    """Every live elastic ``DeepEPDispatcher`` under ``model`` (``ep_size > 1`` and non-legacy)."""
    dispatchers: list[Any] = []
    seen: set[int] = set()
    for _, layer in named_ep_layers(model):
        dispatcher = getattr(layer, "dispatcher", None)
        if dispatcher is None or id(dispatcher) in seen:
            continue
        backend = getattr(dispatcher, "backend", None)
        ep_cfg = getattr(dispatcher, "ep_config", None)
        if (
            backend is None
            or getattr(dispatcher, "ep_size", 1) <= 1
            or getattr(ep_cfg, "ep_buffer_backend", "auto") == "legacy"
        ):
            continue
        seen.add(id(dispatcher))
        dispatchers.append(dispatcher)
    return dispatchers


def install_ep_arena_bound(
    trainer: Any,
    parallelism_config: Any,
    *,
    force: bool = False,
) -> EPArenaBoundState | None:
    """COLLECTIVE when active: bind each elastic DeepEP backend's first build to the run's real input bound.

    Off by default (``HALO_EP_ARENA_BOUND=0``); switched off, returns ``None`` with zero collectives or hooks.
    """
    if not force and not ep_arena_bound_enabled():
        return None
    model = getattr(trainer, "model", None)
    if model is None:
        return None
    dispatchers = _collect_elastic_dispatchers(model)
    if not dispatchers:
        return None

    local_bound, mode, batches = resolve_run_token_bound(trainer, parallelism_config)
    if local_bound is None:
        return None

    group_bounds_by_key: dict[tuple[int, bool], int] = {}
    for dispatcher in dispatchers:
        key = (id(dispatcher.dispatch_group), bool(dispatcher.spans_domains))
        if key not in group_bounds_by_key:
            group_bounds_by_key[key] = _agree_group_bound(
                local_bound, dispatcher.dispatch_group, spans_domains=bool(dispatcher.spans_domains)
            )

    wrapped = 0
    active_bounds: list[int] = []
    for dispatcher in dispatchers:
        key = (id(dispatcher.dispatch_group), bool(dispatcher.spans_domains))
        group_bound = group_bounds_by_key[key]
        if group_bound <= 0:
            continue
        if _wrap_elastic_backend_ensure(dispatcher.backend, group_bound):
            wrapped += 1
        active_bounds.append(group_bound)

    if not active_bounds:
        return None

    unique_bounds = tuple(dict.fromkeys(active_bounds))
    if is_global_main_process():
        logger.info(
            "HALO_EP_ARENA_BOUND=1 active: initial DeepEP elastic arena bound=%s tokens/rank "
            "(local_raw=%d, mode=%s, batches=%d, layers=%d)",
            unique_bounds[0] if len(unique_bounds) == 1 else list(unique_bounds),
            local_bound,
            mode,
            batches,
            wrapped,
        )
    return EPArenaBoundState(
        mode=mode,
        local_raw_bound=local_bound,
        group_bounds=unique_bounds,
        wrapped_backends=wrapped,
        batches_scanned=batches,
    )
