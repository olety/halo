"""Size the initial elastic DeepEP arena from the run's loaded input bound (``HALO_EP_ARENA_BOUND``). Off by default;
avoids mid-run buffer growth, retired arenas, and cold DeepEP JIT recompilation without changing training batches."""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Mapping
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep import backends as deepep_backends
from halo.distributed.expert_parallel.deepep.capacity import aligned_dispatch_ceiling, ep_dispatch_capacity
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints import smpo_balance
from halo.env import EP_ARENA_BOUND_ENV, env_flag, ep_arena_bound_enabled
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.collectives import collective_device
from halo.runtime.ranks import has_process_group, is_global_main_process

logger = logging.getLogger(__name__)

_PREFERENCE_COLUMNS = ("prompt_input_ids", "chosen_input_ids", "rejected_input_ids")
_MEDIA_COLUMNS = frozenset({"images", "image", "pixel_values", "pixel_values_videos", "videos", "audio"})
# Exact per-step replay of cross-rank document balancing stays sub-second up to a few thousand steps.
_MAX_EXACT_BALANCE_STEPS = 4096
_BOUND_MARKER_ATTR = "_halo_ep_arena_bound"


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _enum_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    raw = value.value if hasattr(value, "value") else value
    return str(raw).lower()


def _unwrap_base_model(trainer: Any, model: Any) -> Any:
    accelerator = getattr(trainer, "accelerator", None)
    unwrapped = accelerator.unwrap_model(model) if accelerator is not None else model
    return base_transformers_model(unwrapped)


def _iter_elastic_ep_layers(model: Any) -> list[EPMoELayerBase]:
    """Every ``EPMoELayerBase`` on ``model`` backed by the grow-only elastic DeepEP transport."""
    if model is None or not hasattr(model, "modules"):
        return []
    layers: list[EPMoELayerBase] = []
    for module in model.modules():
        if not isinstance(module, EPMoELayerBase):
            continue
        dispatcher = getattr(module, "dispatcher", None)
        if dispatcher is None or dispatcher.backend is None or dispatcher.ep_size <= 1:
            continue
        if dispatcher.ep_config.ep_buffer_backend == "legacy":
            continue
        layers.append(module)
    return layers


def _dataset_column_names(dataset: Any) -> set[str] | None:
    cols = getattr(dataset, "column_names", None)
    if isinstance(cols, (list, tuple, set, frozenset)):
        return set(cols)
    if isinstance(dataset, torch.utils.data.IterableDataset):
        return None
    try:
        length = len(dataset)
    except TypeError:
        return None
    if length == 0:
        return set()
    row0 = dataset[0]
    if isinstance(row0, Mapping):
        return set(row0.keys())
    return None


def _column_lengths(dataset: Any, column: str) -> list[int] | None:
    """Per-row list lengths for ``column`` via PyArrow compute (respecting ``_indices``), or map-style fallback."""
    if isinstance(dataset, torch.utils.data.IterableDataset):
        return None
    table = getattr(dataset, "_data", None)
    cols = getattr(dataset, "column_names", None)
    if table is not None and isinstance(cols, (list, tuple, set, frozenset)) and column in cols:
        col = table.column(column)
        col_type = col.type
        if not (
            pa.types.is_list(col_type) or pa.types.is_large_list(col_type) or pa.types.is_fixed_size_list(col_type)
        ):
            return None
        lengths = pc.list_value_length(col)
        indices = getattr(dataset, "_indices", None)
        if indices is not None:
            lengths = pc.take(lengths, indices.column(0))
        if lengths.null_count:
            return None
        return [int(v) for v in lengths.to_pylist()]

    try:
        n_rows = len(dataset)
    except TypeError:
        return None
    if n_rows == 0:
        return []
    try:
        return [len(dataset[i][column]) for i in range(n_rows)]
    except (KeyError, TypeError):
        return None


def _equalized_row_count(local_len: int, *, presharded: bool) -> int:
    """COLLECTIVE when presharded and multi-rank: match ``DataParallelLoaderMixin._equalize_presharded_length``."""
    if not presharded or not has_process_group() or dist.get_world_size() <= 1:
        return local_len
    dev = collective_device()
    count = torch.tensor([local_len], dtype=torch.int64, device=dev)
    dist.all_reduce(count, op=dist.ReduceOp.MIN)
    return int(count.item())


def _smpo_forward_mode(trainer: Any, parallelism_config: ParallelismConfig, *, is_train: bool) -> str:
    """Resolve the active SMPO dispatch layout from the trainer's installed fast-path plan and config."""
    args = trainer.args
    is_cp = parallelism_config.is_cp_mode
    is_pp = parallelism_config.is_pp_mode
    fast_installed = bool(getattr(trainer, "_halo_smpo_fast_path_installed", False))
    dp_balance = is_train and fast_installed and env_flag("HALO_SMPO_DP_BALANCE")

    if fast_installed and not is_cp and not is_pp:
        cache = getattr(trainer, "_halo_smpo_fast_plan_cache", None)
        plan = None
        if isinstance(cache, dict) and getattr(trainer, "model", None) is not None:
            plan = cache.get(id(_unwrap_base_model(trainer, trainer.model)))
        if plan is not None and getattr(plan, "projected", None) is not None:
            if getattr(plan, "use_prompt_once", False):
                if dp_balance and getattr(smpo_balance, "packed_bins", None) is not None:
                    return "prompt_once_dp_balance"
                return "prompt_once"
            if getattr(plan, "use_padding_free", False):
                if dp_balance and getattr(smpo_balance, "packed_bins", None) is not None:
                    return "padding_free_dp_balance"
                return "padding_free"
            if getattr(plan, "use_gemma4_two_group", False):
                return "padding_free"
            if dp_balance and getattr(smpo_balance, "rectangular_bins", None) is not None:
                return "dp_balance_rect"
            return "trimmed_padded"

    if bool(getattr(args, "padding_free", False)):
        return "padding_free"
    return "stock_padded"


def _step_count(
    n_rows: int,
    batch_size: int,
    *,
    dp_size: int,
    presharded: bool,
    planned_microbatches: int | None,
    drop_last: bool,
) -> int:
    stride = batch_size if presharded else dp_size * batch_size
    if n_rows <= 0 or stride <= 0:
        return 0
    full_steps = n_rows // stride
    has_tail = (not drop_last) and (n_rows % stride != 0)
    epoch_steps = full_steps + (1 if has_tail else 0)
    if planned_microbatches is not None:
        return min(planned_microbatches, epoch_steps)
    return epoch_steps


def _step_row_indices(
    step: int,
    batch_size: int,
    n_rows: int,
    *,
    dp_size: int,
    dp_rank: int,
    presharded: bool,
    even_batches: bool,
) -> list[int]:
    """Row indices rank ``dp_rank`` draws on sequential microbatch ``step`` (matching ``BatchSamplerShard``)."""
    base = step * batch_size if presharded else step * dp_size * batch_size + dp_rank * batch_size
    end = base + batch_size
    if end <= n_rows:
        return list(range(base, end))
    if even_batches:
        return [idx % n_rows for idx in range(base, end)]
    if base >= n_rows:
        return []
    return list(range(base, n_rows))


def _bound_smpo_dp_balance_rect(
    p_lens: list[int],
    c_lens: list[int],
    r_lens: list[int],
    *,
    batch_size: int,
    n_steps: int,
    sequential: bool,
    presharded: bool,
    even_batches: bool,
) -> int:
    """Exact max tokens/rank for ``rectangular_bins`` when sequential; conservative capped bound otherwise."""
    n_rows = len(p_lens)
    if n_rows == 0:
        return 0
    rect_bins = getattr(smpo_balance, "rectangular_bins", None)
    world_size = dist.get_world_size() if has_process_group() else 1
    world_rank = dist.get_rank() if has_process_group() else 0

    if not sequential or rect_bins is None or n_steps <= 0 or n_steps > _MAX_EXACT_BALANCE_STEPS:
        max_doc = max(max(p + c, p + r, 1) for p, c, r in zip(p_lens, c_lens, r_lens, strict=True))
        return 2 * min(batch_size, n_rows) * max_doc

    best = 0
    if presharded and world_size > 1:
        local_rows = []
        for step in range(n_steps):
            indices = _step_row_indices(
                step, batch_size, n_rows, dp_size=1, dp_rank=0, presharded=True, even_batches=even_batches
            )
            step_pairs = [[max(p_lens[i] + c_lens[i], 1), max(p_lens[i] + r_lens[i], 1)] for i in indices]
            while len(step_pairs) < batch_size:
                step_pairs.append([0, 0])
            local_rows.append(step_pairs)
        dev = collective_device()
        local_t = torch.tensor(local_rows, dtype=torch.int32, device=dev)
        gathered = local_t.new_empty((world_size * n_steps, batch_size, 2))
        dist.all_gather_into_tensor(gathered, local_t.contiguous())
        all_steps = gathered.view(world_size, n_steps, batch_size, 2).cpu().tolist()
        for step in range(n_steps):
            doc_lens = [
                all_steps[r][step][i][side]
                for i in range(batch_size)
                for r in range(world_size)
                if all_steps[r][step][i][0] > 0
                for side in range(2)
            ]
            if len(doc_lens) < world_size:
                if doc_lens:
                    best = max(best, 2 * batch_size * max(doc_lens))
                continue
            bins = rect_bins(doc_lens, world_size)
            mine = bins[world_rank]
            best = max(best, len(mine) * max(doc_lens[idx] for idx in mine))
        return best

    for step in range(n_steps):
        rank_slices = [
            _step_row_indices(
                step, batch_size, n_rows, dp_size=world_size, dp_rank=r, presharded=False, even_batches=even_batches
            )
            for r in range(world_size)
        ]
        max_b = max((len(s) for s in rank_slices), default=0)
        doc_lens = [
            max(p_lens[idx] + (c_lens[idx] if side == 0 else r_lens[idx]), 1)
            for i in range(max_b)
            for r in range(world_size)
            if i < len(rank_slices[r])
            for idx in (rank_slices[r][i],)
            for side in range(2)
        ]
        if len(doc_lens) < world_size:
            if doc_lens:
                best = max(best, 2 * len(rank_slices[world_rank]) * max(doc_lens))
            continue
        bins = rect_bins(doc_lens, world_size)
        mine = bins[world_rank]
        best = max(best, len(mine) * max(doc_lens[idx] for idx in mine))
    return best


def _bound_smpo_dp_balance_packed(
    p_lens: list[int],
    c_lens: list[int],
    r_lens: list[int],
    *,
    batch_size: int,
    n_steps: int,
    sequential: bool,
    presharded: bool,
    even_batches: bool,
    prompt_once: bool,
) -> int:
    """Exact max tokens/rank for ``packed_bins`` when sequential; top-``B`` sum fallback otherwise."""
    n_rows = len(p_lens)
    if n_rows == 0:
        return 0
    packed_bins = getattr(smpo_balance, "packed_bins", None)
    world_size = dist.get_world_size() if has_process_group() else 1
    world_rank = dist.get_rank() if has_process_group() else 0

    if not sequential or packed_bins is None or n_steps <= 0 or n_steps > _MAX_EXACT_BALANCE_STEPS or presharded:
        per_pair = [
            (p + c + r) if prompt_once else (2 * p + c + r) for p, c, r in zip(p_lens, c_lens, r_lens, strict=True)
        ]
        per_pair.sort(reverse=True)
        return sum(per_pair[:batch_size])

    best = 0
    rows_per_rank = 2 * batch_size
    for step in range(n_steps):
        rank_slices = [
            _step_row_indices(
                step, batch_size, n_rows, dp_size=world_size, dp_rank=r, presharded=False, even_batches=even_batches
            )
            for r in range(world_size)
        ]
        if any(len(s) != batch_size for s in rank_slices):
            mine_slice = rank_slices[world_rank]
            step_toks = sum(
                (p_lens[i] + c_lens[i] + r_lens[i]) if prompt_once else (2 * p_lens[i] + c_lens[i] + r_lens[i])
                for i in mine_slice
            )
            best = max(best, step_toks)
            continue
        lengths: list[int] = []
        sizes: list[int] = []
        prompts: list[int] = []
        for s in rank_slices:
            for i in s:
                lengths.append(max(p_lens[i] + c_lens[i], 1))
                sizes.append(max(c_lens[i] - (1 if p_lens[i] == 0 else 0), 1))
                prompts.append(p_lens[i])
            for i in s:
                lengths.append(max(p_lens[i] + r_lens[i], 1))
                sizes.append(max(r_lens[i] - (1 if p_lens[i] == 0 else 0), 1))
                prompts.append(p_lens[i])
        workers = packed_bins(lengths, sizes, world_size, pairs=prompt_once)
        mine = workers[world_rank]
        if prompt_once:
            tokens = sum(lengths[d] for d in mine) - sum(prompts[d] for d in mine if (d % rows_per_rank) < batch_size)
        else:
            tokens = sum(lengths[d] for d in mine)
        best = max(best, tokens)
    return best


def _bound_preference_split(
    dataset: Any,
    trainer: Any,
    parallelism_config: ParallelismConfig,
    *,
    batch_size: int,
    is_train: bool,
    sequential: bool,
    planned_microbatches: int | None,
    presharded: bool,
    dp_size: int,
    dp_rank: int,
    drop_last: bool,
    even_batches: bool,
) -> int | None:
    p_lens = _column_lengths(dataset, "prompt_input_ids")
    c_lens = _column_lengths(dataset, "chosen_input_ids")
    r_lens = _column_lengths(dataset, "rejected_input_ids")
    if p_lens is None or c_lens is None or r_lens is None:
        return None
    n_rows = _equalized_row_count(len(p_lens), presharded=presharded)
    if n_rows == 0:
        return 0
    if n_rows < len(p_lens):
        p_lens, c_lens, r_lens = p_lens[:n_rows], c_lens[:n_rows], r_lens[:n_rows]

    mode = _smpo_forward_mode(trainer, parallelism_config, is_train=is_train)
    cp_size = parallelism_config.cp_size
    n_steps = _step_count(
        n_rows,
        batch_size,
        dp_size=dp_size,
        presharded=presharded,
        planned_microbatches=planned_microbatches,
        drop_last=drop_last,
    )

    if mode == "dp_balance_rect":
        return _bound_smpo_dp_balance_rect(
            p_lens,
            c_lens,
            r_lens,
            batch_size=batch_size,
            n_steps=n_steps,
            sequential=sequential,
            presharded=presharded,
            even_batches=even_batches,
        )
    if mode in ("padding_free_dp_balance", "prompt_once_dp_balance"):
        return _bound_smpo_dp_balance_packed(
            p_lens,
            c_lens,
            r_lens,
            batch_size=batch_size,
            n_steps=n_steps,
            sequential=sequential,
            presharded=presharded,
            even_batches=even_batches,
            prompt_once=(mode == "prompt_once_dp_balance"),
        )
    if mode in ("padding_free", "prompt_once"):
        per_pair = [
            (p + c + r) if mode == "prompt_once" else (2 * p + c + r)
            for p, c, r in zip(p_lens, c_lens, r_lens, strict=True)
        ]
        if sequential and n_steps > 0:
            best = 0
            for step in range(n_steps):
                indices = _step_row_indices(
                    step,
                    batch_size,
                    n_rows,
                    dp_size=dp_size,
                    dp_rank=dp_rank,
                    presharded=presharded,
                    even_batches=even_batches,
                )
                best = max(best, sum(per_pair[i] for i in indices))
            return best
        per_pair.sort(reverse=True)
        return sum(per_pair[:batch_size])

    if mode == "trimmed_padded":
        per_pair_width = [max(p + max(c, r), 1) for p, c, r in zip(p_lens, c_lens, r_lens, strict=True)]
        if sequential and n_steps > 0:
            best = 0
            for step in range(n_steps):
                indices = _step_row_indices(
                    step,
                    batch_size,
                    n_rows,
                    dp_size=dp_size,
                    dp_rank=dp_rank,
                    presharded=presharded,
                    even_batches=even_batches,
                )
                if indices:
                    best = max(best, 2 * len(indices) * max(per_pair_width[i] for i in indices))
            return best
        return 2 * min(batch_size, n_rows) * max(per_pair_width)

    # Stock untrimmed SMPO: 2*B rows padded to (max_prompt + max_completion), rounded up to cp_size.
    comp_lens = [max(c, r) for c, r in zip(c_lens, r_lens, strict=True)]
    if sequential and n_steps > 0:
        best = 0
        for step in range(n_steps):
            indices = _step_row_indices(
                step,
                batch_size,
                n_rows,
                dp_size=dp_size,
                dp_rank=dp_rank,
                presharded=presharded,
                even_batches=even_batches,
            )
            if indices:
                width = max(p_lens[i] for i in indices) + max(comp_lens[i] for i in indices)
                best = max(best, 2 * len(indices) * _ceil_div(width, cp_size))
        return best
    return 2 * min(batch_size, n_rows) * _ceil_div(max(p_lens) + max(comp_lens), cp_size)


def _bound_input_ids_split(
    dataset: Any,
    trainer: Any,
    parallelism_config: ParallelismConfig,
    *,
    batch_size: int,
    sequential: bool,
    planned_microbatches: int | None,
    presharded: bool,
    dp_size: int,
    dp_rank: int,
    drop_last: bool,
    even_batches: bool,
) -> int | None:
    lens = _column_lengths(dataset, "input_ids")
    if lens is None:
        return None
    n_rows = _equalized_row_count(len(lens), presharded=presharded)
    if n_rows == 0:
        return 0
    if n_rows < len(lens):
        lens = lens[:n_rows]

    cp_size = parallelism_config.cp_size
    collator = getattr(trainer, "data_collator", None)
    padding_free = bool(getattr(trainer.args, "padding_free", False)) or (
        type(collator).__name__ == "PaddingFreeDataCollator"
    )
    n_steps = _step_count(
        n_rows,
        batch_size,
        dp_size=dp_size,
        presharded=presharded,
        planned_microbatches=planned_microbatches,
        drop_last=drop_last,
    )

    if padding_free:
        if sequential and n_steps > 0:
            best = 0
            for step in range(n_steps):
                indices = _step_row_indices(
                    step,
                    batch_size,
                    n_rows,
                    dp_size=dp_size,
                    dp_rank=dp_rank,
                    presharded=presharded,
                    even_batches=even_batches,
                )
                best = max(best, _ceil_div(sum(lens[i] for i in indices), cp_size))
            return best
        sorted_lens = sorted(lens, reverse=True)
        return _ceil_div(sum(sorted_lens[:batch_size]), cp_size)

    pad_mult = int(getattr(collator, "pad_to_multiple_of", None) or 1)
    eff_mult = math.lcm(pad_mult, cp_size) if cp_size > 1 else pad_mult
    if sequential and n_steps > 0:
        best = 0
        for step in range(n_steps):
            indices = _step_row_indices(
                step,
                batch_size,
                n_rows,
                dp_size=dp_size,
                dp_rank=dp_rank,
                presharded=presharded,
                even_batches=even_batches,
            )
            if indices:
                padded = _ceil_div(max(lens[i] for i in indices), eff_mult) * eff_mult
                best = max(best, len(indices) * (padded // cp_size))
        return best
    padded = _ceil_div(max(lens), eff_mult) * eff_mult
    return min(batch_size, n_rows) * (padded // cp_size)


def _bound_split(
    dataset: Any,
    trainer: Any,
    parallelism_config: ParallelismConfig,
    *,
    batch_size: int,
    is_train: bool,
    resume_from_checkpoint: str | None,
) -> int | None:
    """Local rank's upper bound on tokens/rank dispatched from ``dataset``, or ``None`` if unbounded."""
    if dataset is None or batch_size <= 0 or getattr(trainer, "is_vlm", False):
        return None
    if isinstance(dataset, Mapping):
        bounds = [
            _bound_split(
                split,
                trainer,
                parallelism_config,
                batch_size=batch_size,
                is_train=is_train,
                resume_from_checkpoint=resume_from_checkpoint,
            )
            for split in dataset.values()
        ]
        if not bounds or any(b is None for b in bounds):
            return None
        return max(bounds)

    cols = _dataset_column_names(dataset)
    if cols is None or (cols & _MEDIA_COLUMNS):
        return None

    args = trainer.args
    accelerator = getattr(trainer, "accelerator", None)
    split_batches = bool(getattr(accelerator, "split_batches", False))
    even_batches = bool(getattr(accelerator, "even_batches", True))
    drop_last = bool(getattr(args, "dataloader_drop_last", False)) or (is_train and parallelism_config.is_pp_mode)
    presharded = bool(getattr(trainer, "_dataset_presharded", False))
    dp_size = parallelism_config.data_parallel_size
    dp_rank = parallelism_config.get_data_parallel_rank()

    if is_train:
        sampling = _enum_str(getattr(args, "train_sampling_strategy", "random"), "random")
        group_by_len = bool(getattr(args, "group_by_length", False))
        sequential = (
            sampling == "sequential" and resume_from_checkpoint is None and not group_by_len and not split_batches
        )
        grad_accum = max(1, int(getattr(args, "gradient_accumulation_steps", 1)))
        max_steps = int(getattr(args, "max_steps", -1) or -1)
        planned = max_steps * grad_accum if max_steps > 0 and resume_from_checkpoint is None else None
    else:
        sequential = not split_batches
        planned = None

    if all(col in cols for col in _PREFERENCE_COLUMNS):
        return _bound_preference_split(
            dataset,
            trainer,
            parallelism_config,
            batch_size=batch_size,
            is_train=is_train,
            sequential=sequential,
            planned_microbatches=planned,
            presharded=presharded,
            dp_size=dp_size,
            dp_rank=dp_rank,
            drop_last=drop_last,
            even_batches=even_batches,
        )
    if "input_ids" in cols:
        return _bound_input_ids_split(
            dataset,
            trainer,
            parallelism_config,
            batch_size=batch_size,
            sequential=sequential,
            planned_microbatches=planned,
            presharded=presharded,
            dp_size=dp_size,
            dp_rank=dp_rank,
            drop_last=drop_last,
            even_batches=even_batches,
        )
    return None


def _reduce_group_bound(dispatch_group: Any, local_bound: int | None) -> int | None:
    """COLLECTIVE over ``dispatch_group``: agree on validity and take the group's max tokens/rank in one reduction."""
    if not has_process_group() or dist.get_world_size(group=dispatch_group) <= 1:
        return local_bound if local_bound is not None and local_bound > 0 else None
    dev = collective_device()
    invalid = 0 if local_bound is not None else 1
    payload = torch.tensor([invalid, local_bound or 0], dtype=torch.int64, device=dev)
    dist.all_reduce(payload, op=dist.ReduceOp.MAX, group=dispatch_group)
    if int(payload[0].item()) != 0:
        return None
    reduced = int(payload[1].item())
    return reduced if reduced > 0 else None


def compute_ep_arena_bound_tokens(
    trainer: Any,
    parallelism_config: ParallelismConfig,
    *,
    resume_from_checkpoint: str | None = None,
) -> int | None:
    """Compute this rank's unaligned token-per-rank upper bound across the run's active splits, or ``None``."""
    args = getattr(trainer, "args", None)
    if args is None:
        return None
    train_bound = _bound_split(
        getattr(trainer, "train_dataset", None),
        trainer,
        parallelism_config,
        batch_size=int(getattr(args, "per_device_train_batch_size", 0)),
        is_train=True,
        resume_from_checkpoint=resume_from_checkpoint,
    )
    if train_bound is None:
        return None

    eval_dataset = getattr(trainer, "eval_dataset", None)
    eval_strategy = _enum_str(getattr(args, "eval_strategy", "no"), "no")
    if eval_dataset is not None and eval_strategy != "no":
        eval_bound = _bound_split(
            eval_dataset,
            trainer,
            parallelism_config,
            batch_size=int(getattr(args, "per_device_eval_batch_size", 0)),
            is_train=False,
            resume_from_checkpoint=None,
        )
        if eval_bound is not None:
            train_bound = max(train_bound, eval_bound)
    return train_bound


def _wrap_backend_first_build(backend: Any, bound_capacity: int) -> None:
    """Size ``backend``'s first elastic arena build to ``bound_capacity`` and unwrap itself immediately after."""
    orig_ensure = backend.ensure
    if getattr(orig_ensure, _BOUND_MARKER_ATTR, False):
        return

    @functools.wraps(orig_ensure)
    def bounded_ensure(num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        if backend.buffer is not None:
            backend.ensure = orig_ensure
            orig_ensure(num_tokens, num_topk, deterministic=deterministic)
            return

        orig_arena_capacity = deepep_backends.arena_capacity

        def _bounded_arena_capacity(needed: int, *, spans_domains: bool) -> int:
            if needed <= bound_capacity:
                return bound_capacity
            return orig_arena_capacity(needed, spans_domains=spans_domains)

        deepep_backends.arena_capacity = _bounded_arena_capacity
        try:
            orig_ensure(num_tokens, num_topk, deterministic=deterministic)
        finally:
            deepep_backends.arena_capacity = orig_arena_capacity
        if backend.buffer is not None:
            backend.ensure = orig_ensure

    setattr(bounded_ensure, _BOUND_MARKER_ATTR, True)
    backend.ensure = bounded_ensure


def install_ep_arena_bound(
    trainer: Any,
    parallelism_config: ParallelismConfig,
    *,
    resume_from_checkpoint: str | None = None,
    force: bool = False,
) -> int | None:
    """COLLECTIVE over each EP dispatch group when enabled. Size the first elastic DeepEP arena build to the run's
    aligned input bound (clamped to any cross-domain Gin ceiling) and return the bound capacity, or ``None``."""
    if not force and not ep_arena_bound_enabled():
        return None
    layers = _iter_elastic_ep_layers(getattr(trainer, "model", None))
    if not layers:
        return None

    local_bound = compute_ep_arena_bound_tokens(
        trainer, parallelism_config, resume_from_checkpoint=resume_from_checkpoint
    )

    groups: dict[int, tuple[Any, bool, list[EPMoELayerBase]]] = {}
    for layer in layers:
        d = layer.dispatcher
        gid = id(d.dispatch_group)
        if gid not in groups:
            groups[gid] = (d.dispatch_group, bool(d.spans_domains), [])
        groups[gid][2].append(layer)

    installed_capacity: int | None = None
    for dispatch_group, spans_domains, group_layers in groups.values():
        group_tokens = _reduce_group_bound(dispatch_group, local_bound)
        if group_tokens is None:
            continue
        bound_capacity = ep_dispatch_capacity(group_tokens)
        ceiling = aligned_dispatch_ceiling(spans_domains=spans_domains)
        if ceiling is not None:
            bound_capacity = min(bound_capacity, ceiling)
        if bound_capacity <= 0:
            continue
        for layer in group_layers:
            if layer.dispatcher.backend.buffer is None:
                _wrap_backend_first_build(layer.dispatcher.backend, bound_capacity)
        installed_capacity = bound_capacity if installed_capacity is None else max(installed_capacity, bound_capacity)

    if installed_capacity is not None and is_global_main_process():
        logger.info(
            f"{EP_ARENA_BOUND_ENV}=1 active: sizing initial DeepEP elastic arena to "
            f"num_max_tokens_per_rank={installed_capacity} from loaded run inputs."
        )
    return installed_capacity
