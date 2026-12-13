"""Opt-in trainer host-loop fast path behind ``HALO_TRAINER_HOST_FAST``: static trainable-parameter cache,
deferred multi-tensor clipping, consolidated single-sync logging with zero-kernel SFT metrics and device-side
NaN/Inf filtering, and pinned async H2D prefetching on a dedicated copy stream."""

from __future__ import annotations

import collections
import functools
import logging
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate.data_loader import DataLoaderShard
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.tensor import DTensor
from transformers import Trainer
from trl.trainer.utils import entropy_from_logits

from halo.callbacks.efficiency import EfficiencyCallback
from halo.diagnostics.phase_timers import BoundaryMark, mark_boundary
from halo.distributed.fsdp import complete_fsdp2_post_backward, fsdp2_param_groups, reject_unfinished_fsdp2_backward
from halo.env import trainer_host_fast_features
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.adaptive_causal import HALO_ALL_ATTENDED_KEY
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.exact_chunked_head_loss import SHIFT_VALID_COUNT_ATTR
from halo.models.families.qwen3 import MONOTONIC_POSITIONS_ATTR, UNPADDED_MASK_ATTR
from halo.models.moe.balancing import expert_load_token_weights
from halo.optimizers.adamw_bf16_multi_tensor import install_deferred_clip_grad_norm
from halo.runtime.collectives import collective_device
from halo.runtime.dtensor import materialize_dtensor
from halo.runtime.ranks import get_global_world_size, is_global_main_process, is_multi_rank_run
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from halo.trainers.sft import DistributedSFTTrainer

logger = logging.getLogger(__name__)

# Fixed float64 slots for the consolidated single-sync logging buffer:
#   [0..8] reduced with world SUM; [9..11] rank-local tail copied in the same D2H transfer.
_SLOT_TR_LOSS = 0
_SLOT_INPUT_TOKENS = 1
_SLOT_OUTPUT_TOKENS = 2
_SLOT_FLOS = 3
_SLOT_DATA_WAIT = 4
_SLOT_WM_MISMATCH = 5
_SLOT_WM_ATTENDED = 6
_SLOT_WM_ACC_NUM = 7
_SLOT_WM_ACC_DEN = 8
_NUM_REDUCED_SLOTS = 9
_SLOT_GRAD_NORM = 9
_SLOT_ATTN_FLOPS = 10
_SLOT_ATTN_DOCS = 11
_NUM_TOTAL_SLOTS = 12

# Expected SFT train WorldMetrics schemas for fast packing into the single logging all-reduce.
_FAST_WM_SCHEMA = (("attended_tokens", "sum"), ("mean_token_accuracy", "fraction"))
_FAST_WM_DEFERRED_ACC_SCHEMA = (("attended_tokens", "sum"),)
_FSDP_IDLE_STATE = TrainingState.IDLE
# Exact int->float32 representability limit for single-GPU _get_num_items_in_batch scalar ring.
_F32_EXACT_INT_LIMIT = 1 << 24


class _DeferredPendingStep(NamedTuple):
    """Matches ``EfficiencyCallback._record_step``'s pending-step record without private cross-module imports."""

    start: BoundaryMark
    end: BoundaryMark
    rank_tokens: int
    cluster_tokens: int
    measured_attention_flops: float | None
    data_wait: float


@dataclass(slots=True)
class _BatchMeta:
    """Host-side scalar counts computed once on CPU before async H2D transfer."""

    shift_valid_count: int | None
    full_valid_count: int | None
    attended_count: int | None
    all_attended: bool
    monotonic_positions: bool
    from_shift_labels: bool
    batch_size: int
    seq_len: int


def _is_monotonic_positions_cpu(
    pos: Any, batch_size: int, seq_len: int, arange_cache: dict[int, np.ndarray] | None
) -> bool:
    if pos is None:
        return True
    if not isinstance(pos, torch.Tensor) or pos.is_cuda or pos.ndim != 2:
        return False
    if int(pos.shape[0]) != batch_size or int(pos.shape[1]) != seq_len:
        return False
    if pos.dtype not in (torch.int64, torch.int32):
        return False
    if arange_cache is not None:
        ref = arange_cache.get(seq_len)
        if ref is None:
            if len(arange_cache) >= 8:
                arange_cache.clear()
            ref = np.arange(seq_len, dtype=np.int64)
            arange_cache[seq_len] = ref
    else:
        ref = np.arange(seq_len, dtype=np.int64)
    pos_np = pos.numpy()
    if batch_size == 1:
        return bool(np.array_equal(pos_np[0], ref))
    return bool((pos_np == ref).all())


def _compute_cpu_batch_meta(
    batch: Any,
    *,
    loss_shifts_labels: bool,
    arange_cache: dict[int, np.ndarray] | None = None,
) -> _BatchMeta | None:
    """Compute exact label, mask, and position metadata on CPU tensors before H2D copy (zero GPU kernels)."""
    if not isinstance(batch, Mapping):
        return None
    input_ids = batch.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or input_ids.is_cuda or input_ids.ndim < 2:
        return None
    batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])

    all_attended = bool(batch.get(HALO_ALL_ATTENDED_KEY, False))
    mask = batch.get("attention_mask")
    if all_attended:
        attended_count: int | None = int(input_ids.numel())
    elif isinstance(mask, torch.Tensor) and not mask.is_cuda and mask.shape == input_ids.shape:
        mask_np = mask.numpy()
        attended_count = int(mask_np.sum())
        all_attended = bool(mask_np.all())
    elif mask is None:
        attended_count = int(input_ids.numel())
        all_attended = True
    else:
        attended_count = None

    pos = batch.get("position_ids")
    monotonic_positions = True if pos is None else _is_monotonic_positions_cpu(pos, batch_size, seq_len, arange_cache)

    shift_valid: int | None = None
    full_valid: int | None = None
    from_shift_labels = False
    shift_labels = batch.get("shift_labels")
    labels = batch.get("labels")
    if isinstance(shift_labels, torch.Tensor) and not shift_labels.is_cuda:
        from_shift_labels = True
        shift_valid = int(np.count_nonzero(shift_labels.numpy() != LABEL_IGNORE_INDEX))
        if isinstance(labels, torch.Tensor) and not labels.is_cuda and labels.shape == input_ids.shape:
            full_valid = int(np.count_nonzero(labels.numpy() != LABEL_IGNORE_INDEX))
    elif isinstance(labels, torch.Tensor) and not labels.is_cuda and labels.shape == input_ids.shape:
        lbl_np = labels.numpy()
        if loss_shifts_labels:
            tail = int(np.count_nonzero(lbl_np[..., 1:] != LABEL_IGNORE_INDEX))
            head = int(np.count_nonzero(lbl_np[..., :1] != LABEL_IGNORE_INDEX))
            shift_valid = tail
            full_valid = tail + head
        else:
            full_valid = int(np.count_nonzero(lbl_np != LABEL_IGNORE_INDEX))
            shift_valid = full_valid

    return _BatchMeta(
        shift_valid_count=shift_valid,
        full_valid_count=full_valid,
        attended_count=attended_count,
        all_attended=all_attended,
        monotonic_positions=monotonic_positions,
        from_shift_labels=from_shift_labels,
        batch_size=batch_size,
        seq_len=seq_len,
    )


def _async_to_device(data: Any, device: torch.device, cuda_tensors: list[torch.Tensor]) -> Any:
    """Move nested CPU tensors onto ``device`` asynchronously, pinning pageable tensors first when needed."""
    if isinstance(data, torch.Tensor):
        if data.device == device:
            return data
        if data.device.type == "cpu":
            src = data if data.is_pinned() else data.pin_memory()
            dst = src.to(device=device, non_blocking=True)
        else:
            dst = data.to(device=device, non_blocking=True)
        if dst.is_cuda:
            cuda_tensors.append(dst)
        return dst
    if isinstance(data, Mapping):
        return type(data)({k: _async_to_device(v, device, cuda_tensors) for k, v in data.items()})
    if isinstance(data, tuple):
        if hasattr(data, "_fields"):
            return type(data)(*(_async_to_device(v, device, cuda_tensors) for v in data))
        return tuple(_async_to_device(v, device, cuda_tensors) for v in data)
    if isinstance(data, list):
        return [_async_to_device(v, device, cuda_tensors) for v in data]
    return data


def _stamp_gpu_batch_meta(gpu_batch: Any, meta: _BatchMeta, *, loss_shifts_labels: bool) -> None:
    """Attach host-computed unpadded, monotonic-position, and supervised-count stamps onto moved tensors (zero sync)."""
    if not isinstance(gpu_batch, Mapping):
        return
    if meta.attended_count is not None:
        mask = gpu_batch.get("attention_mask")
        if isinstance(mask, torch.Tensor):
            setattr(mask, UNPADDED_MASK_ATTR, meta.all_attended)
    pos = gpu_batch.get("position_ids")
    if isinstance(pos, torch.Tensor):
        setattr(pos, MONOTONIC_POSITIONS_ATTR, meta.monotonic_positions)
    if meta.shift_valid_count is not None:
        shift_labels = gpu_batch.get("shift_labels")
        if isinstance(shift_labels, torch.Tensor):
            setattr(shift_labels, SHIFT_VALID_COUNT_ATTR, meta.shift_valid_count)
        elif loss_shifts_labels:
            labels = gpu_batch.get("labels")
            if isinstance(labels, torch.Tensor):
                setattr(labels, SHIFT_VALID_COUNT_ATTR, meta.shift_valid_count)


class _AsyncH2DPrefetchIterator:
    """Single-step lookahead pinned async H2D prefetcher on a dedicated CUDA copy stream."""

    def __init__(
        self,
        raw_iter: Iterator[Any],
        device: torch.device,
        copy_stream: torch.cuda.Stream,
        meta_store: dict[int, _BatchMeta],
        arange_cache: dict[int, np.ndarray],
        *,
        loss_shifts_labels: bool,
        restore_fn,
    ) -> None:
        self._raw_iter = raw_iter
        self._device = device
        self._copy_stream = copy_stream
        self._meta_store = meta_store
        self._arange_cache = arange_cache
        self._loss_shifts_labels = loss_shifts_labels
        self._restore_fn = restore_fn
        self._queue: collections.deque[tuple[Any, list[torch.Tensor], torch.cuda.Event, _BatchMeta | None]] = (
            collections.deque()
        )
        self._exhausted = False
        self._closed = False

    def __iter__(self) -> _AsyncH2DPrefetchIterator:
        return self

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.clear()
            self._restore_fn()

    def prefetch_next(self, count: int = 1) -> None:
        """Pull up to ``count`` CPU batches ahead and enqueue async H2D copies on ``copy_stream``."""
        while not self._exhausted and len(self._queue) < count:
            try:
                cpu_batch = next(self._raw_iter)
            except StopIteration:
                self._exhausted = True
                self._restore_fn()
                return
            meta = _compute_cpu_batch_meta(
                cpu_batch, loss_shifts_labels=self._loss_shifts_labels, arange_cache=self._arange_cache
            )
            cuda_tensors: list[torch.Tensor] = []
            event = torch.cuda.Event()
            with torch.cuda.stream(self._copy_stream):
                gpu_batch = _async_to_device(cpu_batch, self._device, cuda_tensors)
                event.record(self._copy_stream)
            self._queue.append((gpu_batch, cuda_tensors, event, meta))

    def __next__(self) -> Any:
        if not self._queue:
            self.prefetch_next(1)
        if not self._queue:
            self.close()
            raise StopIteration
        gpu_batch, cuda_tensors, event, meta = self._queue.popleft()
        compute_stream = torch.cuda.current_stream(self._device)
        compute_stream.wait_event(event)
        for tensor in cuda_tensors:
            tensor.record_stream(compute_stream)
        if meta is not None:
            _stamp_gpu_batch_meta(gpu_batch, meta, loss_shifts_labels=self._loss_shifts_labels)
            self._meta_store[id(gpu_batch)] = meta
        return gpu_batch


class _AsyncH2DDataLoader:
    """Proxy over ``DataLoader`` / ``DataLoaderShard`` that yields pinned async-H2D batches via a copy stream."""

    def __init__(self, dataloader: Any, host_state: _TrainerHostState) -> None:
        self._dl = dataloader
        self._host_state = host_state
        self._device = host_state.device

    def __len__(self) -> int:
        return len(self._dl)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dl, name)

    def __iter__(self) -> Iterator[Any]:
        state = self._host_state
        if self._device.type != "cuda" or not torch.cuda.is_available() or state.copy_stream is None:
            return iter(self._dl)

        dl = self._dl
        is_shard = isinstance(dl, DataLoaderShard)
        saved_device = dl.device if is_shard else None
        if is_shard:
            dl._non_blocking = True
            dl.device = None

        restored = False

        def _restore() -> None:
            nonlocal restored
            if not restored:
                restored = True
                if is_shard:
                    dl.device = saved_device

        try:
            raw_iter = iter(dl)
        except Exception:
            _restore()
            raise

        prefetch_iter = _AsyncH2DPrefetchIterator(
            raw_iter,
            self._device,
            state.copy_stream,
            state.batch_meta,
            state.arange_cache,
            loss_shifts_labels=bool(getattr(state.trainer, "_loss_shifts_labels", True)),
            restore_fn=_restore,
        )
        state.active_prefetcher = prefetch_iter
        return prefetch_iter


class _StaticParamCache:
    """Validated static trainable-parameter tuple and cached model train/zero_grad state."""

    def __init__(self) -> None:
        self.model_ref: nn.Module | None = None
        self.trainable_params: tuple[nn.Parameter, ...] | None = None
        self.named_model_ref: nn.Module | None = None
        self.trainable_named: tuple[tuple[str, nn.Parameter], ...] | None = None
        self.opt_id: int | None = None
        self.opt_group_lens: tuple[int, ...] = ()
        self.zero_grad_verified: bool = False
        self.train_mode_clean: bool = False

    def invalidate(self) -> None:
        self.model_ref = None
        self.trainable_params = None
        self.named_model_ref = None
        self.trainable_named = None
        self.opt_id = None
        self.opt_group_lens = ()
        self.zero_grad_verified = False
        self.train_mode_clean = False

    def _opt_key(self, trainer: Any) -> tuple[int | None, tuple[int, ...]]:
        opt = getattr(trainer, "optimizer", None)
        opt = getattr(opt, "optimizer", opt)
        if opt is None:
            return None, ()
        return id(opt), tuple(len(g["params"]) for g in opt.param_groups)

    def resolve_trainable(self, trainer: Any, model: nn.Module) -> tuple[nn.Parameter, ...]:
        cur_opt_id, cur_lens = self._opt_key(trainer)
        if (
            self.model_ref is model
            and self.trainable_params is not None
            and cur_opt_id == self.opt_id
            and cur_lens == self.opt_group_lens
            and all(p.requires_grad for p in self.trainable_params)
        ):
            return self.trainable_params

        params = tuple(p for p in model.parameters() if p.requires_grad)
        self.model_ref = model
        self.trainable_params = params
        self.opt_id = cur_opt_id
        self.opt_group_lens = cur_lens
        self.zero_grad_verified = False
        return params

    def resolve_trainable_named(self, trainer: Any, model: nn.Module) -> tuple[tuple[str, nn.Parameter], ...]:
        cur_opt_id, cur_lens = self._opt_key(trainer)
        if (
            self.named_model_ref is model
            and self.trainable_named is not None
            and cur_opt_id == self.opt_id
            and cur_lens == self.opt_group_lens
            and all(p.requires_grad for _, p in self.trainable_named)
        ):
            return self.trainable_named

        named = tuple((name, p) for name, p in model.named_parameters() if p.requires_grad)
        self.named_model_ref = model
        self.trainable_named = named
        self.opt_id = cur_opt_id
        self.opt_group_lens = cur_lens
        return named


class _ConsolidatedSyncBuffers:
    """Reusable pre-allocated pinned host + device buffers for single-sync logging and zero-alloc scalar staging."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        use_cuda = device.type == "cuda" and torch.cuda.is_available()
        self.use_cuda = use_cuda
        self.host_out = torch.empty((_NUM_TOTAL_SLOTS,), dtype=torch.float64, pin_memory=use_cuda)
        self.host_in = torch.empty((_NUM_TOTAL_SLOTS,), dtype=torch.float64, pin_memory=use_cuda)
        self.dev_buf = torch.empty((_NUM_TOTAL_SLOTS,), dtype=torch.float64, device=device)
        self.sync_event = torch.cuda.Event() if use_cuda else None
        # 2-slot event-guarded pinned float32 ring for zero-alloc _get_num_items_in_batch H2D.
        self.host_items_f32 = [torch.empty((), dtype=torch.float32, pin_memory=use_cuda) for _ in range(2)]
        self.dev_items_f32 = [torch.empty((), dtype=torch.float32, device=device) for _ in range(2)]
        self.items_events: list[torch.cuda.Event | None] = [torch.cuda.Event() if use_cuda else None for _ in range(2)]
        self.items_recorded = [False, False]
        self.items_slot = 0
        # Fallback int64 staging scalar for divisor != 1 or multi-rank all_reduce.
        self.host_items_i64 = torch.empty((), dtype=torch.int64, pin_memory=use_cuda)
        self.dev_items_i64 = torch.empty((), dtype=torch.int64, device=device)
        # Pre-allocated loss backup buffers for zero-alloc NonFiniteStepGuardMixin.get_batch_samples.
        self.static_zero_loss = torch.zeros((), dtype=torch.float32, device=device)
        self.tr_loss_backup_buf = torch.empty((), dtype=torch.float32, device=device)


class _TrainerHostState:
    """Per-trainer mutable state for ``HALO_TRAINER_HOST_FAST`` hooks."""

    def __init__(self, trainer: Any, features: frozenset[str]) -> None:
        self.trainer = trainer
        self.features = features
        self.device = trainer.args.device
        self.static_cache = _StaticParamCache()
        self.batch_meta: dict[int, _BatchMeta] = {}
        self.arange_cache: dict[int, np.ndarray] = {}
        self.copy_stream = (
            torch.cuda.Stream(device=self.device)
            if "pinned_async_h2d" in features and self.device.type == "cuda" and torch.cuda.is_available()
            else None
        )
        self.active_prefetcher: _AsyncH2DPrefetchIterator | None = None
        self.prefetch_allowed: bool = False
        self.sync_buffers: _ConsolidatedSyncBuffers | None = (
            _ConsolidatedSyncBuffers(self.device)
            if ("one_sync_logging" in features or "pinned_async_h2d" in features)
            else None
        )
        # Per-step state for consolidated single-sync logging and zero-kernel SFT loss metrics.
        self.pending_norm_tensor: torch.Tensor | None = None
        self.deferred_eff_step: tuple[BoundaryMark, bool] | None = None
        self.fast_token_acc_records: list[tuple[torch.Tensor, int]] = []
        self.unmasked_output_tokens_int: int = 0
        self.cpu_attn_flops: float = 0.0
        self.cpu_attn_docs: int = 0
        self.attn_flops_cache: dict[tuple[int, int], float] = {}
        self.log_already_drained: bool = False
        self.wm_already_drained: bool = False
        self.tr_loss_known_zero: bool = False
        self.resumed_skip_prefetch: bool = False
        self.orig_nan_inf_filter: bool = False


def _find_efficiency_callback(trainer: Any) -> EfficiencyCallback | None:
    handler = getattr(trainer, "callback_handler", None)
    if handler is None:
        return None
    for cb in getattr(handler, "callbacks", ()):
        if isinstance(cb, EfficiencyCallback):
            return cb
    return None


def _will_log_this_step(trainer: Any, next_global_step: int) -> bool:
    """Whether ``DefaultFlowCallback.on_step_end`` will mark ``control.should_log = True`` at ``next_global_step``."""
    args = trainer.args
    if args.logging_strategy != "steps":
        return False
    if next_global_step == 1 and getattr(args, "logging_first_step", False):
        return True
    step_interval = getattr(trainer.state, "logging_steps", None) or getattr(args, "logging_steps", 0)
    if not step_interval or step_interval < 1:
        return False
    last_logged = getattr(trainer, "_globalstep_last_logged", 0)
    return (next_global_step - last_logged) >= int(step_interval)


def _flush_fast_token_acc_into_wm(trainer: Any, state: _TrainerHostState) -> None:
    """Materialize deferred ``(token_accuracy, count)`` pairs into ``WorldMetrics`` ahead of any fallback drain."""
    if not state.fast_token_acc_records:
        return
    loss_metrics_map = getattr(trainer, "_loss_metrics", None)
    wm = loss_metrics_map.get("train") if isinstance(loss_metrics_map, dict) else None
    records = state.fast_token_acc_records
    state.fast_token_acc_records = []
    if wm is None:
        return
    for tok_acc, count in records:
        wm.fraction("mean_token_accuracy", tok_acc * count, count)


def _extract_fast_world_metrics(trainer: Any, state: _TrainerHostState) -> tuple[bool, Any, Any, Any, bool]:
    """Read SFT train ``WorldMetrics`` sums without host sync when schema matches.

    Returns ``(ok, attended, acc_num, acc_den, deferred_acc)``. When ``deferred_acc`` is True, ``acc_num`` is unused and
    ``state.fast_token_acc_records`` holds the raw ``(tok_acc_tensor, count)`` pairs to scale on CPU after one D2H copy.
    """
    loss_metrics_map = getattr(trainer, "_loss_metrics", None)
    if not isinstance(loss_metrics_map, dict) or not getattr(trainer, "RECORDS_LOSS_METRICS", False):
        return False, 0.0, 0.0, 0.0, False
    if getattr(trainer, "_pp_runner", None) is not None:
        return False, 0.0, 0.0, 0.0, False
    wm = loss_metrics_map.get("train")
    if wm is None:
        return False, 0.0, 0.0, 0.0, False
    records = getattr(wm, "_records", None)
    if not records:
        return False, 0.0, 0.0, 0.0, False
    schema = tuple(sorted((k, kind) for k, (kind, _) in records.items()))

    def _sum_col(rows: list[tuple[Any, ...]], col: int) -> Any:
        first = rows[0][col]
        acc = first.detach().double() if isinstance(first, torch.Tensor) else float(first)
        for row in rows[1:]:
            val = row[col]
            acc = acc + (val.detach().double() if isinstance(val, torch.Tensor) else float(val))
        return acc

    if schema == _FAST_WM_DEFERRED_ACC_SCHEMA and state.fast_token_acc_records:
        att_rows = records["attended_tokens"][1]
        att_val = att_rows[0][0] if len(att_rows) == 1 else _sum_col(att_rows, 0)
        return True, att_val, 0.0, 0.0, True

    if state.fast_token_acc_records:
        _flush_fast_token_acc_into_wm(trainer, state)
        schema = tuple(sorted((k, kind) for k, (kind, _) in records.items()))

    if schema != _FAST_WM_SCHEMA:
        return False, 0.0, 0.0, 0.0, False
    att_rows = records["attended_tokens"][1]
    acc_rows = records["mean_token_accuracy"][1]
    if len(att_rows) == 1 and len(acc_rows) == 1:
        return True, att_rows[0][0], acc_rows[0][0], acc_rows[0][1], False
    return True, _sum_col(att_rows, 0), _sum_col(acc_rows, 0), _sum_col(acc_rows, 1), False


def _pack_and_sync_logging_scalars(
    trainer: Any,
    state: _TrainerHostState,
    tr_loss: torch.Tensor,
    grad_norm: torch.Tensor | float | None,
) -> tuple[list[float], bool]:
    """COLLECTIVE when multi-rank. Pack all step logging scalars into one float64 buffer, run at most one
    ``all_reduce`` and one pinned D2H copy + sync, and return ``(host_values, wm_matched_locally)``."""
    bufs = state.sync_buffers
    assert bufs is not None
    dev_buf = bufs.dev_buf
    host_in = bufs.host_in
    host_out = bufs.host_out
    device = bufs.device

    multi_rank = is_multi_rank_run()
    wm_ok, wm_att, wm_num, wm_den, deferred_acc = _extract_fast_world_metrics(trainer, state)

    unsummed_in = getattr(trainer, "_unsummed_input_tokens", 0)
    gpu_out_accum = getattr(trainer, "_local_unmasked_token_accum", None)
    int_out_accum = state.unmasked_output_tokens_int
    if gpu_out_accum is None:
        out_val: Any = int_out_accum
    elif int_out_accum:
        out_val = gpu_out_accum + int_out_accum
    else:
        out_val = gpu_out_accum

    flos_val = float(getattr(trainer, "current_flos", 0.0))
    data_wait_val = float(getattr(trainer, "_data_wait_seconds", 0.0))
    attn_accum = getattr(trainer, "_local_attention_work_accum", None)
    norm_tensor = state.pending_norm_tensor if state.pending_norm_tensor is not None else grad_norm

    if not multi_rank:
        # Single-rank fast path: never bounce pure Python scalars through GPU; copy ONLY GPU-resident scalars once.
        gpu_slots: list[tuple[int, torch.Tensor]] = []
        acc_gpu_entries: list[tuple[torch.Tensor, int]] = []
        acc_cpu_num = 0.0
        acc_total_den = 0
        values = [0.0] * _NUM_TOTAL_SLOTS

        def _assign(slot: int, val: Any) -> None:
            if isinstance(val, torch.Tensor) and val.is_cuda:
                gpu_slots.append((slot, val.detach().to(dtype=torch.float64).reshape(())))
            elif isinstance(val, torch.Tensor):
                values[slot] = float(val.item())
            else:
                values[slot] = float(val)

        _assign(_SLOT_TR_LOSS, tr_loss)
        _assign(_SLOT_INPUT_TOKENS, unsummed_in)
        _assign(_SLOT_OUTPUT_TOKENS, out_val)
        values[_SLOT_FLOS] = flos_val
        values[_SLOT_DATA_WAIT] = data_wait_val
        values[_SLOT_WM_MISMATCH] = 0.0 if wm_ok else 1.0
        _assign(_SLOT_WM_ATTENDED, wm_att if wm_ok else 0.0)
        if wm_ok and deferred_acc:
            for tok_acc, cnt in state.fast_token_acc_records:
                acc_total_den += cnt
                if tok_acc.is_cuda:
                    acc_gpu_entries.append((tok_acc.detach().to(dtype=torch.float64).reshape(()), cnt))
                else:
                    acc_cpu_num += float(tok_acc.item()) * cnt
        else:
            _assign(_SLOT_WM_ACC_NUM, wm_num if wm_ok else 0.0)
            _assign(_SLOT_WM_ACC_DEN, wm_den if wm_ok else 0.0)
        if norm_tensor is not None:
            _assign(
                _SLOT_GRAD_NORM,
                materialize_dtensor(norm_tensor) if isinstance(norm_tensor, torch.Tensor) else norm_tensor,
            )
        if attn_accum is not None:
            _assign(_SLOT_ATTN_FLOPS, attn_accum[0])
            _assign(_SLOT_ATTN_DOCS, attn_accum[1])

        n_slot_gpu = len(gpu_slots)
        n_acc_gpu = len(acc_gpu_entries)
        n_total_gpu = n_slot_gpu + n_acc_gpu
        if n_total_gpu:
            tensors_to_copy = [t for _, t in gpu_slots]
            if n_acc_gpu:
                tensors_to_copy.extend(t for t, _ in acc_gpu_entries)
            packed = torch.stack(tensors_to_copy)
            if n_total_gpu <= host_out.numel():
                host_slice = host_out[:n_total_gpu]
                host_slice.copy_(packed, non_blocking=True)
                if bufs.sync_event is not None:
                    bufs.sync_event.record(torch.cuda.current_stream(device))
                    bufs.sync_event.synchronize()
                raw = host_slice.tolist()
            else:
                raw = packed.cpu().tolist()
            for (slot, _), v in zip(gpu_slots, raw[:n_slot_gpu], strict=True):
                values[slot] = v
            if deferred_acc:
                for (_, cnt), v in zip(acc_gpu_entries, raw[n_slot_gpu:], strict=True):
                    acc_cpu_num += v * cnt

        if wm_ok and deferred_acc:
            values[_SLOT_WM_ACC_NUM] = acc_cpu_num
            values[_SLOT_WM_ACC_DEN] = float(acc_total_den)
        return values, wm_ok

    # Multi-rank path: materialize deferred token accuracy onto device once for the single all-reduce.
    if wm_ok and deferred_acc:
        acc_num_acc: Any = 0.0
        acc_den_sum = 0
        for tok_acc, cnt in state.fast_token_acc_records:
            acc_num_acc = acc_num_acc + tok_acc.detach().double() * cnt
            acc_den_sum += cnt
        wm_num = acc_num_acc
        wm_den = float(acc_den_sum)

    reduce_dev = collective_device()
    norm_slot = (
        materialize_dtensor(norm_tensor)
        if isinstance(norm_tensor, torch.Tensor)
        else (0.0 if norm_tensor is None else norm_tensor)
    )
    slot_vals: list[Any] = [
        tr_loss,
        unsummed_in,
        out_val,
        flos_val,
        data_wait_val,
        0.0 if wm_ok else 1.0,
        wm_att if wm_ok else 0.0,
        wm_num if wm_ok else 0.0,
        wm_den if wm_ok else 0.0,
        norm_slot,
        attn_accum[0] if attn_accum is not None else 0.0,
        attn_accum[1] if attn_accum is not None else 0.0,
    ]
    any_host = False
    for idx, val in enumerate(slot_vals):
        if not isinstance(val, torch.Tensor):
            host_in[idx] = float(val)
            any_host = True
    if any_host:
        dev_buf.copy_(host_in, non_blocking=True)
    for idx, val in enumerate(slot_vals):
        if isinstance(val, torch.Tensor):
            dev_buf[idx] = val.detach().to(device=device, dtype=torch.float64).reshape(())

    work_buf = dev_buf if dev_buf.device == reduce_dev else dev_buf.to(reduce_dev)
    dist.all_reduce(work_buf[:_NUM_REDUCED_SLOTS], op=dist.ReduceOp.SUM)
    host_out.copy_(work_buf, non_blocking=True)
    if bufs.sync_event is not None and work_buf.is_cuda:
        bufs.sync_event.record(torch.cuda.current_stream(work_buf.device))
        bufs.sync_event.synchronize()
    return host_out.tolist(), wm_ok


def _complete_deferred_efficiency_step(
    eff_cb: EfficiencyCallback,
    trainer: Any,
    state: _TrainerHostState,
    data_wait: float,
    attn_flops: float,
    attn_docs: int,
) -> None:
    """Finish ``EfficiencyCallback.on_step_end`` using scalars from the consolidated sync (zero extra syncs)."""
    deferred = state.deferred_eff_step
    if deferred is None:
        return
    state.deferred_eff_step = None
    step_end, is_warmup = deferred

    if not is_warmup:
        rank_tokens, cluster_tokens = eff_cb._step_tokens(trainer.state)
        measured_attn: float | None = None
        if attn_docs > 0 and eff_cb.flops_model is not None:
            pc = eff_cb._parallelism_config
            share = eff_cb.flops_model.attention_share / pc.tp_size / pc.cp_size
            measured_attn = attn_flops * share
        eff_cb._record_pending_steps()
        eff_cb._pending_steps.append(
            _DeferredPendingStep(
                eff_cb._run.step_start,
                step_end,
                rank_tokens,
                cluster_tokens,
                measured_attn,
                data_wait,
            )
        )
    eff_cb._run.step_start = step_end
    if trainer.state.num_input_tokens_seen is not None:
        eff_cb._run.step_start_tokens_seen = trainer.state.num_input_tokens_seen


def _install_model_fast_methods(
    model: nn.Module,
    trainer: Any,
    state: _TrainerHostState,
    restorers: list[Any],
) -> None:
    """Install cached ``model.train`` and static-trainable ``model.zero_grad`` on ``model``."""
    cache = state.static_cache
    orig_train = model.train
    orig_zero_grad = model.zero_grad

    def fast_train(mode: bool = True):
        if mode and cache.train_mode_clean and model.training:
            return model
        out = orig_train(mode)
        cache.train_mode_clean = bool(mode)
        return out

    def fast_zero_grad(set_to_none: bool = True) -> None:
        if not set_to_none or not cache.zero_grad_verified:
            orig_zero_grad(set_to_none=set_to_none)
            if set_to_none:
                cache.resolve_trainable(trainer, model)
                cache.zero_grad_verified = True
            return
        for p in cache.resolve_trainable(trainer, model):
            p.grad = None

    model.train = fast_train  # type: ignore[method-assign]
    model.zero_grad = fast_zero_grad  # type: ignore[method-assign]

    def _restore() -> None:
        model.train = orig_train  # type: ignore[method-assign]
        model.zero_grad = orig_zero_grad  # type: ignore[method-assign]

    restorers.append(_restore)


def _install_fast_sft_compute_loss(trainer: Any, state: _TrainerHostState) -> None:
    """Bypass per-microbatch GPU reduction kernels in ``DistributedSFTTrainer._record_loss_metrics`` when CPU batch
    metadata is already known."""
    if getattr(type(trainer), "compute_loss", None) is not DistributedSFTTrainer.compute_loss:
        return
    orig_compute_loss = trainer.compute_loss

    def fast_compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
        if (
            return_outputs
            or not trainer.model.training
            or trainer.parallelism_config.is_cp_mode
            or trainer.label_smoother is not None
            or trainer.compute_loss_func is not None
            or getattr(trainer, "state", None) is None
            or trainer.state.global_step <= 0
            or not getattr(trainer.args, "use_liger_kernel", False)
            or not getattr(trainer, "RECORDS_LOSS_METRICS", False)
            or getattr(trainer, "_pp_runner", None) is not None
            or getattr(trainer.args, "mtp_loss_weight", 0) != 0
        ):
            return orig_compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        meta = state.batch_meta.get(id(inputs)) if isinstance(inputs, Mapping) else None
        labels = inputs.get("labels") if isinstance(inputs, Mapping) else None
        if (
            meta is None
            or labels is None
            or meta.from_shift_labels
            or meta.attended_count is None
            or meta.shift_valid_count is None
        ):
            return orig_compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        prediction_loss_only = inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        trainer._add_trl_forward_inputs(inputs, prediction_loss_only)
        tree_plan = inputs.get(TREE_ATTENTION_KEY)
        with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
            loss, outputs = Trainer.compute_loss(
                trainer, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
            )
        loss = trainer._weigh_router_aux_loss(model, loss, outputs, num_items_in_batch)

        wm = trainer._loss_metrics["train"]
        logits = getattr(outputs, "logits", None)
        tok_acc = getattr(outputs, "token_accuracy", None)
        if (
            logits is None
            and tok_acc is not None
            and getattr(outputs, "aux_loss", None) is None
            and getattr(outputs, "mtp_loss_split", None) is None
            and getattr(outputs, "mtp_acceptance", None) is None
        ):
            state.fast_token_acc_records.append((tok_acc.detach(), int(meta.shift_valid_count)))
            wm.sum("attended_tokens", meta.attended_count)
            return loss

        _flush_fast_token_acc_into_wm(trainer, state)
        if logits is not None:
            shift_logits, shift_labels = logits[:, logits.size(1) - labels.size(1) : -1], labels[:, 1:]
            mask = shift_labels != LABEL_IGNORE_INDEX
            tokens = mask.sum()
            wm.fraction("mean_token_accuracy", ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum(), tokens)
            wm.fraction("entropy", (entropy_from_logits(shift_logits) * mask).sum(), tokens)
        elif tok_acc is not None:
            wm.fraction("mean_token_accuracy", tok_acc.detach() * meta.shift_valid_count, meta.shift_valid_count)
        wm.sum("attended_tokens", meta.attended_count)
        aux_loss = getattr(outputs, "aux_loss", None)
        if aux_loss is not None:
            wm.fraction("aux_loss", aux_loss.detach().mean(), 1)
        return loss

    trainer.compute_loss = fast_compute_loss


def _install_fast_get_batch_samples(trainer: Any, state: _TrainerHostState) -> None:
    """Avoid per-step ``_tr_loss.clone()`` allocation inside ``NonFiniteStepGuardMixin.get_batch_samples``."""
    if getattr(type(trainer), "get_batch_samples", None) is not NonFiniteStepGuardMixin.get_batch_samples:
        return
    orig_get_batch_samples = trainer.get_batch_samples

    def fast_get_batch_samples(epoch_iterator, *args, **kwargs):
        tr_loss = getattr(trainer, "_tr_loss", None)
        bufs = state.sync_buffers
        if (
            bufs is not None
            and isinstance(tr_loss, torch.Tensor)
            and tr_loss.ndim == 0
            and tr_loss.device == bufs.static_zero_loss.device
            and tr_loss.dtype == bufs.static_zero_loss.dtype
        ):
            if state.tr_loss_known_zero:
                trainer._tr_loss_before_step = bufs.static_zero_loss
            else:
                bufs.tr_loss_backup_buf.copy_(tr_loss)
                trainer._tr_loss_before_step = bufs.tr_loss_backup_buf
            return super(NonFiniteStepGuardMixin, trainer).get_batch_samples(
                trainer.time_batch_fetches(epoch_iterator), *args, **kwargs
            )
        return orig_get_batch_samples(epoch_iterator, *args, **kwargs)

    trainer.get_batch_samples = fast_get_batch_samples


def install_trainer_host_fast(
    trainer: Any,
    parallelism_config: Any,
    *,
    features: frozenset[str] | None = None,
) -> _TrainerHostState | None:
    """Install ``HALO_TRAINER_HOST_FAST`` optimizations onto ``trainer`` idempotently.

    Returns the installed state handle, or ``None`` when no features are active (byte-identical base path).
    """
    active = trainer_host_fast_features() if features is None else frozenset(features)
    if not active:
        return None
    existing = getattr(trainer, "_halo_trainer_host_fast_state", None)
    if existing is not None:
        return existing

    state = _TrainerHostState(trainer, active)
    trainer._halo_trainer_host_fast_state = state

    # 1. Deferred clipping + multi-tensor AdamWBF16 fused norm/step (idempotent with HALO_ADAMW_BF16_MULTI_TENSOR).
    if "deferred_clip" in active:
        install_deferred_clip_grad_norm(trainer, parallelism_config)

    # 2. Static trainable-parameter list, cached deferred-sweep classifier & FSDP2 fast backward check.
    if "static_params" in active:
        orig_clip_grad_norm = trainer._clip_grad_norm
        orig_get_grad_norm = trainer._get_grad_norm
        orig_finish_fsdp2 = getattr(trainer, "_finish_fsdp2_backward", None)
        orig_classify_deferred = getattr(trainer, "_classify_deferred_params", None)

        def fast_clip_grad_norm(model: nn.Module):
            if getattr(trainer, "_has_mixed_mesh_grads", lambda _m: False)(model):
                return orig_clip_grad_norm(model)
            params = state.static_cache.resolve_trainable(trainer, model)
            return trainer.accelerator.clip_grad_norm_(params, trainer.args.max_grad_norm)

        def fast_get_grad_norm(model: nn.Module, grad_norm=None):
            if grad_norm is None and not getattr(trainer, "_has_mixed_mesh_grads", lambda _m: False)(model):
                params = state.static_cache.resolve_trainable(trainer, model)
                grad_norm = trainer.accelerator.clip_grad_norm_(params, float("inf"))
            return orig_get_grad_norm(model, grad_norm=grad_norm)

        trainer._clip_grad_norm = fast_clip_grad_norm
        trainer._get_grad_norm = fast_get_grad_norm

        if orig_classify_deferred is not None:

            def fast_classify_deferred(ep_cfg):
                expert_ids = trainer._get_sharded_expert_param_ids()
                ep_ids = trainer._get_ep_param_ids()
                expert_params: list[nn.Parameter] = []
                world_params: list[nn.Parameter] = []
                replica_params: list[nn.Parameter] = []
                for name, param in state.static_cache.resolve_trainable_named(trainer, trainer._top_level_model()):
                    if id(param) in expert_ids:
                        expert_params.append(param)
                    elif id(param) in ep_ids or not isinstance(param.data, DTensor):
                        world_params.append(param)
                    elif ep_cfg.is_deferred_dp:
                        mesh = param.data.device_mesh
                        if mesh.ndim != 1 or mesh.size() != ep_cfg.ep_group_size:
                            raise RuntimeError(
                                f"Deferred cross-replica DP sync expects FSDP sharding over the EP group "
                                f"(1D mesh of {ep_cfg.ep_group_size}), got a {tuple(mesh.shape)} mesh for "
                                f"'{name}'. This topology must not set is_deferred_dp."
                            )
                        replica_params.append(param)
                return expert_params, world_params, replica_params

            trainer._classify_deferred_params = fast_classify_deferred

        if orig_finish_fsdp2 is not None and _FSDP_IDLE_STATE is not None:
            idle_state = _FSDP_IDLE_STATE

            def fast_finish_fsdp2(model: nn.Module) -> None:
                cached_model, groups = getattr(trainer, "_fsdp2_groups_of", (None, None))
                if cached_model is not model:
                    groups = fsdp2_param_groups(model)
                    trainer._fsdp2_groups_of = (model, groups)
                if not groups:
                    return
                if all(getattr(g, "_training_state", None) == idle_state for g in groups):
                    return
                reduced = complete_fsdp2_post_backward(groups)
                reject_unfinished_fsdp2_backward(groups)
                if reduced and not getattr(trainer, "_fsdp2_completion_logged", False) and is_global_main_process():
                    trainer._fsdp2_completion_logged = True
                    logger.info(
                        f"  FSDP2: {reduced} shard group(s) had their post-backward completed after the backward "
                        f"(one extra reduce-scatter each per backward)"
                    )

            trainer._finish_fsdp2_backward = fast_finish_fsdp2

    # 3. Pinned async H2D + 1-step copy-stream prefetching + fast _prepare_input / _get_num_items_in_batch.
    if "pinned_async_h2d" in active:
        orig_get_train_dl = trainer.get_train_dataloader
        orig_prepare_input = trainer._prepare_input
        orig_get_num_items = trainer._get_num_items_in_batch

        def fast_get_train_dataloader():
            dl = orig_get_train_dl()
            if state.resumed_skip_prefetch:
                return dl
            if state.device.type == "cuda" and torch.cuda.is_available():
                return _AsyncH2DDataLoader(dl, state)
            return dl

        def fast_prepare_input(data: Any) -> Any:
            if not trainer.is_deepspeed_enabled and id(data) in state.batch_meta:
                return data
            target_dev = trainer.args.device
            if isinstance(data, torch.Tensor):
                if data.device == target_dev and not trainer.is_deepspeed_enabled:
                    return data
                if data.device.type == "cpu" and data.is_pinned() and not trainer.is_deepspeed_enabled:
                    return data.to(device=target_dev, non_blocking=True)
                return orig_prepare_input(data)
            if isinstance(data, Mapping):
                return type(data)({k: fast_prepare_input(v) for k, v in data.items()})
            if isinstance(data, (tuple, list)):
                return type(data)(fast_prepare_input(v) for v in data)
            return data

        def fast_get_num_items_in_batch(batch_samples: list, device: torch.device):
            if not batch_samples or not (
                getattr(trainer, "model_accepts_loss_kwargs", False) or trainer.compute_loss_func is not None
            ):
                return orig_get_num_items(batch_samples, device)
            metas = [state.batch_meta.get(id(b)) for b in batch_samples]
            if any(m is None or m.shift_valid_count is None for m in metas):
                return orig_get_num_items(batch_samples, device)
            local_items = sum(m.shift_valid_count for m in metas if m is not None and m.shift_valid_count is not None)
            divisor = trainer.get_tp_size() * trainer.get_cp_size() * trainer.get_sp_size()
            bufs = state.sync_buffers
            # Single-GPU exact float32 ring: zero GPU reduction, zero clone allocation, zero /1 kernel.
            if (
                bufs is not None
                and device == bufs.device
                and trainer.args.world_size <= 1
                and trainer.args.n_gpu <= 1
                and divisor == 1
                and 0 <= local_items < _F32_EXACT_INT_LIMIT
            ):
                slot = bufs.items_slot
                bufs.items_slot = 1 - slot
                ev = bufs.items_events[slot]
                if ev is not None and bufs.items_recorded[slot] and not ev.query():
                    ev.synchronize()
                host_slot = bufs.host_items_f32[slot]
                dev_slot = bufs.dev_items_f32[slot]
                host_slot.fill_(float(local_items))
                dev_slot.copy_(host_slot, non_blocking=True)
                if ev is not None:
                    ev.record(torch.cuda.current_stream(device))
                    bufs.items_recorded[slot] = True
                return dev_slot

            if bufs is not None and device == bufs.device:
                bufs.host_items_i64.fill_(local_items)
                num_items = bufs.dev_items_i64
                num_items.copy_(bufs.host_items_i64, non_blocking=True)
                num_items = num_items.clone()
            else:
                num_items = torch.tensor(local_items, dtype=torch.int64, device=device)
            if trainer.args.average_tokens_across_devices and trainer.args.world_size > 1:
                dist.all_reduce(num_items, op=dist.ReduceOp.SUM)
            elif trainer.args.n_gpu > 1:
                num_items = num_items // trainer.args.n_gpu
            if trainer.args.n_gpu > 1 and num_items.dim() == 0:
                num_items = num_items.unsqueeze(0).expand(trainer.args.n_gpu, -1)
            # Always divide (matching transformers.Trainer._get_num_items_in_batch int64 -> float32 promotion).
            num_items = num_items / divisor
            return num_items

        trainer.get_train_dataloader = fast_get_train_dataloader
        trainer._prepare_input = fast_prepare_input
        trainer._get_num_items_in_batch = fast_get_num_items_in_batch

    # 4. One in-step logging sync + zero mid-step NaN/Inf syncs + zero-kernel CPU metric counters.
    if "one_sync_logging" in active:
        eff_cb = _find_efficiency_callback(trainer)
        orig_track_in = trainer._track_num_input_tokens
        orig_extract_out = trainer._extract_output_token_count
        orig_accum_out = trainer._accumulate_unmasked_output_tokens
        orig_accum_attn = trainer._accumulate_attention_flops
        orig_copy_norm = getattr(trainer, "_copy_norm_to_host", None)
        orig_settle_verdict = getattr(trainer, "_settle_device_verdict", None)
        orig_maybe_log = trainer._maybe_log_save_evaluate
        orig_drain_tokens = getattr(trainer, "_drain_token_counts", None)
        orig_drain_loss = getattr(trainer, "_drain_loss_metrics", None)

        def fast_track_num_input_tokens(inputs: Any) -> None:
            if trainer.args.include_num_input_tokens_seen != "all":
                orig_track_in(inputs)
                return
            if not isinstance(inputs, Mapping):
                return
            meta = state.batch_meta.get(id(inputs))
            if (
                meta is not None
                and meta.attended_count is not None
                and sum(1 for k in inputs if k.endswith("input_ids") and isinstance(inputs[k], torch.Tensor)) == 1
            ):
                trainer._unsummed_input_tokens = trainer._unsummed_input_tokens + meta.attended_count
                return
            if inputs.get(HALO_ALL_ATTENDED_KEY) is True:
                ids = inputs.get("input_ids")
                if (
                    isinstance(ids, torch.Tensor)
                    and sum(1 for k in inputs if k.endswith("input_ids") and isinstance(inputs[k], torch.Tensor)) == 1
                ):
                    trainer._unsummed_input_tokens = trainer._unsummed_input_tokens + int(ids.numel())
                    return
            orig_track_in(inputs)

        def fast_extract_output_token_count(inputs: Any):
            meta = state.batch_meta.get(id(inputs)) if isinstance(inputs, Mapping) else None
            if meta is not None and meta.full_valid_count is not None:
                return meta.full_valid_count
            return orig_extract_out(inputs)

        def fast_accumulate_unmasked_output_tokens(local_count: Any) -> None:
            if local_count is None:
                return
            if isinstance(local_count, int):
                state.unmasked_output_tokens_int += local_count
                return
            orig_accum_out(local_count)

        def fast_accumulate_attention_flops(inputs: Any) -> None:
            if not getattr(trainer, "_attention_work_bound", False):
                orig_accum_attn(inputs)
                return
            layout = getattr(trainer, "_attention_layout", None)
            if layout is None or not isinstance(inputs, Mapping):
                return
            if TREE_ATTENTION_KEY in inputs or "cu_seq_lens_q" in inputs:
                orig_accum_attn(inputs)
                return
            ids = inputs.get("input_ids")
            if not isinstance(ids, torch.Tensor) or ids.ndim != 2:
                orig_accum_attn(inputs)
                return
            meta = state.batch_meta.get(id(inputs))
            all_attended = bool(inputs.get(HALO_ALL_ATTENDED_KEY, False)) or (meta is not None and meta.all_attended)
            pos = inputs.get("position_ids")
            bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])
            pos_unpacked = pos is None or bool(getattr(pos, MONOTONIC_POSITIONS_ATTR, False))
            if all_attended and pos_unpacked:
                key = (id(layout), seq_len)
                per_row = state.attn_flops_cache.get(key)
                if per_row is None:
                    per_row = float(layout.flops_for_documents(torch.tensor([seq_len], dtype=torch.float64)).item())
                    state.attn_flops_cache[key] = per_row
                state.cpu_attn_flops += per_row * bsz
                state.cpu_attn_docs += bsz
                return
            orig_accum_attn(inputs)

        trainer._track_num_input_tokens = fast_track_num_input_tokens
        trainer._extract_output_token_count = fast_extract_output_token_count
        trainer._accumulate_unmasked_output_tokens = fast_accumulate_unmasked_output_tokens
        trainer._accumulate_attention_flops = fast_accumulate_attention_flops

        orig_drain_step_work = getattr(trainer, "drain_step_work", None)
        if orig_drain_step_work is not None:

            def fast_drain_step_work() -> tuple[float, int, float]:
                flops, docs, data_wait = orig_drain_step_work()
                cpu_flops, cpu_docs = state.cpu_attn_flops, state.cpu_attn_docs
                state.cpu_attn_flops = 0.0
                state.cpu_attn_docs = 0
                return flops + cpu_flops, docs + cpu_docs, data_wait

            trainer.drain_step_work = fast_drain_step_work

        if orig_copy_norm is not None and orig_settle_verdict is not None:

            def fast_copy_norm_to_host(grad_norm: torch.Tensor) -> torch.Tensor:
                next_step = trainer.state.global_step + 1
                if _will_log_this_step(trainer, next_step):
                    norm = materialize_dtensor(grad_norm).detach().float()
                    if not norm.is_cuda:
                        norm = norm.to(trainer._tr_loss.device)
                    state.pending_norm_tensor = norm
                    return torch.isfinite(norm).logical_not_()
                state.pending_norm_tensor = None
                return orig_copy_norm(grad_norm)

            def fast_settle_device_verdict() -> None:
                if state.pending_norm_tensor is not None and getattr(trainer, "_unread_verdict", None) is not None:
                    norm_t, state.pending_norm_tensor = state.pending_norm_tensor, None
                    (v_step, v_opt), trainer._unread_verdict = trainer._unread_verdict, None
                    norm_val = float(norm_t.item())
                    v_opt.settle_step(skipped=not math.isfinite(norm_val))
                    trainer._record_verdict(v_step, norm_val)
                    return
                state.pending_norm_tensor = None
                orig_settle_verdict()

            trainer._copy_norm_to_host = fast_copy_norm_to_host
            trainer._settle_device_verdict = fast_settle_device_verdict

        if eff_cb is not None:
            orig_eff_step_end = eff_cb.on_step_end

            def fast_eff_on_step_end(args, cb_state, control, **kwargs):
                if control.should_log and cb_state.global_step > getattr(trainer, "_globalstep_last_logged", -1):
                    step_end = mark_boundary()
                    is_warmup = eff_cb._is_warmup_step(cb_state)
                    if not is_warmup:
                        eff_cb._record_memory()
                    state.deferred_eff_step = (step_end, is_warmup)
                    return
                return orig_eff_step_end(args, cb_state, control, **kwargs)

            eff_cb.on_step_end = fast_eff_on_step_end  # type: ignore[method-assign]

        if orig_drain_tokens is not None:

            def fast_drain_token_counts() -> None:
                if state.log_already_drained:
                    return
                if state.unmasked_output_tokens_int:
                    prev = getattr(trainer, "_local_unmasked_token_accum", None)
                    inc = state.unmasked_output_tokens_int
                    state.unmasked_output_tokens_int = 0
                    trainer._local_unmasked_token_accum = inc if prev is None else prev + inc
                orig_drain_tokens()

            trainer._drain_token_counts = fast_drain_token_counts

        if orig_drain_loss is not None:

            def fast_drain_loss_metrics() -> None:
                if state.wm_already_drained:
                    return
                _flush_fast_token_acc_into_wm(trainer, state)
                orig_drain_loss()

            trainer._drain_loss_metrics = fast_drain_loss_metrics

        _install_fast_sft_compute_loss(trainer, state)
        _install_fast_get_batch_samples(trainer, state)

        def fast_maybe_log_save_evaluate(
            tr_loss,
            grad_norm,
            model,
            trial,
            epoch,
            ignore_keys_for_eval,
            start_time,
            learning_rate=None,
        ) -> None:
            control = trainer.control
            should_log = control.should_log and trainer.state.global_step > trainer._globalstep_last_logged
            if not should_log:
                if state.pending_norm_tensor is not None and orig_settle_verdict is not None:
                    trainer._settle_device_verdict()
                if state.deferred_eff_step is not None and eff_cb is not None:
                    work = eff_cb._drain_step_work()
                    _complete_deferred_efficiency_step(eff_cb, trainer, state, work.data_wait, 0.0, 0)
                return orig_maybe_log(
                    tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval, start_time, learning_rate
                )

            local_data_wait = float(getattr(trainer, "_data_wait_seconds", 0.0))
            values, wm_matched_local = _pack_and_sync_logging_scalars(trainer, state, tr_loss, grad_norm)
            world_size = get_global_world_size()

            # 1. Settle unread NonFiniteStepGuardMixin device verdict from the already-copied grad_norm.
            norm_val = values[_SLOT_GRAD_NORM]
            unread = getattr(trainer, "_unread_verdict", None)
            if unread is not None:
                state.pending_norm_tensor = None
                (v_step, v_opt), trainer._unread_verdict = unread, None
                v_opt.settle_step(skipped=not math.isfinite(norm_val))
                trainer._record_verdict(v_step, norm_val)
            elif state.pending_norm_tensor is not None:
                state.pending_norm_tensor = None

            # 2. Compute exact loss, grad_norm, and window loss scaling.
            window = trainer.state.global_step - trainer._globalstep_last_logged
            applied = window - getattr(trainer, "_window_steps_skipped", 0)
            window_loss_scale = window / applied if applied else math.nan

            tr_loss_scalar = values[_SLOT_TR_LOSS] / world_size
            tr_loss.zero_()
            state.tr_loss_known_zero = True

            logs: dict[str, float] = {}
            logs["loss"] = tr_loss_scalar / window
            if grad_norm is not None:
                logs["grad_norm"] = norm_val
            logs["learning_rate"] = learning_rate if learning_rate is not None else trainer._get_learning_rate()

            trainer._total_loss_scalar += tr_loss_scalar
            trainer._globalstep_last_logged = trainer.state.global_step

            # 3. Drain token / FLOPs / data-wait / attention-work counters from the same single sync.
            if trainer.args.include_num_input_tokens_seen == "all":
                trainer.state.num_input_tokens_seen += int(round(values[_SLOT_INPUT_TOKENS]))
                trainer._unsummed_input_tokens = 0
            trainer.state.total_flos += values[_SLOT_FLOS]
            trainer.current_flos = 0

            rep = trainer.parallelism_config.non_dp_replication_factor
            out_tokens = int(round(values[_SLOT_OUTPUT_TOKENS])) // rep
            prev_out = getattr(trainer, "_cumulative_unmasked_output_tokens", None)
            if prev_out is not None or out_tokens > 0:
                trainer._cumulative_unmasked_output_tokens = (prev_out or 0) + out_tokens
            trainer._local_unmasked_token_accum = None
            state.unmasked_output_tokens_int = 0

            data_wait = (
                values[_SLOT_DATA_WAIT] / world_size
                if trainer.args.include_num_input_tokens_seen == "all"
                else local_data_wait
            )
            trainer._data_wait_seconds = 0.0

            attn_flops = state.cpu_attn_flops + values[_SLOT_ATTN_FLOPS]
            attn_docs = state.cpu_attn_docs + int(round(values[_SLOT_ATTN_DOCS]))
            state.cpu_attn_flops = 0.0
            state.cpu_attn_docs = 0
            trainer._local_attention_work_accum = None

            # 4. Drain SFT WorldMetrics if every rank matched the fast sum-only schema.
            wm_synced = wm_matched_local and values[_SLOT_WM_MISMATCH] == 0.0
            if wm_synced:
                wm = trainer._loss_metrics["train"]
                wm._records.clear()
                state.fast_token_acc_records.clear()
                attended = int(round(values[_SLOT_WM_ATTENDED])) // rep
                trainer._total_train_tokens += attended
                trainer._metrics["train"]["num_attended_tokens_seen"] = [trainer._total_train_tokens]
                acc_den = values[_SLOT_WM_ACC_DEN]
                acc_val = values[_SLOT_WM_ACC_NUM] / acc_den if acc_den else 0.0
                trainer._metrics["train"]["mean_token_accuracy"].append(acc_val)
            elif state.fast_token_acc_records:
                _flush_fast_token_acc_into_wm(trainer, state)

            # 5. Complete EfficiencyCallback's deferred on_step_end before on_log consumes _pending_steps.
            if eff_cb is not None and state.deferred_eff_step is not None:
                _complete_deferred_efficiency_step(eff_cb, trainer, state, data_wait, attn_flops, attn_docs)

            # 6. Emit log callbacks (RecordingCallback, EfficiencyCallback, integrations) with zero extra syncs.
            has_window_scale = hasattr(trainer, "_window_loss_scale")
            if has_window_scale:
                trainer._window_loss_scale = window_loss_scale
            else:
                logs["loss"] *= window_loss_scale
                if getattr(trainer, "_nonfinite_steps_skipped", 0):
                    logs["nonfinite_steps_skipped"] = trainer._nonfinite_steps_skipped

            state.log_already_drained = True
            state.wm_already_drained = wm_synced
            try:
                trainer.log(logs, start_time)
            finally:
                state.log_already_drained = False
                state.wm_already_drained = False
                if has_window_scale:
                    trainer._window_loss_scale = 1.0

            if trainer._globalstep_last_logged == trainer.state.global_step:
                trainer._window_steps_skipped = 0

            # 7. Preserve eval and checkpoint-save phases identically when requested.
            if control.should_evaluate or control.should_save:
                saved_should_log = control.should_log
                control.should_log = False
                try:
                    orig_maybe_log(
                        tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval, start_time, learning_rate
                    )
                finally:
                    control.should_log = saved_should_log

        trainer._maybe_log_save_evaluate = fast_maybe_log_save_evaluate

    # 5. Wrap trainer.training_step (outermost, preserving recording.py's recorder.record) and trainer.train lifecycle.
    orig_training_step = trainer.training_step
    orig_train = trainer.train
    orig_prepare_for_training = trainer._prepare_for_training

    def fast_training_step(model, inputs, num_items_in_batch=None):
        state.tr_loss_known_zero = False
        try:
            loss = orig_training_step(model, inputs, num_items_in_batch)
        finally:
            state.batch_meta.pop(id(inputs), None)
        if "one_sync_logging" in active and state.orig_nan_inf_filter and isinstance(loss, torch.Tensor):
            denom = 1 + trainer.state.global_step - trainer._globalstep_last_logged
            loss = torch.where(torch.isfinite(loss), loss, trainer._tr_loss / denom)
        # Trigger next-step async H2D prefetch while GPU executes backward/opt.
        if (
            "pinned_async_h2d" in active
            and state.prefetch_allowed
            and state.active_prefetcher is not None
            and trainer.accelerator.sync_gradients
            and (trainer.state.max_steps <= 0 or trainer.state.global_step + 1 < trainer.state.max_steps)
        ):
            state.active_prefetcher.prefetch_next(max(1, int(trainer.args.gradient_accumulation_steps)))
        return loss

    trainer.training_step = fast_training_step

    @functools.wraps(orig_train)
    def fast_train(*args, **kwargs):
        resume_ckpt = (
            kwargs.get("resume_from_checkpoint") if "resume_from_checkpoint" in kwargs else (args[0] if args else None)
        )
        state.resumed_skip_prefetch = resume_ckpt is not None
        state.prefetch_allowed = not state.resumed_skip_prefetch
        state.orig_nan_inf_filter = bool(getattr(trainer.args, "logging_nan_inf_filter", False))
        state.tr_loss_known_zero = False
        state.fast_token_acc_records.clear()

        restorers: list[Any] = []
        if "one_sync_logging" in active and state.orig_nan_inf_filter:
            trainer.args.logging_nan_inf_filter = False

            def _restore_nan_filter() -> None:
                trainer.args.logging_nan_inf_filter = state.orig_nan_inf_filter

            restorers.append(_restore_nan_filter)

        if "static_params" in active:
            # Hook _prepare_for_training so fast model.train/zero_grad attach to the final prepared model object.
            def _wrapped_prepare(*p_args, **p_kwargs):
                model_out, dl_out = orig_prepare_for_training(*p_args, **p_kwargs)
                state.static_cache.invalidate()
                _install_model_fast_methods(model_out, trainer, state, restorers)
                return model_out, dl_out

            trainer._prepare_for_training = _wrapped_prepare

            def _restore_prep() -> None:
                trainer._prepare_for_training = orig_prepare_for_training

            restorers.append(_restore_prep)

        try:
            return orig_train(*args, **kwargs)
        finally:
            if state.active_prefetcher is not None:
                state.active_prefetcher.close()
                state.active_prefetcher = None
            state.batch_meta.clear()
            state.fast_token_acc_records.clear()
            state.tr_loss_known_zero = False
            for restore in reversed(restorers):
                restore()

    trainer.train = fast_train

    if is_global_main_process():
        logger.info(f"Trainer host fast path enabled (HALO_TRAINER_HOST_FAST: {','.join(sorted(active))})")
    return state
