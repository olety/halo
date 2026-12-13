"""Cached, zero-spill multi-tensor launch and fused deferred clipping for ``AdamWBF16`` (opt-in via
``HALO_ADAMW_BF16_MULTI_TENSOR``). Pre-allocated 8-slot pinned staging rings batch up to 1024 bf16 CUDA tensors
per Triton launch at ``maxnreg=40``, share staged tables with single-launch L2 norm across dense and FSDP2+EP
modes, and fuse single-group EP expert gradient division in registers without HBM writeback."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import triton
import triton.language as tl
from accelerate.utils import DistributedType
from torch import Tensor
from torch.distributed.tensor import DTensor

from halo.env import ep_step_fast_enabled
from halo.hardware import current_device
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE, sr_param_index, sr_round_to_bf16
from halo.runtime.dtensor import materialize_dtensor, to_local

# 1024 fits an entire Gemma 4 26B-A4B EP8 rank (627 active bf16 tensors) or dense model in one launch.
MULTI_TENSOR_TABLE_SIZE = 1024
# 40 regs/thread eliminates the 24-44 B local-memory register spills that maxnreg=32 triggers on sm_89/sm_90/sm_100,
# while holding 100% occupancy on sm_89 (6 CTAs/SM) and 75% occupancy on sm_90/sm_100 (48 warps/SM).
MULTI_TENSOR_MAX_REGISTERS = 40
# One thread per Philox lane of four elements, matching ``halo/optimizers/adamw_bf16.py``.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Norm kernel reduces 64 blocks/CTA (65,536 elements) before one per-tensor fp32 atomic add.
_NORM_BLOCKS_PER_PROGRAM = 64
_NORM_NUM_WARPS = 4
# Event-guarded ring slots so back-to-back unsynced steps never overwrite an in-flight H2D copy.
_STAGING_SLOTS = 8
_INDEX_ROWS = 7
_HPARAM_ROWS = 8
_ROW_FIRST_PROGRAM = 0
_ROW_NUMEL = 1
_ROW_SEED = 2
_ROW_P = 3
_ROW_GRAD = 4
_ROW_EA = 5
_ROW_EASQ = 6
_KERNEL_ROW_FIRST_PROGRAM = tl.constexpr(_ROW_FIRST_PROGRAM)
_KERNEL_ROW_NUMEL = tl.constexpr(_ROW_NUMEL)
_KERNEL_ROW_SEED = tl.constexpr(_ROW_SEED)
_KERNEL_ROW_P = tl.constexpr(_ROW_P)
_KERNEL_ROW_GRAD = tl.constexpr(_ROW_GRAD)
_KERNEL_ROW_EA = tl.constexpr(_ROW_EA)
_KERNEL_ROW_EASQ = tl.constexpr(_ROW_EASQ)
_HPARAM_ROW_BETA1 = tl.constexpr(0)
_HPARAM_ROW_BETA2 = tl.constexpr(1)
_HPARAM_ROW_STEP_SIZE = tl.constexpr(2)
_HPARAM_ROW_BC2_SQRT = tl.constexpr(3)
_HPARAM_ROW_EPS = tl.constexpr(4)
_HPARAM_ROW_WD_FACTOR = tl.constexpr(5)
_HPARAM_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_HPARAM_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
_DIVISIBILITY_BYTES = 16
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")

# EP/FSDP2 global gradient-norm reduction buckets (matching GradientClippingMixin._bucket_grad_shards).
_BUCKET_EXPERT = 0
_BUCKET_FSDP_FULL = 1
_BUCKET_TP1D = 2
_BUCKET_TP2D = 3
_BUCKET_DP = 4
_BUCKET_OTHER = 5
_NUM_BUCKETS = 6

# SplitMix64 constants matching ``halo/optimizers/stochastic_rounding.py`` bit for bit.
_SM64_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_SM64_MUL1 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_MUL2 = np.uint64(0x94D049BB133111EB)
_SM64_SHIFT30 = np.uint64(30)
_SM64_SHIFT27 = np.uint64(27)
_SM64_SHIFT31 = np.uint64(31)
_SM64_MASK64 = (1 << 64) - 1
_SR_SEED_MASK = np.uint64((1 << 30) - 1)


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit(do_not_specialize=["num_tensors"])
def _multi_tensor_norm_sq_kernel(
    grad_base,
    norm_first_prog,
    index_table,
    grad_pre_scale_ptr,
    num_tensors,
    per_tensor_sq_ptr,
    HAS_GRAD_PRE_SCALE: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Sum squared fp32 gradient elements per tensor into ``per_tensor_sq_ptr[tensor]`` using the staged index table.
    When ``HAS_GRAD_PRE_SCALE`` is set, each gradient element is multiplied by ``grad_pre_scale_ptr[tensor]`` and
    rounded back to its storage dtype in registers, matching an in-place ``grad.div_(divisor)`` bit for bit."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(norm_first_prog + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _KERNEL_ROW_NUMEL * num_tensors + tensor)
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, 16)
    first_block = (pid - tl.load(norm_first_prog + tensor)) * BLOCKS_PER_PROGRAM
    end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))
    grad_off = tl.load(index_table + _KERNEL_ROW_GRAD * num_tensors + tensor)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, 16 // grad_base.dtype.element_ty.itemsize)
    if HAS_GRAD_PRE_SCALE:
        grad_pre_scale = tl.load(grad_pre_scale_ptr + tensor)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for block in range(first_block, end_block):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        g_raw = tl.load(grad_base + grad_off + offsets, mask=mask, other=0.0)
        g = g_raw.to(tl.float32)
        if HAS_GRAD_PRE_SCALE:
            g = (g * grad_pre_scale).to(g_raw.dtype).to(tl.float32)
        acc = tl.fma(g, g, acc)
    tl.atomic_add(per_tensor_sq_ptr + tensor, tl.sum(acc, axis=0))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_prescaled_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    grad_pre_scale_ptr,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused multi-tensor AdamWBF16 step with per-tensor register-level gradient prescaling (single-group EP
    ``grad.div_(expert_divisor)`` fused ahead of optional clip scaling). Matches ``grad.div_(d)`` followed by
    ``_adam_bf16_sr_kernel`` bit for bit with zero local-memory spills at ``maxnreg=40``."""
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _KERNEL_ROW_NUMEL * num_tensors + tensor)
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, 16)
    first_block = (pid - tl.load(index_table + _KERNEL_ROW_FIRST_PROGRAM * num_tensors + tensor)) * BLOCKS_PER_PROGRAM
    end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _KERNEL_ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _KERNEL_ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _KERNEL_ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _KERNEL_ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _KERNEL_ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _HPARAM_ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _HPARAM_ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _HPARAM_ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _HPARAM_ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _HPARAM_ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _HPARAM_ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, 16 // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, 16 // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, 16 // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, 16 // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        # Loaded in-loop so register pressure stays within 40 regs/thread with zero spills across sm_89/90/100.
        grad_pre_scale = tl.load(grad_pre_scale_ptr + tensor)
        grad = (grad * grad_pre_scale).to(grad_raw.dtype).to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        one_minus_beta1 = tl.load(hparam_table + _HPARAM_ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _HPARAM_ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


def _splitmix64_scalar(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _SM64_MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _SM64_MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _SM64_MASK64
    return x ^ (x >> 31)


def _splitmix64_seeds(step_mixed: int, param_indices_u64: np.ndarray) -> np.ndarray:
    """Vectorized uint64 SplitMix64 matching ``sr_seed_pair(key, step, index)[0]`` bit for bit."""
    with np.errstate(over="ignore"):
        x = np.bitwise_xor(np.uint64(step_mixed), param_indices_u64) + _SM64_GAMMA
        x = np.bitwise_xor(x, np.right_shift(x, _SM64_SHIFT30)) * _SM64_MUL1
        x = np.bitwise_xor(x, np.right_shift(x, _SM64_SHIFT27)) * _SM64_MUL2
        x = np.bitwise_xor(x, np.right_shift(x, _SM64_SHIFT31))
        return np.bitwise_and(x, _SR_SEED_MASK).astype(np.int64)


def _fast_to_local(tensor: Tensor) -> Tensor:
    t = type(tensor)
    if t is DTensor:
        return tensor._local_tensor
    return tensor if (t is Tensor or t is nn.Parameter) else to_local(tensor)


def _byte_offset_to_elements(tensor: Tensor, base_ptr: int, elem_size: int, shift: int, expected_numel: int) -> int:
    byte_offset = tensor.data_ptr() - base_ptr
    if tensor.numel() != expected_numel or not tensor.is_contiguous() or (byte_offset & (elem_size - 1)):
        raise ValueError(
            f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
            f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
            f"{expected_numel}-element parameter"
        )
    return byte_offset >> shift


def _param_groups_signature(param_groups: list[dict]) -> tuple[tuple[float, tuple[float, float], float, float], ...]:
    return tuple((g["lr"], g["betas"], g["eps"], g["weight_decay"]) for g in param_groups)


def _param_ids_match(param_groups: list[dict], expected: tuple[tuple[int, ...], ...]) -> bool:
    return len(param_groups) == len(expected) and all(
        tuple(map(id, g["params"])) == exp for g, exp in zip(param_groups, expected, strict=True)
    )


def _launch_norm_sq(
    grad_base: Tensor,
    norm_first_prog: Tensor,
    dev_idx: Tensor,
    num_tensors: int,
    norm_sq_buf: Tensor,
    num_norm_programs: int,
    *,
    numel_divisible: bool,
    grad_aligned: bool,
    grad_pre_scale: Tensor | None = None,
) -> None:
    norm_sq_buf.zero_()
    _multi_tensor_norm_sq_kernel[(num_norm_programs,)](
        grad_base,
        norm_first_prog,
        dev_idx,
        grad_pre_scale if grad_pre_scale is not None else norm_sq_buf,
        num_tensors,
        norm_sq_buf,
        HAS_GRAD_PRE_SCALE=grad_pre_scale is not None,
        NUMEL_DIVISIBLE=numel_divisible,
        GRAD_ALIGNED=grad_aligned,
        TABLE_SIZE=MULTI_TENSOR_TABLE_SIZE,
        BLOCKS_PER_PROGRAM=_NORM_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_NORM_NUM_WARPS,
    )


def _launch_prescaled_direct(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    index: Tensor,
    hparams: Tensor,
    grad_pre_scale: Tensor,
    num_tensors: int,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
    maxnreg: int,
    blocks_per_program: int,
    specialization: dict[str, bool],
) -> None:
    if num_tensors > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {num_tensors} tensors"
        )
    _adam_bf16_sr_prescaled_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        grad_pre_scale,
        num_tensors,
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=blocks_per_program,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=maxnreg,
        **specialization,
    )


def _same_process_group(group_a, group_b) -> bool:
    """Whether two process groups span the exact same rank list (fuses redundant single-node EP8 all-reduces)."""
    if group_a is group_b:
        return True
    if group_a is None or group_b is None:
        return False
    try:
        return dist.get_process_group_ranks(group_a) == dist.get_process_group_ranks(group_b)
    except Exception:
        return False


class _StagingRing:
    """Event-guarded ring of single-buffer pinned host + device index/hparam tables for one launch chunk."""

    def __init__(self, device: torch.device, width: int, static_index_rows: np.ndarray):
        self._slot = 0
        use_cuda = device.type == "cuda" and torch.cuda.is_available()
        self._use_cuda = use_cuda

        idx_bytes = _INDEX_ROWS * width * 8
        hp_bytes = _HPARAM_ROWS * width * 4
        total_bytes = idx_bytes + hp_bytes

        self._host_raw: list[Tensor] = []
        self._host_idx: list[Tensor] = []
        self._host_idx_np: list[np.ndarray] = []
        self._host_grad_mv: list[memoryview] = []
        self._host_hp: list[Tensor] = []
        self._host_hp_np: list[np.ndarray] = []
        self._dev_raw: list[Tensor] = []
        self._dev_idx: list[Tensor] = []
        self._dev_hp: list[Tensor] = []
        self._events: list[torch.cuda.Event | None] = []

        for _ in range(_STAGING_SLOTS):
            h_raw = torch.empty((total_bytes,), dtype=torch.uint8, pin_memory=use_cuda)
            h_idx = h_raw[:idx_bytes].view(torch.int64).view(_INDEX_ROWS, width)
            h_hp = h_raw[idx_bytes:].view(torch.float32).view(_HPARAM_ROWS, width)
            h_idx_np = h_idx.numpy()
            h_idx_np[:] = static_index_rows
            h_hp_np = h_hp.numpy()

            self._host_raw.append(h_raw)
            self._host_idx.append(h_idx)
            self._host_idx_np.append(h_idx_np)
            self._host_grad_mv.append(memoryview(h_idx_np[_ROW_GRAD]))
            self._host_hp.append(h_hp)
            self._host_hp_np.append(h_hp_np)
            if use_cuda:
                d_raw = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
                self._dev_raw.append(d_raw)
                self._dev_idx.append(d_raw[:idx_bytes].view(torch.int64).view(_INDEX_ROWS, width))
                self._dev_hp.append(d_raw[idx_bytes:].view(torch.float32).view(_HPARAM_ROWS, width))
                self._events.append(torch.cuda.Event())
            else:
                self._dev_raw.append(h_raw)
                self._dev_idx.append(h_idx)
                self._dev_hp.append(h_hp)
                self._events.append(None)

    def acquire(self) -> tuple[int, np.ndarray, memoryview, np.ndarray]:
        slot = self._slot
        self._slot = (slot + 1) % _STAGING_SLOTS
        event = self._events[slot]
        if event is not None and not event.query():
            event.synchronize()
        return slot, self._host_idx_np[slot], self._host_grad_mv[slot], self._host_hp_np[slot]

    def device_views(self, slot: int) -> tuple[Tensor, Tensor]:
        return self._dev_idx[slot], self._dev_hp[slot]

    def host_views(self, slot: int) -> tuple[np.ndarray, np.ndarray]:
        return self._host_idx_np[slot], self._host_hp_np[slot]

    def sync_slot(self, slot: int) -> None:
        event = self._events[slot]
        if event is not None and not event.query():
            event.synchronize()

    def copy_to_device(self, slot: int) -> tuple[Tensor, Tensor]:
        if self._use_cuda:
            self._dev_raw[slot].copy_(self._host_raw[slot], non_blocking=True)
            return self._dev_idx[slot], self._dev_hp[slot]
        return self._host_idx[slot], self._host_hp[slot]

    def record(self, slot: int) -> None:
        event = self._events[slot]
        if event is not None:
            event.record()


@dataclass(slots=True)
class _LaunchChunk:
    """Immutable steady-state launch layout for up to ``MULTI_TENSOR_TABLE_SIZE`` bf16 CUDA tensors sharing one
    specialization. Holds no strong references to optimizer state or gradient tensors."""

    params: tuple[Tensor, ...]
    param_ids: tuple[int, ...]
    group_indices: tuple[int, ...]
    single_group_idx: int | None
    group_positions: tuple[tuple[int, np.ndarray], ...]
    entries: tuple[tuple[Tensor, int, int, int, int, int, int, bool], ...]
    is_dtensor: tuple[bool, ...]
    steps_scratch: list[int]
    param_indices_u64: np.ndarray
    num_programs: int
    norm_first_prog: Tensor
    norm_sq_buf: Tensor
    num_norm_programs: int
    device: torch.device
    device_index: int
    grad_dtype: torch.dtype
    grad_itemsize: int
    grad_shift: int
    grad_aligned: bool
    numel_divisible: bool
    specialization: dict[str, bool]
    staging: _StagingRing


@dataclass(slots=True)
class _EPBucketLayout:
    """Cached per-chunk bucket routing and optional register-level expert grad prescaling for one ``_StepPlan``."""

    key: tuple[int, float]
    bucket_ids: tuple[Tensor, ...]
    grad_pre_scales: tuple[Tensor | None, ...]
    bucket_sq_buf: Tensor
    has_other: bool


@dataclass(slots=True)
class _StepPlan:
    group_param_ids: tuple[tuple[int, ...], ...]
    chunks: tuple[_LaunchChunk, ...]
    inactive_bf16: tuple[Tensor, ...]
    empty_bf16: tuple[Tensor, ...]
    active_param_ids: frozenset[int]
    fused_params: list[Tensor]
    has_non_fused: bool
    all_plain_tensors: bool
    ep_bucket_layout: _EPBucketLayout | None = None


@dataclass(slots=True)
class _PreparedClipChunk:
    """Per-chunk staging state prepared during ``clip_grad_norm_``; holds only integer pointers, no tensor refs."""

    slot: int
    grad_ptrs: tuple[int, ...]
    uniform_step: bool
    expected_first_step: int
    grad_pre_scale: Tensor | None = None


@dataclass(slots=True)
class _PreparedClip:
    plan: _StepPlan
    hparam_sig: tuple[tuple[float, tuple[float, float], float, float], ...]
    chunks: tuple[_PreparedClipChunk, ...]
    expert_divisor: float = 1.0
    paired_handoff_armed: bool = False


class MultiTensorStepCache:
    """Caches static parameter/state metadata and pinned staging rings across ``AdamWBF16`` steps. Validates live
    gradient presence, pointers, dtypes and alignment on every step, and shares staged tables with deferred clipping."""

    def __init__(
        self,
        *,
        sr_key: int,
        blocks_per_program: int,
        step_hparams_fn: Callable[[dict, int], tuple[float, float, float, float, float, float]],
        launch_fn: Callable[..., None],
        norm_launch_fn: Callable[..., None] = _launch_norm_sq,
        prescaled_launch_fn: Callable[..., None] = _launch_prescaled_direct,
    ):
        self._sr_key = sr_key
        self._blocks_per_program = blocks_per_program
        self._per_program = SR_BLOCK_SIZE * blocks_per_program
        self._norm_per_program = SR_BLOCK_SIZE * _NORM_BLOCKS_PER_PROGRAM
        self._step_hparams_fn = step_hparams_fn
        self._launch_fn = launch_fn
        self._norm_launch_fn = norm_launch_fn
        self._prescaled_launch_fn = prescaled_launch_fn
        self._param_index_cache: dict[str, int] = {}
        self._plan: _StepPlan | None = None
        self._prepared_clip: _PreparedClip | None = None

    def invalidate(self) -> None:
        self._plan = None
        self._prepared_clip = None

    def clear_prepared_clip(self) -> None:
        self._prepared_clip = None

    def arm_paired_clip_step_handoff(self) -> bool:
        """Mark the freshly prepared clip tables as immediately paired with the next ``step()`` call."""
        prepared = self._prepared_clip
        if prepared is None or prepared.plan is not self._plan:
            return False
        prepared.paired_handoff_armed = True
        return True

    def clear_paired_clip_step_handoff(self) -> None:
        prepared = self._prepared_clip
        if prepared is not None:
            prepared.paired_handoff_armed = False

    def matches_active_params(self, params: list[Tensor]) -> bool:
        """Whether the cached plan covers every gradient-bearing parameter in ``params`` with no leftovers."""
        plan = self._plan
        if plan is None or plan.has_non_fused or not plan.chunks:
            return False
        active = plan.active_param_ids
        seen = 0
        for p in params:
            if p.grad is None:
                continue
            if id(p) not in active:
                return False
            seen += 1
        return seen == len(active)

    def prepare_and_grad_norm(self, param_groups: list[dict], state_map: dict) -> Tensor | None:
        """Compute the global L2 gradient norm via a single Triton kernel per chunk while pre-staging the index and
        hparam tables for the immediately following ``AdamWBF16.step()``. Returns ``None`` when the cached plan is not
        yet built or cannot cover every gradient (step 1, mixed dtypes, FSDP2 DTensors, or changed layout)."""
        self._prepared_clip = None
        plan = self._plan
        if plan is None or plan.has_non_fused or not plan.chunks or not plan.all_plain_tensors:
            return None
        if not _param_ids_match(param_groups, plan.group_param_ids):
            return None
        for p in plan.inactive_bf16:
            if p.grad is not None:
                return None
        for p in plan.empty_bf16:
            if p.grad is None or p.numel() != 0:
                return None

        prepared_chunks: list[_PreparedClipChunk] = []
        staged_work: list[tuple[_LaunchChunk, int, np.ndarray, np.ndarray, Tensor, bool, int]] = []
        for chunk in plan.chunks:
            slot, host_idx_np, host_grad_mv, host_hp_np = chunk.staging.acquire()
            validated = self._validate_and_fill_grads(chunk, state_map, host_grad_mv, step_delta=1)
            if validated is None:
                return None
            _base_p, base_g, _base_ea, _base_easq, uniform_step, next_first_step, grad_ptrs = validated
            prepared_chunks.append(_PreparedClipChunk(slot, grad_ptrs, uniform_step, next_first_step))
            staged_work.append((chunk, slot, host_idx_np, host_hp_np, base_g, uniform_step, next_first_step))

        hp_cache: dict[tuple[int, int], tuple[float, ...]] = {}
        seed_mix_cache: dict[int, int] = {}
        per_chunk_norms: list[Tensor] = []

        for chunk, slot, host_idx_np, host_hp_np, base_g, uniform_step, next_first_step in staged_work:
            self._fill_seeds_and_hparams(
                chunk, param_groups, host_idx_np, host_hp_np, uniform_step, next_first_step, hp_cache, seed_mix_cache
            )
            dev_idx, _dev_hp = chunk.staging.copy_to_device(slot)
            self._norm_launch_fn(
                base_g,
                chunk.norm_first_prog,
                dev_idx,
                len(chunk.params),
                chunk.norm_sq_buf,
                chunk.num_norm_programs,
                numel_divisible=chunk.numel_divisible,
                grad_aligned=chunk.grad_aligned,
            )
            chunk.staging.record(slot)
            per_chunk_norms.append(chunk.norm_sq_buf.sqrt().to(chunk.grad_dtype))

        self._prepared_clip = _PreparedClip(
            plan=plan,
            hparam_sig=_param_groups_signature(param_groups),
            chunks=tuple(prepared_chunks),
        )
        all_norms = per_chunk_norms[0] if len(per_chunk_norms) == 1 else torch.cat(per_chunk_norms)
        return torch.linalg.vector_norm(all_norms, 2.0)

    def prepare_and_ep_grad_norm_sq(
        self,
        param_groups: list[dict],
        state_map: dict,
        *,
        expert_param_ids: set[int],
        tp_sharded_plain_ids: set[int],
        has_device_mesh: bool,
        bucket_resolver: Callable[[Tensor, bool], int] | None,
        expert_divisor: float = 1.0,
    ) -> Tensor | None:
        """Compute per-bucket fp32 squared gradient norms across both plain EP tensors and FSDP2 DTensors in one
        Triton launch per chunk, pre-staging the index and hparam tables for ``AdamWBF16.step()``. When
        ``expert_divisor > 1``, applies ``1 / expert_divisor`` in registers to expert gradients during both the norm
        and the subsequent optimizer step, avoiding an in-place ``grad.div_(expert_divisor)`` writeback pass."""
        self._prepared_clip = None
        plan = self._plan
        if plan is None or plan.has_non_fused or not plan.chunks:
            return None
        if not _param_ids_match(param_groups, plan.group_param_ids):
            return None
        for p in plan.inactive_bf16:
            if p.grad is not None:
                return None
        for p in plan.empty_bf16:
            if p.grad is None or _fast_to_local(p).numel() != 0:
                return None

        prepared_chunks: list[_PreparedClipChunk] = []
        staged_work: list[tuple[_LaunchChunk, int, np.ndarray, np.ndarray, Tensor, bool, int]] = []
        for chunk in plan.chunks:
            slot, host_idx_np, host_grad_mv, host_hp_np = chunk.staging.acquire()
            validated = self._validate_and_fill_grads(chunk, state_map, host_grad_mv, step_delta=1, check_dtensor=True)
            if validated is None:
                return None
            _base_p, base_g, _base_ea, _base_easq, uniform_step, next_first_step, grad_ptrs = validated
            prepared_chunks.append(_PreparedClipChunk(slot, grad_ptrs, uniform_step, next_first_step))
            staged_work.append((chunk, slot, host_idx_np, host_hp_np, base_g, uniform_step, next_first_step))

        layout = self._resolve_ep_bucket_layout(
            plan,
            expert_param_ids=expert_param_ids,
            tp_sharded_plain_ids=tp_sharded_plain_ids,
            has_device_mesh=has_device_mesh,
            bucket_resolver=bucket_resolver,
            expert_divisor=expert_divisor,
        )

        hp_cache: dict[tuple[int, int], tuple[float, ...]] = {}
        seed_mix_cache: dict[int, int] = {}
        bucket_sq = layout.bucket_sq_buf
        bucket_sq.zero_()

        for idx_c, (chunk, slot, host_idx_np, host_hp_np, base_g, uniform_step, next_first_step) in enumerate(
            staged_work
        ):
            self._fill_seeds_and_hparams(
                chunk, param_groups, host_idx_np, host_hp_np, uniform_step, next_first_step, hp_cache, seed_mix_cache
            )
            dev_idx, _dev_hp = chunk.staging.copy_to_device(slot)
            pre_scale = layout.grad_pre_scales[idx_c]
            prepared_chunks[idx_c].grad_pre_scale = pre_scale
            self._norm_launch_fn(
                base_g,
                chunk.norm_first_prog,
                dev_idx,
                len(chunk.params),
                chunk.norm_sq_buf,
                chunk.num_norm_programs,
                numel_divisible=chunk.numel_divisible,
                grad_aligned=chunk.grad_aligned,
                grad_pre_scale=pre_scale,
            )
            chunk.staging.record(slot)
            bucket_sq.index_add_(0, layout.bucket_ids[idx_c], chunk.norm_sq_buf)

        self._prepared_clip = _PreparedClip(
            plan=plan,
            hparam_sig=_param_groups_signature(param_groups),
            chunks=tuple(prepared_chunks),
            expert_divisor=expert_divisor,
        )
        return bucket_sq

    def step_fused_bf16(
        self,
        param_groups: list[dict],
        state_map: dict,
        grad_scale: Tensor | None,
        skip: Tensor | None,
        pending_expert_div: tuple[set[int], float] | None = None,
    ) -> tuple[list[Tensor], bool]:
        """Run every eligible CUDA bf16 parameter through cached multi-tensor launches. Returns
        ``(fused_params, has_non_fused)`` where ``has_non_fused`` flags whether any fp32 or non-CUDA parameter
        remains for the caller's standard loop."""
        prepared = self._prepared_clip
        self._prepared_clip = None
        plan = self._plan
        expected_div = 1.0 if pending_expert_div is None else pending_expert_div[1]
        if (
            prepared is not None
            and plan is prepared.plan
            and prepared.expert_divisor == expected_div
            and self._try_run_prepared(prepared, param_groups, state_map, grad_scale, skip)
        ):
            return plan.fused_params, plan.has_non_fused

        # Safety net: if the prepared prescaled path fell back, apply any deferred expert division in place now.
        if pending_expert_div is not None:
            expert_ids, divisor = pending_expert_div
            for group in param_groups:
                for p in group["params"]:
                    if id(p) in expert_ids and p.grad is not None:
                        _fast_to_local(p.grad).div_(divisor)

        if plan is not None and self._try_run_plan(plan, param_groups, state_map, grad_scale, skip):
            return plan.fused_params, plan.has_non_fused

        plan = self._build_plan(param_groups, state_map)
        if plan.chunks:
            ran = self._try_run_plan(plan, param_groups, state_map, grad_scale, skip)
            if not ran:
                raise RuntimeError("MultiTensorStepCache freshly built plan failed immediate validation")
        self._plan = plan
        return plan.fused_params, plan.has_non_fused

    def _resolve_ep_bucket_layout(
        self,
        plan: _StepPlan,
        *,
        expert_param_ids: set[int],
        tp_sharded_plain_ids: set[int],
        has_device_mesh: bool,
        bucket_resolver: Callable[[Tensor, bool], int] | None,
        expert_divisor: float,
    ) -> _EPBucketLayout:
        key = (id(expert_param_ids), expert_divisor)
        cached = plan.ep_bucket_layout
        if cached is not None and cached.key == key:
            return cached

        bucket_ids_list: list[Tensor] = []
        pre_scales_list: list[Tensor | None] = []
        inv_div = float(1.0 / expert_divisor) if expert_divisor > 1.0 else 1.0
        first_dev = plan.chunks[0].norm_sq_buf.device
        has_other = False

        for chunk in plan.chunks:
            b_ids: list[int] = []
            has_expert_in_chunk = False
            scales: list[float] = []
            for p, pid, is_dt in zip(chunk.params, chunk.param_ids, chunk.is_dtensor, strict=True):
                tp_disjoint = pid in tp_sharded_plain_ids
                if pid in expert_param_ids:
                    bucket = _BUCKET_EXPERT
                    has_expert_in_chunk = True
                    scales.append(inv_div)
                elif is_dt and not has_device_mesh:
                    bucket = _BUCKET_FSDP_FULL
                    scales.append(1.0)
                elif is_dt or tp_disjoint:
                    assert bucket_resolver is not None and p.grad is not None
                    bucket = bucket_resolver(p.grad, tp_disjoint)
                    scales.append(1.0)
                else:
                    bucket = _BUCKET_OTHER
                    has_other = True
                    scales.append(1.0)
                b_ids.append(bucket)
            norm_dev = chunk.norm_sq_buf.device
            bucket_ids_list.append(torch.tensor(b_ids, dtype=torch.int64, device=norm_dev))
            if expert_divisor > 1.0 and has_expert_in_chunk:
                pre_scales_list.append(torch.tensor(scales, dtype=torch.float32, device=norm_dev))
            else:
                pre_scales_list.append(None)

        layout = _EPBucketLayout(
            key=key,
            bucket_ids=tuple(bucket_ids_list),
            grad_pre_scales=tuple(pre_scales_list),
            bucket_sq_buf=torch.zeros((_NUM_BUCKETS,), dtype=torch.float32, device=first_dev),
            has_other=has_other,
        )
        plan.ep_bucket_layout = layout
        return layout

    def _param_index(self, name: str) -> int:
        idx = self._param_index_cache.get(name)
        if idx is None:
            idx = sr_param_index(name)
            self._param_index_cache[name] = idx
        return idx

    def _build_plan(self, param_groups: list[dict], state_map: dict) -> _StepPlan:
        group_param_ids = tuple(tuple(map(id, g["params"])) for g in param_groups)
        inactive_bf16: list[Tensor] = []
        empty_bf16: list[Tensor] = []
        active_ids: list[int] = []
        fused_params: list[Tensor] = []
        has_non_fused = False
        all_plain_tensors = True

        # Bucket active CUDA bf16 tensors by their launch specialization key, preserving parameter iteration order.
        buckets: dict[tuple, list[tuple[Tensor, int, str, Tensor, Tensor, Tensor, Tensor, bool]]] = defaultdict(list)

        for g_idx, group in enumerate(param_groups):
            for p, name in zip(group["params"], group["param_names"], strict=True):
                if p.dtype != torch.bfloat16 or not p.is_cuda:
                    has_non_fused = True
                    continue
                grad = p.grad
                if grad is None:
                    inactive_bf16.append(p)
                    continue
                fused_params.append(p)
                active_ids.append(id(p))
                p_local = _fast_to_local(p)
                n = p_local.numel()
                if not n:
                    empty_bf16.append(p)
                    continue
                st = state_map[p]
                ea_raw = st["exp_avg"]
                easq_raw = st["exp_avg_sq"]
                g_local = _fast_to_local(grad)
                ea_local = _fast_to_local(ea_raw)
                easq_local = _fast_to_local(easq_raw)
                is_dt = isinstance(grad, DTensor)
                if p_local is not p or g_local is not grad or ea_local is not ea_raw or easq_local is not easq_raw:
                    all_plain_tensors = False
                divisible = (
                    (n & (_DIVISIBILITY_BYTES - 1)) == 0,
                    (p_local.data_ptr() & (_DIVISIBILITY_BYTES - 1)) == 0,
                    (g_local.data_ptr() & (_DIVISIBILITY_BYTES - 1)) == 0,
                    (ea_local.data_ptr() & (_DIVISIBILITY_BYTES - 1)) == 0,
                    (easq_local.data_ptr() & (_DIVISIBILITY_BYTES - 1)) == 0,
                )
                key = (
                    (p_local.device, p_local.dtype),
                    (g_local.device, g_local.dtype),
                    (ea_local.device, ea_local.dtype),
                    (easq_local.device, easq_local.dtype),
                    divisible,
                )
                buckets[key].append((p, g_idx, name, p_local, g_local, ea_local, easq_local, is_dt))

        chunks: list[_LaunchChunk] = []
        for key, items in buckets.items():
            divisible = key[4]
            spec = dict(zip(_DIVISIBILITY_FLAGS, divisible, strict=True))
            grad_dtype = key[1][1]
            grad_aligned = divisible[2]
            numel_divisible = divisible[0]
            device = key[0][0]
            for start in range(0, len(items), MULTI_TENSOR_TABLE_SIZE):
                sub = items[start : start + MULTI_TENSOR_TABLE_SIZE]
                chunks.append(
                    self._make_chunk(sub, state_map, device, grad_dtype, grad_aligned, numel_divisible, spec)
                )

        return _StepPlan(
            group_param_ids=group_param_ids,
            chunks=tuple(chunks),
            inactive_bf16=tuple(inactive_bf16),
            empty_bf16=tuple(empty_bf16),
            active_param_ids=frozenset(active_ids),
            fused_params=fused_params,
            has_non_fused=has_non_fused,
            all_plain_tensors=all_plain_tensors,
        )

    def _make_chunk(
        self,
        items: list[tuple[Tensor, int, str, Tensor, Tensor, Tensor, Tensor, bool]],
        state_map: dict,
        device: torch.device,
        grad_dtype: torch.dtype,
        grad_aligned: bool,
        numel_divisible: bool,
        spec: dict[str, bool],
    ) -> _LaunchChunk:
        count = len(items)
        base_p_ptr = items[0][3].data_ptr()
        base_ea_ptr = items[0][5].data_ptr()
        base_easq_ptr = items[0][6].data_ptr()
        p_size = items[0][3].element_size()
        p_shift = p_size.bit_length() - 1
        grad_itemsize = items[0][4].element_size()
        grad_shift = grad_itemsize.bit_length() - 1
        device_index = items[0][3].get_device()

        static_rows = np.zeros((_INDEX_ROWS, count), dtype=np.int64)
        norm_first_rows = np.zeros(count, dtype=np.int64)
        params: list[Tensor] = []
        param_ids: list[int] = []
        group_indices: list[int] = []
        entries: list[tuple[Tensor, int, int, int, int, int, int, bool]] = []
        is_dtensor: list[bool] = []
        param_indices_u64 = np.empty(count, dtype=np.uint64)

        num_programs = 0
        num_norm_programs = 0
        per_program = self._per_program
        norm_per_program = self._norm_per_program
        by_group: dict[int, list[int]] = defaultdict(list)

        for i, (p, g_idx, name, p_local, _g_local, ea_local, easq_local, is_dt) in enumerate(items):
            n = p_local.numel()
            p_off = _byte_offset_to_elements(p_local, base_p_ptr, p_size, p_shift, n)
            ea_off = _byte_offset_to_elements(ea_local, base_ea_ptr, p_size, p_shift, n)
            easq_off = _byte_offset_to_elements(easq_local, base_easq_ptr, p_size, p_shift, n)

            static_rows[_ROW_FIRST_PROGRAM, i] = num_programs
            static_rows[_ROW_NUMEL, i] = n
            static_rows[_ROW_P, i] = p_off
            static_rows[_ROW_EA, i] = ea_off
            static_rows[_ROW_EASQ, i] = easq_off
            num_programs += (n + per_program - 1) // per_program

            norm_first_rows[i] = num_norm_programs
            num_norm_programs += (n + norm_per_program - 1) // norm_per_program

            st = state_map[p]
            params.append(p)
            param_ids.append(id(p))
            group_indices.append(g_idx)
            by_group[g_idx].append(i)
            entries.append(
                (
                    p,
                    p_local.data_ptr(),
                    id(st["exp_avg"]),
                    ea_local.data_ptr(),
                    id(st["exp_avg_sq"]),
                    easq_local.data_ptr(),
                    n,
                    is_dt,
                )
            )
            is_dtensor.append(is_dt)
            param_indices_u64[i] = self._param_index(name)

        distinct_groups = list(by_group.keys())
        single_group_idx = distinct_groups[0] if len(distinct_groups) == 1 else None
        group_positions = tuple((gi, np.asarray(pos, dtype=np.intp)) for gi, pos in by_group.items())
        staging = _StagingRing(device, count, static_rows)
        use_cuda = device.type == "cuda" and torch.cuda.is_available()
        norm_dev = device if use_cuda else torch.device("cpu")
        norm_first_prog = torch.from_numpy(norm_first_rows.copy()).to(norm_dev)
        norm_sq_buf = torch.empty((count,), dtype=torch.float32, device=norm_dev)

        return _LaunchChunk(
            params=tuple(params),
            param_ids=tuple(param_ids),
            group_indices=tuple(group_indices),
            single_group_idx=single_group_idx,
            group_positions=group_positions,
            entries=tuple(entries),
            is_dtensor=tuple(is_dtensor),
            steps_scratch=[0] * count,
            param_indices_u64=param_indices_u64,
            num_programs=num_programs,
            norm_first_prog=norm_first_prog,
            norm_sq_buf=norm_sq_buf,
            num_norm_programs=num_norm_programs,
            device=device,
            device_index=device_index,
            grad_dtype=grad_dtype,
            grad_itemsize=grad_itemsize,
            grad_shift=grad_shift,
            grad_aligned=grad_aligned,
            numel_divisible=numel_divisible,
            specialization=spec,
            staging=staging,
        )

    def _try_run_prepared(
        self,
        prepared: _PreparedClip,
        param_groups: list[dict],
        state_map: dict,
        grad_scale: Tensor | None,
        skip: Tensor | None,
    ) -> bool:
        """Consume the staging slot already filled and copied during ``clip_grad_norm_``, verifying live pointers
        (plain tensors and FSDP2 DTensors alike), step counts (which ``settle_step(skipped=True)`` can roll back
        between clip and step), and hyperparameters."""
        plan = prepared.plan
        if (
            prepared.paired_handoff_armed
            and ep_step_fast_enabled()
            and self._try_run_prepared_paired(prepared, param_groups, state_map, grad_scale, skip)
        ):
            return True
        if not _param_ids_match(param_groups, plan.group_param_ids):
            return False
        for p in plan.inactive_bf16:
            if p.grad is not None:
                return False
        for p in plan.empty_bf16:
            if p.grad is None or _fast_to_local(p).numel() != 0:
                return False

        hparam_sig_ok = _param_groups_signature(param_groups) == prepared.hparam_sig
        state_get = state_map.get
        dtensor_type = DTensor
        tensor_type = Tensor
        param_type = nn.Parameter
        local_fn = to_local
        verified: list[tuple[_LaunchChunk, int, Tensor, Tensor, Tensor, Tensor, bool, int, bool, Tensor | None]] = []

        for chunk, pchunk in zip(plan.chunks, prepared.chunks, strict=True):
            steps = chunk.steps_scratch
            first_step = -1
            uniform_step = True
            base_p = base_g = base_ea = base_easq = None

            for i, ((p, p_ptr, ea_id, ea_ptr, easq_id, easq_ptr, expected_n, _exp_dt), g_ptr_exp) in enumerate(
                zip(chunk.entries, pchunk.grad_ptrs, strict=True)
            ):
                g = p.grad
                if g is None:
                    return False
                gt = type(g)
                g_loc = (
                    g._local_tensor
                    if gt is dtensor_type
                    else (g if (gt is tensor_type or gt is param_type) else local_fn(g))
                )
                if g_loc.data_ptr() != g_ptr_exp or g_loc.numel() != expected_n or not g_loc.is_contiguous():
                    return False
                st = state_get(p)
                if st is None:
                    return False
                ea_raw = st["exp_avg"]
                easq_raw = st["exp_avg_sq"]
                if id(ea_raw) != ea_id or id(easq_raw) != easq_id:
                    return False
                pt = type(p)
                p_loc = (
                    p._local_tensor
                    if pt is dtensor_type
                    else (p if (pt is tensor_type or pt is param_type) else local_fn(p))
                )
                eat = type(ea_raw)
                ea_loc = (
                    ea_raw._local_tensor
                    if eat is dtensor_type
                    else (ea_raw if (eat is tensor_type or eat is param_type) else local_fn(ea_raw))
                )
                easqt = type(easq_raw)
                easq_loc = (
                    easq_raw._local_tensor
                    if easqt is dtensor_type
                    else (easq_raw if (easqt is tensor_type or easqt is param_type) else local_fn(easq_raw))
                )
                if p_loc.data_ptr() != p_ptr or ea_loc.data_ptr() != ea_ptr or easq_loc.data_ptr() != easq_ptr:
                    return False
                if i == 0:
                    base_p, base_g, base_ea, base_easq = p_loc, g_loc, ea_loc, easq_loc
                step_i = st["step"]
                steps[i] = step_i
                if i == 0:
                    first_step = step_i
                elif step_i != first_step:
                    uniform_step = False

            assert base_p is not None and base_g is not None and base_ea is not None and base_easq is not None
            needs_refresh = not (
                hparam_sig_ok and uniform_step and pchunk.uniform_step and first_step == pchunk.expected_first_step
            )
            verified.append(
                (
                    chunk,
                    pchunk.slot,
                    base_p,
                    base_g,
                    base_ea,
                    base_easq,
                    uniform_step,
                    first_step,
                    needs_refresh,
                    pchunk.grad_pre_scale,
                )
            )

        self._launch_prepared_chunks(verified, param_groups, grad_scale, skip)
        return True

    def _launch_prepared_chunks(
        self,
        verified: list[tuple[_LaunchChunk, int, Tensor, Tensor, Tensor, Tensor, bool, int, bool, Tensor | None]],
        param_groups: list[dict],
        grad_scale: Tensor | None,
        skip: Tensor | None,
    ) -> None:
        hp_cache: dict[tuple[int, int], tuple[float, ...]] = {}
        seed_mix_cache: dict[int, int] = {}

        for (
            chunk,
            slot,
            base_p,
            base_g,
            base_ea,
            base_easq,
            uniform_step,
            first_step,
            needs_refresh,
            grad_pre_scale,
        ) in verified:
            if needs_refresh:
                # Re-sync the slot's norm event before touching pinned host memory, then refresh only seeds + hparams.
                chunk.staging.sync_slot(slot)
                host_idx_np, host_hp_np = chunk.staging.host_views(slot)
                self._fill_seeds_and_hparams(
                    chunk, param_groups, host_idx_np, host_hp_np, uniform_step, first_step, hp_cache, seed_mix_cache
                )
                dev_idx, dev_hp = chunk.staging.copy_to_device(slot)
            else:
                dev_idx, dev_hp = chunk.staging.device_views(slot)

            if grad_pre_scale is not None:
                self._prescaled_launch_fn(
                    base_p,
                    base_g,
                    base_ea,
                    base_easq,
                    dev_idx,
                    dev_hp,
                    grad_pre_scale,
                    len(chunk.params),
                    chunk.num_programs,
                    grad_scale,
                    skip,
                    MULTI_TENSOR_TABLE_SIZE,
                    MULTI_TENSOR_MAX_REGISTERS,
                    self._blocks_per_program,
                    chunk.specialization,
                )
            else:
                self._launch_fn(
                    base_p,
                    base_g,
                    base_ea,
                    base_easq,
                    dev_idx,
                    dev_hp,
                    len(chunk.params),
                    chunk.num_programs,
                    grad_scale,
                    skip,
                    MULTI_TENSOR_TABLE_SIZE,
                    MULTI_TENSOR_MAX_REGISTERS,
                    chunk.specialization,
                )
            chunk.staging.record(slot)

    def _try_run_prepared_paired(
        self,
        prepared: _PreparedClip,
        param_groups: list[dict],
        state_map: dict,
        grad_scale: Tensor | None,
        skip: Tensor | None,
    ) -> bool:
        """O(chunks) fast handoff when ``step()`` executes immediately after ``ep_fast_clip_grad_norm_`` in the
        trainer loop. Verifies group counts, uniform step counts, and boundary pointers; any mismatch returns
        ``False`` so the full per-tensor validation runs."""
        plan = prepared.plan
        if len(param_groups) != len(plan.group_param_ids):
            return False
        for g, exp in zip(param_groups, plan.group_param_ids, strict=True):
            if len(g["params"]) != len(exp):
                return False
        if plan.inactive_bf16 or plan.empty_bf16:
            return False

        hparam_sig_ok = _param_groups_signature(param_groups) == prepared.hparam_sig
        verified: list[tuple[_LaunchChunk, int, Tensor, Tensor, Tensor, Tensor, bool, int, bool, Tensor | None]] = []

        for chunk, pchunk in zip(plan.chunks, prepared.chunks, strict=True):
            if not pchunk.uniform_step or not chunk.entries:
                return False
            p0, p0_ptr, ea0_id, ea0_ptr, easq0_id, easq0_ptr, _n0, _dt0 = chunk.entries[0]
            g0 = p0.grad
            if g0 is None:
                return False
            st0 = state_map.get(p0)
            if st0 is None:
                return False
            ea0_raw = st0["exp_avg"]
            easq0_raw = st0["exp_avg_sq"]
            if id(ea0_raw) != ea0_id or id(easq0_raw) != easq0_id:
                return False
            base_p = _fast_to_local(p0)
            base_g = _fast_to_local(g0)
            base_ea = _fast_to_local(ea0_raw)
            base_easq = _fast_to_local(easq0_raw)
            if (
                base_p.data_ptr() != p0_ptr
                or base_g.data_ptr() != pchunk.grad_ptrs[0]
                or base_ea.data_ptr() != ea0_ptr
                or base_easq.data_ptr() != easq0_ptr
            ):
                return False
            step0 = st0["step"]
            if len(chunk.entries) > 1:
                pl = chunk.entries[-1][0]
                gl = pl.grad
                stl = state_map.get(pl)
                if (
                    gl is None
                    or stl is None
                    or stl["step"] != step0
                    or _fast_to_local(gl).data_ptr() != pchunk.grad_ptrs[-1]
                ):
                    return False
            needs_refresh = not (hparam_sig_ok and step0 == pchunk.expected_first_step)
            verified.append(
                (
                    chunk,
                    pchunk.slot,
                    base_p,
                    base_g,
                    base_ea,
                    base_easq,
                    True,
                    step0,
                    needs_refresh,
                    pchunk.grad_pre_scale,
                )
            )

        self._launch_prepared_chunks(verified, param_groups, grad_scale, skip)
        return True

    def _try_run_plan(
        self,
        plan: _StepPlan,
        param_groups: list[dict],
        state_map: dict,
        grad_scale: Tensor | None,
        skip: Tensor | None,
    ) -> bool:
        if not _param_ids_match(param_groups, plan.group_param_ids):
            return False
        for p in plan.inactive_bf16:
            if p.grad is not None:
                return False
        for p in plan.empty_bf16:
            if p.grad is None or _fast_to_local(p).numel() != 0:
                return False

        # Validate every chunk and write fresh grad offsets directly into its acquired ring slot before launching any.
        prepared: list[
            tuple[_LaunchChunk, int, np.ndarray, np.ndarray, Tensor, Tensor, Tensor, Tensor, bool, int]
        ] = []
        for chunk in plan.chunks:
            slot, host_idx_np, host_grad_mv, host_hp_np = chunk.staging.acquire()
            validated = self._validate_and_fill_grads(chunk, state_map, host_grad_mv, step_delta=0)
            if validated is None:
                return False
            base_p, base_g, base_ea, base_easq, uniform_step, first_step, _grad_ptrs = validated
            prepared.append(
                (chunk, slot, host_idx_np, host_hp_np, base_p, base_g, base_ea, base_easq, uniform_step, first_step)
            )

        hp_cache: dict[tuple[int, int], tuple[float, ...]] = {}
        seed_mix_cache: dict[int, int] = {}

        for (
            chunk,
            slot,
            host_idx_np,
            host_hp_np,
            base_p,
            base_g,
            base_ea,
            base_easq,
            uniform_step,
            first_step,
        ) in prepared:
            self._fill_seeds_and_hparams(
                chunk, param_groups, host_idx_np, host_hp_np, uniform_step, first_step, hp_cache, seed_mix_cache
            )
            dev_idx, dev_hp = chunk.staging.copy_to_device(slot)
            self._launch_fn(
                base_p,
                base_g,
                base_ea,
                base_easq,
                dev_idx,
                dev_hp,
                len(chunk.params),
                chunk.num_programs,
                grad_scale,
                skip,
                MULTI_TENSOR_TABLE_SIZE,
                MULTI_TENSOR_MAX_REGISTERS,
                chunk.specialization,
            )
            chunk.staging.record(slot)
        return True

    def _fill_seeds_and_hparams(
        self,
        chunk: _LaunchChunk,
        param_groups: list[dict],
        host_idx_np: np.ndarray,
        host_hp_np: np.ndarray,
        uniform_step: bool,
        first_step: int,
        hp_cache: dict[tuple[int, int], tuple[float, ...]],
        seed_mix_cache: dict[int, int],
    ) -> None:
        n = len(chunk.params)
        if uniform_step:
            step_mixed = seed_mix_cache.get(first_step)
            if step_mixed is None:
                step_mixed = _splitmix64_scalar(self._sr_key ^ first_step)
                seed_mix_cache[first_step] = step_mixed
            host_idx_np[_ROW_SEED] = _splitmix64_seeds(step_mixed, chunk.param_indices_u64)
        else:
            seeds_row = host_idx_np[_ROW_SEED]
            p_indices = chunk.param_indices_u64
            steps = chunk.steps_scratch
            for i in range(n):
                s = steps[i]
                step_mixed = seed_mix_cache.get(s)
                if step_mixed is None:
                    step_mixed = _splitmix64_scalar(self._sr_key ^ s)
                    seed_mix_cache[s] = step_mixed
                seeds_row[i] = _splitmix64_scalar(step_mixed ^ int(p_indices[i])) & 0x3FFFFFFF

        if uniform_step and chunk.single_group_idx is not None:
            hp = self._cached_hparams(hp_cache, param_groups, chunk.single_group_idx, first_step)
            for row_i in range(_HPARAM_ROWS):
                host_hp_np[row_i].fill(hp[row_i])
        elif uniform_step:
            for gi, pos in chunk.group_positions:
                hp = self._cached_hparams(hp_cache, param_groups, gi, first_step)
                for row_i in range(_HPARAM_ROWS):
                    host_hp_np[row_i, pos] = hp[row_i]
        else:
            g_indices = chunk.group_indices
            steps = chunk.steps_scratch
            for i in range(n):
                hp = self._cached_hparams(hp_cache, param_groups, g_indices[i], steps[i])
                for row_i in range(_HPARAM_ROWS):
                    host_hp_np[row_i, i] = hp[row_i]

    def _validate_and_fill_grads(
        self,
        chunk: _LaunchChunk,
        state_map: dict,
        host_grad_mv: memoryview,
        *,
        step_delta: int,
        check_dtensor: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, bool, int, tuple[int, ...]] | None:
        entries = chunk.entries
        steps = chunk.steps_scratch
        grad_dtype = chunk.grad_dtype
        grad_mask = chunk.grad_itemsize - 1
        grad_shift = chunk.grad_shift
        grad_aligned = chunk.grad_aligned
        device_index = chunk.device_index

        dtensor_type = DTensor
        tensor_type = Tensor
        param_type = nn.Parameter
        local_fn = to_local
        state_get = state_map.get

        grad_ptrs: list[int] = [0] * len(entries)
        base_p = base_g = base_ea = base_easq = None
        base_g_ptr = 0
        first_step = -1
        uniform_step = True

        for i, (p, p_ptr, ea_id, ea_ptr, easq_id, easq_ptr, expected_n, exp_dt) in enumerate(entries):
            g = p.grad
            if g is None:
                return None
            st = state_get(p)
            if st is None:
                return None
            ea_raw = st["exp_avg"]
            easq_raw = st["exp_avg_sq"]
            if id(ea_raw) != ea_id or id(easq_raw) != easq_id:
                return None

            pt = type(p)
            p_loc = (
                p._local_tensor
                if pt is dtensor_type
                else (p if (pt is tensor_type or pt is param_type) else local_fn(p))
            )
            eat = type(ea_raw)
            ea_loc = (
                ea_raw._local_tensor
                if eat is dtensor_type
                else (ea_raw if (eat is tensor_type or eat is param_type) else local_fn(ea_raw))
            )
            easqt = type(easq_raw)
            easq_loc = (
                easq_raw._local_tensor
                if easqt is dtensor_type
                else (easq_raw if (easqt is tensor_type or easqt is param_type) else local_fn(easq_raw))
            )
            if p_loc.data_ptr() != p_ptr or ea_loc.data_ptr() != ea_ptr or easq_loc.data_ptr() != easq_ptr:
                return None

            gt = type(g)
            if gt is dtensor_type:
                g_loc = g._local_tensor
                g_is_dt = True
            elif gt is tensor_type or gt is param_type:
                g_loc = g
                g_is_dt = False
            else:
                g_loc = local_fn(g)
                g_is_dt = isinstance(g, dtensor_type)
            if check_dtensor and (g_is_dt != exp_dt):
                return None
            g_ptr = g_loc.data_ptr()
            if (
                g_loc.dtype is not grad_dtype
                or g_loc.get_device() != device_index
                or ((g_ptr & (_DIVISIBILITY_BYTES - 1)) == 0) != grad_aligned
            ):
                return None

            if g_loc.numel() != expected_n or not g_loc.is_contiguous():
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(g_loc.shape)} "
                    f"tensor with strides {g_loc.stride()} at byte offset {g_ptr - base_g_ptr} beside a "
                    f"{expected_n}-element parameter"
                )

            grad_ptrs[i] = g_ptr
            if i == 0:
                base_p, base_g, base_ea, base_easq = p_loc, g_loc, ea_loc, easq_loc
                base_g_ptr = g_ptr
                host_grad_mv[0] = 0
            else:
                byte_off = g_ptr - base_g_ptr
                if byte_off & grad_mask:
                    raise ValueError(
                        f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(g_loc.shape)} "
                        f"tensor with strides {g_loc.stride()} at byte offset {byte_off} beside a "
                        f"{expected_n}-element parameter"
                    )
                host_grad_mv[i] = byte_off >> grad_shift

            step_i = st["step"] + step_delta
            steps[i] = step_i
            if i == 0:
                first_step = step_i
            elif step_i != first_step:
                uniform_step = False

        assert base_p is not None and base_g is not None and base_ea is not None and base_easq is not None
        return base_p, base_g, base_ea, base_easq, uniform_step, first_step, tuple(grad_ptrs)

    def _cached_hparams(
        self,
        cache: dict[tuple[int, int], tuple[float, ...]],
        param_groups: list[dict],
        group_idx: int,
        step: int,
    ) -> tuple[float, ...]:
        key = (group_idx, step)
        hp = cache.get(key)
        if hp is None:
            group = param_groups[group_idx]
            beta1, beta2 = group["betas"]
            hp = (*self._step_hparams_fn(group, step), 1.0 - beta1, 1.0 - beta2)
            cache[key] = hp
        return hp


def _unwrap_multi_tensor_optimizer(trainer):
    """Unwrap ``AdamWBF16`` when its multi-tensor cache is active, else ``None``."""
    optimizer = getattr(trainer, "optimizer", None)
    optimizer = getattr(optimizer, "optimizer", optimizer)
    cache = getattr(optimizer, "_multi_tensor_cache", None)
    if optimizer is None or cache is None or not hasattr(optimizer, "defer_grad_scale"):
        return None
    return optimizer


def arm_paired_clip_step_handoff(trainer) -> bool:
    """Arm the single-use O(chunks) clip-to-step handoff on ``trainer``'s multi-tensor ``AdamWBF16`` cache."""
    optimizer = _unwrap_multi_tensor_optimizer(trainer)
    if optimizer is None:
        return False
    return optimizer._multi_tensor_cache.arm_paired_clip_step_handoff()


def _deferring_multi_tensor_optimizer(trainer, params: list[Tensor]):
    """The unwrapped ``AdamWBF16`` optimizer when its multi-tensor cache is active and its gradient-bearing
    parameters match ``params`` exactly, else ``None``."""
    optimizer = _unwrap_multi_tensor_optimizer(trainer)
    if optimizer is None:
        return None
    cache: MultiTensorStepCache = optimizer._multi_tensor_cache
    if cache._plan is not None and not cache._plan.has_non_fused and cache._plan.chunks:
        return optimizer if cache.matches_active_params(params) else None
    clipped = {id(p) for p in params if p.grad is not None}
    if not clipped:
        return None
    stepped = {id(p) for g in optimizer.param_groups for p in g["params"] if p.grad is not None}
    return optimizer if clipped == stepped else None


def _resolve_fsdp_shard_group(trainer, expert_ids: set[int]):
    """Resolve the FSDP2 shard group matching ``GradientClippingMixin._compute_global_grad_norm``."""
    top_model = trainer._top_level_model()
    sharded = next(
        (p for p in top_model.parameters() if id(p) not in expert_ids and isinstance(p, DTensor)),
        None,
    )
    if sharded is None:
        return getattr(trainer, "_pp_stage_group", None)
    return trainer._fsdp_shard_group(sharded.device_mesh)


def _reduce_ep_bucket_norm_sq(
    trainer, bucket_sq: Tensor, expert_ids: set[int], fsdp_group_cache: list, *, has_other: bool = True
) -> Tensor:
    """COLLECTIVE. Reduce per-bucket squared norms across the exact groups ``GradientClippingMixin`` uses, fusing
    ``fsdp_full`` and ``expert`` into one all-reduce when both span the same ranks (single-node EP8)."""
    device_mesh = getattr(trainer, "_device_mesh", None)
    fsdp_wrapped = getattr(trainer, "_fsdp_wrapped", False)
    ep_cfg = getattr(trainer, "_ep_config", None)
    pp_chain_group = getattr(trainer, "_pp_chain_group", None)

    if (
        device_mesh is None
        and fsdp_wrapped
        and ep_cfg is not None
        and getattr(ep_cfg, "expert_tp_size", 1) <= 1
        and getattr(ep_cfg, "dispatch_ep_group", None) is not None
    ):
        if not fsdp_group_cache:
            fsdp_group = _resolve_fsdp_shard_group(trainer, expert_ids)
            fsdp_group_cache.append((fsdp_group, _same_process_group(fsdp_group, ep_cfg.dispatch_ep_group)))
        fsdp_group, fused_same_group = fsdp_group_cache[0]
        if fused_same_group:
            shared_sq = bucket_sq[_BUCKET_FSDP_FULL] + bucket_sq[_BUCKET_EXPERT]
            dist.all_reduce(shared_sq, op=dist.ReduceOp.SUM, group=fsdp_group)
            total_norm_sq = bucket_sq[_BUCKET_OTHER] + shared_sq if has_other else shared_sq
            if pp_chain_group is not None:
                dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=pp_chain_group)
            return total_norm_sq

    total_norm_sq = bucket_sq[_BUCKET_OTHER]
    if device_mesh is not None:
        total_norm_sq = total_norm_sq + trainer._reduce_shard_norm_buckets(
            bucket_sq[_BUCKET_TP1D].clone(),
            bucket_sq[_BUCKET_TP2D].clone(),
            bucket_sq[_BUCKET_DP].clone(),
        )
    elif fsdp_wrapped:
        if not fsdp_group_cache:
            fsdp_group = _resolve_fsdp_shard_group(trainer, expert_ids)
            fsdp_group_cache.append((fsdp_group, False))
        fsdp_group = fsdp_group_cache[0][0]
        fsdp_sq = bucket_sq[_BUCKET_FSDP_FULL].clone()
        dist.all_reduce(fsdp_sq, op=dist.ReduceOp.SUM, group=fsdp_group)
        total_norm_sq = total_norm_sq + fsdp_sq

    if ep_cfg is not None:
        expert_sq = bucket_sq[_BUCKET_EXPERT].clone()
        if getattr(ep_cfg, "expert_tp_size", 1) > 1 and getattr(ep_cfg, "expert_tp_group", None) is not None:
            dist.all_reduce(expert_sq, op=dist.ReduceOp.SUM, group=ep_cfg.expert_tp_group)
        if getattr(ep_cfg, "dispatch_ep_group", None) is not None:
            dist.all_reduce(expert_sq, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
        total_norm_sq = total_norm_sq + expert_sq

    if pp_chain_group is not None:
        dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=pp_chain_group)
    return total_norm_sq


def _install_ep_fast_clip_grad_norm(trainer, accelerator, current: Callable) -> bool:
    """Wrap an EP trainer's ``clip_grad_norm_`` so steady-state steps compute global L2 norm through the staged
    multi-tensor table (one launch across both expert and FSDP2 shards, fused single-node all-reduce) and fuse
    single-group EP ``grad.div_(expert_divisor)`` in registers."""
    fsdp_group_cache: list = []
    verified_static_tuple: list[tuple[int, int, int]] = []

    def ep_fast_clip_grad_norm_(parameters, max_norm: float, norm_type: float = 2.0) -> Tensor:
        if norm_type != 2 or getattr(accelerator, "scaler", None) is not None:
            return current(parameters, max_norm, norm_type=norm_type)

        raw_params = parameters.parameters() if hasattr(parameters, "parameters") else parameters
        optimizer = _unwrap_multi_tensor_optimizer(trainer)
        cache: MultiTensorStepCache | None = optimizer._multi_tensor_cache if optimizer is not None else None
        plan = cache._plan if cache is not None else None
        has_device_mesh = getattr(trainer, "_device_mesh", None) is not None

        if isinstance(raw_params, Tensor):
            params = [raw_params] if raw_params.requires_grad else []
            if not params:
                return torch.tensor(0.0, device=current_device())
            if cache is None or has_device_mesh or not cache.matches_active_params(params):
                return current(params, max_norm, norm_type=norm_type)
        elif cache is None or has_device_mesh or plan is None or plan.has_non_fused or not plan.chunks:
            params = [p for p in raw_params if p.requires_grad]
            if not params:
                return torch.tensor(0.0, device=current_device())
            return current(params, max_norm, norm_type=norm_type)
        elif (
            ep_step_fast_enabled()
            and isinstance(raw_params, tuple)
            and not plan.inactive_bf16
            and verified_static_tuple
            and verified_static_tuple[0] == (id(raw_params), len(raw_params), id(plan))
        ):
            params = raw_params
        else:
            active = plan.active_param_ids
            params = []
            seen = 0
            matched = True
            for p in raw_params:
                if not p.requires_grad:
                    continue
                params.append(p)
                if p.grad is not None:
                    if id(p) in active:
                        seen += 1
                    else:
                        matched = False
            if not params:
                return torch.tensor(0.0, device=current_device())
            if not matched or seen != len(active):
                return current(params, max_norm, norm_type=norm_type)
            if (
                ep_step_fast_enabled()
                and isinstance(raw_params, tuple)
                and not plan.inactive_bf16
                and len(raw_params) == len(active)
                and len(params) == len(active)
            ):
                verified_static_tuple[:] = [(id(raw_params), len(raw_params), id(plan))]

        ep_cfg = getattr(trainer, "_ep_config", None)
        runs_sweep = bool(ep_cfg is not None and getattr(ep_cfg, "runs_post_backward_sweep", False))
        reduces_replicas = bool(ep_cfg is not None and getattr(ep_cfg, "sweep_reduces_across_replicas", False))
        trainer_state = getattr(trainer, "state", None)

        # Cross-replica sweeps perform NCCL all-reduce on expert grads first; single-group EP only divides by
        # ``expert_divisor``, which we fuse in registers during norm + AdamWBF16.step().
        expert_divisor = 1.0
        claim_sweep = False
        if runs_sweep and not reduces_replicas:
            if trainer_state is None:
                return current(params, max_norm, norm_type=norm_type)
            prev_mark = getattr(trainer, "_deferred_sweep_last_step", None)
            if prev_mark is not None and prev_mark[0] is trainer_state and prev_mark[1] == trainer_state.global_step:
                return current(params, max_norm, norm_type=norm_type)
            divisor = ep_cfg.stage_world_size // ep_cfg.expert_tp_size
            if divisor > 1:
                expert_divisor = float(divisor)
                claim_sweep = True
        elif runs_sweep and reduces_replicas:
            trainer._run_deferred_grad_sweep()

        expert_ids = trainer._get_sharded_expert_param_ids()
        tp_sharded_plain_ids = trainer._tp_sharded_plain_param_ids()

        bucket_sq = cache.prepare_and_ep_grad_norm_sq(
            optimizer.param_groups,
            optimizer.state,
            expert_param_ids=expert_ids,
            tp_sharded_plain_ids=tp_sharded_plain_ids,
            has_device_mesh=has_device_mesh,
            bucket_resolver=None,
            expert_divisor=expert_divisor,
        )
        if bucket_sq is None:
            if runs_sweep and reduces_replicas:
                # The cross-replica sweep already ran once this step; finish via stock norm without re-sweeping.
                global_norm = trainer._compute_global_grad_norm(params)
                max_norm_f = float(max_norm)
                if 0.0 < max_norm_f < math.inf:
                    clip_coef = torch.nan_to_num(max_norm_f / (global_norm + 1e-6), nan=1.0).clamp(max=1.0)
                    optimizer.defer_grad_scale(clip_coef)
                return global_norm
            return current(params, max_norm, norm_type=norm_type)

        if claim_sweep:
            trainer._deferred_sweep_last_step = (trainer_state, trainer_state.global_step)
            optimizer.defer_expert_grad_divisor(expert_ids, expert_divisor)

        has_other = True
        if cache._plan is not None and cache._plan.ep_bucket_layout is not None:
            has_other = cache._plan.ep_bucket_layout.has_other
        total_norm_sq = _reduce_ep_bucket_norm_sq(
            trainer, bucket_sq, expert_ids, fsdp_group_cache, has_other=has_other
        )
        global_norm = total_norm_sq.sqrt()
        max_norm_f = float(max_norm)
        if 0.0 < max_norm_f < math.inf:
            clip_coef = torch.nan_to_num(max_norm_f / (global_norm + 1e-6), nan=1.0).clamp(max=1.0)
            optimizer.defer_grad_scale(clip_coef)
        return global_norm

    ep_fast_clip_grad_norm_._halo_deferred_clip_installed = True
    accelerator.clip_grad_norm_ = ep_fast_clip_grad_norm_
    return True


def install_deferred_clip_grad_norm(trainer, parallelism_config) -> bool:
    """Wrap ``trainer.accelerator.clip_grad_norm_`` idempotently on dense single-GPU/DDP and EP/EP+FSDP2 runs so
    ``AdamWBF16`` computes the L2 norm through its staged multi-tensor table, shares the staging slot with
    ``step()``, and avoids redundant in-place scaling passes. Returns whether the wrapper is installed."""
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is None:
        return False
    if (
        getattr(parallelism_config, "is_tp_mode", False)
        or getattr(parallelism_config, "is_pp_mode", False)
        or getattr(parallelism_config, "is_cp_mode", False)
    ):
        return False
    current = getattr(accelerator, "clip_grad_norm_", None)
    if current is None or getattr(current, "__name__", "") == "qlora_clip_grad_norm_":
        return False
    if getattr(current, "_halo_deferred_clip_installed", False):
        return True

    ep_layers_fn = getattr(trainer, "_ep_layers", None)
    has_ep_layers = bool(ep_layers_fn()) if callable(ep_layers_fn) else False
    has_ep = bool(getattr(parallelism_config, "has_ep_group", False) or has_ep_layers)
    if has_ep:
        if not all(
            hasattr(trainer, attr)
            for attr in (
                "_get_sharded_expert_param_ids",
                "_tp_sharded_plain_param_ids",
                "_compute_global_grad_norm",
                "_run_deferred_grad_sweep",
            )
        ):
            return False
        return _install_ep_fast_clip_grad_norm(trainer, accelerator, current)

    def deferred_clip_grad_norm_(parameters, max_norm: float, norm_type: float = 2.0) -> Tensor:
        params = [parameters] if isinstance(parameters, Tensor) else list(parameters)
        if (
            norm_type != 2
            or getattr(accelerator, "scaler", None) is not None
            or accelerator.distributed_type not in (DistributedType.NO, DistributedType.MULTI_GPU)
        ):
            return current(params, max_norm, norm_type=norm_type)

        max_norm_f = float(max_norm)
        if not (0.0 < max_norm_f < math.inf):
            return current(params, max_norm, norm_type=norm_type)

        optimizer = _deferring_multi_tensor_optimizer(trainer, params)
        if optimizer is None:
            return current(params, max_norm, norm_type=norm_type)

        total_norm = optimizer._multi_tensor_cache.prepare_and_grad_norm(optimizer.param_groups, optimizer.state)
        if total_norm is None:
            grads = [p.grad for p in params if p.grad is not None]
            total_norm = torch.nn.utils.get_total_norm(grads, norm_type)

        # Keep total_norm's dtype (bf16 on pure-bf16 single GPU) so clip_coef rounds identically to stock clip.
        total_norm_local = materialize_dtensor(total_norm)
        clip_coef = torch.nan_to_num(max_norm_f / (total_norm_local + 1e-6), nan=1.0).clamp(max=1.0)
        optimizer.defer_grad_scale(clip_coef)
        return total_norm

    deferred_clip_grad_norm_._halo_deferred_clip_installed = True
    accelerator.clip_grad_norm_ = deferred_clip_grad_norm_
    return True


def get_adamw_bf16_multi_tensor_triton_kernels() -> dict[str, Any]:
    """Return the multi-tensor AdamWBF16 Triton JIT kernels and launch constants for offline precompilation."""
    return {
        "norm_sq": _multi_tensor_norm_sq_kernel,
        "adam_bf16_sr_prescaled": _adam_bf16_sr_prescaled_kernel,
        "table_size": MULTI_TENSOR_TABLE_SIZE,
        "norm_blocks_per_program": _NORM_BLOCKS_PER_PROGRAM,
        "norm_num_warps": _NORM_NUM_WARPS,
        "adam_num_warps": _ADAM_NUM_WARPS,
        "block_size": SR_BLOCK_SIZE,
        "maxnreg": MULTI_TENSOR_MAX_REGISTERS,
    }
