"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.models.qwen3_host_collapse import host_collapse_enabled
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    _splitmix64,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# B200 and B300, where the multi-tensor launch is measured, and H100/H200, where its compiled code matches one tensor
# per launch in data flow and op counts.
# Elsewhere each launch steps one tensor at TABLE_SIZE 1, which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(9, 0), (10, 0), (10, 3)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")
# Signed int64 representations of SplitMix64's unsigned 64-bit constants for bit-exact on-device seed derivation.
_SM64_ADD = tl.constexpr(-7046029254386353131)  # 0x9E3779B97F4A7C15
_SM64_MUL1 = tl.constexpr(-4658895280553007687)  # 0xBF58476D1CE4E5B9
_SM64_MUL2 = tl.constexpr(-7723592293110705685)  # 0x94D049BB133111EB
_SM64_SEED_MASK = tl.constexpr((1 << 30) - 1)


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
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
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit(
    do_not_specialize=[
        "num_tensors",
        "step_mix_i64",
        "beta1",
        "beta2",
        "step_size",
        "bc2_sqrt",
        "eps",
        "wd_factor",
        "one_minus_beta1",
        "one_minus_beta2",
    ]
)
def _adam_bf16_sr_cached_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    num_tensors,
    step_mix_i64,
    beta1,
    beta2,
    step_size,
    bc2_sqrt,
    eps,
    wd_factor,
    one_minus_beta1,
    one_minus_beta2,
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
    """Cached multi-tensor bf16 SR Adam kernel: derives each tensor's exact SplitMix64 seed on-device from
    ``step_mix_i64`` and the static ``param_idx`` row, and takes group hparams as scalars (zero HtoD copies per step)."""
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    step_u64 = tl.cast(step_mix_i64, tl.uint64, bitcast=True)
    pidx_u64 = tl.load(index_table + _ROW_SEED * num_tensors + tensor).to(tl.uint64, bitcast=True)
    c_add = tl.full((), _SM64_ADD, tl.int64).to(tl.uint64, bitcast=True)
    c_m1 = tl.full((), _SM64_MUL1, tl.int64).to(tl.uint64, bitcast=True)
    c_m2 = tl.full((), _SM64_MUL2, tl.int64).to(tl.uint64, bitcast=True)
    mixed = (step_u64 ^ pidx_u64) + c_add
    mixed = (mixed ^ (mixed >> 30)) * c_m1
    mixed = (mixed ^ (mixed >> 27)) * c_m2
    mixed = mixed ^ (mixed >> 31)
    seed = (mixed & _SM64_SEED_MASK).to(tl.int64)

    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    b1 = tl.cast(beta1, tl.float32)
    b2 = tl.cast(beta2, tl.float32)
    ss = tl.cast(step_size, tl.float32)
    bc2s = tl.cast(bc2_sqrt, tl.float32)
    eps_f = tl.cast(eps, tl.float32)
    wdf = tl.cast(wd_factor, tl.float32)
    omb1 = tl.cast(one_minus_beta1, tl.float32)
    omb2 = tl.cast(one_minus_beta2, tl.float32)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        ea = tl.fma(omb1, grad, b1 * ea)
        easq = tl.fma(omb2 * grad, grad, b2 * easq)
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        p = p * wdf
        denom = tl.math.sqrt(easq) / bc2s + eps_f
        p = p - ss * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


def _to_signed_int64(val: int) -> int:
    val &= (1 << 64) - 1
    return val - (1 << 64) if val >= (1 << 63) else val


@dataclass
class _CachedLaunchChunk:
    params: tuple[Tensor, ...]
    grad_refs: list[Tensor]
    p_base: Tensor
    grad_base: Tensor
    ea_base: Tensor
    easq_base: Tensor
    index_table: Tensor
    pinned_grad_ring: tuple[Tensor, ...]
    ring_events: tuple[torch.cuda.Event, ...]
    ring_slot: int
    num_programs: int
    table_size: int
    divisible: tuple[bool, bool, bool, bool, bool]
    grad_elem_size: int
    device: torch.device


@dataclass
class _CachedGroupPlan:
    group: dict
    params: tuple[Tensor, ...]
    states: tuple[dict, ...]
    chunks: tuple[_CachedLaunchChunk, ...]


_PINNED_RING_SLOTS = 4


def _build_cached_chunk(entries: Sequence[tuple[Tensor, str, dict]], device: torch.device) -> _CachedLaunchChunk:
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    p0, _, s0 = entries[0]
    g0 = p0.grad
    assert g0 is not None
    bases = (p0.data_ptr(), g0.data_ptr(), s0["exp_avg"].data_ptr(), s0["exp_avg_sq"].data_ptr())
    sizes = (p0.element_size(), g0.element_size(), s0["exp_avg"].element_size(), s0["exp_avg_sq"].element_size())
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, param_idxs = (
        rows[_ROW_FIRST_PROGRAM.value],
        rows[_ROW_NUMEL.value],
        rows[_ROW_SEED.value],
    )
    role_rows = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    grad_refs: list[Tensor] = []
    for p, name, state in entries:
        g = p.grad
        assert g is not None
        grad_refs.append(g)
        n = p.numel()
        first_programs.append(num_programs)
        numels.append(n)
        param_idxs.append(_to_signed_int64(sr_param_index(name)))
        for col, tensor, base_ptr, size in zip(
            role_rows, (p, g, state["exp_avg"], state["exp_avg_sq"]), bases, sizes, strict=True
        ):
            byte_offset = tensor.data_ptr() - base_ptr
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError("non-contiguous or unaligned tensor in cached AdamWBF16 plan")
            col.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index_table = torch.tensor(rows, dtype=torch.int64, device=device)
    pinned_grad_ring = tuple(
        torch.empty(len(entries), dtype=torch.int64, pin_memory=True) for _ in range(_PINNED_RING_SLOTS)
    )
    ring_events = tuple(torch.cuda.Event() for _ in range(_PINNED_RING_SLOTS))
    divisible = _divisibility((p0, g0, s0["exp_avg"], s0["exp_avg_sq"]))
    table_size = 1 << (len(entries) - 1).bit_length()
    return _CachedLaunchChunk(
        params=tuple(p for p, _, _ in entries),
        grad_refs=grad_refs,
        p_base=p0,
        grad_base=g0,
        ea_base=s0["exp_avg"],
        easq_base=s0["exp_avg_sq"],
        index_table=index_table,
        pinned_grad_ring=pinned_grad_ring,
        ring_events=ring_events,
        ring_slot=0,
        num_programs=num_programs,
        table_size=max(table_size, 1),
        divisible=divisible,
        grad_elem_size=g0.element_size(),
        device=device,
    )


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(p: Tensor, name: str, state: dict, group: dict) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0]
    beta1, beta2 = group["betas"]
    hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **_specialization(update.divisible for update in updates),
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _fused_adam_bf16_step(updates: Sequence[_FusedUpdate], grad_scale: Tensor | None, skip: Tensor | None) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    index, hparams, num_programs = _launch_tables(updates)
    device = updates[0].tensors[0].device
    # A pageable copy would synchronize the stream at the step's head.
    index = index.pin_memory().to(device, non_blocking=True)
    hparams = hparams.pin_memory().to(device, non_blocking=True)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_90 and sm_100/103 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._cached_plan: list[_CachedGroupPlan] | None = None

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._cached_plan = None
        super().load_state_dict(state_dict)

    def settle_step(self, skipped: bool) -> None:
        if skipped:
            self._cached_plan = None
        super().settle_step(skipped)

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        if set_to_none and host_collapse_enabled():
            for group in self.param_groups:
                for p in group["params"]:
                    p.grad = None
            return
        super().zero_grad(set_to_none=set_to_none)

    def _build_cached_plan(self) -> list[_CachedGroupPlan] | None:
        plans: list[_CachedGroupPlan] = []
        for group in self.param_groups:
            group_params = group["params"]
            if not group_params:
                continue
            by_key: dict[tuple, list[tuple[Tensor, str, dict]]] = defaultdict(list)
            states: list[dict] = []
            expected_step: int | None = None
            for p, name in zip(group_params, group["param_names"], strict=True):
                if (
                    p.dtype != torch.bfloat16
                    or not p.is_cuda
                    or p.grad is None
                    or type(p).__name__ == "DTensor"
                    or type(p.grad).__name__ == "DTensor"
                    or not p.is_contiguous()
                    or not p.grad.is_contiguous()
                    or p.numel() == 0
                    or p.grad.dtype != torch.bfloat16
                ):
                    return None
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                if expected_step is None:
                    expected_step = state["step"]
                elif state["step"] != expected_step:
                    return None
                states.append(state)
                tensors = (p, p.grad, state["exp_avg"], state["exp_avg_sq"])
                key = (p.device, _divisibility(tensors))
                by_key[key].append((p, name, state))
            chunks: list[_CachedLaunchChunk] = []
            for (device, _), entries in by_key.items():
                for start in range(0, len(entries), _MAX_TENSORS_PER_LAUNCH):
                    chunks.append(_build_cached_chunk(entries[start : start + _MAX_TENSORS_PER_LAUNCH], device))
            plans.append(_CachedGroupPlan(group, tuple(group_params), tuple(states), tuple(chunks)))
        return plans if plans else None

    def _step_cached_plan(self, grad_scale: Tensor | None, skip: Tensor | None) -> bool:
        if self._cached_plan is None:
            self._cached_plan = self._build_cached_plan()
            if self._cached_plan is None:
                return False
        # Validate every group and chunk before mutating any state or launching kernels.
        chunk_updates: list[tuple[_CachedLaunchChunk, bool, list[Tensor] | None]] = []
        for gplan in self._cached_plan:
            if len(gplan.group["params"]) != len(gplan.params):
                self._cached_plan = None
                return False
            first_step = gplan.states[0]["step"]
            if any(s["step"] != first_step for s in gplan.states):
                self._cached_plan = None
                return False
            for chunk in gplan.chunks:
                if all(p.grad is g for p, g in zip(chunk.params, chunk.grad_refs, strict=True)):
                    chunk_updates.append((chunk, False, None))
                    continue
                grads: list[Tensor] = []
                divisor = _DIVISIBILITY.value
                grad_aligned = chunk.divisible[2]
                for p in chunk.params:
                    g = p.grad
                    if (
                        g is None
                        or type(g).__name__ == "DTensor"
                        or g.dtype != torch.bfloat16
                        or g.device != chunk.device
                        or not g.is_contiguous()
                        or g.numel() != p.numel()
                        or (g.data_ptr() % divisor == 0) != grad_aligned
                    ):
                        self._cached_plan = None
                        return False
                    grads.append(g)
                chunk_updates.append((chunk, True, grads))

        all_params: list[Tensor] = []
        update_idx = 0
        for gplan in self._cached_plan:
            next_step = gplan.states[0]["step"] + 1
            for state in gplan.states:
                state["step"] = next_step
            step_mix_i64 = _to_signed_int64(_splitmix64(_SR_KEY ^ next_step))
            beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(gplan.group, next_step)
            one_minus_beta1, one_minus_beta2 = 1.0 - beta1, 1.0 - beta2
            all_params.extend(gplan.params)
            for _ in gplan.chunks:
                chunk, dirty_grads, new_grads = chunk_updates[update_idx]
                update_idx += 1
                if dirty_grads and new_grads is not None:
                    base_ptr = new_grads[0].data_ptr()
                    elem_size = chunk.grad_elem_size
                    slot = chunk.ring_slot
                    event = chunk.ring_events[slot]
                    if not event.query():
                        event.synchronize()
                    pinned = chunk.pinned_grad_ring[slot]
                    offsets = [(g.data_ptr() - base_ptr) // elem_size for g in new_grads]
                    pinned.copy_(torch.tensor(offsets, dtype=torch.int64))
                    chunk.index_table[_ROW_GRAD.value].copy_(pinned, non_blocking=True)
                    event.record()
                    chunk.ring_slot = (slot + 1) % _PINNED_RING_SLOTS
                    chunk.grad_base = new_grads[0]
                    chunk.grad_refs = new_grads
                _adam_bf16_sr_cached_kernel[(chunk.num_programs,)](
                    chunk.p_base,
                    chunk.grad_base,
                    chunk.ea_base,
                    chunk.easq_base,
                    chunk.index_table,
                    len(chunk.params),
                    step_mix_i64,
                    beta1,
                    beta2,
                    step_size,
                    bc2_sqrt,
                    eps,
                    wd_factor,
                    one_minus_beta1,
                    one_minus_beta2,
                    grad_scale if grad_scale is not None else chunk.grad_base,
                    skip if skip is not None else chunk.grad_base,
                    HAS_GRAD_SCALE=grad_scale is not None,
                    HAS_SKIP=skip is not None,
                    TABLE_SIZE=chunk.table_size,
                    BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
                    BLOCK_SIZE=SR_BLOCK_SIZE,
                    num_warps=_ADAM_NUM_WARPS,
                    maxnreg=_ADAM_MAX_REGISTERS,
                    **dict(zip(_DIVISIBILITY_FLAGS, chunk.divisible, strict=True)),
                )
        if all_params:
            torch.autograd.graph.increment_version(all_params)
        return True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        skip = self._take_step_skip(self.param_groups)
        if self._use_triton and host_collapse_enabled() and self._step_cached_plan(grad_scale, skip):
            return loss
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        fused_params = []
        for group in self.param_groups:
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                if p.grad is None:
                    continue

                if p.dtype == torch.bfloat16 and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    update = _fused_update(p, name, state, group)
                    if not update.tensors[0].numel():
                        continue
                    launch = pending[update.group_key]
                    launch.append(update)
                    if len(launch) == _tensors_per_launch(update.tensors[0].device):
                        _fused_adam_bf16_step(launch, grad_scale, skip)
                        launch.clear()
                    continue
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name)),
                        grad_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), grad_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        for launch in pending.values():
            if launch:
                _fused_adam_bf16_step(launch, grad_scale, skip)
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer
