"""Next-generation Triton kernels for the Qwen3 fused LoRA block: shared-input Philox dropout+``lora_A`` with RMSNorm
reconstruction and in-place ``dx`` accumulation, fused ``SwiGLU + FP8 quant + down.lora_A`` forward/backward, packed
``LoRA`` up-projection accumulate (with optional residual add), and single-load QK-norm+RoPE."""

from __future__ import annotations

import functools
import os
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.frozen_fp8_linear import (
    BLOCK_SIZE as FP8_BLOCK_SIZE,
)
from halo.kernels.frozen_fp8_linear import (
    FrozenFP8Weight,
    empty_fp8_rows,
    fp8_transpose,
    quantize_activation_1x128,
    quantize_row_groups,
    quantize_weight_128x128,
)
from halo.kernels.stock_dropout import (
    _philox_words,
    dropout_rows,
    keep_probability,
    keep_scale,
    launch_threads,
)

KERNELS_SWITCH = "HALO_FUSED_LORA_BLOCK_KERNELS"
_INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
_INTERPRETED_CONST = tl.constexpr(_INTERPRETED)
FUSED_MAX_RANK = 64
_MAX_M_SPLITS = 16


@triton.jit
def _bf16_dot(a, b, acc=None):
    """BF16 tensor-core ``tl.dot`` on CUDA; casts to fp32 under ``TRITON_INTERPRET=1`` where numpy treats bf16 as uint16."""
    if _INTERPRETED_CONST:
        a_op = a.to(tl.float32)
        b_op = b.to(tl.float32)
    else:
        a_op = a
        b_op = b
    if acc is None:
        return tl.dot(a_op, b_op)
    return tl.dot(a_op, b_op, acc)


def kernels_apply(t: torch.Tensor) -> bool:
    """Whether the v2 Triton kernels run for a tensor on ``t``'s device."""
    return env_flag(KERNELS_SWITCH, True) and (t.is_cuda or _INTERPRETED)


def _seed_i64(seed: int) -> int:
    return seed - (1 << 64) if seed >= 1 << 63 else seed


def _device_ctx(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    return nullcontext() if device.index == torch.cuda.current_device() else torch.cuda.device(device)


@functools.cache
def _device_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _sm_count(device: torch.device) -> int:
    return _device_sm_count(device.index) if device.type == "cuda" else 4


@dataclass(frozen=True)
class CachedFP8Weight:
    """Frozen 128x128 E4M3 weight with pre-transposed backward codes kept resident (zero per-step transposes)."""

    weight: FrozenFP8Weight
    qdata_t: torch.Tensor

    @property
    def qdata(self) -> torch.Tensor:
        return self.weight.qdata

    @property
    def scale_fwd(self) -> torch.Tensor:
        return self.weight.scale_fwd

    @property
    def scale_bwd(self) -> torch.Tensor:
        return self.weight.scale_bwd

    @property
    def out_features(self) -> int:
        return self.weight.out_features

    @property
    def in_features(self) -> int:
        return self.weight.in_features

    @property
    def out_dtype(self) -> torch.dtype:
        return self.weight.out_dtype

    @property
    def nbytes(self) -> int:
        return self.weight.nbytes + self.qdata_t.numel() * self.qdata_t.element_size()


@torch.no_grad()
def quantize_weight_cached_128x128(weight: torch.Tensor) -> CachedFP8Weight:
    """Quantize a frozen 2-D weight once and pre-transpose its E4M3 codes for zero-transpose backward GEMMs."""
    fp8 = quantize_weight_128x128(weight)
    return CachedFP8Weight(weight=fp8, qdata_t=fp8_transpose(fp8.qdata))


# --- Bit-exact stock_dropout Philox keep mask ----------------------------------------------------------------------


@triton.jit
def _philox_kept_tile(first, offs_m, k0, stride_k, seed, philox_draw, threads, keep, BLOCK_K: tl.constexpr):
    """Bit-exact ``stock_dropout`` (VEC=8) keep mask of shape ``[BLOCK_M, BLOCK_K]``."""
    g4 = tl.arange(0, BLOCK_K // 4).to(tl.int64)
    vec8 = (first + offs_m[:, None] * stride_k + k0) // 8 + (g4[None, :] // 2)
    thread = vec8 % threads
    iteration = vec8 // threads
    draw = philox_draw + 2 * iteration + (g4[None, :] & 1)
    w0, w1, w2, w3 = _philox_words(seed, draw, thread)
    even = tl.interleave(w0, w2)
    odd = tl.interleave(w1, w3)
    word = tl.interleave(even, odd)
    uniform = word.to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10
    return uniform < keep


# --- Shared-input Philox dropout + lora_A (1, 2 or 3 adapters) -----------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "M",
        "first0",
        "seed0",
        "draw0",
        "first1",
        "seed1",
        "draw1",
        "first2",
        "seed2",
        "draw2",
    ]
)
def _shared_philox_lora_a_fwd_kernel(
    x_ptr,
    w0_ptr,
    w1_ptr,
    w2_ptr,
    h0_ptr,
    h1_ptr,
    h2_ptr,
    M,
    K,
    R,
    first0,
    seed0,
    draw0,
    threads0,
    keep0,
    scale0,
    first1,
    seed1,
    draw1,
    threads1,
    keep1,
    scale1,
    first2,
    seed2,
    draw2,
    threads2,
    keep2,
    scale2,
    NUM_ADAPTERS: tl.constexpr,
    HAS_DROP0: tl.constexpr,
    HAS_DROP1: tl.constexpr,
    HAS_DROP2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    in_m = offs_m < M
    offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
    in_r = offs_r < R

    acc0 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        in_k = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=in_m[:, None] & in_k[None, :], other=0.0)
        x32 = x.to(tl.float32)

        if HAS_DROP0:
            k_mask0 = _philox_kept_tile(first0, offs_m, k0, K, seed0, draw0, threads0, keep0, BLOCK_K=BLOCK_K)
            dx0 = (x32 * k_mask0.to(tl.float32) * scale0).to(tl.bfloat16)
        else:
            dx0 = x
        w0 = tl.load(w0_ptr + offs_r[:, None] * K + offs_k[None, :], mask=in_r[:, None] & in_k[None, :], other=0.0)
        acc0 = _bf16_dot(dx0, tl.trans(w0), acc0)

        if NUM_ADAPTERS >= 2:
            if HAS_DROP1:
                k_mask1 = _philox_kept_tile(first1, offs_m, k0, K, seed1, draw1, threads1, keep1, BLOCK_K=BLOCK_K)
                dx1 = (x32 * k_mask1.to(tl.float32) * scale1).to(tl.bfloat16)
            else:
                dx1 = x
            w1 = tl.load(w1_ptr + offs_r[:, None] * K + offs_k[None, :], mask=in_r[:, None] & in_k[None, :], other=0.0)
            acc1 = _bf16_dot(dx1, tl.trans(w1), acc1)

        if NUM_ADAPTERS >= 3:
            if HAS_DROP2:
                k_mask2 = _philox_kept_tile(first2, offs_m, k0, K, seed2, draw2, threads2, keep2, BLOCK_K=BLOCK_K)
                dx2 = (x32 * k_mask2.to(tl.float32) * scale2).to(tl.bfloat16)
            else:
                dx2 = x
            w2 = tl.load(w2_ptr + offs_r[:, None] * K + offs_k[None, :], mask=in_r[:, None] & in_k[None, :], other=0.0)
            acc2 = _bf16_dot(dx2, tl.trans(w2), acc2)

    tl.store(h0_ptr + offs_m[:, None] * R + offs_r[None, :], acc0.to(tl.bfloat16), mask=in_m[:, None] & in_r[None, :])
    if NUM_ADAPTERS >= 2:
        tl.store(
            h1_ptr + offs_m[:, None] * R + offs_r[None, :], acc1.to(tl.bfloat16), mask=in_m[:, None] & in_r[None, :]
        )
    if NUM_ADAPTERS >= 3:
        tl.store(
            h2_ptr + offs_m[:, None] * R + offs_r[None, :], acc2.to(tl.bfloat16), mask=in_m[:, None] & in_r[None, :]
        )


@triton.jit(
    do_not_specialize=[
        "M",
        "rows_per_split",
        "first0",
        "seed0",
        "draw0",
        "first1",
        "seed1",
        "draw1",
        "first2",
        "seed2",
        "draw2",
    ]
)
def _shared_philox_lora_a_bwd_kernel(
    raw_ptr,
    norm_w_ptr,
    rstd_ptr,
    gh0_ptr,
    gh1_ptr,
    gh2_ptr,
    w0_ptr,
    w1_ptr,
    w2_ptr,
    dx_ptr,
    dw0_part_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    M,
    K,
    R,
    rows_per_split,
    first0,
    seed0,
    draw0,
    threads0,
    keep0,
    scale0,
    first1,
    seed1,
    draw1,
    threads1,
    keep1,
    scale1,
    first2,
    seed2,
    draw2,
    threads2,
    keep2,
    scale2,
    NUM_ADAPTERS: tl.constexpr,
    INPUT_MODE: tl.constexpr,
    HAS_DROP0: tl.constexpr,
    HAS_DROP1: tl.constexpr,
    HAS_DROP2: tl.constexpr,
    NEED_DX: tl.constexpr,
    ADD_TO_DX: tl.constexpr,
    NEED_DW0: tl.constexpr,
    NEED_DW1: tl.constexpr,
    NEED_DW2: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_k = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)

    k0 = pid_k * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
    in_k = offs_k < K
    offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
    in_r = offs_r < R

    if INPUT_MODE == 1:
        norm_w = tl.load(norm_w_ptr + offs_k, mask=in_k, other=0.0).to(tl.float32)

    dw0_acc = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
    dw1_acc = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)

    m_start = pid_s * rows_per_split
    m_end = tl.minimum(m_start + rows_per_split, M)

    for m0 in range(m_start, m_end, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M).to(tl.int64)
        in_m = offs_m < m_end
        mask_mk = in_m[:, None] & in_k[None, :]

        if NEED_DW0 or (NUM_ADAPTERS >= 2 and NEED_DW1) or (NUM_ADAPTERS >= 3 and NEED_DW2):
            if INPUT_MODE == 0:
                x = tl.load(raw_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_mk, other=0.0)
            else:
                raw = tl.load(raw_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_mk, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + offs_m, mask=in_m, other=0.0).to(tl.float32)
                x = ((raw * rstd[:, None]).to(tl.bfloat16).to(tl.float32) * norm_w[None, :]).to(tl.bfloat16)
            x32 = x.to(tl.float32)

        gh0 = tl.load(gh0_ptr + offs_m[:, None] * R + offs_r[None, :], mask=in_m[:, None] & in_r[None, :], other=0.0)
        if HAS_DROP0 and (NEED_DW0 or NEED_DX):
            km0 = _philox_kept_tile(first0, offs_m, k0, K, seed0, draw0, threads0, keep0, BLOCK_K=BLOCK_K)
            ks0 = km0.to(tl.float32) * scale0
        if NEED_DW0:
            if HAS_DROP0:  # noqa: SIM108  Triton constexpr if skips untaken branch (ternary evaluates both)
                drop0 = (x32 * ks0).to(tl.bfloat16)
            else:
                drop0 = x
            dw0_acc = _bf16_dot(tl.trans(gh0), drop0, dw0_acc)
        if NEED_DX:
            w0_tile = tl.load(
                w0_ptr + offs_r[:, None] * K + offs_k[None, :], mask=in_r[:, None] & in_k[None, :], other=0.0
            )
            dd0 = _bf16_dot(gh0, w0_tile).to(tl.bfloat16)
            if HAS_DROP0:  # noqa: SIM108  Triton constexpr if skips untaken branch (ternary evaluates both)
                dx_acc = (dd0.to(tl.float32) * ks0).to(tl.bfloat16)
            else:
                dx_acc = dd0

        if NUM_ADAPTERS >= 2:
            gh1 = tl.load(
                gh1_ptr + offs_m[:, None] * R + offs_r[None, :], mask=in_m[:, None] & in_r[None, :], other=0.0
            )
            if HAS_DROP1 and (NEED_DW1 or NEED_DX):
                km1 = _philox_kept_tile(first1, offs_m, k0, K, seed1, draw1, threads1, keep1, BLOCK_K=BLOCK_K)
                ks1 = km1.to(tl.float32) * scale1
            if NEED_DW1:
                if HAS_DROP1:  # noqa: SIM108  Triton constexpr if skips untaken branch (ternary evaluates both)
                    drop1 = (x32 * ks1).to(tl.bfloat16)
                else:
                    drop1 = x
                dw1_acc = _bf16_dot(tl.trans(gh1), drop1, dw1_acc)
            if NEED_DX:
                w1_tile = tl.load(
                    w1_ptr + offs_r[:, None] * K + offs_k[None, :], mask=in_r[:, None] & in_k[None, :], other=0.0
                )
                dd1 = _bf16_dot(gh1, w1_tile).to(tl.bfloat16)
                if HAS_DROP1:  # noqa: SIM108  Triton constexpr if skips untaken branch (ternary evaluates both)
                    dx1 = (dd1.to(tl.float32) * ks1).to(tl.bfloat16)
                else:
                    dx1 = dd1
                dx_acc = (dx_acc.to(tl.float32) + dx1.to(tl.float32)).to(tl.bfloat16)

        if NUM_ADAPTERS >= 3:
            gh2 = tl.load(
                gh2_ptr + offs_m[:, None] * R + offs_r[None, :], mask=in_m[:, None] & in_r[None, :], other=0.0
            )
            if HAS_DROP2 and (NEED_DW2 or NEED_DX):
                km2 = _philox_kept_tile(first2, offs_m, k0, K, seed2, draw2, threads2, keep2, BLOCK_K=BLOCK_K)
                ks2 = km2.to(tl.float32) * scale2
            if NEED_DW2:
                if HAS_DROP2:  # noqa: SIM108  Triton constexpr if skips untaken branch (ternary evaluates both)
                    drop2 = (x32 * ks2).to(tl.bfloat16)
                else:
                    drop2 = x
                dw2_acc = _bf16_dot(tl.trans(gh2), drop2, dw2_acc)
            if NEED_DX:
                w2_tile = tl.load(
                    w2_ptr + offs_r[:, None] * K + offs_k[None, :], mask=in_r[:, None] & in_k[None, :], other=0.0
                )
                dd2 = _bf16_dot(gh2, w2_tile).to(tl.bfloat16)
                if HAS_DROP2:  # noqa: SIM108  Triton constexpr if skips untaken branch (ternary evaluates both)
                    dx2 = (dd2.to(tl.float32) * ks2).to(tl.bfloat16)
                else:
                    dx2 = dd2
                dx_acc = (dx_acc.to(tl.float32) + dx2.to(tl.float32)).to(tl.bfloat16)

        if NEED_DX:
            if ADD_TO_DX:
                prev = tl.load(dx_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_mk, other=0.0)
                dx_acc = (prev.to(tl.float32) + dx_acc.to(tl.float32)).to(tl.bfloat16)
            tl.store(dx_ptr + offs_m[:, None] * K + offs_k[None, :], dx_acc, mask=mask_mk)

    base_dw = pid_s * R * K
    if NEED_DW0:
        if SINGLE_SPLIT:
            tl.store(
                dw0_part_ptr + base_dw + offs_r[:, None] * K + offs_k[None, :],
                dw0_acc.to(tl.bfloat16),
                mask=in_r[:, None] & in_k[None, :],
            )
        else:
            tl.store(
                dw0_part_ptr + base_dw + offs_r[:, None] * K + offs_k[None, :],
                dw0_acc,
                mask=in_r[:, None] & in_k[None, :],
            )
    if NUM_ADAPTERS >= 2 and NEED_DW1:
        if SINGLE_SPLIT:
            tl.store(
                dw1_part_ptr + base_dw + offs_r[:, None] * K + offs_k[None, :],
                dw1_acc.to(tl.bfloat16),
                mask=in_r[:, None] & in_k[None, :],
            )
        else:
            tl.store(
                dw1_part_ptr + base_dw + offs_r[:, None] * K + offs_k[None, :],
                dw1_acc,
                mask=in_r[:, None] & in_k[None, :],
            )
    if NUM_ADAPTERS >= 3 and NEED_DW2:
        if SINGLE_SPLIT:
            tl.store(
                dw2_part_ptr + base_dw + offs_r[:, None] * K + offs_k[None, :],
                dw2_acc.to(tl.bfloat16),
                mask=in_r[:, None] & in_k[None, :],
            )
        else:
            tl.store(
                dw2_part_ptr + base_dw + offs_r[:, None] * K + offs_k[None, :],
                dw2_acc,
                mask=in_r[:, None] & in_k[None, :],
            )


def can_fuse_philox_lora_a(rows: torch.Tensor, weights: tuple[torch.Tensor, ...], specs: tuple[tuple, ...]) -> bool:
    """Whether ``rows`` and ``weights`` meet the fused shared-input Philox+``lora_A`` kernel contract."""
    if not (kernels_apply(rows) and rows.dtype == torch.bfloat16 and rows.is_contiguous()):
        return False
    if rows.ndim != 2 or rows.shape[1] % 8 != 0 or rows.data_ptr() % 16 != 0:
        return False
    ranks = {w.shape[0] for w in weights}
    if len(ranks) != 1 or not (1 <= next(iter(ranks)) <= FUSED_MAX_RANK):
        return False
    if any(w.dtype != torch.bfloat16 or not w.is_contiguous() or w.shape[1] != rows.shape[1] for w in weights):
        return False
    return all(not (p > 0.0 and (numel % 8 != 0 or first % 8 != 0)) for p, numel, first, _seed, _offset in specs)


def _unpack_spec(
    spec: tuple[float, int, int, int, int], device: torch.device
) -> tuple[bool, int, int, int, int, float, float]:
    p, numel, first, seed, offset = spec
    if p <= 0.0:
        return False, 0, 0, 0, 1, 1.0, 1.0
    threads = launch_threads(numel, device) if device.type == "cuda" else 256
    return True, first, _seed_i64(seed), offset // 4, threads, keep_probability(p), keep_scale(p)


def shared_philox_lora_a_fwd(
    rows: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    specs: tuple[tuple[float, int, int, int, int], ...],
) -> tuple[torch.Tensor, ...]:
    """Compute ``(dropout_i(rows) @ weights[i].T)`` for 1, 2 or 3 adapters sharing ``rows`` in one pass."""
    n_adapters = len(weights)
    assert 1 <= n_adapters <= 3
    m, k = rows.shape
    r = weights[0].shape[0]
    if not can_fuse_philox_lora_a(rows, weights, specs):
        outs = []
        for w, (p, numel, first, seed, offset) in zip(weights, specs, strict=True):
            if p > 0.0:
                dropped, _ = dropout_rows(rows, p, numel=numel, first=first, seed=seed, offset=offset)
                outs.append(F.linear(dropped, w))
            else:
                outs.append(F.linear(rows, w))
        return tuple(outs)

    hs = [torch.empty((m, r), device=rows.device, dtype=rows.dtype) for _ in range(n_adapters)]
    w_pad = list(weights) + [weights[0]] * (3 - n_adapters)
    h_pad = hs + [hs[0]] * (3 - n_adapters)
    s_pad = [_unpack_spec(s, rows.device) for s in specs] + [(False, 0, 0, 0, 1, 1.0, 1.0)] * (3 - n_adapters)
    block_m, block_k = 64, 64
    block_r = max(16, triton.next_power_of_2(r))
    warps = 8 if n_adapters == 3 and block_r >= 64 else 4
    with _device_ctx(rows.device):
        _shared_philox_lora_a_fwd_kernel[(triton.cdiv(m, block_m),)](
            rows,
            w_pad[0],
            w_pad[1],
            w_pad[2],
            h_pad[0],
            h_pad[1],
            h_pad[2],
            m,
            k,
            r,
            s_pad[0][1],
            s_pad[0][2],
            s_pad[0][3],
            s_pad[0][4],
            s_pad[0][5],
            s_pad[0][6],
            s_pad[1][1],
            s_pad[1][2],
            s_pad[1][3],
            s_pad[1][4],
            s_pad[1][5],
            s_pad[1][6],
            s_pad[2][1],
            s_pad[2][2],
            s_pad[2][3],
            s_pad[2][4],
            s_pad[2][5],
            s_pad[2][6],
            NUM_ADAPTERS=n_adapters,
            HAS_DROP0=s_pad[0][0],
            HAS_DROP1=s_pad[1][0],
            HAS_DROP2=s_pad[2][0],
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            BLOCK_R=block_r,
            num_warps=warps,
            num_stages=2,
        )
    return tuple(hs)


def shared_philox_lora_a_bwd(
    raw: torch.Tensor,
    norm_w: torch.Tensor | None,
    rstd: torch.Tensor | None,
    ghs: tuple[torch.Tensor, ...],
    weights: tuple[torch.Tensor, ...],
    specs: tuple[tuple[float, int, int, int, int], ...],
    *,
    dx_accum: torch.Tensor | None,
    need_dx: bool,
    need_dws: tuple[bool, ...],
) -> tuple[torch.Tensor | None, tuple[torch.Tensor | None, ...]]:
    """Backward of :func:`shared_philox_lora_a_fwd` with optional RMSNorm reconstruction and in-place ``dx`` sum."""
    n_adapters = len(weights)
    assert 1 <= n_adapters <= 3
    m, k = raw.shape
    r = weights[0].shape[0]
    input_mode = 1 if (norm_w is not None and rstd is not None) else 0
    if not (
        can_fuse_philox_lora_a(raw, weights, specs)
        and all(gh.dtype == torch.bfloat16 and gh.is_contiguous() for gh in ghs)
        and (dx_accum is None or (dx_accum.dtype == torch.bfloat16 and dx_accum.is_contiguous()))
    ):
        x = (
            ((raw.float() * rstd.float().unsqueeze(-1)).to(raw.dtype).float() * norm_w.float()).to(raw.dtype)
            if input_mode == 1
            else raw
        )
        dx = dx_accum if (need_dx and dx_accum is not None) else None
        dws: list[torch.Tensor | None] = []
        for gh, w, (p, numel, first, seed, offset), need_dw in zip(ghs, weights, specs, need_dws, strict=True):
            gh2 = gh.to(w.dtype)
            if p > 0.0:
                drop_x, mask = dropout_rows(x, p, numel=numel, first=first, seed=seed, offset=offset)
                dws.append(torch.mm(gh2.t(), drop_x) if need_dw else None)
                if need_dx:
                    dx_i = torch.ops.aten.native_dropout_backward(torch.mm(gh2, w), mask, 1.0 / (1.0 - p))
                    if dx is None:
                        dx = dx_i
                    else:
                        dx.add_(dx_i)
            else:
                dws.append(torch.mm(gh2.t(), x) if need_dw else None)
                if need_dx:
                    dx_i = torch.mm(gh2, w)
                    if dx is None:
                        dx = dx_i
                    else:
                        dx.add_(dx_i)
        return dx, tuple(dws)

    block_m = 64
    block_k = 32 if n_adapters >= 2 else 64
    block_r = max(16, triton.next_power_of_2(r))
    k_tiles = triton.cdiv(k, block_k)
    target_ctas = 2 * _sm_count(raw.device)
    if m <= 2048 and k_tiles >= 40:
        splits = 1
    else:
        splits = max(1, min(8, triton.cdiv(m, block_m), triton.cdiv(target_ctas, k_tiles)))
    rows_per_split = triton.cdiv(triton.cdiv(m, splits), block_m) * block_m
    splits = triton.cdiv(m, rows_per_split)
    single_split = splits == 1

    add_to_dx = need_dx and dx_accum is not None
    dx = dx_accum if add_to_dx else (torch.empty((m, k), device=raw.device, dtype=raw.dtype) if need_dx else raw)
    if single_split:
        dw_parts = [
            torch.empty((r, k), device=raw.device, dtype=weights[i].dtype) if need_dws[i] else raw
            for i in range(n_adapters)
        ]
    else:
        dw_parts = [
            torch.empty((splits, r, k), device=raw.device, dtype=torch.float32) if need_dw else raw
            for need_dw in need_dws
        ]
    gh_pad = list(ghs) + [ghs[0]] * (3 - n_adapters)
    w_pad = list(weights) + [weights[0]] * (3 - n_adapters)
    dw_pad = dw_parts + [raw] * (3 - n_adapters)
    ndw_pad = list(need_dws) + [False] * (3 - n_adapters)
    s_pad = [_unpack_spec(s, raw.device) for s in specs] + [(False, 0, 0, 0, 1, 1.0, 1.0)] * (3 - n_adapters)
    warps = 4

    with _device_ctx(raw.device):
        _shared_philox_lora_a_bwd_kernel[(k_tiles, splits)](
            raw,
            raw if norm_w is None else norm_w,
            raw if rstd is None else rstd,
            gh_pad[0],
            gh_pad[1],
            gh_pad[2],
            w_pad[0],
            w_pad[1],
            w_pad[2],
            dx,
            dw_pad[0],
            dw_pad[1],
            dw_pad[2],
            m,
            k,
            r,
            rows_per_split,
            s_pad[0][1],
            s_pad[0][2],
            s_pad[0][3],
            s_pad[0][4],
            s_pad[0][5],
            s_pad[0][6],
            s_pad[1][1],
            s_pad[1][2],
            s_pad[1][3],
            s_pad[1][4],
            s_pad[1][5],
            s_pad[1][6],
            s_pad[2][1],
            s_pad[2][2],
            s_pad[2][3],
            s_pad[2][4],
            s_pad[2][5],
            s_pad[2][6],
            NUM_ADAPTERS=n_adapters,
            INPUT_MODE=input_mode,
            HAS_DROP0=s_pad[0][0],
            HAS_DROP1=s_pad[1][0],
            HAS_DROP2=s_pad[2][0],
            NEED_DX=need_dx,
            ADD_TO_DX=add_to_dx,
            NEED_DW0=ndw_pad[0],
            NEED_DW1=ndw_pad[1],
            NEED_DW2=ndw_pad[2],
            SINGLE_SPLIT=single_split,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            BLOCK_R=block_r,
            num_warps=warps,
            num_stages=2,
        )
    if single_split:
        dws_out = tuple(dw_parts[i] if need_dws[i] else None for i in range(n_adapters))
    else:
        dws_out = tuple(
            dw_parts[i].sum(dim=0).to(weights[i].dtype) if need_dws[i] else None for i in range(n_adapters)
        )
    return (dx if need_dx else None), dws_out


# --- Fused SwiGLU + (FP8 quant) + down.lora_A forward and backward -------------------------------------------------


@triton.jit(do_not_specialize=["M", "m_pad", "first", "seed", "draw"])
def _swiglu_down_lora_a_fwd_kernel(
    gate_ptr,
    up_ptr,
    w_ptr,
    act_bf16_ptr,
    act_fp8_ptr,
    act_scale_t_ptr,
    h_ptr,
    M,
    m_pad,
    K,
    R,
    stride_g,
    stride_u,
    first,
    seed,
    draw,
    threads,
    keep,
    scale,
    WRITE_BF16: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    HAS_DROP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    in_m = offs_m < M
    offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
    in_r = offs_r < R

    acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        in_k = offs_k < K
        mask_mk = in_m[:, None] & in_k[None, :]
        gate = tl.load(gate_ptr + offs_m[:, None] * stride_g + offs_k[None, :], mask=mask_mk, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + offs_m[:, None] * stride_u + offs_k[None, :], mask=mask_mk, other=0.0).to(tl.float32)
        act = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)

        if WRITE_BF16:
            tl.store(act_bf16_ptr + offs_m[:, None] * K + offs_k[None, :], act, mask=mask_mk)
        if WRITE_FP8:
            tl.static_assert(BLOCK_K == 128)
            codes, decode = quantize_row_groups(act.to(tl.float32))
            tl.store(act_fp8_ptr + offs_m[:, None] * K + offs_k[None, :], codes, mask=mask_mk)
            tl.store(act_scale_t_ptr + (k0 // 128) * m_pad + offs_m, decode, mask=in_m)

        if HAS_DROP:
            kept = _philox_kept_tile(first, offs_m, k0, K, seed, draw, threads, keep, BLOCK_K=BLOCK_K)
            drop_act = (act.to(tl.float32) * kept.to(tl.float32) * scale).to(tl.bfloat16)
        else:
            drop_act = act
        w = tl.load(w_ptr + offs_r[:, None] * K + offs_k[None, :], mask=in_r[:, None] & in_k[None, :], other=0.0)
        acc = _bf16_dot(drop_act, tl.trans(w), acc)

    tl.store(h_ptr + offs_m[:, None] * R + offs_r[None, :], acc.to(tl.bfloat16), mask=in_m[:, None] & in_r[None, :])


@triton.jit(do_not_specialize=["M", "m_pad", "rows_per_split", "first", "seed", "draw"])
def _swiglu_down_lora_a_bwd_kernel(
    gate_ptr,
    up_ptr,
    dact_base_ptr,
    gh_ptr,
    w_ptr,
    dgate_ptr,
    dup_ptr,
    dgu_fp8_ptr,
    dgu_scale_t_ptr,
    dw_part_ptr,
    M,
    m_pad,
    K,
    R,
    stride_g,
    stride_u,
    stride_dg,
    stride_du,
    rows_per_split,
    first,
    seed,
    draw,
    threads,
    keep,
    scale,
    HAS_DROP: tl.constexpr,
    NEED_DW: tl.constexpr,
    WRITE_FP8: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_k = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)

    k0 = pid_k * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
    in_k = offs_k < K
    offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
    in_r = offs_r < R

    if not WRITE_FP8:
        w_tile = tl.load(w_ptr + offs_r[:, None] * K + offs_k[None, :], mask=in_r[:, None] & in_k[None, :], other=0.0)
    dw_acc = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)

    m_start = pid_s * rows_per_split
    m_end = tl.minimum(m_start + rows_per_split, M)
    k_blocks = K // 128

    for m0 in range(m_start, m_end, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M).to(tl.int64)
        in_m = offs_m < m_end
        mask_mk = in_m[:, None] & in_k[None, :]

        gate = tl.load(gate_ptr + offs_m[:, None] * stride_g + offs_k[None, :], mask=mask_mk, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + offs_m[:, None] * stride_u + offs_k[None, :], mask=mask_mk, other=0.0).to(tl.float32)
        dact_base = tl.load(dact_base_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_mk, other=0.0)
        gh = tl.load(gh_ptr + offs_m[:, None] * R + offs_r[None, :], mask=in_m[:, None] & in_r[None, :], other=0.0)

        sig = tl.sigmoid(gate)
        silu_g = gate * sig
        act = (silu_g * up).to(tl.bfloat16)

        if HAS_DROP:
            kept = _philox_kept_tile(first, offs_m, k0, K, seed, draw, threads, keep, BLOCK_K=BLOCK_K)
            ks = kept.to(tl.float32) * scale
        if NEED_DW:
            if HAS_DROP:  # noqa: SIM108  Triton constexpr if skips untaken branch (ternary evaluates both)
                drop_act = (act.to(tl.float32) * ks).to(tl.bfloat16)
            else:
                drop_act = act
            dw_acc = _bf16_dot(tl.trans(gh), drop_act, dw_acc)

        if WRITE_FP8:
            w_tile = tl.load(
                w_ptr + offs_r[:, None] * K + offs_k[None, :], mask=in_r[:, None] & in_k[None, :], other=0.0
            )
        d_drop = _bf16_dot(gh, w_tile).to(tl.bfloat16)
        if HAS_DROP:  # noqa: SIM108  Triton constexpr if skips untaken branch (ternary evaluates both)
            dact_lora = (d_drop.to(tl.float32) * ks).to(tl.bfloat16)
        else:
            dact_lora = d_drop
        dact = (dact_base.to(tl.float32) + dact_lora.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

        dgate = (dact * up * (sig * (1.0 + gate * (1.0 - sig)))).to(tl.bfloat16)
        dup = (dact * silu_g).to(tl.bfloat16)
        tl.store(dgate_ptr + offs_m[:, None] * stride_dg + offs_k[None, :], dgate, mask=mask_mk)
        tl.store(dup_ptr + offs_m[:, None] * stride_du + offs_k[None, :], dup, mask=mask_mk)

        if WRITE_FP8:
            tl.static_assert(BLOCK_K == 128)
            dg_q, dg_s = quantize_row_groups(dgate.to(tl.float32))
            du_q, du_s = quantize_row_groups(dup.to(tl.float32))
            tl.store(dgu_fp8_ptr + offs_m[:, None] * (2 * K) + offs_k[None, :], dg_q, mask=mask_mk)
            tl.store(dgu_fp8_ptr + offs_m[:, None] * (2 * K) + (K + offs_k[None, :]), du_q, mask=mask_mk)
            tl.store(dgu_scale_t_ptr + pid_k * m_pad + offs_m, dg_s, mask=in_m)
            tl.store(dgu_scale_t_ptr + (k_blocks + pid_k) * m_pad + offs_m, du_s, mask=in_m)

    if NEED_DW:
        base_dw = pid_s * R * K
        if SINGLE_SPLIT:
            tl.store(
                dw_part_ptr + base_dw + offs_r[:, None] * K + offs_k[None, :],
                dw_acc.to(tl.bfloat16),
                mask=in_r[:, None] & in_k[None, :],
            )
        else:
            tl.store(
                dw_part_ptr + base_dw + offs_r[:, None] * K + offs_k[None, :],
                dw_acc,
                mask=in_r[:, None] & in_k[None, :],
            )


def _can_fuse_swiglu_down(
    gate: torch.Tensor,
    up: torch.Tensor,
    w_a: torch.Tensor,
    spec: tuple[float, int, int, int, int],
    write_fp8: bool,
) -> bool:
    if not (kernels_apply(gate) and gate.dtype == up.dtype == w_a.dtype == torch.bfloat16):
        return False
    if gate.ndim != 2 or up.shape != gate.shape or gate.stride(1) != 1 or up.stride(1) != 1:
        return False
    m, k = gate.shape
    if m == 0 or k % 8 != 0 or (write_fp8 and k % FP8_BLOCK_SIZE != 0):
        return False
    if not (w_a.is_contiguous() and w_a.shape[1] == k and 1 <= w_a.shape[0] <= FUSED_MAX_RANK):
        return False
    p, numel, first, _seed, _offset = spec
    return not (p > 0.0 and (numel % 8 != 0 or first % 8 != 0))


def swiglu_down_lora_a_fwd(
    gate: torch.Tensor,
    up: torch.Tensor,
    w_a: torch.Tensor,
    spec: tuple[float, int, int, int, int],
    *,
    write_bf16: bool,
    write_fp8: bool,
) -> tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor]:
    """One-pass ``SwiGLU(gate, up)`` + optional BF16/FP8 activation + ``dropout(act) @ w_a^T``."""
    m, k = gate.shape
    r = w_a.shape[0]
    if not _can_fuse_swiglu_down(gate, up, w_a, spec, write_fp8):
        act = (gate.float() * torch.sigmoid(gate.float()) * up.float()).to(gate.dtype)
        p, numel, first, seed, offset = spec
        if p > 0.0:
            drop_act, _ = dropout_rows(act, p, numel=numel, first=first, seed=seed, offset=offset)
            h = F.linear(drop_act.to(w_a.dtype), w_a)
        else:
            h = F.linear(act.to(w_a.dtype), w_a)
        act_fp8 = quantize_activation_1x128(act) if write_fp8 else None
        return (act if write_bf16 else None), act_fp8, h

    has_drop, first, seed_i, draw_i, threads, keep, scale = _unpack_spec(spec, gate.device)
    block_k = 128 if write_fp8 else 64
    block_m = 32 if write_fp8 else 64
    block_r = max(16, triton.next_power_of_2(r))

    act_bf16 = torch.empty((m, k), device=gate.device, dtype=gate.dtype) if write_bf16 else gate
    if write_fp8:
        act_fp8, act_scale_t = empty_fp8_rows(m, k, gate.device)
        m_pad = act_scale_t.shape[1]
    else:
        act_fp8 = act_scale_t = gate
        m_pad = m
    h = torch.empty((m, r), device=gate.device, dtype=gate.dtype)

    with _device_ctx(gate.device):
        _swiglu_down_lora_a_fwd_kernel[(triton.cdiv(m, block_m),)](
            gate,
            up,
            w_a,
            act_bf16,
            act_fp8,
            act_scale_t,
            h,
            m,
            m_pad,
            k,
            r,
            gate.stride(0),
            up.stride(0),
            first,
            seed_i,
            draw_i,
            threads,
            keep,
            scale,
            WRITE_BF16=write_bf16,
            WRITE_FP8=write_fp8,
            HAS_DROP=has_drop,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            BLOCK_R=block_r,
            num_warps=4,
            num_stages=2,
        )
    return (act_bf16 if write_bf16 else None), ((act_fp8, act_scale_t.t()) if write_fp8 else None), h


def swiglu_down_lora_a_bwd(
    gate: torch.Tensor,
    up: torch.Tensor,
    dact_base: torch.Tensor,
    gh: torch.Tensor,
    w_a: torch.Tensor,
    spec: tuple[float, int, int, int, int],
    *,
    need_dw: bool,
    write_fp8: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
    """One-pass fused ``down.lora_A`` backward + ``dact_base + dact_lora`` + ``SwiGLU`` backward into contiguous
    ``d_gate_up [M, 2*K]`` (and optional pre-quantized 1x128 FP8 ``d_gate_up``)."""
    m, k = gate.shape
    r = w_a.shape[0]
    if not (
        _can_fuse_swiglu_down(gate, up, w_a, spec, write_fp8)
        and dact_base.dtype == gh.dtype == torch.bfloat16
        and dact_base.is_contiguous()
        and gh.is_contiguous()
    ):
        g32, u32 = gate.float(), up.float()
        sig = torch.sigmoid(g32)
        silu_g = g32 * sig
        act = (silu_g * u32).to(gate.dtype)
        gh2 = gh.to(w_a.dtype)
        p, numel, first, seed, offset = spec
        if p > 0.0:
            drop_act, mask = dropout_rows(act, p, numel=numel, first=first, seed=seed, offset=offset)
            dw = torch.mm(gh2.t(), drop_act.to(w_a.dtype)) if need_dw else None
            d_drop = torch.mm(gh2, w_a)
            dact_lora = torch.ops.aten.native_dropout_backward(d_drop, mask, 1.0 / (1.0 - p))
        else:
            dw = torch.mm(gh2.t(), act.to(w_a.dtype)) if need_dw else None
            dact_lora = torch.mm(gh2, w_a)
        dact = (dact_base.float() + dact_lora.float()).to(gate.dtype).float()
        d_gate_up = torch.empty((m, 2 * k), device=gate.device, dtype=gate.dtype)
        d_gate_up[:, :k] = (dact * u32 * (sig * (1.0 + g32 * (1.0 - sig)))).to(gate.dtype)
        d_gate_up[:, k:] = (dact * silu_g).to(gate.dtype)
        dgu_fp8 = quantize_activation_1x128(d_gate_up) if write_fp8 else None
        return d_gate_up, dgu_fp8, dw

    has_drop, first, seed_i, draw_i, threads, keep, scale = _unpack_spec(spec, gate.device)
    block_k = 128 if write_fp8 else 64
    block_m = 32 if write_fp8 else 64
    block_r = max(16, triton.next_power_of_2(r))

    k_tiles = triton.cdiv(k, block_k)
    target_ctas = 2 * _sm_count(gate.device)
    if m <= 4096 and k_tiles >= _sm_count(gate.device):
        splits = 1
    else:
        splits = max(1, min(8, triton.cdiv(m, block_m), triton.cdiv(target_ctas, k_tiles)))
    rows_per_split = triton.cdiv(triton.cdiv(m, splits), block_m) * block_m
    splits = triton.cdiv(m, rows_per_split)
    single_split = splits == 1

    d_gate_up = torch.empty((m, 2 * k), device=gate.device, dtype=gate.dtype)
    dgate = d_gate_up[:, :k]
    dup = d_gate_up[:, k:]
    if write_fp8:
        dgu_fp8, dgu_scale_t = empty_fp8_rows(m, 2 * k, gate.device)
        m_pad = dgu_scale_t.shape[1]
    else:
        dgu_fp8 = dgu_scale_t = gate
        m_pad = m
    if not need_dw:
        dw_part = gate
    elif single_split:
        dw_part = torch.empty((r, k), device=gate.device, dtype=w_a.dtype)
    else:
        dw_part = torch.empty((splits, r, k), device=gate.device, dtype=torch.float32)

    with _device_ctx(gate.device):
        _swiglu_down_lora_a_bwd_kernel[(k_tiles, splits)](
            gate,
            up,
            dact_base,
            gh,
            w_a,
            dgate,
            dup,
            dgu_fp8,
            dgu_scale_t,
            dw_part,
            m,
            m_pad,
            k,
            r,
            gate.stride(0),
            up.stride(0),
            dgate.stride(0),
            dup.stride(0),
            rows_per_split,
            first,
            seed_i,
            draw_i,
            threads,
            keep,
            scale,
            HAS_DROP=has_drop,
            NEED_DW=need_dw,
            WRITE_FP8=write_fp8,
            SINGLE_SPLIT=single_split,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            BLOCK_R=block_r,
            num_warps=8 if write_fp8 else 4,
            num_stages=2,
        )
    dw = (dw_part if single_split else dw_part.sum(dim=0).to(w_a.dtype)) if need_dw else None
    return d_gate_up, ((dgu_fp8, dgu_scale_t.t()) if write_fp8 else None), dw


# --- Packed LoRA up-projection accumulate (1-way + residual, 2-way contiguous, 3-way split) ------------------------


@triton.jit(do_not_specialize=["rows"])
def _lora_up_add_res_kernel(
    base_ptr,
    res_ptr,
    h_ptr,
    w_ptr,
    y_ptr,
    rows,
    cols,
    scaling,
    base_stride,
    res_stride,
    h_stride,
    w_stride,
    y_stride,
    HAS_RES: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    col_tiles = tl.cdiv(cols, BLOCK_N)
    offs_m = (pid // col_tiles) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n = (pid % col_tiles) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    in_m, in_n = offs_m < rows, offs_n < cols
    in_tile = in_m[:, None] & in_n[None, :]
    base = tl.load(
        base_ptr + offs_m[:, None] * base_stride + offs_n[None, :],
        mask=in_tile,
        other=0.0,
        eviction_policy="evict_first",
    )
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, RANK, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        a = tl.load(h_ptr + offs_m[:, None] * h_stride + offs_k[None, :], mask=in_m[:, None], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * w_stride + offs_k[:, None], mask=in_n[None, :], other=0.0)
        acc = _bf16_dot(a, b, acc)
    lora = (acc * scaling).to(tl.bfloat16)
    y = (lora.to(tl.float32) + base.to(tl.float32)).to(tl.bfloat16)
    if HAS_RES:
        res = tl.load(res_ptr + offs_m[:, None] * res_stride + offs_n[None, :], mask=in_tile, other=0.0)
        y = (res.to(tl.float32) + y.to(tl.float32)).to(tl.bfloat16)
    tl.store(y_ptr + offs_m[:, None] * y_stride + offs_n[None, :], y, mask=in_tile)


@triton.jit(do_not_specialize=["rows"])
def _packed2_lora_up_kernel(
    base_ptr,
    h0_ptr,
    w0_ptr,
    h1_ptr,
    w1_ptr,
    y_ptr,
    rows,
    n0,
    n1,
    n0_tiles,
    s0,
    s1,
    base_stride,
    h0_stride,
    w0_stride,
    h1_stride,
    w1_stride,
    y_stride,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    in_m = offs_m < rows

    if pid_n < n0_tiles:
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        in_n = offs_n < n0
        col_base = offs_n
        in_tile = in_m[:, None] & in_n[None, :]
        base = tl.load(
            base_ptr + offs_m[:, None] * base_stride + col_base[None, :],
            mask=in_tile,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            a = tl.load(h0_ptr + offs_m[:, None] * h0_stride + offs_k[None, :], mask=in_m[:, None], other=0.0)
            b = tl.load(w0_ptr + offs_n[None, :] * w0_stride + offs_k[:, None], mask=in_n[None, :], other=0.0)
            acc = _bf16_dot(a, b, acc)
        lora = (acc * s0).to(tl.bfloat16)
        y = (lora.to(tl.float32) + base.to(tl.float32)).to(tl.bfloat16)
        tl.store(y_ptr + offs_m[:, None] * y_stride + col_base[None, :], y, mask=in_tile)
    else:
        offs_n = (pid_n - n0_tiles) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        in_n = offs_n < n1
        col_base = n0 + offs_n
        in_tile = in_m[:, None] & in_n[None, :]
        base = tl.load(
            base_ptr + offs_m[:, None] * base_stride + col_base[None, :],
            mask=in_tile,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            a = tl.load(h1_ptr + offs_m[:, None] * h1_stride + offs_k[None, :], mask=in_m[:, None], other=0.0)
            b = tl.load(w1_ptr + offs_n[None, :] * w1_stride + offs_k[:, None], mask=in_n[None, :], other=0.0)
            acc = _bf16_dot(a, b, acc)
        lora = (acc * s1).to(tl.bfloat16)
        y = (lora.to(tl.float32) + base.to(tl.float32)).to(tl.bfloat16)
        tl.store(y_ptr + offs_m[:, None] * y_stride + col_base[None, :], y, mask=in_tile)


@triton.jit(do_not_specialize=["rows"])
def _packed3_lora_up_split_kernel(
    base_ptr,
    h0_ptr,
    w0_ptr,
    h1_ptr,
    w1_ptr,
    h2_ptr,
    w2_ptr,
    y0_ptr,
    y1_ptr,
    y2_ptr,
    rows,
    n0,
    n1,
    n2,
    n0_tiles,
    n01_tiles,
    s0,
    s1,
    s2,
    base_stride,
    h0_stride,
    w0_stride,
    h1_stride,
    w1_stride,
    h2_stride,
    w2_stride,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    in_m = offs_m < rows

    if pid_n < n0_tiles:
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        in_n = offs_n < n0
        col_base = offs_n
        in_tile = in_m[:, None] & in_n[None, :]
        base = tl.load(
            base_ptr + offs_m[:, None] * base_stride + col_base[None, :],
            mask=in_tile,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            a = tl.load(h0_ptr + offs_m[:, None] * h0_stride + offs_k[None, :], mask=in_m[:, None], other=0.0)
            b = tl.load(w0_ptr + offs_n[None, :] * w0_stride + offs_k[:, None], mask=in_n[None, :], other=0.0)
            acc = _bf16_dot(a, b, acc)
        y = (((acc * s0).to(tl.bfloat16)).to(tl.float32) + base.to(tl.float32)).to(tl.bfloat16)
        tl.store(y0_ptr + offs_m[:, None] * n0 + offs_n[None, :], y, mask=in_tile)
    elif pid_n < n01_tiles:
        offs_n = (pid_n - n0_tiles) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        in_n = offs_n < n1
        col_base = n0 + offs_n
        in_tile = in_m[:, None] & in_n[None, :]
        base = tl.load(
            base_ptr + offs_m[:, None] * base_stride + col_base[None, :],
            mask=in_tile,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            a = tl.load(h1_ptr + offs_m[:, None] * h1_stride + offs_k[None, :], mask=in_m[:, None], other=0.0)
            b = tl.load(w1_ptr + offs_n[None, :] * w1_stride + offs_k[:, None], mask=in_n[None, :], other=0.0)
            acc = _bf16_dot(a, b, acc)
        y = (((acc * s1).to(tl.bfloat16)).to(tl.float32) + base.to(tl.float32)).to(tl.bfloat16)
        tl.store(y1_ptr + offs_m[:, None] * n1 + offs_n[None, :], y, mask=in_tile)
    else:
        offs_n = (pid_n - n01_tiles) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        in_n = offs_n < n2
        col_base = n0 + n1 + offs_n
        in_tile = in_m[:, None] & in_n[None, :]
        base = tl.load(
            base_ptr + offs_m[:, None] * base_stride + col_base[None, :],
            mask=in_tile,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            a = tl.load(h2_ptr + offs_m[:, None] * h2_stride + offs_k[None, :], mask=in_m[:, None], other=0.0)
            b = tl.load(w2_ptr + offs_n[None, :] * w2_stride + offs_k[:, None], mask=in_n[None, :], other=0.0)
            acc = _bf16_dot(a, b, acc)
        y = (((acc * s2).to(tl.bfloat16)).to(tl.float32) + base.to(tl.float32)).to(tl.bfloat16)
        tl.store(y2_ptr + offs_m[:, None] * n2 + offs_n[None, :], y, mask=in_tile)


def _can_stream_up(rank: int, dtype: torch.dtype, t: torch.Tensor) -> bool:
    return kernels_apply(t) and dtype == torch.bfloat16 and rank >= 16 and (rank & (rank - 1)) == 0 and rank <= 256


def lora_up_add(
    base: torch.Tensor,
    h: torch.Tensor,
    w_b: torch.Tensor,
    scaling: float,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """``bf16(bf16(scaling * h @ w_b^T) + base)`` (+ ``residual`` when given) in one streaming Triton pass."""
    rows, cols = base.shape
    rank = h.shape[1]
    if not (
        _can_stream_up(rank, base.dtype, base)
        and h.dtype == w_b.dtype == torch.bfloat16
        and base.is_contiguous()
        and h.is_contiguous()
        and w_b.is_contiguous()
        and (residual is None or (residual.dtype == torch.bfloat16 and residual.is_contiguous()))
    ):
        y = torch.addmm(base, h.to(base.dtype), w_b.to(base.dtype).t(), alpha=scaling)
        return y if residual is None else (residual + y)
    y = torch.empty_like(base)
    block_m, block_n, block_k = 64, 128, min(64, rank)
    grid = (triton.cdiv(rows, block_m) * triton.cdiv(cols, block_n),)
    with _device_ctx(base.device):
        _lora_up_add_res_kernel[grid](
            base,
            base if residual is None else residual,
            h,
            w_b,
            y,
            rows,
            cols,
            float(scaling),
            base.stride(0),
            base.stride(0) if residual is None else residual.stride(0),
            h.stride(0),
            w_b.stride(0),
            y.stride(0),
            HAS_RES=residual is not None,
            RANK=rank,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=1,
        )
    return y


def packed2_lora_up(
    base: torch.Tensor,
    h0: torch.Tensor,
    w0: torch.Tensor,
    s0: float,
    h1: torch.Tensor,
    w1: torch.Tensor,
    s1: float,
) -> torch.Tensor:
    """Two-way packed ``base + scaling * h @ w_b^T`` into one contiguous ``[M, N0 + N1]`` output."""
    rows, total = base.shape
    n0, n1 = w0.shape[0], w1.shape[0]
    rank = h0.shape[1]
    if not (
        total == n0 + n1
        and h1.shape[1] == rank
        and _can_stream_up(rank, base.dtype, base)
        and base.is_contiguous()
        and h0.dtype == h1.dtype == w0.dtype == w1.dtype == torch.bfloat16
        and h0.is_contiguous()
        and h1.is_contiguous()
        and w0.is_contiguous()
        and w1.is_contiguous()
    ):
        y = torch.empty_like(base)
        y[:, :n0] = torch.addmm(base[:, :n0], h0.to(base.dtype), w0.to(base.dtype).t(), alpha=s0)
        y[:, n0:] = torch.addmm(base[:, n0:], h1.to(base.dtype), w1.to(base.dtype).t(), alpha=s1)
        return y
    y = torch.empty_like(base)
    block_m, block_n, block_k = 64, 128, min(64, rank)
    n0_tiles = triton.cdiv(n0, block_n)
    n1_tiles = triton.cdiv(n1, block_n)
    with _device_ctx(base.device):
        _packed2_lora_up_kernel[(triton.cdiv(rows, block_m), n0_tiles + n1_tiles)](
            base,
            h0,
            w0,
            h1,
            w1,
            y,
            rows,
            n0,
            n1,
            n0_tiles,
            float(s0),
            float(s1),
            base.stride(0),
            h0.stride(0),
            w0.stride(0),
            h1.stride(0),
            w1.stride(0),
            y.stride(0),
            RANK=rank,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=1,
        )
    return y


def packed3_lora_up_split(
    base: torch.Tensor,
    h0: torch.Tensor,
    w0: torch.Tensor,
    s0: float,
    h1: torch.Tensor,
    w1: torch.Tensor,
    s1: float,
    h2: torch.Tensor,
    w2: torch.Tensor,
    s2: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three-way packed ``base + scaling * h @ w_b^T`` emitting three contiguous outputs ``(y0, y1, y2)``."""
    rows, total = base.shape
    n0, n1, n2 = w0.shape[0], w1.shape[0], w2.shape[0]
    rank = h0.shape[1]
    if not (
        total == n0 + n1 + n2
        and h1.shape[1] == h2.shape[1] == rank
        and _can_stream_up(rank, base.dtype, base)
        and base.is_contiguous()
        and h0.dtype == h1.dtype == h2.dtype == w0.dtype == w1.dtype == w2.dtype == torch.bfloat16
        and h0.is_contiguous()
        and h1.is_contiguous()
        and h2.is_contiguous()
        and w0.is_contiguous()
        and w1.is_contiguous()
        and w2.is_contiguous()
    ):
        y0 = torch.addmm(base[:, :n0].contiguous(), h0.to(base.dtype), w0.to(base.dtype).t(), alpha=s0)
        y1 = torch.addmm(base[:, n0 : n0 + n1].contiguous(), h1.to(base.dtype), w1.to(base.dtype).t(), alpha=s1)
        y2 = torch.addmm(base[:, n0 + n1 :].contiguous(), h2.to(base.dtype), w2.to(base.dtype).t(), alpha=s2)
        return y0, y1, y2
    y0 = torch.empty((rows, n0), device=base.device, dtype=base.dtype)
    y1 = torch.empty((rows, n1), device=base.device, dtype=base.dtype)
    y2 = torch.empty((rows, n2), device=base.device, dtype=base.dtype)
    block_m, block_n, block_k = 64, 128, min(64, rank)
    n0_tiles = triton.cdiv(n0, block_n)
    n1_tiles = triton.cdiv(n1, block_n)
    n2_tiles = triton.cdiv(n2, block_n)
    with _device_ctx(base.device):
        _packed3_lora_up_split_kernel[(triton.cdiv(rows, block_m), n0_tiles + n1_tiles + n2_tiles)](
            base,
            h0,
            w0,
            h1,
            w1,
            h2,
            w2,
            y0,
            y1,
            y2,
            rows,
            n0,
            n1,
            n2,
            n0_tiles,
            n0_tiles + n1_tiles,
            float(s0),
            float(s1),
            float(s2),
            base.stride(0),
            h0.stride(0),
            w0.stride(0),
            h1.stride(0),
            w1.stride(0),
            h2.stride(0),
            w2.stride(0),
            RANK=rank,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=1,
        )
    return y0, y1, y2


# --- Single-load fused Q+K norm + RoPE (1 launch instead of 2; half the HBM loads) ---------------------------------


@triton.jit(do_not_specialize=["n_tokens", "seq", "cos_stride", "sin_stride"])
def _fused_qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    n_tokens,
    seq,
    cos_stride,
    sin_stride,
    q_heads,
    k_heads,
    q_tiles,
    q_eps,
    k_eps,
    HALF_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    tile_h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, HALF_DIM)
    pos = (token % seq) * (2 * HALF_DIM)
    b_cos = (token // seq) * cos_stride + pos
    b_sin = (token // seq) * sin_stride + pos
    cos_lo = tl.load(cos_ptr + b_cos + d).to(tl.float32)[None, :]
    cos_hi = tl.load(cos_ptr + b_cos + HALF_DIM + d).to(tl.float32)[None, :]
    sin_lo = tl.load(sin_ptr + b_sin + d).to(tl.float32)[None, :]
    sin_hi = tl.load(sin_ptr + b_sin + HALF_DIM + d).to(tl.float32)[None, :]

    out_ty = q_out_ptr.dtype.element_ty
    if tile_h < q_tiles:
        h = tile_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = (h < q_heads)[:, None]
        rows = (token * q_heads + h)[:, None] * (2 * HALF_DIM)
        x_lo = tl.load(q_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        x_hi = tl.load(q_ptr + rows + HALF_DIM + d[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(x_lo * x_lo, axis=1) + tl.sum(x_hi * x_hi, axis=1)) / (2 * HALF_DIM) + q_eps)[:, None]
        w_lo = tl.load(qw_ptr + d).to(tl.float32)[None, :]
        w_hi = tl.load(qw_ptr + HALF_DIM + d).to(tl.float32)[None, :]
        n_lo = ((x_lo * rstd).to(out_ty).to(tl.float32) * w_lo).to(out_ty).to(tl.float32)
        n_hi = ((x_hi * rstd).to(out_ty).to(tl.float32) * w_hi).to(out_ty).to(tl.float32)
        o_lo = ((n_lo * cos_lo).to(out_ty).to(tl.float32) + (-n_hi * sin_lo).to(out_ty).to(tl.float32)).to(out_ty)
        o_hi = ((n_hi * cos_hi).to(out_ty).to(tl.float32) + (n_lo * sin_hi).to(out_ty).to(tl.float32)).to(out_ty)
        tl.store(q_out_ptr + rows + d[None, :], o_lo, mask=mask)
        tl.store(q_out_ptr + rows + HALF_DIM + d[None, :], o_hi, mask=mask)
    else:
        h = (tile_h - q_tiles) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = (h < k_heads)[:, None]
        rows = (token * k_heads + h)[:, None] * (2 * HALF_DIM)
        x_lo = tl.load(k_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        x_hi = tl.load(k_ptr + rows + HALF_DIM + d[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(x_lo * x_lo, axis=1) + tl.sum(x_hi * x_hi, axis=1)) / (2 * HALF_DIM) + k_eps)[:, None]
        w_lo = tl.load(kw_ptr + d).to(tl.float32)[None, :]
        w_hi = tl.load(kw_ptr + HALF_DIM + d).to(tl.float32)[None, :]
        n_lo = ((x_lo * rstd).to(out_ty).to(tl.float32) * w_lo).to(out_ty).to(tl.float32)
        n_hi = ((x_hi * rstd).to(out_ty).to(tl.float32) * w_hi).to(out_ty).to(tl.float32)
        o_lo = ((n_lo * cos_lo).to(out_ty).to(tl.float32) + (-n_hi * sin_lo).to(out_ty).to(tl.float32)).to(out_ty)
        o_hi = ((n_hi * cos_hi).to(out_ty).to(tl.float32) + (n_lo * sin_hi).to(out_ty).to(tl.float32)).to(out_ty)
        tl.store(k_out_ptr + rows + d[None, :], o_lo, mask=mask)
        tl.store(k_out_ptr + rows + HALF_DIM + d[None, :], o_hi, mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "seq", "cos_stride", "sin_stride"])
def _fused_qk_norm_rope_bwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    dq_out_ptr,
    dk_out_ptr,
    dq_ptr,
    dk_ptr,
    n_tokens,
    seq,
    cos_stride,
    sin_stride,
    q_heads,
    k_heads,
    q_tiles,
    q_eps,
    k_eps,
    HALF_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    tile_h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, HALF_DIM)
    pos = (token % seq) * (2 * HALF_DIM)
    b_cos = (token // seq) * cos_stride + pos
    b_sin = (token // seq) * sin_stride + pos
    cos_lo = tl.load(cos_ptr + b_cos + d).to(tl.float32)[None, :]
    cos_hi = tl.load(cos_ptr + b_cos + HALF_DIM + d).to(tl.float32)[None, :]
    sin_lo = tl.load(sin_ptr + b_sin + d).to(tl.float32)[None, :]
    sin_hi = tl.load(sin_ptr + b_sin + HALF_DIM + d).to(tl.float32)[None, :]

    dx_ty = dq_ptr.dtype.element_ty
    if tile_h < q_tiles:
        h = tile_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = (h < q_heads)[:, None]
        rows = (token * q_heads + h)[:, None] * (2 * HALF_DIM)
        x_lo = tl.load(q_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        x_hi = tl.load(q_ptr + rows + HALF_DIM + d[None, :], mask=mask, other=0.0).to(tl.float32)
        do_lo = tl.load(dq_out_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        do_hi = tl.load(dq_out_ptr + rows + HALF_DIM + d[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(x_lo * x_lo, axis=1) + tl.sum(x_hi * x_hi, axis=1)) / (2 * HALF_DIM) + q_eps)[:, None]
        w_lo = tl.load(qw_ptr + d).to(tl.float32)[None, :]
        w_hi = tl.load(qw_ptr + HALF_DIM + d).to(tl.float32)[None, :]
        dn_lo = (
            ((do_lo * cos_lo).to(dx_ty).to(tl.float32) + (do_hi * sin_hi).to(dx_ty).to(tl.float32))
            .to(dx_ty)
            .to(tl.float32)
        )
        dn_hi = (
            ((do_hi * cos_hi).to(dx_ty).to(tl.float32) + (-do_lo * sin_lo).to(dx_ty).to(tl.float32))
            .to(dx_ty)
            .to(tl.float32)
        )
        g_lo = (dn_lo * w_lo).to(dx_ty).to(tl.float32)
        g_hi = (dn_hi * w_hi).to(dx_ty).to(tl.float32)
        xh_lo, xh_hi = x_lo * rstd, x_hi * rstd
        mean_dot = ((tl.sum(g_lo * xh_lo, axis=1) + tl.sum(g_hi * xh_hi, axis=1)) / (2 * HALF_DIM))[:, None]
        dx_lo = (rstd * (g_lo - xh_lo * mean_dot)).to(dx_ty)
        dx_hi = (rstd * (g_hi - xh_hi * mean_dot)).to(dx_ty)
        tl.store(dq_ptr + rows + d[None, :], dx_lo, mask=mask)
        tl.store(dq_ptr + rows + HALF_DIM + d[None, :], dx_hi, mask=mask)
    else:
        h = (tile_h - q_tiles) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = (h < k_heads)[:, None]
        rows = (token * k_heads + h)[:, None] * (2 * HALF_DIM)
        x_lo = tl.load(k_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        x_hi = tl.load(k_ptr + rows + HALF_DIM + d[None, :], mask=mask, other=0.0).to(tl.float32)
        do_lo = tl.load(dk_out_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
        do_hi = tl.load(dk_out_ptr + rows + HALF_DIM + d[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(x_lo * x_lo, axis=1) + tl.sum(x_hi * x_hi, axis=1)) / (2 * HALF_DIM) + k_eps)[:, None]
        w_lo = tl.load(kw_ptr + d).to(tl.float32)[None, :]
        w_hi = tl.load(kw_ptr + HALF_DIM + d).to(tl.float32)[None, :]
        dn_lo = (
            ((do_lo * cos_lo).to(dx_ty).to(tl.float32) + (do_hi * sin_hi).to(dx_ty).to(tl.float32))
            .to(dx_ty)
            .to(tl.float32)
        )
        dn_hi = (
            ((do_hi * cos_hi).to(dx_ty).to(tl.float32) + (-do_lo * sin_lo).to(dx_ty).to(tl.float32))
            .to(dx_ty)
            .to(tl.float32)
        )
        g_lo = (dn_lo * w_lo).to(dx_ty).to(tl.float32)
        g_hi = (dn_hi * w_hi).to(dx_ty).to(tl.float32)
        xh_lo, xh_hi = x_lo * rstd, x_hi * rstd
        mean_dot = ((tl.sum(g_lo * xh_lo, axis=1) + tl.sum(g_hi * xh_hi, axis=1)) / (2 * HALF_DIM))[:, None]
        dx_lo = (rstd * (g_lo - xh_lo * mean_dot)).to(dx_ty)
        dx_hi = (rstd * (g_hi - xh_hi * mean_dot)).to(dx_ty)
        tl.store(dk_ptr + rows + d[None, :], dx_lo, mask=mask)
        tl.store(dk_ptr + rows + HALF_DIM + d[None, :], dx_hi, mask=mask)


def _rope_table(table: torch.Tensor) -> tuple[torch.Tensor, int]:
    if table.stride(-1) != 1 or table.stride(-2) != table.shape[-1]:
        table = table.contiguous()
    return table, table.stride(0) if table.shape[0] > 1 else 0


class _FusedQKNormRope(torch.autograd.Function):
    """One-launch Q+K weighted RMSNorm + RoPE on ``[B, S, H, D]`` returning ``[B, H, S, D]`` views."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        qw: torch.Tensor,
        kw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_eps: float,
        k_eps: float,
    ):
        q, k = q.contiguous(), k.contiguous()
        qw, kw = qw.contiguous(), kw.contiguous()
        batch, seq, q_heads, head_dim = q.shape
        k_heads = k.shape[2]
        tokens = batch * seq
        (cos, cos_stride), (sin, sin_stride) = _rope_table(cos), _rope_table(sin)
        q_out, k_out = torch.empty_like(q), torch.empty_like(k)
        block_h = min(triton.next_power_of_2(max(q_heads, k_heads)), 8)
        q_tiles = triton.cdiv(q_heads, block_h)
        k_tiles = triton.cdiv(k_heads, block_h)
        with _device_ctx(q.device):
            _fused_qk_norm_rope_fwd_kernel[(tokens, q_tiles + k_tiles)](
                q,
                k,
                qw,
                kw,
                cos,
                sin,
                q_out,
                k_out,
                tokens,
                seq,
                cos_stride,
                sin_stride,
                q_heads,
                k_heads,
                q_tiles,
                q_eps,
                k_eps,
                HALF_DIM=head_dim // 2,
                BLOCK_H=block_h,
                num_warps=2,
            )
        ctx.save_for_backward(q, k, qw, kw, cos, sin)
        ctx.meta = (q_eps, k_eps, cos_stride, sin_stride, block_h, q_tiles, k_tiles)
        return q_out.transpose(1, 2), k_out.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        q, k, qw, kw, cos, sin = ctx.saved_tensors
        q_eps, k_eps, cos_stride, sin_stride, block_h, q_tiles, k_tiles = ctx.meta
        batch, seq, q_heads, head_dim = q.shape
        k_heads = k.shape[2]
        tokens = batch * seq
        dq_out = grad_q.transpose(1, 2).contiguous()
        dk_out = grad_k.transpose(1, 2).contiguous()
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        with _device_ctx(q.device):
            _fused_qk_norm_rope_bwd_kernel[(tokens, q_tiles + k_tiles)](
                q,
                k,
                qw,
                kw,
                cos,
                sin,
                dq_out,
                dk_out,
                dq,
                dk,
                tokens,
                seq,
                cos_stride,
                sin_stride,
                q_heads,
                k_heads,
                q_tiles,
                q_eps,
                k_eps,
                HALF_DIM=head_dim // 2,
                BLOCK_H=block_h,
                num_warps=2,
            )
        return dq, dk, None, None, None, None, None, None


def _rotate_half_eager(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _qk_norm_rope_eager(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    x32 = x.float()
    normed = (weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)).transpose(1, 2)
    return (normed * cos.unsqueeze(1)) + (_rotate_half_eager(normed) * sin.unsqueeze(1))


def fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_eps: float,
    k_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-launch single-load weighted QK-norm + RoPE for Qwen3 attention."""
    head_dim = q.shape[-1]
    tables_fit = (
        q.ndim == 4
        and k.ndim == 4
        and q.shape[:2] == k.shape[:2]
        and q.shape[3] == k.shape[3]
        and cos.ndim == 3
        and sin.ndim == 3
        and cos.shape == sin.shape
        and cos.shape[0] in (1, q.shape[0])
        and cos.shape[1] == q.shape[1]
        and cos.shape[2] == head_dim
    )
    if (
        kernels_apply(q)
        and q.numel() > 0
        and k.numel() > 0
        and tables_fit
        and head_dim >= 32
        and (head_dim & (head_dim - 1)) == 0
        and q.dtype == k.dtype == qw.dtype == kw.dtype == cos.dtype == sin.dtype
        and qw.ndim == 1
        and kw.ndim == 1
        and qw.shape[0] == kw.shape[0] == head_dim
        and not qw.requires_grad
        and not kw.requires_grad
    ):
        return _FusedQKNormRope.apply(q, k, qw, kw, cos, sin, q_eps, k_eps)
    return _qk_norm_rope_eager(q, qw, cos, sin, q_eps), _qk_norm_rope_eager(k, kw, cos, sin, k_eps)


def fp8_block_multiple(width: int) -> bool:
    return width % FP8_BLOCK_SIZE == 0
