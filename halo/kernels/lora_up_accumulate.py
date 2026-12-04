"""A LoRA linear's up projection ``base + scaling * h @ lora_B^T`` as one streaming Triton pass: each output tile reads
its ``base`` tile once and writes once, where torch's ``addmm`` copies ``base`` into a new output and then runs a beta=1
GEMM over it. It rounds ``scaling * acc`` to bf16 before adding ``base``, as cuBLAS's SM90, SM100 and SM103 kernels do; a
probe at first use per scaling, rank and width checks the two agree bit for bit, and a refusal or a mismatch keeps
``addmm``."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import cuda_capability, unmeasured_refusal

logger = logging.getLogger(__name__)

# ``HALO_LORA_UP_STREAM=0`` keeps torch's addmm everywhere.
_STREAM_ENABLED = env_flag("HALO_LORA_UP_STREAM", True)
# Ranks the stream takes are multiples of 16 (tl.dot's inner step) up to the largest at which it was measured faster
# than addmm, per compute capability it was measured on (bit-equal to addmm on each): the H200 from 2.6x at rank 16 to
# 1.1x at 256; the B200 and the B300 1.4-1.5x at rank 64, within 10 % at 128 and slower at 256 (widths >= 4096).
RANK_MULTIPLE = 16
MEASURED_MAX_RANK = {(9, 0): 256, (10, 0): 64, (10, 3): 64}
# Row counts of the first-use probe, each against torch.addmm on its own random operands.
_PROBE_ROWS = (1, 127, 1024, 4096)

_probe_verdicts: dict[tuple[int, float, int, int], bool] = {}
_warned_unmeasured: set[int] = set()


# Not specialized on the row count, so a new token count compiles no new variant.
@triton.jit(do_not_specialize=["rows"])
def _lora_up_accumulate_kernel(
    base_ptr,
    h_ptr,
    w_ptr,
    y_ptr,
    rows,
    cols,
    scaling,
    base_stride,
    h_stride,
    w_stride,
    y_stride,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    col_tiles = tl.cdiv(cols, BLOCK_N)
    offs_m = (pid // col_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = (pid % col_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    in_m, in_n = offs_m < rows, offs_n < cols
    in_tile = in_m[:, None] & in_n[None, :]
    # base first, so its load is in flight while the dot runs; nothing reads it again.
    base = tl.load(
        base_ptr + offs_m[:, None] * base_stride + offs_n[None, :],
        mask=in_tile,
        other=0.0,
        eviction_policy="evict_first",
    )
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, RANK, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(h_ptr + offs_m[:, None] * h_stride + offs_k[None, :], mask=in_m[:, None], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * w_stride + offs_k[:, None], mask=in_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
    lora = (acc * scaling).to(tl.bfloat16)
    y = (lora.to(tl.float32) + base.to(tl.float32)).to(tl.bfloat16)
    tl.store(y_ptr + offs_m[:, None] * y_stride + offs_n[None, :], y, mask=in_tile)


def _launch(
    base: torch.Tensor,
    h: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    y: torch.Tensor,
    block_m: int = 64,
    block_n: int = 128,
    block_k: int = 64,
    warps: int = 4,
) -> torch.Tensor:
    rows, cols = base.shape
    rank = h.shape[1]
    grid = (triton.cdiv(rows, block_m) * triton.cdiv(cols, block_n),)
    _lora_up_accumulate_kernel[grid](
        base,
        h,
        lora_b,
        y,
        rows,
        cols,
        scaling,
        base.stride(0),
        h.stride(0),
        lora_b.stride(0),
        y.stride(0),
        RANK=rank,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=min(block_k, rank),
        num_warps=warps,
        num_stages=1,
    )
    return y


@torch.library.custom_op("halo::lora_up_accumulate", mutates_args=())
def lora_up_accumulate_op(base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> torch.Tensor:
    """``bf16(bf16(scaling * h @ lora_b^T) + base)`` on contiguous bf16 rows ``base [M, N]``, ``h [M, r]``,
    ``lora_b [N, r]``; one op, so a checkpoint policy can keep or replay it whole."""
    return _launch(base, h, lora_b, scaling, torch.empty_like(base))


@lora_up_accumulate_op.register_fake
def _lora_up_accumulate_fake(
    base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor, scaling: float
) -> torch.Tensor:
    return torch.empty_like(base)


def _operand_refusal(base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor, max_rank: int) -> str | None:
    if not base.dtype == h.dtype == lora_b.dtype == torch.bfloat16:
        return f"dtypes {base.dtype}, {h.dtype}, {lora_b.dtype}: the stream is bf16 only"
    rank = h.shape[-1]
    if not rank or rank % RANK_MULTIPLE or rank > max_rank:
        return f"rank {rank}: the stream takes multiples of {RANK_MULTIPLE} up to {max_rank} on this device"
    if base.dim() != 2 or h.shape[0] != base.shape[0] or lora_b.shape != (base.shape[1], rank):
        return f"shapes {tuple(base.shape)}, {tuple(h.shape)}, {tuple(lora_b.shape)}: not base [M, N], h [M, r], lora_B [N, r]"
    if not (base.is_contiguous() and h.is_contiguous() and lora_b.is_contiguous()):
        return "the stream takes contiguous rows"
    return None


def _device_refusal(device: torch.device) -> str | None:
    """Why the stream does not run on ``device``, or None; an unmeasured CUDA device is logged once as a warning."""
    if not _STREAM_ENABLED:
        return "HALO_LORA_UP_STREAM=0"
    if device.type != "cuda":
        return f"device {device.type}: the stream is a CUDA kernel"
    unmeasured = unmeasured_refusal(device, MEASURED_MAX_RANK, "the LoRA up-projection stream")
    if unmeasured is not None and device.index not in _warned_unmeasured:
        _warned_unmeasured.add(device.index)
        logger.warning(f"{unmeasured}; the LoRA up projection keeps torch.addmm there.")
    return unmeasured


def lora_up_accumulate_refusal(base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor) -> str | None:
    """Why the stream does not run on these operands, or None."""
    return _device_refusal(base.device) or _operand_refusal(
        base, h, lora_b, MEASURED_MAX_RANK[cuda_capability(base.device)]
    )


def _probe(device: torch.device, scaling: float, rank: int, cols: int) -> bool:
    """Whether the stream equals ``torch.addmm`` bit for bit on random operands at :data:`_PROBE_ROWS`, drawn from a
    private generator so the training RNG stream does not move."""
    generator = torch.Generator(device=device).manual_seed(rank * 1_000_003 + cols)
    for rows in _PROBE_ROWS:
        base, h = (
            torch.randn(rows, n, device=device, dtype=torch.bfloat16, generator=generator) for n in (cols, rank)
        )
        lora_b = torch.randn(cols, rank, device=device, dtype=torch.bfloat16, generator=generator) * rank**-0.5
        streamed = torch.ops.halo.lora_up_accumulate(base, h, lora_b, scaling)
        if not torch.equal(
            streamed.view(torch.int16), torch.addmm(base, h, lora_b.t(), alpha=scaling).view(torch.int16)
        ):
            return False
    return True


def lora_up_accumulate(base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> torch.Tensor:
    """``torch.addmm(base, h, lora_b.t(), alpha=scaling)``'s result: streamed where the operands qualify and the
    first-use probe for this scaling, rank and width found the stream bit-equal to it, else that ``addmm``."""
    if lora_up_accumulate_refusal(base, h, lora_b) is None:
        key = (base.device.index, float(scaling), h.shape[1], base.shape[1])
        verdict = _probe_verdicts.get(key)
        if verdict is None:
            with torch.no_grad():
                verdict = _probe_verdicts[key] = _probe(base.device, float(scaling), h.shape[1], base.shape[1])
            if not verdict:
                logger.warning(
                    f"LoRA up projection at scaling {scaling}, rank {h.shape[1]}, width {base.shape[1]}: the stream "
                    f"differs from torch.addmm on the probe, so addmm runs there."
                )
        if verdict:
            return torch.ops.halo.lora_up_accumulate(base, h, lora_b, scaling)
    return torch.addmm(base, h, lora_b.t(), alpha=scaling)
