"""A LoRA linear's up projection ``base + scaling * h @ lora_B^T`` as one streaming Triton pass: each output tile reads
its ``base`` tile once and writes once, where torch's ``addmm`` copies ``base`` into a new output and then runs a beta=1
GEMM over it. It rounds ``scaling * acc`` to bf16 before adding ``base``, as cuBLAS's SM90, SM100 and SM103 kernels do; a
probe at first use per scaling, rank and width checks the two agree bit for bit, and a refusal or a mismatch keeps
``addmm``."""

from __future__ import annotations

import logging
from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import is_fake
from torch.utils._python_dispatch import _disable_current_modes

from halo.env import env_flag
from halo.hardware import cuda_capability, unmeasured_refusal

logger = logging.getLogger(__name__)

# ``HALO_LORA_UP_STREAM=0`` keeps torch's addmm everywhere.
_STREAM_ENABLED = env_flag("HALO_LORA_UP_STREAM", True)
# Ranks the stream takes are powers of two from 16 (tl.dot's smallest inner step; the kernel's K tile divides them) up
# to the largest at which it was measured faster than addmm, per compute capability it was measured on (bit-equal to
# addmm on each): the H200 from 2.6x at rank 16 to 1.1x at 256; the B200 and the B300 1.4-1.5x at rank 64, within 10 %
# at 128 and slower at 256 (widths >= 4096).
RANK_MIN = 16
MEASURED_MAX_RANK = {(9, 0): 256, (10, 0): 64, (10, 3): 64}
# The kernel's offsets are 32-bit: an operand of this many elements or more keeps addmm.
MAX_ELEMENTS = 2**31
# Row counts of the first-use probe, each against torch.addmm on its own random operands.
_PROBE_ROWS = (1, 127, 1024, 4096)

_probe_verdicts: dict[tuple[int, float, int, int], bool] = {}
_warned_unmeasured: set[int] = set()
# Per device, why the stream does not run there (None where it does) and its largest rank there: fixed for the run, and
# read on every call of the up projection.
_device_verdicts: dict[torch.device, tuple[str | None, int]] = {}
# True while lora_up_accumulate calls the op on operands its refusal has just checked; a direct call checks them.
_operands_checked = False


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
    tl.static_assert(RANK % BLOCK_K == 0)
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
    # Triton launches on the current device and its current stream: make them the operands' where they differ (the
    # context costs host time on every call, and the operands' device is nearly always the current one).
    same = base.device.index == torch.cuda.current_device()
    with nullcontext() if same else torch.cuda.device(base.device):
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
    ``lora_b [N, r]`` on one device, ``r`` a power of two from 16; one op, so a checkpoint policy can keep or replay it
    whole. Operands outside that contract raise; which devices and ranks it runs on is :func:`lora_up_accumulate`'s
    rule."""
    if not _operands_checked:
        _raise_on_contract(base, h, lora_b)
    return _launch(base, h, lora_b, scaling, torch.empty_like(base))


@lora_up_accumulate_op.register_fake
def _lora_up_accumulate_fake(
    base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor, scaling: float
) -> torch.Tensor:
    _raise_on_contract(base, h, lora_b)
    return torch.empty_like(base)


def _contract_refusal(base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor) -> str | None:
    """Why the kernel cannot take these operands, or None: dtypes, shapes, layout, one device, 32-bit offsets, and a
    rank the kernel's K tile divides."""
    if not base.dtype == h.dtype == lora_b.dtype == torch.bfloat16:
        return f"dtypes {base.dtype}, {h.dtype}, {lora_b.dtype}: the stream is bf16 only"
    if not (base.dim() == h.dim() == lora_b.dim() == 2):
        return f"{base.dim()}-D base, {h.dim()}-D h, {lora_b.dim()}-D lora_B: the stream takes matrices"
    rank = h.shape[1]
    if h.shape[0] != base.shape[0] or lora_b.shape != (base.shape[1], rank):
        return f"shapes {tuple(base.shape)}, {tuple(h.shape)}, {tuple(lora_b.shape)}: not base [M, N], h [M, r], lora_B [N, r]"
    if not base.device == h.device == lora_b.device:
        return f"devices {base.device}, {h.device}, {lora_b.device}: the stream takes operands on one device"
    if not (base.is_contiguous() and h.is_contiguous() and lora_b.is_contiguous()):
        return "the stream takes contiguous rows"
    if max(base.numel(), h.numel(), lora_b.numel()) >= MAX_ELEMENTS:
        return f"an operand of {MAX_ELEMENTS} elements or more: the stream's offsets are 32-bit"
    if rank < RANK_MIN or rank & (rank - 1):
        return f"rank {rank}: the stream takes powers of two from {RANK_MIN}"
    return None


def _raise_on_contract(base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor) -> None:
    if reason := _contract_refusal(base, h, lora_b):
        raise ValueError(f"halo::lora_up_accumulate: {reason}")


def _operand_refusal(base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor, max_rank: int) -> str | None:
    if reason := _contract_refusal(base, h, lora_b):
        return reason
    if h.shape[1] > max_rank:
        return f"rank {h.shape[1]}: the stream takes ranks up to {max_rank} on this device"
    return None


def _autocast_refusal() -> str | None:
    """Why the stream cannot stand in for ``addmm`` under the active CUDA autocast, or None: ``addmm`` casts its
    operands to an autocast dtype other than bf16, and the stream does not."""
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return f"CUDA autocast to {torch.get_autocast_dtype('cuda')}: addmm casts its operands there"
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
    if not _STREAM_ENABLED:
        return "HALO_LORA_UP_STREAM=0"
    device = base.device
    verdict = _device_verdicts.get(device)
    if verdict is None:
        reason = _device_refusal(device)
        verdict = _device_verdicts[device] = (reason, 0 if reason else MEASURED_MAX_RANK[cuda_capability(device)])
    reason, max_rank = verdict
    return reason or _autocast_refusal() or _operand_refusal(base, h, lora_b, max_rank)


def _may_probe(tensor: torch.Tensor) -> bool:
    """Whether the first-use probe may run here: not while compiling or on fake tensors, which cannot compare values."""
    return not torch.compiler.is_compiling() and not is_fake(tensor)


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
    global _operands_checked
    if lora_up_accumulate_refusal(base, h, lora_b) is None:
        key = (base.device.index, float(scaling), h.shape[1], base.shape[1])
        verdict = _probe_verdicts.get(key)
        if verdict is None and _may_probe(base):
            # Outside every dispatch mode: a selective checkpoint's caching mode would otherwise keep the probe's
            # outputs, and its replay, which runs no probe, would read them in place of its own.
            with torch.no_grad(), _disable_current_modes():
                verdict = _probe_verdicts[key] = _probe(base.device, float(scaling), h.shape[1], base.shape[1])
            if not verdict:
                logger.warning(
                    f"LoRA up projection at scaling {scaling}, rank {h.shape[1]}, width {base.shape[1]}: the stream "
                    f"differs from torch.addmm on the probe, so addmm runs there."
                )
        if verdict:
            _operands_checked = True
            try:
                return torch.ops.halo.lora_up_accumulate(base, h, lora_b, scaling)
            finally:
                _operands_checked = False
    return torch.addmm(base, h, lora_b.t(), alpha=scaling)


class LoRATerm(torch.autograd.Function):
    """``base + scaling * h @ lora_B^T`` on 2-D rows with ``addmm``'s result, streamed where :func:`lora_up_accumulate`
    applies. Its backward takes the scaling as the alpha of each rank-wide GEMM too, on the fp32 accumulator:
    autograd's own ``addmm`` backward rounds the product to the dtype and then scales it, a second rounding only a
    power-of-two scaling makes exact."""

    @staticmethod
    def forward(ctx, base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> torch.Tensor:
        ctx.save_for_backward(h, lora_b)
        ctx.scaling = scaling
        return lora_up_accumulate(base, h, lora_b, scaling)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        h, lora_b = ctx.saved_tensors
        # beta=0: the first operand only gives the output's shape and is never read.
        h_grad = torch.addmm(h, grad, lora_b, beta=0, alpha=ctx.scaling) if ctx.needs_input_grad[1] else None
        b_grad = torch.addmm(lora_b, grad.t(), h, beta=0, alpha=ctx.scaling) if ctx.needs_input_grad[2] else None
        return grad if ctx.needs_input_grad[0] else None, h_grad, b_grad, None
