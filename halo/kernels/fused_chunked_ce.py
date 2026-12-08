"""Exact fused in-place cross-entropy over chunked logits from a frozen LM head: online fp32 softmax with folded
exact argmax in Pass 1 and reverse-order L2-resident in-place ``dlogits`` scaled by the loss denominator in Pass 2,
supporting logit scale, tanh softcapping, hidden scaling, vocabulary truncation and head bias with zero host syncs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.hardware import cuda_capability

try:
    from triton.language.extra.libdevice import tanh as _tl_tanh
except ModuleNotFoundError:
    from triton.language.extra.cuda.libdevice import tanh as _tl_tanh

# Transient logits buffer cap (600 MiB): bounds peak head memory across vocabularies while keeping chunk rows aligned
# to cuBLAS 128-row tiles (2,048 rows at Qwen3's 151,936 vocab = 594 MiB bf16).
MAX_LOGIT_CHUNK_BYTES = 600 * 1024 * 1024
_CHUNK_ROW_ALIGNMENT = 128
_LOG2_E = tl.constexpr(1.4426950408889634)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def resolve_fused_chunk_rows(vocab_size: int, element_size: int) -> int:
    """Row count per logits chunk for ``vocab_size`` columns of ``element_size`` bytes, aligned down to 128 rows."""
    row_bytes = max(vocab_size * element_size, 1)
    raw = MAX_LOGIT_CHUNK_BYTES // row_bytes
    if raw >= _CHUNK_ROW_ALIGNMENT:
        return (raw // _CHUNK_ROW_ALIGNMENT) * _CHUNK_ROW_ALIGNMENT
    return max(1, raw)


def supports_fused_chunked_ce(hidden: torch.Tensor, head: torch.nn.Module) -> bool:
    """Whether ``head`` and ``hidden`` can run the CUDA Triton fused chunked head path."""
    return (
        hidden.is_cuda
        and isinstance(head, torch.nn.Linear)
        and type(head).forward is torch.nn.Linear.forward
        and hidden.dtype in _SUPPORTED_DTYPES
        and head.weight.dtype in _SUPPORTED_DTYPES
        and (head.bias is None or head.bias.dtype in _SUPPORTED_DTYPES)
    )


def _launch_geometry(device: torch.device, element_size: int, vocab_size: int) -> tuple[int, int]:
    """``(block_size, num_warps)`` keeping one CTA per SM on Ada/Hopper so Pass 2 hits L2, and 8 warps on Blackwell."""
    capability = cuda_capability(device)
    if capability is not None and capability[0] >= 10 and element_size == 2:
        target_block, num_warps = 16384, 8
    else:
        target_block, num_warps = 4096, 32
    return min(target_block, triton.next_power_of_2(max(vocab_size, 1))), num_warps


@triton.jit
def _fused_ce_inplace_kernel(
    x_ptr,
    x_stride,
    y_ptr,
    y_stride,
    scale_ptr,
    loss_ptr,
    correct_ptr,
    n_cols,
    ignore_index,
    logit_scale,
    softcap,
    inv_softcap,
    BLOCK_SIZE: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(y_ptr + row * y_stride).to(tl.int32)
    x_row = x_ptr + row * x_stride

    if y == ignore_index:
        if COMPUTE_GRAD:
            for col in range(0, n_cols, BLOCK_SIZE):
                offs = col + tl.arange(0, BLOCK_SIZE)
                tl.store(x_row + offs, 0.0, mask=offs < n_cols)
        tl.store(loss_ptr + row, 0.0)
        tl.store(correct_ptr + row, 0)
        return

    ori_x_y = tl.load(x_row + y).to(tl.float32)
    if HAS_LOGIT_SCALE:
        ori_x_y = ori_x_y * logit_scale
    if HAS_SOFTCAP:
        ori_x_y = softcap * _tl_tanh(ori_x_y * inv_softcap)

    m = float("-inf")
    d = 0.0
    argmax_idx = 0

    for col in range(0, n_cols, BLOCK_SIZE):
        offs = col + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(x_row + offs, mask=mask, other=float("-inf")).to(tl.float32)
        if HAS_LOGIT_SCALE:
            x = tl.where(mask, x * logit_scale, float("-inf"))
        if HAS_SOFTCAP:
            x = tl.where(mask, softcap * _tl_tanh(x * inv_softcap), float("-inf"))

        block_max = tl.max(x, axis=0)
        # Uniform CTA branch: skips the argmax tie-break reduction whenever this block cannot beat the running max.
        if block_max > m:
            argmax_idx = tl.min(tl.where(x == block_max, offs, n_cols), axis=0)

        m_new = tl.maximum(m, block_max)
        d = d * tl.exp2((m - m_new) * _LOG2_E) + tl.sum(tl.exp2((x - m_new) * _LOG2_E), axis=0)
        m = m_new

    lse = m + tl.log(d)
    tl.store(loss_ptr + row, lse - ori_x_y)
    tl.store(correct_ptr + row, (argmax_idx == y).to(tl.int32))

    if COMPUTE_GRAD:
        scale = tl.load(scale_ptr).to(tl.float32)
        inv_d_scale = scale / d
        num_blocks = tl.cdiv(n_cols, BLOCK_SIZE)
        # Reverse order hits the blocks Pass 1 just loaded into L1/L2 first.
        for step in range(0, num_blocks):
            col = (num_blocks - 1 - step) * BLOCK_SIZE
            offs = col + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_cols
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_LOGIT_SCALE:
                x = x * logit_scale
            if HAS_SOFTCAP:
                t = _tl_tanh(x * inv_softcap)
                x_c = softcap * t
            else:
                x_c = x
            dx = tl.exp2((x_c - m) * _LOG2_E) * inv_d_scale
            dx = tl.where(offs == y, dx - scale, dx)
            if HAS_SOFTCAP:
                dx = dx * (1.0 - t * t)
            if HAS_LOGIT_SCALE:
                dx = dx * logit_scale
            tl.store(x_row + offs, dx, mask=mask)


def fused_ce_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    scale: torch.Tensor,
    *,
    ignore_index: int = -100,
    logit_scale: float | None = None,
    softcap: float | None = None,
    compute_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of fp32 cross-entropies and exact argmax hit count over ``logits [N, V]``; overwrites ``logits`` in place
    with ``scale * d(CE)/d(logits)`` when ``compute_grad`` is true. Raises ``ValueError`` on non-2D or non-contiguous
    last-dimension logits."""
    if logits.ndim != 2 or logits.stride(1) != 1:
        raise ValueError(f"logits must be 2-D with contiguous last dim, got shape {tuple(logits.shape)}")
    if targets.ndim != 1 or targets.size(0) != logits.size(0):
        raise ValueError(
            f"targets must be 1-D matching logits rows ({logits.size(0)}), got shape {tuple(targets.shape)}"
        )
    n_rows, n_cols = logits.shape
    if n_rows == 0:
        return (
            torch.zeros((), dtype=torch.float32, device=logits.device),
            torch.zeros((), dtype=torch.long, device=logits.device),
        )
    loss_1d = torch.empty((n_rows,), dtype=torch.float32, device=logits.device)
    correct_1d = torch.empty((n_rows,), dtype=torch.int32, device=logits.device)
    block_size, num_warps = _launch_geometry(logits.device, logits.element_size(), n_cols)
    has_logit_scale = logit_scale is not None
    has_softcap = softcap is not None
    _fused_ce_inplace_kernel[(n_rows,)](
        logits,
        logits.stride(0),
        targets,
        targets.stride(0),
        scale,
        loss_1d,
        correct_1d,
        n_cols,
        ignore_index,
        float(logit_scale) if has_logit_scale else 1.0,
        float(softcap) if has_softcap else 1.0,
        (1.0 / float(softcap)) if has_softcap else 1.0,
        BLOCK_SIZE=block_size,
        HAS_LOGIT_SCALE=has_logit_scale,
        HAS_SOFTCAP=has_softcap,
        COMPUTE_GRAD=compute_grad,
        num_warps=num_warps,
    )
    return loss_1d.sum(), correct_1d.sum(dtype=torch.long)


def fused_chunked_head_ce(
    hidden: torch.Tensor,
    rows: torch.Tensor,
    targets: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    hidden_scale: float | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    wants_grad: bool = True,
    ignore_index: int = -100,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``(loss_sum_fp32, correct_count_int64, grad_rows_or_None)`` over ``hidden[rows]`` through a frozen linear head
    with one reused logits buffer and in-place ``dlogits``."""
    n_sup = rows.numel()
    total = hidden.new_zeros((), dtype=torch.float32)
    correct = torch.zeros((), dtype=torch.long, device=hidden.device)
    if n_sup == 0:
        grads = hidden.new_empty(0, hidden.size(-1)) if wants_grad else None
        return total, correct, grads

    compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else hidden.dtype
    w = weight.detach().to(compute_dtype)
    w_t = w.t()
    b = None if bias is None else bias.detach().to(compute_dtype)
    vocab_size = w.size(0)
    step_rows = (
        resolve_fused_chunk_rows(vocab_size, compute_dtype.itemsize) if chunk_rows is None else max(1, chunk_rows)
    )
    buf_rows = min(step_rows, n_sup)
    logits_buf = torch.empty((buf_rows, vocab_size), dtype=compute_dtype, device=hidden.device)
    grads = hidden.new_empty(n_sup, hidden.size(-1)) if wants_grad else None

    for start in range(0, n_sup, buf_rows):
        end = min(start + buf_rows, n_sup)
        n = end - start
        part = hidden.index_select(0, rows[start:end]).detach().to(compute_dtype)
        if hidden_scale is not None:
            part = part * hidden_scale
        logits = logits_buf[:n]
        if b is None:
            torch.mm(part, w_t, out=logits)
        else:
            torch.addmm(b, part, w_t, out=logits)
        chunk_sum, chunk_correct = fused_ce_inplace(
            logits,
            targets[start:end],
            scale,
            ignore_index=ignore_index,
            logit_scale=logit_scale,
            softcap=softcap,
            compute_grad=wants_grad,
        )
        if grads is not None:
            if grads.dtype == compute_dtype:
                torch.mm(logits, w, out=grads[start:end])
            else:
                grads[start:end].copy_(torch.mm(logits, w))
            if hidden_scale is not None:
                grads[start:end].mul_(hidden_scale)
        total = total + chunk_sum
        correct = correct + chunk_correct

    return total, correct, grads
