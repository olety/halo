"""Exact fused in-place chunked linear cross-entropy with optional logit scale, softcap, bias, folded argmax,
zero-sync backward scaling, and deterministic sparse tied-embedding gradient accumulation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.tunable_gemm import tunable_gemm_enabled, tunable_gemm_fixed_shapes_only, tunable_mm_out

try:
    from triton.language.extra.libdevice import tanh as _tl_tanh
except ModuleNotFoundError:
    from triton.language.extra.cuda.libdevice import tanh as _tl_tanh

# Transient logits budget (1.5 GiB): keeps up to 5,120 rows in one chunk at V=151,936 (direct bf16 dW mm with zero
# extra W/dW HBM traffic through 8192x1 @ 60% supervised) while capping peak logits memory at 1.5 GiB up to 64k tokens.
MAX_LOGIT_CHUNK_BYTES = 1536 * 1024 * 1024
_CHUNK_ROW_ALIGNMENT = 128
_LOG2_E = tl.constexpr(1.4426950408889634)
_SCALE_BLOCK_SIZE = 1024
_SCALE_MAX_PROGRAMS = 1024
_SCATTER_MAX_BLOCK = 2048
_EMBED_ADD_BLOCK_H = 512
_SUPPORTED_CUDA_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def resolve_chunk_rows(
    num_supervised: int,
    vocab_size: int,
    element_size: int = 2,
    max_chunk_bytes: int = MAX_LOGIT_CHUNK_BYTES,
) -> int:
    """Balanced chunk row count for ``num_supervised`` rows within ``max_chunk_bytes``, aligned to 128 rows."""
    if num_supervised <= 0:
        return 0
    row_bytes = max(vocab_size * max(element_size, 1), 1)
    raw_cap = max(1, max_chunk_bytes // row_bytes)
    cap = (raw_cap // _CHUNK_ROW_ALIGNMENT) * _CHUNK_ROW_ALIGNMENT if raw_cap >= _CHUNK_ROW_ALIGNMENT else raw_cap
    num_chunks = (num_supervised + cap - 1) // cap
    if num_chunks <= 1:
        return num_supervised
    chunk_rows = (num_supervised + num_chunks - 1) // num_chunks
    if chunk_rows >= _CHUNK_ROW_ALIGNMENT:
        aligned = ((chunk_rows + _CHUNK_ROW_ALIGNMENT - 1) // _CHUNK_ROW_ALIGNMENT) * _CHUNK_ROW_ALIGNMENT
    elif chunk_rows >= 8:
        aligned = (chunk_rows + 7) & ~7
    else:
        aligned = chunk_rows
    return min(num_supervised, aligned)


def resolve_ce_launch_geometry_for_sm(sm: int | None, element_size: int, vocab_size: int) -> tuple[int, int]:
    """``(block_size, num_warps)`` for ``sm`` keeping active rows inside L2 across Ada, Hopper and Blackwell."""
    if sm is not None and (sm // 10) >= 10 and element_size == 2:
        target_block, num_warps = 16384, 16
    else:
        target_block, num_warps = 4096, 32
    return min(target_block, triton.next_power_of_2(max(vocab_size, 1))), num_warps


def resolve_ce_launch_geometry(device: torch.device, element_size: int, vocab_size: int) -> tuple[int, int]:
    """``(block_size, num_warps)`` keeping active rows inside L2 so Pass 2 hits cache across Ada, Hopper and Blackwell."""
    capability = torch.cuda.get_device_capability(device) if device.type == "cuda" else None
    sm = (capability[0] * 10 + capability[1]) if capability is not None else None
    return resolve_ce_launch_geometry_for_sm(sm, element_size, vocab_size)


@triton.jit
def _exact_chunked_ce_inplace_kernel(
    logits_ptr,
    logits_stride,
    targets_ptr,
    targets_stride,
    denom_ptr,
    loss_ptr,
    hits_ptr,
    n_cols,
    ignore_index,
    logit_scale,
    softcap,
    inv_softcap,
    BLOCK_SIZE: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    RETURN_TOKEN_ACCURACY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(targets_ptr + row * targets_stride).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    out_ty = logits_ptr.dtype.element_ty

    if y == ignore_index:
        if COMPUTE_GRAD:
            zeros = tl.zeros((BLOCK_SIZE,), dtype=out_ty)
            for col in range(0, n_cols, BLOCK_SIZE):
                offs = col + tl.arange(0, BLOCK_SIZE)
                tl.store(row_ptr + offs, zeros, mask=offs < n_cols, eviction_policy="evict_first")
        tl.store(loss_ptr + row, 0.0)
        if RETURN_TOKEN_ACCURACY:
            tl.store(hits_ptr + row, 0)
        return

    ori_x_y = tl.load(row_ptr + y).to(tl.float32)
    if HAS_LOGIT_SCALE:
        ori_x_y = ori_x_y * logit_scale
    t_y = 0.0
    if HAS_SOFTCAP:
        t_y = _tl_tanh(ori_x_y * inv_softcap)
        ori_x_y = softcap * t_y

    m = float("-inf")
    d = 0.0
    argmax_idx = 0

    for col in range(0, n_cols, BLOCK_SIZE):
        offs = col + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(row_ptr + offs, mask=mask, other=float("-inf")).to(tl.float32)
        if HAS_LOGIT_SCALE:
            x = tl.where(mask, x * logit_scale, float("-inf"))
        if HAS_SOFTCAP:
            x = tl.where(mask, softcap * _tl_tanh(x * inv_softcap), float("-inf"))

        block_max = tl.max(x, axis=0)
        if RETURN_TOKEN_ACCURACY:  # noqa: SIM102
            # Uniform CTA branch: skips tie-break reduction whenever this block cannot beat the running max.
            if block_max > m:
                argmax_idx = tl.min(tl.where(x == block_max, offs, n_cols), axis=0)

        m_new = tl.maximum(m, block_max)
        m_delta = tl.where(m == float("-inf"), float("-inf"), m - m_new)
        d = d * tl.exp2(m_delta * _LOG2_E) + tl.sum(tl.exp2((x - m_new) * _LOG2_E), axis=0)
        m = m_new

    lse = m + tl.log(d)
    tl.store(loss_ptr + row, lse - ori_x_y)
    if RETURN_TOKEN_ACCURACY:
        tl.store(hits_ptr + row, (argmax_idx.to(tl.int64) == y).to(tl.int32))

    if COMPUTE_GRAD:
        denom = tl.load(denom_ptr).to(tl.float32)
        inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        inv_d = 1.0 / d
        scale = inv_denom * inv_d
        if HAS_LOGIT_SCALE and not HAS_SOFTCAP:
            scale = scale * logit_scale

        num_blocks = tl.cdiv(n_cols, BLOCK_SIZE)
        # Reverse order hits the tail blocks Pass 1 just loaded into L1/L2 first; evict_first avoids polluting L2.
        for step in range(0, num_blocks):
            col = (num_blocks - 1 - step) * BLOCK_SIZE
            offs = col + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_cols
            x = tl.load(row_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_LOGIT_SCALE:
                x = x * logit_scale
            if HAS_SOFTCAP:
                t = _tl_tanh(x * inv_softcap)
                x_c = softcap * t
                dx = tl.exp2((x_c - m) * _LOG2_E) * scale * (1.0 - t * t)
                if HAS_LOGIT_SCALE:
                    dx = dx * logit_scale
            else:
                dx = tl.exp2((x - m) * _LOG2_E) * scale
            tl.store(row_ptr + offs, dx.to(out_ty), mask=mask, eviction_policy="evict_first")

        # Single scalar overwrite at target y: avoids per-element tl.where across V and avoids bf16 cancellation.
        tl.debug_barrier()
        p_y = tl.exp2((ori_x_y - m) * _LOG2_E) * inv_d
        dx_y = (p_y - 1.0) * inv_denom
        if HAS_SOFTCAP:
            dx_y = dx_y * (1.0 - t_y * t_y)
        if HAS_LOGIT_SCALE:
            dx_y = dx_y * logit_scale
        tl.store(row_ptr + y, dx_y.to(out_ty), eviction_policy="evict_first")


@triton.jit
def _conditional_scale_inplace_kernel(x_ptr, scale_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    scale = tl.load(scale_ptr).to(tl.float32)
    if scale != 1.0:
        pid = tl.program_id(0).to(tl.int64)
        stride = tl.num_programs(0).to(tl.int64) * BLOCK_SIZE
        out_ty = x_ptr.dtype.element_ty
        base = pid * BLOCK_SIZE
        while base < n_elements:
            offs = base + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
            tl.store(x_ptr + offs, (x * scale).to(out_ty), mask=mask)
            base += stride


@triton.jit
def _scatter_scale_rows_kernel(
    src_ptr,
    idx_ptr,
    dst_ptr,
    scale_ptr,
    hidden,
    src_stride,
    dst_stride,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dst_row = tl.load(idx_ptr + row).to(tl.int64)
    scale = tl.load(scale_ptr).to(tl.float32)
    src_base = src_ptr + row * src_stride
    dst_base = dst_ptr + dst_row * dst_stride
    out_ty = dst_ptr.dtype.element_ty
    for start in range(0, hidden, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < hidden
        val = tl.load(src_base + offs, mask=mask)
        if scale != 1.0:
            val = (val.to(tl.float32) * scale).to(out_ty)
        tl.store(dst_base + offs, val, mask=mask)


@triton.jit
def _sorted_embed_grad_add_kernel(
    sorted_ids_ptr,
    order_ptr,
    grad_ptr,
    dw_ptr,
    n_tokens,
    hidden_size,
    grad_stride,
    dw_stride,
    padding_idx,
    HAS_PADDING_IDX: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pos = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)
    tok = tl.load(sorted_ids_ptr + pos).to(tl.int64)
    if HAS_PADDING_IDX:  # noqa: SIM102
        if tok == padding_idx:
            return
    if pos > 0:
        prev = tl.load(sorted_ids_ptr + pos - 1).to(tl.int64)
        if prev == tok:
            return

    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden_size
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    cur = pos
    keep_going = True
    while keep_going:
        orig_row = tl.load(order_ptr + cur).to(tl.int64)
        acc += tl.load(grad_ptr + orig_row * grad_stride + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        cur += 1
        in_bounds = cur < n_tokens
        next_tok = tl.load(sorted_ids_ptr + cur, mask=in_bounds, other=-1).to(tl.int64)
        keep_going = in_bounds and (next_tok == tok)

    dw_row = dw_ptr + tok * dw_stride
    dw_ty = dw_ptr.dtype.element_ty
    existing = tl.load(dw_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    tl.store(dw_row + h_offs, (existing + acc).to(dw_ty), mask=h_mask)


def _scale_inplace_if_needed(tensor: torch.Tensor, scale: torch.Tensor) -> None:
    n_elements = tensor.numel()
    if n_elements == 0:
        return
    if tensor.is_cuda:
        grid = (min(triton.cdiv(n_elements, _SCALE_BLOCK_SIZE), _SCALE_MAX_PROGRAMS),)
        _conditional_scale_inplace_kernel[grid](tensor, scale, n_elements, BLOCK_SIZE=_SCALE_BLOCK_SIZE)
    else:
        scale_val = float(scale.item())
        if scale_val != 1.0:
            tensor.mul_(scale_val)


def add_sorted_embedding_grad_inplace(
    dw: torch.Tensor,
    input_ids: torch.Tensor,
    grad_output: torch.Tensor,
    padding_idx: int | None = None,
) -> None:
    """Deterministically accumulate ``embedding`` backward ``grad_output`` into ``dw`` in place in fp32."""
    flat_ids = input_ids.reshape(-1)
    n_tokens = flat_ids.numel()
    if n_tokens == 0:
        return
    hidden_size = dw.shape[1]
    grad_rows = grad_output.reshape(n_tokens, hidden_size).contiguous()
    if not dw.is_cuda:
        grad_f32 = grad_rows.float()
        if padding_idx is not None:
            keep = flat_ids != padding_idx
            flat_ids = flat_ids[keep]
            grad_f32 = grad_f32[keep]
        if flat_ids.numel() > 0:
            dw_f32 = dw.float()
            dw_f32.index_add_(0, flat_ids.to(torch.long), grad_f32)
            dw.copy_(dw_f32.to(dw.dtype))
        return

    ids_i32 = flat_ids.to(torch.int32)
    sorted_ids, order = torch.sort(ids_i32)
    h_tiles = triton.cdiv(hidden_size, _EMBED_ADD_BLOCK_H)
    _sorted_embed_grad_add_kernel[(n_tokens, h_tiles)](
        sorted_ids,
        order,
        grad_rows,
        dw,
        n_tokens,
        hidden_size,
        grad_rows.stride(0),
        dw.stride(0),
        -1 if padding_idx is None else int(padding_idx),
        HAS_PADDING_IDX=padding_idx is not None,
        BLOCK_H=_EMBED_ADD_BLOCK_H,
        num_warps=4,
    )


class _TiedEmbeddingLookup(torch.autograd.Function):
    """Plain ``F.embedding`` forward whose backward fuses into a stashed tied ``lm_head`` weight gradient in place."""

    @staticmethod
    def forward(
        ctx,
        input_ids: torch.Tensor,
        weight: torch.Tensor,
        padding_idx: int | None,
        tied_slot: list[torch.Tensor | None],
    ) -> torch.Tensor:
        ctx.save_for_backward(input_ids)
        ctx.vocab_size = weight.shape[0]
        ctx.padding_idx = padding_idx
        ctx.tied_slot = tied_slot
        return F.embedding(input_ids, weight, padding_idx=padding_idx)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        (input_ids,) = ctx.saved_tensors
        dw = ctx.tied_slot[0]
        ctx.tied_slot[0] = None
        if dw is not None:
            add_sorted_embedding_grad_inplace(dw, input_ids, grad_output, padding_idx=ctx.padding_idx)
            return None, dw, None, None
        pad = -1 if ctx.padding_idx is None else int(ctx.padding_idx)
        grad_weight = torch.ops.aten.embedding_dense_backward(
            grad_output.contiguous(), input_ids, ctx.vocab_size, pad, False
        )
        return None, grad_weight, None, None


def tied_embedding_lookup(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    padding_idx: int | None,
    tied_slot: list[torch.Tensor | None],
) -> torch.Tensor:
    """``F.embedding`` that fuses its backward into ``tied_slot[0]`` when populated by the tied head loss."""
    return _TiedEmbeddingLookup.apply(input_ids, weight, padding_idx, tied_slot)


def exact_chunked_ce_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    denom: torch.Tensor,
    *,
    ignore_index: int = LABEL_IGNORE_INDEX,
    logit_scale: float | None = None,
    softcap: float | None = None,
    compute_grad: bool = True,
    return_token_accuracy: bool = True,
    block_size: int | None = None,
    num_warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Per-row fp32 CE loss and optional exact argmax hit count over 2-D CUDA ``logits``; overwrites ``logits`` in
    place with ``(softmax - 1_y) / denom`` when ``compute_grad`` is true. Raises ``ValueError`` on bad shapes."""
    if logits.ndim != 2 or logits.stride(1) != 1:
        raise ValueError(f"logits must be 2-D with contiguous last dim, got shape {tuple(logits.shape)}")
    if targets.ndim != 1 or targets.size(0) != logits.size(0):
        raise ValueError(
            f"targets must be 1-D matching logits rows ({logits.size(0)}), got shape {tuple(targets.shape)}"
        )
    n_rows, n_cols = logits.shape
    if n_rows == 0:
        zero_loss = torch.zeros((0,), dtype=torch.float32, device=logits.device)
        zero_hits = torch.zeros((0,), dtype=torch.int32, device=logits.device) if return_token_accuracy else None
        return zero_loss, zero_hits

    loss_1d = torch.empty((n_rows,), dtype=torch.float32, device=logits.device)
    hits_1d = torch.empty((n_rows,), dtype=torch.int32, device=logits.device) if return_token_accuracy else loss_1d
    default_block, default_warps = resolve_ce_launch_geometry(logits.device, logits.element_size(), n_cols)
    bs = default_block if block_size is None else min(block_size, triton.next_power_of_2(max(n_cols, 1)))
    nw = default_warps if num_warps is None else num_warps
    has_logit_scale = logit_scale is not None
    has_softcap = softcap is not None
    _exact_chunked_ce_inplace_kernel[(n_rows,)](
        logits,
        logits.stride(0),
        targets,
        targets.stride(0),
        denom,
        loss_1d,
        hits_1d,
        n_cols,
        ignore_index,
        float(logit_scale) if has_logit_scale else 1.0,
        float(softcap) if has_softcap else 1.0,
        (1.0 / float(softcap)) if has_softcap else 1.0,
        BLOCK_SIZE=bs,
        HAS_LOGIT_SCALE=has_logit_scale,
        HAS_SOFTCAP=has_softcap,
        COMPUTE_GRAD=compute_grad,
        RETURN_TOKEN_ACCURACY=return_token_accuracy,
        num_warps=nw,
    )
    return loss_1d, (hits_1d if return_token_accuracy else None)


def _resolve_denom(
    num_items_in_batch: torch.Tensor | int | float | None, num_supervised: int, device: torch.device
) -> torch.Tensor:
    """0-d fp32 tensor dividing both the forward loss sum and the in-kernel logits gradient."""
    if num_items_in_batch is None:
        return torch.tensor(float(num_supervised), dtype=torch.float32, device=device)
    if torch.is_tensor(num_items_in_batch):
        return num_items_in_batch.detach().to(device=device, dtype=torch.float32).reshape(())
    return torch.tensor(float(num_items_in_batch), dtype=torch.float32, device=device)


def shift_causal_labels(labels: torch.Tensor, ignore_index: int = LABEL_IGNORE_INDEX) -> torch.Tensor:
    """Shift ``[B, S]`` labels left by 1 so position ``t`` predicts ``labels[:, t + 1]``, masking position ``S - 1``."""
    shifted = torch.full_like(labels, ignore_index)
    if labels.shape[-1] > 1:
        shifted[..., :-1] = labels[..., 1:]
    return shifted


class _ExactChunkedLinearCEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        flat_hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        flat_targets: torch.Tensor,
        valid_idx: torch.Tensor | None,
        num_supervised: int,
        num_items_in_batch: torch.Tensor | int | float | None,
        ignore_index: int,
        hidden_scale: float | None,
        logit_scale: float | None,
        softcap: float | None,
        vocab_size: int | None,
        return_token_accuracy: bool,
        max_chunk_bytes: int,
        ce_block_size: int | None,
        ce_num_warps: int | None,
        fp32_weight_grad_accum: bool,
        grad_enabled: bool,
        tied_slot: list[torch.Tensor | None] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = flat_hidden.device
        total_rows, hidden_size = flat_hidden.shape
        full_vocab = weight.shape[0]
        kept_vocab = full_vocab if vocab_size is None else vocab_size

        needs_input_grad = grad_enabled and flat_hidden.requires_grad
        needs_weight_grad = grad_enabled and weight.requires_grad
        needs_bias_grad = grad_enabled and bias is not None and bias.requires_grad
        compute_grad = needs_input_grad or needs_weight_grad or needs_bias_grad

        ctx.num_supervised = num_supervised
        ctx.total_rows = total_rows
        ctx.hidden_size = hidden_size
        ctx.hidden_dtype = flat_hidden.dtype
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.bias_shape = None if bias is None else bias.shape
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.device = device
        ctx.tied_slot = tied_slot if (needs_weight_grad and num_supervised > 0) else None

        if num_supervised == 0:
            ctx.all_supervised = False
            ctx.save_for_backward()
            zero = flat_hidden.new_zeros((), dtype=torch.float32)
            acc = flat_hidden.new_zeros((), dtype=torch.float32)
            ctx.mark_non_differentiable(acc)
            return zero, acc

        all_supervised = num_supervised == total_rows
        ctx.all_supervised = all_supervised
        if all_supervised:
            sup_hidden = flat_hidden.contiguous()
            sup_targets = flat_targets.contiguous()
            idx_for_bwd = None
        else:
            if valid_idx is None:
                valid_idx = (flat_targets != ignore_index).nonzero(as_tuple=False).squeeze(-1)
            sup_hidden = flat_hidden.index_select(0, valid_idx)
            sup_targets = flat_targets.index_select(0, valid_idx)
            idx_for_bwd = valid_idx

        denom = _resolve_denom(num_items_in_batch, num_supervised, device)
        compute_dtype = sup_hidden.dtype
        chunk_rows = resolve_chunk_rows(
            num_supervised, kept_vocab, element_size=compute_dtype.itemsize, max_chunk_bytes=max_chunk_bytes
        )
        num_chunks = (num_supervised + chunk_rows - 1) // chunk_rows

        weight_kept = weight[:kept_vocab] if kept_vocab < full_vocab else weight
        weight_compute = weight_kept if weight_kept.dtype == compute_dtype else weight_kept.to(compute_dtype)
        weight_t = weight_compute.t()
        bias_kept = None if bias is None else (bias[:kept_vocab] if kept_vocab < full_vocab else bias)
        bias_compute = None if bias_kept is None else bias_kept.to(compute_dtype)

        logits_buf = torch.empty((chunk_rows, kept_vocab), dtype=compute_dtype, device=device)
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        total_hits = torch.zeros((), dtype=torch.int64, device=device) if return_token_accuracy else None

        grad_sup = torch.empty_like(sup_hidden) if needs_input_grad else None
        # Single-chunk bf16 weight gradient avoids allocating, zeroing and casting a full fp32 accumulator.
        use_fp32_accum = needs_weight_grad and (
            weight.dtype == torch.float32 or (fp32_weight_grad_accum and num_chunks > 1)
        )
        dw_dtype = torch.float32 if use_fp32_accum else weight.dtype
        if needs_weight_grad:
            if kept_vocab < full_vocab:
                grad_weight = torch.zeros((full_vocab, hidden_size), dtype=dw_dtype, device=device)
                grad_weight_kept = grad_weight[:kept_vocab]
            else:
                grad_weight = torch.empty((full_vocab, hidden_size), dtype=dw_dtype, device=device)
                grad_weight_kept = grad_weight
        else:
            grad_weight = None
            grad_weight_kept = None

        grad_bias = torch.zeros((full_vocab,), dtype=torch.float32, device=device) if needs_bias_grad else None
        use_tunable = tunable_gemm_enabled() and not tunable_gemm_fixed_shapes_only()

        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_rows
            end = min(start + chunk_rows, num_supervised)
            rows = end - start
            hidden_chunk = sup_hidden[start:end]
            if hidden_scale is not None:
                hidden_chunk = hidden_chunk * hidden_scale
            targets_chunk = sup_targets[start:end]
            logits_chunk = logits_buf[:rows]

            if bias_compute is None:
                if use_tunable:
                    tunable_mm_out(hidden_chunk, weight_t, logits_chunk, coarse_m=True)
                else:
                    torch.mm(hidden_chunk, weight_t, out=logits_chunk)
            else:
                torch.addmm(bias_compute, hidden_chunk, weight_t, out=logits_chunk)

            loss_1d, hits_1d = exact_chunked_ce_inplace(
                logits_chunk,
                targets_chunk,
                denom,
                ignore_index=ignore_index,
                logit_scale=logit_scale,
                softcap=softcap,
                compute_grad=compute_grad,
                return_token_accuracy=return_token_accuracy,
                block_size=ce_block_size,
                num_warps=ce_num_warps,
            )
            total_loss = total_loss + loss_1d.sum()
            if total_hits is not None and hits_1d is not None:
                total_hits = total_hits + hits_1d.sum(dtype=torch.int64)

            if grad_sup is not None:
                if use_tunable:
                    tunable_mm_out(logits_chunk, weight_compute, grad_sup[start:end], coarse_m=True)
                else:
                    torch.mm(logits_chunk, weight_compute, out=grad_sup[start:end])
                if hidden_scale is not None:
                    grad_sup[start:end].mul_(hidden_scale)

            if grad_weight_kept is not None:
                logits_t = logits_chunk.t()
                if use_fp32_accum and logits_t.dtype in (torch.bfloat16, torch.float16):
                    if chunk_idx == 0:
                        torch.mm(logits_t, hidden_chunk, out_dtype=torch.float32, out=grad_weight_kept)
                    else:
                        torch.addmm(
                            grad_weight_kept, logits_t, hidden_chunk, out_dtype=torch.float32, out=grad_weight_kept
                        )
                else:
                    if chunk_idx == 0:
                        if use_tunable:
                            tunable_mm_out(logits_t, hidden_chunk, grad_weight_kept, coarse_m=True)
                        else:
                            torch.mm(logits_t, hidden_chunk, out=grad_weight_kept)
                    else:
                        torch.addmm(grad_weight_kept, logits_t, hidden_chunk, out=grad_weight_kept)

            if grad_bias is not None:
                grad_bias[:kept_vocab].add_(logits_chunk.sum(dim=0, dtype=torch.float32))

        del logits_buf, weight_compute, weight_t, bias_compute, sup_hidden, sup_targets
        if grad_weight is not None and grad_weight.dtype != weight.dtype:
            grad_weight = grad_weight.to(weight.dtype)
        if grad_bias is not None and bias is not None and grad_bias.dtype != bias.dtype:
            grad_bias = grad_bias.to(bias.dtype)

        loss = torch.where(denom > 0.0, total_loss / denom, total_loss.new_zeros(()))
        token_accuracy = (
            total_hits.to(torch.float32) / float(num_supervised)
            if total_hits is not None
            else flat_hidden.new_zeros((), dtype=torch.float32)
        )
        ctx.mark_non_differentiable(token_accuracy)
        ctx.save_for_backward(idx_for_bwd, grad_sup, grad_weight, grad_bias)
        return loss, token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        if ctx.num_supervised == 0:
            grad_hidden = (
                torch.zeros((ctx.total_rows, ctx.hidden_size), dtype=ctx.hidden_dtype, device=ctx.device)
                if ctx.needs_input_grad[0]
                else None
            )
            grad_weight = (
                torch.zeros(ctx.weight_shape, dtype=ctx.weight_dtype, device=ctx.device)
                if ctx.needs_input_grad[1]
                else None
            )
            grad_bias = (
                torch.zeros(ctx.bias_shape, dtype=ctx.bias_dtype, device=ctx.device)
                if ctx.needs_input_grad[2] and ctx.bias_shape is not None
                else None
            )
            return (grad_hidden, grad_weight, grad_bias) + (None,) * 16

        valid_idx, grad_sup, grad_weight, grad_bias = ctx.saved_tensors
        scale = grad_loss.detach().to(device=ctx.device, dtype=torch.float32).reshape(())

        grad_hidden = None
        if ctx.needs_input_grad[0] and grad_sup is not None:
            if ctx.all_supervised:
                _scale_inplace_if_needed(grad_sup, scale)
                grad_hidden = grad_sup
            else:
                grad_hidden = torch.zeros((ctx.total_rows, ctx.hidden_size), dtype=grad_sup.dtype, device=ctx.device)
                block = min(_SCATTER_MAX_BLOCK, triton.next_power_of_2(ctx.hidden_size))
                _scatter_scale_rows_kernel[(ctx.num_supervised,)](
                    grad_sup,
                    valid_idx,
                    grad_hidden,
                    scale,
                    ctx.hidden_size,
                    grad_sup.stride(0),
                    grad_hidden.stride(0),
                    BLOCK_SIZE=block,
                )

        out_grad_weight = None
        if ctx.needs_input_grad[1] and grad_weight is not None:
            _scale_inplace_if_needed(grad_weight, scale)
            if ctx.tied_slot is not None:
                ctx.tied_slot[0] = grad_weight
                out_grad_weight = None
            else:
                out_grad_weight = grad_weight

        out_grad_bias = None
        if ctx.needs_input_grad[2] and grad_bias is not None:
            _scale_inplace_if_needed(grad_bias, scale)
            out_grad_bias = grad_bias

        return (grad_hidden, out_grad_weight, out_grad_bias) + (None,) * 16


def _eager_exact_chunked_linear_ce(
    flat_hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    flat_targets: torch.Tensor,
    *,
    num_items_in_batch: torch.Tensor | int | float | None,
    ignore_index: int,
    hidden_scale: float | None,
    logit_scale: float | None,
    softcap: float | None,
    vocab_size: int | None,
    return_token_accuracy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact eager reference path used on CPU or unsupported dtypes."""
    valid_mask = flat_targets != ignore_index
    num_supervised = int(valid_mask.sum().item())
    if num_supervised == 0:
        zero = (flat_hidden.sum() * 0.0).float() + (weight.sum() * 0.0).float()
        if bias is not None:
            zero = zero + (bias.sum() * 0.0).float()
        acc = torch.zeros((), dtype=torch.float32, device=flat_hidden.device) if return_token_accuracy else None
        return zero, acc

    h_sup = flat_hidden[valid_mask]
    t_sup = flat_targets[valid_mask]
    if hidden_scale is not None:
        h_sup = h_sup * hidden_scale
    w_kept = weight[:vocab_size] if vocab_size is not None else weight
    b_kept = None if bias is None else (bias[:vocab_size] if vocab_size is not None else bias)
    logits = F.linear(h_sup, w_kept, b_kept).float()
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    denom = _resolve_denom(num_items_in_batch, num_supervised, logits.device)
    loss_sum = F.cross_entropy(logits, t_sup, ignore_index=ignore_index, reduction="sum")
    loss = torch.where(denom > 0.0, loss_sum / denom, loss_sum.new_zeros(()))
    acc = None
    if return_token_accuracy:
        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == t_sup).float().mean()
    return loss, acc


def exact_chunked_linear_ce(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    bias: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    valid_idx: torch.Tensor | None = None,
    num_supervised: int | None = None,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    hidden_scale: float | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
    return_token_accuracy: bool = True,
    max_chunk_bytes: int = MAX_LOGIT_CHUNK_BYTES,
    ce_block_size: int | None = None,
    ce_num_warps: int | None = None,
    fp32_weight_grad_accum: bool = False,
    tied_slot: list[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact chunked linear cross-entropy over supervised rows only with optional softcap/scale/bias/vocab cut.

    Accepts ``[B, S, H]`` or ``[T, H]`` hidden states and a 2-D ``[V, H]`` head weight; uses the in-place Triton
    kernel on CUDA bf16/fp16/fp32 and exact eager math otherwise."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("exact_chunked_linear_ce requires labels or shift_labels")
        shift_labels = shift_causal_labels(labels, ignore_index=ignore_index)

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_targets = shift_labels.reshape(-1)
    if flat_targets.device != flat_hidden.device:
        flat_targets = flat_targets.to(flat_hidden.device)
    if flat_targets.numel() != flat_hidden.shape[0]:
        raise ValueError(
            f"hidden_states has {flat_hidden.shape[0]} positions but shift_labels has {flat_targets.numel()}"
        )

    if (
        not flat_hidden.is_cuda
        or flat_hidden.dtype not in _SUPPORTED_CUDA_DTYPES
        or weight.dtype not in _SUPPORTED_CUDA_DTYPES
        or (bias is not None and bias.dtype not in _SUPPORTED_CUDA_DTYPES)
    ):
        return _eager_exact_chunked_linear_ce(
            flat_hidden,
            weight,
            bias,
            flat_targets,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            hidden_scale=hidden_scale,
            logit_scale=logit_scale,
            softcap=softcap,
            vocab_size=vocab_size,
            return_token_accuracy=return_token_accuracy,
        )

    if num_supervised is None:
        if valid_idx is not None:
            num_supervised = int(valid_idx.numel())
        else:
            valid_idx = (flat_targets != ignore_index).nonzero(as_tuple=False).squeeze(-1)
            num_supervised = int(valid_idx.numel())

    loss, acc = _ExactChunkedLinearCEFunction.apply(
        flat_hidden,
        weight,
        bias,
        flat_targets,
        valid_idx,
        num_supervised,
        num_items_in_batch,
        ignore_index,
        hidden_scale,
        logit_scale,
        softcap,
        vocab_size,
        return_token_accuracy,
        max_chunk_bytes,
        ce_block_size,
        ce_num_warps,
        fp32_weight_grad_accum,
        torch.is_grad_enabled(),
        tied_slot,
    )
    return loss, acc if return_token_accuracy else None


def get_exact_chunked_ce_triton_kernels() -> dict[str, object]:
    """Return the Triton JIT kernels and launch constants owned by ``exact_chunked_ce`` for offline precompilation."""
    return {
        "ce_inplace": _exact_chunked_ce_inplace_kernel,
        "conditional_scale": _conditional_scale_inplace_kernel,
        "scatter_scale_rows": _scatter_scale_rows_kernel,
        "sorted_embed_grad_add": _sorted_embed_grad_add_kernel,
        "scale_block_size": _SCALE_BLOCK_SIZE,
        "scatter_max_block": _SCATTER_MAX_BLOCK,
        "embed_add_block_h": _EMBED_ADD_BLOCK_H,
    }
