"""Fused chunked softcapped linear cross-entropy for large-vocabulary causal LMs. Compacts to supervised rows,
splits unaligned vocabulary widths into 64-aligned GEMMs, runs a two-pass in-place Triton softcap/CE/argmax/dlogits
kernel, and computes input gradients inside the chunk loop without materializing the full logits plane."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import tanh as _libdevice_tanh

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_LOG2_E = tl.constexpr(1.4426950408889634)
# Target transient logits buffer per chunk (~1 GiB): keeps 1k-4k SFT points in one chunk while bounding 32k peaks.
_TARGET_LOGIT_BYTES = 1 << 30
# Multiple-of-64 width avoids the SM90/SM100 bf16 non-multiple-of-8 GEMM cliff at minimal tail overhead.
_GEMM_ALIGNMENT = 64
_MIN_CHUNK_ROWS = 256
# 4096 cols x 32 warps pins 1 CTA/SM so pass 2 hits L2 on 200k-vocab rows (814 GB/s effective on RTX 4090).
_CE_BLOCK_SIZE = 4096
_CE_NUM_WARPS = 32
_SCATTER_MAX_BLOCK = 4096
# Avoid overflowing fp16 accumulators on direct single-chunk dW; bf16 matches fp32 exponent range.
_FP16_SAFE_DTYPES = (torch.bfloat16, torch.float32)


def chunked_softcapped_ce_enabled() -> bool:
    """Whether Inkling 2's labelled training head runs the fused chunked softcapped cross-entropy kernel."""
    return env_flag("HALO_CHUNKED_SOFTCAPPED_CE", default=False)


@triton.jit
def _softcapped_ce_inplace_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    correct_ptr,
    n_cols,
    n_cols_aligned,
    stride_row,
    softcap,
    inv_softcap,
    HAS_SOFTCAP: tl.constexpr,
    HAS_GRAD: tl.constexpr,
    COMPUTE_ACCURACY: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(targets_ptr + row).to(tl.int32)
    row_ptr = logits_ptr + row * stride_row

    raw_y = tl.load(row_ptr + y).to(tl.float32)
    z_y = softcap * _libdevice_tanh(raw_y * inv_softcap) if HAS_SOFTCAP else raw_y

    m = float("-inf")
    d = 0.0
    argmax_idx = 0
    n_tiles = tl.cdiv(n_cols, BLOCK_SIZE)

    for tile_idx in range(0, n_tiles):
        col_start = tile_idx * BLOCK_SIZE
        offs = col_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(row_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        z = softcap * _libdevice_tanh(x * inv_softcap) if HAS_SOFTCAP else x
        z = tl.where(mask, z, float("-inf"))
        block_max = tl.max(z, axis=0)
        if COMPUTE_ACCURACY:  # noqa: SIM102
            if block_max > m:
                is_max = z == block_max
                argmax_idx = tl.min(tl.where(is_max, offs, n_cols), axis=0)
        m_new = tl.maximum(m, block_max)
        d = d * tl.exp2((m - m_new) * _LOG2_E) + tl.sum(tl.exp2((z - m_new) * _LOG2_E), axis=0)
        m = m_new

    lse = m + tl.log(d)
    tl.store(loss_ptr + row, lse - z_y)
    if COMPUTE_ACCURACY:
        tl.store(correct_ptr + row, tl.where(argmax_idx == y, 1.0, 0.0))

    if HAS_GRAD:
        inv_d = 1.0 / d
        # Sweep tiles in reverse so the tail most recently touched in pass 1 hits L2 first.
        for rev_idx in range(0, n_tiles):
            tile_idx = n_tiles - 1 - rev_idx
            col_start = tile_idx * BLOCK_SIZE
            offs = col_start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_cols
            store_mask = offs < n_cols_aligned
            x = tl.load(row_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_SOFTCAP:
                t = _libdevice_tanh(x * inv_softcap)
                z = softcap * t
            else:
                t = 0.0
                z = x
            p = tl.exp2((z - m) * _LOG2_E) * inv_d
            dx = p - tl.where(offs == y, 1.0, 0.0)
            if HAS_SOFTCAP:
                dx = dx * (1.0 - t * t)
            dx = tl.where(mask, dx, 0.0)
            tl.store(row_ptr + offs, dx, mask=store_mask, eviction_policy="evict_first")


@triton.jit
def _scatter_scale_kernel(
    src_ptr,
    idx_ptr,
    dst_ptr,
    scale_ptr,
    n_cols,
    stride_src,
    stride_dst,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dst_row = tl.load(idx_ptr + row).to(tl.int64)
    scale = tl.load(scale_ptr).to(tl.float32)
    src_row_ptr = src_ptr + row * stride_src
    dst_row_ptr = dst_ptr + dst_row * stride_dst
    for col_start in range(0, n_cols, BLOCK_SIZE):
        offs = col_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        val = tl.load(src_row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dst_row_ptr + offs, val * scale, mask=mask)


def _split_vocab_geometry(vocab_size: int) -> tuple[int, int, int]:
    """``(v_main, v_tail, v_aligned)``: splits an unaligned vocabulary width into a 64-aligned main slice and a
    64-padded tail so every cuBLAS bf16 GEMM operand and stride is 128-byte aligned."""
    if vocab_size % 8 == 0:
        return vocab_size, 0, vocab_size
    v_main = (vocab_size // _GEMM_ALIGNMENT) * _GEMM_ALIGNMENT
    v_tail = vocab_size - v_main
    v_tail_pad = ((v_tail + _GEMM_ALIGNMENT - 1) // _GEMM_ALIGNMENT) * _GEMM_ALIGNMENT
    return v_main, v_tail, v_main + v_tail_pad


def _resolve_chunk_rows(n_sup: int, v_aligned: int, elem_size: int) -> int:
    """Balanced chunk size bounded by ``_TARGET_LOGIT_BYTES``."""
    max_rows = max(_MIN_CHUNK_ROWS, _TARGET_LOGIT_BYTES // max(v_aligned * elem_size, 1))
    if n_sup <= max_rows:
        return n_sup
    num_chunks = (n_sup + max_rows - 1) // max_rows
    return (n_sup + num_chunks - 1) // num_chunks


def _pad_tail_rows(tensor: torch.Tensor, v_main: int, v_aligned: int) -> torch.Tensor:
    pad = v_aligned - tensor.shape[0]
    if tensor.ndim == 2:
        return F.pad(tensor[v_main:], (0, 0, 0, pad))
    return F.pad(tensor[v_main:], (0, pad))


def _project_chunk(
    h_chunk: torch.Tensor,
    w_main: torch.Tensor,
    w_tail_pad: torch.Tensor | None,
    bias_pad: torch.Tensor | None,
    out_buf: torch.Tensor,
    v_main: int,
) -> None:
    if w_tail_pad is None:
        torch.mm(h_chunk, w_main.t(), out=out_buf)
    else:
        if v_main > 0:
            torch.mm(h_chunk, w_main.t(), out=out_buf[:, :v_main])
        torch.mm(h_chunk, w_tail_pad.t(), out=out_buf[:, v_main:])
    if bias_pad is not None:
        out_buf.add_(bias_pad)


def _dinput_chunk(
    dlogits_chunk: torch.Tensor,
    w_main: torch.Tensor,
    w_tail_pad: torch.Tensor | None,
    out_dh: torch.Tensor,
    v_main: int,
) -> None:
    if w_tail_pad is None:
        torch.mm(dlogits_chunk, w_main, out=out_dh)
    elif v_main > 0:
        torch.mm(dlogits_chunk[:, :v_main], w_main, out=out_dh)
        out_dh.addmm_(dlogits_chunk[:, v_main:], w_tail_pad)
    else:
        torch.mm(dlogits_chunk, w_tail_pad, out=out_dh)


def _accumulate_dweight_chunk(
    dlogits_chunk: torch.Tensor,
    h_chunk: torch.Tensor,
    grad_weight: torch.Tensor,
    v_main: int,
    v_tail: int,
    *,
    single_chunk_direct: bool,
) -> None:
    if single_chunk_direct:
        if v_tail == 0:
            torch.mm(dlogits_chunk.t(), h_chunk, out=grad_weight)
        else:
            if v_main > 0:
                torch.mm(dlogits_chunk[:, :v_main].t(), h_chunk, out=grad_weight[:v_main])
            tail_dw = torch.mm(dlogits_chunk[:, v_main:].t(), h_chunk)
            grad_weight[v_main:].copy_(tail_dw[:v_tail])
        return

    use_fp32_out = grad_weight.dtype == torch.float32 and dlogits_chunk.dtype in (torch.bfloat16, torch.float16)
    if v_tail == 0:
        if use_fp32_out:
            torch.addmm(grad_weight, dlogits_chunk.t(), h_chunk, out_dtype=torch.float32, out=grad_weight)
        else:
            grad_weight.addmm_(dlogits_chunk.t(), h_chunk)
    else:
        if v_main > 0:
            if use_fp32_out:
                torch.addmm(
                    grad_weight[:v_main],
                    dlogits_chunk[:, :v_main].t(),
                    h_chunk,
                    out_dtype=torch.float32,
                    out=grad_weight[:v_main],
                )
            else:
                grad_weight[:v_main].addmm_(dlogits_chunk[:, :v_main].t(), h_chunk)
        if use_fp32_out:
            tail_zeros = torch.zeros(
                (dlogits_chunk.shape[1] - v_main, h_chunk.shape[1]), device=h_chunk.device, dtype=torch.float32
            )
            tail_dw = torch.addmm(tail_zeros, dlogits_chunk[:, v_main:].t(), h_chunk, out_dtype=torch.float32)
            grad_weight[v_main:].add_(tail_dw[:v_tail])
        else:
            tail_dw = torch.mm(dlogits_chunk[:, v_main:].t(), h_chunk)
            grad_weight[v_main:].add_(tail_dw[:v_tail])


class _ChunkedSoftcappedCEFunction(torch.autograd.Function):
    """Exact fp32 softcapped CE over compacted supervised rows, with in-loop grads and zero-sync backward."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        sup_idx: torch.Tensor,
        sup_targets: torch.Tensor,
        softcap: float | None,
        compute_accuracy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        device = hidden.device
        compute_dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled() else hidden.dtype
        n_total, hidden_size = hidden.shape
        n_sup = sup_idx.shape[0]
        vocab_size = weight.shape[0]
        v_main, v_tail, v_aligned = _split_vocab_geometry(vocab_size)
        chunk_rows = _resolve_chunk_rows(n_sup, v_aligned, compute_dtype.itemsize)
        num_chunks = (n_sup + chunk_rows - 1) // chunk_rows

        needs_hidden = hidden.requires_grad
        needs_weight = weight.requires_grad
        needs_bias = bias is not None and bias.requires_grad
        has_grad = needs_hidden or needs_weight or needs_bias

        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_sup = hidden if n_sup == n_total else hidden.index_select(0, sup_idx)
            if h_sup.dtype != compute_dtype:
                h_sup = h_sup.to(compute_dtype)
            elif not h_sup.is_contiguous():
                h_sup = h_sup.contiguous()

            w_work = weight.detach()
            if w_work.dtype != compute_dtype:
                w_work = w_work.to(compute_dtype)
            w_main = w_work[:v_main] if v_tail > 0 else w_work
            w_tail_pad = _pad_tail_rows(w_work, v_main, v_aligned) if v_tail > 0 else None

            bias_pad = None
            if bias is not None:
                b_work = bias.detach().to(compute_dtype)
                bias_pad = F.pad(b_work, (0, v_aligned - vocab_size)) if v_tail > 0 else b_work

            dh_sup = torch.empty((n_sup, hidden_size), device=device, dtype=compute_dtype) if needs_hidden else None
            single_chunk_direct = (
                needs_weight
                and num_chunks == 1
                and weight.dtype in _FP16_SAFE_DTYPES
                and weight.dtype == compute_dtype
            )
            if needs_weight:
                grad_weight = (
                    torch.empty_like(weight)
                    if single_chunk_direct
                    else torch.zeros(weight.shape, device=device, dtype=torch.float32)
                )
            else:
                grad_weight = None
            grad_bias = torch.zeros(bias.shape, device=device, dtype=torch.float32) if needs_bias else None

            loss_1d = torch.empty((n_sup,), device=device, dtype=torch.float32)
            correct_1d = torch.empty((n_sup,), device=device, dtype=torch.float32) if compute_accuracy else None
            logits_buf = torch.empty((chunk_rows, v_aligned), device=device, dtype=compute_dtype)

            has_softcap = softcap is not None and softcap > 0.0
            softcap_f = float(softcap) if has_softcap else 1.0
            inv_softcap_f = (1.0 / softcap_f) if has_softcap else 1.0
            block_size = min(_CE_BLOCK_SIZE, triton.next_power_of_2(max(vocab_size, 64)))

            for start in range(0, n_sup, chunk_rows):
                end = min(start + chunk_rows, n_sup)
                rows = end - start
                h_chunk = h_sup[start:end]
                targets_chunk = sup_targets[start:end]
                buf_chunk = logits_buf[:rows]

                _project_chunk(h_chunk, w_main, w_tail_pad, bias_pad, buf_chunk, v_main)

                _softcapped_ce_inplace_kernel[(rows,)](
                    buf_chunk,
                    targets_chunk,
                    loss_1d[start:end],
                    correct_1d[start:end] if compute_accuracy else loss_1d[start:end],
                    vocab_size,
                    v_aligned,
                    buf_chunk.stride(0),
                    softcap_f,
                    inv_softcap_f,
                    HAS_SOFTCAP=has_softcap,
                    HAS_GRAD=has_grad,
                    COMPUTE_ACCURACY=compute_accuracy,
                    BLOCK_SIZE=block_size,
                    num_warps=_CE_NUM_WARPS,
                )

                if needs_hidden:
                    _dinput_chunk(buf_chunk, w_main, w_tail_pad, dh_sup[start:end], v_main)
                if needs_weight:
                    _accumulate_dweight_chunk(
                        buf_chunk,
                        h_chunk,
                        grad_weight,
                        v_main,
                        v_tail,
                        single_chunk_direct=single_chunk_direct,
                    )
                if needs_bias:
                    grad_bias.add_(buf_chunk[:, :vocab_size].sum(dim=0, dtype=torch.float32))

            del logits_buf
            loss_sum = loss_1d.sum()
            correct_sum = correct_1d.sum() if compute_accuracy else None
            if grad_weight is not None and grad_weight.dtype != weight.dtype:
                grad_weight = grad_weight.to(weight.dtype)
            if grad_bias is not None and grad_bias.dtype != bias.dtype:
                grad_bias = grad_bias.to(bias.dtype)

        ctx.save_for_backward(
            dh_sup if dh_sup is not None else hidden.new_empty((0,)),
            sup_idx,
            grad_weight if grad_weight is not None else hidden.new_empty((0,)),
            grad_bias if grad_bias is not None else hidden.new_empty((0,)),
        )
        ctx.n_total = n_total
        ctx.hidden_size = hidden_size
        ctx.hidden_dtype = hidden.dtype
        ctx.has_dh = dh_sup is not None
        ctx.has_dw = grad_weight is not None
        ctx.has_db = grad_bias is not None
        if correct_sum is not None:
            ctx.mark_non_differentiable(correct_sum)
        return loss_sum, correct_sum

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_correct: torch.Tensor | None):
        dh_sup, sup_idx, grad_weight, grad_bias = ctx.saved_tensors
        scale = grad_loss.to(torch.float32).contiguous()

        grad_hidden = None
        if ctx.has_dh:
            n_sup = sup_idx.shape[0]
            if n_sup == ctx.n_total:
                grad_hidden = (dh_sup.float() * scale).to(ctx.hidden_dtype)
            else:
                grad_hidden = torch.zeros((ctx.n_total, ctx.hidden_size), device=dh_sup.device, dtype=ctx.hidden_dtype)
                block_size = min(_SCATTER_MAX_BLOCK, triton.next_power_of_2(max(ctx.hidden_size, 32)))
                _scatter_scale_kernel[(n_sup,)](
                    dh_sup,
                    sup_idx,
                    grad_hidden,
                    scale,
                    ctx.hidden_size,
                    dh_sup.stride(0),
                    grad_hidden.stride(0),
                    BLOCK_SIZE=block_size,
                    num_warps=8,
                )

        out_dw = None
        if ctx.has_dw:
            out_dw = grad_weight.mul(scale.to(grad_weight.dtype))
        out_db = None
        if ctx.has_db:
            out_db = grad_bias.mul(scale.to(grad_bias.dtype))
        return grad_hidden, out_dw, out_db, None, None, None, None


def chunked_softcapped_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: int | torch.Tensor | None = None,
    compute_accuracy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Exact fp32 softcapped causal-LM cross-entropy and mean token accuracy over supervised rows. Returns ``None``
    when the batch holds zero supervised tokens so the caller can take its stock path."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("chunked_softcapped_cross_entropy requires labels or shift_labels.")
        shifted = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].reshape(-1)
    else:
        shifted = shift_labels.reshape(-1)

    if shifted.device != hidden_states.device:
        shifted = shifted.to(hidden_states.device)

    sup_idx = torch.nonzero(shifted != ignore_index, as_tuple=True)[0]
    n_sup = sup_idx.shape[0]
    if n_sup == 0:
        return None

    sup_targets = shifted.index_select(0, sup_idx).contiguous()
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    loss_sum, correct_sum = _ChunkedSoftcappedCEFunction.apply(
        flat_hidden,
        weight,
        bias,
        sup_idx,
        sup_targets,
        softcap,
        compute_accuracy,
    )

    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=torch.float32)
            if isinstance(num_items_in_batch, torch.Tensor)
            else float(num_items_in_batch)
        )
        loss = loss_sum / denom
    else:
        loss = loss_sum / float(n_sup)

    token_accuracy = (correct_sum / float(n_sup)) if (compute_accuracy and correct_sum is not None) else None
    return loss, token_accuracy


def warm_chunked_softcapped_ce(model: torch.nn.Module) -> None:
    """Compile the softcapped CE and backward scatter Triton kernels once at load so no step compiles mid-run."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if (
        head is None
        or not isinstance(head, torch.nn.Linear)
        or type(head.weight) not in (torch.Tensor, torch.nn.Parameter)
        or not head.weight.is_cuda
    ):
        return
    device = head.weight.device
    dtype = head.weight.dtype
    hidden_size = head.in_features
    vocab_size = head.out_features
    if vocab_size < 1:
        return
    warm_v = min(vocab_size, _CE_BLOCK_SIZE + (vocab_size % _GEMM_ALIGNMENT))
    warm_w = head.weight.detach()[:warm_v]
    dummy_hidden = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
    dummy_labels = torch.tensor([[0, 1 % warm_v, 2 % warm_v, LABEL_IGNORE_INDEX]], device=device, dtype=torch.long)
    softcap_mod = getattr(model, "logit_softcap", None)
    softcap = getattr(softcap_mod, "softcap", None)
    result = chunked_softcapped_cross_entropy(
        dummy_hidden,
        warm_w,
        labels=dummy_labels,
        softcap=softcap,
        compute_accuracy=True,
    )
    if result is not None:
        result[0].backward()
