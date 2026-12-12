"""Supervised-only chunked Triton LM-head for SMPO: projects only completion tokens, fuses bias / logit_scale /
softcap / fp32 online log-softmax / fp32 logit-sum in one forward kernel, and overwrites the logits buffer in place
with ``dlogits`` in one backward kernel. Never materializes ``[2B, L, V]`` logits or ``dlogits``."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from halo.kernels.head_logprobs import LowRankDelta

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as _triton_tanh
except ImportError:  # pragma: no cover - Halo's image ships Triton
    triton = None
    tl = None
    _triton_tanh = None

# Peak logits-chunk buffer cap: 1 GiB on >=64 GiB accelerators (A100-80G / H100 / H200 / B200 / B300) so typical
# 4096x4 preference batches fit in a single chunk with zero backward recompute GEMM, 512 MiB on smaller GPUs.
_LARGE_GPU_VRAM_BYTES = 64 << 30
_LARGE_GPU_CHUNK_BYTES = 1024 * 1024 * 1024
_SMALL_GPU_CHUNK_BYTES = 512 * 1024 * 1024
_CPU_CHUNK_BYTES = 128 * 1024 * 1024

_device_total_memory_cache: dict[int, int] = {}
_warmed_signatures: set[tuple[int, int, torch.dtype, bool, bool, bool]] = set()


if triton is not None:

    @triton.jit(do_not_specialize=["n_cols", "stride_x"])
    def _smpo_logprob_fwd_kernel(
        X_ptr,
        B_ptr,
        Y_ptr,
        OUT_LOGP_ptr,
        OUT_LSE_ptr,
        OUT_SUM_ptr,
        n_cols,
        stride_x,
        logit_scale,
        softcap,
        inv_softcap,
        HAS_BIAS: tl.constexpr,
        HAS_LOGIT_SCALE: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_ptr = X_ptr + row * stride_x
        y = tl.load(Y_ptr + row).to(tl.int64)

        m = -float("inf")
        d = 0.0
        logit_sum = 0.0

        for off in range(0, n_cols, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                z = z + tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_LOGIT_SCALE:
                z = z * logit_scale
            if HAS_SOFTCAP:
                z = _triton_tanh(z * inv_softcap) * softcap
            logit_sum += tl.sum(tl.where(mask, z, 0.0), axis=0)
            z_masked = tl.where(mask, z, -float("inf"))
            block_max = tl.max(z_masked, axis=0)
            m_new = tl.maximum(m, block_max)
            rescale = tl.where(m == m_new, 1.0, tl.exp(m - m_new))
            d = d * rescale + tl.sum(tl.exp(z_masked - m_new), axis=0)
            m = m_new

        valid_y = (y >= 0) & (y < n_cols)
        y_safe = tl.where(valid_y, y, 0)
        z_y = tl.load(row_ptr + y_safe).to(tl.float32)
        if HAS_BIAS:
            z_y = z_y + tl.load(B_ptr + y_safe).to(tl.float32)
        if HAS_LOGIT_SCALE:
            z_y = z_y * logit_scale
        if HAS_SOFTCAP:
            z_y = _triton_tanh(z_y * inv_softcap) * softcap

        lse = m + tl.log(d)
        logp = tl.where(valid_y, z_y - lse, 0.0)
        tl.store(OUT_LOGP_ptr + row, logp)
        tl.store(OUT_LSE_ptr + row, lse)
        tl.store(OUT_SUM_ptr + row, logit_sum)

    @triton.jit(do_not_specialize=["n_cols", "stride_x"])
    def _smpo_logprob_bwd_inplace_kernel(
        X_ptr,
        B_ptr,
        Y_ptr,
        LSE_ptr,
        GRAD_ptr,
        n_cols,
        stride_x,
        logit_scale,
        softcap,
        inv_softcap,
        HAS_BIAS: tl.constexpr,
        HAS_LOGIT_SCALE: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_ptr = X_ptr + row * stride_x
        y = tl.load(Y_ptr + row).to(tl.int64)
        g = tl.load(GRAD_ptr + row).to(tl.float32)
        valid_y = (y >= 0) & (y < n_cols)
        g = tl.where(valid_y, g, 0.0)

        if g == 0.0:
            zeros = tl.zeros((BLOCK_SIZE,), dtype=tl.float32).to(X_ptr.dtype.element_ty)
            for off in range(0, n_cols, BLOCK_SIZE):
                cols = off + tl.arange(0, BLOCK_SIZE)
                mask = cols < n_cols
                tl.store(row_ptr + cols, zeros, mask=mask)
            return

        lse = tl.load(LSE_ptr + row).to(tl.float32)
        for off in range(0, n_cols, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                z = z + tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_LOGIT_SCALE:
                z = z * logit_scale
            if HAS_SOFTCAP:
                t = _triton_tanh(z * inv_softcap)
                z = t * softcap
                probs = tl.exp(z - lse)
                grad = g * (tl.where(cols == y, 1.0, 0.0) - probs) * (1.0 - t * t)
            else:
                probs = tl.exp(z - lse)
                grad = g * (tl.where(cols == y, 1.0, 0.0) - probs)
            if HAS_LOGIT_SCALE:
                grad = grad * logit_scale
            tl.store(row_ptr + cols, grad.to(X_ptr.dtype.element_ty), mask=mask)


def _block_config(vocab_size: int) -> tuple[int, int]:
    """Choose Triton tile width and warp count; all production vocabularies (>=8192) share one compiled specialization."""
    if triton is None:
        return 4096, 8
    block_size = min(8192, max(256, triton.next_power_of_2(max(vocab_size, 1))))
    num_warps = 8 if block_size >= 4096 else 4
    return block_size, num_warps


def _device_total_memory(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    total = _device_total_memory_cache.get(index)
    if total is None:
        total = int(torch.cuda.get_device_properties(index).total_memory)
        _device_total_memory_cache[index] = total
    return total


def _resolve_chunk_rows(
    n_rows: int,
    vocab_size: int,
    elem_bytes: int,
    device: torch.device,
    explicit_chunk_rows: int | None,
) -> int:
    if n_rows <= 0:
        return 0
    if explicit_chunk_rows is not None:
        return max(1, min(n_rows, explicit_chunk_rows))
    if device.type == "cuda":
        budget = (
            _LARGE_GPU_CHUNK_BYTES if _device_total_memory(device) >= _LARGE_GPU_VRAM_BYTES else _SMALL_GPU_CHUNK_BYTES
        )
    else:
        budget = _CPU_CHUNK_BYTES
    chunk_rows = max(1, budget // max(vocab_size * elem_bytes, 1))
    return min(n_rows, chunk_rows)


def _chunk_raw_logits(
    h_chunk: torch.Tensor,
    weight_t: torch.Tensor,
    low_rank: Sequence[LowRankDelta],
    start: int,
    end: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    gemm_dtype = h_chunk.dtype
    raw = torch.mm(h_chunk, weight_t, out=out) if out is not None else torch.mm(h_chunk, weight_t)
    for delta in low_rank:
        x_chunk = delta.inputs[start:end]
        if x_chunk.dtype != gemm_dtype:
            x_chunk = x_chunk.to(gemm_dtype)
        down = delta.down if delta.down.dtype == gemm_dtype else delta.down.to(gemm_dtype)
        up = delta.up if delta.up.dtype == gemm_dtype else delta.up.to(gemm_dtype)
        factor = torch.mm(x_chunk, down.t())
        raw.addmm_(factor, up.t(), alpha=delta.scaling)
    return raw


def _transform_logits_eager(
    raw: torch.Tensor,
    bias: torch.Tensor | None,
    logit_scale: float | None,
    softcap: float | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    z = raw.float()
    if bias is not None:
        z = z + bias.float()
    if logit_scale is not None:
        z = z * logit_scale
    if softcap is None:
        return z, None
    t = torch.tanh(z / softcap)
    return t * softcap, t


def _chunk_fwd(
    raw: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    logit_scale: float | None,
    softcap: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, n_cols = raw.shape
    if raw.is_cuda and triton is not None:
        if not raw.is_contiguous():
            raw = raw.contiguous()
        targets_c = targets.contiguous()
        bias_c = bias.contiguous() if bias is not None else raw
        logps = torch.empty((n_rows,), device=raw.device, dtype=torch.float32)
        lse = torch.empty((n_rows,), device=raw.device, dtype=torch.float32)
        logit_sums = torch.empty((n_rows,), device=raw.device, dtype=torch.float32)
        block_size, num_warps = _block_config(n_cols)
        has_scale = logit_scale is not None
        has_cap = softcap is not None
        _smpo_logprob_fwd_kernel[(n_rows,)](
            raw,
            bias_c,
            targets_c,
            logps,
            lse,
            logit_sums,
            n_cols,
            raw.stride(0),
            float(logit_scale) if has_scale else 1.0,
            float(softcap) if has_cap else 1.0,
            (1.0 / float(softcap)) if has_cap else 1.0,
            HAS_BIAS=bias is not None,
            HAS_LOGIT_SCALE=has_scale,
            HAS_SOFTCAP=has_cap,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        return logps, lse, logit_sums

    z, _ = _transform_logits_eager(raw, bias, logit_scale, softcap)
    lse = torch.logsumexp(z, dim=-1)
    logit_sums = z.sum(dim=-1)
    valid = (targets >= 0) & (targets < n_cols)
    safe_targets = targets.clamp(0, max(n_cols - 1, 0))
    target_z = z.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    logps = torch.where(valid, target_z - lse, torch.zeros_like(lse))
    return logps, lse, logit_sums


def _chunk_bwd_inplace(
    raw: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    grad_logps: torch.Tensor,
    bias: torch.Tensor | None,
    logit_scale: float | None,
    softcap: float | None,
) -> torch.Tensor:
    n_rows, n_cols = raw.shape
    if raw.is_cuda and triton is not None:
        if not raw.is_contiguous():
            raw = raw.contiguous()
        targets_c = targets.contiguous()
        lse_c = lse.contiguous()
        grad_c = grad_logps.contiguous()
        bias_c = bias.contiguous() if bias is not None else raw
        block_size, num_warps = _block_config(n_cols)
        has_scale = logit_scale is not None
        has_cap = softcap is not None
        _smpo_logprob_bwd_inplace_kernel[(n_rows,)](
            raw,
            bias_c,
            targets_c,
            lse_c,
            grad_c,
            n_cols,
            raw.stride(0),
            float(logit_scale) if has_scale else 1.0,
            float(softcap) if has_cap else 1.0,
            (1.0 / float(softcap)) if has_cap else 1.0,
            HAS_BIAS=bias is not None,
            HAS_LOGIT_SCALE=has_scale,
            HAS_SOFTCAP=has_cap,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        return raw

    z, tanh_val = _transform_logits_eager(raw, bias, logit_scale, softcap)
    probs = torch.exp(z - lse.unsqueeze(-1))
    valid = (targets >= 0) & (targets < n_cols)
    g = torch.where(valid, grad_logps.float(), torch.zeros_like(grad_logps, dtype=torch.float32))
    grad_z = -g.unsqueeze(-1) * probs
    if valid.any():
        row_idx = torch.arange(n_rows, device=raw.device)[valid]
        grad_z[row_idx, targets[valid]] += g[valid]
    if tanh_val is not None:
        grad_z = grad_z * (1.0 - tanh_val.square())
    if logit_scale is not None:
        grad_z = grad_z * logit_scale
    return grad_z.to(raw.dtype)


def _unpack_low_rank(scalings: tuple[float, ...], tensors: Sequence[torch.Tensor]) -> list[LowRankDelta]:
    return [
        LowRankDelta(inputs, down, up, scaling)
        for scaling, (inputs, down, up) in zip(
            scalings, (tensors[i : i + 3] for i in range(0, len(tensors), 3)), strict=True
        )
    ]


class _GatherUniqueRows(torch.autograd.Function):
    """Gather rows at strictly unique flat indices: ``index_select`` forward, atomic-free ``index_copy_`` backward."""

    @staticmethod
    def forward(ctx, hidden_flat: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(positions)
        ctx.num_rows = hidden_flat.shape[0]
        return hidden_flat.index_select(0, positions)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        (positions,) = ctx.saved_tensors
        grad_in = grad_out.new_zeros((ctx.num_rows, grad_out.shape[1]))
        if positions.numel() > 0:
            grad_in.index_copy_(0, positions, grad_out)
        return grad_in, None


def gather_unique_rows(hidden_flat: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Gather rows at unique 1-D ``positions`` from ``[total_tokens, H]`` with deterministic atomic-free backward."""
    return _GatherUniqueRows.apply(hidden_flat, positions)


class _SMPOHeadLogprobsFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: torch.Tensor | None,
        logit_scale: float | None,
        softcap: float | None,
        explicit_chunk_rows: int | None,
        scalings: tuple[float, ...],
        *low_rank_tensors: torch.Tensor,
    ):
        n_rows = hidden.shape[0]
        vocab_size = weight.shape[0]
        device = hidden.device
        low_rank = _unpack_low_rank(scalings, low_rank_tensors)

        if n_rows == 0:
            empty_logps = torch.empty((0,), device=device, dtype=torch.float32)
            empty_sums = torch.empty((0,), device=device, dtype=torch.float32)
            empty_bias = bias if bias is not None else hidden.new_empty((0,))
            ctx.save_for_backward(
                hidden, weight, targets, empty_bias, empty_sums, hidden.new_empty((0,)), *low_rank_tensors
            )
            ctx.has_bias = bias is not None
            ctx.has_retained_raw = False
            ctx.logit_scale = logit_scale
            ctx.softcap = softcap
            ctx.chunk_rows = 0
            ctx.scalings = scalings
            ctx.mark_non_differentiable(empty_sums)
            return empty_logps, empty_sums

        with torch.autocast(device.type, enabled=False):
            gemm_dtype = hidden.dtype
            chunk_rows = _resolve_chunk_rows(n_rows, vocab_size, hidden.element_size(), device, explicit_chunk_rows)
            single_chunk = chunk_rows >= n_rows
            weight_gemm = weight if weight.dtype == gemm_dtype else weight.to(gemm_dtype)
            weight_t = weight_gemm.t()

            retained_raw: torch.Tensor | None = None
            if single_chunk:
                raw = _chunk_raw_logits(hidden, weight_t, low_rank, 0, n_rows)
                logps, lse, logit_sums = _chunk_fwd(raw, targets, bias, logit_scale, softcap)
                if any(ctx.needs_input_grad):
                    retained_raw = raw
            else:
                logps = torch.empty((n_rows,), device=device, dtype=torch.float32)
                lse = torch.empty((n_rows,), device=device, dtype=torch.float32)
                logit_sums = torch.empty((n_rows,), device=device, dtype=torch.float32)
                raw_buf = torch.empty((chunk_rows, vocab_size), device=device, dtype=gemm_dtype)
                for start in range(0, n_rows, chunk_rows):
                    end = min(start + chunk_rows, n_rows)
                    raw_view = raw_buf[: end - start]
                    raw = _chunk_raw_logits(hidden[start:end], weight_t, low_rank, start, end, out=raw_view)
                    c_logps, c_lse, c_sums = _chunk_fwd(raw, targets[start:end], bias, logit_scale, softcap)
                    logps[start:end] = c_logps
                    lse[start:end] = c_lse
                    logit_sums[start:end] = c_sums

        saved_bias = bias if bias is not None else hidden.new_empty((0,))
        saved_raw = retained_raw if retained_raw is not None else hidden.new_empty((0,))
        ctx.save_for_backward(hidden, weight, targets, saved_bias, lse, saved_raw, *low_rank_tensors)
        ctx.has_bias = bias is not None
        ctx.has_retained_raw = retained_raw is not None
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        ctx.chunk_rows = chunk_rows
        ctx.scalings = scalings
        ctx.mark_non_differentiable(logit_sums)
        return logps, logit_sums

    @staticmethod
    def backward(ctx, grad_logps: torch.Tensor, _grad_logit_sums):
        hidden, weight, targets, saved_bias, lse, saved_raw, *low_rank_tensors = ctx.saved_tensors
        bias = saved_bias if ctx.has_bias else None
        retained_raw = saved_raw if ctx.has_retained_raw else None
        needs_hidden, needs_weight, _, needs_bias = ctx.needs_input_grad[:4]
        needs_low_rank_flat = ctx.needs_input_grad[8:]
        needs_low_rank = [needs_low_rank_flat[i : i + 3] for i in range(0, len(needs_low_rank_flat), 3)]
        low_rank = _unpack_low_rank(ctx.scalings, low_rank_tensors)

        n_rows = hidden.shape[0]
        if n_rows == 0:
            grad_hidden = torch.zeros_like(hidden) if needs_hidden else None
            grad_weight = torch.zeros_like(weight) if needs_weight else None
            grad_bias = torch.zeros_like(bias) if (bias is not None and needs_bias) else None
            grad_lr = [
                torch.zeros_like(tensor) if flag else None
                for tensor, flag in zip(low_rank_tensors, needs_low_rank_flat, strict=True)
            ]
            return grad_hidden, grad_weight, None, grad_bias, None, None, None, None, *grad_lr

        device = hidden.device
        vocab_size = weight.shape[0]
        gemm_dtype = hidden.dtype

        with torch.autocast(device.type, enabled=False):
            weight_gemm = weight if weight.dtype == gemm_dtype else weight.to(gemm_dtype)
            grad_hidden = torch.empty_like(hidden) if needs_hidden else None
            grad_bias = (
                torch.zeros((vocab_size,), device=device, dtype=torch.float32)
                if (bias is not None and needs_bias)
                else None
            )
            grad_low_rank: list[list[torch.Tensor | None]] = [
                [
                    (
                        torch.empty_like(delta.inputs)
                        if idx == 0
                        else torch.zeros(t.shape, device=device, dtype=torch.float32)
                    )
                    if need
                    else None
                    for idx, (t, need) in enumerate(zip((delta.inputs, delta.down, delta.up), flags, strict=True))
                ]
                for delta, flags in zip(low_rank, needs_low_rank, strict=True)
            ]

            def _apply_low_rank_bwd(d_raw_chunk: torch.Tensor, start: int, end: int) -> None:
                for delta, grads in zip(low_rank, grad_low_rank, strict=True):
                    g_in, g_down, g_up = grads
                    if g_in is None and g_down is None and g_up is None:
                        continue
                    x_chunk = delta.inputs[start:end]
                    x_gemm = x_chunk if x_chunk.dtype == gemm_dtype else x_chunk.to(gemm_dtype)
                    down_gemm = delta.down if delta.down.dtype == gemm_dtype else delta.down.to(gemm_dtype)
                    up_gemm = delta.up if delta.up.dtype == gemm_dtype else delta.up.to(gemm_dtype)
                    if g_in is not None or g_down is not None:
                        d_factor = torch.mm(d_raw_chunk, up_gemm) * delta.scaling
                        if g_in is not None:
                            g_in[start:end] = torch.mm(d_factor, down_gemm).to(delta.inputs.dtype)
                        if g_down is not None:
                            g_down.add_(torch.mm(d_factor.t(), x_gemm).float())
                    if g_up is not None:
                        factor = torch.mm(x_gemm, down_gemm.t()) * delta.scaling
                        g_up.add_(torch.mm(d_raw_chunk.t(), factor).float())

            if retained_raw is not None:
                d_raw = _chunk_bwd_inplace(retained_raw, targets, lse, grad_logps, bias, ctx.logit_scale, ctx.softcap)
                if grad_hidden is not None:
                    torch.mm(d_raw, weight_gemm, out=grad_hidden)
                if needs_weight:
                    grad_weight = torch.mm(d_raw.t(), hidden)
                    if grad_weight.dtype != weight.dtype:
                        grad_weight = grad_weight.to(weight.dtype)
                else:
                    grad_weight = None
                if grad_bias is not None:
                    grad_bias.add_(d_raw.float().sum(dim=0))
                _apply_low_rank_bwd(d_raw, 0, n_rows)
            else:
                chunk_rows = ctx.chunk_rows
                weight_t = weight_gemm.t()
                raw_buf = torch.empty((chunk_rows, vocab_size), device=device, dtype=gemm_dtype)
                if needs_weight:
                    same_dtype = weight.dtype == gemm_dtype
                    grad_weight = torch.zeros(
                        weight.shape, device=device, dtype=weight.dtype if same_dtype else torch.float32
                    )
                else:
                    same_dtype = True
                    grad_weight = None

                for start in range(0, n_rows, chunk_rows):
                    end = min(start + chunk_rows, n_rows)
                    h_chunk = hidden[start:end]
                    raw_view = raw_buf[: end - start]
                    raw = _chunk_raw_logits(h_chunk, weight_t, low_rank, start, end, out=raw_view)
                    d_raw = _chunk_bwd_inplace(
                        raw,
                        targets[start:end],
                        lse[start:end],
                        grad_logps[start:end],
                        bias,
                        ctx.logit_scale,
                        ctx.softcap,
                    )
                    if grad_hidden is not None:
                        torch.mm(d_raw, weight_gemm, out=grad_hidden[start:end])
                    if grad_weight is not None:
                        if same_dtype:
                            grad_weight.addmm_(d_raw.t(), h_chunk)
                        else:
                            grad_weight.add_(torch.mm(d_raw.t(), h_chunk).float())
                    if grad_bias is not None:
                        grad_bias.add_(d_raw.float().sum(dim=0))
                    _apply_low_rank_bwd(d_raw, start, end)

                if grad_weight is not None and grad_weight.dtype != weight.dtype:
                    grad_weight = grad_weight.to(weight.dtype)

        if grad_bias is not None and grad_bias.dtype != bias.dtype:
            grad_bias = grad_bias.to(bias.dtype)
        grad_lr_flat = [
            None if grad is None else grad.to(tensor.dtype)
            for grad, tensor in zip((g for grads in grad_low_rank for g in grads), low_rank_tensors, strict=True)
        ]
        return grad_hidden, grad_weight, None, grad_bias, None, None, None, None, *grad_lr_flat


def chunked_smpo_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    low_rank: Sequence[LowRankDelta] = (),
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(logps, row_logit_sums)`` in fp32 for ``[N_sup, H]`` supervised hidden states without building a full
    ``[2B, L, V]`` logits tensor. ``row_logit_sums`` is detached and matches ``logits.sum(dim=-1, dtype=float32)``."""
    low_rank_tensors = [
        tensor
        for delta in low_rank
        for tensor in (delta.inputs.reshape(-1, delta.inputs.shape[-1]), delta.down, delta.up)
    ]
    return _SMPOHeadLogprobsFunction.apply(
        hidden.reshape(-1, hidden.shape[-1]),
        weight,
        targets.reshape(-1),
        bias,
        logit_scale,
        softcap,
        chunk_rows,
        tuple(delta.scaling for delta in low_rank),
        *low_rank_tensors,
    )


def warm_smpo_head_kernels(
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    *,
    has_bias: bool = False,
    logit_scale: float | None = None,
    softcap: float | None = None,
) -> None:
    """Precompile the forward and in-place backward Triton kernels once before step 1."""
    if triton is None or device.type != "cuda" or vocab_size <= 0:
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    block_size, _ = _block_config(vocab_size)
    sig = (dev_idx, block_size, dtype, has_bias, logit_scale is not None, softcap is not None)
    if sig in _warmed_signatures:
        return
    with torch.no_grad():
        raw = torch.zeros((2, vocab_size), device=device, dtype=dtype)
        targets = torch.zeros((2,), device=device, dtype=torch.long)
        bias = torch.zeros((vocab_size,), device=device, dtype=dtype) if has_bias else None
        _, lse, _ = _chunk_fwd(raw, targets, bias, logit_scale, softcap)
        grad = torch.ones((2,), device=device, dtype=torch.float32)
        _chunk_bwd_inplace(raw, targets, lse, grad, bias, logit_scale, softcap)
    _warmed_signatures.add(sig)
