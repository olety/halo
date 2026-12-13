"""Fused BSHD-native QK RMSNorm + RoPE Triton kernels (forward and deterministic backward) for Qwen3 attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qk_norm_rope_fwd_kernel(
    q_in_ptr,
    q_in_row_stride,
    k_in_ptr,
    k_in_row_stride,
    q_out_ptr,
    q_out_row_stride,
    k_out_ptr,
    k_out_row_stride,
    wq_ptr,
    wk_ptr,
    rstd_q_ptr,
    rstd_q_row_stride,
    rstd_k_ptr,
    rstd_k_row_stride,
    cos_ptr,
    cos_row_stride,
    sin_ptr,
    sin_row_stride,
    seq_len,
    eps,
    cos_bs: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    n_q_blocks: tl.constexpr,
    head_dim: tl.constexpr,
    half_d: tl.constexpr,
    hpb: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)

    pos_idx = tok % seq_len
    cs_off = tl.where(cos_bs == 1, pos_idx * cos_row_stride, tok * cos_row_stride)

    d_offs = tl.arange(0, half_d)
    c = tl.load(cos_ptr + cs_off + d_offs)
    s = tl.load(sin_ptr + cs_off + d_offs)

    is_q = blk < n_q_blocks
    h_start = tl.where(is_q, blk * hpb, (blk - n_q_blocks) * hpb)
    h_limit = tl.where(is_q, n_qh, n_kh)
    h_offs = h_start + tl.arange(0, hpb)
    h_mask = h_offs < h_limit

    if is_q:
        w1 = tl.load(wq_ptr + d_offs)
        w2 = tl.load(wq_ptr + half_d + d_offs)
        in_base = q_in_ptr + tok * q_in_row_stride
        out_base = q_out_ptr + tok * q_out_row_stride
        rstd_base = rstd_q_ptr + tok * rstd_q_row_stride
    else:
        w1 = tl.load(wk_ptr + d_offs)
        w2 = tl.load(wk_ptr + half_d + d_offs)
        in_base = k_in_ptr + tok * k_in_row_stride
        out_base = k_out_ptr + tok * k_out_row_stride
        rstd_base = rstd_k_ptr + tok * rstd_k_row_stride

    off1 = h_offs[:, None] * head_dim + d_offs[None, :]
    off2 = off1 + half_d
    mask2d = h_mask[:, None]

    x1 = tl.load(in_base + off1, mask=mask2d, other=0.0)
    x2 = tl.load(in_base + off2, mask=mask2d, other=0.0)

    x1_f = x1.to(tl.float32)
    x2_f = x2.to(tl.float32)
    mean_sq = (tl.sum(x1_f * x1_f, axis=1) + tl.sum(x2_f * x2_f, axis=1)) * (1.0 / head_dim)
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_base + h_offs, rstd, mask=h_mask)

    # Llama/Qwen3 RMSNorm casting mode: cast normalized activations to weight dtype before scaling, then rotate.
    n1 = (x1_f * rstd[:, None]).to(w1.dtype) * w1[None, :]
    n2 = (x2_f * rstd[:, None]).to(w2.dtype) * w2[None, :]

    c_cast = c.to(w1.dtype)
    s_cast = s.to(w1.dtype)
    y1 = n1 * c_cast[None, :] - n2 * s_cast[None, :]
    y2 = n2 * c_cast[None, :] + n1 * s_cast[None, :]

    tl.store(out_base + off1, y1, mask=mask2d)
    tl.store(out_base + off2, y2, mask=mask2d)


@triton.jit
def _qk_norm_rope_bwd_kernel(
    dq_in_ptr,
    dq_in_row_stride,
    dk_in_ptr,
    dk_in_row_stride,
    dq_out_ptr,
    dq_out_row_stride,
    dk_out_ptr,
    dk_out_row_stride,
    q_in_ptr,
    q_in_row_stride,
    k_in_ptr,
    k_in_row_stride,
    wq_ptr,
    wk_ptr,
    rstd_q_ptr,
    rstd_q_row_stride,
    rstd_k_ptr,
    rstd_k_row_stride,
    cos_ptr,
    cos_row_stride,
    sin_ptr,
    sin_row_stride,
    dw_partial_ptr,
    dw_partial_blk_stride,
    dw_partial_cta_stride,
    n_tokens,
    seq_len,
    tokens_per_cta,
    cos_bs: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    n_q_blocks: tl.constexpr,
    head_dim: tl.constexpr,
    half_d: tl.constexpr,
    hpb: tl.constexpr,
    compute_dw: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    d_offs = tl.arange(0, half_d)

    is_q = blk < n_q_blocks
    h_start = tl.where(is_q, blk * hpb, (blk - n_q_blocks) * hpb)
    h_limit = tl.where(is_q, n_qh, n_kh)
    h_offs = h_start + tl.arange(0, hpb)
    h_mask = h_offs < h_limit
    mask2d = h_mask[:, None]
    off1 = h_offs[:, None] * head_dim + d_offs[None, :]
    off2 = off1 + half_d

    if is_q:
        w1 = tl.load(wq_ptr + d_offs)
        w2 = tl.load(wq_ptr + half_d + d_offs)
        x_ptr = q_in_ptr
        x_stride = q_in_row_stride
        dy_ptr = dq_in_ptr
        dy_stride = dq_in_row_stride
        dx_ptr = dq_out_ptr
        dx_stride = dq_out_row_stride
        r_ptr = rstd_q_ptr
        r_stride = rstd_q_row_stride
    else:
        w1 = tl.load(wk_ptr + d_offs)
        w2 = tl.load(wk_ptr + half_d + d_offs)
        x_ptr = k_in_ptr
        x_stride = k_in_row_stride
        dy_ptr = dk_in_ptr
        dy_stride = dk_in_row_stride
        dx_ptr = dk_out_ptr
        dx_stride = dk_out_row_stride
        r_ptr = rstd_k_ptr
        r_stride = rstd_k_row_stride

    w1_f = w1.to(tl.float32)
    w2_f = w2.to(tl.float32)
    dw1 = tl.zeros((half_d,), dtype=tl.float32)
    dw2 = tl.zeros((half_d,), dtype=tl.float32)

    tok_start = pid * tokens_per_cta
    tok_end = tl.minimum(tok_start + tokens_per_cta, n_tokens)
    tok = tok_start
    while tok < tok_end:
        pos_idx = tok % seq_len
        cs_off = tl.where(cos_bs == 1, pos_idx * cos_row_stride, tok * cos_row_stride)
        c = tl.load(cos_ptr + cs_off + d_offs).to(w1.dtype)
        s = tl.load(sin_ptr + cs_off + d_offs).to(w1.dtype)

        dy_base = dy_ptr + tok * dy_stride
        x_base = x_ptr + tok * x_stride
        dx_base = dx_ptr + tok * dx_stride
        r_base = r_ptr + tok * r_stride

        dy1 = tl.load(dy_base + off1, mask=mask2d, other=0.0)
        dy2 = tl.load(dy_base + off2, mask=mask2d, other=0.0)
        x1 = tl.load(x_base + off1, mask=mask2d, other=0.0)
        x2 = tl.load(x_base + off2, mask=mask2d, other=0.0)
        rstd = tl.load(r_base + h_offs, mask=h_mask, other=0.0)

        # Inverse RoPE in input dtype, matching liger_rotary_pos_emb backward, then fp32 RMSNorm backward.
        dn1 = (dy1 * c[None, :] + dy2 * s[None, :]).to(tl.float32)
        dn2 = (dy2 * c[None, :] - dy1 * s[None, :]).to(tl.float32)

        xh1_f = x1.to(tl.float32) * rstd[:, None]
        xh2_f = x2.to(tl.float32) * rstd[:, None]

        if compute_dw:
            xh1_q = xh1_f.to(w1.dtype).to(tl.float32)
            xh2_q = xh2_f.to(w2.dtype).to(tl.float32)
            dw1 += tl.sum(dn1 * xh1_q, axis=0)
            dw2 += tl.sum(dn2 * xh2_q, axis=0)

        m1 = dn1 * w1_f[None, :]
        m2 = dn2 * w2_f[None, :]
        dot = (tl.sum(m1 * xh1_f, axis=1) + tl.sum(m2 * xh2_f, axis=1)) * (1.0 / head_dim)
        dx1 = (rstd[:, None] * (m1 - dot[:, None] * xh1_f)).to(w1.dtype)
        dx2 = (rstd[:, None] * (m2 - dot[:, None] * xh2_f)).to(w2.dtype)

        tl.store(dx_base + off1, dx1, mask=mask2d)
        tl.store(dx_base + off2, dx2, mask=mask2d)
        tok += 1

    if compute_dw:
        out_off = blk.to(tl.int64) * dw_partial_blk_stride + pid * dw_partial_cta_stride
        tl.store(dw_partial_ptr + out_off + d_offs, dw1)
        tl.store(dw_partial_ptr + out_off + half_d + d_offs, dw2)


_sm_count_cache: dict[int, int] = {}


def _device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _sm_count_cache.get(idx)
    if count is None:
        count = torch.cuda.get_device_properties(idx).multi_processor_count
        _sm_count_cache[idx] = count
    return count


def resolve_heads_per_block(head_dim: int) -> int:
    """Heads packed per Triton program in ``qk_norm_rope`` for ``head_dim``."""
    return 8 if head_dim <= 128 else 4


def _heads_per_block(head_dim: int) -> int:
    return resolve_heads_per_block(head_dim)


class _FusedQKNormRoPE(torch.autograd.Function):
    """Fused BSHD QK RMSNorm + RoPE with deterministic persistent backward."""

    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        in_place_bwd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, n_qh, head_dim = q_raw.shape
        n_kh = k_raw.shape[2]
        n_tokens = batch * seq_len
        half_d = head_dim // 2
        hpb = _heads_per_block(head_dim)
        n_q_blocks = triton.cdiv(n_qh, hpb)
        n_k_blocks = triton.cdiv(n_kh, hpb)

        q_in = q_raw if (q_raw.stride(-1) == 1 and q_raw.stride(2) == head_dim) else q_raw.contiguous()
        k_in = k_raw if (k_raw.stride(-1) == 1 and k_raw.stride(2) == head_dim) else k_raw.contiguous()
        if batch > 1 and q_in.stride(0) != seq_len * q_in.stride(1):
            q_in = q_in.contiguous()
        if batch > 1 and k_in.stride(0) != seq_len * k_in.stride(1):
            k_in = k_in.contiguous()
        w_q_c = w_q if w_q.is_contiguous() else w_q.contiguous()
        w_k_c = w_k if w_k.is_contiguous() else w_k.contiguous()
        cos_c = cos if cos.is_contiguous() else cos.contiguous()
        sin_c = sin if sin.is_contiguous() else sin.contiguous()

        q_out = torch.empty((batch, seq_len, n_qh, head_dim), dtype=q_in.dtype, device=q_in.device)
        k_out = torch.empty((batch, seq_len, n_kh, head_dim), dtype=k_in.dtype, device=k_in.device)
        rstd_q = torch.empty((batch, seq_len, n_qh), dtype=torch.float32, device=q_in.device)
        rstd_k = torch.empty((batch, seq_len, n_kh), dtype=torch.float32, device=k_in.device)

        _qk_norm_rope_fwd_kernel[(n_tokens, n_q_blocks + n_k_blocks)](
            q_in,
            q_in.stride(1),
            k_in,
            k_in.stride(1),
            q_out,
            q_out.stride(1),
            k_out,
            k_out.stride(1),
            w_q_c,
            w_k_c,
            rstd_q,
            rstd_q.stride(1),
            rstd_k,
            rstd_k.stride(1),
            cos_c,
            cos_c.stride(-2),
            sin_c,
            sin_c.stride(-2),
            seq_len,
            eps,
            cos_bs=cos_c.shape[0],
            n_qh=n_qh,
            n_kh=n_kh,
            n_q_blocks=n_q_blocks,
            head_dim=head_dim,
            half_d=half_d,
            hpb=hpb,
            num_warps=4,
        )

        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(q_in, k_in, w_q_c, w_k_c, rstd_q, rstd_k, cos_c, sin_c)
            ctx.meta = (batch, seq_len, n_qh, n_kh, head_dim, in_place_bwd)
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        q_in, k_in, w_q, w_k, rstd_q, rstd_k, cos_c, sin_c = ctx.saved_tensors
        batch, seq_len, n_qh, n_kh, head_dim, in_place_bwd = ctx.meta
        n_tokens = batch * seq_len
        half_d = head_dim // 2
        hpb = _heads_per_block(head_dim)
        n_q_blocks = triton.cdiv(n_qh, hpb)
        n_k_blocks = triton.cdiv(n_kh, hpb)
        n_total_blocks = n_q_blocks + n_k_blocks

        dq_in = dq_out if dq_out.is_contiguous() else dq_out.contiguous()
        dk_in = dk_out if dk_out.is_contiguous() else dk_out.contiguous()
        # Overwriting freshly produced attention gradients avoids a second [B, S, H, D] buffer (640 MiB at 32k x 2).
        dq_grad = dq_in if in_place_bwd else torch.empty_like(dq_in)
        dk_grad = dk_in if in_place_bwd else torch.empty_like(dk_in)

        needs_wq, needs_wk = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        compute_dw = needs_wq or needs_wk
        target_tok_ctas = max(1, (8 * _device_sm_count(q_in.device)) // n_total_blocks)
        num_tok_ctas = min(n_tokens, target_tok_ctas)
        tokens_per_cta = triton.cdiv(n_tokens, num_tok_ctas)
        num_tok_ctas = triton.cdiv(n_tokens, tokens_per_cta)

        dw_partial = torch.empty(
            (n_total_blocks, num_tok_ctas, head_dim) if compute_dw else (1, 1, 1),
            dtype=torch.float32,
            device=q_in.device,
        )

        _qk_norm_rope_bwd_kernel[(num_tok_ctas, n_total_blocks)](
            dq_in,
            dq_in.stride(1),
            dk_in,
            dk_in.stride(1),
            dq_grad,
            dq_grad.stride(1),
            dk_grad,
            dk_grad.stride(1),
            q_in,
            q_in.stride(1),
            k_in,
            k_in.stride(1),
            w_q,
            w_k,
            rstd_q,
            rstd_q.stride(1),
            rstd_k,
            rstd_k.stride(1),
            cos_c,
            cos_c.stride(-2),
            sin_c,
            sin_c.stride(-2),
            dw_partial,
            dw_partial.stride(0),
            dw_partial.stride(1),
            n_tokens,
            seq_len,
            tokens_per_cta,
            cos_bs=cos_c.shape[0],
            n_qh=n_qh,
            n_kh=n_kh,
            n_q_blocks=n_q_blocks,
            head_dim=head_dim,
            half_d=half_d,
            hpb=hpb,
            compute_dw=compute_dw,
            num_warps=4,
        )

        if compute_dw:
            dw_blk = dw_partial.sum(dim=1)
            dw_q = (
                (dw_blk[0] if n_q_blocks == 1 else dw_blk[:n_q_blocks].sum(dim=0)).to(w_q.dtype) if needs_wq else None
            )
            dw_k = (
                (dw_blk[n_q_blocks] if n_k_blocks == 1 else dw_blk[n_q_blocks:].sum(dim=0)).to(w_k.dtype)
                if needs_wk
                else None
            )
        else:
            dw_q = dw_k = None
        return dq_grad, dk_grad, dw_q, dw_k, None, None, None, None


_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)


def supports_fused_qk_norm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    w_q: torch.Tensor | None,
    w_k: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """Power-of-two head_dim in [32, 256], CUDA bf16/fp16 plain tensors, and standard [1|B, S, D] cos/sin."""
    if w_q is None or w_k is None or not q_raw.is_cuda:
        return False
    if not all(type(t) in _PLAIN_TENSOR_TYPES for t in (q_raw, k_raw, w_q, w_k, cos, sin)):
        return False
    if q_raw.dim() != 4 or k_raw.dim() != 4 or q_raw.shape[:2] != k_raw.shape[:2]:
        return False
    if q_raw.dtype not in (torch.bfloat16, torch.float16) or q_raw.dtype != k_raw.dtype:
        return False
    if w_q.dtype != q_raw.dtype or w_k.dtype != k_raw.dtype:
        return False
    head_dim = q_raw.shape[-1]
    if k_raw.shape[-1] != head_dim or w_q.shape != (head_dim,) or w_k.shape != (head_dim,):
        return False
    if head_dim < 32 or head_dim > 256 or (head_dim & (head_dim - 1)) != 0:
        return False
    return (
        cos.dim() == 3
        and sin.shape == cos.shape
        and cos.shape[0] in (1, q_raw.shape[0])
        and cos.shape[1] == q_raw.shape[1]
        and cos.shape[2] == head_dim
    )


def fused_qk_norm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    *,
    in_place_bwd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RMSNorm to Q/K head dims and RoPE in one BSHD-native pass; returns ``(q_rope, k_rope)``."""
    return _FusedQKNormRoPE.apply(q_raw, k_raw, w_q, w_k, cos, sin, eps, in_place_bwd)


def get_qk_norm_rope_triton_kernels() -> dict[str, object]:
    """Return the Triton JIT kernels owned by ``qk_norm_rope`` for offline precompilation."""
    return {
        "qk_norm_rope_fwd": _qk_norm_rope_fwd_kernel,
        "qk_norm_rope_bwd": _qk_norm_rope_bwd_kernel,
    }
