"""Direct causal attention for Nemotron-H's full-attention layers: Hopper FA3 dense (with ``pack_gqa``),
Flash-SDPA fallback, and RecomputeScope forward replay."""

from __future__ import annotations

import torch

from halo.env import nemotron_fast_path_enabled
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.models.gradient_checkpointing import active_recompute_scope

_REPLAY_SLOT = "nemotron_fast_attention"

_fa3_module_cache: list = []


def _fa3_module():
    if not _fa3_module_cache:
        try:
            import flash_attn_interface as fai  # noqa: PLC0415 - optional Hopper-only dependency
        except ImportError:
            _fa3_module_cache.append(None)
        else:
            _fa3_module_cache.append(fai)
    return _fa3_module_cache[0]


def resolve_fast_attention_backend(requested: str = "auto") -> str:
    """Resolve ``"auto"`` to ``"fa3_dense"`` on Hopper (when FA3 imports), ``"stock"`` on Blackwell, else
    ``"flash_sdpa"``."""
    if requested == "auto":
        if is_hopper_gpu() and _fa3_module() is not None:
            return "fa3_dense"
        if is_blackwell_gpu():
            return "stock"
        return "flash_sdpa"
    if requested in ("fa3_dense", "fa3_dense_pack") and (not is_hopper_gpu() or _fa3_module() is None):
        return "flash_sdpa"
    return requested


def _run_forward_kernel(
    backend: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, *, needs_lse: bool = True
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor | None, ...], tuple]:
    """Run causal bf16/fp16 attention forward on BSHD ``q, k, v`` and return
    ``(out_bshd, lse, extra_tensors, extra_scalars)``."""
    del needs_lse
    if backend == "flash_sdpa":
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out_t, lse, cu_q, cu_k, max_q, max_k, rng_state, unused, _ = (
            torch.ops.aten._scaled_dot_product_flash_attention(qt, kt, vt, 0.0, True, False, scale=scale)
        )
        return out_t.transpose(1, 2), lse, (cu_q, cu_k, rng_state, unused), (int(max_q), int(max_k))

    fai = _fa3_module()
    heads_q = q.shape[2]
    pack_gqa: bool | None = (
        True
        if (
            backend == "fa3_dense_pack"
            or (nemotron_fast_path_enabled() and k.shape[2] > 0 and heads_q // k.shape[2] >= 4)
        )
        else None
    )
    out, lse, *_ = fai._flash_attn_forward(
        q,
        k,
        v,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        scale,
        causal=True,
        window_size_left=-1,
        window_size_right=-1,
        attention_chunk=0,
        softcap=0.0,
        num_splits=1,
        pack_gqa=pack_gqa,
        sm_margin=0,
    )
    return out, lse, (), ()


def _alloc_fa3_dense_grads(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate packed ``(dq, dk, dv)`` slices from one ``dqkv`` buffer when ``(q, k, v)`` are packed QKV views."""
    batch, seq, heads_q, dim = q.shape
    heads_kv = k.shape[2]
    nq, nk = heads_q * dim, heads_kv * dim
    qkv_dim = nq + 2 * nk
    elem = q.element_size()
    if (
        q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
        and q.stride(-2) == dim
        and k.stride(-2) == dim
        and v.stride(-2) == dim
        and q.stride(1) == qkv_dim
        and k.stride(1) == qkv_dim
        and v.stride(1) == qkv_dim
        and q.stride(0) == seq * qkv_dim
        and k.stride(0) == seq * qkv_dim
        and v.stride(0) == seq * qkv_dim
        and k.data_ptr() == q.data_ptr() + nq * elem
        and v.data_ptr() == k.data_ptr() + nk * elem
    ):
        dqkv = torch.empty((batch, seq, qkv_dim), device=q.device, dtype=q.dtype)
        return (
            dqkv[..., :nq].view(batch, seq, heads_q, dim),
            dqkv[..., nq : nq + nk].view(batch, seq, heads_kv, dim),
            dqkv[..., nq + nk :].view(batch, seq, heads_kv, dim),
        )
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        return (
            torch.empty(q.shape, device=q.device, dtype=q.dtype),
            torch.empty(k.shape, device=k.device, dtype=k.dtype),
            torch.empty(v.shape, device=v.device, dtype=v.dtype),
        )
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _run_backward_kernel(
    backend: str,
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    extra_tensors: tuple[torch.Tensor | None, ...],
    extra_scalars: tuple,
    scale: float,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run causal bf16/fp16 attention backward on BSHD tensors and return ``(dq, dk, dv)``."""
    if dout.stride(-1) != 1:
        dout = dout.contiguous()

    if backend == "flash_sdpa":
        cu_q, cu_k, rng_state, unused = extra_tensors
        max_q, max_k = extra_scalars
        dq_t, dk_t, dv_t = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            dout.transpose(1, 2),
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            out.transpose(1, 2),
            lse,
            cu_q,
            cu_k,
            max_q,
            max_k,
            0.0,
            True,
            rng_state,
            unused,
            scale=scale,
        )
        return dq_t.transpose(1, 2), dk_t.transpose(1, 2), dv_t.transpose(1, 2)

    fai = _fa3_module()
    lse_3d = lse.squeeze(-1).contiguous() if lse.ndim == 4 else lse
    dq, dk, dv = _alloc_fa3_dense_grads(q, k, v)
    fai._flash_attn_backward(
        dout,
        q,
        k,
        v,
        out,
        lse_3d,
        None,
        None,
        None,
        None,
        None,
        None,
        dq,
        dk,
        dv,
        scale,
        True,
        -1,
        -1,
        0.0,
        deterministic,
        0,
    )
    return dq, dk, dv


class _DirectCausalAttention(torch.autograd.Function):
    """Single-pass direct causal attention with explicit backend selection."""

    @staticmethod
    def forward(ctx, q, k, v, backend: str, scale: float, deterministic: bool):
        needs_lse = any(ctx.needs_input_grad[:3])
        out, lse, extra_tensors, extra_scalars = _run_forward_kernel(backend, q, k, v, scale, needs_lse=needs_lse)
        if needs_lse:
            ctx.save_for_backward(q, k, v, out, lse, *extra_tensors)
            ctx.extra_scalars = extra_scalars
            ctx.backend = backend
            ctx.scale = scale
            ctx.deterministic = deterministic
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, *extra_tensors = ctx.saved_tensors
        dq, dk, dv = _run_backward_kernel(
            ctx.backend,
            dout,
            q,
            k,
            v,
            out,
            lse,
            tuple(extra_tensors),
            ctx.extra_scalars,
            ctx.scale,
            ctx.deterministic,
        )
        return dq, dk, dv, None, None, None


class _ReplayCausalAttention(torch.autograd.Function):
    """Recompute-pass attention: zero-compute forward reusing pass-1 ``(out, lse)``, direct backward."""

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        out,
        lse,
        backend: str,
        scale: float,
        deterministic: bool,
        extra_scalars: tuple,
        *extra_tensors,
    ):
        ctx.save_for_backward(q, k, v, out, lse, *extra_tensors)
        ctx.extra_scalars = extra_scalars
        ctx.backend = backend
        ctx.scale = scale
        ctx.deterministic = deterministic
        return out.view_as(out)

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, *extra_tensors = ctx.saved_tensors
        dq, dk, dv = _run_backward_kernel(
            ctx.backend,
            dout,
            q,
            k,
            v,
            out,
            lse,
            tuple(extra_tensors),
            ctx.extra_scalars,
            ctx.scale,
            ctx.deterministic,
        )
        return (dq, dk, dv, None, None, None, None, None, None, *([None] * len(extra_tensors)))


def run_fast_causal_attention(
    owner: torch.nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    backend: str,
    scaling: float,
    deterministic: bool,
    use_replay: bool,
) -> torch.Tensor:
    """Execute direct causal attention with optional ``RecomputeScope`` ``(out, lse)`` replay."""
    scope = active_recompute_scope()
    if scope is not None and scope.grad_enabled:
        slot = scope.slot(owner, _REPLAY_SLOT)
        if not scope.is_recompute and not torch.is_grad_enabled():
            if use_replay:
                out, lse, extra_tensors, extra_scalars = _run_forward_kernel(backend, q, k, v, scaling, needs_lse=True)
                slot["saved"] = (out, lse, extra_tensors, extra_scalars)
                return out
        elif "saved" in slot:
            out, lse, extra_tensors, extra_scalars = slot.pop("saved")
            return _ReplayCausalAttention.apply(
                q, k, v, out, lse, backend, scaling, deterministic, extra_scalars, *extra_tensors
            )
    return _DirectCausalAttention.apply(q, k, v, backend, scaling, deterministic)
