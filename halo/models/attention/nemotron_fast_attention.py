"""Fast direct attention path for Nemotron-H's full-attention layers: Hopper FA3/cuDNN backend selection,
RecomputeScope forward replay, and rank-uniform attention-block single-pass, gated on HALO_NEMOTRON_FAST_ATTENTION."""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling

from halo.env import env_str, parse_flag
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel, is_flash_attn_implementation
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

NEMOTRON_FAST_ATTENTION_ENV = "HALO_NEMOTRON_FAST_ATTENTION"

_MONOTONIC_POSITIONS_ATTR = "_halo_monotonic_positions"
_REPLAY_SLOT = "nemotron_fast_attention"
_FA3_BACKENDS = frozenset(
    {
        "fa3_dense",
        "fa3_dense_pack",
        "fa3_dense_nopack",
        "fa3_dense_split",
        "fa3_dense_pack_split",
        "fa3_varlen",
        "fa3_varlen_pack",
        "fa3_varlen_nopack",
        "fa3_pack_cudnn_bwd",
        "fa3_cudnn_bwd",
        "cudnn_fa3_bwd",
    }
)
_VALID_BACKENDS = frozenset({"auto", "cudnn", "flash_sdpa", "stock", *_FA3_BACKENDS})
_VALID_RECOMPUTES = frozenset({"auto", "single_pass", "replay", "gc"})
# Static rank-uniform thresholds (GiB) for single-pass attention blocks under reentrant GC:
# 6 full-attention layers at 49,152 tokens take ~6.3 GiB (trivial on >=70 GiB Hopper/Blackwell GPUs),
# and 1-2 layers on a 24 GiB card take <=2.1 GiB. Smaller devices fall back to (out, lse) replay (~1.5-2.3 GiB).
_SINGLE_PASS_LARGE_GPU_GIB = 70.0
_SINGLE_PASS_SMALL_GPU_GIB = 20.0
_SINGLE_PASS_SMALL_GPU_MAX_ATTN_LAYERS = 2

_policy_warned: set[str] = set()
_cu_seqlens_cache: dict[tuple[torch.device, int, int], torch.Tensor] = {}
_dummy_philox_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_fa3_module_cache: list = []
_varlen_kernel_cache: dict[str, object | None] = {}
_patched_flag = False


@dataclass(frozen=True)
class NemotronFastAttentionPolicy:
    """Resolved mode of ``HALO_NEMOTRON_FAST_ATTENTION``."""

    enabled: bool = False
    backend: str = "auto"
    recompute: str = "auto"


def resolve_nemotron_fast_attention_policy() -> NemotronFastAttentionPolicy:
    """Read ``HALO_NEMOTRON_FAST_ATTENTION`` once through ``halo.env``: off by default, ``1``/``auto`` for optimal
    direct dispatch + recompute elimination, or ``<backend>[+<recompute>]`` for explicit selection."""
    raw = env_str(NEMOTRON_FAST_ATTENTION_ENV, "0")
    if raw is None or not raw.strip():
        return NemotronFastAttentionPolicy()
    text = raw.strip().lower()
    flag = parse_flag(text)
    if flag is False:
        return NemotronFastAttentionPolicy()
    if flag is True or text == "auto":
        return NemotronFastAttentionPolicy(enabled=True, backend="auto", recompute="auto")

    parts = [part.strip() for part in text.split("+") if part.strip()]
    backend, recompute = "auto", "auto"
    for part in parts:
        if part in _VALID_BACKENDS and backend == "auto" and part != "auto":
            backend = part
        elif part in _VALID_RECOMPUTES and recompute == "auto" and part != "auto":
            recompute = part
        elif part == "auto":
            continue
        else:
            if raw not in _policy_warned:
                _policy_warned.add(raw)
                logger.warning(
                    f"Ignoring invalid {NEMOTRON_FAST_ATTENTION_ENV}={raw!r} "
                    f"(expected 0/1/auto or <backend>[+<recompute>]); keeping fast attention off."
                )
            return NemotronFastAttentionPolicy()
    return NemotronFastAttentionPolicy(enabled=True, backend=backend, recompute=recompute)


def _fa3_module():
    if not _fa3_module_cache:
        try:
            import flash_attn_interface as fai  # noqa: PLC0415 - optional Hopper-only dependency
        except ImportError:
            _fa3_module_cache.append(None)
        else:
            _fa3_module_cache.append(fai)
    return _fa3_module_cache[0]


def _cached_varlen_kernel(impl: str):
    if impl not in _varlen_kernel_cache:
        try:
            _varlen_kernel_cache[impl] = flash_kernel(impl, varlen=True)
        except Exception:
            _varlen_kernel_cache[impl] = None
    return _varlen_kernel_cache[impl]


def _has_aten_varlen_flash() -> bool:
    return hasattr(torch.ops.aten, "_flash_attention_forward") and hasattr(torch.ops.aten, "_flash_attention_backward")


def resolve_fast_varlen_attention_backend(requested: str = "auto") -> str:
    """Resolve the varlen causal FlashAttention backend for packed/unpadded sequences:
    direct FA3 on Hopper, FA4 on Blackwell, PyTorch ATen FlashAttention on SM80+, external FA2 fallback,
    or ``"none"`` when unavailable."""
    if requested == "stock":
        return "none"
    if is_hopper_gpu() and _fa3_module() is not None:
        return "fa3_varlen"
    if is_blackwell_gpu() and _cached_varlen_kernel("flash_attention_4") is not None:
        return "fa4_varlen"
    if _has_aten_varlen_flash() and not (
        flash_attention_deterministic() and not torch.are_deterministic_algorithms_enabled()
    ):
        return "aten_varlen"
    if _cached_varlen_kernel("flash_attention_2") is not None:
        return "fa2_varlen"
    return "none"


def resolve_fast_attention_backend(requested: str) -> str:
    """Resolve ``"auto"`` to the architecture's direct kernel, or verify an explicit FA3 request is importable."""
    if requested == "auto":
        if is_hopper_gpu() and _fa3_module() is not None:
            return "fa3_dense"
        if is_blackwell_gpu():
            return "stock"
        return "flash_sdpa"
    if requested in _FA3_BACKENDS and (not is_hopper_gpu() or _fa3_module() is None):
        return "flash_sdpa"
    return requested


def _should_use_single_pass(recompute: str, num_attn_layers: int, device: torch.device) -> bool:
    """Static, rank-uniform decision so FSDP2 never diverges across ranks."""
    if recompute == "single_pass":
        return True
    if recompute in ("replay", "gc") or device.type != "cuda":
        return False
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    return total_gib >= _SINGLE_PASS_LARGE_GPU_GIB or (
        num_attn_layers <= _SINGLE_PASS_SMALL_GPU_MAX_ATTN_LAYERS and total_gib >= _SINGLE_PASS_SMALL_GPU_GIB
    )


def disable_attention_checkpointing_for_single_pass(
    layers, device: torch.device, policy: NemotronFastAttentionPolicy
) -> list:
    """Disable gradient checkpointing on full-attention layers for this forward when ``policy`` admits rank-uniform
    single-pass; returns the toggled layers so the caller restores them in ``finally``."""
    toggled = []
    if policy.recompute not in ("auto", "single_pass"):
        return toggled
    attn_layers = [layer for layer in layers if getattr(layer, "block_type", None) == "full_attention"]
    if attn_layers and _should_use_single_pass(policy.recompute, len(attn_layers), device):
        for layer in attn_layers:
            if getattr(layer, "gradient_checkpointing", False):
                layer.gradient_checkpointing = False
                toggled.append(layer)
    return toggled


def _cached_uniform_cu_seqlens(device: torch.device, batch: int, seq: int) -> torch.Tensor:
    key = (device, batch, seq)
    cu = _cu_seqlens_cache.get(key)
    if cu is None:
        cu = torch.arange(0, (batch + 1) * seq, seq, dtype=torch.int32, device=device)
        _cu_seqlens_cache[key] = cu
    return cu


def _cudnn_empty_state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    state = _dummy_philox_cache.get(device)
    if state is None:
        empty = torch.empty(0, dtype=torch.int32, device=device)
        seed = torch.zeros((), dtype=torch.int64, device=device)
        offset = torch.zeros((), dtype=torch.int64, device=device)
        state = (empty, seed, offset)
        _dummy_philox_cache[device] = state
    return state


def _fa3_options(backend: str) -> tuple[bool, bool | None, int]:
    """``(varlen, pack_gqa, num_splits)`` for an FA3 backend name."""
    varlen = backend.startswith("fa3_varlen")
    if "nopack" in backend:
        pack_gqa: bool | None = False
    elif "pack" in backend:
        pack_gqa = True
    else:
        pack_gqa = None
    num_splits = 0 if "split" in backend else 1
    return varlen, pack_gqa, num_splits


def _run_forward_kernel(
    backend: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, *, needs_lse: bool
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor | None, ...], tuple]:
    """Run causal bf16/fp16 attention forward on BSHD ``q, k, v`` and return
    ``(out_bshd, lse, extra_tensors, extra_scalars)``."""
    batch, seq, heads_q, dim = q.shape
    if backend == "flash_sdpa":
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out_t, lse, cu_q, cu_k, max_q, max_k, rng_state, unused, _ = (
            torch.ops.aten._scaled_dot_product_flash_attention(qt, kt, vt, 0.0, True, False, scale=scale)
        )
        return out_t.transpose(1, 2), lse, (cu_q, cu_k, rng_state, unused), (int(max_q), int(max_k))

    if backend in ("cudnn", "cudnn_fa3_bwd"):
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out_t, lse, cu_q, cu_k, max_q, max_k, philox_seed, philox_offset, _ = (
            torch.ops.aten._scaled_dot_product_cudnn_attention(
                qt, kt, vt, None, needs_lse, 0.0, True, False, scale=scale
            )
        )
        return out_t.transpose(1, 2), lse, (cu_q, cu_k, philox_seed, philox_offset), (int(max_q), int(max_k))

    # FA3 dense, varlen, or hybrid FA3-fwd + cuDNN-bwd.
    fai = _fa3_module()
    varlen, pack_gqa, num_splits = _fa3_options(backend)
    if varlen:
        cu = _cached_uniform_cu_seqlens(q.device, batch, seq)
        qf = q.reshape(batch * seq, heads_q, dim)
        kf = k.reshape(batch * seq, k.shape[2], dim)
        vf = v.reshape(batch * seq, v.shape[2], dim)
        out_f, lse, *_ = fai._flash_attn_forward(
            qf,
            kf,
            vf,
            None,
            None,
            None,
            None,
            cu,
            cu,
            None,
            None,
            None,
            seq,
            seq,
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
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            sm_margin=0,
        )
        return out_f.view(batch, seq, heads_q, dim), lse, (cu,), (seq,)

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
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=0,
    )
    return out, lse, (), ()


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

    if backend in ("cudnn", "fa3_pack_cudnn_bwd", "fa3_cudnn_bwd"):
        if backend == "cudnn":
            cu_q, cu_k, philox_seed, philox_offset = extra_tensors
            max_q, max_k = extra_scalars
            lse_4d = lse
        else:
            empty, philox_seed, philox_offset = _cudnn_empty_state(q.device)
            cu_q, cu_k = empty, empty
            max_q = max_k = q.shape[1]
            lse_4d = lse.unsqueeze(-1).contiguous() if lse.ndim == 3 else lse
        dq_t, dk_t, dv_t = torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
            dout.transpose(1, 2),
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            out.transpose(1, 2),
            lse_4d,
            philox_seed,
            philox_offset,
            None,
            cu_q,
            cu_k,
            max_q,
            max_k,
            0.0,
            True,
            scale=scale,
        )
        return dq_t.transpose(1, 2), dk_t.transpose(1, 2), dv_t.transpose(1, 2)

    fai = _fa3_module()
    batch, seq, heads_q, dim = q.shape
    if backend.startswith("fa3_varlen"):
        (cu,) = extra_tensors
        (seq_len,) = extra_scalars
        qf = q.reshape(batch * seq, heads_q, dim)
        kf = k.reshape(batch * seq, k.shape[2], dim)
        vf = v.reshape(batch * seq, v.shape[2], dim)
        out_f = out.reshape(batch * seq, heads_q, dim)
        dout_f = dout.reshape(batch * seq, heads_q, dim)
        dq, dk, dv = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)
        fai._flash_attn_backward(
            dout_f,
            qf,
            kf,
            vf,
            out_f,
            lse,
            cu,
            cu,
            None,
            None,
            seq_len,
            seq_len,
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
        return (
            dq.view(batch, seq, heads_q, dim),
            dk.view(batch, seq, k.shape[2], dim),
            dv.view(batch, seq, v.shape[2], dim),
        )

    lse_3d = lse.squeeze(-1).contiguous() if lse.ndim == 4 else lse
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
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


def _run_fa3_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float,
    pack_gqa: bool | None,
    num_splits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    fai = _fa3_module()
    out, lse, *_ = fai._flash_attn_forward(
        q,
        k,
        v,
        None,
        None,
        None,
        None,
        cu_seqlens,
        cu_seqlens,
        None,
        None,
        None,
        max_seqlen,
        max_seqlen,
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
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=0,
    )
    return out, lse


def _run_fa3_varlen_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dout.stride(-1) != 1:
        dout = dout.contiguous()
    fai = _fa3_module()
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    fai._flash_attn_backward(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens,
        cu_seqlens,
        None,
        None,
        max_seqlen,
        max_seqlen,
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


class _DirectVarlenFA3Attention(torch.autograd.Function):
    """Single-pass direct FA3 varlen causal attention on packed ``[N, H, D]`` tensors."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        scale: float,
        deterministic: bool,
        pack_gqa: bool | None,
        num_splits: int,
    ):
        out, lse = _run_fa3_varlen_forward(q, k, v, cu_seqlens, max_seqlen, scale, pack_gqa, num_splits)
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q, k, v, out, lse, cu_seqlens)
            ctx.max_seqlen = max_seqlen
            ctx.scale = scale
            ctx.deterministic = deterministic
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse, cu_seqlens = ctx.saved_tensors
        dq, dk, dv = _run_fa3_varlen_backward(
            dout, q, k, v, out, lse, cu_seqlens, ctx.max_seqlen, ctx.scale, ctx.deterministic
        )
        return dq, dk, dv, None, None, None, None, None, None


class _ReplayVarlenFA3Attention(torch.autograd.Function):
    """Recompute-pass FA3 varlen attention reusing pass-1 ``(out, lse)``."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        scale: float,
        deterministic: bool,
    ):
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens)
        ctx.max_seqlen = max_seqlen
        ctx.scale = scale
        ctx.deterministic = deterministic
        return out.view_as(out)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse, cu_seqlens = ctx.saved_tensors
        dq, dk, dv = _run_fa3_varlen_backward(
            dout, q, k, v, out, lse, cu_seqlens, ctx.max_seqlen, ctx.scale, ctx.deterministic
        )
        return dq, dk, dv, None, None, None, None, None, None


def _run_aten_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out, lse, rng_state, unused, *_ = torch.ops.aten._flash_attention_forward(
        q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, 0.0, True, False, scale=scale
    )
    return out, lse, rng_state, unused


def _run_aten_varlen_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    rng_state: torch.Tensor,
    unused: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dout.stride(-1) != 1:
        dout = dout.contiguous()
    dq, dk, dv = torch.ops.aten._flash_attention_backward(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        0.0,
        True,
        rng_state,
        unused,
        scale=scale,
    )
    return dq, dk, dv


class _DirectVarlenATenAttention(torch.autograd.Function):
    """Single-pass PyTorch ATen FlashAttention varlen causal attention on packed ``[N, H, D]`` tensors."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        scale: float,
    ):
        out, lse, rng_state, unused = _run_aten_varlen_forward(q, k, v, cu_seqlens, max_seqlen, scale)
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, rng_state, unused)
            ctx.max_seqlen = max_seqlen
            ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse, cu_seqlens, rng_state, unused = ctx.saved_tensors
        dq, dk, dv = _run_aten_varlen_backward(
            dout, q, k, v, out, lse, cu_seqlens, ctx.max_seqlen, rng_state, unused, ctx.scale
        )
        return dq, dk, dv, None, None, None


class _ReplayVarlenATenAttention(torch.autograd.Function):
    """Recompute-pass PyTorch ATen varlen FlashAttention reusing pass-1 ``(out, lse, rng_state, unused)``."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rng_state: torch.Tensor,
        unused: torch.Tensor,
        max_seqlen: int,
        scale: float,
    ):
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, rng_state, unused)
        ctx.max_seqlen = max_seqlen
        ctx.scale = scale
        return out.view_as(out)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse, cu_seqlens, rng_state, unused = ctx.saved_tensors
        dq, dk, dv = _run_aten_varlen_backward(
            dout, q, k, v, out, lse, cu_seqlens, ctx.max_seqlen, rng_state, unused, ctx.scale
        )
        return dq, dk, dv, None, None, None, None, None, None, None


def run_fast_varlen_causal_attention(
    owner: torch.nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    *,
    backend: str,
    requested: str = "auto",
    scaling: float,
    deterministic: bool,
    use_replay: bool,
) -> torch.Tensor:
    """Execute varlen causal attention on packed ``[N, H, D]`` tensors with ``cu_seqlens``."""
    if backend == "fa3_varlen":
        _, pack_gqa, num_splits = _fa3_options(requested)
        scope = active_recompute_scope() if use_replay else None
        if scope is not None and scope.grad_enabled:
            slot = scope.slot(owner, _REPLAY_SLOT)
            if not scope.is_recompute and not torch.is_grad_enabled():
                out, lse = _run_fa3_varlen_forward(q, k, v, cu_seqlens, max_seqlen, scaling, pack_gqa, num_splits)
                slot["saved"] = (out, lse)
                return out
            if "saved" in slot:
                out, lse = slot.pop("saved")
                return _ReplayVarlenFA3Attention.apply(
                    q, k, v, out, lse, cu_seqlens, max_seqlen, scaling, deterministic
                )
        return _DirectVarlenFA3Attention.apply(
            q, k, v, cu_seqlens, max_seqlen, scaling, deterministic, pack_gqa, num_splits
        )

    if backend == "aten_varlen":
        scope = active_recompute_scope() if use_replay else None
        if scope is not None and scope.grad_enabled:
            slot = scope.slot(owner, _REPLAY_SLOT)
            if not scope.is_recompute and not torch.is_grad_enabled():
                out, lse, rng_state, unused = _run_aten_varlen_forward(q, k, v, cu_seqlens, max_seqlen, scaling)
                slot["saved"] = (out, lse, rng_state, unused)
                return out
            if "saved" in slot:
                out, lse, rng_state, unused = slot.pop("saved")
                return _ReplayVarlenATenAttention.apply(
                    q, k, v, out, lse, cu_seqlens, rng_state, unused, max_seqlen, scaling
                )
        return _DirectVarlenATenAttention.apply(q, k, v, cu_seqlens, max_seqlen, scaling)

    if backend == "fa4_varlen":
        fn = _cached_varlen_kernel("flash_attention_4")
        res = fn(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=scaling,
            causal=True,
            deterministic=deterministic,
        )
        return res[0] if isinstance(res, tuple) else res

    fn = _cached_varlen_kernel("flash_attention_2")
    res = fn(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        dropout_p=0.0,
        softmax_scale=scaling,
        causal=True,
        deterministic=deterministic,
    )
    return res[0] if isinstance(res, tuple) else res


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
    scope = active_recompute_scope() if use_replay else None
    if scope is not None and scope.grad_enabled:
        slot = scope.slot(owner, _REPLAY_SLOT)
        if not scope.is_recompute and not torch.is_grad_enabled():
            out, lse, extra_tensors, extra_scalars = _run_forward_kernel(backend, q, k, v, scaling, needs_lse=True)
            slot["saved"] = (out, lse, extra_tensors, extra_scalars)
            return out
        if "saved" in slot:
            out, lse, extra_tensors, extra_scalars = slot.pop("saved")
            return _ReplayCausalAttention.apply(
                q, k, v, out, lse, backend, scaling, deterministic, extra_scalars, *extra_tensors
            )
    return _DirectCausalAttention.apply(q, k, v, backend, scaling, deterministic)


def _is_single_document_unpadded(batch: int, attention_mask: torch.Tensor | None, kwargs: dict) -> bool:
    """True when the batch is guaranteed to hold one unpadded causal document per row, with zero device sync."""
    if attention_mask is not None:
        return False
    if kwargs.get("seq_idx") is not None:
        return False
    cu_q = kwargs.get("cu_seq_lens_q")
    if cu_q is not None:
        return torch.is_tensor(cu_q) and cu_q.numel() == 2
    if batch > 1:
        return True
    position_ids = kwargs.get("position_ids")
    if position_ids is None:
        return True
    return bool(getattr(position_ids, _MONOTONIC_POSITIONS_ATTR, False))


def _can_use_fast_attention(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache,
    kwargs: dict,
    backend: str,
) -> bool:
    if backend == "stock":
        return False
    effective_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else hidden_states.dtype
    if not hidden_states.is_cuda or effective_dtype not in (torch.bfloat16, torch.float16):
        return False
    if cache is not None or kwargs.get("past_key_values") is not None or kwargs.get("output_attentions", False):
        return False
    if not getattr(module, "is_causal", True):
        return False
    if module.training and getattr(module, "attention_dropout", 0.0) > 0.0:
        return False
    if getattr(module.config, "_attn_implementation", None) == "eager":
        return False
    if (
        flash_attention_deterministic()
        and backend not in _FA3_BACKENDS
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return False
    return _is_single_document_unpadded(hidden_states.shape[0], attention_mask, kwargs)


def _patch_nemotron_attention_forward(policy: NemotronFastAttentionPolicy) -> None:
    attn_cls = nemotron_modeling.NemotronHAttention
    original_forward = attn_cls.forward
    verify_upstream_parameters(
        original_forward,
        ("self", "hidden_states", "attention_mask", "cache", "kwargs"),
        "apply_nemotron_fast_attention",
    )
    resolved_backend = resolve_fast_attention_backend(policy.backend)
    use_replay = policy.recompute != "gc"

    @functools.wraps(original_forward)
    def fast_forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        if not _can_use_fast_attention(self, hidden_states, attention_mask, cache, kwargs, resolved_backend):
            return original_forward(self, hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)

        batch, seq, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(batch, seq, -1, self.head_dim)
        k = self.k_proj(hidden_states).view(batch, seq, -1, self.head_dim)
        v = self.v_proj(hidden_states).view(batch, seq, -1, self.head_dim)
        deterministic = flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled()
        out = run_fast_causal_attention(
            self,
            q,
            k,
            v,
            backend=resolved_backend,
            scaling=self.scaling,
            deterministic=deterministic,
            use_replay=use_replay,
        )
        return self.o_proj(out.reshape(batch, seq, -1)), None

    patch_layer_forward(attn_cls, fast_forward)


def _patch_nemotron_model_forward(policy: NemotronFastAttentionPolicy) -> None:
    model_cls = nemotron_modeling.NemotronHModel
    original_forward = model_cls.forward
    verify_upstream_parameters(
        original_forward,
        ("self", "input_ids", "inputs_embeds", "position_ids", "cache", "use_cache", "attention_mask", "kwargs"),
        "apply_nemotron_fast_attention",
    )

    @functools.wraps(original_forward)
    def fast_model_forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None,
        cache=None,
        use_cache=None,
        attention_mask=None,
        **kwargs,
    ):
        has_cache = cache is not None or kwargs.get("past_key_values") is not None
        # Tag auto-generated monotonic positions so NemotronHAttention knows with zero GPU sync that B=1 is unpacked.
        if position_ids is None and not has_cache:
            ref = inputs_embeds if inputs_embeds is not None else input_ids
            if ref is not None and ref.ndim >= 2:
                position_ids = torch.arange(ref.shape[1], device=ref.device).unsqueeze(0)
                setattr(position_ids, _MONOTONIC_POSITIONS_ATTR, True)

        # Deduplicate create_causal_mask + create_recurrent_attention_mask .all() syncs on unpadded flash batches.
        if (
            not has_cache
            and attention_mask is not None
            and not isinstance(attention_mask, dict)
            and attention_mask.ndim == 2
            and is_flash_attn_implementation(getattr(self.config, "_attn_implementation", None))
        ):
            ref = inputs_embeds if inputs_embeds is not None else input_ids
            if ref is not None and attention_mask.shape[1] == ref.shape[1] and bool(attention_mask.all()):
                attention_mask = {"full_attention": None, "linear_attention": None}

        # Rank-uniform single-pass for the full-attention blocks under reentrant GC.
        toggled = []
        if self.training and torch.is_grad_enabled():
            ref = inputs_embeds if inputs_embeds is not None else input_ids
            if ref is not None:
                toggled = disable_attention_checkpointing_for_single_pass(self.layers, ref.device, policy)
        try:
            return original_forward(
                self,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                attention_mask=attention_mask,
                **kwargs,
            )
        finally:
            for layer in toggled:
                layer.gradient_checkpointing = True

    patch_layer_forward(model_cls, fast_model_forward)


def apply_nemotron_fast_attention_patches() -> bool:
    """Install the opt-in Nemotron-H fast attention patches when ``HALO_NEMOTRON_FAST_ATTENTION`` is enabled.
    Returns whether the patches are active; idempotent."""
    global _patched_flag
    if _patched_flag:
        return True
    policy = resolve_nemotron_fast_attention_policy()
    if not policy.enabled:
        return False
    _patch_nemotron_attention_forward(policy)
    _patch_nemotron_model_forward(policy)
    _patched_flag = True
    if is_global_main_process():
        logger.info(
            f"Patched Nemotron-H fast attention (backend={policy.backend} -> "
            f"{resolve_fast_attention_backend(policy.backend)}, recompute={policy.recompute})"
        )
    return True
