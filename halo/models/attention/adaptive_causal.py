"""Adaptive causal attention and fused QK-norm/RoPE fast path for Qwen3.
Selects per-shape unmasked causal kernels across Hopper/Blackwell/Ampere-Ada, skips GPU mask syncs on
collator-verified unpadded batches, and caches default RoPE cos/sin tensors."""

from __future__ import annotations

import functools
import importlib
import logging
from collections.abc import Callable
from typing import Any

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3 import modeling_qwen3

from halo.env import env_flag
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env
from halo.kernels.qk_norm_rope import fused_qk_norm_rope, supports_fused_qk_norm_rope
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

ADAPTIVE_CAUSAL_ATTENTION_ENV = "HALO_ADAPTIVE_CAUSAL_ATTENTION"
HALO_ALL_ATTENDED_KEY = "halo_all_attended"

_SUPPORTED_ATTN_IMPLS = frozenset({"sdpa", "flash_attention_2", "flash_attention_3", "flash_attention_4"})
_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)
_MAX_DIRECT_HEAD_DIM = 256
_MAX_CACHE_ENTRIES = 16
_PROBE_WARMUP = 2
_PROBE_ITERS = 5

_KernelRunner = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float, bool], torch.Tensor]

_selected_backends: dict[tuple, tuple[str, _KernelRunner] | None] = {}
_logged_picks: set[tuple] = set()
_position_id_cache: dict[tuple[int, int], torch.Tensor] = {}
_imported_kernels: dict[str, Callable | None] = {}


def adaptive_causal_attention_enabled() -> bool:
    """Off by default; ``HALO_ADAPTIVE_CAUSAL_ATTENTION=1`` enables the Qwen3 adaptive causal fast path."""
    return env_flag(ADAPTIVE_CAUSAL_ATTENTION_ENV, False)


def reset_adaptive_causal_caches() -> None:
    """Clear per-shape backend selections and position-id caches (intended for tests and benchmarks)."""
    _selected_backends.clear()
    _logged_picks.clear()
    _position_id_cache.clear()


def _import_flash_fn(name: str, module_names: tuple[str, ...]) -> Callable | None:
    if name in _imported_kernels:
        return _imported_kernels[name]
    fn = None
    if name == "fa4_dense":
        ensure_fa4_kernel_cache_env()
    for module_name in module_names:
        try:
            mod = importlib.import_module(module_name)
        except ImportError:
            continue
        candidate = getattr(mod, "flash_attn_func", None)
        if candidate is not None:
            fn = candidate
            break
    _imported_kernels[name] = fn
    return fn


def _run_aten_cudnn(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, deterministic: bool
) -> torch.Tensor:
    needs_lse = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    return torch.ops.aten._scaled_dot_product_cudnn_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        None,
        needs_lse,
        0.0,
        True,
        False,
        scale=scale,
    )[0].transpose(1, 2)


def _run_aten_flash(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, deterministic: bool
) -> torch.Tensor:
    return torch.ops.aten._scaled_dot_product_flash_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        0.0,
        True,
        False,
        scale=scale,
    )[0].transpose(1, 2)


def _make_fa3_runner(*, pack_gqa: bool, num_splits: int) -> _KernelRunner:
    def _run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, deterministic: bool) -> torch.Tensor:
        fn = _import_flash_fn("fa3_dense", ("flash_attn_interface", "flash_attn_3"))
        if fn is None:
            raise RuntimeError("flash_attention_3 dense kernel unavailable")
        out = fn(
            q,
            k,
            v,
            softmax_scale=scale,
            causal=True,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            deterministic=deterministic,
        )
        return out[0] if isinstance(out, tuple) else out

    return _run


def _run_fa4_dense(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, deterministic: bool
) -> torch.Tensor:
    fn = _import_flash_fn("fa4_dense", ("flash_attn.cute",))
    if fn is None:
        raise RuntimeError("flash_attention_4 dense kernel unavailable")
    out = fn(q, k, v, softmax_scale=scale, causal=True, deterministic=deterministic)
    return out[0] if isinstance(out, tuple) else out


def _run_fa2_dense(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, deterministic: bool
) -> torch.Tensor:
    fn = _import_flash_fn("fa2_dense", ("flash_attn",))
    if fn is None:
        raise RuntimeError("flash_attention_2 dense kernel unavailable")
    out = fn(q, k, v, dropout_p=0.0, softmax_scale=scale, causal=True, deterministic=deterministic)
    return out[0] if isinstance(out, tuple) else out


_BACKEND_RUNNERS: dict[str, _KernelRunner] = {
    "aten_cudnn": _run_aten_cudnn,
    "aten_flash": _run_aten_flash,
    "fa3_nopack_s1": _make_fa3_runner(pack_gqa=False, num_splits=1),
    "fa3_pack_s1": _make_fa3_runner(pack_gqa=True, num_splits=1),
    "fa3_nopack_auto": _make_fa3_runner(pack_gqa=False, num_splits=0),
    "fa3_pack_auto": _make_fa3_runner(pack_gqa=True, num_splits=0),
    "fa4_dense": _run_fa4_dense,
    "fa2_dense": _run_fa2_dense,
}


def candidate_backends_for(
    *,
    major: int,
    seq_len: int,
    deterministic: bool,
    world_size: int,
) -> tuple[str, ...]:
    """Ordered candidate causal kernels for one GPU architecture, sequence length, determinism mode, and world size."""
    if major >= 10:
        if deterministic:
            return ("fa4_dense", "fa2_dense")
        if seq_len <= 4096:
            return ("aten_cudnn",)
        if world_size == 1:
            return ("aten_cudnn", "fa4_dense")
        return ("aten_cudnn",) if seq_len <= 8192 else ("fa4_dense", "aten_cudnn")

    if major == 9:
        if deterministic:
            if world_size == 1:
                return ("fa3_nopack_s1", "fa3_pack_s1", "fa3_nopack_auto", "fa3_pack_auto", "fa2_dense")
            return ("fa3_nopack_s1", "fa2_dense")
        if world_size == 1:
            return (
                "aten_cudnn",
                "fa3_nopack_s1",
                "fa3_pack_s1",
                "fa3_nopack_auto",
                "fa3_pack_auto",
                "aten_flash",
                "fa2_dense",
            )
        return ("aten_cudnn", "fa3_nopack_s1") if seq_len <= 4096 else ("fa3_nopack_s1", "aten_cudnn")

    if major >= 8:
        if deterministic:
            if world_size == 1:
                return ("fa3_nopack_s1", "fa3_pack_s1", "fa3_nopack_auto", "fa3_pack_auto", "fa2_dense")
            return ("fa3_nopack_s1", "fa2_dense")
        if world_size == 1:
            return (
                "fa3_nopack_s1",
                "fa3_pack_s1",
                "fa3_nopack_auto",
                "fa3_pack_auto",
                "aten_flash",
                "aten_cudnn",
                "fa2_dense",
            )
        return ("fa3_nopack_s1", "aten_flash", "fa2_dense")

    return ()


def _device_major(device: torch.device) -> int:
    if is_blackwell_gpu():
        return 10
    if is_hopper_gpu():
        return 9
    return torch.cuda.get_device_capability(device)[0]


def _probe_candidate_ms(
    runner: _KernelRunner,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    *,
    training: bool,
    deterministic: bool,
) -> float | None:
    """Median fwd (+ bwd when ``training``) latency in ms on detached probe tensors, or None if unsupported."""
    batch_size, seq_len = q.shape[0], q.shape[1]
    grad_out = None
    try:
        if training:
            q_p = q.detach().requires_grad_(True)
            k_p = k.detach().requires_grad_(True)
            v_p = v.detach().requires_grad_(True)
            grad_out = torch.ones((batch_size, seq_len, q.shape[2] * q.shape[3]), dtype=q.dtype, device=q.device)
            with torch.enable_grad():
                for _ in range(_PROBE_WARMUP):
                    out = runner(q_p, k_p, v_p, scale, deterministic).reshape(batch_size, seq_len, -1)
                    out.backward(grad_out)
                    q_p.grad = k_p.grad = v_p.grad = None
                torch.cuda.synchronize(q.device)
                times = []
                for _ in range(_PROBE_ITERS):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    out = runner(q_p, k_p, v_p, scale, deterministic).reshape(batch_size, seq_len, -1)
                    out.backward(grad_out)
                    end.record()
                    torch.cuda.synchronize(q.device)
                    times.append(start.elapsed_time(end))
                    q_p.grad = k_p.grad = v_p.grad = None
        else:
            q_p, k_p, v_p = q.detach(), k.detach(), v.detach()
            with torch.no_grad():
                for _ in range(_PROBE_WARMUP):
                    runner(q_p, k_p, v_p, scale, deterministic).reshape(batch_size, seq_len, -1)
                torch.cuda.synchronize(q.device)
                times = []
                for _ in range(_PROBE_ITERS):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    runner(q_p, k_p, v_p, scale, deterministic).reshape(batch_size, seq_len, -1)
                    end.record()
                    torch.cuda.synchronize(q.device)
                    times.append(start.elapsed_time(end))
        times.sort()
        return times[len(times) // 2]
    except Exception:
        if q.is_cuda:
            torch.cuda.empty_cache()
        return None
    finally:
        del grad_out


def _resolve_backend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    *,
    training: bool,
    deterministic: bool,
) -> tuple[str, _KernelRunner] | None:
    device = q.device
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    batch_size, seq_len, n_qh, head_dim = q.shape
    n_kh = k.shape[2]
    key = (device_idx, batch_size, seq_len, n_qh, n_kh, head_dim, q.dtype, training, deterministic)
    if key in _selected_backends:
        return _selected_backends[key]

    world_size = get_global_world_size()
    major = _device_major(device)
    candidates = candidate_backends_for(
        major=major,
        seq_len=seq_len,
        deterministic=deterministic,
        world_size=world_size,
    )
    if not candidates:
        _selected_backends[key] = None
        return None

    chosen: tuple[str, _KernelRunner] | None = None
    timings: dict[str, float] = {}
    if world_size == 1 and len(candidates) > 1:
        best_ms = float("inf")
        for name in candidates:
            runner = _BACKEND_RUNNERS[name]
            ms = _probe_candidate_ms(runner, q, k, v, scale, training=training, deterministic=deterministic)
            if ms is not None:
                timings[name] = ms
                if ms < best_ms:
                    best_ms = ms
                    chosen = (name, runner)
    else:
        for name in candidates:
            runner = _BACKEND_RUNNERS[name]
            ms = _probe_candidate_ms(runner, q, k, v, scale, training=training, deterministic=deterministic)
            if ms is not None:
                timings[name] = ms
                chosen = (name, runner)
                break

    _selected_backends[key] = chosen
    if chosen is not None and key not in _logged_picks and is_global_main_process():
        _logged_picks.add(key)
        summary = ", ".join(f"{name}={ms:.3f}ms" for name, ms in sorted(timings.items(), key=lambda kv: kv[1]))
        logger.info(
            "Adaptive causal attention selected %s for B=%d S=%d Hq=%d Hkv=%d D=%d %s training=%s (%s)",
            chosen[0],
            batch_size,
            seq_len,
            n_qh,
            n_kh,
            head_dim,
            q.dtype,
            training,
            summary,
        )
    return chosen


def resolve_adaptive_causal_runner(
    *,
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    scale: float,
    training: bool,
    deterministic: bool,
) -> tuple[str, _KernelRunner] | None:
    """Resolve and cache the fastest direct unmasked causal attention kernel for one shape without moving CUDA RNG."""
    if device.type != "cuda" or seq_len <= 1 or dtype not in (torch.bfloat16, torch.float16):
        return None
    if head_dim > _MAX_DIRECT_HEAD_DIM or head_dim % 8 != 0:
        return None
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (device_idx, batch_size, seq_len, num_q_heads, num_kv_heads, head_dim, dtype, training, deterministic)
    if key in _selected_backends:
        return _selected_backends[key]
    with torch.random.fork_rng(devices=[device]):
        q = torch.randn((batch_size, seq_len, num_q_heads, head_dim), dtype=dtype, device=device)
        k = torch.randn((batch_size, seq_len, num_kv_heads, head_dim), dtype=dtype, device=device)
        v = torch.randn((batch_size, seq_len, num_kv_heads, head_dim), dtype=dtype, device=device)
    resolved = _resolve_backend(q, k, v, scale, training=training, deterministic=deterministic)
    del q, k, v
    return resolved


def _ensure_backend_resolved_for_model(
    model: modeling_qwen3.Qwen3Model,
    *,
    batch_size: int,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Run first-shape backend probing outside any decoder-layer checkpoint frame (needed for non-reentrant GC)."""
    cfg = model.config
    n_qh = getattr(cfg, "num_attention_heads", None)
    n_kh = getattr(cfg, "num_key_value_heads", None)
    if not n_qh or not n_kh:
        return
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_qh)
    deterministic = flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled()
    resolve_adaptive_causal_runner(
        batch_size=batch_size,
        seq_len=seq_len,
        num_q_heads=n_qh,
        num_kv_heads=n_kh,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
        scale=head_dim**-0.5,
        training=model.training,
        deterministic=deterministic,
    )


def _cached_position_ids(device: torch.device, seq_len: int) -> torch.Tensor:
    device_idx = device.index if device.type == "cuda" and device.index is not None else -1
    key = (device_idx, seq_len)
    cached = _position_id_cache.get(key)
    if cached is None or cached.device != device:
        if len(_position_id_cache) >= _MAX_CACHE_ENTRIES:
            _position_id_cache.clear()
        cached = torch.arange(seq_len, device=device).unsqueeze(0)
        _position_id_cache[key] = cached
    return cached


def _is_cached_position_ids(position_ids: torch.Tensor | None, device: torch.device, seq_len: int) -> bool:
    if position_ids is None:
        return False
    device_idx = device.index if device.type == "cuda" and device.index is not None else -1
    return position_ids is _position_id_cache.get((device_idx, seq_len))


def _is_single_document_varlen(kwargs: dict[str, Any], batch_size: int, seq_len: int) -> bool:
    if batch_size != 1:
        return False
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    return (
        isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and cu_q.numel() == 2
        and cu_k.numel() == 2
        and kwargs.get("max_length_q") == seq_len
        and kwargs.get("max_length_k") == seq_len
    )


def _has_hooks(module: torch.nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _can_fuse_qk_norm(
    attn: modeling_qwen3.Qwen3Attention,
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    q_norm, k_norm = attn.q_norm, attn.k_norm
    if _has_hooks(q_norm) or _has_hooks(k_norm):
        return False
    if getattr(q_norm, "offset", 0.0) != 0.0 or getattr(k_norm, "offset", 0.0) != 0.0:
        return False
    if getattr(q_norm, "casting_mode", "llama") != "llama" or getattr(k_norm, "casting_mode", "llama") != "llama":
        return False
    if q_norm.variance_epsilon != k_norm.variance_epsilon:
        return False
    return supports_fused_qk_norm_rope(q_raw, k_raw, q_weight, k_weight, cos, sin)


def _can_use_fast_attention(
    attn: modeling_qwen3.Qwen3Attention,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache: Any,
    kwargs: dict[str, Any],
) -> bool:
    if not adaptive_causal_attention_enabled():
        return False
    if not hidden_states.is_cuda or hidden_states.dim() != 3:
        return False
    batch_size, seq_len, _ = hidden_states.shape
    if seq_len <= 1 or attn.head_dim > _MAX_DIRECT_HEAD_DIM or attn.head_dim % 8 != 0:
        return False
    if hidden_states.dtype not in (torch.bfloat16, torch.float16) and not torch.is_autocast_enabled("cuda"):
        return False
    if cache is not None or kwargs.get("past_key_values") is not None:
        return False
    if attention_mask is not None or attn.sliding_window is not None:
        return False
    if not getattr(attn, "is_causal", True) or kwargs.get("is_causal", True) is False:
        return False
    if getattr(attn.config, "_attn_implementation", None) not in _SUPPORTED_ATTN_IMPLS:
        return False
    if modeling_qwen3.ALL_ATTENTION_FUNCTIONS is not ALL_ATTENTION_FUNCTIONS:
        return False
    if TREE_ATTENTION_KEY in kwargs:
        return False
    if kwargs.get("output_attentions", False) or getattr(attn.config, "output_attentions", False):
        return False
    if (0.0 if not attn.training else attn.attention_dropout) != 0.0:
        return False
    if any(kwargs.get(name) is not None for name in ("s_aux", "learnable_sink", "softcap", "position_bias")):
        return False

    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    if cu_q is not None or cu_k is not None:
        return _is_single_document_varlen(kwargs, batch_size, seq_len)

    position_ids = kwargs.get("position_ids")
    return position_ids is None or _is_cached_position_ids(position_ids, hidden_states.device, seq_len)


def apply_qwen3_adaptive_causal_attention() -> None:
    """Install Qwen3 adaptive causal attention, fused QK-norm/RoPE, mask-sync skip, and RoPE cache (idempotent)."""
    model_cls = modeling_qwen3.Qwen3Model
    attn_cls = modeling_qwen3.Qwen3Attention
    rotary_cls = modeling_qwen3.Qwen3RotaryEmbedding

    if not getattr(rotary_cls.forward, "_halo_adaptive_causal", False):
        orig_rotary_forward = rotary_cls.forward

        @functools.wraps(orig_rotary_forward)
        def _cached_rotary_forward(self, x: torch.Tensor, position_ids: torch.Tensor):
            if (
                adaptive_causal_attention_enabled()
                and getattr(self, "rope_type", "default") == "default"
                and not torch.is_inference_mode_enabled()
                and position_ids.dim() == 2
                and _is_cached_position_ids(position_ids, x.device, position_ids.shape[1])
            ):
                cache = getattr(self, "_halo_rope_cache", None)
                if cache is None:
                    cache = {}
                    self._halo_rope_cache = cache
                cache_key = (
                    position_ids.shape[1],
                    x.dtype,
                    x.device,
                    self.inv_freq._version,
                    self.attention_scaling,
                )
                hit = cache.get(cache_key)
                if hit is not None:
                    return hit
                out = orig_rotary_forward(self, x, position_ids)
                if len(cache) >= _MAX_CACHE_ENTRIES:
                    cache.clear()
                cache[cache_key] = out
                return out
            return orig_rotary_forward(self, x, position_ids)

        _cached_rotary_forward._halo_adaptive_causal = True
        patch_layer_forward(rotary_cls, _cached_rotary_forward)

    if not getattr(model_cls.forward, "_halo_adaptive_causal", False):
        orig_model_forward = model_cls.forward

        @functools.wraps(orig_model_forward)
        def _fast_qwen3_model_forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            cache=None,
            inputs_embeds: torch.Tensor | None = None,
            use_cache: bool | None = None,
            **kwargs,
        ):
            halo_all_attended = bool(kwargs.pop(HALO_ALL_ATTENDED_KEY, False))
            if adaptive_causal_attention_enabled():
                effective_cache = cache if cache is not None else kwargs.get("past_key_values")
                tensor_ref = inputs_embeds if inputs_embeds is not None else input_ids
                if (
                    tensor_ref is not None
                    and tensor_ref.dim() >= 2
                    and effective_cache is None
                    and not use_cache
                    and not torch.is_inference_mode_enabled()
                ):
                    batch_size, seq_len = int(tensor_ref.shape[0]), int(tensor_ref.shape[1])
                    if position_ids is None:
                        position_ids = _cached_position_ids(tensor_ref.device, seq_len)
                    cached_pos = _is_cached_position_ids(position_ids, tensor_ref.device, seq_len)
                    can_skip_mask = (
                        not getattr(self, "has_sliding_layers", False)
                        and not isinstance(attention_mask, dict)
                        and getattr(self.config, "_attn_implementation", None) in _SUPPORTED_ATTN_IMPLS
                        and TREE_ATTENTION_KEY not in kwargs
                        and not kwargs.get("output_attentions", False)
                        and not getattr(self.config, "output_attentions", False)
                        and (
                            ((attention_mask is None or halo_all_attended) and cached_pos)
                            or _is_single_document_varlen(kwargs, batch_size, seq_len)
                        )
                    )
                    if can_skip_mask:
                        attention_mask = {"full_attention": None}
                        if tensor_ref.is_cuda:
                            if inputs_embeds is not None:
                                model_dtype = inputs_embeds.dtype
                            elif torch.is_autocast_enabled("cuda"):
                                model_dtype = torch.get_autocast_dtype("cuda")
                            else:
                                model_dtype = self.embed_tokens.weight.dtype
                            _ensure_backend_resolved_for_model(
                                self,
                                batch_size=batch_size,
                                seq_len=seq_len,
                                dtype=model_dtype,
                                device=tensor_ref.device,
                            )
            return orig_model_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        _fast_qwen3_model_forward._halo_adaptive_causal = True
        patch_layer_forward(model_cls, _fast_qwen3_model_forward)

    if not getattr(attn_cls.forward, "_halo_adaptive_causal", False):
        orig_attn_forward = attn_cls.forward

        @functools.wraps(orig_attn_forward)
        def _fast_qwen3_attn_forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            cache=None,
            **kwargs,
        ):
            if not _can_use_fast_attention(self, hidden_states, attention_mask, cache, kwargs):
                return orig_attn_forward(
                    self,
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    cache=cache,
                    **kwargs,
                )

            batch_size, seq_len, _ = hidden_states.shape
            q_raw = self.q_proj(hidden_states).view(batch_size, seq_len, -1, self.head_dim)
            k_raw = self.k_proj(hidden_states).view(batch_size, seq_len, -1, self.head_dim)
            v = self.v_proj(hidden_states).view(batch_size, seq_len, -1, self.head_dim)
            if (
                q_raw.dtype not in (torch.bfloat16, torch.float16)
                or k_raw.dtype != q_raw.dtype
                or v.dtype != q_raw.dtype
                or not all(type(t) in _PLAIN_TENSOR_TYPES for t in (q_raw, k_raw, v))
            ):
                return orig_attn_forward(
                    self,
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    cache=cache,
                    **kwargs,
                )

            cos, sin = position_embeddings
            q_weight = getattr(self.q_norm, "weight", None)
            k_weight = getattr(self.k_norm, "weight", None)
            if _can_fuse_qk_norm(self, q_raw, k_raw, q_weight, k_weight, cos, sin):
                q, k = fused_qk_norm_rope(
                    q_raw,
                    k_raw,
                    q_weight,
                    k_weight,
                    cos,
                    sin,
                    self.q_norm.variance_epsilon,
                    in_place_bwd=True,
                )
            else:
                q_n = self.q_norm(q_raw).transpose(1, 2)
                k_n = self.k_norm(k_raw).transpose(1, 2)
                q_r, k_r = modeling_qwen3.apply_rotary_pos_emb(q_n, k_n, cos, sin)
                q, k = q_r.transpose(1, 2).contiguous(), k_r.transpose(1, 2).contiguous()

            if not v.is_contiguous():
                v = v.contiguous()

            deterministic = flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled()
            resolved = _resolve_backend(
                q,
                k,
                v,
                self.scaling,
                training=self.training,
                deterministic=deterministic,
            )
            if resolved is None:
                return orig_attn_forward(
                    self,
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    cache=cache,
                    **kwargs,
                )

            _, runner = resolved
            attn_output = runner(q, k, v, self.scaling, deterministic)
            attn_output = attn_output.reshape(batch_size, seq_len, -1)
            if not attn_output.is_contiguous():
                attn_output = attn_output.contiguous()
            attn_output = self.o_proj(attn_output)
            return attn_output, None

        _fast_qwen3_attn_forward._halo_adaptive_causal = True
        patch_layer_forward(attn_cls, _fast_qwen3_attn_forward)
