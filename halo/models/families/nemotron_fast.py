"""FSDP2-safe opt-in Nemotron-H fast path (``HALO_NEMOTRON_FAST_PATH``): collapsed backbone/block dispatch,
single-pass reentrant-GC retention with rank-uniform EP budgeting, 1x-BF16 Triton Mamba-2 scan, zero-copy gated
RMSNorm, single-launch BF16 Tensor-Core MoE router, linear-adjoint MoE, addmm shared MLP, and direct causal attention."""

from __future__ import annotations

import functools
import logging
import math
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.env import (
    nemotron_async_precompile_enabled,
    nemotron_cold_step1_opt_enabled,
    nemotron_fast_path_enabled,
    validate_removed_nemotron_switches,
)
from halo.kernels.exact_chunked_ce import exact_chunked_linear_ce
from halo.kernels.mamba2_scan.forward import resolve_kernel_config_gpu
from halo.kernels.mamba2_scan.pipelined import (
    estimate_pipelined_mamba_state_bytes,
    pipelined_mamba2_conv_scan_norm,
    supports_pipelined_conv_scan_norm,
    warm_pipelined_mamba2_kernels,
)
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_h_moe import (
    compact_adjoint_moe,
    mark_nemotron_moe_warmed,
    warm_nemotron_moe_kernels,
)
from halo.kernels.nemotron_mamba_scan import (
    collapsed_shared_mlp_add,
    fused_nemotron_router,
    linear_add_residual,
    warm_nemotron_fast_kernels,
)
from halo.kernels.nemotron_precompile import (
    NemotronTritonConfig,
    is_early_precompile_active,
    register_post_wait_hook,
    start_nemotron_triton_precompile,
    wait_nemotron_triton_precompile,
    warm_nemotron_expert_kernels_once,
)
from halo.models.attention.nemotron_fast_attention import (
    resolve_fast_attention_backend,
    run_fast_causal_attention,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.nemotron_h_compact_moe import (
    SinglePassReplay,
    estimate_compact_layer_bytes,
    estimate_spilled_moe_layer_bytes,
    resolve_selection_bias,
    supports_single_pass_retention,
)
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_KIND_FALLBACK = 0
_KIND_MAMBA = 1
_KIND_EP_MOE = 2
_KIND_ATTENTION = 3

_FLASH_ATTN_IMPLS = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4"})
_VARLEN_KWARG_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "cu_seqlens_q", "cu_seqlens_k")
_PATCHED_ATTR = "_halo_nemotron_fast"
# Exact EP planner constants: usable physical cap (0.86), DeepEP arena, and NCCL/ctx reserves.
_EXACT_EP_BUDGET_FRACTION = 0.86
_EXACT_EP_MIN_WORKSPACE_BYTES = 2 * 1024**3
_EXACT_EP_PER_TOKEN_WORKSPACE_BYTES = 180 * 1024
_EXACT_LOCAL_PER_TOKEN_WORKSPACE_BYTES = 96 * 1024
_EXACT_CUDA_CTX_RESERVE_BYTES = int(1.2 * 1024**3)
_EXACT_NCCL_RESERVE_BYTES = int(1.5 * 1024**3)
_DEEPEP_CAPACITY_ALIGN = 256
_DEEPEP_ARENA_HEADROOM = 1.5

# Lowercase mutable module state (conventions: UPPER_SNAKE is immutable only).
_installed_originals: dict[type, Callable] = {}
_block_plans: weakref.WeakKeyDictionary[nn.Module, tuple[int, int, _BlockPlan]] = weakref.WeakKeyDictionary()
_flash_dense_cache: dict[str, Callable | None] = {}
_peak_ep_tokens: dict[tuple[int, int], int] = {}
_step_state = threading.local()
_stats: dict[str, int] = {
    "backbone_fast": 0,
    "backbone_fallback": 0,
    "mamba_fast": 0,
    "mamba_single_pass": 0,
    "moe_fast": 0,
    "moe_compact_adjoint": 0,
    "moe_single_pass": 0,
    "attention_fast": 0,
    "attention_direct_fast": 0,
    "block_fallback": 0,
    "fsdp_layers_acted": 0,
}


@dataclass(frozen=True)
class _BlockPlan:
    kind: int
    hidden_size: int
    norm_eps: float
    # Mamba fields
    in_split: tuple[int, int, int] = (0, 0, 0)
    conv_split: tuple[int, int, int] = (0, 0, 0)
    mamba_heads: int = 0
    mamba_head_dim: int = 0
    mamba_groups: int = 0
    ssm_state_size: int = 0
    chunk_size: int = 0
    d_inner: int = 0
    norm_group_size: int = 0
    mixer_norm_eps: float = 1e-5
    activation: str = "silu"
    plain_in_proj: bool = False
    plain_out_proj: bool = False
    # Attention fields
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    scaling: float = 1.0
    plain_qkv: bool = False
    plain_o_proj: bool = False
    # MoE fields
    shared_plain_relu2: bool = False
    identity_latent: bool = False


@dataclass(frozen=True)
class _StepRetentionPlan:
    """Rank-uniform exact 52-layer single-pass decisions for Attention, MoE, and Mamba layers."""

    moe_keep: dict[int, bool]
    mamba_keep: dict[int, bool]
    attn_keep: dict[int, bool]
    static_bytes: int = 0
    non_torch_bytes: int = 0
    floor_bytes: int = 0
    planned_bytes: int = 0
    budget_bytes: int = 0


def get_nemotron_fast_path_stats() -> dict[str, int]:
    """Snapshot of fast-path execution counters, including ``fsdp_layers_acted``."""
    return dict(_stats)


def reset_nemotron_fast_path_stats() -> None:
    """Reset fast-path execution counters to zero."""
    for key in _stats:
        _stats[key] = 0


def _active_retention_plan() -> _StepRetentionPlan | None:
    stack = getattr(_step_state, "plans", None)
    return stack[-1] if stack else None


def _fsdp_reshards_after_forward(module: nn.Module) -> bool:
    """True only under multi-rank FSDP2 FULL_SHARD (ZeRO-3), where Pass-1 unsharded tensors are freed before Pass 2."""
    get_state = getattr(module, "_get_fsdp_state", None)
    if get_state is None:
        return False
    state = get_state()
    group = getattr(state, "_fsdp_param_group", None)
    if group is None or not getattr(group, "_reshard_after_forward", False):
        return False
    mesh_info = getattr(group, "mesh_info", None)
    return getattr(mesh_info, "shard_mesh_size", 1) > 1


def _is_plain_no_bias_linear(module: nn.Module | None) -> bool:
    return type(module) is nn.Linear and module.bias is None


def _is_relu2_activation(act_fn) -> bool:
    name = type(act_fn).__name__.lower()
    return "relu2" in name or "relusquared" in name


def _norm_eps(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", 1e-5)
    return float(eps)


def _rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    shape = (hidden_states.shape[-1],)
    if weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, eps)


def _resolve_flash_dense(impl: str) -> Callable | None:
    if impl not in _flash_dense_cache:
        try:
            _flash_dense_cache[impl] = flash_kernel(impl, varlen=False)
        except Exception:
            _flash_dense_cache[impl] = None
    return _flash_dense_cache[impl]


def _build_block_plan(block: nn.Module) -> _BlockPlan:
    norm = block.norm
    mixer = block.mixer
    cfg = block.config
    hidden_size = int(cfg.hidden_size)
    norm_eps = _norm_eps(norm)
    block_type = block.block_type

    if block_type == "linear_attention" and isinstance(mixer, nemotron_modeling.NemotronHMamba2Mixer):
        d_inner = int(mixer.intermediate_size)
        conv_dim = int(mixer.conv_dim)
        num_heads = int(mixer.num_heads)
        gs_dim = int(mixer.n_groups) * int(mixer.ssm_state_size)
        return _BlockPlan(
            kind=_KIND_MAMBA,
            hidden_size=hidden_size,
            norm_eps=norm_eps,
            in_split=(d_inner, conv_dim, num_heads),
            conv_split=(d_inner, gs_dim, gs_dim),
            mamba_heads=num_heads,
            mamba_head_dim=int(mixer.head_dim),
            mamba_groups=int(mixer.n_groups),
            ssm_state_size=int(mixer.ssm_state_size),
            chunk_size=int(mixer.chunk_size),
            d_inner=d_inner,
            norm_group_size=int(mixer.norm.group_size),
            mixer_norm_eps=_norm_eps(mixer.norm),
            activation=str(mixer.activation),
            plain_in_proj=_is_plain_no_bias_linear(mixer.in_proj),
            plain_out_proj=_is_plain_no_bias_linear(mixer.out_proj),
        )

    if block_type == "full_attention" and isinstance(mixer, nemotron_modeling.NemotronHAttention):
        return _BlockPlan(
            kind=_KIND_ATTENTION,
            hidden_size=hidden_size,
            norm_eps=norm_eps,
            num_heads=int(cfg.num_attention_heads),
            num_kv_heads=int(cfg.num_key_value_heads),
            head_dim=int(mixer.head_dim),
            scaling=float(mixer.scaling),
            plain_qkv=(
                _is_plain_no_bias_linear(mixer.q_proj)
                and _is_plain_no_bias_linear(mixer.k_proj)
                and _is_plain_no_bias_linear(mixer.v_proj)
            ),
            plain_o_proj=_is_plain_no_bias_linear(mixer.o_proj),
        )

    if block_type == "moe" and type(mixer).__name__ == "EPNemotronHMoELayer":
        shared = getattr(mixer, "shared_experts", None)
        shared_ok = (
            shared is not None
            and _is_plain_no_bias_linear(getattr(shared, "up_proj", None))
            and _is_plain_no_bias_linear(getattr(shared, "down_proj", None))
            and _is_relu2_activation(getattr(shared, "act_fn", None))
        )
        identity_latent = isinstance(getattr(mixer, "fc1_latent_proj", None), nn.Identity) and isinstance(
            getattr(mixer, "fc2_latent_proj", None), nn.Identity
        )
        return _BlockPlan(
            kind=_KIND_EP_MOE,
            hidden_size=hidden_size,
            norm_eps=norm_eps,
            shared_plain_relu2=shared_ok,
            identity_latent=identity_latent,
        )

    return _BlockPlan(kind=_KIND_FALLBACK, hidden_size=hidden_size, norm_eps=norm_eps)


def _get_block_plan(block: nn.Module) -> _BlockPlan:
    mixer_id, norm_id = id(block.mixer), id(block.norm)
    cached = _block_plans.get(block)
    if cached is not None and cached[0] == mixer_id and cached[1] == norm_id:
        return cached[2]
    plan = _build_block_plan(block)
    _block_plans[block] = (mixer_id, norm_id, plan)
    return plan


def _estimate_mamba_layer_bytes(plan: _BlockPlan, tokens: int, *, include_scope_copies: bool = False) -> int:
    """Bytes retained by one fast-bf16 Mamba layer from Pass 1 to Pass 2."""
    nchunks = (tokens + plan.chunk_size - 1) // max(1, plan.chunk_size)
    in_dim = sum(plan.in_split)
    conv_dim = plan.in_split[1]
    # Under RecomputeScope + SinglePassReplay: hidden_states (2*H) + leaf x_norm (2*H) + mixed (2*H) = 6*H.
    hidden_copies = 6 if include_scope_copies else 2
    token_bytes = tokens * (
        hidden_copies * plan.hidden_size + 2 * in_dim + 2 * conv_dim + 8 * plan.mamba_heads + 4 * plan.d_inner
    )
    # Pipelined Mamba-2 retains BF16 states only (zero retained cb).
    chunk_bytes = estimate_pipelined_mamba_state_bytes(
        plan.mamba_heads, plan.mamba_head_dim, plan.ssm_state_size, nchunks
    )
    return token_bytes + chunk_bytes


def _estimate_attention_layer_bytes(plan: _BlockPlan, tokens: int, *, single_pass: bool = True) -> int:
    """Bytes retained by one full-attention layer (single-pass Q/K/V/O/LSE/norm vs checkpointed input only)."""
    if not single_pass:
        return tokens * plan.hidden_size * 2
    per_tok = (
        4 * plan.hidden_size
        + 4
        + 4 * plan.num_heads * plan.head_dim
        + 4 * plan.num_kv_heads * plan.head_dim
        + 4 * plan.num_heads
    )
    return tokens * per_tok


def _estimate_deepep_arena_bytes(tokens: int, ep_size: int, hidden_size: int, top_k: int) -> int:
    """Physical HBM bytes of DeepEP V2 ElasticBuffer (outside PyTorch allocator); ``0`` at ``ep_size <= 1``."""
    if ep_size <= 1 or tokens <= 0:
        return 0
    padded_hidden = ((hidden_size + _DEEPEP_CAPACITY_ALIGN - 1) // _DEEPEP_CAPACITY_ALIGN) * _DEEPEP_CAPACITY_ALIGN
    needed = ((tokens + _DEEPEP_CAPACITY_ALIGN - 1) // _DEEPEP_CAPACITY_ALIGN) * _DEEPEP_CAPACITY_ALIGN
    headroom = (
        (math.ceil(needed * _DEEPEP_ARENA_HEADROOM) + _DEEPEP_CAPACITY_ALIGN - 1) // _DEEPEP_CAPACITY_ALIGN
    ) * _DEEPEP_CAPACITY_ALIGN
    cap = max(needed, headroom)
    return ep_size * cap * (2 * padded_hidden + 4 * top_k)


def _estimate_static_resident_bytes(model: nn.Module) -> tuple[int, int]:
    """Rank-uniform static parameter/optimizer/grad resident bytes from true local shard sizes, including ``lm_head``
    when absent on the backbone, plus inferred FSDP2 ``dp_size``."""
    static = 0
    inferred_dp = 1
    for p in model.parameters():
        elem = p.element_size()
        global_numel = p.numel()
        local_p = p.to_local() if hasattr(p, "to_local") else p
        local_numel = local_p.numel()
        if local_numel > 0 and global_numel > local_numel:
            inferred_dp = max(inferred_dp, (global_numel + local_numel - 1) // local_numel)
        global_bytes = global_numel * elem
        local_bytes = local_numel * elem
        if not p.requires_grad:
            static += local_bytes
        elif local_bytes < global_bytes:
            # FSDP2 ZeRO-2 sharded param: local weight + m + v + fp32 grad (5x local) + unsharded working weight.
            static += 5 * local_bytes + global_bytes
        else:
            # Plain trainable param (EP local experts or world_size=1): bf16 weight + m + v + grad + fp32 reduce room.
            static += (17 * local_bytes) // 4

    cfg = getattr(model, "config", None)
    if cfg is not None and not hasattr(model, "lm_head") and not bool(getattr(cfg, "tie_word_embeddings", False)):
        vocab_size = int(getattr(cfg, "vocab_size", 0) or 0)
        hidden_size = int(getattr(cfg, "hidden_size", 0) or 0)
        if vocab_size > 0 and hidden_size > 0:
            lm_global = vocab_size * hidden_size * 2
            if inferred_dp > 1:
                lm_local = (lm_global + inferred_dp - 1) // inferred_dp
                static += 5 * lm_local + lm_global
            else:
                static += (17 * lm_global) // 4

    return static, inferred_dp


def _can_mamba_single_pass(layer: nn.Module, plan: _BlockPlan) -> bool:
    return (
        plan.activation == "silu"
        and isinstance(layer.mixer.conv1d, nn.Conv1d)
        and not _fsdp_reshards_after_forward(layer)
    )


def build_ep_single_pass_plan(
    model: nn.Module,
    tokens: int,
    hidden_size: int,
    device: torch.device,
    *,
    total_memory_bytes: int | None = None,
    attn_single_pass_requested: bool = True,
) -> _StepRetentionPlan | None:
    """Deterministic rank-symmetric 52-layer single-pass plan reserving spilled-layer DeepEP caches and block inputs
    first, then promoting Attention -> MoE -> Mamba layers strictly inside the physical HBM cap."""
    if device.type != "cuda" and total_memory_bytes is None:
        return None
    layers = getattr(model, "layers", ())
    if total_memory_bytes is None:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        total_mem = torch.cuda.get_device_properties(dev_idx).total_memory
    else:
        dev_idx = -1
        total_mem = int(total_memory_bytes)

    ep_size = 1
    top_k = 1
    for layer in layers:
        if getattr(layer, "block_type", None) == "moe":
            mixer = getattr(layer, "mixer", None)
            layer_ep = int(getattr(mixer, "ep_size", 1))
            if layer_ep > ep_size:
                ep_size = layer_ep
                top_k = int(getattr(mixer, "top_k", 1))

    has_multi_rank_ep = ep_size > 1
    arena_tokens = tokens
    if has_multi_rank_ep and total_memory_bytes is None:
        key = (dev_idx, ep_size)
        arena_tokens = max(tokens, _peak_ep_tokens.get(key, 0))
        _peak_ep_tokens[key] = arena_tokens

    static_bytes, inferred_dp = _estimate_static_resident_bytes(model)
    arena_bytes = _estimate_deepep_arena_bytes(arena_tokens, ep_size, hidden_size, top_k)
    cuda_ctx = min(_EXACT_CUDA_CTX_RESERVE_BYTES, int(0.04 * total_mem))
    nccl_bytes = _EXACT_NCCL_RESERVE_BYTES if (has_multi_rank_ep or inferred_dp > 1) else 0
    non_torch_bytes = arena_bytes + cuda_ctx + nccl_bytes

    per_tok_ws = _EXACT_EP_PER_TOKEN_WORKSPACE_BYTES if has_multi_rank_ep else _EXACT_LOCAL_PER_TOKEN_WORKSPACE_BYTES
    workspace_bytes = max(min(_EXACT_EP_MIN_WORKSPACE_BYTES, int(0.08 * total_mem)), tokens * per_tok_ws)

    budget_bytes = max(0, int(total_mem * _EXACT_EP_BUDGET_FRACTION) - non_torch_bytes - workspace_bytes)

    attn_keep: dict[int, bool] = {}
    moe_keep: dict[int, bool] = {}
    mamba_keep: dict[int, bool] = {}

    # Step 1: reserve exact spilled floor across every layer (including DeepEP RecomputeScope caches of spilled MoE).
    layer_plans: list[tuple[int, nn.Module, _BlockPlan]] = []
    floor_bytes = static_bytes
    for layer in layers:
        lid = id(layer)
        plan = _get_block_plan(layer)
        layer_plans.append((lid, layer, plan))
        if plan.kind == _KIND_EP_MOE:
            floor_bytes += estimate_spilled_moe_layer_bytes(layer.mixer, tokens, hidden_size)
            moe_keep[lid] = False
        elif plan.kind == _KIND_MAMBA:
            floor_bytes += tokens * hidden_size * 2
            mamba_keep[lid] = False
        elif plan.kind == _KIND_ATTENTION:
            floor_bytes += _estimate_attention_layer_bytes(plan, tokens, single_pass=False)
            attn_keep[lid] = False
        else:
            floor_bytes += tokens * hidden_size * 2

    running = floor_bytes

    # Step 2: promote layers by incremental cost (kept - spilled) in priority order Attention -> MoE -> Mamba.
    if attn_single_pass_requested:
        for lid, layer, plan in layer_plans:
            if plan.kind != _KIND_ATTENTION or _fsdp_reshards_after_forward(layer):
                continue
            delta = _estimate_attention_layer_bytes(plan, tokens, single_pass=True) - _estimate_attention_layer_bytes(
                plan, tokens, single_pass=False
            )
            if running + delta <= budget_bytes:
                attn_keep[lid] = True
                running += delta

    for lid, layer, plan in layer_plans:
        if plan.kind != _KIND_EP_MOE:
            continue
        mixer = layer.mixer
        if (
            not _is_ep_moe_fast_eligible(mixer)
            or not supports_single_pass_retention(mixer)
            or _fsdp_reshards_after_forward(layer)
        ):
            continue
        kept = estimate_compact_layer_bytes(mixer, tokens, hidden_size)
        spilled = estimate_spilled_moe_layer_bytes(mixer, tokens, hidden_size)
        delta = max(0, kept - spilled)
        if running + delta <= budget_bytes:
            moe_keep[lid] = True
            running += delta

    for lid, layer, plan in layer_plans:
        if plan.kind != _KIND_MAMBA or not _can_mamba_single_pass(layer, plan):
            continue
        kept = _estimate_mamba_layer_bytes(plan, tokens, include_scope_copies=True)
        spilled = tokens * hidden_size * 2
        delta = max(0, kept - spilled)
        if running + delta <= budget_bytes:
            mamba_keep[lid] = True
            running += delta

    return _StepRetentionPlan(
        moe_keep=moe_keep,
        mamba_keep=mamba_keep,
        attn_keep=attn_keep,
        static_bytes=static_bytes,
        non_torch_bytes=non_torch_bytes,
        floor_bytes=floor_bytes,
        planned_bytes=running,
        budget_bytes=budget_bytes,
    )


def _run_mamba_mixer(
    block: nn.Module,
    plan: _BlockPlan,
    x_norm: torch.Tensor,
    seq_idx: torch.Tensor | None,
    residual: torch.Tensor | None,
) -> torch.Tensor:
    mixer = block.mixer
    proj = F.linear(x_norm, mixer.in_proj.weight) if plan.plain_in_proj else mixer.in_proj(x_norm)
    conv_w = mixer.conv1d.weight.squeeze(1)
    y_pipe = pipelined_mamba2_conv_scan_norm(
        proj,
        conv_w,
        mixer.conv1d.bias,
        mixer.A_log,
        mixer.D,
        mixer.dt_bias,
        mixer.norm.weight,
        seq_idx,
        in_split=plan.in_split,
        conv_split=plan.conv_split,
        mamba_heads=plan.mamba_heads,
        mamba_head_dim=plan.mamba_head_dim,
        mamba_groups=plan.mamba_groups,
        ssm_state_size=plan.ssm_state_size,
        chunk_size=plan.chunk_size,
        dt_limit=mixer.time_step_limit,
        norm_eps=plan.mixer_norm_eps,
    )
    if residual is not None:
        if plan.plain_out_proj:
            return linear_add_residual(y_pipe, mixer.out_proj.weight, residual)
        return residual + mixer.out_proj(y_pipe)
    return F.linear(y_pipe, mixer.out_proj.weight) if plan.plain_out_proj else mixer.out_proj(y_pipe)


def _run_mamba_block(
    block: nn.Module,
    plan: _BlockPlan,
    hidden_states: torch.Tensor,
    seq_idx: torch.Tensor | None,
) -> torch.Tensor | None:
    mixer = block.mixer
    if plan.activation != "silu":
        return None
    if not isinstance(mixer.conv1d, nn.Conv1d):
        raise TypeError(
            f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(mixer.conv1d).__name__} on it "
            "would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
        )
    if not supports_pipelined_conv_scan_norm(
        heads=plan.mamba_heads,
        head_dim=plan.mamba_head_dim,
        state_size=plan.ssm_state_size,
        groups=plan.mamba_groups,
        chunk_size=plan.chunk_size,
        conv_width=int(mixer.conv1d.weight.shape[-1]),
        norm_group_size=plan.norm_group_size,
        activation=plan.activation,
        dtype=hidden_states.dtype,
    ):
        return None

    x_norm = _rms_norm(hidden_states, block.norm.weight, plan.norm_eps)
    scope = active_recompute_scope()
    if scope is not None and scope.grad_enabled and block.training:
        slot = scope.slot(block, "fast_mamba_single_pass")
        if scope.is_recompute:
            box = slot.pop("box", None)
            if box is not None:
                return hidden_states + SinglePassReplay.apply(x_norm, box)
        elif not torch.is_grad_enabled() and not _fsdp_reshards_after_forward(block):
            step_plan = _active_retention_plan()
            keep_mamba = bool(step_plan.mamba_keep.get(id(block), False)) if step_plan is not None else False
            if keep_mamba:
                leaf = x_norm.detach().requires_grad_(True)
                with torch.enable_grad():
                    mixed = _run_mamba_mixer(block, plan, leaf, seq_idx, residual=None)
                slot["box"] = [leaf, mixed]
                _stats["mamba_single_pass"] += 1
                return hidden_states + mixed.detach()

    return _run_mamba_mixer(block, plan, x_norm, seq_idx, residual=hidden_states)


def _is_single_doc_varlen_kwargs(bs: int, slen: int, kwargs: dict) -> bool:
    """True when varlen kwargs describe one unpadded ``[1, slen]`` document with zero GPU sync."""
    if (
        bs != 1
        or kwargs.get("seq_idx") is not None
        or kwargs.get("cu_seqlens_q") is not None
        or kwargs.get("cu_seqlens_k") is not None
    ):
        return False
    cu_q = kwargs.get("cu_seq_lens_q")
    if not torch.is_tensor(cu_q) or cu_q.ndim != 1 or cu_q.numel() != 2:
        return False
    if not cu_q.is_cuda and (int(cu_q[0]) != 0 or int(cu_q[1]) != slen):
        return False
    cu_k = kwargs.get("cu_seq_lens_k")
    if cu_k is not None:
        if not torch.is_tensor(cu_k) or cu_k.ndim != 1 or cu_k.numel() != 2:
            return False
        if not cu_k.is_cuda and (int(cu_k[0]) != 0 or int(cu_k[1]) != slen):
            return False
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    return isinstance(max_q, int) and max_q == slen and (max_k is None or (isinstance(max_k, int) and max_k == slen))


def _run_attention_block(
    block: nn.Module,
    plan: _BlockPlan,
    hidden_states: torch.Tensor,
    kwargs: dict,
) -> torch.Tensor | None:
    if kwargs.get("seq_idx") is not None:
        return None
    has_varlen = any(kwargs.get(k) is not None for k in _VARLEN_KWARG_KEYS)
    if has_varlen and not _is_single_doc_varlen_kwargs(hidden_states.shape[0], hidden_states.shape[1], kwargs):
        return None
    mixer = block.mixer
    if mixer.training and mixer.attention_dropout != 0.0:
        return None
    impl = getattr(mixer.config, "_attn_implementation", None)
    if impl != "sdpa" and impl not in _FLASH_ATTN_IMPLS:
        return None

    step_plan = _active_retention_plan()
    use_replay = bool(step_plan.attn_keep.get(id(block), True)) if step_plan is not None else True
    direct_backend = resolve_fast_attention_backend("auto")
    effective_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else hidden_states.dtype
    deterministic = flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled()
    can_direct = (
        direct_backend != "stock"
        and effective_dtype in (torch.bfloat16, torch.float16)
        and not (
            flash_attention_deterministic()
            and not direct_backend.startswith("fa3")
            and not torch.are_deterministic_algorithms_enabled()
        )
    )
    flash_fn = None if (can_direct or impl == "sdpa") else _resolve_flash_dense(impl)
    if not can_direct and impl in _FLASH_ATTN_IMPLS and flash_fn is None:
        return None

    bs, slen, _ = hidden_states.shape
    x_norm = _rms_norm(hidden_states, block.norm.weight, plan.norm_eps)
    if plan.plain_qkv:
        q = F.linear(x_norm, mixer.q_proj.weight).view(bs, slen, plan.num_heads, plan.head_dim)
        k = F.linear(x_norm, mixer.k_proj.weight).view(bs, slen, plan.num_kv_heads, plan.head_dim)
        v = F.linear(x_norm, mixer.v_proj.weight).view(bs, slen, plan.num_kv_heads, plan.head_dim)
    else:
        q = mixer.q_proj(x_norm).view(bs, slen, plan.num_heads, plan.head_dim)
        k = mixer.k_proj(x_norm).view(bs, slen, plan.num_kv_heads, plan.head_dim)
        v = mixer.v_proj(x_norm).view(bs, slen, plan.num_kv_heads, plan.head_dim)

    if can_direct:
        _stats["attention_direct_fast"] += 1
        attn_out = run_fast_causal_attention(
            mixer,
            q,
            k,
            v,
            backend=direct_backend,
            scaling=plan.scaling,
            deterministic=deterministic,
            use_replay=use_replay,
        )
    elif impl == "sdpa":
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            scale=plan.scaling,
            enable_gqa=plan.num_heads != plan.num_kv_heads,
        ).transpose(1, 2)
    else:
        res = flash_fn(
            q,
            k,
            v,
            softmax_scale=plan.scaling,
            causal=True,
            deterministic=flash_attention_deterministic(),
        )
        attn_out = res[0] if isinstance(res, tuple) else res

    attn_2d = attn_out.reshape(bs * slen, plan.num_heads * plan.head_dim)
    if plan.plain_o_proj:
        return linear_add_residual(attn_2d, mixer.o_proj.weight, hidden_states)
    return hidden_states + mixer.o_proj(attn_2d.view(bs, slen, -1))


def _is_ep_moe_fast_eligible(mixer: nn.Module) -> bool:
    if getattr(mixer, "_expert_lora_attrs", ()):
        return False
    if getattr(mixer, "_lowp", None) is not None:
        return False
    if getattr(mixer, "_forced_topk_indices", None) is not None:
        return False
    if getattr(mixer, "expert_tp_size", 1) != 1:
        return False
    if getattr(mixer, "n_group", 1) != 1 or getattr(mixer, "topk_group", 1) != 1:
        return False
    if getattr(mixer, "num_experts", 0) <= 0 or mixer.num_experts > 256:
        return False
    if not _is_relu2_activation(getattr(mixer, "act_fn", None)):
        return False
    gate = getattr(mixer, "gate", None)
    return gate is not None and hasattr(gate, "weight")


class _EmptyEPRankAnchor(torch.autograd.Function):
    """Preserve autograd edges and zero expert weight grads on an empty EP rank (``recv_x.shape[0] == 0``)."""

    @staticmethod
    def forward(
        ctx,
        recv_x: torch.Tensor,
        recv_topk_weights: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        ctx.save_for_backward(recv_x, recv_topk_weights, up_proj, down_proj)
        return torch.zeros((recv_x.shape[0], recv_x.shape[-1]), device=recv_x.device, dtype=output_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        recv_x, recv_topk_weights, up_proj, down_proj = ctx.saved_tensors
        needs_x, needs_w, needs_up, needs_down = ctx.needs_input_grad[:4]
        return (
            torch.zeros_like(recv_x) if needs_x else None,
            torch.zeros_like(recv_topk_weights) if needs_w else None,
            torch.zeros_like(up_proj) if needs_up else None,
            torch.zeros_like(down_proj) if needs_down else None,
            None,
        )


def _run_ep_moe_mixer(
    mixer: nn.Module,
    plan: _BlockPlan,
    x_norm: torch.Tensor,
    residual: torch.Tensor | None,
) -> torch.Tensor:
    orig_shape = x_norm.shape
    input_dtype = x_norm.dtype
    flat = x_norm.reshape(-1, orig_shape[-1])

    warm_nemotron_moe_kernels(flat.device, mixer.top_k)
    bias = resolve_selection_bias(mixer, flat)
    topk_idx, topk_weights = fused_nemotron_router(
        flat,
        mixer.gate.weight,
        bias,
        top_k=mixer.top_k,
        norm_topk_prob=mixer.norm_topk_prob,
        routed_scaling_factor=mixer.routed_scaling_factor,
    )

    lat = flat if plan.identity_latent else mixer.fc1_latent_proj(flat)
    if nemotron_async_precompile_enabled():
        warm_nemotron_expert_kernels_once(mixer, lat.device, input_dtype, lat.shape[-1], topk_idx.shape[1])
    else:
        mixer._warm_expert_kernels(lat.device, input_dtype, lat.shape[-1], topk_idx.shape[1])
    mixer._record_expert_load(topk_idx)
    if getattr(mixer, "_capture_routing", False):
        mixer._captured_routing_chunks.append(topk_idx.detach().to(torch.int16))
    lat_disp = mixer._rank_uniform_dispatch_input(lat, topk_weights)

    with mixer._perf("ep.dispatch"):
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = mixer.dispatcher.dispatch(
            lat_disp, topk_idx, topk_weights, owner=mixer
        )

    with mixer._perf("ep.expert_compute"):
        bf16_experts = (
            input_dtype == torch.bfloat16
            and mixer.up_proj.dtype == torch.bfloat16
            and mixer.down_proj.dtype == torch.bfloat16
        )
        if mixer._use_grouped_mm and recv_x.shape[0] > 0 and bf16_experts:
            counts = mixer._require_recv_counts(recv_counts) if mixer.ep_size > 1 else None
            sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
                recv_topk_idx, recv_topk_weights, mixer.experts_per_rank, counts
            )
            _stats["moe_compact_adjoint"] += 1
            output = compact_adjoint_moe(
                recv_x,
                sorted_weights,
                mixer.up_proj,
                mixer.down_proj,
                sorted_token_idx,
                inv_map,
                offs,
            )
        elif mixer._use_grouped_mm and recv_x.shape[0] == 0:
            output = _EmptyEPRankAnchor.apply(recv_x, recv_topk_weights, mixer.up_proj, mixer.down_proj, input_dtype)
        else:
            output = mixer._compute_experts(
                recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts
            )

    with mixer._perf("ep.combine"):
        combined = mixer.dispatcher.combine(output, recv_topk_weights, handle, owner=mixer)
    routed = (combined if plan.identity_latent else mixer.fc2_latent_proj(combined)).view(*orig_shape)

    shared = getattr(mixer, mixer._shared_expert_attr, None)
    if shared is None:
        return routed if residual is None else (residual + routed)
    if plan.shared_plain_relu2:
        if residual is None:
            return collapsed_shared_mlp_add(x_norm, shared.up_proj.weight, shared.down_proj.weight, routed, None)
        return collapsed_shared_mlp_add(x_norm, shared.up_proj.weight, shared.down_proj.weight, residual, routed)
    mixed = routed + shared(x_norm)
    return mixed if residual is None else (residual + mixed)


def _should_retain_moe_single_pass(block: nn.Module) -> bool:
    mixer = block.mixer
    if not (supports_single_pass_retention(mixer) and not _fsdp_reshards_after_forward(block)):
        return False
    step_plan = _active_retention_plan()
    return bool(step_plan.moe_keep.get(id(block), False)) if step_plan is not None else False


def _run_ep_moe_block(
    block: nn.Module,
    plan: _BlockPlan,
    hidden_states: torch.Tensor,
) -> torch.Tensor | None:
    mixer = block.mixer
    if not _is_ep_moe_fast_eligible(mixer):
        return None

    x_norm = _rms_norm(hidden_states, block.norm.weight, plan.norm_eps)
    scope = active_recompute_scope()
    if scope is not None and scope.grad_enabled and block.training:
        slot = scope.slot(block, "fast_moe_single_pass")
        if scope.is_recompute:
            box = slot.pop("box", None)
            if box is not None:
                return hidden_states + SinglePassReplay.apply(x_norm, box)
        elif not torch.is_grad_enabled() and _should_retain_moe_single_pass(block):
            leaf = x_norm.detach().requires_grad_(True)
            with torch.enable_grad():
                mixed = _run_ep_moe_mixer(mixer, plan, leaf, residual=None)
            slot["box"] = [leaf, mixed]
            _stats["moe_single_pass"] += 1
            return hidden_states + mixed.detach()

    return _run_ep_moe_mixer(mixer, plan, x_norm, residual=hidden_states)


def _fast_block_forward(
    self,
    hidden_states,
    cache=None,
    attention_mask=None,
    position_ids=None,
    use_cache=False,
    **kwargs,
):
    original = _installed_originals[nemotron_modeling.NemotronHBlock]
    if (
        not nemotron_fast_path_enabled()
        or not hidden_states.is_cuda
        or cache is not None
        or kwargs.get("past_key_values") is not None
        or use_cache
        or attention_mask is not None
    ):
        _stats["block_fallback"] += 1
        return original(
            self,
            hidden_states,
            cache=cache,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
            **kwargs,
        )

    plan = _get_block_plan(self)
    result = None
    if plan.kind == _KIND_MAMBA:
        result = _run_mamba_block(self, plan, hidden_states, kwargs.get("seq_idx"))
        if result is not None:
            _stats["mamba_fast"] += 1
    elif plan.kind == _KIND_EP_MOE:
        result = _run_ep_moe_block(self, plan, hidden_states)
        if result is not None:
            _stats["moe_fast"] += 1
    elif plan.kind == _KIND_ATTENTION:
        result = _run_attention_block(self, plan, hidden_states, kwargs)
        if result is not None:
            _stats["attention_fast"] += 1

    if result is not None:
        if hasattr(self, "_get_fsdp_state"):
            _stats["fsdp_layers_acted"] += 1
        return result

    _stats["block_fallback"] += 1
    return original(
        self,
        hidden_states,
        cache=cache,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=use_cache,
        **kwargs,
    )


def _all_attended_mask(attention_mask: torch.Tensor | dict | None, halo_all_attended: bool | None = None) -> bool:
    if attention_mask is None:
        return True
    if isinstance(attention_mask, dict):
        return attention_mask.get("full_attention") is None and attention_mask.get("linear_attention") is None
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        return False
    if halo_all_attended is not None and nemotron_fast_path_enabled():
        return halo_all_attended
    return bool(attention_mask.all())


def _fast_model_forward(
    self,
    input_ids=None,
    inputs_embeds=None,
    position_ids=None,
    cache=None,
    use_cache=None,
    attention_mask=None,
    **kwargs,
):
    validate_removed_nemotron_switches()
    original = _installed_originals[nemotron_modeling.NemotronHModel]
    halo_all_attended = kwargs.pop("halo_all_attended", None)
    want_cache = bool(use_cache) if use_cache is not None else bool(getattr(self.config, "use_cache", False))
    if (
        not nemotron_fast_path_enabled()
        or cache is not None
        or kwargs.get("past_key_values") is not None
        or want_cache
        or kwargs.get("output_hidden_states")
        or kwargs.get("output_attentions")
        or kwargs.get("output_router_logits")
        or kwargs.get("return_dict") is False
        or not _all_attended_mask(attention_mask, halo_all_attended if isinstance(halo_all_attended, bool) else None)
    ):
        _stats["backbone_fallback"] += 1
        return original(
            self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            attention_mask=attention_mask,
            **kwargs,
        )

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    hidden_states = self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
    if not hidden_states.is_cuda:
        _stats["backbone_fallback"] += 1
        return original(
            self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            attention_mask=attention_mask,
            **kwargs,
        )

    # Packed rows without varlen cu_seq_lens need a block-diagonal mask on full_attention blocks
    # while Mamba & MoE blocks still run directly with native seq_idx isolation.
    has_varlen = any(kwargs.get(k) is not None for k in _VARLEN_KWARG_KEYS)
    full_attn_mask = None
    if kwargs.get("seq_idx") is not None and not has_varlen:
        if position_ids is None:
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
        full_attn_mask = nemotron_modeling.create_causal_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )

    toggled_layers: list[nn.Module] = []
    step_plan = None
    if self.training and torch.is_grad_enabled():
        tokens = hidden_states.shape[0] * hidden_states.shape[1]
        step_plan = build_ep_single_pass_plan(
            self,
            tokens,
            hidden_states.shape[-1],
            hidden_states.device,
            attn_single_pass_requested=True,
        )
        if step_plan is not None:
            for layer in self.layers:
                if (
                    getattr(layer, "block_type", None) == "full_attention"
                    and step_plan.attn_keep.get(id(layer), False)
                    and getattr(layer, "gradient_checkpointing", False)
                ):
                    layer.gradient_checkpointing = False
                    toggled_layers.append(layer)

    _stats["backbone_fast"] += 1
    plans_stack = getattr(_step_state, "plans", None)
    if plans_stack is None:
        plans_stack = _step_state.plans = []
    plans_stack.append(step_plan)
    try:
        # Call each layer through __call__ so FSDP2 hooks and GradientCheckpointingLayer scopes fire identically.
        for mixer_block in self.layers:
            block_mask = full_attn_mask if mixer_block.block_type == "full_attention" else None
            hidden_states = mixer_block(
                hidden_states,
                attention_mask=block_mask,
                position_ids=position_ids,
                cache=None,
                use_cache=False,
                **kwargs,
            )
    finally:
        plans_stack.pop()
        for layer in toggled_layers:
            layer.gradient_checkpointing = True

    hidden_states = _rms_norm(hidden_states, self.norm_f.weight, _norm_eps(self.norm_f))
    return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=None)


def _warm_exact_chunked_ce_kernels(
    device: torch.device, *, hidden_size: int, vocab_size: int, dtype: torch.dtype
) -> None:
    """Pre-compile exact_chunked_ce forward, scatter-scale, and conditional-scale Triton kernels at load time."""
    if device.type != "cuda" or hidden_size <= 0 or vocab_size <= 0:
        return
    warm_vocab = 4096 if vocab_size >= 4096 else vocab_size
    warm_rows = 16
    with torch.enable_grad():
        targets = torch.full((warm_rows,), -100, device=device, dtype=torch.int64)
        targets[: warm_rows // 2] = 0
        valid_idx = torch.arange(warm_rows // 2, device=device, dtype=torch.int64)
        weight = torch.zeros((warm_vocab, hidden_size), device=device, dtype=dtype, requires_grad=True)
        for return_acc in (True, False):
            hidden = torch.zeros((warm_rows, hidden_size), device=device, dtype=dtype, requires_grad=True)
            loss, _ = exact_chunked_linear_ce(
                hidden,
                weight,
                shift_labels=targets,
                valid_idx=valid_idx,
                num_supervised=warm_rows // 2,
                num_items_in_batch=float(warm_rows // 2),
                return_token_accuracy=return_acc,
            )
            torch.autograd.grad(loss, (hidden, weight))
            del hidden, loss
        del weight, targets, valid_idx
    torch.cuda.synchronize(device)


def _warm_nemotron_model_kernels_async(model: nn.Module, tcfg, first_param: torch.nn.Parameter) -> None:
    """Async parallel precompile path for ``_warm_nemotron_model_kernels`` behind ``HALO_NEMOTRON_ASYNC_PRECOMPILE``."""
    device = first_param.device
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev_idx)
    sm = major * 10 + minor
    gpu_key = resolve_kernel_config_gpu(dev_idx)
    dtype = first_param.dtype if first_param.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

    mixers = [m for m in model.modules() if isinstance(m, nemotron_modeling.NemotronHMamba2Mixer)]
    moe_mixers = [
        m for m in model.modules() if hasattr(m, "top_k") and hasattr(m, "up_proj") and hasattr(m, "down_proj")
    ]
    ep_size = max((int(getattr(m, "ep_size", 1)) for m in moe_mixers), default=1)
    param_dtypes = tuple(
        sorted(
            {
                torch.bfloat16,
                *(p.dtype for m in mixers for p in (m.D, m.dt_bias, m.norm.weight)),
                *(m.weight.dtype for m in model.modules() if isinstance(m, nemotron_modeling.NemotronHRMSNorm)),
            },
            key=str,
        )
    )

    early_active = is_early_precompile_active()
    if not early_active:
        m_geom = (
            (
                mixers[0].num_heads,
                mixers[0].head_dim,
                mixers[0].ssm_state_size,
                mixers[0].n_groups,
                mixers[0].chunk_size,
                mixers[0].conv1d.bias is not None,
            )
            if mixers
            else (64, 64, 128, 8, 128, True)
        )
        start_nemotron_triton_precompile(
            NemotronTritonConfig(
                sm=sm,
                dtype=dtype,
                hidden_size=int(tcfg.hidden_size),
                vocab_size=int(getattr(tcfg, "vocab_size", 4096) or 4096),
                mamba_heads=m_geom[0],
                mamba_head_dim=m_geom[1],
                ssm_state_size=m_geom[2],
                mamba_groups=m_geom[3],
                chunk_size=m_geom[4],
                has_mamba=bool(mixers),
                conv_bias=m_geom[5],
                num_experts=getattr(tcfg, "n_routed_experts", None),
                top_k=getattr(tcfg, "num_experts_per_tok", None),
                norm_topk_prob=bool(getattr(tcfg, "norm_topk_prob", True)),
                has_router_bias=True,
                fast_path=True,
                use_liger_kernel=True,
                ep_size=ep_size,
                gpu_key=gpu_key,
                param_dtypes=param_dtypes,
                cold_step1_opt=nemotron_cold_step1_opt_enabled(),
            )
        )

    top_k = getattr(tcfg, "num_experts_per_tok", None)

    def _finalize() -> None:
        mark_nemotron_moe_warmed(
            device,
            top_k=int(top_k) if top_k is not None else None,
            readonly=True,
        )
        # Warm expert route-sort/permute/grouped-GEMM kernels once before Step 1 so Steps 1..25 see zero live builds.
        for m in moe_mixers:
            if hasattr(m, "_warm_expert_kernels") and not hasattr(m.up_proj, "to_local"):
                m_dev = m.up_proj.device
                if m_dev.type == "cuda":
                    warm_nemotron_expert_kernels_once(m, m_dev, dtype, int(m.up_proj.shape[1]), int(m.top_k))

    if early_active:
        register_post_wait_hook(_finalize)
        return

    wait_nemotron_triton_precompile()
    _finalize()


def _warm_nemotron_model_kernels(model: nn.Module) -> None:
    if not nemotron_fast_path_enabled():
        return
    cfg = getattr(model, "config", None)
    if not model_type_matches(cfg, "nemotron_h"):
        return
    tcfg = text_config(cfg)
    first_param = next((p for p in model.parameters() if p.device.type == "cuda"), None)
    if first_param is None:
        return
    if nemotron_async_precompile_enabled():
        _warm_nemotron_model_kernels_async(model, tcfg, first_param)
        return
    warm_nemotron_fast_kernels(
        first_param.device,
        first_param.dtype,
        hidden_size=int(tcfg.hidden_size),
        num_experts=getattr(tcfg, "n_routed_experts", None),
        top_k=getattr(tcfg, "num_experts_per_tok", None),
    )
    _warm_exact_chunked_ce_kernels(
        first_param.device,
        hidden_size=int(tcfg.hidden_size),
        vocab_size=int(getattr(tcfg, "vocab_size", 4096) or 4096),
        dtype=first_param.dtype if first_param.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
    )
    mixers = [m for m in model.modules() if isinstance(m, nemotron_modeling.NemotronHMamba2Mixer)]
    param_dtypes = tuple(sorted({torch.bfloat16, *(p.dtype for m in mixers for p in (m.D, m.dt_bias))}, key=str))
    geometries = {(m.num_heads, m.head_dim, m.ssm_state_size, m.n_groups, m.chunk_size) for m in mixers}
    for heads, head_dim, state_size, groups, chunk_size in sorted(geometries):
        warm_pipelined_mamba2_kernels(
            first_param.device,
            heads=heads,
            head_dim=head_dim,
            state_size=state_size,
            groups=groups,
            chunk_size=chunk_size,
            param_dtypes=param_dtypes,
        )


def _iter_subclasses(cls: type) -> list[type]:
    found: list[type] = []
    stack = list(cls.__subclasses__())
    while stack:
        sub = stack.pop()
        found.append(sub)
        stack.extend(sub.__subclasses__())
    return found


def _make_block_forward(original: Callable) -> Callable:
    @functools.wraps(original)
    def block_forward(self, *args, **kwargs):
        return _fast_block_forward(self, *args, **kwargs)

    setattr(block_forward, _PATCHED_ATTR, True)
    return block_forward


def install_nemotron_fast_path() -> None:
    """Install the FSDP2-safe Nemotron-H fast path via ``patch_layer_forward`` (idempotent)."""
    validate_removed_nemotron_switches()
    block_cls = nemotron_modeling.NemotronHBlock
    model_cls = nemotron_modeling.NemotronHModel
    sub_blocks = [sub for sub in _iter_subclasses(block_cls) if "forward" in sub.__dict__]
    if (
        getattr(block_cls.forward, _PATCHED_ATTR, False)
        and getattr(model_cls.forward, _PATCHED_ATTR, False)
        and all(getattr(sub.forward, _PATCHED_ATTR, False) for sub in sub_blocks)
    ):
        return

    patch = "install_nemotron_fast_path"
    if not getattr(block_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            block_cls.forward,
            ("self", "hidden_states", "cache", "attention_mask", "position_ids", "use_cache", "kwargs"),
            patch,
        )
    if not getattr(model_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            model_cls.forward,
            ("self", "input_ids", "inputs_embeds", "position_ids", "cache", "use_cache", "attention_mask", "kwargs"),
            patch,
        )

    if not getattr(block_cls.forward, _PATCHED_ATTR, False):
        _installed_originals[block_cls] = block_cls.forward
        patch_layer_forward(block_cls, _make_block_forward(_installed_originals[block_cls]))

    # FSDP2 dynamically subclasses NemotronHBlock (FSDPNemotronHBlock), triggering
    # GradientCheckpointingLayer.__init_subclass__ and binding forward on the subclass.
    # Patch any already-created subclass so late installs still act under FSDP2.
    for sub in sub_blocks:
        if not getattr(sub.forward, _PATCHED_ATTR, False):
            patch_layer_forward(sub, _make_block_forward(_installed_originals[block_cls]))

    if not getattr(model_cls.forward, _PATCHED_ATTR, False):
        _installed_originals[model_cls] = model_cls.forward

        @functools.wraps(_installed_originals[model_cls])
        def model_forward(self, *args, **kwargs):
            return _fast_model_forward(self, *args, **kwargs)

        setattr(model_forward, _PATCHED_ATTR, True)
        patch_layer_forward(model_cls, model_forward)

    register_kernel_warmup(_warm_nemotron_model_kernels)
    if is_global_main_process():
        logger.info(
            "Installed Nemotron-H FSDP2-safe fast path (HALO_NEMOTRON_FAST_PATH=1): "
            "single-pass 1x-BF16 Mamba-2 scan, zero-copy gated RMSNorm, single-launch BF16 TC MoE router, "
            "linear-adjoint MoE, addmm shared MLP, direct causal attention"
        )
