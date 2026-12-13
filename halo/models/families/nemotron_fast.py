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
    env_flag,
    env_float,
    env_str,
    nemotron_async_precompile_enabled,
    nemotron_cold_step1_opt_enabled,
    nemotron_logit_headroom_enabled,
)
from halo.kernels.blockwise_fp8_sm90 import (
    BlockwiseFP8Mode,
    fp8_linear,
    get_blockwise_fp8_cuda_sources,
    warm_sm90_blockwise_fp8,
)
from halo.kernels.exact_chunked_ce import exact_chunked_linear_ce
from halo.kernels.gated_rms_norm import gated_rms_norm, gated_rms_norm_linear
from halo.kernels.logprobs import LOGIT_CHUNK_ELEMENTS
from halo.kernels.mamba2_scan.chunk_scan import mamba2_chunk_scan
from halo.kernels.mamba2_scan.forward import resolve_kernel_config_gpu
from halo.kernels.mamba2_scan.pipelined import (
    estimate_pipelined_mamba_state_bytes,
    mamba2_scan_pipelined_enabled,
    pipelined_mamba2_conv_scan_norm,
    supports_pipelined_conv_scan_norm,
    warm_pipelined_mamba2_kernels,
)
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_cuda_build import (
    start_blockwise_fp8_cuda_build_async,
    start_nemotron_tg_cuda_build_async,
    wait_blockwise_fp8_cuda_build,
    wait_nemotron_tg_cuda_build,
)
from halo.kernels.nemotron_ep_wire import mark_nemotron_ep_wire_warmed
from halo.kernels.nemotron_h_moe import (
    compact_adjoint_moe,
    mark_nemotron_moe_warmed,
    nemotron_fp8_gemm_mode,
    resolve_nemotron_fp8_mode,
    warm_nemotron_moe_fp8_kernels,
    warm_nemotron_moe_kernels,
)
from halo.kernels.nemotron_mamba_scan import (
    collapsed_gateless_moe_ffn,
    collapsed_shared_mlp_add,
    compact_conv_chunk_scan,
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
    warm_nemotron_ep_overlap_grouped_mm_only,
    warm_nemotron_expert_kernels_once,
)
from halo.kernels.nemotron_tunable_gemm import (
    build_host_offs_from_counts,
    fused_qkv_linear,
    get_nemotron_tg_cuda_source,
    nemotron_sort_routing_i32,
    nemotron_tunable_gemm_enabled,
    tuned_linear_2d,
    warm_nemotron_tunable_gemm,
)
from halo.models.attention.nemotron_fast_attention import (
    NemotronFastAttentionPolicy,
    disable_attention_checkpointing_for_single_pass,
    resolve_fast_attention_backend,
    resolve_nemotron_fast_attention_policy,
    run_fast_causal_attention,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.nemotron_block_graph import (
    MambaGraphGeometry,
    can_use_mamba_conv_scan_graph,
    get_nemotron_mamba_graph_pool,
    mamba_graph_capture_enabled,
    nemotron_sync_graph_opt_enabled,
)
from halo.models.nemotron_ep_overlap import (
    nemotron_ep_overlap_enabled,
    run_overlapped_ep_moe,
    supports_nemotron_ep_overlap,
    warm_nemotron_ep_overlap_model,
)
from halo.models.nemotron_h_compact_moe import (
    SinglePassReplay,
    estimate_compact_layer_bytes,
    estimate_fp8_gemm_moe_transient_bytes,
    estimate_spilled_moe_layer_bytes,
    fits_single_pass_memory,
    is_nemotron_compact_moe_enabled,
    is_nemotron_compact_single_pass_enabled,
    is_nemotron_exact_ep_plan_enabled,
    is_nemotron_fp8_saved_moe_enabled,
    resolve_nemotron_fp8_saved_moe_mode,
    resolve_selection_bias,
    supports_single_pass_retention,
)
from halo.models.nemotron_logit_headroom import (
    USABLE_HBM_FRACTION,
    backbone_headroom_scope,
    resolve_active_logits_reserve_bytes,
)
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

try:
    from causal_conv1d import causal_conv1d_fn as _cuda_causal_conv1d_fn
except ImportError:
    _cuda_causal_conv1d_fn = None

logger = logging.getLogger(__name__)

_KIND_FALLBACK = 0
_KIND_MAMBA = 1
_KIND_EP_MOE = 2
_KIND_ATTENTION = 3

_FLASH_ATTN_IMPLS = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4"})
_PATCHED_ATTR = "_halo_nemotron_fast"
# Rank-uniform static overhead constants for EP > 1 MoE single-pass budgeting (weights+grads+AdamW+FSDP+CUDA context).
_EP_STATIC_PARAM_MULTIPLIER = 5.2
_EP_NON_TORCH_RESERVE_BYTES = 2 * 1024**3
_EP_MIN_WORKSPACE_RESERVE_BYTES = 2 * 1024**3
_EP_PER_TOKEN_WORKSPACE_BYTES = 260 * 1024
_DEFAULT_SINGLE_PASS_BUDGET_FRACTION = 0.80
_MAMBA_SINGLE_PASS_FRACTION = 0.72
_MAMBA_HEAD_RESERVE_BYTES = 2 * 1024**3
# Exact EP planner constants (HALO_NEMOTRON_EXACT_EP_PLAN=1): usable physical cap, DeepEP arena, and NCCL/ctx reserves.
_EXACT_EP_BUDGET_FRACTION = 0.86
_EXACT_EP_MIN_WORKSPACE_BYTES = 2 * 1024**3
_EXACT_EP_PER_TOKEN_WORKSPACE_BYTES = 180 * 1024
_EXACT_LOCAL_PER_TOKEN_WORKSPACE_BYTES = 96 * 1024
_EXACT_CUDA_CTX_RESERVE_BYTES = int(1.2 * 1024**3)
_EXACT_NCCL_RESERVE_BYTES = int(1.5 * 1024**3)
_DEEPEP_CAPACITY_ALIGN = 256
_DEEPEP_ARENA_HEADROOM = 1.5
# Lossless compact single-pass constants (HALO_NEMOTRON_COMPACT_SINGLE_PASS=1).
_COMPACT_SINGLE_PASS_FRACTION = 0.88
_COMPACT_EP_PER_TOKEN_WORKSPACE_BYTES = 140 * 1024
# Persistent non-torch HBM reserve for SM90 FP8 GEMM worker-stream pool (4 streams x cuBLASLt workspaces + handles).
_FP8_GEMM_NON_TORCH_RESERVE_BYTES = 256 * 1024**2
# Persistent cuBLASLt workspace reserve when HALO_NEMOTRON_TUNABLE_GEMM=1 is active (32 MiB/stream + margin).
_TUNABLE_GEMM_WORKSPACE_BYTES = 64 * 1024**2

COMPACT_TIER_DIRECT = 0
COMPACT_TIER_EXACT = 1
COMPACT_TIER_EXACT_CONV = 2
COMPACT_TIER_FP8_R = 3
COMPACT_TIER_FP8_FULL = 4

# Lowercase mutable module state (conventions: UPPER_SNAKE is immutable only).
_installed_originals: dict[type, Callable] = {}
_block_plans: weakref.WeakKeyDictionary[nn.Module, tuple[int, int, _BlockPlan]] = weakref.WeakKeyDictionary()
_compact_plan_cache: weakref.WeakKeyDictionary[nn.Module, tuple[tuple, CompactSinglePassPlan]] = (
    weakref.WeakKeyDictionary()
)
_flash_dense_cache: dict[str, Callable | None] = {}
_non_torch_mem_cache: dict[int, int] = {}
_peak_ep_tokens: dict[tuple[int, int], int] = {}
_step_state = threading.local()
_stats: dict[str, int] = {
    "backbone_fast": 0,
    "backbone_fallback": 0,
    "mamba_fast": 0,
    "mamba_single_pass": 0,
    "moe_fast": 0,
    "moe_ep_overlap": 0,
    "moe_compact_adjoint": 0,
    "moe_grouped_fast": 0,
    "moe_single_pass": 0,
    "attention_fast": 0,
    "attention_direct_fast": 0,
    "block_fallback": 0,
    "fsdp_layers_acted": 0,
    "compact_direct_mamba": 0,
    "compact_direct_moe": 0,
    "compact_spilled_layers": 0,
    "compact_tier_last": 0,
    "compact_mamba_drop_states": 0,
    "compact_mamba_recomp_conv": 0,
    "compact_fp8_r_layers": 0,
    "compact_fp8_x_layers": 0,
    "fp8_gemm_blocks": 0,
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
    """Rank-uniform single-pass decisions for MoE layers (and, under ``HALO_NEMOTRON_EXACT_EP_PLAN=1``, Mamba and
    full-attention layers) plus downstream MoE byte reserves."""

    moe_keep: dict[int, bool]
    downstream_moe_reserve: dict[int, int]
    mamba_keep: dict[int, bool] | None = None
    attn_keep: dict[int, bool] | None = None
    static_bytes: int = 0
    non_torch_bytes: int = 0
    floor_bytes: int = 0
    planned_bytes: int = 0
    budget_bytes: int = 0


@dataclass(frozen=True)
class CompactSinglePassPlan:
    """Rank-symmetric deterministic compact single-pass retention plan (``HALO_NEMOTRON_COMPACT_SINGLE_PASS`` +
    optional ``HALO_NEMOTRON_FP8_SAVED_MOE``)."""

    tier: int
    layer_direct: dict[int, bool]
    drop_mamba_states_cb: bool
    drop_mamba_norm_outs: bool
    drop_mamba_conv: bool
    fp8_saved_r: bool
    fp8_saved_x: bool
    static_bytes: int
    non_torch_bytes: int
    floor_bytes: int
    budget_bytes: int
    planned_bytes: int
    spilled_layers: int


def nemotron_fast_path_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_FAST_PATH`` is enabled (default off = exact base behavior)."""
    return env_flag("HALO_NEMOTRON_FAST_PATH", False)


def _active_compact_plan() -> CompactSinglePassPlan | None:
    stack = getattr(_step_state, "compact_plans", None)
    return stack[-1] if stack else None


def _active_mamba_graph_pool():
    stack = getattr(_step_state, "mamba_graph_pools", None)
    return stack[-1] if stack else None


def get_nemotron_fast_path_stats() -> dict[str, int]:
    """Snapshot of fast-path execution counters, including ``fsdp_layers_acted``."""
    return dict(_stats)


def reset_nemotron_fast_path_stats() -> None:
    """Reset fast-path execution counters to zero."""
    for key in _stats:
        _stats[key] = 0


def _single_pass_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_SINGLE_PASS", True)


def _single_pass_budget_fraction() -> float | None:
    raw = env_str("HALO_NEMOTRON_SINGLE_PASS_MEMORY", "")
    if raw is None or not raw.strip():
        return None
    return env_float("HALO_NEMOTRON_SINGLE_PASS_MEMORY", _DEFAULT_SINGLE_PASS_BUDGET_FRACTION)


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
    # states (fp32, or bf16 under HALO_MAMBA2_SCAN_PIPELINED) + cb (bf16, or 0 when pipelined).
    if mamba2_scan_pipelined_enabled():
        chunk_bytes = estimate_pipelined_mamba_state_bytes(
            plan.mamba_heads, plan.mamba_head_dim, plan.ssm_state_size, nchunks
        )
    else:
        chunk_bytes = nchunks * (
            4 * plan.mamba_heads * plan.mamba_head_dim * plan.ssm_state_size
            + 2 * plan.mamba_groups * plan.chunk_size * plan.chunk_size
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
        _cuda_causal_conv1d_fn is not None
        and plan.activation == "silu"
        and isinstance(layer.mixer.conv1d, nn.Conv1d)
        and not _fsdp_reshards_after_forward(layer)
    )


def _is_fp8_gemm_active_for_plan(device: torch.device, total_memory_bytes: int | None) -> bool:
    """Whether ``HALO_NEMOTRON_FP8_GEMM`` allocates SM90 FP8 workspace on ``device`` (or under CPU dry-run sizing)."""
    req = nemotron_fp8_gemm_mode()
    if req == "off":
        return False
    if device.type == "cuda":
        return resolve_nemotron_fp8_mode(device, req) != 0
    return total_memory_bytes is not None


def _estimate_fp8_gemm_overhead_bytes(model: nn.Module, tokens: int, hidden_size: int) -> tuple[int, int]:
    """Return ``(persistent_non_torch_bytes, peak_transient_workspace_bytes)`` added by ``HALO_NEMOTRON_FP8_GEMM``."""
    moe_extra = 0
    for layer in getattr(model, "layers", ()):
        if getattr(layer, "block_type", None) == "moe":
            mixer = getattr(layer, "mixer", None)
            if mixer is not None:
                moe_extra = max(moe_extra, estimate_fp8_gemm_moe_transient_bytes(mixer, tokens, hidden_size))

    lm_extra = 0
    cfg = getattr(model, "config", None)
    vocab_size = int(getattr(cfg, "vocab_size", 0) or 0) if cfg is not None else 0
    if vocab_size > 0 and tokens > 0 and hidden_size > 0:
        chunk_mem_const = max(1, -(-LOGIT_CHUNK_ELEMENTS // max(tokens * hidden_size, 1)))
        inc_factor = max(1, (vocab_size + chunk_mem_const * hidden_size - 1) // max(chunk_mem_const * hidden_size, 1))
        raw_chunk = (tokens + inc_factor - 1) // inc_factor
        chunk_size = min(1 << (raw_chunk - 1).bit_length(), tokens)
        # _FP8FusedLinearCEFn: w_q_kn (V*H fp8) + dw_chunk (V*H bf16 concurrent with grad_weight) + dy_qt/x_qt fp8.
        lm_extra = vocab_size * hidden_size * 3 + chunk_size * (vocab_size + hidden_size)

    return _FP8_GEMM_NON_TORCH_RESERVE_BYTES, max(moe_extra, lm_extra)


def _build_exact_ep_single_pass_plan(
    model: nn.Module,
    tokens: int,
    hidden_size: int,
    device: torch.device,
    *,
    total_memory_bytes: int | None = None,
    attn_single_pass_requested: bool = True,
) -> _StepRetentionPlan:
    """Rank-symmetric 52-layer single-pass plan reserving spilled-layer DeepEP caches and block inputs first, then
    promoting Attention -> MoE -> Mamba layers strictly inside the physical HBM cap."""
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
    fp8_non_torch, fp8_transient = (
        _estimate_fp8_gemm_overhead_bytes(model, tokens, hidden_size)
        if _is_fp8_gemm_active_for_plan(device, total_memory_bytes)
        else (0, 0)
    )
    tg_ws = _TUNABLE_GEMM_WORKSPACE_BYTES if nemotron_tunable_gemm_enabled() else 0
    non_torch_bytes = arena_bytes + cuda_ctx + nccl_bytes + fp8_non_torch

    per_tok_ws = _EXACT_EP_PER_TOKEN_WORKSPACE_BYTES if has_multi_rank_ep else _EXACT_LOCAL_PER_TOKEN_WORKSPACE_BYTES
    workspace_bytes = (
        max(min(_EXACT_EP_MIN_WORKSPACE_BYTES, int(0.08 * total_mem)), tokens * per_tok_ws) + fp8_transient + tg_ws
    )

    fraction = _single_pass_budget_fraction()
    eff_fraction = _EXACT_EP_BUDGET_FRACTION if fraction is None else fraction
    budget_bytes = max(0, int(total_mem * eff_fraction) - non_torch_bytes - workspace_bytes)
    logits_reserve = resolve_active_logits_reserve_bytes(tokens)
    if logits_reserve > 0:
        physical_cap = max(
            0, int(total_mem * USABLE_HBM_FRACTION) - non_torch_bytes - workspace_bytes - logits_reserve
        )
        budget_bytes = min(budget_bytes, physical_cap)

    single_pass_on = _single_pass_enabled()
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

    if single_pass_on:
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
            kept = estimate_compact_layer_bytes(mixer, tokens, hidden_size, exact_ep_accounting=True)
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
        downstream_moe_reserve={},
        mamba_keep=mamba_keep,
        attn_keep=attn_keep,
        static_bytes=static_bytes,
        non_torch_bytes=non_torch_bytes,
        floor_bytes=floor_bytes,
        planned_bytes=running,
        budget_bytes=budget_bytes,
    )


def _fits_mamba_single_pass(device: torch.device, layer_bytes: int, extra_reserve_bytes: int = 0) -> bool:
    """Check whether keeping one Mamba layer single-pass leaves room for backward peak and downstream MoE reserves."""
    if device.type != "cuda":
        return True
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    total = torch.cuda.get_device_properties(dev_idx).total_memory
    allocated = torch.cuda.memory_allocated(dev_idx)
    non_torch = _non_torch_mem_cache.get(dev_idx)
    if non_torch is None:
        free_dev, _ = torch.cuda.mem_get_info(dev_idx)
        non_torch = max(0, (total - free_dev) - torch.cuda.memory_reserved(dev_idx))
        _non_torch_mem_cache[dev_idx] = non_torch
    fraction = _single_pass_budget_fraction()
    eff_fraction = _MAMBA_SINGLE_PASS_FRACTION if fraction is None else fraction
    budget = int(total * eff_fraction) - non_torch - _MAMBA_HEAD_RESERVE_BYTES - extra_reserve_bytes
    return (allocated + layer_bytes) <= budget


def build_ep_single_pass_plan(
    model: nn.Module,
    tokens: int,
    hidden_size: int,
    device: torch.device,
    *,
    total_memory_bytes: int | None = None,
    attn_single_pass_requested: bool = True,
) -> _StepRetentionPlan | None:
    """Deterministic rank-uniform single-pass plan for EP layers so all peers agree on retention (avoiding DeepEP
    recompute divergence). Under ``HALO_NEMOTRON_EXACT_EP_PLAN=1``, plans all 52 layers (Attention, MoE, Mamba)
    against exact spilled-floor bytes; off by default returns ``None`` at ``ep_size == 1``."""
    if is_nemotron_exact_ep_plan_enabled():
        if device.type != "cuda" and total_memory_bytes is None:
            return None
        return _build_exact_ep_single_pass_plan(
            model,
            tokens,
            hidden_size,
            device,
            total_memory_bytes=total_memory_bytes,
            attn_single_pass_requested=attn_single_pass_requested,
        )

    layers = getattr(model, "layers", ())
    has_multi_rank_ep = any(
        getattr(layer, "block_type", None) == "moe" and getattr(getattr(layer, "mixer", None), "ep_size", 1) > 1
        for layer in layers
    )
    if not has_multi_rank_ep or device.type != "cuda":
        return None

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    total_mem = torch.cuda.get_device_properties(dev_idx).total_memory
    fraction = _single_pass_budget_fraction()
    eff_fraction = _DEFAULT_SINGLE_PASS_BUDGET_FRACTION if fraction is None else fraction
    workspace = max(_EP_MIN_WORKSPACE_RESERVE_BYTES, tokens * _EP_PER_TOKEN_WORKSPACE_BYTES)
    budget = int(total_mem * eff_fraction) - _EP_NON_TORCH_RESERVE_BYTES - workspace

    local_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    running = int(local_param_bytes * _EP_STATIC_PARAM_MULTIPLIER)

    moe_keep: dict[int, bool] = {}
    planned_moe_bytes: list[tuple[int, int]] = []
    for layer in layers:
        if getattr(layer, "block_type", None) != "moe":
            continue
        mixer = getattr(layer, "mixer", None)
        if mixer is None or not _is_ep_moe_fast_eligible(mixer) or not supports_single_pass_retention(mixer):
            moe_keep[id(layer)] = False
            continue
        layer_bytes = estimate_compact_layer_bytes(mixer, tokens, hidden_size)
        if running + layer_bytes <= budget:
            moe_keep[id(layer)] = True
            running += layer_bytes
            planned_moe_bytes.append((id(layer), layer_bytes))
        else:
            moe_keep[id(layer)] = False

    # Reserve bytes for planned downstream MoE layers so Mamba single-pass never crowds out a rank-uniform MoE layer.
    planned_by_id = dict(planned_moe_bytes)
    remaining = sum(planned_by_id.values())
    downstream_reserve: dict[int, int] = {}
    for layer in layers:
        lid = id(layer)
        if lid in planned_by_id:
            remaining -= planned_by_id[lid]
        downstream_reserve[lid] = remaining

    return _StepRetentionPlan(moe_keep=moe_keep, downstream_moe_reserve=downstream_reserve)


def _estimate_mamba_tier_bytes(plan: _BlockPlan, tokens: int, tier: int) -> int:
    """Activation bytes retained by one direct single-pass (``gc=False``) Mamba layer at lossless ``tier``."""
    nchunks = (tokens + plan.chunk_size - 1) // max(1, plan.chunk_size)
    in_dim = sum(plan.in_split)
    conv_dim = plan.in_split[1]
    # Always kept: block norm input (2*H), in_proj output (2*in_dim), dt_out+dA_cs (8*heads), y_scan (2*d_inner).
    per_tok = 2 * plan.hidden_size + 2 * in_dim + 8 * plan.mamba_heads + 2 * plan.d_inner
    if tier == COMPACT_TIER_DIRECT or not plan.plain_in_proj:
        per_tok += 2 * plan.hidden_size
    if tier == COMPACT_TIER_DIRECT or not plan.plain_out_proj:
        per_tok += 2 * plan.d_inner
    if tier < COMPACT_TIER_EXACT_CONV:
        per_tok += 2 * conv_dim
    total = tokens * per_tok
    if tier == COMPACT_TIER_DIRECT:
        if mamba2_scan_pipelined_enabled():
            total += estimate_pipelined_mamba_state_bytes(
                plan.mamba_heads, plan.mamba_head_dim, plan.ssm_state_size, nchunks
            )
        else:
            total += nchunks * (
                4 * plan.mamba_heads * plan.mamba_head_dim * plan.ssm_state_size
                + 2 * plan.mamba_groups * plan.chunk_size * plan.chunk_size
            )
    return total


def _can_direct_single_pass_layer(layer: nn.Module, plan: _BlockPlan) -> bool:
    if _fsdp_reshards_after_forward(layer):
        return False
    if plan.kind == _KIND_MAMBA:
        return _can_mamba_single_pass(layer, plan)
    if plan.kind == _KIND_EP_MOE:
        return _is_ep_moe_fast_eligible(layer.mixer) and supports_single_pass_retention(layer.mixer)
    return plan.kind == _KIND_ATTENTION


def build_compact_single_pass_plan(
    model: nn.Module,
    tokens: int,
    hidden_size: int,
    device: torch.device,
    *,
    total_memory_bytes: int | None = None,
    force_tier: int | None = None,
    attn_single_pass_requested: bool = True,
) -> CompactSinglePassPlan:
    """Deterministic rank-symmetric lossless 52-layer single-pass memory plan: selects the lowest-overhead lossless
    tier (0=Direct BF16, 1=Drop Mamba states/cb + fused norm-linear, 2=+recompute Mamba conv) fitting all layers
    0-spill inside the physical HBM cap, falling back to spilled-floor-first promotion (Attention -> MoE -> Mamba) so
    spilled-MoE DeepEP caches and block inputs are always reserved."""
    layers = getattr(model, "layers", ())
    if device.type != "cuda" and total_memory_bytes is None:
        return CompactSinglePassPlan(
            tier=COMPACT_TIER_DIRECT,
            layer_direct={id(layer): False for layer in layers},
            drop_mamba_states_cb=False,
            drop_mamba_norm_outs=False,
            drop_mamba_conv=False,
            fp8_saved_r=False,
            fp8_saved_x=False,
            static_bytes=0,
            non_torch_bytes=0,
            floor_bytes=0,
            budget_bytes=0,
            planned_bytes=0,
            spilled_layers=len(layers),
        )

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
    fp8_non_torch, fp8_transient = (
        _estimate_fp8_gemm_overhead_bytes(model, tokens, hidden_size)
        if _is_fp8_gemm_active_for_plan(device, total_memory_bytes)
        else (0, 0)
    )
    tg_ws = _TUNABLE_GEMM_WORKSPACE_BYTES if nemotron_tunable_gemm_enabled() else 0
    non_torch_bytes = arena_bytes + cuda_ctx + nccl_bytes + fp8_non_torch

    per_tok_ws = _COMPACT_EP_PER_TOKEN_WORKSPACE_BYTES if has_multi_rank_ep else _EXACT_LOCAL_PER_TOKEN_WORKSPACE_BYTES
    workspace_bytes = (
        max(min(_EXACT_EP_MIN_WORKSPACE_BYTES, int(0.08 * total_mem)), tokens * per_tok_ws) + fp8_transient + tg_ws
    )

    fraction = _single_pass_budget_fraction()
    eff_fraction = _COMPACT_SINGLE_PASS_FRACTION if fraction is None else fraction
    budget_bytes = max(0, int(total_mem * eff_fraction) - non_torch_bytes - workspace_bytes)
    logits_reserve = resolve_active_logits_reserve_bytes(tokens)
    if logits_reserve > 0:
        physical_cap = max(
            0, int(total_mem * USABLE_HBM_FRACTION) - non_torch_bytes - workspace_bytes - logits_reserve
        )
        budget_bytes = min(budget_bytes, physical_cap)

    single_pass_on = _single_pass_enabled()
    layer_infos: list[tuple[int, nn.Module, _BlockPlan, bool]] = []
    floor_bytes = static_bytes
    for layer in layers:
        lid = id(layer)
        plan = _get_block_plan(layer)
        eligible = _can_direct_single_pass_layer(layer, plan)
        if plan.kind == _KIND_ATTENTION and not attn_single_pass_requested:
            eligible = False
        if plan.kind in (_KIND_MAMBA, _KIND_EP_MOE) and not single_pass_on:
            eligible = False
        layer_infos.append((lid, layer, plan, eligible))
        if plan.kind == _KIND_EP_MOE:
            floor_bytes += estimate_spilled_moe_layer_bytes(layer.mixer, tokens, hidden_size)
        elif plan.kind == _KIND_ATTENTION:
            floor_bytes += _estimate_attention_layer_bytes(plan, tokens, single_pass=False)
        else:
            floor_bytes += tokens * hidden_size * 2

    def _spilled_cost(layer: nn.Module, plan: _BlockPlan) -> int:
        if plan.kind == _KIND_EP_MOE:
            return estimate_spilled_moe_layer_bytes(layer.mixer, tokens, hidden_size)
        if plan.kind == _KIND_ATTENTION:
            return _estimate_attention_layer_bytes(plan, tokens, single_pass=False)
        return tokens * hidden_size * 2

    ep_overlap_on = nemotron_ep_overlap_enabled()
    fp8_mode = resolve_nemotron_fp8_saved_moe_mode()
    # Overlapped EP MoE saves BF16 r/recv_x rather than FP8, so keep the planner's MoE byte model BF16 when active.
    fp8_allowed = fp8_mode != "off" and not ep_overlap_on
    force_fp8_r = fp8_mode in ("r", "full") and not ep_overlap_on
    force_fp8_x = fp8_mode == "full" and not ep_overlap_on

    def _direct_cost(layer: nn.Module, plan: _BlockPlan, tier: int) -> int:
        if plan.kind == _KIND_MAMBA:
            return _estimate_mamba_tier_bytes(plan, tokens, tier)
        if plan.kind == _KIND_EP_MOE:
            return estimate_compact_layer_bytes(
                layer.mixer,
                tokens,
                hidden_size,
                exact_ep_accounting=True,
                direct_no_gc=True,
                fp8_saved_r=force_fp8_r or tier >= COMPACT_TIER_FP8_R,
                fp8_saved_x=force_fp8_x or tier >= COMPACT_TIER_FP8_FULL,
            )
        if plan.kind == _KIND_ATTENTION:
            return _estimate_attention_layer_bytes(plan, tokens, single_pass=True)
        return tokens * hidden_size * 2

    def _tier_total(tier: int) -> int:
        total = static_bytes
        for _, layer, plan, eligible in layer_infos:
            total += _direct_cost(layer, plan, tier) if eligible else _spilled_cost(layer, plan)
        return total

    max_tier = COMPACT_TIER_FP8_FULL if fp8_allowed else COMPACT_TIER_EXACT_CONV
    if force_tier is not None:
        chosen_tier = max(COMPACT_TIER_DIRECT, min(max_tier, int(force_tier)))
    elif not single_pass_on:
        chosen_tier = COMPACT_TIER_DIRECT
    else:
        candidates = (
            (
                COMPACT_TIER_DIRECT,
                COMPACT_TIER_EXACT,
                COMPACT_TIER_EXACT_CONV,
                COMPACT_TIER_FP8_R,
                COMPACT_TIER_FP8_FULL,
            )
            if fp8_allowed
            else (COMPACT_TIER_DIRECT, COMPACT_TIER_EXACT, COMPACT_TIER_EXACT_CONV)
        )
        chosen_tier = candidates[-1]
        for candidate in candidates:
            if _tier_total(candidate) <= budget_bytes:
                chosen_tier = candidate
                break

    # Priority order when spilling is unavoidable: Attention -> MoE -> Mamba (always reserving spilled floor first).
    priority_rank = {_KIND_ATTENTION: 0, _KIND_EP_MOE: 1, _KIND_MAMBA: 2, _KIND_FALLBACK: 3}
    ordered = sorted(enumerate(layer_infos), key=lambda item: (priority_rank.get(item[1][2].kind, 3), item[0]))
    layer_direct: dict[int, bool] = {}
    running = floor_bytes
    spilled = 0
    for _, (lid, layer, plan, eligible) in ordered:
        if not eligible:
            layer_direct[lid] = False
            spilled += 1
            continue
        delta = max(0, _direct_cost(layer, plan, chosen_tier) - _spilled_cost(layer, plan))
        if running + delta <= budget_bytes:
            layer_direct[lid] = True
            running += delta
        else:
            layer_direct[lid] = False
            spilled += 1

    return CompactSinglePassPlan(
        tier=chosen_tier,
        layer_direct=layer_direct,
        drop_mamba_states_cb=chosen_tier >= COMPACT_TIER_EXACT,
        drop_mamba_norm_outs=chosen_tier >= COMPACT_TIER_EXACT,
        drop_mamba_conv=chosen_tier >= COMPACT_TIER_EXACT_CONV,
        fp8_saved_r=force_fp8_r or chosen_tier >= COMPACT_TIER_FP8_R,
        fp8_saved_x=force_fp8_x or chosen_tier >= COMPACT_TIER_FP8_FULL,
        static_bytes=static_bytes,
        non_torch_bytes=non_torch_bytes,
        floor_bytes=floor_bytes,
        budget_bytes=budget_bytes,
        planned_bytes=running,
        spilled_layers=spilled,
    )


def _active_fp8_mode(tensor: torch.Tensor) -> BlockwiseFP8Mode:
    mode = nemotron_fp8_gemm_mode()
    if mode == "off" or tensor.dtype != torch.bfloat16:
        return "off"
    return mode if resolve_nemotron_fp8_mode(tensor.device, mode) != 0 else "off"


def _run_mamba_mixer(
    block: nn.Module,
    plan: _BlockPlan,
    x_norm: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    residual: torch.Tensor | None,
    *,
    raw_hidden: torch.Tensor | None = None,
    drop_states_cb: bool = False,
    drop_norm_outs: bool = False,
    drop_conv: bool = False,
) -> torch.Tensor:
    mixer = block.mixer
    src = raw_hidden if raw_hidden is not None else x_norm
    bs, slen, _ = src.shape
    fp8_mode = _active_fp8_mode(src)
    use_tg = nemotron_tunable_gemm_enabled() and src.is_cuda and src.dtype == torch.bfloat16
    if fp8_mode != "off":
        _stats["fp8_gemm_blocks"] += 1
    in_fp8: BlockwiseFP8Mode = (
        fp8_mode if (fp8_mode != "off" and mixer.in_proj.weight.dtype == torch.bfloat16) else "off"
    )
    if drop_norm_outs and raw_hidden is not None and plan.plain_in_proj and raw_hidden.dtype == torch.bfloat16:
        proj = gated_rms_norm_linear(
            raw_hidden,
            block.norm.weight,
            mixer.in_proj.weight,
            gate=None,
            residual=None,
            group_size=plan.hidden_size,
            eps=plan.norm_eps,
            out_dtype=raw_hidden.dtype,
            weight_in_fp32=True,
            fp8_mode=in_fp8,
        )
    else:
        normed = _rms_norm(raw_hidden, block.norm.weight, plan.norm_eps) if x_norm is None else x_norm
        if plan.plain_in_proj:
            if in_fp8 != "off" and normed.dtype == torch.bfloat16:
                proj = fp8_linear(normed, mixer.in_proj.weight, mode=in_fp8)
            elif use_tg and normed.dtype == torch.bfloat16:
                proj = tuned_linear_2d(normed, mixer.in_proj.weight)
            else:
                proj = F.linear(normed, mixer.in_proj.weight)
        else:
            proj = mixer.in_proj(normed)
    conv_w = mixer.conv1d.weight.squeeze(1)
    if (
        mamba2_scan_pipelined_enabled()
        and proj.is_cuda
        and supports_pipelined_conv_scan_norm(
            heads=plan.mamba_heads,
            head_dim=plan.mamba_head_dim,
            state_size=plan.ssm_state_size,
            groups=plan.mamba_groups,
            chunk_size=plan.chunk_size,
            conv_width=int(conv_w.shape[-1]),
            norm_group_size=plan.norm_group_size,
            activation=plan.activation,
            dtype=proj.dtype,
        )
    ):
        if drop_conv and torch.is_grad_enabled():
            _stats["compact_mamba_recomp_conv"] += 1
        if drop_states_cb and torch.is_grad_enabled():
            _stats["compact_mamba_drop_states"] += 1
        out_fp8_pipe: BlockwiseFP8Mode = (
            fp8_mode
            if (fp8_mode != "off" and proj.dtype == torch.bfloat16 and mixer.out_proj.weight.dtype == torch.bfloat16)
            else "off"
        )
        fuse_out_proj = drop_norm_outs and plan.plain_out_proj and torch.is_grad_enabled()
        graph_pool = _active_mamba_graph_pool()
        if graph_pool is not None and can_use_mamba_conv_scan_graph(
            block,
            proj,
            seq_idx=seq_idx,
            drop_states=drop_states_cb,
            drop_conv=drop_conv,
            fuse_out_proj=fuse_out_proj,
            in_recompute_scope=active_recompute_scope() is not None,
        ):
            y_pipe = graph_pool.run_mamba_conv_scan_norm(
                id(block),
                proj,
                conv_w,
                mixer.conv1d.bias,
                mixer.A_log,
                mixer.D,
                mixer.dt_bias,
                mixer.norm.weight,
                MambaGraphGeometry(
                    in_split=plan.in_split,
                    conv_split=plan.conv_split,
                    mamba_heads=plan.mamba_heads,
                    mamba_head_dim=plan.mamba_head_dim,
                    mamba_groups=plan.mamba_groups,
                    ssm_state_size=plan.ssm_state_size,
                    chunk_size=plan.chunk_size,
                    dt_limit=mixer.time_step_limit,
                    norm_eps=plan.mixer_norm_eps,
                ),
            )
        else:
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
                drop_states=drop_states_cb,
                drop_conv=drop_conv,
                out_proj_w=mixer.out_proj.weight if fuse_out_proj else None,
                residual=residual if fuse_out_proj else None,
                fp8_mode=out_fp8_pipe,
            )
        if fuse_out_proj:
            return y_pipe
        if residual is not None:
            if plan.plain_out_proj:
                return linear_add_residual(y_pipe, mixer.out_proj.weight, residual, fp8_mode=out_fp8_pipe)
            return residual + mixer.out_proj(y_pipe)
        if plan.plain_out_proj:
            if out_fp8_pipe != "off":
                return fp8_linear(y_pipe, mixer.out_proj.weight, mode=out_fp8_pipe)
            if use_tg and y_pipe.dtype == torch.bfloat16:
                return tuned_linear_2d(y_pipe, mixer.out_proj.weight)
            return F.linear(y_pipe, mixer.out_proj.weight)
        return mixer.out_proj(y_pipe)

    gate, xbc, dt = proj.split(plan.in_split, dim=-1)
    if drop_conv and torch.is_grad_enabled():
        _stats["compact_mamba_recomp_conv"] += 1
        if drop_states_cb:
            _stats["compact_mamba_drop_states"] += 1
        y_scan = compact_conv_chunk_scan(
            xbc,
            dt,
            conv_w,
            mixer.conv1d.bias,
            mixer.A_log,
            mixer.D,
            mixer.dt_bias,
            seq_idx,
            conv_split=plan.conv_split,
            mamba_heads=plan.mamba_heads,
            mamba_head_dim=plan.mamba_head_dim,
            mamba_groups=plan.mamba_groups,
            ssm_state_size=plan.ssm_state_size,
            chunk_size=plan.chunk_size,
            dt_limit=mixer.time_step_limit,
            activation=plan.activation,
            fast_bf16=True,
            save_states_cb=not drop_states_cb,
        )
    else:
        xbc_conv = _cuda_causal_conv1d_fn(
            xbc.transpose(1, 2),
            conv_w,
            mixer.conv1d.bias,
            seq_idx=seq_idx,
            activation=plan.activation,
        )
        x_ssm, b_ssm, c_ssm = xbc_conv.transpose(1, 2).split(plan.conv_split, dim=-1)
        if drop_states_cb and torch.is_grad_enabled():
            _stats["compact_mamba_drop_states"] += 1
        y_scan = mamba2_chunk_scan(
            x_ssm.view(bs, slen, plan.mamba_heads, plan.mamba_head_dim),
            dt,
            -torch.exp(mixer.A_log.float()),
            b_ssm.view(bs, slen, plan.mamba_groups, plan.ssm_state_size),
            c_ssm.view(bs, slen, plan.mamba_groups, plan.ssm_state_size),
            plan.chunk_size,
            D=mixer.D,
            dt_bias=mixer.dt_bias,
            dt_softplus=True,
            dt_limit=mixer.time_step_limit,
            seq_idx=seq_idx,
            return_final_states=False,
            fast_bf16=True,
            save_states_cb=not drop_states_cb,
        )

    out_fp8: BlockwiseFP8Mode = (
        fp8_mode
        if (fp8_mode != "off" and gate.dtype == torch.bfloat16 and mixer.out_proj.weight.dtype == torch.bfloat16)
        else "off"
    )
    if drop_norm_outs and plan.plain_out_proj and torch.is_grad_enabled():
        return gated_rms_norm_linear(
            y_scan.view(bs, slen, plan.d_inner),
            mixer.norm.weight,
            mixer.out_proj.weight,
            gate=gate,
            residual=residual,
            group_size=plan.norm_group_size,
            eps=plan.mixer_norm_eps,
            out_dtype=gate.dtype,
            weight_in_fp32=True,
            fp8_mode=out_fp8,
        )

    # Zero-copy strided gated RMSNorm avoids materializing a contiguous copy of the in_proj gate slice.
    y_norm = gated_rms_norm(
        y_scan.view(bs, slen, plan.d_inner),
        mixer.norm.weight,
        gate,
        group_size=plan.norm_group_size,
        eps=plan.mixer_norm_eps,
        out_dtype=gate.dtype,
        weight_in_fp32=True,
    )
    use_fp8_out = (
        fp8_mode != "off" and y_norm.dtype == torch.bfloat16 and mixer.out_proj.weight.dtype == torch.bfloat16
    )
    if residual is not None:
        if plan.plain_out_proj:
            return linear_add_residual(
                y_norm, mixer.out_proj.weight, residual, fp8_mode=fp8_mode if use_fp8_out else "off"
            )
        return residual + mixer.out_proj(y_norm)
    if plan.plain_out_proj:
        if use_fp8_out:
            return fp8_linear(y_norm, mixer.out_proj.weight, mode=fp8_mode)
        if use_tg and y_norm.dtype == torch.bfloat16:
            return tuned_linear_2d(y_norm, mixer.out_proj.weight)
        return F.linear(y_norm, mixer.out_proj.weight)
    return mixer.out_proj(y_norm)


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
    if _cuda_causal_conv1d_fn is None and not (
        mamba2_scan_pipelined_enabled()
        and supports_pipelined_conv_scan_norm(
            heads=plan.mamba_heads,
            head_dim=plan.mamba_head_dim,
            state_size=plan.ssm_state_size,
            groups=plan.mamba_groups,
            chunk_size=plan.chunk_size,
            conv_width=int(mixer.conv1d.weight.shape[-1]),
            norm_group_size=plan.norm_group_size,
            activation=plan.activation,
            dtype=hidden_states.dtype,
        )
    ):
        return None

    compact_plan = _active_compact_plan()
    if compact_plan is not None or is_nemotron_compact_single_pass_enabled():
        is_direct = compact_plan is not None and compact_plan.layer_direct.get(id(block), False)
        if is_direct and torch.is_grad_enabled():
            _stats["compact_direct_mamba"] += 1
            return _run_mamba_mixer(
                block,
                plan,
                None,
                seq_idx,
                residual=hidden_states,
                raw_hidden=hidden_states,
                drop_states_cb=compact_plan.drop_mamba_states_cb,
                drop_norm_outs=compact_plan.drop_mamba_norm_outs,
                drop_conv=compact_plan.drop_mamba_conv,
            )
        # Planned spill (gc=True) on both Pass 1 and Pass 2 recompute: never enter SinglePassReplay.
        x_norm = _rms_norm(hidden_states, block.norm.weight, plan.norm_eps)
        return _run_mamba_mixer(block, plan, x_norm, seq_idx, residual=hidden_states)

    x_norm = _rms_norm(hidden_states, block.norm.weight, plan.norm_eps)
    scope = active_recompute_scope()
    if scope is not None and scope.grad_enabled and block.training:
        slot = scope.slot(block, "fast_mamba_single_pass")
        if scope.is_recompute:
            box = slot.pop("box", None)
            if box is not None:
                return hidden_states + SinglePassReplay.apply(x_norm, box)
        elif not torch.is_grad_enabled() and _single_pass_enabled() and not _fsdp_reshards_after_forward(block):
            tokens = hidden_states.shape[0] * hidden_states.shape[1]
            step_plan = _active_retention_plan()
            if step_plan is not None and step_plan.mamba_keep is not None:
                keep_mamba = bool(step_plan.mamba_keep.get(id(block), False))
            else:
                extra_reserve = step_plan.downstream_moe_reserve.get(id(block), 0) if step_plan is not None else 0
                keep_mamba = _fits_mamba_single_pass(
                    hidden_states.device, _estimate_mamba_layer_bytes(plan, tokens), extra_reserve_bytes=extra_reserve
                )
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
    if bs != 1 or kwargs.get("seq_idx") is not None or "cu_seqlens_q" in kwargs:
        return False
    cu_q = kwargs.get("cu_seq_lens_q")
    if not torch.is_tensor(cu_q) or cu_q.numel() != 2:
        return False
    cu_k = kwargs.get("cu_seq_lens_k")
    if cu_k is not None and (not torch.is_tensor(cu_k) or cu_k.numel() != 2):
        return False
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    return max_q == slen and (max_k is None or max_k == slen)


def _run_attention_block(
    block: nn.Module,
    plan: _BlockPlan,
    hidden_states: torch.Tensor,
    kwargs: dict,
) -> torch.Tensor | None:
    has_varlen = "cu_seq_lens_q" in kwargs or "cu_seq_lens_k" in kwargs or "cu_seqlens_q" in kwargs
    if has_varlen and not (
        nemotron_sync_graph_opt_enabled()
        and _is_single_doc_varlen_kwargs(hidden_states.shape[0], hidden_states.shape[1], kwargs)
    ):
        return None
    mixer = block.mixer
    if mixer.training and mixer.attention_dropout != 0.0:
        return None
    impl = getattr(mixer.config, "_attn_implementation", None)
    if impl != "sdpa" and impl not in _FLASH_ATTN_IMPLS:
        return None

    policy = resolve_nemotron_fast_attention_policy()
    requested_backend = policy.backend if policy.enabled else "auto"
    use_replay = not is_nemotron_compact_single_pass_enabled() and (
        (policy.recompute != "gc") if policy.enabled else _single_pass_enabled()
    )
    step_plan = _active_retention_plan()
    if step_plan is not None and step_plan.attn_keep is not None and not step_plan.attn_keep.get(id(block), True):
        use_replay = False
    direct_backend = resolve_fast_attention_backend(requested_backend)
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
    fp8_mode = _active_fp8_mode(x_norm)
    use_tg = nemotron_tunable_gemm_enabled() and x_norm.is_cuda and x_norm.dtype == torch.bfloat16
    if fp8_mode != "off":
        _stats["fp8_gemm_blocks"] += 1
    if plan.plain_qkv:
        if use_tg:
            q, k, v = fused_qkv_linear(
                x_norm,
                mixer.q_proj.weight,
                mixer.k_proj.weight,
                mixer.v_proj.weight,
                num_heads=plan.num_heads,
                num_kv_heads=plan.num_kv_heads,
                head_dim=plan.head_dim,
            )
        elif (
            fp8_mode != "off"
            and mixer.q_proj.weight.dtype == torch.bfloat16
            and mixer.k_proj.weight.dtype == torch.bfloat16
            and mixer.v_proj.weight.dtype == torch.bfloat16
        ):
            q = fp8_linear(x_norm, mixer.q_proj.weight, mode=fp8_mode).view(bs, slen, plan.num_heads, plan.head_dim)
            k = fp8_linear(x_norm, mixer.k_proj.weight, mode=fp8_mode).view(bs, slen, plan.num_kv_heads, plan.head_dim)
            v = fp8_linear(x_norm, mixer.v_proj.weight, mode=fp8_mode).view(bs, slen, plan.num_kv_heads, plan.head_dim)
        else:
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
        use_fp8_o = (
            fp8_mode != "off" and attn_2d.dtype == torch.bfloat16 and mixer.o_proj.weight.dtype == torch.bfloat16
        )
        return linear_add_residual(
            attn_2d, mixer.o_proj.weight, hidden_states, fp8_mode=fp8_mode if use_fp8_o else "off"
        )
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


def _run_ep_moe_mixer(
    mixer: nn.Module,
    plan: _BlockPlan,
    x_norm: torch.Tensor,
    residual: torch.Tensor | None,
    *,
    fp8_saved_r: bool = False,
    fp8_saved_x: bool = False,
    in_single_pass: bool = False,
) -> torch.Tensor:
    orig_shape = x_norm.shape
    input_dtype = x_norm.dtype
    flat = x_norm.reshape(-1, orig_shape[-1])
    fp8_mode = _active_fp8_mode(x_norm)

    warm_nemotron_moe_kernels(flat.device, mixer.top_k)
    if fp8_saved_r or fp8_saved_x:
        warm_nemotron_moe_fp8_kernels(flat.device)
    bias = resolve_selection_bias(mixer, flat)
    topk_idx, topk_weights = fused_nemotron_router(
        flat,
        mixer.gate.weight,
        bias,
        top_k=mixer.top_k,
        norm_topk_prob=mixer.norm_topk_prob,
        routed_scaling_factor=mixer.routed_scaling_factor,
    )

    if supports_nemotron_ep_overlap(
        mixer, x_norm, identity_latent=plan.identity_latent, shared_plain_relu2=plan.shared_plain_relu2
    ):
        _stats["moe_ep_overlap"] += 1
        return run_overlapped_ep_moe(
            mixer,
            x_norm,
            topk_idx,
            topk_weights,
            residual,
            in_single_pass=in_single_pass,
        )

    if fp8_mode != "off":
        _stats["fp8_gemm_blocks"] += 1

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
        if mixer._use_grouped_mm and recv_x.shape[0] > 0:
            counts = mixer._require_recv_counts(recv_counts) if mixer.ep_size > 1 else None
            bf16_experts = (
                input_dtype == torch.bfloat16
                and mixer.up_proj.dtype == torch.bfloat16
                and mixer.down_proj.dtype == torch.bfloat16
            )
            use_tg_moe = nemotron_tunable_gemm_enabled() and bf16_experts
            if use_tg_moe:
                sorted_token_idx, sorted_weights, offs, inv_map = nemotron_sort_routing_i32(
                    recv_topk_idx, recv_topk_weights, mixer.experts_per_rank, counts
                )
                host_offs = build_host_offs_from_counts(counts)
                _stats["moe_compact_adjoint"] += 1
                if fp8_saved_r:
                    _stats["compact_fp8_r_layers"] += 1
                if fp8_saved_x:
                    _stats["compact_fp8_x_layers"] += 1
                output = compact_adjoint_moe(
                    recv_x,
                    sorted_weights,
                    mixer.up_proj,
                    mixer.down_proj,
                    sorted_token_idx,
                    inv_map,
                    offs,
                    readonly_h=True,
                    fp8_saved_r=fp8_saved_r,
                    fp8_saved_x=fp8_saved_x,
                    fp8_mode=fp8_mode,
                    offs_cpu=host_offs if fp8_mode != "off" else None,
                    use_tunable_gemm=True,
                    host_offs=host_offs,
                )
            else:
                sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
                    recv_topk_idx, recv_topk_weights, mixer.experts_per_rank, counts
                )
                if bf16_experts:
                    _stats["moe_compact_adjoint"] += 1
                    if fp8_saved_r:
                        _stats["compact_fp8_r_layers"] += 1
                    if fp8_saved_x:
                        _stats["compact_fp8_x_layers"] += 1
                    offs_cpu = (
                        torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32)
                        if (fp8_mode != "off" and counts is not None)
                        else None
                    )
                    output = compact_adjoint_moe(
                        recv_x,
                        sorted_weights,
                        mixer.up_proj,
                        mixer.down_proj,
                        sorted_token_idx,
                        inv_map,
                        offs,
                        readonly_h=True,
                        fp8_saved_r=fp8_saved_r,
                        fp8_saved_x=fp8_saved_x,
                        fp8_mode=fp8_mode,
                        offs_cpu=offs_cpu,
                    )
                else:
                    _stats["moe_grouped_fast"] += 1
                    sorted_tokens = MoEGatherPermute.apply(recv_x, sorted_token_idx, inv_map)
                    expert_out = collapsed_gateless_moe_ffn(
                        sorted_tokens, mixer.up_proj, mixer.down_proj, offs, input_dtype
                    )
                    output = MoEWeightedUnpermute.apply(
                        expert_out.to(input_dtype).contiguous(),
                        sorted_weights.to(input_dtype),
                        sorted_token_idx,
                        inv_map,
                    )
        elif mixer._use_grouped_mm:
            output = torch.zeros((0, recv_x.shape[-1]), device=recv_x.device, dtype=input_dtype)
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
        shared_fp8: BlockwiseFP8Mode = (
            fp8_mode
            if (
                fp8_mode != "off"
                and shared.up_proj.weight.dtype == torch.bfloat16
                and shared.down_proj.weight.dtype == torch.bfloat16
            )
            else "off"
        )
        if residual is None:
            return collapsed_shared_mlp_add(
                x_norm,
                shared.up_proj.weight,
                shared.down_proj.weight,
                routed,
                None,
                fp8_saved_r=fp8_saved_r,
                fp8_mode=shared_fp8,
            )
        return collapsed_shared_mlp_add(
            x_norm,
            shared.up_proj.weight,
            shared.down_proj.weight,
            residual,
            routed,
            fp8_saved_r=fp8_saved_r,
            fp8_mode=shared_fp8,
        )
    mixed = routed + shared(x_norm)
    return mixed if residual is None else (residual + mixed)


def _should_retain_moe_single_pass(block: nn.Module, x_norm: torch.Tensor) -> bool:
    mixer = block.mixer
    if not (
        _single_pass_enabled() and supports_single_pass_retention(mixer) and not _fsdp_reshards_after_forward(block)
    ):
        return False
    step_plan = _active_retention_plan()
    if step_plan is not None and (getattr(mixer, "ep_size", 1) > 1 or step_plan.mamba_keep is not None):
        return bool(step_plan.moe_keep.get(id(block), False))
    if getattr(mixer, "ep_size", 1) > 1:
        return False
    tokens = x_norm.numel() // x_norm.shape[-1]
    return fits_single_pass_memory(
        x_norm.device,
        estimate_compact_layer_bytes(mixer, tokens, x_norm.shape[-1]),
        tokens,
        budget_fraction=_single_pass_budget_fraction(),
    )


def _run_ep_moe_block(
    block: nn.Module,
    plan: _BlockPlan,
    hidden_states: torch.Tensor,
) -> torch.Tensor | None:
    mixer = block.mixer
    if not _is_ep_moe_fast_eligible(mixer):
        return None

    x_norm = _rms_norm(hidden_states, block.norm.weight, plan.norm_eps)
    compact_plan = _active_compact_plan()
    if compact_plan is not None or is_nemotron_compact_single_pass_enabled():
        is_direct = compact_plan is not None and compact_plan.layer_direct.get(id(block), False)
        if is_direct and torch.is_grad_enabled():
            _stats["compact_direct_moe"] += 1
            return _run_ep_moe_mixer(
                mixer,
                plan,
                x_norm,
                residual=hidden_states,
                fp8_saved_r=compact_plan.fp8_saved_r,
                fp8_saved_x=compact_plan.fp8_saved_x,
                in_single_pass=True,
            )
        # Planned spill (gc=True) on both Pass 1 and Pass 2 recompute: never enter SinglePassReplay.
        return _run_ep_moe_mixer(mixer, plan, x_norm, residual=hidden_states, in_single_pass=False)

    scope = active_recompute_scope()
    if scope is not None and scope.grad_enabled and block.training:
        slot = scope.slot(block, "fast_moe_single_pass")
        if scope.is_recompute:
            box = slot.pop("box", None)
            if box is not None:
                return hidden_states + SinglePassReplay.apply(x_norm, box)
        elif not torch.is_grad_enabled() and _should_retain_moe_single_pass(block, x_norm):
            leaf = x_norm.detach().requires_grad_(True)
            with torch.enable_grad():
                mixed = _run_ep_moe_mixer(mixer, plan, leaf, residual=None, in_single_pass=True)
            slot["box"] = [leaf, mixed]
            _stats["moe_single_pass"] += 1
            return hidden_states + mixed.detach()

    return _run_ep_moe_mixer(mixer, plan, x_norm, residual=hidden_states, in_single_pass=False)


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
    if halo_all_attended is not None and nemotron_sync_graph_opt_enabled():
        return halo_all_attended
    return bool(attention_mask.all())


def _cached_compact_single_pass_plan(
    model: nn.Module,
    tokens: int,
    hidden_size: int,
    device: torch.device,
    *,
    attn_single_pass_requested: bool,
) -> CompactSinglePassPlan:
    """Reuse the deterministic compact single-pass plan across steps with identical geometry and env flags."""
    layers = getattr(model, "layers", ())
    dev_idx = (
        device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    )
    first_layer = layers[0] if layers else None
    key = (
        tokens,
        hidden_size,
        dev_idx,
        attn_single_pass_requested,
        len(layers),
        id(first_layer),
        id(layers[-1]) if layers else 0,
        hasattr(first_layer, "_get_fsdp_state") if first_layer is not None else False,
        _single_pass_enabled(),
        _single_pass_budget_fraction(),
        nemotron_fp8_gemm_mode(),
        nemotron_tunable_gemm_enabled(),
        nemotron_ep_overlap_enabled(),
        resolve_nemotron_fp8_saved_moe_mode(),
        mamba2_scan_pipelined_enabled(),
        resolve_active_logits_reserve_bytes(tokens),
        tuple(sorted(_peak_ep_tokens.items())),
    )
    cached = _compact_plan_cache.get(model)
    if cached is not None and cached[0] == key:
        return cached[1]
    plan = build_compact_single_pass_plan(
        model,
        tokens,
        hidden_size,
        device,
        attn_single_pass_requested=attn_single_pass_requested,
    )
    _compact_plan_cache[model] = (key, plan)
    return plan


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
        if nemotron_logit_headroom_enabled():
            with backbone_headroom_scope(self, input_ids=input_ids, inputs_embeds=inputs_embeds):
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
    has_varlen = "cu_seq_lens_q" in kwargs or "cu_seq_lens_k" in kwargs or "cu_seqlens_q" in kwargs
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
    compact_plan = None
    sync_graph_opt = nemotron_sync_graph_opt_enabled()
    mamba_graph_pool = None
    if self.training and torch.is_grad_enabled():
        attn_policy = resolve_nemotron_fast_attention_policy()
        if not attn_policy.enabled:
            attn_policy = NemotronFastAttentionPolicy(
                enabled=True,
                backend="auto",
                recompute="auto" if _single_pass_enabled() else "gc",
            )
        tokens = hidden_states.shape[0] * hidden_states.shape[1]
        attn_requested = attn_policy.recompute in ("auto", "single_pass")
        if is_nemotron_compact_single_pass_enabled():
            if sync_graph_opt:
                compact_plan = _cached_compact_single_pass_plan(
                    self,
                    tokens,
                    hidden_states.shape[-1],
                    hidden_states.device,
                    attn_single_pass_requested=attn_requested,
                )
            else:
                compact_plan = build_compact_single_pass_plan(
                    self,
                    tokens,
                    hidden_states.shape[-1],
                    hidden_states.device,
                    attn_single_pass_requested=attn_requested,
                )
            _stats["compact_tier_last"] = compact_plan.tier
            _stats["compact_spilled_layers"] += compact_plan.spilled_layers
            for layer in self.layers:
                if compact_plan.layer_direct.get(id(layer), False) and getattr(layer, "gradient_checkpointing", False):
                    layer.gradient_checkpointing = False
                    toggled_layers.append(layer)
        else:
            step_plan = build_ep_single_pass_plan(
                self,
                tokens,
                hidden_states.shape[-1],
                hidden_states.device,
                attn_single_pass_requested=attn_requested,
            )
            if step_plan is not None and step_plan.attn_keep is not None:
                for layer in self.layers:
                    if (
                        getattr(layer, "block_type", None) == "full_attention"
                        and step_plan.attn_keep.get(id(layer), False)
                        and getattr(layer, "gradient_checkpointing", False)
                    ):
                        layer.gradient_checkpointing = False
                        toggled_layers.append(layer)
            else:
                toggled_layers = disable_attention_checkpointing_for_single_pass(
                    self.layers, hidden_states.device, attn_policy
                )
        if sync_graph_opt and mamba_graph_capture_enabled():
            mamba_graph_pool = get_nemotron_mamba_graph_pool(self)

    _stats["backbone_fast"] += 1
    plans_stack = getattr(_step_state, "plans", None)
    if plans_stack is None:
        plans_stack = _step_state.plans = []
    compact_stack = getattr(_step_state, "compact_plans", None)
    if compact_stack is None:
        compact_stack = _step_state.compact_plans = []
    graph_stack = getattr(_step_state, "mamba_graph_pools", None)
    if graph_stack is None:
        graph_stack = _step_state.mamba_graph_pools = []
    plans_stack.append(step_plan)
    compact_stack.append(compact_plan)
    graph_stack.append(mamba_graph_pool)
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
        graph_stack.pop()
        compact_stack.pop()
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
    arch_tag = f"sm{sm}"
    gpu_key = resolve_kernel_config_gpu(dev_idx)
    dtype = first_param.dtype if first_param.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    fp8_req = nemotron_fp8_gemm_mode()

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
    need_fp8_ext = fp8_req == "emulate" or (fp8_req == "native" and sm == 90)
    if not early_active:
        if nemotron_tunable_gemm_enabled():
            start_nemotron_tg_cuda_build_async(get_nemotron_tg_cuda_source(), arch_tag=arch_tag)
        if need_fp8_ext:
            fp8_src, fp8_bind = get_blockwise_fp8_cuda_sources()
            start_blockwise_fp8_cuda_build_async(fp8_src, fp8_bind, arch_tag=arch_tag)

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
                compact_moe=is_nemotron_compact_moe_enabled(),
                compact_single_pass=is_nemotron_compact_single_pass_enabled(),
                mamba2_scan_pipelined=mamba2_scan_pipelined_enabled(),
                ep_overlap=nemotron_ep_overlap_enabled(),
                tunable_gemm=nemotron_tunable_gemm_enabled(),
                fp8_saved_moe=is_nemotron_fp8_saved_moe_enabled(),
                fp8_gemm_mode=fp8_req,
                sync_graph_opt=nemotron_sync_graph_opt_enabled(),
                use_liger_kernel=True,
                ep_size=ep_size,
                gpu_key=gpu_key,
                param_dtypes=param_dtypes,
            )
        )

    top_k = getattr(tcfg, "num_experts_per_tok", None)
    wire_marks: list[tuple[torch.device, torch.dtype, int, int]] = []
    if nemotron_ep_overlap_enabled():
        for m in moe_mixers:
            m_dev = m.up_proj.device
            m_dt = m.up_proj.dtype
            if m_dev.type == "cuda" and m_dt == torch.bfloat16:
                dispatcher = getattr(m, "dispatcher", None)
                backend = getattr(dispatcher, "backend", None)
                hidden = int(m.up_proj.shape[1])
                padded_hidden = int(getattr(backend, "_padded_hidden", hidden))
                wire_marks.append((m_dev, m_dt, int(m.top_k), padded_hidden))

    def _finalize() -> None:
        mark_nemotron_moe_warmed(
            device,
            top_k=int(top_k) if top_k is not None else None,
            readonly=True,
            fp8=is_nemotron_fp8_saved_moe_enabled(),
        )
        for m_dev, m_dt, m_topk, m_pad in set(wire_marks):
            mark_nemotron_ep_wire_warmed(m_dev, m_dt, top_k=m_topk, padded_hidden=m_pad)
        if fp8_req != "off":
            warm_sm90_blockwise_fp8(device, fp8_req)
        if nemotron_tunable_gemm_enabled():
            warm_nemotron_tunable_gemm()
        # Warm expert route-sort/permute/grouped-GEMM kernels once before Step 1 so Steps 1..25 see zero live builds.
        ep_overlap_fast = nemotron_cold_step1_opt_enabled() and nemotron_ep_overlap_enabled()
        for m in moe_mixers:
            if ep_overlap_fast and hasattr(m, "up_proj"):
                m_up = m.up_proj.to_local() if hasattr(m.up_proj, "to_local") else m.up_proj
                if m_up.device.type == "cuda":
                    warm_nemotron_ep_overlap_grouped_mm_only(m, m_up.device, dtype, int(m_up.shape[1]), int(m.top_k))
            elif hasattr(m, "_warm_expert_kernels") and not hasattr(m.up_proj, "to_local"):
                m_dev = m.up_proj.device
                if m_dev.type == "cuda":
                    warm_nemotron_expert_kernels_once(m, m_dev, dtype, int(m.up_proj.shape[1]), int(m.top_k))

    if early_active:
        register_post_wait_hook(_finalize)
        return

    if nemotron_tunable_gemm_enabled():
        wait_nemotron_tg_cuda_build(arch_tag=arch_tag)
    if need_fp8_ext:
        wait_blockwise_fp8_cuda_build(arch_tag=arch_tag)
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
        include_fp8=is_nemotron_fp8_saved_moe_enabled(),
    )
    fp8_req = nemotron_fp8_gemm_mode()
    if fp8_req != "off":
        warm_sm90_blockwise_fp8(first_param.device, fp8_req)
    if nemotron_tunable_gemm_enabled():
        warm_nemotron_tunable_gemm()
    if nemotron_ep_overlap_enabled():
        warm_nemotron_ep_overlap_model(model)
    if nemotron_sync_graph_opt_enabled() and fp8_req == "off":
        _warm_exact_chunked_ce_kernels(
            first_param.device,
            hidden_size=int(tcfg.hidden_size),
            vocab_size=int(getattr(tcfg, "vocab_size", 4096) or 4096),
            dtype=first_param.dtype if first_param.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
        )
    if mamba2_scan_pipelined_enabled():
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
