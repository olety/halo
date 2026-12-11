"""FSDP2-safe opt-in Nemotron-H fast path (``HALO_NEMOTRON_FAST_PATH``): collapsed backbone/block dispatch,
single-pass reentrant-GC retention with rank-uniform EP budgeting, 1x-BF16 Triton Mamba-2 scan, zero-copy gated
RMSNorm, single-launch BF16 Tensor-Core MoE router, linear-adjoint MoE, addmm shared MLP, and direct causal attention."""

from __future__ import annotations

import functools
import logging
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.env import env_flag, env_float, env_str, nemotron_async_precompile_enabled
from halo.kernels.gated_rms_norm import gated_rms_norm
from halo.kernels.mamba2_scan.chunk_scan import mamba2_chunk_scan
from halo.kernels.mamba2_scan.forward import resolve_kernel_config_gpu
from halo.kernels.mamba2_scan.pipelined import (
    PIPELINED_SCAN_MIN_TOKENS,
    estimate_pipelined_mamba_state_bytes,
    mamba2_scan_pipelined_enabled,
    pipelined_mamba2_conv_scan_norm,
    supports_pipelined_conv_scan_norm,
    warm_pipelined_mamba2_kernels,
)
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_h_moe import compact_adjoint_moe, mark_nemotron_moe_warmed, warm_nemotron_moe_kernels
from halo.kernels.nemotron_mamba_scan import (
    collapsed_gateless_moe_ffn,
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
    NemotronFastAttentionPolicy,
    disable_attention_checkpointing_for_single_pass,
    resolve_fast_attention_backend,
    resolve_fast_varlen_attention_backend,
    resolve_nemotron_fast_attention_policy,
    run_fast_causal_attention,
    run_fast_varlen_causal_attention,
)
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.nemotron_h_compact_moe import (
    SinglePassReplay,
    estimate_compact_layer_bytes,
    fits_single_pass_memory,
    is_nemotron_compact_moe_enabled,
    resolve_selection_bias,
    supports_single_pass_retention,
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
# Rank-uniform token floor for EP > 1 single-pass planning on variable-length 2D-masked batches so ranks whose
# unpadded lengths differ (e.g. offline GRPO rollouts) still agree on every MoE layer's retention decision.
_EP_PADDED_PLAN_FLOOR_TOKENS = 24576

# Lowercase mutable module state (conventions: UPPER_SNAKE is immutable only).
_installed_originals: dict[type, Callable] = {}
_block_plans: weakref.WeakKeyDictionary[nn.Module, tuple[int, int, _BlockPlan]] = weakref.WeakKeyDictionary()
_flash_dense_cache: dict[str, Callable | None] = {}
_non_torch_mem_cache: dict[int, int] = {}
_step_state = threading.local()
_stats: dict[str, int] = {
    "backbone_fast": 0,
    "backbone_unpad_fast": 0,
    "backbone_fallback": 0,
    "mamba_fast": 0,
    "mamba_pipelined": 0,
    "mamba_single_pass": 0,
    "moe_fast": 0,
    "moe_compact_adjoint": 0,
    "moe_grouped_fast": 0,
    "moe_single_pass": 0,
    "attention_fast": 0,
    "attention_direct_fast": 0,
    "attention_varlen_fast": 0,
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
    """Rank-uniform EP > 1 single-pass decisions for MoE layers and downstream MoE byte reserves for Mamba layers."""

    moe_keep: dict[int, bool]
    downstream_moe_reserve: dict[int, int]


@dataclass(frozen=True)
class _UnpadPlan:
    """Exact packed representation of a padded ``[B, L]`` batch whose rows each hold one contiguous attended span."""

    batch_size: int
    padded_len: int
    n_real: int
    max_seqlen: int
    flat_indices: torch.Tensor
    seq_idx: torch.Tensor
    cu_seqlens: torch.Tensor


class _UnpadTokens(torch.autograd.Function):
    """Gather attended rows ``[B, L, H] -> [1, N_real, H]`` with scatter-zero backward."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, flat_indices: torch.Tensor) -> torch.Tensor:
        ctx.orig_shape = hidden.shape
        ctx.save_for_backward(flat_indices)
        return hidden.reshape(-1, hidden.shape[-1]).index_select(0, flat_indices).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (flat_indices,) = ctx.saved_tensors
        batch_size, seq_len, hidden = ctx.orig_shape
        grad_in = grad_out.new_zeros((batch_size * seq_len, hidden))
        grad_in.index_copy_(0, flat_indices, grad_out.squeeze(0))
        return grad_in.view(batch_size, seq_len, hidden), None


class _RepadTokens(torch.autograd.Function):
    """Scatter attended rows ``[1, N_real, H] -> [B, L, H]`` (zeros at padded positions) with gather-only backward."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, flat_indices: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        ctx.save_for_backward(flat_indices)
        width = hidden.shape[-1]
        out = hidden.new_zeros((batch_size * seq_len, width))
        out.index_copy_(0, flat_indices, hidden.squeeze(0))
        return out.view(batch_size, seq_len, width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (flat_indices,) = ctx.saved_tensors
        grad_flat = grad_out.reshape(-1, grad_out.shape[-1]).index_select(0, flat_indices)
        return grad_flat.unsqueeze(0), None, None, None


def nemotron_fast_path_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_FAST_PATH`` is enabled (default off = exact base behavior)."""
    return env_flag("HALO_NEMOTRON_FAST_PATH", False)


def nemotron_unpad_padded_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_FAST_PATH`` unpads padded 2D batches into packed varlen execution (default on when
    ``HALO_NEMOTRON_FAST_PATH=1``; set ``HALO_NEMOTRON_UNPAD_PADDED=0`` to reproduce padded fallback)."""
    return env_flag("HALO_NEMOTRON_UNPAD_PADDED", True)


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


def _estimate_mamba_layer_bytes(plan: _BlockPlan, tokens: int) -> int:
    """Bytes retained by one fast-bf16 Mamba layer from Pass 1 to Pass 2."""
    nchunks = (tokens + plan.chunk_size - 1) // max(1, plan.chunk_size)
    in_dim = sum(plan.in_split)
    conv_dim = plan.in_split[1]
    # x_norm (bf16), in_proj (bf16), xbc_conv (bf16), dt_out+dA_cs (fp32), y_scan (bf16), y_norm (bf16).
    token_bytes = tokens * (2 * plan.hidden_size + 2 * in_dim + 2 * conv_dim + 8 * plan.mamba_heads + 4 * plan.d_inner)
    if (
        mamba2_scan_pipelined_enabled()
        and (_cuda_causal_conv1d_fn is None or tokens >= PIPELINED_SCAN_MIN_TOKENS)
        and supports_pipelined_conv_scan_norm(
            heads=plan.mamba_heads,
            head_dim=plan.mamba_head_dim,
            state_size=plan.ssm_state_size,
            groups=plan.mamba_groups,
            chunk_size=plan.chunk_size,
            conv_width=4,
            norm_group_size=plan.norm_group_size,
            activation=plan.activation,
            dtype=torch.bfloat16,
        )
    ):
        chunk_bytes = estimate_pipelined_mamba_state_bytes(
            plan.mamba_heads, plan.mamba_head_dim, plan.ssm_state_size, nchunks
        )
    else:
        # states (fp32) + cb (bf16).
        chunk_bytes = nchunks * (
            4 * plan.mamba_heads * plan.mamba_head_dim * plan.ssm_state_size
            + 2 * plan.mamba_groups * plan.chunk_size * plan.chunk_size
        )
    return token_bytes + chunk_bytes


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
) -> _StepRetentionPlan | None:
    """Deterministic rank-uniform single-pass plan for multi-rank EP MoE layers so all EP peers agree on whether
    each MoE layer retains Pass 1 (avoiding DeepEP recompute divergence). Returns ``None`` at ``ep_size == 1``."""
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


def _run_mamba_mixer(
    block: nn.Module,
    plan: _BlockPlan,
    x_norm: torch.Tensor,
    seq_idx: torch.Tensor | None,
    residual: torch.Tensor | None,
) -> torch.Tensor:
    mixer = block.mixer
    bs, slen, _ = x_norm.shape
    tokens = bs * slen
    proj = F.linear(x_norm, mixer.in_proj.weight) if plan.plain_in_proj else mixer.in_proj(x_norm)
    conv_w = mixer.conv1d.weight.squeeze(1)

    if (
        mamba2_scan_pipelined_enabled()
        and proj.is_cuda
        and proj.dtype == torch.bfloat16
        and (_cuda_causal_conv1d_fn is None or tokens >= PIPELINED_SCAN_MIN_TOKENS)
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
        _stats["mamba_pipelined"] += 1
        y_norm = pipelined_mamba2_conv_scan_norm(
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
            drop_states=False,
            drop_conv=False,
        )
        if residual is not None:
            if plan.plain_out_proj:
                return linear_add_residual(y_norm, mixer.out_proj.weight, residual)
            return residual + mixer.out_proj(y_norm)
        if plan.plain_out_proj:
            return F.linear(y_norm, mixer.out_proj.weight)
        return mixer.out_proj(y_norm)

    gate, xbc, dt = proj.split(plan.in_split, dim=-1)

    xbc_conv = _cuda_causal_conv1d_fn(
        xbc.transpose(1, 2),
        conv_w,
        mixer.conv1d.bias,
        seq_idx=seq_idx,
        activation=plan.activation,
    )
    x_ssm, b_ssm, c_ssm = xbc_conv.transpose(1, 2).split(plan.conv_split, dim=-1)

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
    if residual is not None:
        if plan.plain_out_proj:
            return linear_add_residual(y_norm, mixer.out_proj.weight, residual)
        return residual + mixer.out_proj(y_norm)
    if plan.plain_out_proj:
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
            extra_reserve = step_plan.downstream_moe_reserve.get(id(block), 0) if step_plan is not None else 0
            if _fits_mamba_single_pass(
                hidden_states.device, _estimate_mamba_layer_bytes(plan, tokens), extra_reserve_bytes=extra_reserve
            ):
                leaf = x_norm.detach().requires_grad_(True)
                with torch.enable_grad():
                    mixed = _run_mamba_mixer(block, plan, leaf, seq_idx, residual=None)
                slot["box"] = [leaf, mixed]
                _stats["mamba_single_pass"] += 1
                return hidden_states + mixed.detach()

    return _run_mamba_mixer(block, plan, x_norm, seq_idx, residual=hidden_states)


def _run_attention_block(
    block: nn.Module,
    plan: _BlockPlan,
    hidden_states: torch.Tensor,
    kwargs: dict,
) -> torch.Tensor | None:
    cu_q = kwargs.get("cu_seq_lens_q")
    max_q = kwargs.get("max_length_q")
    has_varlen = cu_q is not None or "cu_seq_lens_k" in kwargs or "cu_seqlens_q" in kwargs
    mixer = block.mixer
    if mixer.training and mixer.attention_dropout != 0.0:
        return None
    if not getattr(mixer, "is_causal", True):
        return None
    impl = getattr(mixer.config, "_attn_implementation", None)
    if impl != "sdpa" and impl not in _FLASH_ATTN_IMPLS:
        return None

    policy = resolve_nemotron_fast_attention_policy()
    requested_backend = policy.backend if policy.enabled else "auto"
    use_replay = (policy.recompute != "gc") if policy.enabled else _single_pass_enabled()
    effective_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else hidden_states.dtype
    deterministic = flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled()

    if has_varlen:
        if (
            cu_q is None
            or max_q is None
            or kwargs.get("cu_seq_lens_k", cu_q) is not cu_q
            or "cu_seqlens_q" in kwargs
            or hidden_states.shape[0] != 1
            or effective_dtype not in (torch.bfloat16, torch.float16)
        ):
            return None
        varlen_backend = resolve_fast_varlen_attention_backend(requested_backend)
        if varlen_backend == "none":
            return None
        bs, slen, _ = hidden_states.shape
        x_norm = _rms_norm(hidden_states, block.norm.weight, plan.norm_eps)
        if plan.plain_qkv:
            q = F.linear(x_norm, mixer.q_proj.weight).view(slen, plan.num_heads, plan.head_dim)
            k = F.linear(x_norm, mixer.k_proj.weight).view(slen, plan.num_kv_heads, plan.head_dim)
            v = F.linear(x_norm, mixer.v_proj.weight).view(slen, plan.num_kv_heads, plan.head_dim)
        else:
            q = mixer.q_proj(x_norm).reshape(slen, plan.num_heads, plan.head_dim).contiguous()
            k = mixer.k_proj(x_norm).reshape(slen, plan.num_kv_heads, plan.head_dim).contiguous()
            v = mixer.v_proj(x_norm).reshape(slen, plan.num_kv_heads, plan.head_dim).contiguous()
        _stats["attention_varlen_fast"] += 1
        attn_out = run_fast_varlen_causal_attention(
            mixer,
            q,
            k,
            v,
            cu_q,
            int(max_q),
            backend=varlen_backend,
            requested=requested_backend,
            scaling=plan.scaling,
            deterministic=deterministic,
            use_replay=use_replay,
        )
        attn_2d = attn_out.reshape(slen, plan.num_heads * plan.head_dim)
        if plan.plain_o_proj:
            return linear_add_residual(attn_2d, mixer.o_proj.weight, hidden_states)
        return hidden_states + mixer.o_proj(attn_2d.view(bs, slen, -1))

    direct_backend = resolve_fast_attention_backend(requested_backend)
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
        if mixer._use_grouped_mm and recv_x.shape[0] > 0:
            counts = mixer._require_recv_counts(recv_counts) if mixer.ep_size > 1 else None
            sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
                recv_topk_idx, recv_topk_weights, mixer.experts_per_rank, counts
            )
            if (
                input_dtype == torch.bfloat16
                and mixer.up_proj.dtype == torch.bfloat16
                and mixer.down_proj.dtype == torch.bfloat16
            ):
                _stats["moe_compact_adjoint"] += 1
                output = compact_adjoint_moe(
                    recv_x,
                    sorted_weights,
                    mixer.up_proj,
                    mixer.down_proj,
                    sorted_token_idx,
                    inv_map,
                    offs,
                    readonly_h=True,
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
        if residual is None:
            return collapsed_shared_mlp_add(x_norm, shared.up_proj.weight, shared.down_proj.weight, routed, None)
        return collapsed_shared_mlp_add(x_norm, shared.up_proj.weight, shared.down_proj.weight, residual, routed)
    mixed = routed + shared(x_norm)
    return mixed if residual is None else (residual + mixed)


def _should_retain_moe_single_pass(block: nn.Module, x_norm: torch.Tensor) -> bool:
    mixer = block.mixer
    if not (
        _single_pass_enabled() and supports_single_pass_retention(mixer) and not _fsdp_reshards_after_forward(block)
    ):
        return False
    step_plan = _active_retention_plan()
    if getattr(mixer, "ep_size", 1) > 1:
        return bool(step_plan.moe_keep.get(id(block), False)) if step_plan is not None else False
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


def _build_unpad_plan(attention_mask: torch.Tensor) -> tuple[bool, _UnpadPlan | None]:
    """Build ``_UnpadPlan`` for a 2D ``[B, L]`` mask in one 24-byte host read; device-agnostic for CPU tests."""
    batch_size, seq_len = attention_mask.shape
    if batch_size == 0 or seq_len == 0:
        return False, None

    device = attention_mask.device
    real = attention_mask.detach().ne(0)
    cols = torch.arange(seq_len, device=device, dtype=torch.int64)
    lo = torch.where(real, cols, seq_len).amin(dim=1)
    hi = torch.where(real, cols + 1, 0).amax(dim=1)
    counts = real.sum(dim=1, dtype=torch.int64)
    valid = (counts > 0) & (counts == (hi - lo))
    all_valid, n_real, max_seqlen = torch.stack([valid.all().to(torch.int64), counts.sum(), counts.amax()]).tolist()

    if n_real == batch_size * seq_len:
        return True, None
    if not all_valid or n_real <= 0 or max_seqlen <= 0:
        return False, None

    row_ids = torch.arange(batch_size, device=device, dtype=torch.int32)
    seq_idx = torch.repeat_interleave(row_ids, counts, output_size=n_real).unsqueeze(0).contiguous()
    cu_seqlens = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0)).contiguous()
    row_starts = torch.arange(batch_size, device=device, dtype=torch.int64) * seq_len + lo
    doc_starts = cu_seqlens[:-1].to(torch.int64)
    doc_idx = seq_idx[0].to(torch.int64)
    flat_indices = row_starts.index_select(0, doc_idx) + (
        torch.arange(n_real, device=device, dtype=torch.int64) - doc_starts.index_select(0, doc_idx)
    )
    return True, _UnpadPlan(
        batch_size=batch_size,
        padded_len=seq_len,
        n_real=n_real,
        max_seqlen=max_seqlen,
        flat_indices=flat_indices,
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
    )


def _analyze_attention_mask(
    attention_mask: torch.Tensor | dict | None,
    *,
    allow_unpad: bool,
) -> tuple[bool, _UnpadPlan | None]:
    """Classify ``attention_mask`` in at most one 24-byte host read:
    ``(True, None)`` when all tokens are attended (existing unpadded path),
    ``(True, _UnpadPlan)`` when padded rows each hold one contiguous attended span and ``allow_unpad`` is set,
    ``(False, None)`` when the caller must fall back to stock ``NemotronHModel.forward``."""
    if attention_mask is None:
        return True, None
    if isinstance(attention_mask, dict):
        return (
            attention_mask.get("full_attention") is None and attention_mask.get("linear_attention") is None,
            None,
        )
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        return False, None
    if not allow_unpad or not attention_mask.is_cuda:
        return bool(attention_mask.all()), None
    return _build_unpad_plan(attention_mask)


def _can_unpad_model_forward(model: nn.Module, inputs_embeds: torch.Tensor | None, kwargs: dict) -> bool:
    """Whether every block of ``model`` admits exact unpadded packed varlen execution."""
    if not nemotron_unpad_padded_enabled() or (_cuda_causal_conv1d_fn is None and not mamba2_scan_pipelined_enabled()):
        return False
    if kwargs.get("seq_idx") is not None or "cu_seq_lens_q" in kwargs or "cu_seqlens_q" in kwargs:
        return False
    impl = getattr(model.config, "_attn_implementation", None)
    if impl != "sdpa" and impl not in _FLASH_ATTN_IMPLS:
        return False
    policy = resolve_nemotron_fast_attention_policy()
    requested = policy.backend if policy.enabled else "auto"
    if resolve_fast_varlen_attention_backend(requested) == "none":
        return False
    effective_dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else (inputs_embeds.dtype if inputs_embeds is not None else model.embeddings.weight.dtype)
    )
    if effective_dtype not in (torch.bfloat16, torch.float16):
        return False
    for layer in model.layers:
        if getattr(layer, "block_type", None) == "full_attention":
            mixer = getattr(layer, "mixer", None)
            if mixer is None or not getattr(mixer, "is_causal", True):
                return False
            if model.training and getattr(mixer, "attention_dropout", 0.0) != 0.0:
                return False
    return True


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

    ref_tensor = inputs_embeds if inputs_embeds is not None else input_ids
    if not ref_tensor.is_cuda:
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

    allow_unpad = (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.ndim == 2
        and attention_mask.shape == ref_tensor.shape[:2]
        and _can_unpad_model_forward(self, inputs_embeds, kwargs)
    )
    can_fast, unpad_plan = _analyze_attention_mask(attention_mask, allow_unpad=allow_unpad)
    if not can_fast:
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

    if unpad_plan is not None:
        if inputs_embeds is None:
            flat_ids = input_ids.reshape(-1).index_select(0, unpad_plan.flat_indices).unsqueeze(0)
            hidden_states = self.embeddings(flat_ids)
        else:
            hidden_states = _UnpadTokens.apply(inputs_embeds, unpad_plan.flat_indices)
        layer_kwargs = {
            **kwargs,
            "seq_idx": unpad_plan.seq_idx,
            "cu_seq_lens_q": unpad_plan.cu_seqlens,
            "max_length_q": unpad_plan.max_seqlen,
        }
        full_attn_mask = None
        layer_position_ids = None
    else:
        hidden_states = self.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        layer_kwargs = kwargs
        layer_position_ids = position_ids
        # Packed rows without varlen cu_seq_lens need a block-diagonal mask on full_attention blocks
        # while Mamba & MoE blocks still run directly with native seq_idx isolation.
        has_varlen = "cu_seq_lens_q" in kwargs or "cu_seq_lens_k" in kwargs or "cu_seqlens_q" in kwargs
        full_attn_mask = None
        if kwargs.get("seq_idx") is not None and not has_varlen:
            if layer_position_ids is None:
                layer_position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
            full_attn_mask = nemotron_modeling.create_causal_mask(
                config=self.config,
                inputs_embeds=hidden_states,
                attention_mask=None,
                cache=None,
                position_ids=layer_position_ids,
            )

    toggled_attn = []
    step_plan = None
    if self.training and torch.is_grad_enabled():
        attn_policy = resolve_nemotron_fast_attention_policy()
        if not attn_policy.enabled:
            attn_policy = NemotronFastAttentionPolicy(
                enabled=True,
                backend="auto",
                recompute="auto" if _single_pass_enabled() else "gc",
            )
        toggled_attn = disable_attention_checkpointing_for_single_pass(self.layers, hidden_states.device, attn_policy)
        tokens = hidden_states.shape[0] * hidden_states.shape[1]
        plan_tokens = max(tokens, _EP_PADDED_PLAN_FLOOR_TOKENS) if isinstance(attention_mask, torch.Tensor) else tokens
        step_plan = build_ep_single_pass_plan(self, plan_tokens, hidden_states.shape[-1], hidden_states.device)

    _stats["backbone_fast"] += 1
    if unpad_plan is not None:
        _stats["backbone_unpad_fast"] += 1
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
                position_ids=layer_position_ids,
                cache=None,
                use_cache=False,
                **layer_kwargs,
            )
    finally:
        plans_stack.pop()
        for layer in toggled_attn:
            layer.gradient_checkpointing = True

    hidden_states = _rms_norm(hidden_states, self.norm_f.weight, _norm_eps(self.norm_f))
    if unpad_plan is not None:
        hidden_states = _RepadTokens.apply(
            hidden_states, unpad_plan.flat_indices, unpad_plan.batch_size, unpad_plan.padded_len
        )
    return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=None)


def _warm_nemotron_model_kernels_async(model: nn.Module, tcfg: object, first_param: torch.Tensor) -> None:
    """Async/parallel precompile path behind ``HALO_NEMOTRON_ASYNC_PRECOMPILE=1``: reuses the entrypoint's
    background Triton pool when active, else starts one here, and registers post-wait MoE/expert warmups."""
    device = first_param.device
    major, minor = torch.cuda.get_device_capability(device)
    sm = major * 10 + minor
    dtype = first_param.dtype if first_param.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    top_k = getattr(tcfg, "num_experts_per_tok", None)

    def _discover_moe_mixers(target: nn.Module | None) -> list[nn.Module]:
        if target is None:
            return []
        return [
            m for m in target.modules() if hasattr(m, "top_k") and hasattr(m, "up_proj") and hasattr(m, "down_proj")
        ]

    early_active = is_early_precompile_active()
    if not early_active:
        moe_mixers = _discover_moe_mixers(model)
        mixers = [m for m in model.modules() if isinstance(m, nemotron_modeling.NemotronHMamba2Mixer)]
        param_dtypes = tuple(sorted({torch.bfloat16, *(p.dtype for m in mixers for p in (m.D, m.dt_bias))}, key=str))
        ep_size = max((int(getattr(m, "ep_size", 1)) for m in moe_mixers), default=1)
        m0 = mixers[0] if mixers else None
        triton_cfg = NemotronTritonConfig(
            sm=sm,
            dtype=dtype,
            hidden_size=int(tcfg.hidden_size),
            vocab_size=int(getattr(tcfg, "vocab_size", 131072) or 131072),
            mamba_heads=int(m0.num_heads) if m0 is not None else int(getattr(tcfg, "mamba_num_heads", 64)),
            mamba_head_dim=int(m0.head_dim) if m0 is not None else int(getattr(tcfg, "mamba_head_dim", 64)),
            ssm_state_size=int(m0.ssm_state_size) if m0 is not None else int(getattr(tcfg, "ssm_state_size", 128)),
            mamba_groups=int(m0.n_groups) if m0 is not None else int(getattr(tcfg, "n_groups", 8)),
            chunk_size=int(m0.chunk_size) if m0 is not None else int(getattr(tcfg, "chunk_size", 128)),
            has_mamba=bool(mixers),
            conv_bias=bool(m0.conv1d.bias is not None)
            if m0 is not None
            else bool(getattr(tcfg, "use_conv_bias", True)),
            num_experts=getattr(tcfg, "n_routed_experts", None),
            top_k=top_k,
            norm_topk_prob=bool(getattr(tcfg, "norm_topk_prob", True)),
            has_router_bias=True,
            fast_path=True,
            compact_moe=is_nemotron_compact_moe_enabled(),
            mamba2_scan_pipelined=mamba2_scan_pipelined_enabled(),
            include_non_pipelined_fallback=True,
            ep_size=ep_size,
            gpu_key=resolve_kernel_config_gpu(device),
            param_dtypes=param_dtypes,
        )
        start_nemotron_triton_precompile(triton_cfg)

    model_ref = weakref.ref(model)

    # Resolve MoE mixers lazily at finalize time: _load_undistributed_model runs apply_ep_layers after
    # finalize_loaded_model, so eager capture misses EP layers on ep_size==1 grouped-GEMM runs.
    def _finalize() -> None:
        mark_nemotron_moe_warmed(device, top_k=int(top_k) if top_k is not None else None, readonly=True)
        for m in _discover_moe_mixers(model_ref()):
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
