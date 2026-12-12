"""Opt-in compact single-pass MoE for Nemotron-H: linear-adjoint ReLU^2, Tensor-Core router, fused shared-MLP, and
per-rank adaptive single-pass retention under reentrant gradient checkpointing (``HALO_NEMOTRON_COMPACT_MOE=1``)."""

from __future__ import annotations

import functools
import logging
import math
import threading

import torch
import torch.nn as nn
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling

from halo.env import env_flag, env_str, nemotron_async_precompile_enabled, parse_flag
from halo.kernels.blockwise_fp8_sm90 import warm_sm90_blockwise_fp8
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_h_moe import (
    RMSNORM_MAX_HIDDEN,
    compact_adjoint_moe,
    compact_relu2_mlp,
    compact_rmsnorm,
    compact_tc_router_topk,
    nemotron_fp8_gemm_mode,
    resolve_nemotron_fp8_mode,
    tc_router_linear,
    warm_nemotron_moe_fp8_kernels,
    warm_nemotron_moe_kernels,
)
from halo.kernels.nemotron_precompile import warm_nemotron_expert_kernels_once
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.nemotron_ep_overlap import (
    nemotron_ep_overlap_enabled,
    run_overlapped_ep_moe,
    supports_nemotron_ep_overlap,
    warm_nemotron_ep_overlap_model,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_nemotron_compact_moe"
EXACT_EP_PLAN_ENV = "HALO_NEMOTRON_EXACT_EP_PLAN"
COMPACT_SINGLE_PASS_ENV = "HALO_NEMOTRON_COMPACT_SINGLE_PASS"
FP8_SAVED_MOE_ENV = "HALO_NEMOTRON_FP8_SAVED_MOE"
_VALID_FP8_SAVED_MODES = frozenset({"auto", "r", "full"})
_STANDALONE_FP8_TOKEN_THRESHOLD = 24576
_ACTIVATION_PROBE = (-4.0, -1.0, 0.0, 0.5, 2.0)
# Share of total device memory usable for torch allocations before single-pass retention yields to compact recompute.
_SINGLE_PASS_BUDGET_FRACTION = 0.80
# Minimum workspace reserve for Mamba/head/backward peak above retained MoE graphs, plus per-token Mamba/head buffer.
_MIN_WORKSPACE_RESERVE_BYTES = 2 * 1024**3
_PER_TOKEN_WORKSPACE_BYTES = 260 * 1024
# Skew multiplier on expected local tokens under ep_size > 1 when budgeting per-rank single-pass retention.
_EP_SKEW_SAFETY_FACTOR = 1.25
# Skew multiplier on expected unique received rows per token under ep_size > 1 (capped at min(ep_size, top_k)).
_EP_RECV_ROWS_SKEW_FACTOR = 1.20
# Conservative token limit for deterministic standalone EP > 1 single-pass (avoids rank-local memory_allocated drift).
_STANDALONE_EP_RETAIN_MAX_TOKENS = 32768

_relu2_cache: dict[type, bool] = {}
_non_torch_cache: dict[int, int] = {}
_single_pass_local = threading.local()


def is_nemotron_compact_moe_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_COMPACT_MOE`` enables compact single-pass Nemotron-H MoE (off by default)."""
    return env_flag("HALO_NEMOTRON_COMPACT_MOE", False)


def is_nemotron_exact_ep_plan_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_EXACT_EP_PLAN`` enables exact EP8 activation/cache byte accounting (off by default)."""
    return env_flag(EXACT_EP_PLAN_ENV, False)


def is_nemotron_compact_single_pass_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_COMPACT_SINGLE_PASS`` enables lossless direct single-pass storage, Mamba state/norm/conv
    compaction, rank-symmetric EP8 planning, and auto micro-batching on ``T > 32768`` (off by default)."""
    return env_flag(COMPACT_SINGLE_PASS_ENV, False)


def resolve_nemotron_fp8_saved_moe_mode() -> str:
    """Resolved mode of ``HALO_NEMOTRON_FP8_SAVED_MOE``: ``"off"`` (default), ``"auto"``, ``"r"``, or ``"full"``."""
    raw = env_str(FP8_SAVED_MOE_ENV, "0")
    if raw is None or not raw.strip():
        return "off"
    text = raw.strip().lower()
    flag = parse_flag(text)
    if flag is False:
        return "off"
    if flag is True:
        return "auto"
    if text in _VALID_FP8_SAVED_MODES:
        return text
    return "off"


def is_nemotron_fp8_saved_moe_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_FP8_SAVED_MOE`` enables 1x128 FP8 E4M3 saved MoE activations (off by default)."""
    return resolve_nemotron_fp8_saved_moe_mode() != "off"


def _is_relu2_activation(act_fn: object) -> bool:
    """Behavioral bit-exact check that ``act_fn`` computes ``relu(x)^2``."""
    if not callable(act_fn):
        return False
    cls = type(act_fn)
    cached = _relu2_cache.get(cls)
    if cached is not None:
        return cached
    try:
        probe = torch.tensor(_ACTIVATION_PROBE, dtype=torch.float32)
        with torch.no_grad():
            got = act_fn(probe)
        expected = torch.relu(probe).square()
        matched = (
            isinstance(got, torch.Tensor)
            and got.shape == expected.shape
            and got.dtype == expected.dtype
            and torch.equal(got, expected)
        )
    except Exception:
        matched = False
    _relu2_cache[cls] = matched
    return matched


def _can_use_compact_shared_mlp(shared: nn.Module | None, x: torch.Tensor) -> bool:
    if shared is None:
        return False
    up = getattr(shared, "up_proj", None)
    down = getattr(shared, "down_proj", None)
    act = getattr(shared, "act_fn", None)
    return (
        type(up) is nn.Linear
        and type(down) is nn.Linear
        and up.bias is None
        and down.bias is None
        and up.weight.dtype == torch.bfloat16
        and down.weight.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and _is_relu2_activation(act)
    )


def supports_compact_nemotron_moe(mixer: nn.Module, hidden_states: torch.Tensor) -> bool:
    """Whether ``mixer`` is an eligible bf16 grouped-GEMM ``EPNemotronHMoELayer`` for the compact path."""
    if not (hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16):
        return False
    if not (
        getattr(mixer, "_use_grouped_mm", False)
        and hasattr(mixer, "up_proj")
        and hasattr(mixer, "down_proj")
        and hasattr(mixer, "gate")
        and hasattr(mixer, "dispatcher")
        and hasattr(mixer, "fc1_latent_proj")
        and hasattr(mixer, "fc2_latent_proj")
        and hasattr(mixer, "act_fn")
    ):
        return False
    if getattr(mixer, "expert_tp_size", 1) != 1:
        return False
    if getattr(mixer, "_lowp", None) is not None:
        return False
    if getattr(mixer, "_expert_adapters_enabled", False) and getattr(mixer, "_expert_lora_attrs", ()):
        return False
    if getattr(mixer, "fp32_experts", False) or getattr(mixer, "fp32_router", False):
        return False
    if (
        mixer.up_proj.dtype != torch.bfloat16
        or mixer.down_proj.dtype != torch.bfloat16
        or mixer.gate.weight.dtype != torch.bfloat16
    ):
        return False
    return _is_relu2_activation(mixer.act_fn)


def supports_single_pass_retention(mixer: nn.Module) -> bool:
    """Single-pass keeps ``mixer``'s autograd graph from forward to backward; unsafe only if FSDP2 shards ``mixer``."""
    ep_config = getattr(mixer, "ep_config", None)
    if ep_config is None:
        return True
    return not (getattr(ep_config, "experts_fsdp_managed", False) and getattr(ep_config, "stage_world_size", 1) > 1)


def resolve_selection_bias(mixer: nn.Module, ref: torch.Tensor) -> torch.Tensor | None:
    """Combined native + transient fp32 routing selection bias, preserving ``_selection_scores`` absence checks."""
    target = mixer._native_balancing_target()
    if target is None and mixer._native_balancing_attr and not mixer._native_slot_absence_is_legal():
        raise AttributeError(
            f"{type(mixer).__name__} declares the balancing slot '{mixer._native_balancing_attr}' as the bias its own "
            f"selection applies, but this instance carries no such tensor."
        )
    native = getattr(*target) if target is not None else None
    transient = mixer._transient_balancing_bias(ref)
    if native is not None and transient is not None:
        return native.float() + transient.float()
    if native is not None:
        return native.float()
    if transient is not None:
        return transient.float()
    return None


def _route_compact(mixer: nn.Module, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-score routing on BF16 Tensor Cores; uses sparse top-k backward when ``n_group == 1`` and replay off."""
    use_fused_topk = (
        getattr(mixer, "n_group", 1) == 1
        and getattr(mixer, "_forced_topk_indices", None) is None
        and flat.dtype == torch.bfloat16
        and mixer.gate.weight.dtype == torch.bfloat16
    )
    if use_fused_topk:
        bias = resolve_selection_bias(mixer, flat)
        return compact_tc_router_topk(
            flat,
            mixer.gate.weight,
            bias,
            top_k=mixer.top_k,
            norm_topk_prob=mixer.norm_topk_prob,
            routed_scaling_factor=mixer.routed_scaling_factor,
        )
    logits = tc_router_linear(flat, mixer.gate.weight)
    return mixer.route_tokens_to_experts(logits.float())


def estimate_ep_recv_rows_per_token(mixer: nn.Module) -> float:
    """Conservative unique received rows per local token under EP routing skew (``1.0`` at ``ep_size == 1``)."""
    ep_size = int(getattr(mixer, "ep_size", 1))
    if ep_size <= 1:
        return 1.0
    top_k = int(getattr(mixer, "top_k", 1))
    num_experts = int(getattr(mixer, "num_experts", 0))
    experts_per_rank = int(getattr(mixer, "experts_per_rank", 0))
    cap = float(min(ep_size, top_k))
    if num_experts <= 0 or experts_per_rank <= 0 or experts_per_rank > num_experts or top_k <= 0:
        return cap
    if num_experts - experts_per_rank < top_k:
        expected = float(ep_size)
    else:
        expected = float(ep_size) * (
            1.0 - math.comb(num_experts - experts_per_rank, top_k) / math.comb(num_experts, top_k)
        )
    return min(cap, expected * _EP_RECV_ROWS_SKEW_FACTOR)


def estimate_spilled_moe_layer_bytes(mixer: nn.Module, tokens: int, hidden: int) -> int:
    """Bytes retained across forward by a checkpointed (spilled) MoE layer, including DeepEP ``RecomputeScope`` caches."""
    block_input = tokens * hidden * 2
    ep_size = int(getattr(mixer, "ep_size", 1))
    if ep_size <= 1:
        return block_input
    top_k = int(getattr(mixer, "top_k", 1))
    recv_rows = estimate_ep_recv_rows_per_token(mixer) * tokens
    # RecomputeScope caches recv_x (bf16), recv_topk_idx (i64), recv_topk_weights (f32), and combined (bf16).
    deepep_cache = int(math.ceil(recv_rows * (hidden * 2 + top_k * 12))) + tokens * hidden * 2
    return block_input + deepep_cache


def estimate_compact_layer_bytes(
    mixer: nn.Module,
    tokens: int,
    hidden: int,
    *,
    exact_ep_accounting: bool = False,
    direct_no_gc: bool = False,
    fp8_saved_r: bool = False,
    fp8_saved_x: bool = False,
) -> int:
    """Conservative bytes retained by one compact MoE layer from forward to backward."""
    ep_size = getattr(mixer, "ep_size", 1)
    top_k = mixer.top_k
    inter = mixer.down_proj.shape[1]
    routed_tokens = int(tokens * top_k * (_EP_SKEW_SAFETY_FACTOR if ep_size > 1 else 1.0))
    if fp8_saved_r:
        r_groups = (inter + 127) // 128
        routed_r_bytes = routed_tokens * (inter + 4 * r_groups)
    else:
        routed_r_bytes = routed_tokens * inter * 2

    shared_attr = getattr(mixer, "_shared_expert_attr", "shared_experts")
    shared = getattr(mixer, shared_attr, None)
    shared_inter = shared.up_proj.weight.shape[0] if shared is not None and hasattr(shared, "up_proj") else 0
    if fp8_saved_r and shared_inter > 0:
        s_groups = (shared_inter + 127) // 128
        shared_r_bytes = tokens * (shared_inter + 4 * s_groups)
    else:
        shared_r_bytes = tokens * shared_inter * 2

    if direct_no_gc or exact_ep_accounting:
        router_and_sort = tokens * (top_k * 16 + 4) + routed_tokens * 12
        # Direct gc=False drops RecomputeScope combined + SinglePassReplay leaf/mixed (saves 2*2*H on EP, 1*2*H local).
        hidden_copies = 2 if direct_no_gc else (4 if ep_size > 1 else 3)
        if ep_size > 1:
            recv_rows = estimate_ep_recv_rows_per_token(mixer) * tokens
            if fp8_saved_x:
                h_groups = (hidden + 127) // 128
                recv_x_per_row = hidden + 4 * h_groups
            else:
                recv_x_per_row = hidden * 2
            ep_wire = int(math.ceil(recv_rows * (recv_x_per_row + top_k * 20))) + hidden_copies * tokens * hidden * 2
            return routed_r_bytes + shared_r_bytes + router_and_sort + ep_wire
        local_wire = hidden_copies * tokens * hidden * 2 + tokens * top_k * 8
        return routed_r_bytes + shared_r_bytes + router_and_sort + local_wire

    # leaf + (at ep_size > 1) DeepEP recv_x + scope's cached combined tensor.
    wire_copies = 3 if ep_size > 1 else 1
    wire_bytes = wire_copies * tokens * hidden * 2
    return routed_r_bytes + shared_r_bytes + wire_bytes


def fits_single_pass_memory(
    device: torch.device,
    layer_bytes: int,
    tokens: int,
    *,
    budget_fraction: float | None = None,
    extra_reserve_bytes: int = 0,
) -> bool:
    """Per-rank check whether keeping ``layer_bytes`` single-pass stays inside the GPU memory budget."""
    if device.type != "cuda":
        return True
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    total = torch.cuda.get_device_properties(dev_idx).total_memory
    allocated = torch.cuda.memory_allocated(dev_idx)
    non_torch = _non_torch_cache.get(dev_idx)
    if non_torch is None:
        free_dev, _ = torch.cuda.mem_get_info(dev_idx)
        non_torch = max(0, (total - free_dev) - torch.cuda.memory_reserved(dev_idx))
        _non_torch_cache[dev_idx] = non_torch

    workspace_reserve = max(_MIN_WORKSPACE_RESERVE_BYTES, tokens * _PER_TOKEN_WORKSPACE_BYTES)
    fraction = _SINGLE_PASS_BUDGET_FRACTION if budget_fraction is None else budget_fraction
    budget = int(total * fraction) - non_torch - workspace_reserve - extra_reserve_bytes
    return (allocated + layer_bytes) <= budget


def estimate_fp8_gemm_moe_transient_bytes(mixer: nn.Module, tokens: int, hidden: int) -> int:
    """Peak extra transient HBM allocated by ``fp8_grouped_mm_fwd_or_dgrad`` (``wq_3d``, ``aq_buf``, ``as_buf``, and
    mod-4 padded ``out_target``) for one MoE layer when ``HALO_NEMOTRON_FP8_GEMM`` is active."""
    if tokens <= 0 or hidden <= 0:
        return 0
    ep_size = int(getattr(mixer, "ep_size", 1))
    top_k = int(getattr(mixer, "top_k", 1))
    down_proj = getattr(mixer, "down_proj", None)
    if down_proj is None or len(down_proj.shape) < 2:
        return 0
    experts_per_rank = int(getattr(mixer, "experts_per_rank", down_proj.shape[0]))
    inter = int(down_proj.shape[1])
    skew = _EP_SKEW_SAFETY_FACTOR if ep_size > 1 else 1.0
    routed_rows = int(math.ceil(tokens * top_k * skew)) + 4 * experts_per_rank
    h_blocks = (hidden + 127) // 128
    i_blocks = (inter + 127) // 128
    wq_bytes = experts_per_rank * (hidden * inter + h_blocks * i_blocks * 4)
    up_peak = routed_rows * (hidden + 4 * h_blocks + 2 * inter)
    down_peak = routed_rows * (inter + 4 * i_blocks + 2 * hidden)
    return wq_bytes + max(up_peak, down_peak)


def _fits_single_pass_budget(mixer: nn.Module, normed: torch.Tensor, budget_fraction: float | None = None) -> bool:
    """Per-rank adaptive check whether keeping this MoE block single-pass stays inside the GPU memory budget."""
    tokens = normed.numel() // normed.shape[-1]
    exact = is_nemotron_exact_ep_plan_enabled()
    layer_bytes = estimate_compact_layer_bytes(mixer, tokens, normed.shape[-1], exact_ep_accounting=exact)
    fp8_req = nemotron_fp8_gemm_mode()
    fp8_extra = (
        estimate_fp8_gemm_moe_transient_bytes(mixer, tokens, normed.shape[-1])
        if (fp8_req != "off" and resolve_nemotron_fp8_mode(normed.device, fp8_req) != 0)
        else 0
    )
    return fits_single_pass_memory(
        normed.device, layer_bytes, tokens, budget_fraction=budget_fraction, extra_reserve_bytes=fp8_extra
    )


def run_compact_nemotron_moe(
    mixer: nn.Module, hidden_states: torch.Tensor, *, fp8_saved_r: bool = False, fp8_saved_x: bool = False
) -> torch.Tensor:
    """Execute one Nemotron-H EP MoE layer through the compact adjoint ReLU^2 + TC router + fused shared-MLP path."""
    orig_shape = hidden_states.shape
    flat = hidden_states.reshape(-1, orig_shape[-1])
    input_dtype = hidden_states.dtype

    warm_nemotron_moe_kernels(flat.device, mixer.top_k)
    if fp8_saved_r or fp8_saved_x:
        warm_nemotron_moe_fp8_kernels(flat.device)

    topk_indices, topk_weights = _route_compact(mixer, flat)
    experts_idx = topk_indices.long()
    weights_fp32 = topk_weights.float()

    identity_latent = isinstance(getattr(mixer, "fc1_latent_proj", None), nn.Identity) and isinstance(
        getattr(mixer, "fc2_latent_proj", None), nn.Identity
    )
    shared_attr = getattr(mixer, "_shared_expert_attr", "shared_experts")
    shared = getattr(mixer, shared_attr, None)
    shared_plain = _can_use_compact_shared_mlp(shared, hidden_states)
    if supports_nemotron_ep_overlap(
        mixer, hidden_states, identity_latent=identity_latent, shared_plain_relu2=shared_plain
    ):
        return run_overlapped_ep_moe(
            mixer,
            hidden_states,
            experts_idx,
            weights_fp32,
            residual=None,
            in_single_pass=bool(getattr(_single_pass_local, "active", False)),
        )

    lat = mixer.fc1_latent_proj(flat)
    if nemotron_async_precompile_enabled():
        warm_nemotron_expert_kernels_once(mixer, lat.device, input_dtype, lat.shape[-1], experts_idx.shape[1])
    else:
        mixer._warm_expert_kernels(lat.device, input_dtype, lat.shape[-1], experts_idx.shape[1])
    mixer._record_expert_load(experts_idx)
    if getattr(mixer, "_capture_routing", False):
        mixer._captured_routing_chunks.append(experts_idx.detach().to(torch.int16))

    lat = mixer._rank_uniform_dispatch_input(lat, weights_fp32)
    with mixer._perf("ep.dispatch"):
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = mixer.dispatcher.dispatch(
            lat, experts_idx, weights_fp32, owner=mixer
        )

    fp8_req = nemotron_fp8_gemm_mode()
    fp8_mode = (
        fp8_req
        if (
            fp8_req != "off" and input_dtype == torch.bfloat16 and resolve_nemotron_fp8_mode(flat.device, fp8_req) != 0
        )
        else "off"
    )
    with mixer._perf("ep.expert_compute"):
        if recv_x.shape[0] > 0:
            counts = mixer._require_recv_counts(recv_counts) if mixer.ep_size > 1 else None
            sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
                recv_topk_idx, recv_topk_weights, mixer.experts_per_rank, counts
            )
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
                fp8_saved_r=fp8_saved_r,
                fp8_saved_x=fp8_saved_x,
                fp8_mode=fp8_mode,
                offs_cpu=offs_cpu,
            )
        else:
            output = torch.zeros((0, recv_x.shape[-1]), device=recv_x.device, dtype=input_dtype)

    with mixer._perf("ep.combine"):
        combined = mixer.dispatcher.combine(output, recv_topk_weights, handle, owner=mixer)

    routed = mixer.fc2_latent_proj(combined).view(*orig_shape)

    shared_attr = getattr(mixer, "_shared_expert_attr", "shared_experts")
    shared = getattr(mixer, shared_attr, None)
    if shared is None:
        return routed
    if _can_use_compact_shared_mlp(shared, hidden_states):
        shared_out = compact_relu2_mlp(
            hidden_states,
            shared.up_proj.weight,
            shared.down_proj.weight,
            fp8_saved_r=fp8_saved_r,
            fp8_mode=fp8_mode,
        )
    else:
        shared_out = shared(hidden_states)
    return routed + shared_out


class SinglePassReplay(torch.autograd.Function):
    """Connects a checkpoint recompute's input to the Pass-1 compact MoE graph held in a mutable box, freeing the box
    as soon as this block's backward runs."""

    @staticmethod
    def forward(ctx, normed: torch.Tensor, box: list[torch.Tensor]) -> torch.Tensor:
        ctx.box = box
        return box[1].detach()

    @staticmethod
    def backward(ctx, grad_mixed: torch.Tensor):
        box = ctx.box
        ctx.box = None
        leaf, mixed = box[0], box[1]
        box.clear()
        if mixed.requires_grad:
            with torch.enable_grad():
                torch.autograd.backward(mixed, grad_mixed)
        grad_normed = leaf.grad
        leaf.grad = None
        del mixed, leaf
        return grad_normed, None


def _warm_model_nemotron_moe_kernels(model: nn.Module) -> None:
    """Registered load-time warm-up: compiles every compact-MoE Triton binary for each Nemotron-H MoE top_k on CUDA."""
    if nemotron_async_precompile_enabled() and env_flag("HALO_NEMOTRON_FAST_PATH", False):
        return
    seen: set[tuple[torch.device, int]] = set()
    for module in model.modules():
        if hasattr(module, "top_k") and hasattr(module, "up_proj") and hasattr(module, "down_proj"):
            device = module.up_proj.device
            if device.type == "cuda":
                seen.add((device, int(module.top_k)))
    for device, top_k in seen:
        warm_nemotron_moe_kernels(device, top_k)
        if is_nemotron_fp8_saved_moe_enabled():
            warm_nemotron_moe_fp8_kernels(device)
    fp8_req = nemotron_fp8_gemm_mode()
    if fp8_req != "off":
        for device in {d for d, _ in seen}:
            warm_sm90_blockwise_fp8(device, fp8_req)
    if nemotron_ep_overlap_enabled():
        warm_nemotron_ep_overlap_model(model)


def _apply_compact_norm(norm: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Run NemotronHRMSNorm through the fused Triton kernel when eligible; keeps FSDP2-wrapped norm modules stock."""
    if (
        type(norm) is nemotron_modeling.NemotronHRMSNorm
        and hidden_states.is_cuda
        and norm.weight.dtype == torch.bfloat16
        and hidden_states.shape[-1] <= RMSNORM_MAX_HIDDEN
    ):
        x = hidden_states if hidden_states.dtype == torch.bfloat16 else hidden_states.to(torch.bfloat16)
        return compact_rmsnorm(x, norm.weight, norm.variance_epsilon)
    return norm(hidden_states.to(dtype=norm.weight.dtype))


def install_nemotron_h_compact_moe() -> None:
    """Patch upstream ``NemotronHBlock.forward`` to route eligible MoE blocks through compact single-pass execution.
    Idempotent; no-op unless ``HALO_NEMOTRON_COMPACT_MOE=1``."""
    block_cls = nemotron_modeling.NemotronHBlock
    stock_forward = block_cls.forward
    if getattr(stock_forward, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(
        stock_forward,
        ("self", "hidden_states", "cache", "attention_mask", "position_ids", "use_cache", "kwargs"),
        "install_nemotron_h_compact_moe",
    )

    @takes_legacy_cache_names
    @functools.wraps(stock_forward)
    def forward(
        self,
        hidden_states,
        cache=None,
        attention_mask=None,
        position_ids=None,
        use_cache=False,
        **kwargs,
    ):
        if (
            self.block_type != "moe"
            or not self.training
            or not supports_compact_nemotron_moe(self.mixer, hidden_states)
        ):
            return stock_forward(
                self,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )

        residual = hidden_states
        normed = _apply_compact_norm(self.norm, hidden_states)
        scope = active_recompute_scope()

        if scope is None:
            return residual + run_compact_nemotron_moe(self.mixer, normed)

        if not scope.grad_enabled:
            return residual + run_compact_nemotron_moe(self.mixer, normed)

        slot = scope.slot(self, "compact_moe_single_pass")
        if not scope.is_recompute:
            # Reentrant checkpointing enters Pass 1 under no_grad while scope.grad_enabled is True;
            # non-reentrant checkpointing keeps grad enabled under saved_tensors_hooks, so only reentrant retains.
            if not torch.is_grad_enabled() and supports_single_pass_retention(self.mixer):
                compact_sp = is_nemotron_compact_single_pass_enabled()
                tokens = normed.numel() // normed.shape[-1]
                if compact_sp and getattr(self.mixer, "ep_size", 1) > 1:
                    total_gib = (
                        torch.cuda.get_device_properties(normed.device).total_memory / (1024**3)
                        if normed.is_cuda
                        else 0.0
                    )
                    retain = total_gib >= 70.0 and tokens <= _STANDALONE_EP_RETAIN_MAX_TOKENS
                else:
                    retain = _fits_single_pass_budget(self.mixer, normed)
                if retain:
                    fp8_mode = resolve_nemotron_fp8_saved_moe_mode()
                    use_fp8_r = fp8_mode in ("r", "full") or (
                        fp8_mode == "auto" and tokens >= _STANDALONE_FP8_TOKEN_THRESHOLD
                    )
                    use_fp8_x = fp8_mode == "full"
                    leaf = normed.detach().requires_grad_(True)
                    prev_sp = getattr(_single_pass_local, "active", False)
                    _single_pass_local.active = True
                    try:
                        with torch.enable_grad():
                            mixed = (
                                run_compact_nemotron_moe(
                                    self.mixer, leaf, fp8_saved_r=use_fp8_r, fp8_saved_x=use_fp8_x
                                )
                                if (use_fp8_r or use_fp8_x)
                                else run_compact_nemotron_moe(self.mixer, leaf)
                            )
                    finally:
                        _single_pass_local.active = prev_sp
                    slot["box"] = [leaf, mixed]
                    return residual + mixed.detach()
            return residual + run_compact_nemotron_moe(self.mixer, normed)

        box = slot.pop("box", None)
        if box is not None:
            return residual + SinglePassReplay.apply(normed, box)
        return residual + run_compact_nemotron_moe(self.mixer, normed)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(block_cls, forward)
    register_kernel_warmup(_warm_model_nemotron_moe_kernels)
    if is_global_main_process():
        logger.info(
            "Enabled HALO_NEMOTRON_COMPACT_MOE: compact single-pass Nemotron-H MoE "
            "(adjoint ReLU^2, TC router, fused shared-MLP, per-rank retention budget)"
        )
