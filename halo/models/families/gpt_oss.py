"""Host-dispatch collapse for GptOss: static resolved layer plan, single-node backbone/layer autograd,
direct FA2/FA3 dispatch and fused multi-layer router aux loss. Gated behind ``HALO_GPTOSS_FAST_PATH``
(off by default; off leaves upstream GptOss forwards untouched)."""

from __future__ import annotations

import importlib
import logging
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast

from halo.env import env_flag, gptoss_ep_placement_enabled, gptoss_fixed_step_fast_enabled
from halo.kernels.gpt_oss_aux_loss import gptoss_fused_aux_loss_enabled
from halo.kernels.gpt_oss_block import (
    ATTN_BACKEND_FA2,
    ATTN_BACKEND_FA3,
    ATTN_BACKEND_SDPA,
    GptOssAttnBlockFunction,
    GptOssAuxLossFunction,
    GptOssAuxLossV2Function,
    GptOssBackboneFunction,
    GptOssLocalLayerFunction,
    GptOssMoEGroupedFunction,
    GptOssMoEInterleavedFunction,
    GptOssRouterFunction,
    fa2_cuda_runs_on_device,
    gptoss_expert_params,
    gptoss_fast_path_mem_enabled,
    gptoss_fp8_saved_acts_enabled,
    gptoss_moe_bw_enabled,
    load_gptoss_cuda_ops,
    set_backbone_experts_collector,
)
from halo.kernels.gpt_oss_tunable_gemm import gptoss_tunable_gemm_enabled
from halo.kernels.smpo_prompt_once import PROMPT_ONCE_PLAN_KEY
from halo.models.attention.gpt_oss_sinks import has_live_attention_sinks, neutralized_sink_floor
from halo.models.attention.selection import effective_attn_implementation, flash_attention_deterministic
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.gradient_checkpointing import counts_toward_expert_load, patch_layer_forward
from halo.models.introspection.config_access import model_type_matches
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.moe.balancing import BALANCING_BIASES_ATTR, resolve_expert_load_weights
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

GPTOSS_FAST_PATH_ENV = "HALO_GPTOSS_FAST_PATH"
FAST_MOE_COUNTS_ATTR = "_halo_fast_moe_counts"
GPTOSS_EXPERT_PERM_ATTR = "_halo_gptoss_expert_perm"
GPTOSS_COACT_COLLECTOR_ATTR = "_halo_gptoss_coact_collector"

_PATCHED_ATTR = "_halo_gptoss_fast_path"
_PLAN_ATTR = "_halo_gptoss_plan"
_ROPE_CACHE_ATTR = "_halo_gptoss_rope_cache"
_ACTIVE_CALL_ATTR = "_halo_gptoss_active_call"

_stock_forwards: dict[str, Any] = {}
_stock_liger_aux_loss: Any = None
_stock_hf_aux_loss: Any = None
_pending_liger_moe_counts: tuple[int, torch.Tensor] | None = None
_warmup_registered: bool = False
_step_all_attended_mask_ref: tuple[int, int] | None = None
_active_layer_calls: dict[int, tuple[Any, dict[str, Any]]] = {}


@contextmanager
def gptoss_step_all_attended_mask(attention_mask: torch.Tensor | None, all_attended: bool):
    """Record that ``attention_mask`` is proven all-1s from host CPU metadata for the active step."""
    global _step_all_attended_mask_ref
    prev = _step_all_attended_mask_ref
    if all_attended and isinstance(attention_mask, torch.Tensor):
        _step_all_attended_mask_ref = (id(attention_mask), attention_mask._version)
    else:
        _step_all_attended_mask_ref = None
    try:
        yield
    finally:
        _step_all_attended_mask_ref = prev


def _is_known_all_attended(attention_mask: torch.Tensor | None) -> bool:
    if not gptoss_fixed_step_fast_enabled() or _step_all_attended_mask_ref is None:
        return False
    if not isinstance(attention_mask, torch.Tensor):
        return False
    ref_id, ref_ver = _step_all_attended_mask_ref
    return id(attention_mask) == ref_id and attention_mask._version == ref_ver


def gptoss_fast_path_enabled() -> bool:
    """Whether the GptOss host-dispatch collapse fast path is enabled (default off)."""
    return env_flag(GPTOSS_FAST_PATH_ENV, False)


def _can_fuse_aux_loss(gate_logits, num_experts: int, top_k: int, attention_mask: torch.Tensor | None) -> bool:
    if not (isinstance(gate_logits, tuple) and len(gate_logits) > 0):
        return False
    first = gate_logits[0]
    if not (
        isinstance(first, torch.Tensor)
        and first.ndim == 2
        and first.shape[1] == num_experts
        and first.is_cuda
        and first.dtype in (torch.bfloat16, torch.float32)
        and 0 < top_k <= num_experts <= 512
        and all(
            isinstance(t, torch.Tensor)
            and t.shape == first.shape
            and t.dtype == first.dtype
            and t.device == first.device
            for t in gate_logits
        )
    ):
        return False
    return attention_mask is None or (
        isinstance(attention_mask, torch.Tensor) and attention_mask.numel() == first.shape[0]
    )


def _fused_aux_loss_or_stock(
    stock_fn,
    gate_logits,
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
):
    global _pending_liger_moe_counts
    if gptoss_fused_aux_loss_enabled() and _can_fuse_aux_loss(gate_logits, num_experts, top_k, attention_mask):
        eff_mask = None if _is_known_all_attended(attention_mask) else attention_mask
        aux_loss, raw_counts = GptOssAuxLossV2Function.apply(num_experts, top_k, eff_mask, *gate_logits)
        _pending_liger_moe_counts = (id(gate_logits), raw_counts)
        return aux_loss
    if not gptoss_fixed_step_fast_enabled():
        _pending_liger_moe_counts = None
    assert stock_fn is not None
    return stock_fn(gate_logits, num_experts, top_k, attention_mask)


def _liger_load_balancing_loss_func(
    gate_logits,
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
):
    """Drop-in replacement for ``liger_kernel.transformers.model.gpt_oss.load_balancing_loss_func`` gated by
    ``HALO_GPTOSS_FUSED_AUX_LOSS``."""
    return _fused_aux_loss_or_stock(_stock_liger_aux_loss, gate_logits, num_experts, top_k, attention_mask)


def _hf_load_balancing_loss_func(
    gate_logits,
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
):
    """Drop-in replacement for ``transformers.models.gpt_oss.modeling_gpt_oss.load_balancing_loss_func`` gated by
    ``HALO_GPTOSS_FUSED_AUX_LOSS``."""
    return _fused_aux_loss_or_stock(_stock_hf_aux_loss, gate_logits, num_experts, top_k, attention_mask)


def _ensure_gptoss_warmup_registered() -> None:
    global _warmup_registered
    if not _warmup_registered:
        register_kernel_warmup(warm_gptoss_fast_path)
        _warmup_registered = True


def install_gptoss_fused_aux_loss() -> bool:
    """Install the fused multi-layer aux-loss hook on Liger's and transformers' GptOss modeling modules when
    ``HALO_GPTOSS_FUSED_AUX_LOSS`` is enabled. Idempotent; leaves upstream untouched when off."""
    global _stock_liger_aux_loss, _stock_hf_aux_loss
    if not gptoss_fused_aux_loss_enabled():
        return False

    installed = False
    liger_mod = sys.modules.get("liger_kernel.transformers.model.gpt_oss")
    if liger_mod is not None:
        current = getattr(liger_mod, "load_balancing_loss_func", None)
        if current is not None:
            if current is not _liger_load_balancing_loss_func:
                _stock_liger_aux_loss = current
                liger_mod.load_balancing_loss_func = _liger_load_balancing_loss_func
            installed = True

    current_hf = getattr(gpt_oss_modeling, "load_balancing_loss_func", None)
    if current_hf is not None:
        if current_hf is not _hf_load_balancing_loss_func:
            _stock_hf_aux_loss = current_hf
            gpt_oss_modeling.load_balancing_loss_func = _hf_load_balancing_loss_func
        installed = True

    if installed:
        _ensure_gptoss_warmup_registered()
    return installed


def consume_fast_moe_counts(base: nn.Module, output: Any) -> torch.Tensor | None:
    """Return batched ``[L, E]`` router counts from ``base`` (unfused fast causal-LM forward) or from the fused
    aux-loss seam handoff matching ``output.router_logits``."""
    raw_counts = getattr(base, FAST_MOE_COUNTS_ATTR, None)
    if raw_counts is not None:
        return raw_counts
    if not (gptoss_fused_aux_loss_enabled() or gptoss_fixed_step_fast_enabled()):
        return None
    global _pending_liger_moe_counts
    pending = _pending_liger_moe_counts
    if pending is None:
        return None
    router_logits = getattr(output, "router_logits", None)
    if router_logits is None and isinstance(output, dict):
        router_logits = output.get("router_logits")
    if router_logits is None or id(router_logits) != pending[0]:
        return None
    _pending_liger_moe_counts = None
    if (
        isinstance(router_logits, tuple)
        and len(router_logits) > 0
        and isinstance(router_logits[0], torch.Tensor)
        and resolve_expert_load_weights(router_logits[0]) is not None
    ):
        return None
    return pending[1]


@dataclass(frozen=True)
class _LayerSpec:
    """Static module handles and scalar metadata for one GptOss decoder layer (parameters are always read live)."""

    layer: nn.Module
    in_norm: nn.Module
    post_norm: nn.Module
    attn: nn.Module
    q_proj: nn.Linear
    k_proj: nn.Linear
    v_proj: nn.Linear
    o_proj: nn.Linear
    mlp: nn.Module
    router: nn.Module
    experts_owner: nn.Module
    eps1: float
    eps2: float
    n_qh: int
    n_kh: int
    hd: int
    softmax_scale: float
    sliding_window: int | None
    attn_backend: int
    is_ep_layer: bool
    use_grouped_mm: bool
    ep_size: int
    top_k: int
    n_local: int
    alpha: float
    limit: float


@dataclass
class _BackbonePlan:
    """Resolved per-model fast-path execution plan."""

    key: tuple
    eligible: bool
    use_single_node_backbone: bool
    attn_backend: int
    layers: tuple[_LayerSpec, ...]


def _has_hooks(module: nn.Module | None) -> bool:
    if module is None:
        return False
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    )


def _sinks_are_neutralized(attn: nn.Module) -> bool:
    sinks = getattr(attn, "sinks", None)
    if sinks is None:
        return True
    if not isinstance(sinks, torch.Tensor):
        return False
    if sinks.requires_grad:
        return False
    return not bool((sinks.detach() > neutralized_sink_floor(sinks)).any())


def _resolve_flash_backend(attn_impl: str | None) -> tuple[bool, int]:
    """Return ``(supported, attn_backend)`` for the model's resolved attention backend."""
    if attn_impl == "flash_attention_3":
        try:
            importlib.import_module("flash_attn_3._C")
            ext = load_gptoss_cuda_ops()
            if ext.has_fa3_cpp_op():
                return True, ATTN_BACKEND_FA3
        except Exception:
            return False, -1
        return False, -1
    if attn_impl == "flash_attention_2":
        if fa2_cuda_runs_on_device():
            return True, ATTN_BACKEND_FA2
        return False, -1
    if attn_impl == "sdpa":
        return True, ATTN_BACKEND_SDPA
    return False, -1


def _resolve_layer_spec(layer: nn.Module, config, attn_backend: int) -> _LayerSpec | None:
    in_norm = getattr(layer, "input_layernorm", None)
    post_norm = getattr(layer, "post_attention_layernorm", None)
    attn = getattr(layer, "self_attn", None)
    mlp = getattr(layer, "mlp", None)
    if in_norm is None or post_norm is None or attn is None or mlp is None:
        return None
    if getattr(layer, "gradient_checkpointing", False):
        return None
    if _has_hooks(in_norm) or _has_hooks(post_norm) or _has_hooks(attn) or _has_hooks(mlp):
        return None
    if getattr(attn, "attention_dropout", 0.0) and layer.training:
        return None
    if not _sinks_are_neutralized(attn):
        return None

    q_proj = getattr(attn, "q_proj", None)
    k_proj = getattr(attn, "k_proj", None)
    v_proj = getattr(attn, "v_proj", None)
    o_proj = getattr(attn, "o_proj", None)
    for proj in (q_proj, k_proj, v_proj, o_proj):
        if type(proj) is not nn.Linear or _has_hooks(proj):
            return None

    router = getattr(mlp, "router", None)
    if router is None or _has_hooks(router) or not hasattr(router, "weight"):
        return None
    if getattr(mlp, BALANCING_BIASES_ATTR, None) is not None:
        return None

    mlp_cls_name = type(mlp).__name__
    is_ep_layer = mlp_cls_name == "EPGptOssMoELayer"
    if is_ep_layer:
        if getattr(mlp, "expert_tp_size", 1) != 1:
            return None
        if getattr(mlp, "_lowp", None) is not None:
            return None
        if getattr(mlp, "_expert_lora_attrs", None):
            return None
        if getattr(mlp, "_forced_topk_indices", None) is not None:
            return None
        if getattr(mlp, "_capture_routing", False):
            return None
        if getattr(mlp, "_perf", None) is not torch.profiler.record_function:
            return None
        use_grouped_mm = bool(getattr(mlp, "_use_grouped_mm", False))
        if use_grouped_mm and not (hasattr(mlp, "gate_proj_gmm") and hasattr(mlp, "up_proj_gmm")):
            return None
        if not use_grouped_mm and not hasattr(mlp, "gate_up_proj"):
            return None
        ep_size = int(getattr(mlp, "ep_size", 1))
        top_k = int(getattr(mlp, "top_k", config.num_experts_per_tok))
        n_local = int(getattr(mlp, "experts_per_rank", config.num_local_experts))
        glu = getattr(mlp, "_gptoss_glu", None)
        if glu is None:
            return None
        alpha = float(glu.alpha)
        limit = float(glu.limit)
        experts_owner = mlp
    elif mlp_cls_name == "GptOssMLP":
        experts = getattr(mlp, "experts", None)
        if experts is None or _has_hooks(experts) or not hasattr(experts, "gate_up_proj"):
            return None
        use_grouped_mm = False
        ep_size = 1
        top_k = int(getattr(router, "top_k", config.num_experts_per_tok))
        n_local = int(getattr(experts, "num_experts", config.num_local_experts))
        alpha = float(getattr(experts, "alpha", config.swiglu_alpha))
        limit = float(getattr(experts, "limit", config.swiglu_limit))
        experts_owner = experts
    else:
        return None

    hd = int(attn.head_dim)
    n_qh = int(q_proj.out_features // hd)
    n_kh = int(k_proj.out_features // hd)
    eps1 = float(getattr(in_norm, "variance_epsilon", getattr(in_norm, "eps", config.rms_norm_eps)))
    eps2 = float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", config.rms_norm_eps)))
    sliding_window = getattr(attn, "sliding_window", None)
    return _LayerSpec(
        layer=layer,
        in_norm=in_norm,
        post_norm=post_norm,
        attn=attn,
        q_proj=q_proj,
        k_proj=k_proj,
        v_proj=v_proj,
        o_proj=o_proj,
        mlp=mlp,
        router=router,
        experts_owner=experts_owner,
        eps1=eps1,
        eps2=eps2,
        n_qh=n_qh,
        n_kh=n_kh,
        hd=hd,
        softmax_scale=float(attn.scaling),
        sliding_window=int(sliding_window) if sliding_window is not None else None,
        attn_backend=attn_backend,
        is_ep_layer=is_ep_layer,
        use_grouped_mm=use_grouped_mm,
        ep_size=ep_size,
        top_k=top_k,
        n_local=n_local,
        alpha=alpha,
        limit=limit,
    )


def _layer_has_outer_hooks(layer: nn.Module) -> bool:
    return _has_hooks(layer) or hasattr(layer, "_get_fsdp_state")


def _resolve_backbone_plan(backbone: nn.Module) -> _BackbonePlan:
    layers = backbone.layers
    config = backbone.config
    attn_impl = effective_attn_implementation(config)
    n_layers = len(layers)
    first_mlp_id = id(layers[0].mlp) if n_layers else 0
    last_mlp_id = id(layers[-1].mlp) if n_layers else 0
    first_router_hooks = (
        bool(getattr(getattr(layers[0].mlp, "router", None), "_forward_hooks", None)) if n_layers else False
    )
    has_outer_hooks = any(_layer_has_outer_hooks(layer) for layer in layers) or _has_hooks(backbone.norm)
    key = (
        n_layers,
        first_mlp_id,
        last_mlp_id,
        attn_impl,
        has_outer_hooks,
        first_router_hooks,
        bool(backbone.gradient_checkpointing),
        bool(backbone.training),
    )
    cached: _BackbonePlan | None = getattr(backbone, _PLAN_ATTR, None)
    if cached is not None and cached.key == key:
        return cached

    if n_layers == 0 or backbone.gradient_checkpointing:
        plan = _BackbonePlan(key=key, eligible=False, use_single_node_backbone=False, attn_backend=-1, layers=())
        setattr(backbone, _PLAN_ATTR, plan)
        return plan

    supported, attn_backend = _resolve_flash_backend(attn_impl)
    if not supported:
        plan = _BackbonePlan(key=key, eligible=False, use_single_node_backbone=False, attn_backend=-1, layers=())
        setattr(backbone, _PLAN_ATTR, plan)
        return plan

    specs: list[_LayerSpec] = []
    for layer in layers:
        spec = _resolve_layer_spec(layer, config, attn_backend)
        if spec is None:
            plan = _BackbonePlan(key=key, eligible=False, use_single_node_backbone=False, attn_backend=-1, layers=())
            setattr(backbone, _PLAN_ATTR, plan)
            return plan
        specs.append(spec)

    all_ep1 = all(s.ep_size == 1 for s in specs)
    use_single_node = all_ep1 and not has_outer_hooks and not _has_hooks(backbone.norm)
    plan = _BackbonePlan(
        key=key,
        eligible=True,
        use_single_node_backbone=use_single_node,
        attn_backend=attn_backend,
        layers=tuple(specs),
    )
    setattr(backbone, _PLAN_ATTR, plan)
    return plan


def _window_bounds(sliding_window: int | None, key_len: int) -> tuple[int, int]:
    if sliding_window is not None and key_len > sliding_window:
        w = sliding_window - 1
        return w, w
    return -1, -1


def _cached_sequential_rope(backbone: nn.Module, seq_len: int, hidden_states: torch.Tensor):
    """Memoize ``(cos, sin)`` for standard sequential ``position_ids = arange(S)`` on ``(S, device, dtype, inv_freq)``."""
    rotary = backbone.rotary_emb
    inv_freq = rotary.inv_freq
    key = (seq_len, hidden_states.device, hidden_states.dtype, id(inv_freq), inv_freq._version)
    cached = getattr(backbone, _ROPE_CACHE_ATTR, None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
    cos, sin = rotary(hidden_states, position_ids)
    cos = cos.contiguous()
    sin = sin.contiguous()
    setattr(backbone, _ROPE_CACHE_ATTR, (key, cos, sin))
    return cos, sin


def _extract_layer_params(spec: _LayerSpec) -> tuple[torch.Tensor | None, ...]:
    """Read live parameters (18 slots) from a layer's resolved module handles."""
    eo = spec.experts_owner
    if spec.use_grouped_mm:
        w_e0 = eo.gate_proj_gmm
        b_e0 = getattr(eo, "gate_proj_gmm_bias", None)
        w_e1 = eo.up_proj_gmm
        b_e1 = getattr(eo, "up_proj_gmm_bias", None)
    else:
        w_e0 = eo.gate_up_proj
        b_e0 = getattr(eo, "gate_up_proj_bias", None)
        w_e1 = None
        b_e1 = None
    return (
        spec.in_norm.weight,
        spec.q_proj.weight,
        spec.q_proj.bias,
        spec.k_proj.weight,
        spec.k_proj.bias,
        spec.v_proj.weight,
        spec.v_proj.bias,
        spec.o_proj.weight,
        spec.o_proj.bias,
        spec.post_norm.weight,
        spec.router.weight,
        getattr(spec.router, "bias", None),
        w_e0,
        b_e0,
        w_e1,
        b_e1,
        eo.down_proj,
        getattr(eo, "down_proj_bias", None),
    )


def _layer_meta_tuple(
    spec: _LayerSpec,
    key_len: int,
    deterministic: bool,
    trim_mem: bool = False,
    fp8_saved_acts: bool = False,
    placement_enabled: bool = False,
) -> tuple:
    wl, wr = _window_bounds(spec.sliding_window, key_len)
    expert_perm = getattr(spec.mlp, GPTOSS_EXPERT_PERM_ATTR, None) if placement_enabled else None
    coact_collector = (
        getattr(spec.mlp, GPTOSS_COACT_COLLECTOR_ATTR, None)
        if (placement_enabled and counts_toward_expert_load())
        else None
    )
    return (
        spec.eps1,
        spec.eps2,
        spec.n_qh,
        spec.n_kh,
        spec.hd,
        spec.softmax_scale,
        wl,
        wr,
        spec.attn_backend,
        deterministic,
        spec.use_grouped_mm,
        spec.top_k,
        spec.n_local,
        spec.alpha,
        spec.limit,
        trim_mem,
        fp8_saved_acts,
        expert_perm,
        coact_collector,
    )


def _run_fast_decoder_layer(spec: _LayerSpec, hidden_states: torch.Tensor, call_ctx: dict[str, Any]) -> torch.Tensor:
    """Run one GptOss decoder layer through our collapsed C++/CUDA autograd ops (preserving FSDP2/DeepEP)."""
    cos = call_ctx["cos"]
    sin = call_ctx["sin"]
    cu_q = call_ctx["cu_q"]
    cu_k = call_ctx["cu_k"]
    max_q = call_ctx["max_q"]
    max_k = call_ctx["max_k"]
    key_len = call_ctx["key_len"]
    deterministic = call_ctx["deterministic"]
    router_collector = call_ctx["router_collector"]
    trim_mem = bool(call_ctx.get("trim_mem", False))
    fp8_saved_acts = bool(call_ctx.get("fp8_saved_acts", False))
    moe_bw = call_ctx.get("moe_bw")
    tunable_gemm = call_ctx.get("tunable_gemm")
    fixed_step_fast = call_ctx.get("fixed_step_fast")
    experts_collector = call_ctx.get("experts_collector")

    params = _extract_layer_params(spec)
    geometry = (cos, sin, cu_q, cu_k, max_q, max_k)
    flags = (moe_bw, tunable_gemm, fixed_step_fast)
    if spec.ep_size == 1:
        meta = _layer_meta_tuple(
            spec, key_len, deterministic, trim_mem, fp8_saved_acts, bool(call_ctx.get("placement_enabled", False))
        )
        out, logits = GptOssLocalLayerFunction.apply(
            hidden_states, *params, *geometry, *meta, *flags, experts_collector
        )
        if router_collector is not None:
            router_collector.append(logits)
        return out

    # EP > 1 splits the layer around DeepEP dispatch and combine.
    B, S, H = hidden_states.shape
    T = B * S
    rstd2_slot: list[torch.Tensor] | None = [] if trim_mem else None
    wl, wr = _window_bounds(spec.sliding_window, key_len)
    res2, normed2 = GptOssAttnBlockFunction.apply(
        hidden_states,
        *params[:10],
        *geometry,
        spec.eps1,
        spec.eps2,
        spec.n_qh,
        spec.n_kh,
        spec.hd,
        spec.softmax_scale,
        wl,
        wr,
        spec.attn_backend,
        deterministic,
        trim_mem,
        rstd2_slot,
        *flags,
    )
    flat_n2 = normed2.view(T, H)
    recompute = (res2.detach(), rstd2_slot[0], spec.post_norm) if trim_mem else (None, None, None)
    logits, weights, experts = GptOssRouterFunction.apply(
        flat_n2, *params[10:12], spec.top_k, *recompute, fixed_step_fast, experts_collector
    )
    if router_collector is not None:
        router_collector.append(logits)

    mlp = spec.mlp
    if not mlp._expert_kernels_warmed:
        mlp._warm_expert_kernels(flat_n2.device, hidden_states.dtype, H, spec.top_k)
    flat_dispatch = mlp._rank_uniform_dispatch_input(flat_n2, weights)
    recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = mlp.dispatcher.dispatch(
        flat_dispatch, experts, weights, owner=mlp
    )
    if trim_mem:
        del normed2, flat_n2, flat_dispatch
    counts = mlp._require_recv_counts(recv_counts)
    if fixed_step_fast:
        running = 0
        offs_list: list[int] = []
        for count in counts:
            running += count
            offs_list.append(running)
        n_valid = running
        host_offs = torch.tensor(offs_list, dtype=torch.int32)
    else:
        n_valid = sum(counts)
        host_offs = torch.tensor(counts, dtype=torch.int32).cumsum_(0)
    expert_op = GptOssMoEGroupedFunction if spec.use_grouped_mm else GptOssMoEInterleavedFunction
    expert_params = gptoss_expert_params(spec.use_grouped_mm, params[12:])
    expert_out = expert_op.apply(
        recv_x,
        recv_topk_weights,
        *expert_params,
        None,
        recv_topk_idx,
        spec.alpha,
        spec.limit,
        spec.n_local,
        n_valid,
        host_offs,
        trim_mem,
        fp8_saved_acts,
        *flags,
    )
    if trim_mem:
        del recv_x
    combined = mlp.dispatcher.combine(expert_out, recv_topk_weights, handle, owner=mlp)
    return res2 + combined.view(B, S, H)


def _fast_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    use_cache: bool | None = False,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
) -> torch.Tensor:
    active = _active_layer_calls.get(id(self))
    if active is None:
        active = getattr(self, _ACTIVE_CALL_ATTR, None)
    if active is not None:
        spec, call_ctx = active
        return _run_fast_decoder_layer(spec, hidden_states, call_ctx)
    return _stock_forwards["decoder_layer"](
        self,
        hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )


def _prepare_attention_geometry(
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    kwargs: dict[str, Any],
) -> tuple[bool, torch.Tensor | None, torch.Tensor | None, int | None, int | None, int]:
    """Return ``(eligible, cu_q, cu_k, max_q, max_k, key_len)`` for fast flash attention."""
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    has_varlen = cu_q is not None and cu_k is not None and max_q is not None and max_k is not None

    if has_varlen:
        # Explicit padding mask alongside varlen kwargs stays on stock unpad path.
        if (
            attention_mask is not None
            and not _is_known_all_attended(attention_mask)
            and (attention_mask.ndim != 2 or not bool(attention_mask.all()))
        ):
            return False, None, None, None, None, seq_len
        mq = int(max_q) if torch.is_tensor(max_q) else int(max_q)
        mk = int(max_k) if torch.is_tensor(max_k) else int(max_k)
        return True, cu_q.to(torch.int32).contiguous(), cu_k.to(torch.int32).contiguous(), mq, mk, mk

    if attention_mask is not None:
        if isinstance(attention_mask, dict) or attention_mask.ndim != 2:
            return False, None, None, None, None, seq_len
        if not _is_known_all_attended(attention_mask) and not bool(attention_mask.all()):
            return False, None, None, None, None, seq_len

    # Without varlen kwargs, a custom position_ids could denote packed documents; stay on stock unless omitted.
    if position_ids is not None:
        return False, None, None, None, None, seq_len

    return True, None, None, None, None, seq_len


def _fast_model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    **kwargs,
) -> MoeModelOutputWithPast:
    global _pending_liger_moe_counts
    _pending_liger_moe_counts = None
    if (
        not gptoss_fast_path_enabled()
        or use_cache
        or cache is not None
        or kwargs.get("past_key_values") is not None
        or kwargs.get("output_hidden_states")
        or getattr(self.config, "output_hidden_states", False)
        or kwargs.get("output_attentions")
        or getattr(self.config, "output_attentions", False)
        or TREE_ATTENTION_KEY in kwargs
        or PROMPT_ONCE_PLAN_KEY in kwargs
        or resolve_expert_load_weights(input_ids if input_ids is not None else inputs_embeds) is not None
        or (input_ids is None) == (inputs_embeds is None)
    ):
        return _stock_forwards["model"](
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    plan = _resolve_backbone_plan(self)
    if not plan.eligible:
        return _stock_forwards["model"](
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    if not inputs_embeds.is_cuda or inputs_embeds.dtype != torch.bfloat16:
        return _stock_forwards["model"](
            self,
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    B, S, _H = inputs_embeds.shape
    geom_ok, cu_q, cu_k, max_q, max_k, key_len = _prepare_attention_geometry(
        attention_mask, position_ids, B, S, kwargs
    )
    if not geom_ok or (plan.attn_backend == ATTN_BACKEND_SDPA and cu_q is not None):
        return _stock_forwards["model"](
            self,
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    output_router_logits = kwargs.get("output_router_logits")
    if output_router_logits is None:
        output_router_logits = bool(getattr(self.config, "output_router_logits", False))

    if position_ids is None:
        cos, sin = _cached_sequential_rope(self, S, inputs_embeds)
    else:
        cos, sin = self.rotary_emb(inputs_embeds, position_ids)
        cos = cos.contiguous()
        sin = sin.contiguous()

    deterministic = flash_attention_deterministic()
    trim_mem = gptoss_fast_path_mem_enabled()
    fp8_saved_acts = gptoss_fp8_saved_acts_enabled() and torch.is_grad_enabled()
    placement_enabled = gptoss_ep_placement_enabled()
    fixed_step_fast = gptoss_fixed_step_fast_enabled()
    num_experts = int(getattr(self.config, "num_local_experts", 0))
    collect_experts = (
        fixed_step_fast
        and bool(output_router_logits)
        and not gptoss_fused_aux_loss_enabled()
        and self.training
        and counts_toward_expert_load()
        and 0 < num_experts <= 512
    )
    experts_collector: list[torch.Tensor] | None = [] if collect_experts else None

    if plan.use_single_node_backbone:
        layer_metas = tuple(
            _layer_meta_tuple(spec, key_len, deterministic, trim_mem, fp8_saved_acts, placement_enabled)
            for spec in plan.layers
        )
        flat_params: list[torch.Tensor | None] = []
        for spec in plan.layers:
            flat_params.extend(_extract_layer_params(spec))
        norm_eps = float(getattr(self.norm, "variance_epsilon", getattr(self.norm, "eps", self.config.rms_norm_eps)))
        prev_collector = set_backbone_experts_collector(experts_collector) if collect_experts else None
        try:
            outs = GptOssBackboneFunction.apply(
                inputs_embeds,
                cos,
                sin,
                cu_q,
                cu_k,
                max_q,
                max_k,
                layer_metas,
                norm_eps,
                bool(output_router_logits),
                self.norm.weight,
                *flat_params,
            )
        finally:
            if collect_experts:
                set_backbone_experts_collector(prev_collector)
        hidden_states = outs[0]
        router_logits = outs[1:] if output_router_logits else None
        if experts_collector and router_logits is not None and len(experts_collector) == len(plan.layers):
            ext = load_gptoss_cuda_ops()
            _pending_liger_moe_counts = (
                id(router_logits),
                ext.batched_expert_bincount(experts_collector, num_experts),
            )
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
            router_logits=router_logits,
        )

    moe_bw: bool | None = None
    tunable_gemm: bool | None = None
    if fixed_step_fast:
        moe_bw = gptoss_moe_bw_enabled()
        tunable_gemm = gptoss_tunable_gemm_enabled()
        ext = load_gptoss_cuda_ops()
        ext.set_moe_bw_enabled(moe_bw)
        ext.set_tunable_gemm_enabled(tunable_gemm)
        ext.set_fixed_step_fast_enabled(True)

    router_collector: list[torch.Tensor] | None = [] if output_router_logits else None
    call_ctx = {
        "cos": cos,
        "sin": sin,
        "cu_q": cu_q,
        "cu_k": cu_k,
        "max_q": max_q,
        "max_k": max_k,
        "key_len": key_len,
        "deterministic": deterministic,
        "router_collector": router_collector,
        "trim_mem": trim_mem,
        "fp8_saved_acts": fp8_saved_acts,
        "placement_enabled": placement_enabled,
        "moe_bw": moe_bw,
        "tunable_gemm": tunable_gemm,
        "fixed_step_fast": fixed_step_fast if fixed_step_fast else None,
        "experts_collector": experts_collector,
    }
    hidden_states = inputs_embeds
    if fixed_step_fast:
        try:
            for spec in plan.layers:
                lid = id(spec.layer)
                _active_layer_calls[lid] = (spec, call_ctx)
                hidden_states = spec.layer(hidden_states)
                _active_layer_calls.pop(lid, None)
        finally:
            for spec in plan.layers:
                _active_layer_calls.pop(id(spec.layer), None)
    else:
        try:
            for spec in plan.layers:
                setattr(spec.layer, _ACTIVE_CALL_ATTR, (spec, call_ctx))
                hidden_states = spec.layer(hidden_states)
                delattr(spec.layer, _ACTIVE_CALL_ATTR)
        finally:
            for spec in plan.layers:
                if hasattr(spec.layer, _ACTIVE_CALL_ATTR):
                    delattr(spec.layer, _ACTIVE_CALL_ATTR)

    hidden_states = self.norm(hidden_states)
    router_logits = tuple(router_collector) if router_collector is not None else None
    if experts_collector and router_logits is not None and len(experts_collector) == len(plan.layers):
        ext = load_gptoss_cuda_ops()
        _pending_liger_moe_counts = (id(router_logits), ext.batched_expert_bincount(experts_collector, num_experts))
    return MoeModelOutputWithPast(
        last_hidden_state=hidden_states,
        cache=cache,
        router_logits=router_logits,
    )


def _fast_causal_lm_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    output_router_logits: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    **kwargs,
) -> MoeCausalLMOutputWithPast:
    if (
        not gptoss_fast_path_enabled()
        or use_cache
        or cache is not None
        or kwargs.get("past_key_values") is not None
        or kwargs.get("return_dict") is False
        or has_live_attention_sinks(self)
    ):
        setattr(self, FAST_MOE_COUNTS_ATTR, None)
        return _stock_forwards["causal_lm"](
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    output_router_logits = (
        output_router_logits if output_router_logits is not None else self.config.output_router_logits
    )

    outputs: MoeModelOutputWithPast = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_router_logits=output_router_logits,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    if isinstance(logits_to_keep, int):
        if logits_to_keep > 0:
            hidden_states = hidden_states[:, -logits_to_keep:, :]
    else:
        hidden_states = hidden_states[:, logits_to_keep, :]
    logits = self.lm_head(hidden_states)

    loss = None
    if labels is not None:
        loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)

    aux_loss = None
    raw_counts = None
    if output_router_logits and outputs.router_logits:
        rl = outputs.router_logits
        can_fuse_aux = (
            isinstance(rl, tuple)
            and len(rl) > 0
            and rl[0].is_cuda
            and rl[0].dtype in (torch.bfloat16, torch.float32)
            and self.num_experts <= 512
            and all(t.shape == rl[0].shape and t.dtype == rl[0].dtype and t.device == rl[0].device for t in rl)
        )
        if can_fuse_aux:
            aux_fn = GptOssAuxLossV2Function if gptoss_fused_aux_loss_enabled() else GptOssAuxLossFunction
            aux_loss, raw_counts = aux_fn.apply(self.num_experts, self.num_experts_per_tok, attention_mask, *rl)
        else:
            aux_loss = gpt_oss_modeling.load_balancing_loss_func(
                rl, self.num_experts, self.num_experts_per_tok, attention_mask
            )
        if labels is not None:
            loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

    setattr(self, FAST_MOE_COUNTS_ATTR, raw_counts)
    return MoeCausalLMOutputWithPast(
        loss=loss,
        aux_loss=aux_loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
    )


def warm_gptoss_fast_path(model: nn.Module) -> None:
    """Compile and load the GptOss C++/CUDA extension at load time when the fast path or fused aux loss is active."""
    if not (gptoss_fast_path_enabled() or gptoss_fused_aux_loss_enabled()):
        return
    if not model_type_matches(getattr(model, "config", None), "gpt_oss"):
        return
    if not torch.cuda.is_available():
        return
    try:
        load_gptoss_cuda_ops()
        if is_global_main_process():
            logger.info("GptOss fast-path C++/CUDA kernels loaded and warmed.")
    except Exception as err:
        logger.warning(f"GptOss fast-path C++/CUDA warmup failed (will fall back if needed): {err}")


def apply_gptoss_patches() -> bool:
    """Install the GptOss host-dispatch collapse and fused aux-loss patches when their switches are on. Idempotent."""
    aux_installed = install_gptoss_fused_aux_loss()
    if not gptoss_fast_path_enabled():
        return aux_installed

    model_cls = gpt_oss_modeling.GptOssModel
    layer_cls = gpt_oss_modeling.GptOssDecoderLayer
    causal_cls = gpt_oss_modeling.GptOssForCausalLM

    if getattr(causal_cls.forward, _PATCHED_ATTR, False):
        return aux_installed

    verify_upstream_parameters(
        layer_cls.forward,
        (
            "self",
            "hidden_states",
            "attention_mask",
            "position_ids",
            "cache",
            "use_cache",
            "position_embeddings",
            "kwargs",
        ),
        patch="apply_gptoss_patches",
    )
    verify_upstream_parameters(
        model_cls.forward,
        ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
        patch="apply_gptoss_patches",
    )
    verify_upstream_parameters(
        causal_cls.forward,
        (
            "self",
            "input_ids",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "output_router_logits",
            "logits_to_keep",
            "kwargs",
        ),
        patch="apply_gptoss_patches",
    )

    _stock_forwards["decoder_layer"] = layer_cls.forward
    _stock_forwards["model"] = model_cls.forward
    _stock_forwards["causal_lm"] = causal_cls.forward

    setattr(_fast_decoder_layer_forward, _PATCHED_ATTR, True)
    setattr(_fast_model_forward, _PATCHED_ATTR, True)
    setattr(_fast_causal_lm_forward, _PATCHED_ATTR, True)

    patch_layer_forward(layer_cls, _fast_decoder_layer_forward)
    patch_layer_forward(model_cls, _fast_model_forward)
    patch_layer_forward(causal_cls, _fast_causal_lm_forward)
    _ensure_gptoss_warmup_registered()

    if is_global_main_process():
        logger.info("Enabled GptOss host-dispatch collapse fast path (HALO_GPTOSS_FAST_PATH=1)")
    return True
