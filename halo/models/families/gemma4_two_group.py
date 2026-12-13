"""Gemma 4 SMPO two-group rectangular attention + flat expert stream (``HALO_GEMMA4_SMPO_TWO_GROUP``).

Unpads text-only SMPO batches into one group-ordered flat token stream ``[1, T_real]`` for embeddings, projections,
norms, dense MLP, router, DeepEP dispatch/combine and routed MoE experts, while running causal/sliding attention over
up to two length-bucketed rectangular groups without 4D padding masks."""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from torch.nn.attention import SDPBackend, sdpa_kernel

from halo.env import gemma4_smpo_two_group_enabled
from halo.kernels.two_group_sdpa import (
    block_window_attention_bnsd,
    gather_two_group_output,
    qkv_norm_rope_scatter_two_group,
    warm_two_group_sdpa_kernels,
)
from halo.models.attention.flash_sliding import (
    resolve_flash_sliding_kernels,
    supports_flash_sliding_shape,
)
from halo.models.attention.selection import FLASH_MAX_HEAD_DIM, flash_attention_deterministic
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_gemma4_two_group"
# Require at least an 8% weighted attention cost reduction to split into two groups instead of one.
_TWO_GROUP_SPLIT_THRESHOLD = 0.92
_MAX_GLOBAL_BLOCK_HEAD_DIM = 1024

_prev_decoder_layer_forward: list[Any] = []
_warmed_fa_specs: set[tuple[int, torch.dtype, int, int, int, int, float]] = set()
_two_group_stats: dict[str, int] = {
    "layer_calls": 0,
    "fa3_group_calls": 0,
    "block_group_calls": 0,
    "sdpa_group_calls": 0,
}


def get_gemma4_two_group_stats() -> dict[str, int]:
    """Return a snapshot of two-group execution counters for tests and diagnostics."""
    return dict(_two_group_stats)


def reset_gemma4_two_group_stats() -> None:
    """Zero two-group execution counters."""
    for key in _two_group_stats:
        _two_group_stats[key] = 0


@dataclass(frozen=True)
class TwoGroupAttentionPlan:
    """Per-step layout mapping flat real tokens ``[0..t_real-1]`` to one or two left-aligned rectangular groups.

    Passed as the per-layer-type value inside ``attention_mask={"full_attention": plan, "sliding_attention": plan}``
    so ``Gemma4Model`` and ``Gemma4TextModel`` skip 4D dense mask construction and ``torch.utils.checkpoint`` replays
    the exact same plan in backward recompute.
    """

    b0: int
    s0: int
    b1: int
    s1: int
    t_real: int
    ordered_orig_rows: tuple[int, ...]
    slot_to_flat_0: torch.Tensor
    slot_to_flat_1: torch.Tensor
    flat_to_slot: torch.Tensor
    sliding_masks: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict, hash=False, compare=False)

    def cached_sliding_mask(self, seq_len: int, window: int, device: torch.device) -> torch.Tensor:
        """Broadcast ``[1, 1, S, S]`` causal-sliding mask built at most once per step per ``(seq_len, window)``."""
        key = (seq_len, window)
        mask = self.sliding_masks.get(key)
        if mask is None:
            pos = torch.arange(seq_len, device=device)
            mask = ((pos[None, :] <= pos[:, None]) & ((pos[:, None] - pos[None, :]) < window))[None, None]
            self.sliding_masks[key] = mask
        return mask


def _group_attn_cost(
    b: int,
    s: int,
    *,
    num_sliding: int,
    head_dim_sliding: int,
    sliding_window: int,
    num_global: int,
    head_dim_global: int,
) -> float:
    w = min(s, sliding_window) if sliding_window > 0 else s
    slide_area = s * w - 0.5 * w * w
    global_area = 0.5 * s * s
    return float(b) * (num_sliding * head_dim_sliding * slide_area + num_global * head_dim_global * global_area)


def _model_layer_geometry(model_config) -> tuple[int, int, int, int, int]:
    """Extract ``(num_sliding, head_dim_sliding, sliding_window, num_global, head_dim_global)`` from a Gemma 4 config."""
    tcfg = text_config(model_config)
    layer_types = getattr(tcfg, "layer_types", None) or ()
    per_layer = getattr(tcfg, "per_layer_config", None)
    num_sliding = 0
    num_global = 0
    head_dim_sliding = 256
    head_dim_global = 512
    for idx, lt in enumerate(layer_types):
        if per_layer is not None and idx < len(per_layer):
            hd = int(getattr(per_layer[idx], "head_dim", 256) or 256)
        else:
            hd = int(tcfg.__dict__.get("head_dim", 256) or 256)
        if lt == "sliding_attention":
            num_sliding += 1
            head_dim_sliding = hd
        else:
            num_global += 1
            head_dim_global = hd
    if num_sliding == 0 and num_global == 0:
        num_layers = int(getattr(tcfg, "num_hidden_layers", 1) or 1)
        num_sliding, num_global = max(num_layers - 1, 0), 1
        head_dim_sliding = int(tcfg.__dict__.get("head_dim", 256) or 256)
        head_dim_global = int(tcfg.__dict__.get("global_head_dim", head_dim_sliding) or head_dim_sliding)
    sliding_window = int(getattr(tcfg, "sliding_window", 1024) or 0)
    return num_sliding, head_dim_sliding, sliding_window, num_global, head_dim_global


def partition_rows_two_groups(
    row_lengths: Sequence[tuple[int, int]],
    *,
    num_sliding: int = 25,
    head_dim_sliding: int = 256,
    sliding_window: int = 1024,
    num_global: int = 5,
    head_dim_global: int = 512,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Partition non-empty ``(orig_row_idx, length)`` rows into one or two length-sorted rectangular groups minimizing
    Gemma 4's weighted sliding + global attention work."""
    nonempty = sorted(((int(r), int(ln)) for r, ln in row_lengths if ln > 0), key=lambda pair: (pair[1], pair[0]))
    if not nonempty:
        return (), ()
    n = len(nonempty)
    if n == 1 or nonempty[0][1] == nonempty[-1][1]:
        return tuple(nonempty), ()

    cost_kwargs = {
        "num_sliding": num_sliding,
        "head_dim_sliding": head_dim_sliding,
        "sliding_window": sliding_window,
        "num_global": num_global,
        "head_dim_global": head_dim_global,
    }
    single_cost = _group_attn_cost(n, nonempty[-1][1], **cost_kwargs)
    best_cost = single_cost
    best_split = 0
    for k in range(1, n):
        c2 = _group_attn_cost(k, nonempty[k - 1][1], **cost_kwargs) + _group_attn_cost(
            n - k, nonempty[-1][1], **cost_kwargs
        )
        if c2 < best_cost:
            best_cost = c2
            best_split = k

    if best_split > 0 and best_cost < _TWO_GROUP_SPLIT_THRESHOLD * single_cost:
        return tuple(nonempty[:best_split]), tuple(nonempty[best_split:])
    return tuple(nonempty), ()


def build_two_group_plan(
    row_lengths: Sequence[tuple[int, int]],
    *,
    model_config,
    device: torch.device,
) -> tuple[TwoGroupAttentionPlan, dict[int, int]] | None:
    """Build a :class:`TwoGroupAttentionPlan` and ``{orig_row_idx: flat_start_offset}`` in group order."""
    num_sliding, d_slide, window, num_global, d_global = _model_layer_geometry(model_config)
    g0, g1 = partition_rows_two_groups(
        row_lengths,
        num_sliding=num_sliding,
        head_dim_sliding=d_slide,
        sliding_window=window,
        num_global=num_global,
        head_dim_global=d_global,
    )
    if not g0:
        return None

    b0 = len(g0)
    s0 = max(ln for _, ln in g0)
    b1 = len(g1)
    s1 = max(ln for _, ln in g1) if g1 else 0
    n_slots_0 = b0 * s0

    slot_to_flat_0_list = [-1] * n_slots_0
    slot_to_flat_1_list = [-1] * (b1 * s1)
    flat_to_slot_list: list[int] = []
    row_flat_starts: dict[int, int] = {}

    offset = 0
    for group, width, slots, base in ((g0, s0, slot_to_flat_0_list, 0), (g1, s1, slot_to_flat_1_list, n_slots_0)):
        for row, (original, length) in enumerate(group):
            row_flat_starts[original] = offset
            start = row * width
            slots[start : start + length] = range(offset, offset + length)
            flat_to_slot_list.extend(range(base + start, base + start + length))
            offset += length

    slot_to_flat_0 = torch.tensor(slot_to_flat_0_list, dtype=torch.int32).to(device, non_blocking=True)
    slot_to_flat_1 = torch.tensor(slot_to_flat_1_list, dtype=torch.int32).to(device, non_blocking=True)
    flat_to_slot = torch.tensor(flat_to_slot_list, dtype=torch.int32).to(device, non_blocking=True)

    plan = TwoGroupAttentionPlan(
        b0=b0,
        s0=s0,
        b1=b1,
        s1=s1,
        t_real=offset,
        ordered_orig_rows=tuple(row_flat_starts),
        slot_to_flat_0=slot_to_flat_0,
        slot_to_flat_1=slot_to_flat_1,
        flat_to_slot=flat_to_slot,
    )
    return plan, row_flat_starts


def is_gemma4_two_group_eligible(model: nn.Module) -> bool:
    """Whether ``model`` is a Gemma 4 MoE model eligible for two-group rectangular SMPO execution."""
    config = getattr(model, "config", None)
    if config is None or not model_type_matches(config, "gemma4"):
        return False
    tcfg = text_config(config)
    if not getattr(tcfg, "enable_moe_block", False):
        return False
    if getattr(tcfg, "hidden_size_per_layer_input", 0) or getattr(tcfg, "num_kv_shared_layers", 0):
        return False
    return getattr(tcfg, "use_bidirectional_attention", None) != "all"


def _has_hooks(module: nn.Module | None) -> bool:
    if module is None:
        return False
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    )


def _apply_gemma4_rms_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run ``Gemma4RMSNorm`` via torch's fused ``F.rms_norm`` (zero FP32 activation temp) when hook-free."""
    if type(norm) is gemma4_modeling.Gemma4RMSNorm and not _has_hooks(norm):
        weight = norm.weight if getattr(norm, "with_scale", True) else None
        if weight is None or (not hasattr(weight, "_local_tensor") and weight.dtype == x.dtype):
            return F.rms_norm(x, (x.shape[-1],), weight, float(norm.eps))
    return norm(x)


def _fast_router_forward(router: nn.Module, h2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ``Gemma4TextRouter`` with fused ``F.rms_norm`` when hook-free, preserving exact top-k math."""
    if type(router) is gemma4_modeling.Gemma4TextRouter and not _has_hooks(router) and not _has_hooks(router.norm):
        normed = F.rms_norm(h2d, (h2d.shape[-1],), None, float(router.eps))
        scaled = normed * router.scale * router.scalar_root_size
        expert_scores = router.proj(scaled)
        router_probs = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_index = torch.topk(router_probs, k=router.config.top_k_experts, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * router.per_expert_scale[top_k_index]
        return router_probs, top_k_weights, top_k_index
    return router(h2d)


def _resolve_attn_mode(
    attn: nn.Module,
    plan: TwoGroupAttentionPlan,
    *,
    dtype: torch.dtype,
    device: torch.device,
    dropout_p: float,
) -> tuple[str, Any]:
    """Select ``(mode, dense_fa_fn)`` for this layer:
    - ``"fa3"`` (``BSND``): direct precompiled Hopper FA3 on sliding layers ``D <= 256``
    - ``"block"`` (``BNSD``): L2-tiled blockwise causal/sliding attention on CUDA bf16/fp16 (global ``D=512`` or
      non-FA3 sliding ``S > W``)
    - ``"sdpa"`` (``BNSD``): stock rectangular causal/sliding SDPA (CPU, fp32, dropout, or short sliding ``S <= W``)
    """
    hd = int(attn.head_dim)
    window = int(attn.sliding_window) if (getattr(attn, "is_sliding", False) and attn.sliding_window) else 0
    max_s = max(plan.s0, plan.s1)
    if (
        device.type == "cuda"
        and dropout_p == 0.0
        and dtype in (torch.bfloat16, torch.float16)
        and window > 0
        and hd <= FLASH_MAX_HEAD_DIM
        and max_s > 1
    ):
        kernels = resolve_flash_sliding_kernels(device)
        if kernels is not None:
            _, dense_fn, _ = kernels
            s0_ok = plan.s0 <= 1 or supports_flash_sliding_shape(
                device, head_dim=hd, v_head_dim=hd, seq_len=plan.s0, window=window
            )
            s1_ok = (
                plan.b1 == 0
                or plan.s1 <= 1
                or supports_flash_sliding_shape(device, head_dim=hd, v_head_dim=hd, seq_len=plan.s1, window=window)
            )
            if s0_ok and s1_ok:
                return "fa3", dense_fn
    if (
        device.type == "cuda"
        and dropout_p == 0.0
        and dtype in (torch.bfloat16, torch.float16)
        and hd <= _MAX_GLOBAL_BLOCK_HEAD_DIM
        and (hd > FLASH_MAX_HEAD_DIM or (window > 0 and max_s > window))
    ):
        return "block", None
    return "sdpa", None


def _run_one_group_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    seq_len: int,
    window: int,
    scale: float,
    dropout_p: float,
    mode: str,
    dense_fa_fn: Any,
    plan: TwoGroupAttentionPlan,
    deterministic: bool,
) -> torch.Tensor:
    if mode == "fa3":
        _two_group_stats["fa3_group_calls"] += 1
        win = (-1, -1) if (window <= 0 or seq_len <= window) else (window - 1, 0)
        with torch.autocast(q.device.type, enabled=False):
            return dense_fa_fn(
                q,
                k,
                v,
                softmax_scale=scale,
                causal=True,
                window_size=win,
                deterministic=deterministic,
            )

    if mode == "block":
        _two_group_stats["block_group_calls"] += 1
        return block_window_attention_bnsd(q, k, v, scale, window=window)

    _two_group_stats["sdpa_group_calls"] += 1
    rep = q.shape[1] // k.shape[1]
    k_rep = k if rep == 1 else k.repeat_interleave(rep, dim=1)
    v_rep = v if rep == 1 else v.repeat_interleave(rep, dim=1)
    mask = plan.cached_sliding_mask(seq_len, window, q.device) if (window > 0 and seq_len > window) else None
    is_causal = mask is None and seq_len > 1
    if q.is_cuda and not torch.backends.cuda.flash_sdp_enabled() and torch.backends.cuda.mem_efficient_sdp_enabled():
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            return F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
            )
    return F.scaled_dot_product_attention(
        q, k_rep, v_rep, attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
    )


def _run_two_group_decoder_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    plan: TwoGroupAttentionPlan,
) -> torch.Tensor:
    _two_group_stats["layer_calls"] += 1
    t_real = plan.t_real
    hidden_size = hidden_states.shape[-1]
    h2d = hidden_states.reshape(t_real, hidden_size)

    # 1. Input norm + flat QKV projections
    normed_in = _apply_gemma4_rms_norm(layer.input_layernorm, h2d)
    attn = layer.self_attn
    hd = int(attn.head_dim)
    q_raw = attn.q_proj(normed_in).view(t_real, -1, hd)
    k_raw = attn.k_proj(normed_in).view(t_real, -1, hd)
    v_raw = attn.v_proj(normed_in).view(t_real, -1, hd) if attn.v_proj is not None else None

    cos, sin = position_embeddings
    cos_2d = cos.reshape(t_real, hd)
    sin_2d = sin.reshape(t_real, hd)

    dropout_p = float(attn.attention_dropout) if layer.training else 0.0
    mode, dense_fa_fn = _resolve_attn_mode(attn, plan, dtype=q_raw.dtype, device=q_raw.device, dropout_p=dropout_p)
    is_bsnd = mode == "fa3"

    eps_q = float(attn.q_norm.eps)
    eps_k = float(attn.k_norm.eps)
    eps_v = float(attn.v_norm.eps)
    q0, k0, v0, q1, k1, v1 = qkv_norm_rope_scatter_two_group(
        q_raw,
        k_raw,
        v_raw,
        attn.q_norm.weight,
        attn.k_norm.weight,
        cos_2d,
        sin_2d,
        eps_q=eps_q,
        eps_k=eps_k,
        eps_v=eps_v,
        b0=plan.b0,
        s0=plan.s0,
        b1=plan.b1,
        s1=plan.s1,
        slot_to_flat_0=plan.slot_to_flat_0,
        slot_to_flat_1=plan.slot_to_flat_1,
        flat_to_slot=plan.flat_to_slot,
        is_bsnd=is_bsnd,
    )

    # 2. Two-group rectangular causal/sliding attention (zero 4D padding masks)
    window = int(attn.sliding_window) if (getattr(attn, "is_sliding", False) and attn.sliding_window) else 0
    scale = float(attn.scaling)
    deterministic = bool(flash_attention_deterministic()) if mode == "fa3" else False
    o0 = _run_one_group_attention(
        q0,
        k0,
        v0,
        seq_len=plan.s0,
        window=window,
        scale=scale,
        dropout_p=dropout_p,
        mode=mode,
        dense_fa_fn=dense_fa_fn,
        plan=plan,
        deterministic=deterministic,
    )
    o1 = (
        _run_one_group_attention(
            q1,
            k1,
            v1,
            seq_len=plan.s1,
            window=window,
            scale=scale,
            dropout_p=dropout_p,
            mode=mode,
            dense_fa_fn=dense_fa_fn,
            plan=plan,
            deterministic=deterministic,
        )
        if (plan.b1 > 0 and q1 is not None and k1 is not None and v1 is not None)
        else None
    )

    # 3. Gather real tokens back to flat [T_real, H_q * D] + o_proj + post-attention norm & residual
    attn_flat = gather_two_group_output(
        o0,
        o1,
        b0=plan.b0,
        s0=plan.s0,
        b1=plan.b1,
        s1=plan.s1,
        slot_to_flat_0=plan.slot_to_flat_0,
        slot_to_flat_1=plan.slot_to_flat_1,
        flat_to_slot=plan.flat_to_slot,
        t_real=t_real,
        is_bsnd=is_bsnd,
    )
    o_out = attn.o_proj(attn_flat)
    h_mid = h2d + _apply_gemma4_rms_norm(layer.post_attention_layernorm, o_out)

    # 4. Flat Dense MLP + Flat Router + ONE Flat Expert Stream + Post-FF
    x_dense = _apply_gemma4_rms_norm(layer.pre_feedforward_layernorm, h_mid)
    _, top_k_weights, top_k_index = _fast_router_forward(layer.router, h_mid)
    x_moe = _apply_gemma4_rms_norm(layer.pre_feedforward_layernorm_2, h_mid)

    mlp_out = layer.mlp(x_dense)
    h1 = _apply_gemma4_rms_norm(layer.post_feedforward_layernorm_1, mlp_out)
    moe_out = layer.experts(x_moe, top_k_index, top_k_weights)
    h2 = _apply_gemma4_rms_norm(layer.post_feedforward_layernorm_2, moe_out)
    combined = _apply_gemma4_rms_norm(layer.post_feedforward_layernorm, h1 + h2)
    out = (h_mid + combined) * layer.layer_scalar
    return out.unsqueeze(0)


@takes_legacy_cache_names
def _two_group_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | TwoGroupAttentionPlan | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if isinstance(attention_mask, TwoGroupAttentionPlan):
        if (
            per_layer_input is not None
            or cache is not None
            or position_embeddings is None
            or getattr(self.self_attn, "is_kv_shared_layer", False)
            or not getattr(self, "enable_moe_block", False)
            or kwargs.get("output_attentions")
        ):
            raise RuntimeError(
                "Gemma4TextDecoderLayer received a TwoGroupAttentionPlan on an unsupported call "
                "(requires MoE text layer without PLE, KV sharing, cache, or output_attentions)."
            )
        return _run_two_group_decoder_layer(self, hidden_states, position_embeddings, attention_mask)
    return _prev_decoder_layer_forward[0](
        self,
        hidden_states,
        per_layer_input=per_layer_input,
        shared_kv_states=shared_kv_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )


def warm_gemma4_two_group_for_model(model: nn.Module) -> None:
    """Precompile the two-group Triton scatter/gather kernels (and C++ FF ops when active) before step 1."""
    if not torch.cuda.is_available() or not is_gemma4_two_group_eligible(model):
        return
    device = next((p.device for p in model.parameters() if p.is_cuda), None)
    if device is None:
        return
    dtype = next(
        (p.dtype for p in model.parameters() if p.is_cuda and p.dtype in (torch.bfloat16, torch.float16)), None
    )
    if dtype is None:
        dtype = next((p.dtype for p in model.parameters() if p.is_cuda), torch.bfloat16)

    layouts: set[tuple[int, bool, bool]] = set()
    fa_specs: set[tuple[int, int, int, int, float]] = set()
    kernels = resolve_flash_sliding_kernels(device)
    for module in model.modules():
        if isinstance(module, gemma4_modeling.Gemma4TextAttention):
            hd = int(module.head_dim)
            k_eq_v = module.v_proj is None
            window = (
                int(module.sliding_window) if (getattr(module, "is_sliding", False) and module.sliding_window) else 0
            )
            layouts.add((hd, k_eq_v, False))
            if (
                kernels is not None
                and window > 1
                and hd <= FLASH_MAX_HEAD_DIM
                and dtype in (torch.bfloat16, torch.float16)
            ):
                causal_ok = supports_flash_sliding_shape(
                    device, head_dim=hd, v_head_dim=hd, seq_len=min(128, window), window=window
                )
                windowed_ok = supports_flash_sliding_shape(
                    device, head_dim=hd, v_head_dim=hd, seq_len=window + 16, window=window
                )
                if causal_ok or windowed_ok:
                    layouts.add((hd, k_eq_v, True))
                    n_q = int(module.q_proj.out_features // hd)
                    n_kv = int(module.k_proj.out_features // hd)
                    fa_specs.add((n_q, n_kv, hd, window, float(module.scaling)))
    warm_two_group_sdpa_kernels(device, dtype, layouts)
    if kernels is not None and fa_specs:
        _, dense_fn, _ = kernels
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        deterministic = bool(flash_attention_deterministic())
        with torch.enable_grad(), torch.autocast(device.type, enabled=False):
            for n_q, n_kv, hd, window, scale in sorted(fa_specs):
                fa_key = (dev_idx, dtype, n_q, n_kv, hd, window, scale)
                if fa_key in _warmed_fa_specs:
                    continue
                regimes: list[tuple[int, tuple[int, int]]] = []
                causal_seq = min(128, window)
                if supports_flash_sliding_shape(device, head_dim=hd, v_head_dim=hd, seq_len=causal_seq, window=window):
                    regimes.append((causal_seq, (-1, -1)))
                win_seq = window + 16
                if supports_flash_sliding_shape(device, head_dim=hd, v_head_dim=hd, seq_len=win_seq, window=window):
                    regimes.append((win_seq, (window - 1, 0)))
                for seq, win in regimes:
                    q = torch.zeros((1, seq, n_q, hd), device=device, dtype=dtype, requires_grad=True)
                    k = torch.zeros((1, seq, n_kv, hd), device=device, dtype=dtype, requires_grad=True)
                    v = torch.zeros((1, seq, n_kv, hd), device=device, dtype=dtype, requires_grad=True)
                    out = dense_fn(
                        q, k, v, softmax_scale=scale, causal=True, window_size=win, deterministic=deterministic
                    )
                    out.sum().backward()
                _warmed_fa_specs.add(fa_key)


def apply_gemma4_two_group_patches(*, force: bool = False) -> bool:
    """Install the Gemma 4 two-group SMPO decoder-layer forward when ``HALO_GEMMA4_SMPO_TWO_GROUP=1`` (idempotent)."""
    if not force and not gemma4_smpo_two_group_enabled():
        return False
    layer_cls = gemma4_modeling.Gemma4TextDecoderLayer
    if getattr(layer_cls.forward, _PATCHED_ATTR, False):
        register_kernel_warmup(warm_gemma4_two_group_for_model)
        return True
    verify_upstream_parameters(
        layer_cls.forward,
        (
            "self",
            "hidden_states",
            "per_layer_input",
            "shared_kv_states",
            "position_embeddings",
            "attention_mask",
            "position_ids",
            "cache",
            "kwargs",
        ),
        patch="gemma4_two_group._two_group_decoder_layer_forward",
    )
    _prev_decoder_layer_forward.clear()
    _prev_decoder_layer_forward.append(layer_cls.forward)
    wrapped = functools.wraps(layer_cls.forward)(_two_group_decoder_layer_forward)
    setattr(wrapped, _PATCHED_ATTR, True)
    patch_layer_forward(layer_cls, wrapped)
    register_kernel_warmup(warm_gemma4_two_group_for_model)
    if is_global_main_process():
        logger.info("Patched Gemma4TextDecoderLayer for two-group rectangular SMPO (HALO_GEMMA4_SMPO_TWO_GROUP=1)")
    return True
