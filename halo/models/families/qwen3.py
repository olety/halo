"""Opt-in host-dispatch collapse, fused block kernels, zero-copy packed projections, and paired full-trunk CUDA Graph
capture for dense Qwen3 decoders (``HALO_QWEN3_FAST_PATH``)."""

from __future__ import annotations

import atexit
import functools
import logging
import weakref
from dataclasses import dataclass, field
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
from transformers.modeling_outputs import BaseModelOutputWithPast

from halo.env import env_flag, qwen3_async_precompile_enabled
from halo.kernels.qwen3_block import (
    fused_add_rmsnorm_fwd,
    fused_packed_swiglu_bwd,
    fused_packed_swiglu_fwd,
    fused_qkv_qk_norm_rope_bwd,
    fused_qkv_qk_norm_rope_fwd,
    fused_rmsnorm_bwd,
    fused_rmsnorm_fwd,
    qk_rope_bwd_num_programs,
    rmsnorm_bwd_num_programs,
)
from halo.kernels.qwen3_precompile import (
    Qwen3TritonConfig,
    build_qwen3_triton_compile_specs,
    start_qwen3_triton_precompile_async,
)
from halo.kernels.tunable_gemm import tunable_gemm_enabled, tunable_mm_out, tunable_mm_raw
from halo.models.attention.adaptive_causal import adaptive_causal_attention_enabled, resolve_adaptive_causal_runner
from halo.models.attention.dense_causal import (
    capture_dense_pair,
    dense_causal_backward,
    dense_causal_forward,
    resolve_dense_attention,
)
from halo.models.attention.selection import effective_attn_implementation, flash_attention_deterministic
from halo.models.exact_chunked_head_loss import is_exact_chunked_head_loss_enabled
from halo.models.introspection.module_tree import backbone_with_layers
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

QWEN3_FAST_PATH_ENV = "HALO_QWEN3_FAST_PATH"
QWEN3_FA3_GRAPH_ENV = "HALO_QWEN3_FA3_GRAPH"
# Optional host-verified tensor attributes stamped by async H2D prefetch to avoid per-step GPU syncs.
UNPADDED_MASK_ATTR = "_halo_unpadded_mask"
MONOTONIC_POSITIONS_ATTR = "_halo_monotonic_positions"
_FAST_STATE_ATTR = "_halo_qwen3_fast_state"
_SUPPORTED_ATTN = frozenset({"sdpa", "flash_attention_2", "flash_attention_3", "flash_attention_4"})
_BENIGN_KWARGS = frozenset(
    {
        "output_attentions",
        "output_hidden_states",
        "return_dict",
        "past_key_values",
        "cache_position",
        "num_items_in_batch",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
        "halo_all_attended",
    }
)


def qwen3_fast_path_enabled() -> bool:
    """Whether the opt-in Qwen3 dense fast path is active."""
    return env_flag(QWEN3_FAST_PATH_ENV, False)


@dataclass(frozen=True)
class _LayerPlan:
    w_in: torch.Tensor
    w_qkv: torch.Tensor
    w_q_norm: torch.Tensor
    w_k_norm: torch.Tensor
    w_o: torch.Tensor
    w_post: torch.Tensor
    w_gate_up: torch.Tensor
    w_down: torch.Tensor
    eps_in: float
    eps_post: float
    eps_q: float
    eps_k: float
    # Parameter order matches gradient return order: in_norm, q, k, v, q_norm, k_norm, o, post_norm, gate, up, down.
    params: tuple[nn.Parameter, ...]


@dataclass
class _GraphRun:
    """Host-side counts. Only completed forward/backward pairs count as replays."""

    calls: int = 0
    warmups: int = 0
    forwards: int = 0
    replays: int = 0
    fallbacks: int = 0

    def fallback(self, path: str) -> None:
        self.fallbacks += 1
        logger.warning(f"Qwen3 graph fallback to {path}: graph_fallbacks={self.fallbacks}")

    def report(self) -> None:
        logger.info(
            f"Qwen3 graph totals: calls={self.calls} warmups={self.warmups} graph_forwards={self.forwards} "
            f"cuda_graph_replays={self.replays} graph_fallbacks={self.fallbacks}"
        )


@dataclass
class _StaticPlan:
    layers: tuple[_LayerPlan, ...]
    final_norm_w: torch.Tensor
    final_norm_eps: float
    final_norm_param: nn.Parameter
    all_params: tuple[nn.Parameter, ...]
    ptr_checks: tuple[tuple[nn.Parameter, int], ...]
    hidden_size: int
    intermediate_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    scale: float
    attn_backend: str
    attn_handles: Any
    dtype: torch.dtype
    device: torch.device
    vocab_size: int
    adaptive_attn_name: str | None = None
    adaptive_attn_runner: Any = None
    fa3_pack_gqa: bool | None = None
    fa3_num_splits: int = 1
    graph_run: _GraphRun | None = None
    rope_cache: dict[tuple[int, torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )
    arange_cache: dict[tuple[int, torch.device], torch.Tensor] = field(default_factory=dict)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def q_dim(self) -> int:
        return self.num_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def qkv_dim(self) -> int:
        return self.q_dim + 2 * self.kv_dim

    @property
    def needs_dqkv_buffers(self) -> bool:
        return self.attn_backend in ("flash_attention_2", "flash_attention_3") and self.adaptive_attn_runner is None

    @property
    def fa3_graph(self) -> bool:
        return (
            self.graph_run is not None
            and self.attn_backend == "flash_attention_3"
            and self.adaptive_attn_runner is None
            and self.dtype == torch.bfloat16
        )

    def weights_intact(self) -> bool:
        return all(p.data_ptr() == ptr for p, ptr in self.ptr_checks)


def _qk_norm_rope_step(
    plan: _StaticPlan,
    qkv: torch.Tensor,
    layer: _LayerPlan,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seq_len: int,
    *,
    out_q_rot: torch.Tensor | None = None,
    out_k_rot: torch.Tensor | None = None,
    out_q_rstd: torch.Tensor | None = None,
    out_k_rstd: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return fused_qkv_qk_norm_rope_fwd(
        qkv,
        layer.w_q_norm,
        layer.w_k_norm,
        cos,
        sin,
        num_q_heads=plan.num_q_heads,
        num_kv_heads=plan.num_kv_heads,
        head_dim=plan.head_dim,
        seq_len=seq_len,
        eps=layer.eps_q,
        out_q_rot=out_q_rot,
        out_k_rot=out_k_rot,
        out_q_rstd=out_q_rstd,
        out_k_rstd=out_k_rstd,
    )


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    )


def _is_plain_param(param: Any, dtype: torch.dtype, device: torch.device, ndim: int) -> bool:
    return (
        isinstance(param, nn.Parameter)
        and type(param.data) is torch.Tensor
        and param.is_cuda
        and param.dtype == dtype
        and param.device == device
        and param.is_contiguous()
        and param.requires_grad
        and param.ndim == ndim
    )


def _is_plain_linear(module: Any, dtype: torch.dtype, device: torch.device) -> bool:
    return (
        type(module) is nn.Linear
        and module.bias is None
        and not _has_hooks(module)
        and _is_plain_param(module.weight, dtype, device, 2)
    )


def _is_plain_rmsnorm(module: Any, dtype: torch.dtype, device: torch.device) -> bool:
    return (
        hasattr(module, "weight")
        and hasattr(module, "variance_epsilon")
        and not _has_hooks(module)
        and _is_plain_param(module.weight, dtype, device, 1)
    )


def _pack_contiguous_rows(params: tuple[nn.Parameter, ...]) -> torch.Tensor:
    """Zero-copy shared-storage row pack: allocates one contiguous 2D buffer and points each parameter's ``.data`` at
    its contiguous 16-byte-aligned row slice so AdamWBF16 updates it in place and safetensors saves it cleanly."""
    total_rows = sum(p.shape[0] for p in params)
    cols = params[0].shape[1]
    packed = torch.empty((total_rows, cols), dtype=params[0].dtype, device=params[0].device)
    offset = 0
    for p in params:
        rows = p.shape[0]
        dst = packed[offset : offset + rows]
        dst.copy_(p.data)
        p.data = dst
        offset += rows
    return packed


def _build_static_plan(
    backbone: nn.Module,
    dtype: torch.dtype,
    device: torch.device,
    attn_hint: str | None,
) -> _StaticPlan | None:
    """Verify every Qwen3 layer is eligible for the fast path and pack QKV / GateUp weights zero-copy."""
    config = getattr(backbone, "config", None)
    if config is None or dtype not in (torch.bfloat16, torch.float16) or device.type != "cuda":
        return None
    if getattr(config, "hidden_act", None) != "silu" or getattr(config, "attention_dropout", 0.0) != 0.0:
        return None
    if getattr(config, "attention_bias", False):
        return None
    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None and any(lt != "full_attention" for lt in layer_types):
        return None
    if getattr(config, "sliding_window", None) is not None and layer_types is None:
        return None

    attn_backend = attn_hint or effective_attn_implementation(config)
    if attn_backend not in _SUPPORTED_ATTN:
        return None

    layers = getattr(backbone, "layers", None)
    final_norm = getattr(backbone, "norm", None)
    if not layers or final_norm is None or _has_hooks(backbone) or not _is_plain_rmsnorm(final_norm, dtype, device):
        return None

    hidden_size = int(config.hidden_size)
    intermediate_size = int(config.intermediate_size)
    num_q_heads = int(config.num_attention_heads)
    num_kv_heads = int(config.num_key_value_heads)
    head_dim = int(getattr(config, "head_dim", None) or (hidden_size // num_q_heads))
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    elem_size = torch.empty((), dtype=dtype).element_size()

    if head_dim % 8 != 0 or num_q_heads % num_kv_heads != 0:
        return None
    # Keep every packed slice 16-byte aligned so AdamWBF16 divisibility flags match lone allocations.
    if (q_dim * hidden_size * elem_size) % 16 != 0 or (kv_dim * hidden_size * elem_size) % 16 != 0:
        return None
    if (intermediate_size * hidden_size * elem_size) % 16 != 0:
        return None

    try:
        attn_handles = resolve_dense_attention(attn_backend)
    except ImportError:
        return None

    # Validate ALL layers before mutating any parameter storage.
    raw_layers = []
    for layer in layers:
        if _has_hooks(layer):
            return None
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        in_norm = getattr(layer, "input_layernorm", None)
        post_norm = getattr(layer, "post_attention_layernorm", None)
        if attn is None or mlp is None or _has_hooks(attn) or _has_hooks(mlp):
            return None
        q_norm = getattr(attn, "q_norm", None)
        k_norm = getattr(attn, "k_norm", None)
        if not (
            _is_plain_rmsnorm(in_norm, dtype, device)
            and _is_plain_rmsnorm(post_norm, dtype, device)
            and _is_plain_rmsnorm(q_norm, dtype, device)
            and _is_plain_rmsnorm(k_norm, dtype, device)
            and float(q_norm.variance_epsilon) == float(k_norm.variance_epsilon)
        ):
            return None
        projs = (
            getattr(attn, "q_proj", None),
            getattr(attn, "k_proj", None),
            getattr(attn, "v_proj", None),
            getattr(attn, "o_proj", None),
            getattr(mlp, "gate_proj", None),
            getattr(mlp, "up_proj", None),
            getattr(mlp, "down_proj", None),
        )
        if not all(_is_plain_linear(m, dtype, device) for m in projs):
            return None
        q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj = projs
        if (
            q_proj.weight.shape != (q_dim, hidden_size)
            or k_proj.weight.shape != (kv_dim, hidden_size)
            or v_proj.weight.shape != (kv_dim, hidden_size)
            or o_proj.weight.shape != (hidden_size, q_dim)
            or gate_proj.weight.shape != (intermediate_size, hidden_size)
            or up_proj.weight.shape != (intermediate_size, hidden_size)
            or down_proj.weight.shape != (hidden_size, intermediate_size)
            or q_norm.weight.shape != (head_dim,)
            or k_norm.weight.shape != (head_dim,)
            or in_norm.weight.shape != (hidden_size,)
            or post_norm.weight.shape != (hidden_size,)
        ):
            return None
        # Refuse packing if any gradient is already populated (e.g. mid-accumulation).
        layer_params = (
            in_norm.weight,
            q_proj.weight,
            k_proj.weight,
            v_proj.weight,
            q_norm.weight,
            k_norm.weight,
            o_proj.weight,
            post_norm.weight,
            gate_proj.weight,
            up_proj.weight,
            down_proj.weight,
        )
        if any(p.grad is not None for p in layer_params):
            return None
        raw_layers.append(
            (in_norm, post_norm, q_norm, k_norm, q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)
        )

    if final_norm.weight.shape != (hidden_size,) or final_norm.weight.grad is not None:
        return None

    layer_plans: list[_LayerPlan] = []
    all_params: list[nn.Parameter] = []
    ptr_checks: list[tuple[nn.Parameter, int]] = []

    with torch.no_grad():
        for (
            in_norm,
            post_norm,
            q_norm,
            k_norm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
        ) in raw_layers:
            w_qkv = _pack_contiguous_rows((q_proj.weight, k_proj.weight, v_proj.weight))
            w_gate_up = _pack_contiguous_rows((gate_proj.weight, up_proj.weight))
            params = (
                in_norm.weight,
                q_proj.weight,
                k_proj.weight,
                v_proj.weight,
                q_norm.weight,
                k_norm.weight,
                o_proj.weight,
                post_norm.weight,
                gate_proj.weight,
                up_proj.weight,
                down_proj.weight,
            )
            layer_plans.append(
                _LayerPlan(
                    w_in=in_norm.weight.data,
                    w_qkv=w_qkv,
                    w_q_norm=q_norm.weight.data,
                    w_k_norm=k_norm.weight.data,
                    w_o=o_proj.weight.data,
                    w_post=post_norm.weight.data,
                    w_gate_up=w_gate_up,
                    w_down=down_proj.weight.data,
                    eps_in=float(in_norm.variance_epsilon),
                    eps_post=float(post_norm.variance_epsilon),
                    eps_q=float(q_norm.variance_epsilon),
                    eps_k=float(k_norm.variance_epsilon),
                    params=params,
                )
            )
            all_params.extend(params)
            for p in params:
                ptr_checks.append((p, p.data_ptr()))

    all_params.append(final_norm.weight)
    ptr_checks.append((final_norm.weight, final_norm.weight.data_ptr()))

    return _StaticPlan(
        layers=tuple(layer_plans),
        final_norm_w=final_norm.weight.data,
        final_norm_eps=float(final_norm.variance_epsilon),
        final_norm_param=final_norm.weight,
        all_params=tuple(all_params),
        ptr_checks=tuple(ptr_checks),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        attn_backend=attn_backend,
        attn_handles=attn_handles,
        dtype=dtype,
        device=device,
        vocab_size=int(getattr(config, "vocab_size", 0) or 0),
    )


def _get_cos_sin(
    backbone: nn.Module, plan: _StaticPlan, hidden_states: torch.Tensor, seq_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (seq_len, plan.dtype, plan.device)
    cached = plan.rope_cache.get(key)
    if cached is not None:
        return cached
    pos = torch.arange(seq_len, device=plan.device, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        cos, sin = backbone.rotary_emb(hidden_states, pos)
    cos = cos.contiguous()
    sin = sin.contiguous()
    # Keep at most 4 sequence lengths cached so dynamic lengths never leak VRAM.
    if len(plan.rope_cache) >= 4:
        plan.rope_cache.clear()
    plan.rope_cache[key] = (cos, sin)
    return cos, sin


# ---------------------------------------------------------------------------
# Layer 1: Eager collapsed forward & backward (1 autograd node, 0 Python layer dispatch)
# ---------------------------------------------------------------------------


def _trunk_forward_eager(
    plan: _StaticPlan,
    hidden_in: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, list[Any], torch.Tensor, torch.Tensor]:
    bsz, seq_len, hidden = hidden_in.shape
    t_len = bsz * seq_len
    x_cur = hidden_in.detach().contiguous().view(t_len, hidden)

    scratch_h_a = torch.empty((t_len, hidden), dtype=plan.dtype, device=plan.device)
    scratch_h_b = torch.empty((t_len, hidden), dtype=plan.dtype, device=plan.device)
    scratch_m = torch.empty((t_len, plan.intermediate_size), dtype=plan.dtype, device=plan.device)

    saved_layers: list[Any] = [None] * plan.num_layers
    use_tunable = tunable_gemm_enabled()
    norm1, rstd1 = fused_rmsnorm_fwd(x_cur, plan.layers[0].w_in, plan.layers[0].eps_in, out_y=scratch_h_a)

    for idx, layer in enumerate(plan.layers):
        qkv = tunable_mm_raw(norm1, layer.w_qkv.t()) if use_tunable else torch.mm(norm1, layer.w_qkv.t())
        q_rot, k_rot, q_rstd, k_rstd = _qk_norm_rope_step(
            plan,
            qkv,
            layer,
            cos,
            sin,
            seq_len,
        )
        v = qkv.view(bsz, seq_len, plan.num_q_heads + 2 * plan.num_kv_heads, plan.head_dim)[
            :, :, plan.num_q_heads + plan.num_kv_heads :, :
        ]
        attn_out_2d, attn_ctx = dense_causal_forward(
            plan,
            q_rot,
            k_rot,
            v,
        )
        o_out = (
            tunable_mm_out(attn_out_2d, layer.w_o.t(), scratch_h_b)
            if use_tunable
            else torch.mm(attn_out_2d, layer.w_o.t(), out=scratch_h_b)
        )

        res1, norm2, rstd2 = fused_add_rmsnorm_fwd(x_cur, o_out, layer.w_post, layer.eps_post, out_y=scratch_h_a)
        gate_up = tunable_mm_raw(norm2, layer.w_gate_up.t()) if use_tunable else torch.mm(norm2, layer.w_gate_up.t())
        act = fused_packed_swiglu_fwd(gate_up, out_act=scratch_m)
        down_out = (
            tunable_mm_out(act, layer.w_down.t(), scratch_h_b)
            if use_tunable
            else torch.mm(act, layer.w_down.t(), out=scratch_h_b)
        )

        saved_layers[idx] = (x_cur, rstd1, qkv, q_rstd, k_rstd, attn_out_2d, attn_ctx, res1, rstd2, gate_up)

        if idx + 1 < plan.num_layers:
            next_layer = plan.layers[idx + 1]
            x_cur, norm1, rstd1 = fused_add_rmsnorm_fwd(
                res1, down_out, next_layer.w_in, next_layer.eps_in, out_y=scratch_h_a
            )
        else:
            x_final, hidden_out_2d, rstd_final = fused_add_rmsnorm_fwd(
                res1, down_out, plan.final_norm_w, plan.final_norm_eps
            )

    return hidden_out_2d.view(bsz, seq_len, hidden), saved_layers, x_final, rstd_final


def _trunk_backward_eager(
    plan: _StaticPlan,
    d_hidden_out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    saved_layers: list[Any],
    x_final: torch.Tensor,
    rstd_final: torch.Tensor,
    *,
    bsz: int,
    seq_len: int,
    in_place_gate_up: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    t_len = bsz * seq_len
    hidden = plan.hidden_size
    inter = plan.intermediate_size
    num_progs = rmsnorm_bwd_num_programs(t_len, plan.device)
    qk_progs = qk_rope_bwd_num_programs(t_len, plan.device)

    buf_a = torch.empty((t_len, hidden), dtype=plan.dtype, device=plan.device)
    buf_b = torch.empty((t_len, hidden), dtype=plan.dtype, device=plan.device)
    scratch_h_tmp = torch.empty((t_len, hidden), dtype=plan.dtype, device=plan.device)
    scratch_h_normed = torch.empty((t_len, hidden), dtype=plan.dtype, device=plan.device)
    scratch_m_a = torch.empty((t_len, inter), dtype=plan.dtype, device=plan.device)
    scratch_m_b = torch.empty((t_len, inter), dtype=plan.dtype, device=plan.device)
    scratch_dq_2d = torch.empty((t_len, plan.q_dim), dtype=plan.dtype, device=plan.device)
    scratch_qkv = torch.empty((t_len, plan.qkv_dim), dtype=plan.dtype, device=plan.device)
    dw_partial_h = torch.empty((num_progs, hidden), dtype=torch.float32, device=plan.device)
    dw_partial_qk = torch.empty((qk_progs, 2 * plan.head_dim), dtype=torch.float32, device=plan.device)

    fa_scratch = plan.needs_dqkv_buffers
    dq_buf = (
        torch.empty((bsz, seq_len, plan.num_q_heads, plan.head_dim), dtype=plan.dtype, device=plan.device)
        if fa_scratch
        else None
    )
    dk_buf = (
        torch.empty((bsz, seq_len, plan.num_kv_heads, plan.head_dim), dtype=plan.dtype, device=plan.device)
        if fa_scratch
        else None
    )
    dv_buf = (
        torch.empty((bsz, seq_len, plan.num_kv_heads, plan.head_dim), dtype=plan.dtype, device=plan.device)
        if fa_scratch
        else None
    )

    d_out_2d = d_hidden_out.contiguous().view(t_len, hidden)
    d_res, dw_final = fused_rmsnorm_bwd(
        d_out_2d,
        x_final,
        rstd_final,
        plan.final_norm_w,
        out_dx=buf_a,
        dw_partial=dw_partial_h,
    )

    param_grads: list[Any] = [None] * len(plan.all_params)
    param_grads[-1] = dw_final

    q_dim = plan.q_dim
    kv_dim = plan.kv_dim
    use_tunable = tunable_gemm_enabled()

    for idx in range(plan.num_layers - 1, -1, -1):
        layer = plan.layers[idx]
        x_cur, rstd1, qkv, q_rstd, k_rstd, attn_out_2d, attn_ctx, res1, rstd2, gate_up = saved_layers[idx]
        saved_layers[idx] = None

        d_act = (
            tunable_mm_out(d_res, layer.w_down, scratch_m_a)
            if use_tunable
            else torch.mm(d_res, layer.w_down, out=scratch_m_a)
        )
        d_gate_up = fused_packed_swiglu_bwd(
            gate_up,
            d_act,
            out_d_gate_up=gate_up if in_place_gate_up else None,
            out_act_recomp=scratch_m_b,
        )
        dw_down = tunable_mm_raw(d_res.t(), scratch_m_b) if use_tunable else torch.mm(d_res.t(), scratch_m_b)

        d_norm2 = (
            tunable_mm_out(d_gate_up, layer.w_gate_up, scratch_h_tmp)
            if use_tunable
            else torch.mm(d_gate_up, layer.w_gate_up, out=scratch_h_tmp)
        )
        d_res1, dw_post = fused_rmsnorm_bwd(
            d_norm2,
            res1,
            rstd2,
            layer.w_post,
            d_res=d_res,
            out_dx=buf_b,
            dw_partial=dw_partial_h,
            out_normed=scratch_h_normed,
        )
        dw_gate_up = (
            tunable_mm_raw(d_gate_up.t(), scratch_h_normed)
            if use_tunable
            else torch.mm(d_gate_up.t(), scratch_h_normed)
        )
        del gate_up, d_gate_up, res1, rstd2

        d_attn_2d = (
            tunable_mm_out(d_res1, layer.w_o, scratch_dq_2d)
            if use_tunable
            else torch.mm(d_res1, layer.w_o, out=scratch_dq_2d)
        )
        dw_o = tunable_mm_raw(d_res1.t(), attn_out_2d) if use_tunable else torch.mm(d_res1.t(), attn_out_2d)
        dq_rot, dk_rot, dv = dense_causal_backward(
            plan,
            d_attn_2d,
            attn_ctx,
            bsz,
            seq_len,
            dq_buf=dq_buf,
            dk_buf=dk_buf,
            dv_buf=dv_buf,
        )
        del attn_ctx, attn_out_2d

        d_qkv, dw_q, dw_k = fused_qkv_qk_norm_rope_bwd(
            dq_rot,
            dk_rot,
            dv,
            qkv,
            q_rstd,
            k_rstd,
            layer.w_q_norm,
            layer.w_k_norm,
            cos,
            sin,
            num_q_heads=plan.num_q_heads,
            num_kv_heads=plan.num_kv_heads,
            head_dim=plan.head_dim,
            seq_len=seq_len,
            out_d_qkv=scratch_qkv,
            dw_qk_partial=dw_partial_qk,
        )
        del qkv, q_rstd, k_rstd, dq_rot, dk_rot, dv

        d_norm1 = (
            tunable_mm_out(d_qkv, layer.w_qkv, scratch_h_tmp)
            if use_tunable
            else torch.mm(d_qkv, layer.w_qkv, out=scratch_h_tmp)
        )
        d_res, dw_in = fused_rmsnorm_bwd(
            d_norm1,
            x_cur,
            rstd1,
            layer.w_in,
            d_res=d_res1,
            out_dx=buf_a,
            dw_partial=dw_partial_h,
            out_normed=scratch_h_normed,
        )
        dw_qkv = tunable_mm_raw(d_qkv.t(), scratch_h_normed) if use_tunable else torch.mm(d_qkv.t(), scratch_h_normed)
        del x_cur, rstd1

        base = idx * 11
        param_grads[base] = dw_in
        param_grads[base + 1] = dw_qkv[:q_dim]
        param_grads[base + 2] = dw_qkv[q_dim : q_dim + kv_dim]
        param_grads[base + 3] = dw_qkv[q_dim + kv_dim :]
        param_grads[base + 4] = dw_q
        param_grads[base + 5] = dw_k
        param_grads[base + 6] = dw_o
        param_grads[base + 7] = dw_post
        param_grads[base + 8] = dw_gate_up[:inter]
        param_grads[base + 9] = dw_gate_up[inter:]
        param_grads[base + 10] = dw_down

    return d_res.view(bsz, seq_len, hidden), param_grads


@dataclass
class _GraphBuffers:
    bsz: int
    seq_len: int
    save_intermediates: bool
    # Static IO
    hidden_in_2d: torch.Tensor
    hidden_out_2d: torch.Tensor
    d_hidden_out_2d: torch.Tensor
    # Per-layer saved activations (L entries each)
    saved_x: list[torch.Tensor]
    saved_rstd1: list[torch.Tensor]
    saved_norm1: list[torch.Tensor] | None
    saved_qkv: list[torch.Tensor]
    saved_q_rot: list[torch.Tensor]
    saved_k_rot: list[torch.Tensor]
    saved_q_rstd: list[torch.Tensor]
    saved_k_rstd: list[torch.Tensor]
    saved_attn_out: list[torch.Tensor | None]
    saved_res1: list[torch.Tensor]
    saved_rstd2: list[torch.Tensor]
    saved_norm2: list[torch.Tensor] | None
    saved_gate_up: list[torch.Tensor]
    saved_act: list[torch.Tensor] | None
    x_final: torch.Tensor
    rstd_final: torch.Tensor
    # Shared 1-layer scratch buffers
    buf_a: torch.Tensor
    buf_b: torch.Tensor
    scratch_h_tmp: torch.Tensor
    scratch_h_normed: torch.Tensor
    scratch_m_a: torch.Tensor
    scratch_m_b: torch.Tensor
    scratch_dq_2d: torch.Tensor
    scratch_qkv: torch.Tensor
    dw_partial_h: torch.Tensor
    dw_partial_qk: torch.Tensor
    dq_buf: torch.Tensor | None
    dk_buf: torch.Tensor | None
    dv_buf: torch.Tensor | None
    # Persistent parameter gradient buffers + flat view tuple matching plan.all_params
    dw_in: list[torch.Tensor]
    dw_qkv: list[torch.Tensor]
    dw_q: list[torch.Tensor]
    dw_k: list[torch.Tensor]
    dw_o: list[torch.Tensor]
    dw_post: list[torch.Tensor]
    dw_gate_up: list[torch.Tensor]
    dw_down: list[torch.Tensor]
    dw_final: torch.Tensor
    param_grad_views: tuple[torch.Tensor, ...]


def _estimate_graph_bytes(plan: _StaticPlan, bsz: int, seq_len: int, *, save_intermediates: bool) -> int:
    t_len = bsz * seq_len
    elem = torch.empty((), dtype=plan.dtype).element_size()
    # Base saved activations per layer: x, qkv, q_rot, k_rot, attn_out, res1, gate_up + rstds/lse
    extra_elems = (plan.hidden_size * 2 + plan.intermediate_size) if save_intermediates else 0
    per_layer_act = t_len * (
        (plan.hidden_size * 2 + plan.qkv_dim + plan.q_dim * 2 + plan.kv_dim + 2 * plan.intermediate_size + extra_elems)
        * elem
        + (2 + 2 * plan.num_q_heads + plan.num_kv_heads) * 4
    )
    total_act = per_layer_act * plan.num_layers
    total_grad = sum(p.numel() for p in plan.all_params) * elem
    scratch = t_len * (plan.hidden_size * 6 + plan.intermediate_size * 2 + plan.q_dim + plan.qkv_dim) * elem
    # Leave room for lm_head logits + cross-entropy + backward transient outside trunk.
    logits_headroom = int(t_len * plan.vocab_size * elem * 2.5) if plan.vocab_size > 0 else 0
    if is_exact_chunked_head_loss_enabled():
        logits_headroom = min(logits_headroom, 1800 * 1024 * 1024)
    return total_act + total_grad + scratch + logits_headroom


def _allocate_graph_buffers(plan: _StaticPlan, bsz: int, seq_len: int, *, save_intermediates: bool) -> _GraphBuffers:
    t_len = bsz * seq_len
    h = plan.hidden_size
    m = plan.intermediate_size
    q_dim = plan.q_dim
    kv_dim = plan.kv_dim
    qkv_dim = plan.qkv_dim
    hq = plan.num_q_heads
    hkv = plan.num_kv_heads
    hd = plan.head_dim
    dt = plan.dtype
    dev = plan.device
    n_layers = plan.num_layers
    num_progs = rmsnorm_bwd_num_programs(t_len, dev)
    qk_progs = qk_rope_bwd_num_programs(t_len, dev)

    hidden_in_2d = torch.empty((t_len, h), dtype=dt, device=dev)
    hidden_out_2d = torch.empty((t_len, h), dtype=dt, device=dev)
    d_hidden_out_2d = torch.empty((t_len, h), dtype=dt, device=dev)

    saved_x = [hidden_in_2d] + [torch.empty((t_len, h), dtype=dt, device=dev) for _ in range(n_layers - 1)]
    saved_rstd1 = [torch.empty((t_len,), dtype=torch.float32, device=dev) for _ in range(n_layers)]
    saved_norm1 = (
        [torch.empty((t_len, h), dtype=dt, device=dev) for _ in range(n_layers)] if save_intermediates else None
    )
    saved_qkv = [torch.empty((t_len, qkv_dim), dtype=dt, device=dev) for _ in range(n_layers)]
    saved_q_rot = [torch.empty((bsz, seq_len, hq, hd), dtype=dt, device=dev) for _ in range(n_layers)]
    saved_k_rot = [torch.empty((bsz, seq_len, hkv, hd), dtype=dt, device=dev) for _ in range(n_layers)]
    saved_q_rstd = [torch.empty((t_len, hq), dtype=torch.float32, device=dev) for _ in range(n_layers)]
    saved_k_rstd = [torch.empty((t_len, hkv), dtype=torch.float32, device=dev) for _ in range(n_layers)]
    prealloc_attn_out = (
        plan.attn_backend == "flash_attention_3" and plan.adaptive_attn_runner is None and not plan.fa3_graph
    )
    saved_attn_out: list[torch.Tensor | None] = [
        torch.empty((t_len, q_dim), dtype=dt, device=dev) if prealloc_attn_out else None for _ in range(n_layers)
    ]
    saved_res1 = [torch.empty((t_len, h), dtype=dt, device=dev) for _ in range(n_layers)]
    saved_rstd2 = [torch.empty((t_len,), dtype=torch.float32, device=dev) for _ in range(n_layers)]
    saved_norm2 = (
        [torch.empty((t_len, h), dtype=dt, device=dev) for _ in range(n_layers)] if save_intermediates else None
    )
    saved_gate_up = [torch.empty((t_len, 2 * m), dtype=dt, device=dev) for _ in range(n_layers)]
    saved_act = (
        [torch.empty((t_len, m), dtype=dt, device=dev) for _ in range(n_layers)] if save_intermediates else None
    )
    x_final = torch.empty((t_len, h), dtype=dt, device=dev)
    rstd_final = torch.empty((t_len,), dtype=torch.float32, device=dev)

    fa_scratch = plan.needs_dqkv_buffers
    dq_buf = torch.empty((bsz, seq_len, hq, hd), dtype=dt, device=dev) if fa_scratch else None
    dk_buf = torch.empty((bsz, seq_len, hkv, hd), dtype=dt, device=dev) if fa_scratch else None
    dv_buf = torch.empty((bsz, seq_len, hkv, hd), dtype=dt, device=dev) if fa_scratch else None

    # Compact graphs keep both tape and dW resident while the chunked head runs. Backward visits layers
    # in descending order, so gate/up (including its in-place derivative) at i+1 is dead before any dW at i.
    # The next forward is gated on *all* grads being None. Keep independent storage for the top layer.
    reuse = plan.fa3_graph and not save_intermediates and t_len * 2 * m >= h * (qkv_dim + q_dim + 3 * m)

    def matrix_grads(rows: int, cols: int, offset: int) -> list[torch.Tensor]:
        return [
            saved_gate_up[i + 1].view(-1).narrow(0, offset, rows * cols).view(rows, cols)
            if reuse and i + 1 < n_layers
            else torch.empty((rows, cols), dtype=dt, device=dev)
            for i in range(n_layers)
        ]

    dw_in = [torch.empty((h,), dtype=dt, device=dev) for _ in range(n_layers)]
    dw_qkv = matrix_grads(qkv_dim, h, 0)
    dw_q = [torch.empty((hd,), dtype=dt, device=dev) for _ in range(n_layers)]
    dw_k = [torch.empty((hd,), dtype=dt, device=dev) for _ in range(n_layers)]
    dw_o = matrix_grads(h, q_dim, h * qkv_dim)
    dw_post = [torch.empty((h,), dtype=dt, device=dev) for _ in range(n_layers)]
    dw_gate_up = matrix_grads(2 * m, h, h * (qkv_dim + q_dim))
    dw_down = matrix_grads(h, m, h * (qkv_dim + q_dim + 2 * m))
    dw_final = torch.empty((h,), dtype=dt, device=dev)

    grad_views: list[torch.Tensor] = []
    for i in range(n_layers):
        grad_views.extend(
            (
                dw_in[i],
                dw_qkv[i][:q_dim],
                dw_qkv[i][q_dim : q_dim + kv_dim],
                dw_qkv[i][q_dim + kv_dim :],
                dw_q[i],
                dw_k[i],
                dw_o[i],
                dw_post[i],
                dw_gate_up[i][:m],
                dw_gate_up[i][m:],
                dw_down[i],
            )
        )
    grad_views.append(dw_final)

    return _GraphBuffers(
        bsz=bsz,
        seq_len=seq_len,
        save_intermediates=save_intermediates,
        hidden_in_2d=hidden_in_2d,
        hidden_out_2d=hidden_out_2d,
        d_hidden_out_2d=d_hidden_out_2d,
        saved_x=saved_x,
        saved_rstd1=saved_rstd1,
        saved_norm1=saved_norm1,
        saved_qkv=saved_qkv,
        saved_q_rot=saved_q_rot,
        saved_k_rot=saved_k_rot,
        saved_q_rstd=saved_q_rstd,
        saved_k_rstd=saved_k_rstd,
        saved_attn_out=saved_attn_out,
        saved_res1=saved_res1,
        saved_rstd2=saved_rstd2,
        saved_norm2=saved_norm2,
        saved_gate_up=saved_gate_up,
        saved_act=saved_act,
        x_final=x_final,
        rstd_final=rstd_final,
        buf_a=torch.empty((t_len, h), dtype=dt, device=dev),
        buf_b=torch.empty((t_len, h), dtype=dt, device=dev),
        scratch_h_tmp=torch.empty((t_len, h), dtype=dt, device=dev),
        scratch_h_normed=torch.empty((t_len, h), dtype=dt, device=dev),
        scratch_m_a=torch.empty((t_len, m), dtype=dt, device=dev),
        scratch_m_b=torch.empty((t_len, m), dtype=dt, device=dev),
        scratch_dq_2d=torch.empty((t_len, q_dim), dtype=dt, device=dev),
        scratch_qkv=torch.empty((t_len, qkv_dim), dtype=dt, device=dev),
        dw_partial_h=torch.empty((num_progs, h), dtype=torch.float32, device=dev),
        dw_partial_qk=torch.empty((qk_progs, 2 * hd), dtype=torch.float32, device=dev),
        dq_buf=dq_buf,
        dk_buf=dk_buf,
        dv_buf=dv_buf,
        dw_in=dw_in,
        dw_qkv=dw_qkv,
        dw_q=dw_q,
        dw_k=dw_k,
        dw_o=dw_o,
        dw_post=dw_post,
        dw_gate_up=dw_gate_up,
        dw_down=dw_down,
        dw_final=dw_final,
        param_grad_views=tuple(grad_views),
    )


def _run_graph_fwd_body(
    plan: _StaticPlan,
    buf: _GraphBuffers,
    cos: torch.Tensor,
    sin: torch.Tensor,
    attn_ctx: list[Any],
) -> None:
    bsz, seq_len = buf.bsz, buf.seq_len
    save_inter = buf.save_intermediates
    use_tunable = tunable_gemm_enabled()
    norm1_dst = buf.saved_norm1[0] if save_inter and buf.saved_norm1 is not None else buf.buf_a
    norm1, _ = fused_rmsnorm_fwd(
        buf.saved_x[0],
        plan.layers[0].w_in,
        plan.layers[0].eps_in,
        out_y=norm1_dst,
        out_rstd=buf.saved_rstd1[0],
    )
    for idx, layer in enumerate(plan.layers):
        qkv = (
            tunable_mm_out(norm1, layer.w_qkv.t(), buf.saved_qkv[idx])
            if use_tunable
            else torch.mm(norm1, layer.w_qkv.t(), out=buf.saved_qkv[idx])
        )
        q_rot, k_rot, _, _ = _qk_norm_rope_step(
            plan,
            qkv,
            layer,
            cos,
            sin,
            seq_len,
            out_q_rot=buf.saved_q_rot[idx],
            out_k_rot=buf.saved_k_rot[idx],
            out_q_rstd=buf.saved_q_rstd[idx],
            out_k_rstd=buf.saved_k_rstd[idx],
        )
        v = qkv.view(bsz, seq_len, plan.num_q_heads + 2 * plan.num_kv_heads, plan.head_dim)[
            :, :, plan.num_q_heads + plan.num_kv_heads :, :
        ]
        attn_out_2d, ctx_i = dense_causal_forward(
            plan,
            q_rot,
            k_rot,
            v,
            out_buf=buf.saved_attn_out[idx],
        )
        buf.saved_attn_out[idx] = attn_out_2d
        attn_ctx[idx] = ctx_i

        o_out = (
            tunable_mm_out(attn_out_2d, layer.w_o.t(), buf.buf_b)
            if use_tunable
            else torch.mm(attn_out_2d, layer.w_o.t(), out=buf.buf_b)
        )
        norm2_dst = buf.saved_norm2[idx] if save_inter and buf.saved_norm2 is not None else buf.buf_a
        res1, norm2, _ = fused_add_rmsnorm_fwd(
            buf.saved_x[idx],
            o_out,
            layer.w_post,
            layer.eps_post,
            out_res=buf.saved_res1[idx],
            out_y=norm2_dst,
            out_rstd=buf.saved_rstd2[idx],
        )
        gate_up = (
            tunable_mm_out(norm2, layer.w_gate_up.t(), buf.saved_gate_up[idx])
            if use_tunable
            else torch.mm(norm2, layer.w_gate_up.t(), out=buf.saved_gate_up[idx])
        )
        act_dst = buf.saved_act[idx] if save_inter and buf.saved_act is not None else buf.scratch_m_a
        act = fused_packed_swiglu_fwd(gate_up, out_act=act_dst)
        down_out = (
            tunable_mm_out(act, layer.w_down.t(), buf.buf_b)
            if use_tunable
            else torch.mm(act, layer.w_down.t(), out=buf.buf_b)
        )

        if idx + 1 < plan.num_layers:
            next_layer = plan.layers[idx + 1]
            next_norm1_dst = buf.saved_norm1[idx + 1] if save_inter and buf.saved_norm1 is not None else buf.buf_a
            _, norm1, _ = fused_add_rmsnorm_fwd(
                res1,
                down_out,
                next_layer.w_in,
                next_layer.eps_in,
                out_res=buf.saved_x[idx + 1],
                out_y=next_norm1_dst,
                out_rstd=buf.saved_rstd1[idx + 1],
            )
        else:
            fused_add_rmsnorm_fwd(
                res1,
                down_out,
                plan.final_norm_w,
                plan.final_norm_eps,
                out_res=buf.x_final,
                out_y=buf.hidden_out_2d,
                out_rstd=buf.rstd_final,
            )


def _run_graph_bwd_body(
    plan: _StaticPlan,
    buf: _GraphBuffers,
    cos: torch.Tensor,
    sin: torch.Tensor,
    attn_ctx: list[Any],
    *,
    retain_attn_graph: bool = False,
) -> None:
    bsz, seq_len = buf.bsz, buf.seq_len
    save_inter = buf.save_intermediates
    use_tunable = tunable_gemm_enabled()
    d_res, _ = fused_rmsnorm_bwd(
        buf.d_hidden_out_2d,
        buf.x_final,
        buf.rstd_final,
        plan.final_norm_w,
        out_dx=buf.buf_a,
        out_dw=buf.dw_final,
        dw_partial=buf.dw_partial_h,
    )

    for idx in range(plan.num_layers - 1, -1, -1):
        layer = plan.layers[idx]
        d_act = (
            tunable_mm_out(d_res, layer.w_down, buf.scratch_m_a)
            if use_tunable
            else torch.mm(d_res, layer.w_down, out=buf.scratch_m_a)
        )
        if save_inter and buf.saved_act is not None:
            d_gate_up = fused_packed_swiglu_bwd(
                buf.saved_gate_up[idx],
                d_act,
                out_d_gate_up=buf.saved_gate_up[idx],
                out_act_recomp=None,
            )
            if use_tunable:
                tunable_mm_out(d_res.t(), buf.saved_act[idx], buf.dw_down[idx])
            else:
                torch.mm(d_res.t(), buf.saved_act[idx], out=buf.dw_down[idx])
        else:
            d_gate_up = fused_packed_swiglu_bwd(
                buf.saved_gate_up[idx],
                d_act,
                out_d_gate_up=buf.saved_gate_up[idx],
                out_act_recomp=buf.scratch_m_b,
            )
            if use_tunable:
                tunable_mm_out(d_res.t(), buf.scratch_m_b, buf.dw_down[idx])
            else:
                torch.mm(d_res.t(), buf.scratch_m_b, out=buf.dw_down[idx])

        d_norm2 = (
            tunable_mm_out(d_gate_up, layer.w_gate_up, buf.scratch_h_tmp)
            if use_tunable
            else torch.mm(d_gate_up, layer.w_gate_up, out=buf.scratch_h_tmp)
        )
        if save_inter and buf.saved_norm2 is not None:
            d_res1, _ = fused_rmsnorm_bwd(
                d_norm2,
                buf.saved_res1[idx],
                buf.saved_rstd2[idx],
                layer.w_post,
                d_res=d_res,
                out_dx=buf.buf_b,
                out_dw=buf.dw_post[idx],
                dw_partial=buf.dw_partial_h,
                out_normed=None,
            )
            if use_tunable:
                tunable_mm_out(d_gate_up.t(), buf.saved_norm2[idx], buf.dw_gate_up[idx])
            else:
                torch.mm(d_gate_up.t(), buf.saved_norm2[idx], out=buf.dw_gate_up[idx])
        else:
            d_res1, _ = fused_rmsnorm_bwd(
                d_norm2,
                buf.saved_res1[idx],
                buf.saved_rstd2[idx],
                layer.w_post,
                d_res=d_res,
                out_dx=buf.buf_b,
                out_dw=buf.dw_post[idx],
                dw_partial=buf.dw_partial_h,
                out_normed=buf.scratch_h_normed,
            )
            if use_tunable:
                tunable_mm_out(d_gate_up.t(), buf.scratch_h_normed, buf.dw_gate_up[idx])
            else:
                torch.mm(d_gate_up.t(), buf.scratch_h_normed, out=buf.dw_gate_up[idx])

        d_attn_2d = (
            tunable_mm_out(d_res1, layer.w_o, buf.scratch_dq_2d)
            if use_tunable
            else torch.mm(d_res1, layer.w_o, out=buf.scratch_dq_2d)
        )
        attn_out_2d = buf.saved_attn_out[idx]
        assert attn_out_2d is not None
        if use_tunable:
            tunable_mm_out(d_res1.t(), attn_out_2d, buf.dw_o[idx])
        else:
            torch.mm(d_res1.t(), attn_out_2d, out=buf.dw_o[idx])

        dq_rot, dk_rot, dv = dense_causal_backward(
            plan,
            d_attn_2d,
            attn_ctx[idx],
            bsz,
            seq_len,
            dq_buf=buf.dq_buf,
            dk_buf=buf.dk_buf,
            dv_buf=buf.dv_buf,
            retain_graph=retain_attn_graph,
        )
        d_qkv, _, _ = fused_qkv_qk_norm_rope_bwd(
            dq_rot,
            dk_rot,
            dv,
            buf.saved_qkv[idx],
            buf.saved_q_rstd[idx],
            buf.saved_k_rstd[idx],
            layer.w_q_norm,
            layer.w_k_norm,
            cos,
            sin,
            num_q_heads=plan.num_q_heads,
            num_kv_heads=plan.num_kv_heads,
            head_dim=plan.head_dim,
            seq_len=seq_len,
            out_d_qkv=buf.scratch_qkv,
            out_dw_q=buf.dw_q[idx],
            out_dw_k=buf.dw_k[idx],
            dw_qk_partial=buf.dw_partial_qk,
        )

        d_norm1 = (
            tunable_mm_out(d_qkv, layer.w_qkv, buf.scratch_h_tmp)
            if use_tunable
            else torch.mm(d_qkv, layer.w_qkv, out=buf.scratch_h_tmp)
        )
        if save_inter and buf.saved_norm1 is not None:
            d_res, _ = fused_rmsnorm_bwd(
                d_norm1,
                buf.saved_x[idx],
                buf.saved_rstd1[idx],
                layer.w_in,
                d_res=d_res1,
                out_dx=buf.buf_a,
                out_dw=buf.dw_in[idx],
                dw_partial=buf.dw_partial_h,
                out_normed=None,
            )
            if use_tunable:
                tunable_mm_out(d_qkv.t(), buf.saved_norm1[idx], buf.dw_qkv[idx])
            else:
                torch.mm(d_qkv.t(), buf.saved_norm1[idx], out=buf.dw_qkv[idx])
        else:
            d_res, _ = fused_rmsnorm_bwd(
                d_norm1,
                buf.saved_x[idx],
                buf.saved_rstd1[idx],
                layer.w_in,
                d_res=d_res1,
                out_dx=buf.buf_a,
                out_dw=buf.dw_in[idx],
                dw_partial=buf.dw_partial_h,
                out_normed=buf.scratch_h_normed,
            )
            if use_tunable:
                tunable_mm_out(d_qkv.t(), buf.scratch_h_normed, buf.dw_qkv[idx])
            else:
                torch.mm(d_qkv.t(), buf.scratch_h_normed, out=buf.dw_qkv[idx])


@dataclass
class _CapturedTrunkGraph:
    shape: tuple[int, int]
    buf: _GraphBuffers
    attn_ctx: list[Any]
    cos: torch.Tensor
    sin: torch.Tensor
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph


def _capture_trunk_graph(
    plan: _StaticPlan,
    bsz: int,
    seq_len: int,
    sample_hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> _CapturedTrunkGraph | None:
    """Allocate static buffers (Tier 0 full-speed saved intermediates if VRAM allows, else Tier 1 compact recompute),
    warm up on a side stream, and capture paired ``G_fwd`` + ``G_bwd`` sharing one pool."""
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info(plan.device)
    cached_free = max(0, torch.cuda.memory_reserved(plan.device) - torch.cuda.memory_allocated(plan.device))
    avail_bytes = free_bytes + cached_free
    full_bytes = _estimate_graph_bytes(plan, bsz, seq_len, save_intermediates=True)
    compact_bytes = _estimate_graph_bytes(plan, bsz, seq_len, save_intermediates=False)

    if full_bytes <= int(avail_bytes * 0.82):
        save_intermediates = True
    elif compact_bytes <= int(avail_bytes * 0.88):
        save_intermediates = False
    else:
        if is_global_main_process():
            logger.info(
                f"Qwen3 fast path: skipping CUDA graph capture for shape {(bsz, seq_len)} "
                f"(est {compact_bytes / 1e9:.2f} GB > 88% of {avail_bytes / 1e9:.2f} GB free); staying on fused eager."
            )
        return None

    try:
        buf = _allocate_graph_buffers(plan, bsz, seq_len, save_intermediates=save_intermediates)
        buf.hidden_in_2d.copy_(sample_hidden.detach().contiguous().view(-1, plan.hidden_size))
        buf.d_hidden_out_2d.zero_()

        fwd_graph, bwd_graph, cap_ctx = capture_dense_pair(
            plan.device,
            buf.saved_attn_out,
            graph_owned=plan.fa3_graph,
            forward=functools.partial(_run_graph_fwd_body, plan, buf, cos, sin),
            backward=lambda ctx, retain: _run_graph_bwd_body(plan, buf, cos, sin, ctx, retain_attn_graph=retain),
        )

        return _CapturedTrunkGraph(
            shape=(bsz, seq_len),
            buf=buf,
            attn_ctx=cap_ctx,
            cos=cos,
            sin=sin,
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
        )
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if is_global_main_process():
            logger.warning(
                f"Qwen3 fast path: CUDA graph capture fell back to fused eager for {(bsz, seq_len)} ({exc})."
            )
        torch.cuda.empty_cache()
        return None


def _all_trunk_grads_none(plan: _StaticPlan) -> bool:
    return all(p.grad is None for p in plan.all_params)


def _has_param_grad_hooks(plan: _StaticPlan) -> bool:
    return any(
        getattr(p, "_backward_hooks", None) or getattr(p, "_post_accumulate_grad_hooks", None) for p in plan.all_params
    )


class _Qwen3TrunkGraphFunction(torch.autograd.Function):
    """Single-edge autograd node for the CUDA-graphed trunk: replays ``G_fwd`` / ``G_bwd`` and binds pre-allocated
    static gradients directly onto ``param.grad`` without PyTorch's 397-tensor AccumulateGrad DtoD copy."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        plan: _StaticPlan,
        graph: _CapturedTrunkGraph,
    ) -> torch.Tensor:
        bsz, seq_len, hidden = hidden_states.shape
        graph.buf.hidden_in_2d.copy_(hidden_states.detach().contiguous().view(-1, hidden))
        graph.fwd_graph.replay()
        if plan.graph_run is not None:
            plan.graph_run.forwards += 1
        ctx.plan = plan
        ctx.graph = graph
        ctx.bsz = bsz
        ctx.seq_len = seq_len
        return graph.buf.hidden_out_2d.view(bsz, seq_len, hidden).clone()

    @staticmethod
    def backward(ctx, d_hidden_out: torch.Tensor):
        plan: _StaticPlan = ctx.plan
        graph: _CapturedTrunkGraph = ctx.graph

        if _all_trunk_grads_none(plan) and plan.weights_intact():
            graph.buf.d_hidden_out_2d.copy_(d_hidden_out.contiguous().view(-1, plan.hidden_size))
            graph.bwd_graph.replay()
            for p, g in zip(plan.all_params, graph.buf.param_grad_views, strict=True):
                p.grad = g
            if plan.graph_run is not None:
                plan.graph_run.replays += 1
                if plan.graph_run.replays == 1:
                    logger.info(f"Qwen3 first paired replay: cuda_graph_replays=1 shape={graph.shape}")
            return graph.buf.buf_a.view(ctx.bsz, ctx.seq_len, plan.hidden_size), None, None

        # Rare safety net: a caller populated p.grad between forward and backward. Read graph's saved tensors into
        # fresh gradient buffers without aliasing or clobbering existing p.grad.
        if plan.graph_run is not None:
            plan.graph_run.fallback("fused eager backward")
        buf = graph.buf
        saved_layers = [
            (
                buf.saved_x[i],
                buf.saved_rstd1[i],
                buf.saved_qkv[i],
                buf.saved_q_rstd[i],
                buf.saved_k_rstd[i],
                buf.saved_attn_out[i],
                graph.attn_ctx[i],
                buf.saved_res1[i],
                buf.saved_rstd2[i],
                buf.saved_gate_up[i],
            )
            for i in range(plan.num_layers)
        ]
        d_in, grads = _trunk_backward_eager(
            plan,
            d_hidden_out,
            graph.cos,
            graph.sin,
            saved_layers,
            buf.x_final,
            buf.rstd_final,
            bsz=ctx.bsz,
            seq_len=ctx.seq_len,
            in_place_gate_up=False,
        )
        for p, g in zip(plan.all_params, grads, strict=True):
            if p.grad is None:
                p.grad = g
            else:
                p.grad.add_(g)
        return d_in, None, None


class _Qwen3TrunkEagerFunction(torch.autograd.Function):
    """Single autograd node for the fused eager trunk (step-1 warmup, grad_accum > 1, multi-GPU, or tight VRAM)."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        plan: _StaticPlan,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *params: torch.Tensor,
    ) -> torch.Tensor:
        del params
        bsz, seq_len, _ = hidden_states.shape
        out, saved_layers, x_final, rstd_final = _trunk_forward_eager(plan, hidden_states, cos, sin)
        ctx.plan = plan
        ctx.cos = cos
        ctx.sin = sin
        ctx.bsz = bsz
        ctx.seq_len = seq_len
        ctx.saved_layers = saved_layers
        ctx.x_final = x_final
        ctx.rstd_final = rstd_final
        return out

    @staticmethod
    def backward(ctx, d_hidden_out: torch.Tensor):
        d_in, grads = _trunk_backward_eager(
            ctx.plan,
            d_hidden_out,
            ctx.cos,
            ctx.sin,
            ctx.saved_layers,
            ctx.x_final,
            ctx.rstd_final,
            bsz=ctx.bsz,
            seq_len=ctx.seq_len,
        )
        ctx.saved_layers = None
        ctx.x_final = None
        ctx.rstd_final = None
        return (d_in, None, None, None, *grads)


class _Qwen3FastState:
    def __init__(self, orig_forward, attn_hint: str | None, *, orig_unbound=None) -> None:
        self.orig_forward = orig_forward
        self.orig_unbound = orig_unbound
        self.attn_hint = attn_hint
        self.plan: _StaticPlan | None = None
        self.ineligible: bool = False
        self.warmed_shapes: set[tuple[int, int]] = set()
        self.eager_only_shapes: set[tuple[int, int]] = set()
        self.graph: _CapturedTrunkGraph | None = None
        self.graph_run = _GraphRun() if env_flag(QWEN3_FA3_GRAPH_ENV) else None
        if self.graph_run is not None:
            atexit.register(self.graph_run.report)

    def call_orig(self, owner: nn.Module, **kwargs: Any):
        if self.graph_run is not None:
            self.graph_run.fallback("stock backbone")
        if self.orig_unbound is not None:
            return self.orig_unbound(owner, **kwargs)
        return self.orig_forward(**kwargs)

    def invalidate(self) -> None:
        self.graph = None
        self.plan = None


def _can_use_trunk_graph(
    state: _Qwen3FastState,
    plan: _StaticPlan,
    hidden_states: torch.Tensor,
    shape: tuple[int, int],
) -> bool:
    """``_Qwen3TrunkGraphFunction`` takes only ``hidden_states`` (not ``*plan.all_params``) as its autograd tensor
    input, so frozen embeddings or detached ``inputs_embeds`` must stay on ``_Qwen3TrunkEagerFunction``."""
    return (
        get_global_world_size() == 1
        and hidden_states.requires_grad
        and shape not in state.eager_only_shapes
        and not torch.cuda.is_current_stream_capturing()
        and _all_trunk_grads_none(plan)
    )


def _is_standard_positions(plan: _StaticPlan, position_ids: torch.Tensor, seq_len: int) -> bool:
    if position_ids.ndim != 2 or position_ids.shape[-1] != seq_len:
        return False
    key = (seq_len, position_ids.device)
    ref = plan.arange_cache.get(key)
    if ref is None:
        if len(plan.arange_cache) >= 4:
            plan.arange_cache.clear()
        ref = torch.arange(seq_len, device=position_ids.device, dtype=position_ids.dtype).unsqueeze(0)
        plan.arange_cache[key] = ref
    return bool((position_ids == ref).all())


def _kwargs_allow_fast_path(kwargs: dict[str, Any]) -> bool:
    for key, val in kwargs.items():
        if key not in _BENIGN_KWARGS:
            return False
        if key in ("output_attentions", "output_hidden_states") and val:
            return False
        if key == "return_dict" and val is False:
            return False
        if key in ("past_key_values", "cache_position") and val is not None:
            return False
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    return not (
        (cu_q is not None or cu_k is not None)
        and (
            cu_q is None
            or cu_k is None
            or cu_q.numel() != 2
            or cu_k.numel() != 2
            or kwargs.get("max_length_q") is None
            or kwargs.get("max_length_k") is None
        )
    )


def _qwen3_fast_forward(
    self: nn.Module,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: Any = None,
    inputs_embeds: torch.FloatTensor | None = None,
    use_cache: bool | None = None,
    **kwargs: Any,
):
    state: _Qwen3FastState = getattr(self, _FAST_STATE_ATTR)

    def stock(embedded: torch.Tensor | None = None):
        # Late rejection must reuse the embedding lookup (and its tied-weight gradient slot).
        return state.call_orig(
            self,
            input_ids=input_ids if embedded is None else None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds if embedded is None else embedded,
            use_cache=use_cache,
            **kwargs,
        )

    if (
        not qwen3_fast_path_enabled()
        or state.ineligible
        or not self.training
        or not torch.is_grad_enabled()
        or getattr(self, "gradient_checkpointing", False)
        or cache is not None
        or use_cache is True
        or not _kwargs_allow_fast_path(kwargs)
    ):
        return stock()

    all_attended_hint = kwargs.get("halo_all_attended") is True
    cu_q = kwargs.get("cu_seq_lens_q")
    single_doc_varlen = False
    if cu_q is not None:
        ref_ids = input_ids if input_ids is not None else inputs_embeds
        if (
            ref_ids is not None
            and ref_ids.shape[0] == 1
            and kwargs.get("max_length_q") == ref_ids.shape[1]
            and kwargs.get("max_length_k") == ref_ids.shape[1]
        ):
            single_doc_varlen = True
        else:
            return stock()

    mask_unpadded = all_attended_hint or (
        attention_mask is not None and getattr(attention_mask, UNPADDED_MASK_ATTR, False) is True
    )
    if (
        not mask_unpadded
        and not single_doc_varlen
        and attention_mask is not None
        and (attention_mask.ndim != 2 or not bool(attention_mask.all()))
    ):
        return stock()

    if inputs_embeds is None:
        if input_ids is None:
            return stock()
        hidden_states = self.embed_tokens(input_ids)
    else:
        hidden_states = inputs_embeds

    if hidden_states.ndim != 3 or not hidden_states.is_cuda:
        return stock(hidden_states)

    plan = state.plan
    if plan is not None and (
        plan.dtype != hidden_states.dtype or plan.device != hidden_states.device or not plan.weights_intact()
    ):
        state.invalidate()
        plan = None

    if plan is None:
        plan = _build_static_plan(self, hidden_states.dtype, hidden_states.device, state.attn_hint)
        if plan is None:
            state.ineligible = True
            return stock(hidden_states)
        state.plan = plan
        plan.graph_run = state.graph_run
        if is_global_main_process():
            logger.info(
                f"Qwen3 fast path active: {plan.num_layers} layers, attn={plan.attn_backend}, "
                f"H={plan.hidden_size}, M={plan.intermediate_size}, {plan.num_q_heads}Q/{plan.num_kv_heads}KV."
            )

    bsz, seq_len, _ = hidden_states.shape
    if (
        not all_attended_hint
        and position_ids is not None
        and getattr(position_ids, MONOTONIC_POSITIONS_ATTR, False) is not True
        and not _is_standard_positions(plan, position_ids, seq_len)
    ):
        return stock(hidden_states)

    if adaptive_causal_attention_enabled():
        deterministic = flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled()
        resolved = resolve_adaptive_causal_runner(
            batch_size=bsz,
            seq_len=seq_len,
            num_q_heads=plan.num_q_heads,
            num_kv_heads=plan.num_kv_heads,
            head_dim=plan.head_dim,
            dtype=plan.dtype,
            device=plan.device,
            scale=plan.scale,
            training=True,
            deterministic=deterministic,
        )
        if resolved is not None:
            name, runner = resolved
            if plan.adaptive_attn_name != name:
                plan.adaptive_attn_name = name
                if plan.attn_backend == "flash_attention_3" and name.startswith("fa3_"):
                    plan.adaptive_attn_runner = None
                    plan.fa3_pack_gqa = "_pack_" in name
                    plan.fa3_num_splits = 1 if name.endswith("_s1") else 0
                else:
                    plan.adaptive_attn_runner = runner
                state.graph = None
                state.eager_only_shapes.discard((bsz, seq_len))

    cos, sin = _get_cos_sin(self, plan, hidden_states, seq_len)
    shape = (bsz, seq_len)

    graph: _CapturedTrunkGraph | None = None
    can_graph = _can_use_trunk_graph(state, plan, hidden_states, shape)
    run = plan.graph_run
    if run is not None:
        run.calls += 1
        if run.calls == 1:
            attention = plan.adaptive_attn_name or plan.attn_backend
            logger.info(f"Qwen3 graph first call: calls=1 shape={shape} attention={attention}")
    warmup = False
    if can_graph:
        if state.graph is not None and state.graph.shape == shape:
            graph = state.graph
        elif shape in state.warmed_shapes and not _has_param_grad_hooks(plan):
            # Step 2+ for this shape (after optimizer states are allocated on step 1): evict stale graph and capture.
            if state.graph is not None:
                state.graph = None
            captured = _capture_trunk_graph(plan, bsz, seq_len, hidden_states, cos, sin)
            if captured is not None:
                state.graph = captured
                graph = captured
            else:
                state.eager_only_shapes.add(shape)
        elif shape not in state.warmed_shapes:
            # Step 1 for this shape runs Layer 1 eager to warm Triton/cuBLAS/attention and let AdamW allocate states.
            state.warmed_shapes.add(shape)
            warmup = True

    if graph is not None:
        hidden_out = _Qwen3TrunkGraphFunction.apply(hidden_states, plan, graph)
    else:
        if run is not None:
            if warmup:
                run.warmups += 1
            else:
                run.fallback(f"fused eager {shape}")
        hidden_out = _Qwen3TrunkEagerFunction.apply(hidden_states, plan, cos, sin, *plan.all_params)
    return BaseModelOutputWithPast(last_hidden_state=hidden_out)


def _clone_packed_state_dict_hook(module: nn.Module, destination: dict[str, Any], prefix: str, local_metadata: dict):
    """Clone packed QKV/GateUp views inside ``state_dict()`` so safetensors never sees unintended shared storage."""
    state: _Qwen3FastState | None = getattr(module, _FAST_STATE_ATTR, None)
    if state is None or state.plan is None:
        return destination
    plan = state.plan
    ranges: list[tuple[torch.device, int, int]] = []
    for lp in plan.layers:
        ranges.append((lp.w_qkv.device, lp.w_qkv.data_ptr(), lp.w_qkv.data_ptr() + lp.w_qkv.nbytes))
        ranges.append((lp.w_gate_up.device, lp.w_gate_up.data_ptr(), lp.w_gate_up.data_ptr() + lp.w_gate_up.nbytes))
    for key, val in destination.items():
        if isinstance(val, torch.Tensor):
            ptr, dev = val.data_ptr(), val.device
            if any(dev == r_dev and r_lo <= ptr < r_hi for r_dev, r_lo, r_hi in ranges):
                destination[key] = val.clone()
    return destination


def _start_qwen3_fast_path_triton_precompile(model: nn.Module, config: Any) -> None:
    """Kick off parallel CPU-only Triton precompile for direct ``apply_qwen3_fast_path`` callers outside ``sft.py``."""
    first_param = next(model.parameters(), None)
    if first_param is None or not first_param.is_cuda:
        return
    hidden = getattr(config, "hidden_size", None)
    inter = getattr(config, "intermediate_size", None)
    hq = getattr(config, "num_attention_heads", None)
    hkv = getattr(config, "num_key_value_heads", hq)
    vocab = getattr(config, "vocab_size", None)
    if not all(isinstance(v, int) and v > 0 for v in (hidden, inter, hq, hkv, vocab)):
        return
    head_dim = getattr(config, "head_dim", None)
    if not isinstance(head_dim, int) or head_dim <= 0:
        head_dim = hidden // hq
    props = torch.cuda.get_device_properties(first_param.device)
    sm = props.major * 10 + props.minor
    pad_token_id = getattr(config, "pad_token_id", None)
    cfg = Qwen3TritonConfig(
        sm=sm,
        sm_count=props.multi_processor_count,
        dtype=first_param.dtype,
        hidden_size=hidden,
        intermediate_size=inter,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
        vocab_size=vocab,
        tie_word_embeddings=bool(getattr(config, "tie_word_embeddings", True)),
        pad_token_id=pad_token_id if isinstance(pad_token_id, int) else None,
        fast_path=True,
        exact_chunked_head_loss=is_exact_chunked_head_loss_enabled(),
        adaptive_causal=adaptive_causal_attention_enabled(),
    )
    start_qwen3_triton_precompile_async(build_qwen3_triton_compile_specs(cfg))


def apply_qwen3_fast_path(model: nn.Module, model_config=None, attn_implementation: str | None = None) -> bool:
    """Install the opt-in Qwen3 dense fast path on ``model``'s backbone when ``HALO_QWEN3_FAST_PATH`` is enabled.
    No-op when off or when ``model`` is not a dense ``qwen3`` decoder."""
    if not qwen3_fast_path_enabled():
        return False
    config = model_config or getattr(model, "config", None)
    if getattr(config, "model_type", None) != "qwen3":
        return False
    backbone = backbone_with_layers(model)
    if backbone is None or not hasattr(backbone, "rotary_emb") or not hasattr(backbone, "embed_tokens"):
        return False
    if hasattr(backbone, _FAST_STATE_ATTR):
        return True
    orig = backbone.forward
    orig_unbound = orig.__func__ if isinstance(orig, MethodType) and orig.__self__ is backbone else None
    setattr(
        backbone,
        _FAST_STATE_ATTR,
        _Qwen3FastState(None if orig_unbound is not None else orig, attn_implementation, orig_unbound=orig_unbound),
    )
    backbone_ref = weakref.ref(backbone)

    @functools.wraps(orig_unbound if orig_unbound is not None else orig)
    def _bound_fast_forward(*args: Any, **kwargs: Any):
        owner = backbone_ref()
        if owner is None:
            raise RuntimeError("Qwen3 backbone was garbage-collected before forward.")
        return _qwen3_fast_forward(owner, *args, **kwargs)

    backbone.forward = _bound_fast_forward
    backbone._register_state_dict_hook(_clone_packed_state_dict_hook)
    if qwen3_async_precompile_enabled() and torch.cuda.is_available():
        _start_qwen3_fast_path_triton_precompile(model, config)
    return True
