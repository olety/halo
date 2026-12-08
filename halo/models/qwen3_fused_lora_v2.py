"""Next-generation Qwen3 fused LoRA decoder block (``HALO_QWEN3_FUSED_LORA_V2=1``, off by default): lazily packed
frozen bases (``QKV`` and ``GateUp``) with zero-transpose cached FP8 weights and released BF16 storage, fused
shared-input Philox+``lora_A`` with RMSNorm reconstruction and in-place ``dx`` sum, fused ``SwiGLU+FP8+down.lora_A``
fwd/bwd with residual-fused up projection, and single-load Q+K norm+RoPE."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

from halo.env import env_flag, env_non_negative_int, env_str
from halo.kernels.frozen_fp8_linear import (
    dequantize_activation_1x128,
    dequantize_weight_128x128,
    linear_output_dtype,
    quantize_activation_1x128,
    quantize_concat_1x128,
    round_weight_128x128_,
    scaled_mm_blockwise,
)
from halo.kernels.qwen3_fused_lora import (
    _as_rows,
    _can_recompute_dropout,
    _llama_rms_norm_bwd_kernel,
    _llama_rms_norm_fwd_kernel,
    _norm_launch,
    kernels_apply,
    llama_rms_norm_eager,
)
from halo.kernels.qwen3_fused_lora_v2 import (
    FUSED_MAX_RANK,
    CachedFP8Weight,
    fp8_block_multiple,
    fused_qk_norm_rope,
    lora_up_add,
    packed2_lora_up,
    packed3_lora_up_split,
    quantize_weight_cached_128x128,
    shared_philox_lora_a_bwd,
    shared_philox_lora_a_fwd,
    swiglu_down_lora_a_bwd,
    swiglu_down_lora_a_fwd,
)
from halo.kernels.stock_dropout import philox_increment
from halo.models.micro_batch_dropout import stream_of
from halo.models.streamed_lora_linear import MIN_TOKENS_DEFAULT as STREAM_MIN_TOKENS_DEFAULT
from halo.models.streamed_lora_linear import MIN_TOKENS_SWITCH as STREAM_MIN_TOKENS_SWITCH
from halo.models.streamed_lora_linear import fp8_base_refusal

logger = logging.getLogger(__name__)

V2_SWITCH = "HALO_QWEN3_FUSED_LORA_V2"
V2_FP8_MIN_TOKENS_DEFAULT = 8192
FP8_EMULATE = "emulate"
_V2_STATE = "_halo_qwen3_flb_v2_state"
_FP8_ATTENTION_SWITCH = "HALO_QWEN3_LORA_FP8_ATTENTION_TOKENS"
_RECOMPUTE_DROPOUT_SWITCH = "HALO_QWEN3_LORA_RECOMPUTE_DROPOUT_TOKENS"


def v2_enabled() -> bool:
    """Whether the v2 packed/fused Qwen3 LoRA block path is enabled (off by default)."""
    return env_flag(V2_SWITCH, False)


def _norm_eps(module: nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        raise AttributeError(f"{type(module).__name__} has neither variance_epsilon nor eps")
    return float(eps)


def _base_linear(module: nn.Module) -> nn.Linear:
    return module.get_base_layer() if isinstance(module, LoraLinear) else module


def _rounded_rows(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return dequantize_activation_1x128(*quantize_activation_1x128(t), t.numel() // t.shape[-1]).to(dtype)


# --- RMSNorm / Residual+RMSNorm returning rstd for backward x/y reconstruction -------------------------------------


class _LlamaRMSNormWithRstd(torch.autograd.Function):
    """Llama-mode RMSNorm returning ``(y, rstd)`` so downstream LoRA backward reconstructs ``y`` without saving it."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        rows = _as_rows(x)
        w = weight.contiguous()
        n_rows, width = rows.shape
        y = torch.empty_like(rows)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _llama_rms_norm_fwd_kernel[(n_rows,)](
            rows, rows, w, rows, y, rstd, n_rows, width, eps, HAS_RES=False, **_norm_launch(width)
        )
        ctx.mark_non_differentiable(rstd)
        ctx.save_for_backward(rows, w, rstd)
        ctx.shape = x.shape
        return y.view(x.shape), rstd

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor, _grad_rstd):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        rows, weight, rstd = ctx.saved_tensors
        n_rows, width = rows.shape
        dy = _as_rows(grad_y)
        dx = torch.empty_like(rows, memory_format=torch.contiguous_format)
        _llama_rms_norm_bwd_kernel[(n_rows,)](
            rows, weight, rstd, dy, dy, dx, n_rows, width, rows.stride(0), dy.stride(0), dy.stride(0),
            HAS_DH=False, **_norm_launch(width),
        )  # fmt: skip
        return dx.view(ctx.shape), None, None


class _ResidualAddLlamaRMSNormWithRstd(torch.autograd.Function):
    """``(h = residual + x, y = LlamaRMSNorm(h), rstd)`` in one Triton pass."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        rows, res = _as_rows(x), _as_rows(residual)
        w = weight.contiguous()
        n_rows, width = rows.shape
        h = torch.empty_like(rows)
        y = torch.empty_like(rows)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _llama_rms_norm_fwd_kernel[(n_rows,)](
            rows, res, w, h, y, rstd, n_rows, width, eps, HAS_RES=True, **_norm_launch(width)
        )
        ctx.mark_non_differentiable(rstd)
        ctx.save_for_backward(h, w, rstd)
        ctx.shape = x.shape
        return h.view(x.shape), y.view(x.shape), rstd

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor | None, grad_y: torch.Tensor | None, _grad_rstd):
        need_x, need_res = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_x or need_res):
            return None, None, None, None
        h, weight, rstd = ctx.saved_tensors
        n_rows, width = h.shape
        if grad_y is None:
            return (grad_h if need_x else None), (grad_h if need_res else None), None, None
        dy = _as_rows(grad_y)
        dh = _as_rows(grad_h) if grad_h is not None else dy
        d_total = torch.empty_like(h, memory_format=torch.contiguous_format)
        _llama_rms_norm_bwd_kernel[(n_rows,)](
            h, weight, rstd, dy, dh, d_total, n_rows, width, h.stride(0), dy.stride(0), dh.stride(0),
            HAS_DH=grad_h is not None, **_norm_launch(width),
        )  # fmt: skip
        d_view = d_total.view(ctx.shape)
        return (d_view if need_x else None), (d_view if need_res else None), None, None


def _rms_norm_with_rstd(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        kernels_apply(x)
        and x.numel() > 0
        and x.dtype == weight.dtype
        and weight.ndim == 1
        and weight.shape[0] == x.shape[-1]
        and not weight.requires_grad
    ):
        return _LlamaRMSNormWithRstd.apply(x, weight, eps)
    x32 = x.detach().float()
    rstd = torch.rsqrt(x32.pow(2).mean(-1) + eps).reshape(-1)
    return llama_rms_norm_eager(x, weight, eps), rstd


def _residual_add_rms_norm_with_rstd(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        kernels_apply(x)
        and x.numel() > 0
        and x.shape == residual.shape
        and x.dtype == residual.dtype == weight.dtype
        and weight.ndim == 1
        and weight.shape[0] == x.shape[-1]
        and not weight.requires_grad
    ):
        return _ResidualAddLlamaRMSNormWithRstd.apply(x, residual, weight, eps)
    h = residual + x
    h32 = h.detach().float()
    rstd = torch.rsqrt(h32.pow(2).mean(-1) + eps).reshape(-1)
    return h, llama_rms_norm_eager(h, weight, eps), rstd


# --- Per-layer packed base weights (BF16 / emulated / zero-transpose cached FP8) -----------------------------------


@dataclass
class _V2LayerState:
    """Packed frozen base weights and transient FP8 gradient hand-off for one ``Qwen3DecoderLayer``."""

    n_q: int = 0
    n_k: int = 0
    n_v: int = 0
    n_i: int = 0
    w_qkv: torch.Tensor | None = None
    w_o: torch.Tensor | None = None
    w_gate_up: torch.Tensor | None = None
    w_down: torch.Tensor | None = None
    fp8_qkv: CachedFP8Weight | None = None
    fp8_o: CachedFP8Weight | None = None
    fp8_gate_up: CachedFP8Weight | None = None
    fp8_down: CachedFP8Weight | None = None
    fp8_mlp_refused: bool = False
    fp8_attn_refused: bool = False
    emulated_rounded: bool = False
    released_attn_bf16: bool = False
    released_mlp_bf16: bool = False
    dgu_fp8_stash: dict[int, tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]] = field(default_factory=dict)

    def stash_dgu_fp8(self, tensor: torch.Tensor, fp8_pair: tuple[torch.Tensor, torch.Tensor]) -> None:
        self.dgu_fp8_stash.clear()
        self.dgu_fp8_stash[id(tensor)] = (tensor, fp8_pair)

    def pop_dgu_fp8(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        entry = self.dgu_fp8_stash.pop(id(tensor), None)
        if entry is not None and entry[0] is tensor:
            return entry[1]
        return None


def _release_param(linear: nn.Linear) -> None:
    w = linear.weight
    linear.weight = nn.Parameter(torch.empty(0, dtype=w.dtype, device=w.device), requires_grad=False)


def _prepare_layer_state(layer: nn.Module, want_mlp_fp8: bool | str, want_attn_fp8: bool | str) -> _V2LayerState:
    """Lazily pack ``q|k|v`` and ``gate|up`` frozen weights (zero extra VRAM) and quantize active halves to cached FP8."""
    state: _V2LayerState | None = getattr(layer, _V2_STATE, None)
    attn, mlp = layer.self_attn, layer.mlp
    q_b, k_b, v_b, o_b = (
        _base_linear(attn.q_proj),
        _base_linear(attn.k_proj),
        _base_linear(attn.v_proj),
        _base_linear(attn.o_proj),
    )
    g_b, u_b, d_b = _base_linear(mlp.gate_proj), _base_linear(mlp.up_proj), _base_linear(mlp.down_proj)

    if state is None:
        state = _V2LayerState(
            n_q=q_b.out_features,
            n_k=k_b.out_features,
            n_v=v_b.out_features,
            n_i=g_b.out_features,
        )
        setattr(layer, _V2_STATE, state)

    if (want_mlp_fp8 == FP8_EMULATE or want_attn_fp8 == FP8_EMULATE) and not state.emulated_rounded:
        if not state.released_attn_bf16:
            for base in (q_b, k_b, v_b, o_b):
                round_weight_128x128_(base.weight)
        if not state.released_mlp_bf16:
            for base in (g_b, u_b, d_b):
                round_weight_128x128_(base.weight)
        state.emulated_rounded = True

    if state.w_qkv is None and not state.released_attn_bf16:
        with torch.no_grad():
            w_qkv = torch.cat((q_b.weight.data, k_b.weight.data, v_b.weight.data), dim=0).contiguous()
            q_b.weight = nn.Parameter(w_qkv[: state.n_q], requires_grad=False)
            k_b.weight = nn.Parameter(w_qkv[state.n_q : state.n_q + state.n_k], requires_grad=False)
            v_b.weight = nn.Parameter(w_qkv[state.n_q + state.n_k :], requires_grad=False)
            state.w_qkv = w_qkv
            state.w_o = o_b.weight.data

    if state.w_gate_up is None and not state.released_mlp_bf16:
        with torch.no_grad():
            w_gu = torch.cat((g_b.weight.data, u_b.weight.data), dim=0).contiguous()
            g_b.weight = nn.Parameter(w_gu[: state.n_i], requires_grad=False)
            u_b.weight = nn.Parameter(w_gu[state.n_i :], requires_grad=False)
            state.w_gate_up = w_gu
            state.w_down = d_b.weight.data

    if want_mlp_fp8 is True and state.fp8_gate_up is None and not state.fp8_mlp_refused:
        mlp_bases = (g_b, u_b, d_b)
        widths_ok = all(fp8_block_multiple(b.out_features) and fp8_block_multiple(b.in_features) for b in mlp_bases)
        if not widths_ok or any(fp8_base_refusal(b) is not None for b in mlp_bases):
            state.fp8_mlp_refused = True
        else:
            state.fp8_gate_up = quantize_weight_cached_128x128(state.w_gate_up)
            state.fp8_down = quantize_weight_cached_128x128(state.w_down)
            for base in mlp_bases:
                _release_param(base)
            state.w_gate_up = state.w_down = None
            state.released_mlp_bf16 = True

    if want_attn_fp8 is True and state.fp8_qkv is None and not state.fp8_attn_refused:
        attn_bases = (q_b, k_b, v_b, o_b)
        widths_ok = all(fp8_block_multiple(b.out_features) and fp8_block_multiple(b.in_features) for b in attn_bases)
        if not widths_ok or any(fp8_base_refusal(b) is not None for b in attn_bases):
            state.fp8_attn_refused = True
        else:
            state.fp8_qkv = quantize_weight_cached_128x128(state.w_qkv)
            state.fp8_o = quantize_weight_cached_128x128(state.w_o)
            for base in attn_bases:
                _release_param(base)
            state.w_qkv = state.w_o = None
            state.released_attn_bf16 = True

    return state


@contextlib.contextmanager
def restore_released_bf16_weights(layer: nn.Module):
    """Temporarily dequantize cached FP8 bases onto ``layer`` if BF16 storage was released (for cached generation)."""
    state: _V2LayerState | None = getattr(layer, _V2_STATE, None)
    if state is None or not (state.released_attn_bf16 or state.released_mlp_bf16):
        yield
        return
    attn, mlp = layer.self_attn, layer.mlp
    to_restore: list[tuple[nn.Linear, torch.Tensor]] = []
    if state.released_attn_bf16 and state.fp8_qkv is not None and state.fp8_o is not None:
        w_qkv = dequantize_weight_128x128(state.fp8_qkv.weight)
        w_o = dequantize_weight_128x128(state.fp8_o.weight)
        to_restore.extend(
            (
                (_base_linear(attn.q_proj), w_qkv[: state.n_q]),
                (_base_linear(attn.k_proj), w_qkv[state.n_q : state.n_q + state.n_k]),
                (_base_linear(attn.v_proj), w_qkv[state.n_q + state.n_k :]),
                (_base_linear(attn.o_proj), w_o),
            )
        )
    if state.released_mlp_bf16 and state.fp8_gate_up is not None and state.fp8_down is not None:
        w_gu = dequantize_weight_128x128(state.fp8_gate_up.weight)
        w_down = dequantize_weight_128x128(state.fp8_down.weight)
        to_restore.extend(
            (
                (_base_linear(mlp.gate_proj), w_gu[: state.n_i]),
                (_base_linear(mlp.up_proj), w_gu[state.n_i :]),
                (_base_linear(mlp.down_proj), w_down),
            )
        )
    saved = [(base, base.weight) for base, _ in to_restore]
    try:
        for base, tensor in to_restore:
            base.weight = nn.Parameter(tensor, requires_grad=False)
        yield
    finally:
        for base, old in saved:
            base.weight = old


# --- Philox dropout spec drawing in exact stock order --------------------------------------------------------------


def _draw_philox_spec(
    dropout: nn.Module, lora_a: nn.Linear, x: torch.Tensor, *, allow_recompute: bool
) -> tuple[float, int, int, int, int] | None:
    """Return ``(p, numel, first, seed, offset)`` for fused Philox dropout, or ``None`` if eager dropout must run."""
    if type(dropout) is nn.Identity or not dropout.training or dropout.p == 0.0:
        return (0.0, 0, 0, 0, 0)
    if not (allow_recompute and _can_recompute_dropout(dropout, lora_a, x)):
        return None
    stream = stream_of(dropout)
    if stream is not None:
        numel, first, seed, offset = stream.draw(dropout, x)
        return (dropout.p, numel, first, seed, offset)
    gen = torch.cuda.default_generators[x.device.index]
    seed, offset = gen.initial_seed(), gen.get_offset()
    gen.set_offset(offset + philox_increment(x.numel(), x.device))
    return (dropout.p, x.numel(), 0, seed, offset)


# --- Fused autograd projections (packed base + fused Philox lora_A + packed lora_B up) -----------------------------


def _base_fwd_2d(
    rows: torch.Tensor,
    w_bf16: torch.Tensor | None,
    fp8: CachedFP8Weight | None,
    emulate: bool,
    x_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    if fp8 is not None:
        q_x, s_x = quantize_activation_1x128(rows) if x_fp8 is None else x_fp8
        return scaled_mm_blockwise(q_x, s_x, fp8.qdata.t(), fp8.scale_fwd, linear_output_dtype(rows), rows.shape[0])
    if emulate:
        dtype = linear_output_dtype(rows)
        with torch.autocast(rows.device.type, enabled=False):
            return torch.mm(_rounded_rows(rows, dtype), w_bf16.t().to(dtype))
    return torch.mm(rows, w_bf16.t())


def _base_bwd_2d(
    dy: torch.Tensor,
    w_bf16: torch.Tensor | None,
    fp8: CachedFP8Weight | None,
    emulate: bool,
    x_dtype: torch.dtype,
    dy_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    if fp8 is not None:
        q_dy, s_dy = quantize_activation_1x128(dy) if dy_fp8 is None else dy_fp8
        return scaled_mm_blockwise(q_dy, s_dy, fp8.qdata_t.t(), fp8.scale_bwd, x_dtype, dy.shape[0])
    if emulate:
        with torch.autocast(dy.device.type, enabled=False):
            return torch.mm(_rounded_rows(dy, x_dtype), w_bf16.to(x_dtype))
    return torch.mm(dy, w_bf16)


class _FusedPackedQKV(torch.autograd.Function):
    """Packed frozen QKV GEMM + 3-adapter fused Philox ``lora_A`` + 3-way split ``lora_up``; backward reconstructs
    RMSNorm ``x`` from ``(raw, norm_w, rstd)`` and accumulates ``dx_lora`` in place onto ``dx_base``."""

    @staticmethod
    def forward(
        ctx,
        raw_detached: torch.Tensor,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        rstd_detached: torch.Tensor,
        w_qa: torch.Tensor,
        w_qb: torch.Tensor,
        w_ka: torch.Tensor,
        w_kb: torch.Tensor,
        w_va: torch.Tensor,
        w_vb: torch.Tensor,
        state: _V2LayerState,
        specs: tuple[tuple, tuple, tuple],
        scalings: tuple[float, float, float],
        use_fp8: bool,
        emulate: bool,
        use_stream: bool,
    ):
        rows = _as_rows(x)
        fp8 = state.fp8_qkv if use_fp8 else None
        base_qkv = _base_fwd_2d(rows, state.w_qkv, fp8, emulate)
        hq, hk, hv = shared_philox_lora_a_fwd(rows, (w_qa, w_ka, w_va), specs)
        sq, sk, sv = scalings
        if use_stream:
            q_out, k_out, v_out = packed3_lora_up_split(base_qkv, hq, w_qb, sq, hk, w_kb, sk, hv, w_vb, sv)
        else:
            n_q, n_k = state.n_q, state.n_k
            q_out = torch.addmm(base_qkv[:, :n_q].contiguous(), hq, w_qb.t(), alpha=sq)
            k_out = torch.addmm(base_qkv[:, n_q : n_q + n_k].contiguous(), hk, w_kb.t(), alpha=sk)
            v_out = torch.addmm(base_qkv[:, n_q + n_k :].contiguous(), hv, w_vb.t(), alpha=sv)
        ctx.save_for_backward(
            _as_rows(raw_detached),
            norm_w.contiguous(),
            rstd_detached,
            hq,
            hk,
            hv,
            w_qa,
            w_qb,
            w_ka,
            w_kb,
            w_va,
            w_vb,
        )
        ctx.meta = (state, specs, scalings, use_fp8, emulate, x.shape, x.dtype)
        return (
            q_out.view(*x.shape[:-1], state.n_q),
            k_out.view(*x.shape[:-1], state.n_k),
            v_out.view(*x.shape[:-1], state.n_v),
        )

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor):
        raw, norm_w, rstd, hq, hk, hv, w_qa, w_qb, w_ka, w_kb, w_va, w_vb = ctx.saved_tensors
        state, specs, (sq, sk, sv), use_fp8, emulate, x_shape, x_dtype = ctx.meta
        need_dx = ctx.needs_input_grad[1]
        need_dqa, need_dqb = ctx.needs_input_grad[4], ctx.needs_input_grad[5]
        need_dka, need_dkb = ctx.needs_input_grad[6], ctx.needs_input_grad[7]
        need_dva, need_dvb = ctx.needs_input_grad[8], ctx.needs_input_grad[9]

        gq = _as_rows(grad_q).to(x_dtype)
        gk = _as_rows(grad_k).to(x_dtype)
        gv = _as_rows(grad_v).to(x_dtype)
        m = gq.shape[0]

        dw_qb = torch.mm(gq.t(), hq).mul_(sq) if need_dqb else None
        dw_kb = torch.mm(gk.t(), hk).mul_(sk) if need_dkb else None
        dw_vb = torch.mm(gv.t(), hv).mul_(sv) if need_dvb else None

        gh_q = torch.mm(gq, w_qb).mul_(sq) if (need_dx or need_dqa) else gq.new_zeros((m, w_qa.shape[0]))
        gh_k = torch.mm(gk, w_kb).mul_(sk) if (need_dx or need_dka) else gk.new_zeros((m, w_ka.shape[0]))
        gh_v = torch.mm(gv, w_vb).mul_(sv) if (need_dx or need_dva) else gv.new_zeros((m, w_va.shape[0]))

        dx_base = None
        if need_dx:
            fp8 = state.fp8_qkv if use_fp8 else None
            if fp8 is not None:
                q_cat, s_cat = quantize_concat_1x128(
                    (gq, gk, gv, None), (state.n_q, state.n_k, state.n_v, 0), m, x_dtype
                )
                dx_base = scaled_mm_blockwise(q_cat, s_cat, fp8.qdata_t.t(), fp8.scale_bwd, x_dtype, m)
            elif emulate:
                q_cat, s_cat = quantize_concat_1x128(
                    (gq, gk, gv, None), (state.n_q, state.n_k, state.n_v, 0), m, x_dtype
                )
                dy_r = dequantize_activation_1x128(q_cat, s_cat, m).to(x_dtype)
                with torch.autocast(gq.device.type, enabled=False):
                    dx_base = torch.mm(dy_r, state.w_qkv.to(x_dtype))
            else:
                n_q, n_k = state.n_q, state.n_k
                dx_base = torch.mm(gq, state.w_qkv[:n_q])
                dx_base.addmm_(gk, state.w_qkv[n_q : n_q + n_k])
                dx_base.addmm_(gv, state.w_qkv[n_q + n_k :])

        dx, (dw_qa, dw_ka, dw_va) = shared_philox_lora_a_bwd(
            raw,
            norm_w,
            rstd,
            (gh_q, gh_k, gh_v),
            (w_qa, w_ka, w_va),
            specs,
            dx_accum=dx_base,
            need_dx=need_dx,
            need_dws=(need_dqa, need_dka, need_dva),
        )
        return (
            None,
            None if dx is None else dx.view(x_shape),
            None,
            None,
            dw_qa,
            dw_qb,
            dw_ka,
            dw_kb,
            dw_va,
            dw_vb,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedOProj(torch.autograd.Function):
    """Frozen ``o_proj`` GEMM + fused Philox ``o.lora_A`` + streamed ``o.lora_B`` up; in-place ``dx`` sum."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_oa: torch.Tensor,
        w_ob: torch.Tensor,
        state: _V2LayerState,
        spec: tuple,
        scaling: float,
        use_fp8: bool,
        emulate: bool,
        use_stream: bool,
    ):
        rows = _as_rows(x)
        fp8 = state.fp8_o if use_fp8 else None
        base_o = _base_fwd_2d(rows, state.w_o, fp8, emulate)
        (ho,) = shared_philox_lora_a_fwd(rows, (w_oa,), (spec,))
        if use_stream:
            out = lora_up_add(base_o, ho, w_ob, scaling)
        else:
            out = torch.addmm(base_o, ho, w_ob.t(), alpha=scaling)
        ctx.save_for_backward(rows, ho, w_oa, w_ob)
        ctx.meta = (state, spec, scaling, use_fp8, emulate, x.shape, x.dtype)
        return out.view(*x.shape[:-1], w_ob.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows, ho, w_oa, w_ob = ctx.saved_tensors
        state, spec, scaling, use_fp8, emulate, x_shape, x_dtype = ctx.meta
        need_dx, need_da, need_db = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        go = _as_rows(grad_out).to(x_dtype)
        dw_ob = torch.mm(go.t(), ho).mul_(scaling) if need_db else None
        gh_o = torch.mm(go, w_ob).mul_(scaling) if (need_dx or need_da) else go.new_zeros((go.shape[0], w_oa.shape[0]))
        dx_base = _base_bwd_2d(go, state.w_o, state.fp8_o if use_fp8 else None, emulate, x_dtype) if need_dx else None
        dx, (dw_oa,) = shared_philox_lora_a_bwd(
            rows,
            None,
            None,
            (gh_o,),
            (w_oa,),
            (spec,),
            dx_accum=dx_base,
            need_dx=need_dx,
            need_dws=(need_da,),
        )
        return (None if dx is None else dx.view(x_shape)), dw_oa, dw_ob, None, None, None, None, None, None


class _FusedPackedGateUp(torch.autograd.Function):
    """Packed frozen ``gate|up`` GEMM + 2-adapter fused Philox ``lora_A`` + packed 2-way ``lora_up`` -> contiguous
    ``gate_up [M, 2*I]``; backward consumes pre-quantized ``d_gate_up`` FP8 from stash and reconstructs ``y``."""

    @staticmethod
    def forward(
        ctx,
        h_detached: torch.Tensor,
        y: torch.Tensor,
        norm_w: torch.Tensor,
        rstd_detached: torch.Tensor,
        w_ga: torch.Tensor,
        w_gb: torch.Tensor,
        w_ua: torch.Tensor,
        w_ub: torch.Tensor,
        state: _V2LayerState,
        specs: tuple[tuple, tuple],
        scalings: tuple[float, float],
        use_fp8: bool,
        emulate: bool,
        use_stream: bool,
    ):
        rows = _as_rows(y)
        fp8 = state.fp8_gate_up if use_fp8 else None
        base_gu = _base_fwd_2d(rows, state.w_gate_up, fp8, emulate)
        hg, hu = shared_philox_lora_a_fwd(rows, (w_ga, w_ua), specs)
        sg, su = scalings
        if use_stream:
            gu_out = packed2_lora_up(base_gu, hg, w_gb, sg, hu, w_ub, su)
        else:
            n_i = state.n_i
            gu_out = torch.empty_like(base_gu)
            gu_out[:, :n_i] = torch.addmm(base_gu[:, :n_i], hg, w_gb.t(), alpha=sg)
            gu_out[:, n_i:] = torch.addmm(base_gu[:, n_i:], hu, w_ub.t(), alpha=su)
        ctx.save_for_backward(_as_rows(h_detached), norm_w.contiguous(), rstd_detached, hg, hu, w_ga, w_gb, w_ua, w_ub)
        ctx.meta = (state, specs, scalings, use_fp8, emulate, y.shape, y.dtype)
        return gu_out

    @staticmethod
    def backward(ctx, grad_gu: torch.Tensor):
        h_raw, norm_w, rstd, hg, hu, w_ga, w_gb, w_ua, w_ub = ctx.saved_tensors
        state, specs, (sg, su), use_fp8, emulate, y_shape, y_dtype = ctx.meta
        need_dy = ctx.needs_input_grad[1]
        need_dga, need_dgb = ctx.needs_input_grad[4], ctx.needs_input_grad[5]
        need_dua, need_dub = ctx.needs_input_grad[6], ctx.needs_input_grad[7]

        stashed_fp8 = state.pop_dgu_fp8(grad_gu) if use_fp8 else None
        ggu = _as_rows(grad_gu).to(y_dtype)
        n_i = state.n_i
        gg, gu = ggu[:, :n_i], ggu[:, n_i:]
        m = ggu.shape[0]

        dw_gb = torch.mm(gg.t(), hg).mul_(sg) if need_dgb else None
        dw_ub = torch.mm(gu.t(), hu).mul_(su) if need_dub else None
        gh_g = torch.mm(gg, w_gb).mul_(sg) if (need_dy or need_dga) else gg.new_zeros((m, w_ga.shape[0]))
        gh_u = torch.mm(gu, w_ub).mul_(su) if (need_dy or need_dua) else gu.new_zeros((m, w_ua.shape[0]))

        dy_base = (
            _base_bwd_2d(
                ggu,
                state.w_gate_up,
                state.fp8_gate_up if use_fp8 else None,
                emulate,
                y_dtype,
                dy_fp8=stashed_fp8,
            )
            if need_dy
            else None
        )
        dy, (dw_ga, dw_ua) = shared_philox_lora_a_bwd(
            h_raw,
            norm_w,
            rstd,
            (gh_g, gh_u),
            (w_ga, w_ua),
            specs,
            dx_accum=dy_base,
            need_dx=need_dy,
            need_dws=(need_dga, need_dua),
        )
        return (
            None,
            None if dy is None else dy.view(y_shape),
            None,
            None,
            dw_ga,
            dw_gb,
            dw_ua,
            dw_ub,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedSwiGLUDownResidual(torch.autograd.Function):
    """One-pass ``SwiGLU(gate, up) + (FP8 quant) + down.lora_A`` -> frozen ``down`` base -> ``residual + base + lora_B``
    in one epilogue; backward fuses ``down.lora_A`` bwd + ``dact_base + dact_lora`` + ``SwiGLU_bwd`` + ``d_gate_up``
    FP8 quant into one pass."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        residual: torch.Tensor,
        w_da: torch.Tensor,
        w_db: torch.Tensor,
        state: _V2LayerState,
        spec: tuple,
        scaling: float,
        use_fp8: bool,
        emulate: bool,
        use_stream: bool,
    ):
        n_i = state.n_i
        gate, up = gate_up[:, :n_i], gate_up[:, n_i:]
        fp8 = state.fp8_down if use_fp8 else None
        act_bf16, act_fp8, hd = swiglu_down_lora_a_fwd(
            gate,
            up,
            w_da,
            spec,
            write_bf16=fp8 is None,
            write_fp8=fp8 is not None,
        )
        if fp8 is not None:
            down_base = scaled_mm_blockwise(
                act_fp8[0], act_fp8[1], fp8.qdata.t(), fp8.scale_fwd, linear_output_dtype(gate_up), gate_up.shape[0]
            )
        else:
            down_base = _base_fwd_2d(act_bf16, state.w_down, None, emulate)
        res_2d = _as_rows(residual)
        if use_stream:
            out = lora_up_add(down_base, hd, w_db, scaling, residual=res_2d)
        else:
            out = res_2d + torch.addmm(down_base, hd, w_db.t(), alpha=scaling)
        ctx.save_for_backward(gate_up, hd, w_da, w_db)
        ctx.meta = (state, spec, scaling, use_fp8, emulate, residual.shape, gate_up.dtype)
        return out.view(residual.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_up, hd, w_da, w_db = ctx.saved_tensors
        state, spec, scaling, use_fp8, emulate, res_shape, act_dtype = ctx.meta
        need_dgu = ctx.needs_input_grad[0]
        need_dres = ctx.needs_input_grad[1]
        need_dda, need_ddb = ctx.needs_input_grad[2], ctx.needs_input_grad[3]

        go = _as_rows(grad_out).to(act_dtype)
        dw_db = torch.mm(go.t(), hd).mul_(scaling) if need_ddb else None
        gh_d = (
            torch.mm(go, w_db).mul_(scaling) if (need_dgu or need_dda) else go.new_zeros((go.shape[0], w_da.shape[0]))
        )
        d_res = grad_out if need_dres else None

        if not (need_dgu or need_dda):
            return None, d_res, None, dw_db, None, None, None, None, None, None

        dact_base = (
            _base_bwd_2d(go, state.w_down, state.fp8_down if use_fp8 else None, emulate, act_dtype)
            if need_dgu
            else go.new_zeros((go.shape[0], state.n_i))
        )
        n_i = state.n_i
        write_dgu_fp8 = need_dgu and use_fp8 and state.fp8_gate_up is not None and not emulate
        d_gate_up, dgu_fp8, dw_da = swiglu_down_lora_a_bwd(
            gate_up[:, :n_i],
            gate_up[:, n_i:],
            dact_base,
            gh_d,
            w_da,
            spec,
            need_dw=need_dda,
            write_fp8=write_dgu_fp8,
        )
        if write_dgu_fp8 and dgu_fp8 is not None:
            state.stash_dgu_fp8(d_gate_up, dgu_fp8)
        return (d_gate_up if need_dgu else None), d_res, dw_da, dw_db, None, None, None, None, None, None


# --- Full v2 Qwen3DecoderLayer forward -----------------------------------------------------------------------------


def _v2_can_run_layer(layer: nn.Module, x: torch.Tensor) -> bool:
    """Whether all 7 adapters of ``layer`` match v2's fused-projection contract (unmerged, active, same dtype, r<=64)."""
    attn, mlp = layer.self_attn, layer.mlp
    projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    device = x.device.type
    if torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) != x.dtype:
        return False
    ranks: dict[str, int] = {}
    for proj in projs:
        if proj.disable_adapters or proj.merged:
            return False
        adapter = proj.active_adapters[0]
        la, lb = proj.lora_A[adapter], proj.lora_B[adapter]
        if la.weight.dtype != x.dtype or lb.weight.dtype != x.dtype:
            return False
        if la.weight.shape[0] > FUSED_MAX_RANK:
            return False
    # Q/K/V must share rank; Gate/Up must share rank (always true in standard PEFT LoRA).
    q_r = attn.q_proj.lora_A[attn.q_proj.active_adapters[0]].weight.shape[0]
    k_r = attn.k_proj.lora_A[attn.k_proj.active_adapters[0]].weight.shape[0]
    v_r = attn.v_proj.lora_A[attn.v_proj.active_adapters[0]].weight.shape[0]
    g_r = mlp.gate_proj.lora_A[mlp.gate_proj.active_adapters[0]].weight.shape[0]
    u_r = mlp.up_proj.lora_A[mlp.up_proj.active_adapters[0]].weight.shape[0]
    ranks["qkv"] = q_r
    return q_r == k_r == v_r and g_r == u_r and ranks["qkv"] >= 1


def _adapter_parts(proj: LoraLinear) -> tuple[nn.Module, nn.Linear, nn.Linear, float]:
    adapter = proj.active_adapters[0]
    return proj.lora_dropout[adapter], proj.lora_A[adapter], proj.lora_B[adapter], float(proj.scaling[adapter])


def qwen3_fused_decoder_layer_forward_v2(
    layer: nn.Module,
    fallback_v1: Callable[[], torch.Tensor],
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    fp8_mode: bool | str,
    kwargs: dict,
) -> torch.Tensor:
    """Packed-base, fused-Philox, residual-fused v2 forward of a validated ``Qwen3DecoderLayer``."""
    n_tokens = hidden_states.numel() // hidden_states.shape[-1]
    min_tokens = env_non_negative_int(STREAM_MIN_TOKENS_SWITCH, STREAM_MIN_TOKENS_DEFAULT)
    prev_state: _V2LayerState | None = getattr(layer, _V2_STATE, None)
    released_any = prev_state is not None and (prev_state.released_attn_bf16 or prev_state.released_mlp_bf16)
    if (n_tokens < min_tokens and not released_any) or not _v2_can_run_layer(layer, hidden_states):
        with restore_released_bf16_weights(layer):
            return fallback_v1()

    attn, mlp = layer.self_attn, layer.mlp
    stream = kernels_apply(hidden_states) or n_tokens >= min_tokens

    # Under v2, packed QKV/GateUp + zero-transpose cached FP8 wins from 8,192 tokens across all 4 projections.
    raw_attn_floor = env_str(_FP8_ATTENTION_SWITCH)
    attn_fp8_floor = int(raw_attn_floor) if raw_attn_floor is not None else V2_FP8_MIN_TOKENS_DEFAULT
    raw_recomp_floor = env_str(_RECOMPUTE_DROPOUT_SWITCH)
    recomp_floor = int(raw_recomp_floor) if raw_recomp_floor is not None else 1
    allow_recompute = n_tokens >= recomp_floor

    fp8_active = fp8_mode if (fp8_mode and n_tokens >= V2_FP8_MIN_TOKENS_DEFAULT) else False
    attn_fp8_active = fp8_active if n_tokens >= attn_fp8_floor else False
    if prev_state is not None:
        if prev_state.released_mlp_bf16:
            fp8_active = True
        if prev_state.released_attn_bf16:
            attn_fp8_active = True

    state = _prepare_layer_state(layer, fp8_active, attn_fp8_active)
    use_fp8_mlp = fp8_active is True and state.fp8_gate_up is not None
    use_fp8_attn = attn_fp8_active is True and state.fp8_qkv is not None
    emulate_mlp = fp8_active == FP8_EMULATE
    emulate_attn = attn_fp8_active == FP8_EMULATE

    q_drop, q_a, q_b, q_s = _adapter_parts(attn.q_proj)
    k_drop, k_a, k_b, k_s = _adapter_parts(attn.k_proj)
    v_drop, v_a, v_b, v_s = _adapter_parts(attn.v_proj)
    o_drop, o_a, o_b, o_s = _adapter_parts(attn.o_proj)
    g_drop, g_a, g_b, g_s = _adapter_parts(mlp.gate_proj)
    u_drop, u_a, u_b, u_s = _adapter_parts(mlp.up_proj)
    d_drop, d_a, d_b, d_s = _adapter_parts(mlp.down_proj)

    # Guard before drawing any RNG: if any active dropout cannot fuse Philox (e.g., CPU with p > 0), delegate cleanly
    # to v1 (preserving exact stock dropout RNG order).
    residual = hidden_states
    in_norm = layer.input_layernorm
    x, rstd_in = _rms_norm_with_rstd(hidden_states, in_norm.weight, _norm_eps(in_norm))

    if any(
        type(d) is nn.Dropout
        and d.training
        and d.p > 0.0
        and not (allow_recompute and _can_recompute_dropout(d, la, x))
        for d, la in (
            (q_drop, q_a),
            (k_drop, k_a),
            (v_drop, v_a),
            (o_drop, o_a),
            (g_drop, g_a),
            (u_drop, u_a),
            (d_drop, d_a),
        )
    ):
        with restore_released_bf16_weights(layer):
            return fallback_v1()

    spec_q = _draw_philox_spec(q_drop, q_a, x, allow_recompute=allow_recompute)
    spec_k = _draw_philox_spec(k_drop, k_a, x, allow_recompute=allow_recompute)
    spec_v = _draw_philox_spec(v_drop, v_a, x, allow_recompute=allow_recompute)
    assert spec_q is not None and spec_k is not None and spec_v is not None

    query, key, value = _FusedPackedQKV.apply(
        hidden_states.detach(),
        x,
        in_norm.weight,
        rstd_in.detach(),
        q_a.weight,
        q_b.weight,
        k_a.weight,
        k_b.weight,
        v_a.weight,
        v_b.weight,
        state,
        (spec_q, spec_k, spec_v),
        (q_s, k_s, v_s),
        use_fp8_attn,
        emulate_attn,
        stream,
    )

    input_shape = x.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    cos, sin = position_embeddings
    query, key = fused_qk_norm_rope(
        query.view(hidden_shape),
        key.view(hidden_shape),
        attn.q_norm.weight,
        attn.k_norm.weight,
        cos,
        sin,
        _norm_eps(attn.q_norm),
        _norm_eps(attn.k_norm),
    )
    value = value.view(hidden_shape).transpose(1, 2)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, eager_attention_forward
    )
    attn_output, _ = attention_interface(
        attn,
        query,
        key,
        value,
        attention_mask,
        dropout=0.0 if not attn.training else attn.attention_dropout,
        scaling=attn.scaling,
        sliding_window=getattr(attn, "sliding_window", None),
        position_ids=position_ids,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    spec_o = _draw_philox_spec(o_drop, o_a, attn_output, allow_recompute=allow_recompute)
    assert spec_o is not None
    o_out = _FusedOProj.apply(
        attn_output, o_a.weight, o_b.weight, state, spec_o, o_s, use_fp8_attn, emulate_attn, stream
    )

    post_norm = layer.post_attention_layernorm
    h_res, y, rstd_post = _residual_add_rms_norm_with_rstd(o_out, residual, post_norm.weight, _norm_eps(post_norm))

    spec_g = _draw_philox_spec(g_drop, g_a, y, allow_recompute=allow_recompute)
    spec_u = _draw_philox_spec(u_drop, u_a, y, allow_recompute=allow_recompute)
    assert spec_g is not None and spec_u is not None
    gate_up = _FusedPackedGateUp.apply(
        h_res.detach(),
        y,
        post_norm.weight,
        rstd_post.detach(),
        g_a.weight,
        g_b.weight,
        u_a.weight,
        u_b.weight,
        state,
        (spec_g, spec_u),
        (g_s, u_s),
        use_fp8_mlp,
        emulate_mlp,
        stream,
    )

    # Probe spec_d against a lightweight shape/device stand-in of ``act`` ([M, I]) without allocating ``act``.
    act_probe = gate_up[:, : state.n_i]
    if type(d_drop) is nn.Identity or not d_drop.training or d_drop.p == 0.0:
        spec_d = (0.0, 0, 0, 0, 0)
    else:
        stream_d = stream_of(d_drop)
        if stream_d is not None:
            numel_d, first_d, seed_d, offset_d = stream_d.draw(d_drop, act_probe)
            spec_d = (d_drop.p, numel_d, first_d, seed_d, offset_d)
        else:
            gen = torch.cuda.default_generators[act_probe.device.index]
            seed_d, offset_d = gen.initial_seed(), gen.get_offset()
            gen.set_offset(offset_d + philox_increment(act_probe.numel(), act_probe.device))
            spec_d = (d_drop.p, act_probe.numel(), 0, seed_d, offset_d)

    return _FusedSwiGLUDownResidual.apply(
        gate_up, h_res, d_a.weight, d_b.weight, state, spec_d, d_s, use_fp8_mlp, emulate_mlp, stream
    )
