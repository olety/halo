"""The BF16 fused LoRA decoder block for Qwen3 dense models (``Qwen3DecoderLayer``), installed by SFT's
``fused_lora_block: auto`` on a one-process Qwen3 LoRA run: norms, QK norm and RoPE, SwiGLU and residual sums as Triton
kernels, each adapter's up projection streamed into its base output (whose frozen GEMMs run in FP8 there under
``HALO_LORA_BASE_FP8``), the input gradient accumulated in place, dropout masks recomputed from 32,768 tokens. A layer
it does not reproduce keeps its own forward (:func:`qwen3_layer_refusal`)."""

from __future__ import annotations

import functools
import logging
import weakref
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

from halo.env import env_flag, env_non_negative_int, env_str
from halo.kernels.frozen_fp8_linear import (
    emulated_fp8_linear,
    frozen_fp8_linear,
    quantize_activation_1x128,
    quantize_weight_128x128,
    round_weight_128x128_,
)
from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.lora_up_accumulate import LoRATerm
from halo.kernels.qwen3_fused_lora import (
    kernels_apply,
    llama_rms_norm,
    lora_a_with_dropout,
    residual_add_llama_rms_norm,
    weighted_qk_norm_rope,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.qwen3_fused_lora_v2 import (
    qwen3_fused_decoder_layer_forward_v2,
    restore_released_bf16_weights,
    v2_enabled,
)
from halo.models.streamed_lora_linear import FP8_SWITCH, fp8_base_refusal
from halo.models.streamed_lora_linear import MIN_TOKENS_DEFAULT as STREAM_MIN_TOKENS_DEFAULT
from halo.models.streamed_lora_linear import MIN_TOKENS_SWITCH as STREAM_MIN_TOKENS_SWITCH

logger = logging.getLogger(__name__)

TEXT_MODEL_TYPE = "qwen3"
DECODER_LAYER_CLASS = "Qwen3DecoderLayer"
ATTN_CLASS = "Qwen3Attention"
MLP_CLASSES = ("Qwen3MLP", "LigerSwiGLUMLP")
NORM_CLASSES = ("Qwen3RMSNorm", "LigerRMSNorm")

_LAYER_CHILDREN = frozenset({"self_attn", "mlp", "input_layernorm", "post_attention_layernorm"})
_ATTN_CHILDREN = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"})
_MLP_REQUIRED_CHILDREN = frozenset({"gate_proj", "up_proj", "down_proj"})
_MLP_ALLOWED_CHILDREN = frozenset({"gate_proj", "up_proj", "down_proj", "act_fn"})

QKV_PROJECTIONS = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
)
GATE_UP_PROJECTIONS = (
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
)
ADAPTED_PROJECTIONS = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)

_REFUSAL = "_halo_qwen3_flb_refusal"
_ADAPTERS = "_halo_qwen3_flb_adapters"
_GLU_COMBINE = "_halo_qwen3_flb_glu_combine"
_INSTALLED = "_halo_qwen3_flb"
_CLASS_FORWARD = "_halo_qwen3_flb_class_forward"
_CENSUS = "_halo_qwen3_flb_census"

# Opt-in switch for the Qwen3 fused LoRA block (off by default: unchanged head). Automatically active under v2.
SWITCH = "HALO_SFT_QWEN3_FUSED_LORA_BLOCK"


def qwen3_fused_lora_enabled() -> bool:
    """Whether the Qwen3 fused LoRA block (v1 or v2) is enabled (default off)."""
    return env_flag(SWITCH, False) or v2_enabled()


# At or above this many tokens in one forward, recompute LoRA dropout masks from Philox state instead of saving 7
# drop_x + 7 bool masks per layer, letting 32k+ token steps keep far more layers uncheckpointed.
RECOMPUTE_DROPOUT_MIN_TOKENS_SWITCH = "HALO_QWEN3_LORA_RECOMPUTE_DROPOUT_TOKENS"
RECOMPUTE_DROPOUT_MIN_TOKENS_DEFAULT = 32768
# HALO_LORA_BASE_FP8=emulate: the FP8 path's rounding with bf16 GEMMs, on any GPU (a parity check off SM90).
FP8_EMULATE = "emulate"
# The attention bases (q, k, v, o) take FP8 only from this many tokens in one forward. Timed per call on one H200 against
# PEFT's bf16 GEMM: at 8,192 rows q 0.738x, k and v 0.377x, o 0.724x (a fixed ~1 ms a call); at 32,768 q 1.334x, o
# 1.284x, k and v 0.997x. The MLP's gate, up and down won at both.
FP8_ATTENTION_MIN_TOKENS_SWITCH = "HALO_QWEN3_LORA_FP8_ATTENTION_TOKENS"
FP8_ATTENTION_MIN_TOKENS_DEFAULT = 32768
# On a frozen base: its FP8 copy, or FP8_EMULATE once its weight is rounded in place, or the reason it stays bf16.
_FP8_BASE = "_halo_qwen3_flb_fp8_base"


def is_qwen3_text_model(model: nn.Module) -> bool:
    """Whether ``model``'s text model is a Qwen3 dense model, the one this block runs."""
    config = getattr(model, "config", None)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    return getattr(text_config, "model_type", None) == TEXT_MODEL_TYPE


# --- frozen BF16 linears over one input ------------------------------------------------------------------------------


def _base_linear(module: nn.Module | None) -> nn.Module | None:
    return module.get_base_layer() if type(module) is LoraLinear else module


def _projection(layer: nn.Module, path: tuple[str, str]) -> nn.Module | None:
    return getattr(getattr(layer, path[0], None), path[1], None)


class _FrozenLinears(torch.autograd.Function):
    """Frozen bias-free linears over one input: each output its own ``aten.mm`` (preserving selective checkpointing
    shapes); the input gradient one ``aten.mm`` and an in-place ``addmm_`` for each further output, so neither a
    gradient sum nor a concatenated gradient is written."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor):
        rows = x.reshape(-1, x.shape[-1])
        ctx.save_for_backward(*weights)
        ctx.shape = x.shape
        return tuple(torch.mm(rows, weight.t()).view(*x.shape[:-1], weight.shape[0]) for weight in weights)

    @staticmethod
    def backward(ctx, *grads):
        weights = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[0]:
            for grad, weight in zip(grads, weights, strict=True):
                if grad is not None:
                    rows = grad.to(weight.dtype).reshape(-1, weight.shape[0])
                    dx = torch.mm(rows, weight) if dx is None else dx.addmm_(rows, weight)
        return None if dx is None else dx.view(ctx.shape), *(None for _ in weights)


# --- refusal gates -------------------------------------------------------------------------------------------------


def _class_name(module: object) -> str:
    return f"{type(module).__module__}.{type(module).__qualname__}"


def _norm_eps(module: nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        raise AttributeError(f"{type(module).__name__} has neither variance_epsilon nor eps")
    return float(eps)


def _is_liger_bound_forward(module: nn.Module) -> bool:
    fwd = vars(module).get("forward")
    if fwd is None:
        return True
    func = getattr(fwd, "__func__", getattr(fwd, "func", fwd))
    return getattr(func, "__module__", "").startswith(("liger_kernel.", "halo.model_loading.liger."))


def _hooked(module: object, *, allow_liger_forward: bool = False) -> bool:
    hooks = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    if not isinstance(module, nn.Module):
        return False
    if any(getattr(module, h) for h in hooks):
        return True
    if "forward" in vars(module):
        return not (allow_liger_forward and _is_liger_bound_forward(module))
    return False


def _distributed_refusal() -> str | None:
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        return "it runs on one process only"
    return None


def _head_refusal(model: nn.Module | None, *, require_frozen: bool) -> str | None:
    if model is None:
        return "model reference is no longer live"
    head = (
        model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)
    )
    if head is None:
        return "model has no output head (lm_head)"
    if type(head) is not nn.Linear:
        return f"output head is {_class_name(head)}, not a plain nn.Linear"
    if head.bias is not None:
        return "output head has a bias; expected a plain bias-free head"
    if _hooked(head):
        return "output head has a hook or an instance forward"
    if require_frozen and any(p.requires_grad for p in head.parameters()):
        return "output head has a trainable parameter; expected a frozen plain head"
    return None


def _silu_combine_or_none(mlp: nn.Module):
    """Return Halo's fused SiLU-GLU combine only when ``mlp``'s activation is SiLU (refusing tanh-GELU, ReLU, etc.)."""
    act_fn = getattr(mlp, "act_fn", None)
    if act_fn is not None:
        if _hooked(act_fn):
            return None
        combine = resolve_fused_glu_mul(act_fn)
        return combine if combine is not None and getattr(combine, "name", None) == "silu" else None
    if type(mlp).__name__ == "LigerSwiGLUMLP":
        combine = resolve_fused_glu_mul(nn.SiLU())
        return combine if combine is not None and getattr(combine, "name", None) == "silu" else None
    return None


def _norm_refusal(name: str, norm: nn.Module | None, *, expected_size: int | None, require_frozen: bool) -> str | None:
    if type(norm).__name__ not in NORM_CLASSES:
        return f"{name} is {type(norm).__name__}, not one of {NORM_CLASSES}"
    weight = getattr(norm, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 1:
        return f"{name} has no 1-D weight tensor"
    if type(weight).__name__ == "DTensor":
        return f"{name}.weight is a sharded DTensor"
    if expected_size is not None and weight.shape[0] != expected_size:
        return f"{name}.weight has size {weight.shape[0]}, expected {expected_size}"
    if require_frozen and weight.requires_grad:
        return f"{name} has a trainable weight; the block keeps every norm weight frozen"
    if getattr(norm, "offset", 0.0) != 0.0 or getattr(norm, "casting_mode", "llama") != "llama":
        return (
            f"{name} is not Llama-mode RMSNorm "
            f"(offset={getattr(norm, 'offset', 0.0)}, mode={getattr(norm, 'casting_mode', 'llama')})"
        )
    if getattr(norm, "variance_epsilon", None) is None and getattr(norm, "eps", None) is None:
        return f"{name} has no variance_epsilon or eps attribute"
    return None


def _frozen_linear_refusal(name: str, module: nn.Module | None, *, require_frozen: bool) -> str | None:
    if type(module) is not nn.Linear:
        return f"{name} is {_class_name(module)}, not a plain nn.Linear"
    if module.bias is not None:
        return f"{name} has a bias; the block runs bias-free projections only"
    if require_frozen and module.weight.requires_grad:
        return f"{name} has a trainable weight; the block keeps every base weight frozen"
    return None


def _adapter_refusal(name: str, module: nn.Module | None) -> str | None:
    if type(module) is not LoraLinear:
        return f"{name} is {_class_name(module)}, not a PEFT LoRA Linear"
    active = list(module.active_adapters)
    if len(active) != 1 or active[0] not in module.lora_A or active[0] not in module.lora_B:
        return f"{name} has active adapters {active}; the block runs exactly one"
    adapter = active[0]
    if module.merged or adapter in getattr(module, "lora_variant", {}) or getattr(module, "use_dora", {}).get(adapter):
        return f"{name}'s adapter is merged or a LoRA variant (DoRA); the block runs a plain unmerged adapter"
    if getattr(module, "lora_bias", {}).get(adapter) or module.fan_in_fan_out:
        return f"{name}'s adapter has a bias or fan_in_fan_out"
    lora_a, lora_b = module.lora_A[adapter], module.lora_B[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
    ):
        return f"{name}'s LoRA A/B are not plain bias-free nn.Linear"
    dropout = module.lora_dropout[adapter]
    if type(dropout) not in (nn.Identity, nn.Dropout):
        return f"{name}'s LoRA dropout is {_class_name(dropout)}, not nn.Identity or nn.Dropout"
    return _frozen_linear_refusal(f"{name}'s base layer", module.get_base_layer(), require_frozen=True)


def _layer_structure_refusal(name: str, layer: nn.Module, *, require_frozen: bool) -> str | None:
    """Verify Qwen3 layer layout, SiLU activation, plain bias-free linear bases, norms, shapes, and absence of
    unsupported hooks or sharding."""
    if set(layer._modules.keys()) != _LAYER_CHILDREN:
        return f"{name} has unexpected child modules {sorted(layer._modules.keys())}"
    attn, mlp = layer.self_attn, layer.mlp
    if type(attn).__name__ != ATTN_CLASS:
        return f"{name}.self_attn is {type(attn).__name__}, not {ATTN_CLASS}"
    if set(attn._modules.keys()) != _ATTN_CHILDREN:
        return f"{name}.self_attn has unexpected child modules {sorted(attn._modules.keys())}"
    if type(mlp).__name__ not in MLP_CLASSES:
        return f"{name}.mlp is {type(mlp).__name__}, not one of {MLP_CLASSES}"
    mlp_children = set(mlp._modules.keys())
    if not (_MLP_REQUIRED_CHILDREN <= mlp_children <= _MLP_ALLOWED_CHILDREN):
        return f"{name}.mlp has unexpected child modules {sorted(mlp_children)}"
    head_dim = getattr(attn, "head_dim", 0)
    if not isinstance(head_dim, int) or head_dim < 2 or head_dim & (head_dim - 1):
        return f"{name}.self_attn.head_dim={head_dim!r}: QK-norm+RoPE requires a power-of-two head_dim >= 2"
    if not all(hasattr(attn, attr) for attr in ("scaling", "attention_dropout", "config")):
        return f"{name}.self_attn lacks required attention attributes"

    bases: dict[tuple[str, str], nn.Linear] = {}
    projections: list[nn.Module] = []
    for path in ADAPTED_PROJECTIONS:
        proj = _projection(layer, path)
        if proj is None:
            return f"{name}.{'.'.join(path)} is missing"
        if type(proj) not in (nn.Linear, LoraLinear):
            return f"{name}.{'.'.join(path)} is {_class_name(proj)}, not plain nn.Linear or PEFT LoraLinear"
        base = _base_linear(proj)
        if reason := _frozen_linear_refusal(f"{name}.{'.'.join(path)}", base, require_frozen=require_frozen):
            return reason
        bases[path] = base
        projections.append(proj)

    q_base = bases[("self_attn", "q_proj")]
    k_base = bases[("self_attn", "k_proj")]
    v_base = bases[("self_attn", "v_proj")]
    o_base = bases[("self_attn", "o_proj")]
    gate_base, up_base, down_base = bases[("mlp", "gate_proj")], bases[("mlp", "up_proj")], bases[("mlp", "down_proj")]
    hidden_size = q_base.in_features
    if any(
        dim != hidden_size
        for dim in (
            k_base.in_features,
            v_base.in_features,
            o_base.out_features,
            gate_base.in_features,
            up_base.in_features,
            down_base.out_features,
        )
    ):
        return f"{name} has mismatched hidden dimensions across projections"
    if (
        q_base.out_features != o_base.in_features
        or q_base.out_features % head_dim != 0
        or k_base.out_features != v_base.out_features
        or k_base.out_features % head_dim != 0
        or q_base.out_features % k_base.out_features != 0
    ):
        return f"{name}.self_attn has unexpected Q/K/V/O projection shapes"
    if not (gate_base.out_features == up_base.out_features == down_base.in_features):
        return f"{name}.mlp has mismatched gate/up/down intermediate dimensions"

    for group_name, paths in (("qkv", QKV_PROJECTIONS), ("gate_up", GATE_UP_PROJECTIONS)):
        ws = [bases[p].weight for p in paths]
        if len({w.dtype for w in ws}) != 1 or len({w.device for w in ws}) != 1:
            return f"{name} {group_name} base weights do not share one dtype and device"

    for norm_name, norm, expected_size in (
        (f"{name}.input_layernorm", layer.input_layernorm, hidden_size),
        (f"{name}.post_attention_layernorm", layer.post_attention_layernorm, hidden_size),
        (f"{name}.self_attn.q_norm", attn.q_norm, head_dim),
        (f"{name}.self_attn.k_norm", attn.k_norm, head_dim),
    ):
        if reason := _norm_refusal(norm_name, norm, expected_size=expected_size, require_frozen=require_frozen):
            return reason

    if _silu_combine_or_none(mlp) is None:
        act_fn = getattr(mlp, "act_fn", None)
        return f"{name}.mlp activation is {type(act_fn).__name__ if act_fn is not None else None}, not unhooked SiLU"

    norms = (layer.input_layernorm, layer.post_attention_layernorm, attn.q_norm, attn.k_norm)
    strict_bypassed = [attn, *bases.values(), *projections]
    if any(_hooked(m) for m in strict_bypassed):
        return f"{name} has a hook or an instance forward on a module the block skips"
    if any(_hooked(m, allow_liger_forward=True) for m in (mlp, *norms)):
        return f"{name} has a hook or non-Liger instance forward on a norm or MLP the block skips"
    if any(type(p).__name__ == "DTensor" for p in layer.parameters()):
        return f"{name} holds a sharded (DTensor) parameter: the block runs whole local weights"
    return None


def qwen3_layer_refusal(name: str, layer: nn.Module) -> str | None:
    """Why the Qwen3 fused LoRA block would not reproduce ``layer`` as configured with LoRA adapters, or None."""
    if reason := _layer_structure_refusal(name, layer, require_frozen=True):
        return reason
    for path in ADAPTED_PROJECTIONS:
        if reason := _adapter_refusal(f"{name}.{'.'.join(path)}", _projection(layer, path)):
            return reason
    projections = [_projection(layer, path) for path in ADAPTED_PROJECTIONS]
    lora_b = [m.lora_B[m.active_adapters[0]] for m in projections]
    if any(_hooked(m) for m in lora_b):
        return f"{name} has a hook or an instance forward on a lora_B module the block skips"
    adapter_params = {
        id(p) for proj in projections for key in ("lora_A", "lora_B") for p in getattr(proj, key).parameters()
    }
    trainable = [n for n, p in layer.named_parameters() if p.requires_grad and id(p) not in adapter_params]
    if trainable:
        return f"{name} trains non-adapter parameters {trainable[:3]}; the block keeps every base weight frozen"
    return None


def _qwen3_decoder_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if type(m).__name__ == DECODER_LAYER_CLASS]


def _any_adapted_projection(layers: Sequence[tuple[str, nn.Module]]) -> bool:
    for _, layer in layers:
        for path in ADAPTED_PROJECTIONS:
            proj = _projection(layer, path)
            if proj is not None and type(proj) is not nn.Linear:
                return True
    return False


def qwen3_model_refusal(model: nn.Module) -> str | None:
    """Model- and structure-level eligibility checked before patching or touching any parameter."""
    if reason := _distributed_refusal():
        return reason
    config = getattr(model, "config", None)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    if getattr(text_config, "model_type", None) != TEXT_MODEL_TYPE:
        return f"text model type {getattr(text_config, 'model_type', None)!r}, not {TEXT_MODEL_TYPE!r}"
    hidden_act = getattr(text_config, "hidden_act", None)
    if hidden_act != "silu":
        return f"hidden_act {hidden_act!r}, not 'silu'"
    head_dim = getattr(text_config, "head_dim", 0) or (
        getattr(text_config, "hidden_size", 0) // max(getattr(text_config, "num_attention_heads", 1), 1)
    )
    if not isinstance(head_dim, int) or head_dim < 2 or head_dim & (head_dim - 1):
        return f"head_dim {head_dim!r}: the QK-norm+RoPE kernel tiles a power-of-two head"
    layers = _qwen3_decoder_layers(model)
    if not layers:
        return f"no {DECODER_LAYER_CLASS} in the model"
    expected_layers = getattr(text_config, "num_hidden_layers", None)
    if expected_layers is not None and len(layers) != expected_layers:
        return f"found {len(layers)} {DECODER_LAYER_CLASS} modules, expected {expected_layers}"
    already_adapted = _any_adapted_projection(layers)
    if reason := _head_refusal(model, require_frozen=already_adapted):
        return reason
    for name, layer in layers:
        if already_adapted:
            if reason := qwen3_layer_refusal(name, layer):
                return reason
        else:
            if reason := _layer_structure_refusal(name, layer, require_frozen=False):
                return reason
    return None


# --- atomic runtime validation and census ---------------------------------------------------------------------------


def _adapter_state(layer: nn.Module) -> tuple:
    return tuple(
        (id(m), tuple(m.active_adapters) if hasattr(m, "active_adapters") else None)
        for path in ADAPTED_PROJECTIONS
        for m in (_projection(layer, path),)
    )


class _Qwen3Census:
    """Validates the whole model atomically on the first non-cached forward (or after any adapter change) before any
    layer runs fused, then logs one summary line per state change."""

    def __init__(self, model: nn.Module, layers: Sequence[tuple[str, nn.Module]]) -> None:
        self.model_ref = weakref.ref(model)
        self.decoder_layers = list(layers)
        self.checked = False
        self.logged: tuple | None = None
        self.warned: set[str] = set()
        raw = (env_str(FP8_SWITCH) or "").strip().lower()
        self.fp8 = FP8_EMULATE if raw == FP8_EMULATE else env_flag(FP8_SWITCH, False)

    def validate_and_prepare(self, x: torch.Tensor) -> None:
        refusal = _distributed_refusal() or _head_refusal(self.model_ref(), require_frozen=True)
        combines: list = []
        if refusal is None:
            for name, layer in self.decoder_layers:
                if reason := qwen3_layer_refusal(name, layer):
                    refusal = reason
                    break
                combine = _silu_combine_or_none(layer.mlp)
                if combine is None:
                    refusal = f"{name}.mlp activation is not unhooked SiLU"
                    break
                combines.append(combine)

        self.checked = True
        if refusal is not None:
            for _, layer in self.decoder_layers:
                setattr(layer, _ADAPTERS, _adapter_state(layer))
                setattr(layer, _REFUSAL, refusal)
            state = (0, len(self.decoder_layers), refusal)
            if state != self.logged:
                self.logged = state
                logger.warning(
                    f"Qwen3 fused LoRA block: 0 of {len(self.decoder_layers)} layers fused (refused: {refusal}); "
                    f"keeping stock decoder layers."
                )
            return

        adapter_dtype = None
        for (_, layer), combine in zip(self.decoder_layers, combines, strict=True):
            setattr(layer, _ADAPTERS, _adapter_state(layer))
            setattr(layer, _REFUSAL, "")
            setattr(layer, _GLU_COMBINE, combine)
            if adapter_dtype is None:
                query = layer.self_attn.q_proj
                adapter_dtype = query.lora_A[query.active_adapters[0]].weight.dtype

        state = (len(self.decoder_layers), 0, "")
        if state != self.logged:
            self.logged = state
            logger.info(
                f"Qwen3 fused LoRA block: {len(self.decoder_layers)} of {len(self.decoder_layers)} layers fused. "
                f"Triton kernels {'on' if kernels_apply(x) else 'off'}, adapters {adapter_dtype}, frozen bases "
                f"{self.fp8 if self.fp8 == FP8_EMULATE else 'FP8' if self.fp8 else 'bf16'} ({FP8_SWITCH}) on a "
                f"forward of {env_non_negative_int(STREAM_MIN_TOKENS_SWITCH, STREAM_MIN_TOKENS_DEFAULT)}+ tokens, "
                f"attention's from {env_non_negative_int(FP8_ATTENTION_MIN_TOKENS_SWITCH, FP8_ATTENTION_MIN_TOKENS_DEFAULT)}+."
            )

    def warn_once(self, key: str, message: str) -> None:
        if key not in self.warned:
            self.warned.add(key)
            logger.warning(message)


# --- fused forward -------------------------------------------------------------------------------------------------


def _frozen_linear(linear: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return F.linear(x, _base_linear(linear).weight)


def _lora_output(
    module: LoraLinear,
    x: torch.Tensor,
    base: torch.Tensor,
    *,
    stream: bool = True,
    recompute_dropout: bool = False,
    swiglu_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
    swiglu_combine: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """``base + scaling * lora_B(dropout(x) @ lora_A^T)``: through the stream (``LoRATerm``) when ``stream``, else as one
    ``addmm`` (the stream's own result, with less host time a call: the small steps wait on the host)."""
    if module.disable_adapters or module.merged:
        return base
    adapter = module.active_adapters[0]
    lora_a, lora_b = module.lora_A[adapter], module.lora_B[adapter]
    if x.dtype != lora_a.weight.dtype and module.cast_input_dtype_enabled:
        x = x.to(lora_a.weight.dtype)
        swiglu_inputs = None
    h = lora_a_with_dropout(
        x,
        module.lora_dropout[adapter],
        lora_a,
        recompute_dropout=recompute_dropout,
        swiglu_inputs=swiglu_inputs,
        swiglu_combine=swiglu_combine,
    )
    scaling = module.scaling[adapter]
    device = base.device.type
    autocast_ok = not torch.is_autocast_enabled(device) or torch.get_autocast_dtype(device) == base.dtype
    if kernels_apply(base) and autocast_ok and base.dtype == h.dtype == lora_b.weight.dtype:
        rows, rank = base.reshape(-1, base.shape[-1]), h.reshape(-1, h.shape[-1])
        if stream:
            return LoRATerm.apply(rows, rank, lora_b.weight, scaling).view(base.shape)
        return torch.addmm(rows, rank, lora_b.weight.t(), alpha=scaling).view(base.shape)
    return (base + lora_b(h) * scaling).to(base.dtype)


def _fp8_base(module: nn.Module, mode: bool | str):
    """``module``'s frozen base in FP8, made on its first call and kept: its 128x128 block-scaled copy, or
    :data:`FP8_EMULATE` once the bf16 weight is rounded in place; None where the base keeps its bf16 GEMMs."""
    base = _base_linear(module)
    kept = getattr(base, _FP8_BASE, None)
    if kept is None:
        if mode == FP8_EMULATE:  # any device: the census took only frozen bias-free bases
            round_weight_128x128_(base.weight)
            kept = FP8_EMULATE
        elif reason := fp8_base_refusal(base):
            kept = reason
        else:
            kept = quantize_weight_128x128(base.weight)
        setattr(base, _FP8_BASE, kept)
    return None if isinstance(kept, str) and kept != FP8_EMULATE else kept


def _fp8_linears(x: torch.Tensor, modules: tuple[nn.Module, ...], mode: bool | str) -> tuple[torch.Tensor, ...] | None:
    """The frozen base outputs of ``modules`` over ``x`` in FP8 (forward and input gradient), ``x`` quantized once;
    None when the switch is off or a base keeps bf16."""
    if not mode:
        return None
    kept = tuple(_fp8_base(m, mode) for m in modules)
    if any(k is None for k in kept):
        return None
    if mode == FP8_EMULATE:
        return tuple(emulated_fp8_linear(x, _base_linear(m).weight) for m in modules)
    x_fp8, x_scale = quantize_activation_1x128(x)
    return tuple(frozen_fp8_linear(x, k, x_fp8, x_scale) for k in kept)


def _frozen_bases(
    x: torch.Tensor, modules: tuple[nn.Module, ...], fp8: bool | str = False
) -> tuple[torch.Tensor, ...]:
    """The frozen base outputs of ``modules`` over one input ``x``: in FP8 under ``fp8``, else their input gradient
    accumulated in place."""
    if (outputs := _fp8_linears(x, modules, fp8)) is not None:
        return outputs
    weights = tuple(_base_linear(m).weight for m in modules)
    device = x.device.type
    autocast = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else weights[0].dtype
    if kernels_apply(x) and autocast == x.dtype == weights[0].dtype:
        return _FrozenLinears.apply(x, *weights)
    return tuple(F.linear(x, weight) for weight in weights)


def qwen3_fused_decoder_layer_forward(
    layer: nn.Module,
    original_forward: Callable,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values=None,
    use_cache: bool | None = False,
    cache_position: torch.LongTensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
) -> torch.Tensor:
    """Inlined BF16 ``Qwen3DecoderLayer.forward`` for training without a KV cache; cached calls, ``output_attentions``,
    missing ``position_embeddings``, or refused models delegate to ``original_forward``."""
    census: _Qwen3Census = getattr(layer, _CENSUS)
    cache = kwargs.pop("cache", None)
    has_cache = (
        cache is not None or past_key_values is not None or kwargs.get("past_key_value") is not None or bool(use_cache)
    )
    wants_attentions = bool(kwargs.get("output_attentions"))
    if has_cache or wants_attentions or position_embeddings is None:
        if getattr(layer, _REFUSAL, None) == "" and has_cache:
            census.warn_once(
                "cache",
                "The Qwen3 fused LoRA block delegates cached calls (use_cache/generation) to original_forward.",
            )
        if cache is not None:
            kwargs["cache"] = cache
        with restore_released_bf16_weights(layer):
            return original_forward(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

    adapters = _adapter_state(layer)
    if not census.checked or getattr(layer, _ADAPTERS, None) != adapters:
        census.validate_and_prepare(hidden_states)

    if getattr(layer, _REFUSAL):
        with restore_released_bf16_weights(layer):
            return original_forward(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

    def _run_v1() -> torch.Tensor:
        attn, mlp = layer.self_attn, layer.mlp
        n_tokens = hidden_states.numel() // hidden_states.shape[-1]
        recompute_drop = n_tokens >= env_non_negative_int(
            RECOMPUTE_DROPOUT_MIN_TOKENS_SWITCH, RECOMPUTE_DROPOUT_MIN_TOKENS_DEFAULT
        )
        stream = n_tokens >= env_non_negative_int(STREAM_MIN_TOKENS_SWITCH, STREAM_MIN_TOKENS_DEFAULT)
        fp8 = stream and census.fp8
        attention_floor = env_non_negative_int(FP8_ATTENTION_MIN_TOKENS_SWITCH, FP8_ATTENTION_MIN_TOKENS_DEFAULT)
        attention_fp8 = fp8 if n_tokens >= attention_floor else False  # keeps the mode (emulate) where it applies

        residual = hidden_states
        in_norm = layer.input_layernorm
        x = llama_rms_norm(hidden_states, in_norm.weight, _norm_eps(in_norm))
        q_base, k_base, v_base = _frozen_bases(x, (attn.q_proj, attn.k_proj, attn.v_proj), attention_fp8)
        query = _lora_output(attn.q_proj, x, q_base, stream=stream, recompute_dropout=recompute_drop)
        key = _lora_output(attn.k_proj, x, k_base, stream=stream, recompute_dropout=recompute_drop)
        value = _lora_output(attn.v_proj, x, v_base, stream=stream, recompute_dropout=recompute_drop)

        input_shape = x.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        cos, sin = position_embeddings
        query = weighted_qk_norm_rope(query.view(hidden_shape), attn.q_norm.weight, cos, sin, _norm_eps(attn.q_norm))
        key = weighted_qk_norm_rope(key.view(hidden_shape), attn.k_norm.weight, cos, sin, _norm_eps(attn.k_norm))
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
        (o_base,) = _fp8_linears(attn_output, (attn.o_proj,), attention_fp8) or (
            _frozen_linear(attn.o_proj, attn_output),
        )
        attn_output = _lora_output(attn.o_proj, attn_output, o_base, stream=stream, recompute_dropout=recompute_drop)

        post_norm = layer.post_attention_layernorm
        residual, y = residual_add_llama_rms_norm(attn_output, residual, post_norm.weight, _norm_eps(post_norm))
        gate_base, up_base = _frozen_bases(y, (mlp.gate_proj, mlp.up_proj), fp8)
        gate_out = _lora_output(mlp.gate_proj, y, gate_base, stream=stream, recompute_dropout=recompute_drop)
        up_out = _lora_output(mlp.up_proj, y, up_base, stream=stream, recompute_dropout=recompute_drop)

        combine = getattr(layer, _GLU_COMBINE)
        activated = combine(gate_out, up_out)
        (down_base,) = _fp8_linears(activated, (mlp.down_proj,), fp8) or (_frozen_linear(mlp.down_proj, activated),)
        mlp_out = _lora_output(
            mlp.down_proj,
            activated,
            down_base,
            stream=stream,
            recompute_dropout=recompute_drop,
            swiglu_inputs=(gate_out, up_out) if recompute_drop else None,
            swiglu_combine=combine if recompute_drop else None,
        )
        return residual + mlp_out

    if v2_enabled():
        return qwen3_fused_decoder_layer_forward_v2(
            layer,
            _run_v1,
            hidden_states,
            attention_mask,
            position_ids,
            position_embeddings,
            census.fp8,
            kwargs,
        )
    return _run_v1()


def _route_class_forward(layer_class: type) -> None:
    if getattr(layer_class, _CLASS_FORWARD, False):
        return
    original = layer_class.forward

    def forward(self, *args, **kwargs):
        if getattr(self, _INSTALLED, False):
            return qwen3_fused_decoder_layer_forward(self, functools.partial(original, self), *args, **kwargs)
        return original(self, *args, **kwargs)

    patch_layer_forward(layer_class, forward)
    setattr(layer_class, _CLASS_FORWARD, True)


def install_qwen3_fused_lora_blocks(model: nn.Module) -> str | None:
    """Install the BF16 Qwen3 fused LoRA block router on every ``Qwen3DecoderLayer`` of ``model``.

    Verifies model type, SiLU activation, plain head, single-process execution, and decoder layer structure up front.
    Touches no parameter: the first eligible training forward verifies the PEFT adapters, the frozen head and runtime
    hooks or sharding across all layers before any layer runs fused. Idempotent."""
    if reason := qwen3_model_refusal(model):
        return reason
    layers = _qwen3_decoder_layers(model)
    census = _Qwen3Census(model, layers)
    for _, module in layers:
        setattr(module, _CENSUS, census)
        if getattr(module, _INSTALLED, False):
            continue
        _route_class_forward(type(module))
        setattr(module, _INSTALLED, True)
    return None
