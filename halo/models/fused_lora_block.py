"""The fused LoRA decoder block for Muse Glimmer's text layers: the layer's forward with PEFT's LoRA Linear inlined
in the eager order, its eager chains run as the kernels of ``halo.kernels.fused_lora_block``, the frozen q, k, v and
attention gate weights packed for one input-gradient GEMM, and under ``HALO_FUSED_LORA_BLOCK_FP8`` each layer's eight
frozen base GEMMs in FP8 (SM90's block scales, ``halo.kernels.frozen_fp8_linear``, or SM100's MXFP8,
``halo.kernels.frozen_fp8_linear_sm100``) or in its emulation; the gates that refuse what it does not reproduce, and one
log line per model saying what its layers run."""

from __future__ import annotations

import contextlib
import functools
import itertools
import logging
import math
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer.modeling_muse_glimmer import eager_attention_forward

from halo.env import env_non_negative_int, env_str, parse_flag
from halo.kernels.frozen_fp8_linear import BLOCK_SIZE as FP8_BLOCK_SIZE
from halo.kernels.frozen_fp8_linear import (
    FrozenFP8Weight,
    blockwise_fp8_refusal,
    dequantize_weight_128x128,
    emulated_fp8_linear,
    frozen_fp8_linear,
    packed_emulated_fp8_linears,
    packed_frozen_fp8_linears,
    quantize_weight_128x128,
    round_weight_128x128_,
    swiglu_fp8,
)
from halo.kernels.frozen_fp8_linear_sm100 import GROUP as MX_GROUP
from halo.kernels.frozen_fp8_linear_sm100 import (
    MXFP8Weight,
    dequantize_weight_mx,
    frozen_mx_linear,
    mxfp8_refusal,
    packed_frozen_mx_linears,
    quantize_activation_mx,
    quantize_weight_mx,
)
from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.fused_lora_block import (
    centered_rms_norm,
    centered_rms_norm_quant_fp8,
    kernels_apply,
    norm_residual_add,
    norm_residual_add_norm,
    norm_residual_add_norm_quant_fp8,
    qk_norm_rope,
    sigmoid_gate,
    sigmoid_gate_quant_fp8,
)
from halo.kernels.lora_up_accumulate import lora_up_accumulate
from halo.models.gradient_checkpointing import patch_layer_forward

logger = logging.getLogger(__name__)

TEXT_MODEL_TYPE = "muse_glimmer_text"
DECODER_LAYER_CLASS = "MuseGlimmerTextDecoderLayer"
SUBMODULE_CLASSES = (("self_attn", "MuseGlimmerTextAttention"), ("mlp", "MuseGlimmerTextMLP"))
# The projections of one packed GEMM, in packing order, as (submodule, attribute) of a decoder layer.
PACKED_ATTENTION_PROJECTIONS = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "gate_proj"),
)
# The reference recipe's LoRA targets; the attention's output gate is frozen and unadapted.
ADAPTED_PROJECTIONS = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)
UNADAPTED_PROJECTIONS = (("self_attn", "gate_proj"),)
_ADAPTED_NAMES = tuple(".".join(path) for path in ADAPTED_PROJECTIONS)
_REFUSAL = "_halo_fused_lora_block_refusal"
_ADAPTERS = "_halo_fused_lora_block_adapters"
_PACKED = "_halo_fused_lora_block_packed"
_GLU_COMBINE = "_halo_fused_lora_block_glu_combine"
_INSTALLED = "_halo_fused_lora_block"
_CLASS_FORWARD = "_halo_fused_lora_block_class_forward"
_CENSUS = "_halo_fused_lora_block_census"
_FP8_MODE = "_halo_fused_lora_block_fp8_mode"
_FP8_WEIGHT = "_halo_fused_lora_block_fp8_weight"
_FP8_EMULATED = "_halo_fused_lora_block_fp8_emulated"
_FP8_PACKED = "_halo_fused_lora_block_fp8_packed"
FP8_SWITCH = "HALO_FUSED_LORA_BLOCK_FP8"
FP8 = "fp8"
FP8_MX = "mxfp8"
FP8_EMULATE = "emulate"
# A run whose configured tokens per forward are under this keeps the model's own layers; 0 sets no floor.
MIN_TOKENS_SWITCH = "HALO_FUSED_LORA_BLOCK_MIN_TOKENS"
MIN_TOKENS_DEFAULT = 2048
_GIB = 1024**3


# --- packing -------------------------------------------------------------------------------------------------------


def pack_frozen_weights(weights: Sequence[torch.Tensor]) -> tuple[torch.Tensor, tuple[int, ...]]:
    """``nn.Linear`` weights ``[out_i, in]`` over one input, stacked on the output axis into ``[sum(out_i), in]``,
    with each block's width."""
    widths = tuple(weight.shape[0] for weight in weights)
    if len({weight.shape[1:] for weight in weights}) != 1 or len({weight.dtype for weight in weights}) != 1:
        raise ValueError(f"packed weights need one input width and dtype, got {[tuple(w.shape) for w in weights]}")
    return torch.cat([weight.detach() for weight in weights], dim=0).contiguous(), widths


def unpack_frozen_weights(packed: torch.Tensor, widths: Sequence[int]) -> tuple[torch.Tensor, ...]:
    return packed.split(tuple(widths), dim=0)


def _base_linear(module: nn.Module) -> nn.Module:
    return module.get_base_layer() if type(module) is LoraLinear else module


def _projection(layer: nn.Module, path: tuple[str, str]) -> nn.Module | None:
    return getattr(getattr(layer, path[0], None), path[1], None)


def pack_attention_input_weights(layer: nn.Module) -> None:
    """Rebinds the frozen ``q | k | v | attention gate`` weights of ``layer`` as row views of one new storage, before or
    after PEFT wraps the projections; the separate copies are freed. Values, shapes, strides and ``requires_grad``
    are unchanged."""
    linears = [_base_linear(_projection(layer, path)) for path in PACKED_ATTENTION_PROJECTIONS]
    packed, widths = pack_frozen_weights([linear.weight for linear in linears])
    for linear, view in zip(linears, unpack_frozen_weights(packed, widths), strict=True):
        linear.weight = nn.Parameter(view, requires_grad=linear.weight.requires_grad)


def packed_weight(weights: Sequence[torch.Tensor]) -> torch.Tensor | None:
    """The ``[sum(out_i), in]`` matrix ``weights`` are consecutive row blocks of, as a view, or None when they are not
    (e.g. a later ``.to()`` gave each its own storage)."""
    first = weights[0]
    if not all(w.is_contiguous() and w.dtype == first.dtype and w.shape[1:] == first.shape[1:] for w in weights):
        return None
    if any(w.untyped_storage().data_ptr() != first.untyped_storage().data_ptr() for w in weights):
        return None
    offset = first.storage_offset()
    for weight in weights:
        if weight.storage_offset() != offset:
            return None
        offset += weight.numel()
    rows = sum(w.shape[0] for w in weights)
    return first.as_strided((rows, first.shape[1]), (first.shape[1], 1))


class _PackedFrozenLinears(torch.autograd.Function):
    """Frozen bias-free linears over one input: each output its own ``aten.mm`` (as the eager linear runs it), the
    input gradient one ``aten.mm`` over the packed weight."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, packed: torch.Tensor, widths: tuple[int, ...]):
        rows = x.reshape(-1, x.shape[-1])
        outputs = tuple(
            torch.mm(rows, weight.t()).view(*x.shape[:-1], weight.shape[0])
            for weight in unpack_frozen_weights(packed, widths)
        )
        ctx.save_for_backward(packed)
        ctx.widths, ctx.shape = widths, x.shape
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        (packed,) = ctx.saved_tensors
        tokens = math.prod(ctx.shape[:-1])
        parts = [
            (grad if grad is not None else packed.new_zeros(ctx.shape[:-1] + (width,))).reshape(tokens, width)
            for grad, width in zip(grads, ctx.widths, strict=True)
        ]
        return torch.mm(torch.cat(parts, dim=1), packed).view(ctx.shape), None, None


class _LoRATerm(torch.autograd.Function):
    """``base + scaling * h @ lora_B^T`` on 2-D rows with ``addmm``'s result, streamed where
    :func:`~halo.kernels.lora_up_accumulate.lora_up_accumulate` applies. Its backward takes the scaling as the alpha of
    each rank-wide GEMM too, on the fp32 accumulator: autograd's own ``addmm`` backward rounds the product to the dtype
    and then scales it, a second rounding only a power-of-two scaling makes exact."""

    @staticmethod
    def forward(ctx, base: torch.Tensor, h: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> torch.Tensor:
        ctx.save_for_backward(h, lora_b)
        ctx.scaling = scaling
        return lora_up_accumulate(base, h, lora_b, scaling)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        h, lora_b = ctx.saved_tensors
        # beta=0: the first operand only gives the output's shape and is never read.
        h_grad = torch.addmm(h, grad, lora_b, beta=0, alpha=ctx.scaling) if ctx.needs_input_grad[1] else None
        b_grad = torch.addmm(lora_b, grad.t(), h, beta=0, alpha=ctx.scaling) if ctx.needs_input_grad[2] else None
        return grad if ctx.needs_input_grad[0] else None, h_grad, b_grad, None


# --- the gates -----------------------------------------------------------------------------------------------------


def _class_name(module: object) -> str:
    """Qualified, as PEFT's LoRA layer and torch's are both named ``Linear``."""
    return f"{type(module).__module__}.{type(module).__qualname__}"


def _adapter_refusal(name: str, module: nn.Module | None) -> str | None:
    if type(module) is not LoraLinear:  # a subclass (a quantized or parallel LoRA layer) runs its own forward
        return f"{name} is {_class_name(module)}, not a PEFT LoRA Linear"
    active = list(module.active_adapters)
    if len(active) != 1 or active[0] not in module.lora_A:
        return f"{name} has active adapters {active}; the block runs exactly one"
    adapter = active[0]
    if module.merged or adapter in getattr(module, "lora_variant", {}) or getattr(module, "use_dora", {}).get(adapter):
        return f"{name}'s adapter is merged or a LoRA variant (DoRA); the block runs a plain unmerged adapter"
    if getattr(module, "lora_bias", {}).get(adapter) or module.fan_in_fan_out:
        return f"{name}'s adapter has a bias or fan_in_fan_out"
    dropout = module.lora_dropout[adapter]
    if not isinstance(dropout, (nn.Identity, nn.Dropout)):
        return f"{name}'s LoRA dropout is {type(dropout).__name__}"
    return _frozen_linear_refusal(f"{name}'s base layer", module.get_base_layer())


def _frozen_linear_refusal(name: str, module: nn.Module | None) -> str | None:
    if type(module) is not nn.Linear:
        return f"{name} is {_class_name(module)}, not a plain nn.Linear"
    if module.bias is not None or module.weight.requires_grad:
        return f"{name} has a bias or a trainable weight; the block packs frozen bias-free weights"
    return None


NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
NORM_CLASS = "MuseGlimmerTextCenteredRMSNorm"


def _hooked(module: object) -> bool:
    """A forward or backward hook, or an instance ``forward``: what the block's inlined forward would skip."""
    hooks = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    return isinstance(module, nn.Module) and (any(getattr(module, h) for h in hooks) or "forward" in vars(module))


def layer_refusal(name: str, layer: nn.Module) -> str | None:
    """Why the block would not reproduce this decoder layer as PEFT and the trainer set it up, or None."""
    for attribute, expected in SUBMODULE_CLASSES:
        if type(getattr(layer, attribute, None)).__name__ != expected:
            return f"{name}.{attribute} is not a {expected}"
    for norm in NORMS:
        if type(getattr(layer, norm, None)).__name__ != NORM_CLASS:
            return f"{name}.{norm} is not a {NORM_CLASS}"
    if getattr(layer.self_attn.qk_norm, "with_scale", True):
        return f"{name}.self_attn.qk_norm has a weight; the block's QK kernel runs the weightless norm"
    for path in ADAPTED_PROJECTIONS:
        if reason := _adapter_refusal(f"{name}.{'.'.join(path)}", _projection(layer, path)):
            return reason
    for path in UNADAPTED_PROJECTIONS:
        if reason := _frozen_linear_refusal(f"{name}.{'.'.join(path)}", _projection(layer, path)):
            return reason
    projections = [_projection(layer, path) for path in ADAPTED_PROJECTIONS + UNADAPTED_PROJECTIONS]
    bypassed = [layer.self_attn, layer.mlp, layer.self_attn.qk_norm, layer.mlp.act_fn, *map(_base_linear, projections)]
    lora_b = [m.lora_B[m.active_adapters[0]] for m in projections if type(m) is LoraLinear]
    if any(map(_hooked, [*bypassed, *projections, *lora_b, *(getattr(layer, norm) for norm in NORMS)])):
        return f"{name} has a hook or an instance forward on a module the block skips (ZeRO-3, offload, a patch)"
    # By name: this layer imports nothing of torch.distributed. Checked at the first call, after any sharding.
    if any(type(p).__name__ == "DTensor" for p in layer.parameters()):
        return f"{name} holds a sharded (DTensor) parameter: the block packs whole local weights, without TP or FSDP2"
    adapter_params = {
        id(p)
        for path in ADAPTED_PROJECTIONS
        for key in ("lora_A", "lora_B")
        for p in getattr(_projection(layer, path), key).parameters()
    }
    trainable = [n for n, p in layer.named_parameters() if p.requires_grad and id(p) not in adapter_params]
    if trainable:
        return f"{name} trains base parameters {trainable[:3]}; the block keeps every base weight frozen"
    return None


def model_refusal(model: nn.Module, *, use_liger_kernel: bool, use_fp8: bool) -> str | None:
    """Why the block does not install on ``model`` at all, or None: what holds before the adapters wrap it."""
    if use_fp8:
        return "FP8 is not built: the fused block runs bf16 GEMMs only"
    if use_liger_kernel:
        return "Liger replaces the same norms and MLP; the fused block runs with use_liger_kernel: false"
    config = getattr(model, "config", None)
    text_config = config.get_text_config() if config is not None else None
    if getattr(text_config, "model_type", None) != TEXT_MODEL_TYPE:
        return f"text model type {getattr(text_config, 'model_type', None)!r}, not {TEXT_MODEL_TYPE!r}"
    head_dim = getattr(text_config, "head_dim", 0)
    if head_dim < 2 or head_dim & (head_dim - 1):
        return f"head_dim {head_dim}: the QK kernel tiles a power-of-two head"
    if not _decoder_layers(model):
        return f"no {DECODER_LAYER_CLASS} in the model"
    return None


def _decoder_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if type(m).__name__ == DECODER_LAYER_CLASS]


# --- the frozen base in FP8 ----------------------------------------------------------------------------------------


def _frozen_bases(layer: nn.Module) -> list[nn.Module]:
    """The layer's eight frozen base linears: the seven adapted projections' base layers and the attention gate."""
    return [_base_linear(_projection(layer, path)) for path in ADAPTED_PROJECTIONS + UNADAPTED_PROJECTIONS]


def _fp8_refusal(layer: nn.Module, multiple: int) -> str | None:
    for base in _frozen_bases(layer):
        if base.out_features % multiple or base.in_features % multiple:
            return f"frozen base [{base.out_features}, {base.in_features}]: the FP8 GEMM takes dims divisible by {multiple}"
    return None


def _release_bf16_weight(linear: nn.Module, weight: FrozenFP8Weight | MXFP8Weight) -> int:
    """Hands ``linear`` its FP8 weight and swaps its bf16 one for an empty frozen parameter of the same dtype and
    device, so the bf16 storage is freed once nothing else holds it. Returns the bytes let go."""
    released = linear.weight.numel() * linear.weight.element_size()
    setattr(linear, _FP8_WEIGHT, weight)
    linear.weight = nn.Parameter(linear.weight.new_empty(0), requires_grad=False)
    return released


@torch.no_grad()
def quantize_frozen_base(layer: nn.Module, mode: str = FP8) -> tuple[int, int]:
    """The layer's eight frozen base weights in ``mode``'s format, once, their bf16 storage released: 128x128 E4M3
    blocks (``FP8``) or MXFP8 32x32 tiles (``FP8_MX``); q, k, v and the attention gate as one packed weight when every
    width is a multiple of the format's block (Glimmer's 4,096, 256, 256 and 4,096). Returns the bf16 bytes released
    and the FP8 bytes held."""
    block, quantize = (FP8_BLOCK_SIZE, quantize_weight_128x128) if mode == FP8 else (MX_GROUP, quantize_weight_mx)
    attention = [_base_linear(_projection(layer, path)) for path in PACKED_ATTENTION_PROJECTIONS]
    widths = [linear.out_features for linear in attention]
    released = held = 0
    packed = None
    if not any(width % block for width in widths):
        weights = [linear.weight for linear in attention]
        whole = packed_weight(weights)
        packed_fp8 = quantize(whole if whole is not None else pack_frozen_weights(weights)[0])
        del weights, whole
        starts = itertools.accumulate([0, *widths[:-1]])
        slices = tuple(packed_fp8.slice_rows(start, width) for start, width in zip(starts, widths, strict=True))
        released += sum(_release_bf16_weight(linear, s) for linear, s in zip(attention, slices, strict=True))
        # A slice's codes (and MXFP8 tile exponents) are views of the packed weight; its own scales are held besides.
        own = (lambda s: (s.scale_bwd,)) if mode == FP8 else (lambda s: (s.scale_fwd, s.scale_bwd))
        held += packed_fp8.nbytes + sum(t.numel() * t.element_size() for s in slices for t in own(s))
        packed = (packed_fp8, slices)
    for base in _frozen_bases(layer):
        if getattr(base, _FP8_WEIGHT, None) is None:
            weight = quantize(base.weight)
            released += _release_bf16_weight(base, weight)
            held += weight.nbytes
    setattr(layer, _FP8_PACKED, packed)
    setattr(layer, _FP8_MODE, mode)
    return released, held


@torch.no_grad()
def round_frozen_base(layer: nn.Module) -> None:
    """The emulation's weights: the layer's eight frozen base weights rounded in place to 128x128 E4M3 blocks, as
    :func:`quantize_frozen_base` quantizes them (a packed 128-row slice is the same blocks alone), dtype, storage and
    packing kept."""
    for base in _frozen_bases(layer):
        round_weight_128x128_(base.weight)
        setattr(base, _FP8_EMULATED, True)
    setattr(layer, _FP8_MODE, FP8_EMULATE)


@contextlib.contextmanager
def _dequantized_frozen_base(layer: nn.Module):
    """The layer's FP8 base weights back in their dtype for a call the block hands to the layer's own forward (a
    cached call, a refused layer), released again after it."""
    bases = [base for base in _frozen_bases(layer) if getattr(base, _FP8_WEIGHT, None) is not None]
    try:
        for base in bases:
            weight = getattr(base, _FP8_WEIGHT)
            decode = dequantize_weight_mx if isinstance(weight, MXFP8Weight) else dequantize_weight_128x128
            base.weight = nn.Parameter(decode(weight), requires_grad=False)
        yield
    finally:
        for base in bases:
            base.weight = nn.Parameter(base.weight.new_empty(0), requires_grad=False)


# --- the census: what each layer runs, in one log line per model ------------------------------------------------


class _Census:
    """Each text decoder layer's outcome at its first call (and again when its adapters change), logged when every
    layer has reported, if the counts changed; the calls the block hands back warn once each. Holds the model's
    decoder layers for the one frozen-base FP8 decision per model."""

    def __init__(self, layers: Sequence[nn.Module]) -> None:
        self.decoder_layers = list(layers)
        self.layers, self.outcomes, self.fresh, self.logged, self.warned = len(layers), {}, set(), None, set()
        self.adapter_dtype = None
        self.fp8_resolved = False

    def report(self, layer: nn.Module, refusal: str, packed: bool, x: torch.Tensor) -> None:
        self.outcomes[id(layer)] = (refusal, packed, getattr(layer, _FP8_MODE, None))
        self.fresh.add(id(layer))
        if not refusal:
            query = layer.self_attn.q_proj
            self.adapter_dtype = query.lora_A[query.active_adapters[0]].weight.dtype
        reasons = sorted({r for r, _, _ in self.outcomes.values() if r})
        fused = [(p, m) for r, p, m in self.outcomes.values() if not r]
        modes = [m for _, m in fused]
        counts = (
            len(fused),
            sum(p for p, _ in fused),
            len(self.outcomes) - len(fused),
            modes.count(FP8) + modes.count(FP8_MX),
            modes.count(FP8_EMULATE),
        )
        if len(self.fresh) < self.layers:
            return
        self.fresh = set()
        if counts == self.logged:
            return
        self.logged = counts
        device = x.device.type
        autocast = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else "off"
        fp8 = f" Frozen base GEMMs in FP8 in {counts[3]} of them." if counts[3] else ""
        fp8 += f" Frozen base GEMMs on FP8-rounded operands (emulate) in {counts[4]} of them." if counts[4] else ""
        (logger.warning if counts[2] else logger.info)(
            f"Fused LoRA block: {counts[0]} of {self.layers} text decoder layers fused, {counts[1]} of them with q, k, "
            f"v and the attention gate packed, {counts[2]} refused{': ' if reasons else ''}{'; '.join(reasons[:3])}. "
            f"Triton kernels {'on' if kernels_apply(x) else 'off'}, adapters {self.adapter_dtype}, autocast {autocast}."
            f"{fp8}"
        )

    def warn_once(self, key: str, message: str) -> None:
        if key not in self.warned:
            self.warned.add(key)
            logger.warning(message)


# --- the block -----------------------------------------------------------------------------------------------------


def _lora_output(module: LoraLinear, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """PEFT's ``Linear.forward`` after its base layer, for one plain adapter: ``x`` cast to the adapter's dtype, its
    dropout module and ``lora_A``, then ``base + lora_B(h) * scaling`` in the base output's dtype. Where the kernels
    apply and ``base``, ``h`` and ``lora_B`` share a dtype, that sum is ``addmm``'s (out of place, so a matmul output
    the checkpointing plan keeps is never written): two roundings where eager rounds three times, and neither the
    ``[tokens, out]`` product nor its gradient is ever held; its backward (:class:`_LoRATerm`) scales the rank-wide
    gradients in the GEMMs' accumulators."""
    if module.disable_adapters or module.merged:
        return base
    adapter = module.active_adapters[0]
    lora_a, lora_b = module.lora_A[adapter], module.lora_B[adapter]
    if x.dtype != lora_a.weight.dtype and module.cast_input_dtype_enabled:  # PEFT's _cast_input_dtype
        x = x.to(lora_a.weight.dtype)
    h, scaling = lora_a(module.lora_dropout[adapter](x)), module.scaling[adapter]
    if kernels_apply(base) and base.dtype == h.dtype == lora_b.weight.dtype:
        rows, rank = base.reshape(-1, base.shape[-1]), h.reshape(-1, h.shape[-1])
        return _LoRATerm.apply(rows, rank, lora_b.weight, scaling).view(base.shape)
    return (base + lora_b(h) * scaling).to(base.dtype)


def _attention_input_pack(layer: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]] | None:
    """The packed ``q | k | v | attention gate`` weight and its widths where the kernels apply, the weights share one
    storage and an active autocast runs in their dtype (the backward's GEMM runs outside it); else None."""
    weights = [_base_linear(_projection(layer, path)).weight for path in PACKED_ATTENTION_PROJECTIONS]
    device = x.device.type
    autocast = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else weights[0].dtype
    if not kernels_apply(x) or autocast != weights[0].dtype:
        return None
    packed = packed_weight(weights)
    return None if packed is None else (packed, tuple(w.shape[0] for w in weights))


def _frozen_linear(linear: nn.Module, x: torch.Tensor, x_fp8: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
    """The frozen base GEMM of ``linear`` (a LoRA layer's base, or a plain linear): in FP8 where its weight was
    quantized, on ``x``'s groups ``x_fp8`` in the weight's format (1x128, or MXFP8's 1x32) when the layer quantized
    ``x`` once for every GEMM that reads it; emulated where it was rounded; else ``F.linear``."""
    base = _base_linear(linear)
    if (weight := getattr(base, _FP8_WEIGHT, None)) is not None:
        if isinstance(weight, MXFP8Weight):
            return frozen_mx_linear(x, weight, *(x_fp8 or (None, None)))
        return frozen_fp8_linear(x, weight, *(x_fp8 or (None, None)))
    if getattr(base, _FP8_EMULATED, False):
        return emulated_fp8_linear(x, base.weight)
    return F.linear(x, base.weight)


def _adapted_linear(module: LoraLinear, x: torch.Tensor, x_fp8: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
    return _lora_output(module, x, _frozen_linear(module, x, x_fp8))


def _requested_fp8_mode() -> tuple[str | None, str, bool]:
    """The mode ``HALO_FUSED_LORA_BLOCK_FP8`` asks for (None: bf16), why, as the log line says it, and whether its
    value is none of those it takes."""
    switch = env_str(FP8_SWITCH)
    if switch is None or not switch.strip():
        return None, f"{FP8_SWITCH} unset; 1 runs them in FP8, emulate rounds their operands as FP8 does", False
    if switch.strip().lower() == FP8_EMULATE:
        return FP8_EMULATE, f"{FP8_SWITCH}={switch}", False
    flag = parse_flag(switch)
    if flag is None:
        return None, f"{FP8_SWITCH}={switch!r} is none of 0, 1, emulate", True
    return (FP8 if flag else None), f"{FP8_SWITCH}={switch}", False


def _resolve_fp8_format(device: torch.device) -> tuple[str, str | None]:
    """The FP8 format of the frozen base GEMMs on ``device``, chosen by its compute capability here and nowhere else:
    SM90's (and CPU's) 1x128 x 128x128 blocks, SM100's MXFP8, or a refusal naming why neither runs."""
    blockwise = blockwise_fp8_refusal(device)
    if blockwise is None:
        return FP8, None
    mxfp8 = mxfp8_refusal(device)
    if mxfp8 is None:
        return FP8_MX, None
    return FP8, f"{blockwise}; and MXFP8: {mxfp8}"


def _resolve_frozen_base_fp8(census: _Census, x: torch.Tensor) -> None:
    """Once per model, at the first call of a layer the gates pass: whether the frozen base GEMMs run in bf16 (the
    default), in FP8 (every passing layer's base quantized in the device's format and its bf16 copy freed before the
    step allocates an activation) or in its emulation (the bf16 weights rounded in place); one log line says which and
    why."""
    census.fp8_resolved = True
    mode, why, invalid = _requested_fp8_mode()
    refusal = None
    if mode == FP8:
        mode, refusal = _resolve_fp8_format(x.device)
    if mode is None or refusal:
        reason = f"{why}, but {refusal}" if refusal else why
        (logger.warning if invalid or refusal else logger.info)(
            f"Frozen base GEMMs of the fused LoRA block: bf16 ({reason})."
        )
        return
    layers = [
        layer
        for layer in census.decoder_layers
        if not layer_refusal(type(layer).__name__, layer)
        and not _fp8_refusal(layer, MX_GROUP if mode == FP8_MX else 16)
    ]
    allocated = torch.cuda.memory_allocated(x.device) if x.is_cuda else 0
    released = held = 0
    # A first call under inference mode (generation) must not make the weights inference tensors.
    with torch.inference_mode(False):
        for layer in layers:
            if getattr(layer, _FP8_MODE, None) is not None:
                continue
            if mode == FP8_EMULATE:
                round_frozen_base(layer)
                continue
            layer_released, layer_held = quantize_frozen_base(layer, mode)
            released, held = released + layer_released, held + layer_held
    counted = f"in {len(layers)} of {len(census.decoder_layers)} layers"
    if mode == FP8_EMULATE:
        logger.info(
            f"Frozen base GEMMs of the fused LoRA block: emulate ({why}) {counted}: weights rounded in place to 128x128 "
            "E4M3 blocks (dtype and memory kept), activations and input gradients to 1x128 E4M3 groups, GEMMs in the "
            "model's dtype."
        )
        return
    freed = ""
    if x.is_cuda:
        torch.cuda.empty_cache()
        freed = f", {(allocated - torch.cuda.memory_allocated(x.device)) / _GIB:.2f} GiB freed on {x.device}"
    blocks = (
        "1x128 activation and 128x128 weight blocks in E4M3"
        if mode == FP8
        else "MXFP8: 1x32 activation and 32x32 weight blocks in E4M3 with power-of-two E8M0 scales"
    )
    logger.info(
        f"Frozen base GEMMs of the fused LoRA block: FP8 ({why}) {counted}, {blocks}, fp32 accumulation; base weights "
        f"{released / _GIB:.2f} GiB bf16 -> {held / _GIB:.2f} GiB FP8{freed}."
    )


def fused_decoder_layer_forward(
    layer: nn.Module,
    original_forward: Callable,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    """``MuseGlimmerTextDecoderLayer.forward`` (attention and MLP inlined) for a training forward without a cache; a
    cached call, or a layer the gates refuse, runs ``original_forward``.

    - The adapters keep PEFT's modules, parameters and state-dict keys, their dtype (PEFT keeps them in fp32 over a
      bf16 model) and their dropout modules, called in the eager order, so the masks and the RNG stream are eager's.
    - Every GEMM is the 2-D ``aten.mm`` the eager linear dispatches to, with the same operands, so the checkpointing
      plan's selective modes and its measured memory see the same matmuls; no TorchDispatchMode of its own.
    - Where the kernels do not apply (CPU, or ``HALO_FUSED_LORA_BLOCK_KERNELS=0``) the eager chains run with the
      weights unpacked, in the eager order, so the forward and backward are the eager layer's bit for bit.
    - Under ``HALO_FUSED_LORA_BLOCK_FP8=1`` the eight frozen base GEMMs and their input gradients run in FP8 (the
      plan keeps their ``aten._scaled_mm_v2`` like an ``aten.mm``), under ``emulate`` on operands rounded as FP8
      rounds them; the norms, attention, adapters, head, loss and optimizer keep their dtypes either way."""
    census = getattr(layer, _CENSUS)
    # Checked at the first call and again whenever the projections or their active adapters change (a forward before
    # PEFT wraps the layer must not keep it refused).
    adapters = tuple((id(m), getattr(m, "active_adapters", None)) for m in map(layer.get_submodule, _ADAPTED_NAMES))
    if getattr(layer, _ADAPTERS, None) != adapters:
        setattr(layer, _ADAPTERS, adapters)
        refusal = layer_refusal(type(layer).__name__, layer) or ""
        setattr(layer, _REFUSAL, refusal)
        if not refusal:
            # Probed once: the fused SwiGLU where the activation is exactly SiLU, else the layer's act_fn product.
            setattr(layer, _GLU_COMBINE, resolve_fused_glu_mul(layer.mlp.act_fn))
            if not census.fp8_resolved:
                _resolve_frozen_base_fp8(census, hidden_states)
        if refusal:
            packed = False
        elif getattr(layer, _FP8_MODE, None) in (FP8, FP8_MX):
            packed = getattr(layer, _FP8_PACKED) is not None
        else:
            packed = _attention_input_pack(layer, hidden_states) is not None
        setattr(layer, _PACKED, packed)
        census.report(layer, refusal, packed, hidden_states)
    refusal = getattr(layer, _REFUSAL)
    past_key_values = kwargs.pop("past_key_values", None)
    if not refusal and (cache is not None or past_key_values is not None):
        census.warn_once(
            "cache",
            ("The fused LoRA block hands calls with a cache (generation, use_cache) to the layers' own forward."),
        )
    if refusal or cache is not None or past_key_values is not None:
        with _dequantized_frozen_base(layer):
            return original_forward(
                hidden_states,
                position_embeddings,
                attention_mask,
                position_ids=position_ids,
                cache=cache if cache is not None else past_key_values,
                **kwargs,
            )
    attn, mlp = layer.self_attn, layer.mlp
    residual = hidden_states
    norm = layer.input_layernorm
    # In FP8 each kernel that writes a base GEMM's input also writes its 1x128 E4M3 groups (``*_fp8``); in MXFP8 each
    # such input is quantized once, after its kernel, for every GEMM that reads it. Either is dropped after its last
    # GEMM, as a [tokens, 19,968] one is 0.6 GiB at 32k tokens.
    fp8 = getattr(layer, _FP8_MODE, None) == FP8
    mx = getattr(layer, _FP8_MODE, None) == FP8_MX
    if fp8:
        x, *x_fp8 = centered_rms_norm_quant_fp8(hidden_states, norm.weight, norm.eps)
        packed = getattr(layer, _FP8_PACKED)
    elif mx:
        x = centered_rms_norm(hidden_states, norm.weight, norm.eps)
        x_fp8, packed = quantize_activation_mx(x), getattr(layer, _FP8_PACKED)
    else:
        x, x_fp8 = centered_rms_norm(hidden_states, norm.weight, norm.eps), None
        # The eager order (each projection's base, then its adapter; the gate after the attention) is the one autograd
        # sums the input's gradient in, so the eager path keeps it to stay bit for bit.
        packed = _attention_input_pack(layer, x)
        if packed is None and getattr(layer, _PACKED):
            setattr(layer, _PACKED, False)
            census.warn_once(
                "packing",
                (
                    "A layer of the fused LoRA block lost its packed q, k, v and attention gate weights (a .to() or a "
                    "re-materialization gave each its own storage); it runs them unpacked."
                ),
            )
    if packed is not None:
        if fp8:
            q_base, k_base, v_base, gate = packed_frozen_fp8_linears(x, *packed, *x_fp8)
            del x_fp8
        elif mx:
            q_base, k_base, v_base, gate = packed_frozen_mx_linears(x, *packed, *x_fp8)
            del x_fp8
        elif getattr(layer, _FP8_MODE, None) == FP8_EMULATE:
            q_base, k_base, v_base, gate = packed_emulated_fp8_linears(x, *packed)
        else:
            q_base, k_base, v_base, gate = _PackedFrozenLinears.apply(x, *packed)
        query = _lora_output(attn.q_proj, x, q_base)
        key = _lora_output(attn.k_proj, x, k_base)
        value = _lora_output(attn.v_proj, x, v_base)
    else:
        query, key, value = (
            _adapted_linear(attn.q_proj, x, x_fp8),
            _adapted_linear(attn.k_proj, x, x_fp8),
            _adapted_linear(attn.v_proj, x, x_fp8),
        )
    input_shape = x.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    eps = attn.qk_norm.eps
    query = qk_norm_rope(query.view(hidden_shape).transpose(1, 2), cos, sin, attn.qk_scale_factor, eps)
    key = qk_norm_rope(key.view(hidden_shape).transpose(1, 2), cos, sin, None, eps)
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
        dropout=attn.attention_dropout if attn.training else 0.0,
        scaling=attn.scaling,
        sliding_window=attn.sliding_window,
        position_ids=position_ids,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    if packed is None:
        gate = _frozen_linear(attn.gate_proj, x, x_fp8)
        del x_fp8
    if fp8:
        gated, *gated_fp8 = sigmoid_gate_quant_fp8(attn_output, gate)
    else:
        gated = sigmoid_gate(attn_output, gate)
        gated_fp8 = quantize_activation_mx(gated) if mx else None
    attn_output = _adapted_linear(attn.o_proj, gated, gated_fp8)
    del gated_fp8

    norm, next_norm = layer.post_attention_layernorm, layer.pre_feedforward_layernorm
    if fp8:
        residual, y, *y_fp8 = norm_residual_add_norm_quant_fp8(
            attn_output, residual, norm.weight, norm.eps, next_norm.weight, next_norm.eps
        )
    else:
        residual, y = norm_residual_add_norm(
            attn_output, residual, norm.weight, norm.eps, next_norm.weight, next_norm.eps
        )
        y_fp8 = quantize_activation_mx(y) if mx else None
    gate_out = _adapted_linear(mlp.gate_proj, y, y_fp8)
    up_out = _adapted_linear(mlp.up_proj, y, y_fp8)
    del y_fp8
    combine = getattr(layer, _GLU_COMBINE)
    if fp8 and combine is not None and combine.name == "silu":
        activated, *activated_fp8 = swiglu_fp8(gate_out, up_out)
    else:
        activated = combine(gate_out, up_out) if combine is not None else mlp.act_fn(gate_out) * up_out
        activated_fp8 = quantize_activation_mx(activated) if mx else None
    mlp_out = _adapted_linear(mlp.down_proj, activated, activated_fp8)
    del activated_fp8
    norm = layer.post_feedforward_layernorm
    return norm_residual_add(mlp_out, residual, norm.weight, norm.eps)


def install_fused_lora_blocks(
    model: nn.Module, *, use_liger_kernel: bool, use_fp8: bool = False, tokens_per_forward: int | None = None
) -> str | None:
    """Gives every Glimmer text decoder layer of ``model`` the fused block's forward and packs its frozen attention
    input weights, before or after the adapters wrap it. Returns why it installed nothing, or None. Each layer checks
    its adapters at its first call and keeps its own forward if they do not pass (:func:`layer_refusal`); one log line
    per model then gives the counts of fused, packed and refused layers. Idempotent.

    ``tokens_per_forward``, the run's configured tokens per forward (max_length x per-device batch, fixed for the run),
    under ``HALO_FUSED_LORA_BLOCK_MIN_TOKENS`` installs nothing: a step that small waits on the host, and the block's
    extra launches made it slower than the model's own layers (0.97x at 1,024 tokens on the 30B, H200). The layers
    then stay exactly as they were: their own forward, nothing packed, no FP8."""
    if reason := model_refusal(model, use_liger_kernel=use_liger_kernel, use_fp8=use_fp8):
        return reason
    floor = env_non_negative_int(MIN_TOKENS_SWITCH, MIN_TOKENS_DEFAULT)
    if tokens_per_forward is not None and tokens_per_forward < floor:
        return (
            f"the run's {tokens_per_forward} tokens per forward (max_length x per-device batch) are under "
            f"{MIN_TOKENS_SWITCH}={floor}, where the host bounds the step"
        )
    layers = _decoder_layers(model)
    census = _Census([module for _, module in layers])
    for _, module in layers:
        setattr(module, _CENSUS, census)
        if getattr(module, _INSTALLED, False):
            continue
        pack_attention_input_weights(module)
        _route_class_forward(type(module))
        setattr(module, _INSTALLED, True)
    return None


def _route_class_forward(layer_class: type) -> None:
    """Route the decoder layer CLASS's forward through the block for the instances it is installed on. transformers
    checkpoints a layer only through the wrapper around its class's ``forward``: a forward set on the instance runs
    unchecked, with no error, keeping every activation of every layer (the out-of-memory of the first GPU parity run at
    16k tokens). :func:`patch_layer_forward` puts the wrapper around the routing forward; the class's earlier forward
    runs inside it as an inner one. Other instances of the class keep their own forward. Once per class."""
    if getattr(layer_class, _CLASS_FORWARD, False):
        return
    original = layer_class.forward

    def forward(self, *args, **kwargs):
        if getattr(self, _INSTALLED, False):
            return fused_decoder_layer_forward(self, functools.partial(original, self), *args, **kwargs)
        return original(self, *args, **kwargs)

    patch_layer_forward(layer_class, forward)
    setattr(layer_class, _CLASS_FORWARD, True)
