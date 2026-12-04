"""The fused LoRA decoder block for Muse Glimmer's text layers: the layer's forward with PEFT's LoRA Linear inlined
in the eager order, its eager chains run as the kernels of ``halo.kernels.fused_lora_block``, the frozen q, k, v and
attention gate weights packed for one input-gradient GEMM; the gates that refuse what it does not reproduce, and one
log line per model saying what its layers run."""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer.modeling_muse_glimmer import eager_attention_forward

from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.fused_lora_block import (
    centered_rms_norm,
    kernels_apply,
    norm_residual_add,
    norm_residual_add_norm,
    qk_norm_rope,
    sigmoid_gate,
)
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


# --- the census: what each layer runs, in one log line per model ------------------------------------------------


class _Census:
    """Each text decoder layer's outcome at its first call (and again when its adapters change), logged when every
    layer has reported, if the counts changed; the calls the block hands back warn once each."""

    def __init__(self, layers: int) -> None:
        self.layers, self.outcomes, self.fresh, self.logged, self.warned = layers, {}, set(), None, set()
        self.adapter_dtype = None

    def report(self, layer: nn.Module, refusal: str, packed: bool, x: torch.Tensor) -> None:
        self.outcomes[id(layer)] = (refusal, packed)
        self.fresh.add(id(layer))
        if not refusal:
            query = layer.self_attn.q_proj
            self.adapter_dtype = query.lora_A[query.active_adapters[0]].weight.dtype
        reasons = sorted({r for r, _ in self.outcomes.values() if r})
        fused = [p for r, p in self.outcomes.values() if not r]
        counts = (len(fused), sum(fused), len(self.outcomes) - len(fused))
        if len(self.fresh) < self.layers:
            return
        self.fresh = set()
        if counts == self.logged:
            return
        self.logged = counts
        device = x.device.type
        autocast = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else "off"
        (logger.warning if counts[2] else logger.info)(
            f"Fused LoRA block: {counts[0]} of {self.layers} text decoder layers fused, {counts[1]} of them with q, k, "
            f"v and the attention gate packed, {counts[2]} refused{': ' if reasons else ''}{'; '.join(reasons[:3])}. "
            f"Triton kernels {'on' if kernels_apply(x) else 'off'}, adapters {self.adapter_dtype}, autocast {autocast}."
        )

    def warn_once(self, key: str, message: str) -> None:
        if key not in self.warned:
            self.warned.add(key)
            logger.warning(message)


# --- the block -----------------------------------------------------------------------------------------------------


def _lora_output(module: LoraLinear, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """PEFT's ``Linear.forward`` after its base layer, for one plain adapter: ``x`` cast to the adapter's dtype, its
    dropout module and ``lora_A``, then ``base + lora_B(h) * scaling`` in the base output's dtype. Where the kernels
    apply and ``base``, ``h`` and ``lora_B`` share a dtype, that sum is one ``addmm`` (out of place, so a matmul
    output the checkpointing plan keeps is never written): one rounding where eager rounds three times, and neither
    the ``[tokens, out]`` product nor its gradient is ever held; its backward scales the rank-wide gradients."""
    if module.disable_adapters or module.merged:
        return base
    adapter = module.active_adapters[0]
    lora_a, lora_b = module.lora_A[adapter], module.lora_B[adapter]
    if x.dtype != lora_a.weight.dtype and module.cast_input_dtype_enabled:  # PEFT's _cast_input_dtype
        x = x.to(lora_a.weight.dtype)
    h, scaling = lora_a(module.lora_dropout[adapter](x)), module.scaling[adapter]
    if kernels_apply(base) and base.dtype == h.dtype == lora_b.weight.dtype:
        rows, rank = base.reshape(-1, base.shape[-1]), h.reshape(-1, h.shape[-1])
        return torch.addmm(rows, rank, lora_b.weight.t(), alpha=scaling).view(base.shape)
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


def _adapted_linear(module: LoraLinear, x: torch.Tensor) -> torch.Tensor:
    return _lora_output(module, x, F.linear(x, module.get_base_layer().weight))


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
      weights unpacked, in the eager order, so the forward and backward are the eager layer's bit for bit."""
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
        setattr(layer, _PACKED, not refusal and _attention_input_pack(layer, hidden_states) is not None)
        census.report(layer, refusal, getattr(layer, _PACKED), hidden_states)
    refusal = getattr(layer, _REFUSAL)
    past_key_values = kwargs.pop("past_key_values", None)
    if not refusal and (cache is not None or past_key_values is not None):
        census.warn_once(
            "cache",
            ("The fused LoRA block hands calls with a cache (generation, use_cache) to the layers' own forward."),
        )
    if refusal or cache is not None or past_key_values is not None:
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
    x = centered_rms_norm(hidden_states, norm.weight, norm.eps)

    # The eager order (each projection's base, then its adapter; the gate after the attention) is the one autograd sums
    # the input's gradient in, so the eager path keeps it to stay bit for bit.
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
        q_base, k_base, v_base, gate = _PackedFrozenLinears.apply(x, *packed)
        query = _lora_output(attn.q_proj, x, q_base)
        key = _lora_output(attn.k_proj, x, k_base)
        value = _lora_output(attn.v_proj, x, v_base)
    else:
        query, key, value = (
            _adapted_linear(attn.q_proj, x),
            _adapted_linear(attn.k_proj, x),
            _adapted_linear(attn.v_proj, x),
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
        gate = F.linear(x, attn.gate_proj.weight)
    attn_output = _adapted_linear(attn.o_proj, sigmoid_gate(attn_output, gate))

    norm, next_norm = layer.post_attention_layernorm, layer.pre_feedforward_layernorm
    residual, y = norm_residual_add_norm(attn_output, residual, norm.weight, norm.eps, next_norm.weight, next_norm.eps)
    gate_out = _adapted_linear(mlp.gate_proj, y)
    up_out = _adapted_linear(mlp.up_proj, y)
    combine = getattr(layer, _GLU_COMBINE)
    activated = combine(gate_out, up_out) if combine is not None else mlp.act_fn(gate_out) * up_out
    mlp_out = _adapted_linear(mlp.down_proj, activated)
    norm = layer.post_feedforward_layernorm
    return norm_residual_add(mlp_out, residual, norm.weight, norm.eps)


def install_fused_lora_blocks(model: nn.Module, *, use_liger_kernel: bool, use_fp8: bool = False) -> str | None:
    """Gives every Glimmer text decoder layer of ``model`` the fused block's forward and packs its frozen attention
    input weights, before or after the adapters wrap it. Returns why it installed nothing, or None. Each layer checks
    its adapters at its first call and keeps its own forward if they do not pass (:func:`layer_refusal`); one log line
    per model then gives the counts of fused, packed and refused layers. Idempotent."""
    if reason := model_refusal(model, use_liger_kernel=use_liger_kernel, use_fp8=use_fp8):
        return reason
    layers = _decoder_layers(model)
    census = _Census(len(layers))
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
