"""The fused LoRA decoder block for Muse Glimmer's text layers: the layer's forward with PEFT's LoRA Linear inlined
in the eager order, its eager chains run as the kernels of ``halo.kernels.fused_lora_block``, the frozen q, k, v and
attention gate weights packed for one input-gradient GEMM; and the gates that refuse what it does not reproduce."""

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
    lora_add,
    norm_residual_add,
    norm_residual_add_norm,
    qk_norm_rope,
    sigmoid_gate,
)

logger = logging.getLogger(__name__)

TEXT_MODEL_TYPE = "muse_glimmer_text"
DECODER_LAYER_CLASS = "MuseGlimmerTextDecoderLayer"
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
_REFUSAL = "_halo_fused_lora_block_refusal"
_GLU_COMBINE = "_halo_fused_lora_block_glu_combine"
_INSTALLED = "_halo_fused_lora_block"
_ADAPTER_DTYPE = "_halo_fused_lora_block_adapter_dtype"


# --- packing -------------------------------------------------------------------------------------------------------


def pack_frozen_weights(weights: Sequence[torch.Tensor]) -> tuple[torch.Tensor, tuple[int, ...]]:
    """``nn.Linear`` weights ``[out_i, in]`` over one input, stacked on the output axis into ``[sum(out_i), in]``,
    with each block's width for :func:`split_packed_output`."""
    widths = tuple(weight.shape[0] for weight in weights)
    if len({weight.shape[1:] for weight in weights}) != 1 or len({weight.dtype for weight in weights}) != 1:
        raise ValueError(f"packed weights need one input width and dtype, got {[tuple(w.shape) for w in weights]}")
    return torch.cat([weight.detach() for weight in weights], dim=0).contiguous(), widths


def split_packed_output(packed: torch.Tensor, widths: Sequence[int]) -> tuple[torch.Tensor, ...]:
    """Views of each projection's columns of a packed GEMM's ``[..., sum(widths)]`` output (or rows of the packed
    weight, with ``packed`` transposed): no copy."""
    return packed.split(tuple(widths), dim=-1)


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


def layer_refusal(name: str, layer: nn.Module) -> str | None:
    """Why the block would not reproduce this decoder layer as PEFT wrapped it, or None."""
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
    # By name: this layer imports nothing of torch.distributed.
    if any(type(p).__name__ == "DTensor" for p in model.parameters()):
        return "a sharded (DTensor) parameter: the block packs whole local weights, without TP or FSDP2"
    if not _decoder_layers(model):
        return f"no {DECODER_LAYER_CLASS} in the model"
    return None


def fused_lora_block_refusal(model: nn.Module, *, use_liger_kernel: bool, use_fp8: bool) -> str | None:
    """Why the fused block would not reproduce this model's training step, or None when every text decoder layer is
    Glimmer's with a plain frozen-base LoRA adapter on the reference recipe's seven projections."""
    if reason := model_refusal(model, use_liger_kernel=use_liger_kernel, use_fp8=use_fp8):
        return reason
    for name, layer in _decoder_layers(model):
        if reason := layer_refusal(name, layer):
            return reason
    return None


def _decoder_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if type(m).__name__ == DECODER_LAYER_CLASS]


# --- the block -----------------------------------------------------------------------------------------------------


def _lora_output(module: LoraLinear, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """PEFT's ``Linear.forward`` after its base layer, for one plain adapter: ``x`` cast to the adapter's dtype, its
    dropout module, ``lora_B(lora_A(.))``, then the scaled sum cast back to the base output's dtype."""
    if module.disable_adapters or module.merged:
        return base
    adapter = module.active_adapters[0]
    lora_a, lora_b = module.lora_A[adapter], module.lora_B[adapter]
    if x.dtype != lora_a.weight.dtype:  # PEFT's _cast_input_dtype
        x = x.to(lora_a.weight.dtype)
    return lora_add(base, lora_b(lora_a(module.lora_dropout[adapter](x))), module.scaling[adapter])


def _packed_attention_inputs(layer: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, ...] | None:
    """The base outputs of ``q, k, v`` and the attention gate over ``x`` with one packed input gradient, where the
    kernels apply and the weights share their storage; else None, and the eager order runs."""
    weights = [_base_linear(_projection(layer, path)).weight for path in PACKED_ATTENTION_PROJECTIONS]
    if kernels_apply(x) and (packed := packed_weight(weights)) is not None:
        return _PackedFrozenLinears.apply(x, packed, tuple(w.shape[0] for w in weights))
    return None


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
    refusal = getattr(layer, _REFUSAL, None)
    if refusal is None:
        refusal = layer_refusal(type(layer).__name__, layer) or ""
        setattr(layer, _REFUSAL, refusal)
        if refusal:
            logger.warning(f"The fused LoRA block keeps this layer's own forward: {refusal}")
        # Probed once: the fused SwiGLU where the activation is exactly SiLU, else the layer's own act_fn product.
        setattr(layer, _GLU_COMBINE, resolve_fused_glu_mul(layer.mlp.act_fn))
        if not refusal and (dtype := getattr(layer, _ADAPTER_DTYPE, None)) is not None:
            cast_adapters(layer, dtype)
    past_key_values = kwargs.pop("past_key_values", None)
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
    packed = _packed_attention_inputs(layer, x)
    if packed is not None:
        q_base, k_base, v_base, gate = packed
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


def cast_adapters(layer: nn.Module, dtype: torch.dtype) -> None:
    """The layer's active LoRA A and B weights in ``dtype``, in place: the same Parameter objects (an optimizer built
    before keeps them), their data cast. PEFT keeps them in fp32 over a bf16 model; in bf16 the adapter's input is no
    longer cast up, and its products run as bf16 GEMMs."""
    for path in ADAPTED_PROJECTIONS:
        module = _projection(layer, path)
        adapter = module.active_adapters[0]
        for linear in (module.lora_A[adapter], module.lora_B[adapter]):
            linear.weight.data = linear.weight.data.to(dtype)


def install_fused_lora_blocks(
    model: nn.Module, *, use_liger_kernel: bool, use_fp8: bool = False, adapter_dtype: torch.dtype | None = None
) -> str | None:
    """Gives every Glimmer text decoder layer of ``model`` the fused block's forward and packs its frozen attention
    input weights, before or after the adapters wrap it. Returns why it installed nothing, or None. Each layer checks
    its adapters at its first call and keeps its own forward if they do not pass (:func:`layer_refusal`). With
    ``adapter_dtype`` (an opt-in mode: bf16 beside the default, the adapters' own dtype), each passing layer casts its
    adapters at that first call, which comes before the first optimizer step. Idempotent."""
    if reason := model_refusal(model, use_liger_kernel=use_liger_kernel, use_fp8=use_fp8):
        return reason
    for _, module in _decoder_layers(model):
        setattr(module, _ADAPTER_DTYPE, adapter_dtype)
        if getattr(module, _INSTALLED, False):
            continue
        pack_attention_input_weights(module)
        # An instance's forward: GradientCheckpointingLayer checkpoints in its __call__, which still runs this.
        module.forward = functools.partial(fused_decoder_layer_forward, module, module.forward)
        setattr(module, _INSTALLED, True)
    return None


def warm_fused_lora_block_kernels(model: nn.Module) -> None:
    """Compiles every kernel the block launches at this model's widths (16 tokens, both head counts, RoPE and NoPE
    layers, fp32 and bf16 adapters), so none compiles mid-run. CUDA only."""
    first = next(model.parameters())
    if not first.is_cuda:
        return
    config = model.config.get_text_config()
    device, dtype = first.device, torch.bfloat16
    hidden, head_dim, tokens = config.hidden_size, config.head_dim, 16

    def backward(*outputs: torch.Tensor) -> None:
        torch.autograd.backward(outputs, [torch.ones_like(o) for o in outputs])

    with torch.inference_mode(False), torch.enable_grad():
        x = torch.randn(1, tokens, hidden, device=device, dtype=dtype, requires_grad=True)
        weight = torch.zeros(hidden, device=device, dtype=dtype)
        backward(centered_rms_norm(x, weight, 1e-6))
        residual = torch.randn_like(x, requires_grad=True)
        backward(norm_residual_add(x, residual, weight, 1e-6))
        backward(*norm_residual_add_norm(x, residual, weight, 1e-6, weight, 1e-6))
        table = torch.randn(1, tokens, head_dim, device=device, dtype=dtype)
        for heads in {config.num_attention_heads, config.num_key_value_heads}:
            for rope in (True, False):
                q = torch.randn(1, tokens, heads, head_dim, device=device, dtype=dtype, requires_grad=True)
                backward(qk_norm_rope(q.transpose(1, 2), table if rope else None, table if rope else None, 1.0, 1e-6))
        width = config.num_attention_heads * head_dim
        a, g = (torch.randn(1, tokens, width, device=device, dtype=dtype, requires_grad=True) for _ in range(2))
        backward(sigmoid_gate(a, g))
        for lora_dtype in (torch.float32, torch.bfloat16):
            base = torch.randn(1, tokens, hidden, device=device, dtype=dtype, requires_grad=True)
            lora = torch.randn(1, tokens, hidden, device=device, dtype=lora_dtype, requires_grad=True)
            backward(lora_add(base, lora, 2.0))
        gate_up = torch.randn(2, 1, tokens, config.intermediate_size, device=device, dtype=dtype, requires_grad=True)
        combine = resolve_fused_glu_mul(torch.nn.functional.silu)
        backward(combine(gate_up[0], gate_up[1]))
