"""The fused LoRA decoder block's model side for Muse Glimmer's text layers: the frozen projections that read the same
input packed side by side into one GEMM each (``q | k | v | attention gate`` and ``mlp gate | up``), and the gates
that refuse a model or run the block does not reproduce. The adapters keep PEFT's own modules and state-dict keys; only
the frozen base weights are packed."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.distributed.tensor import DTensor

TEXT_MODEL_TYPE = "muse_glimmer_text"
DECODER_LAYER_CLASS = "MuseGlimmerTextDecoderLayer"
# The projections of one packed GEMM, in packing order, as (submodule, attribute) of a decoder layer.
PACKED_ATTENTION_PROJECTIONS = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "gate_proj"),
)
PACKED_MLP_PROJECTIONS = (("mlp", "gate_proj"), ("mlp", "up_proj"))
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


def _class_name(module: object) -> str:
    """Qualified, as PEFT's LoRA layer and torch's are both named ``Linear``."""
    return f"{type(module).__module__}.{type(module).__qualname__}"


def _projection(layer: nn.Module, path: tuple[str, str]) -> nn.Module | None:
    return getattr(getattr(layer, path[0], None), path[1], None)


def _adapter_refusal(name: str, module: nn.Module | None) -> str | None:
    if not isinstance(module, LoraLinear):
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


def _layer_refusal(name: str, layer: nn.Module) -> str | None:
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


def fused_lora_block_refusal(model: nn.Module, *, use_liger_kernel: bool, use_fp8: bool) -> str | None:
    """Why the fused block would not reproduce this model's training step, or None when every text decoder layer is
    Glimmer's with a plain frozen-base LoRA adapter on the reference recipe's seven projections."""
    if use_fp8:
        return "FP8 is not built: the fused block runs bf16 GEMMs only"
    if use_liger_kernel:
        return "Liger replaces the same norms and MLP; the fused block runs with use_liger_kernel: false"
    config = getattr(model, "config", None)
    text_config = config.get_text_config() if config is not None else None
    if getattr(text_config, "model_type", None) != TEXT_MODEL_TYPE:
        return f"text model type {getattr(text_config, 'model_type', None)!r}, not {TEXT_MODEL_TYPE!r}"
    if any(isinstance(p, DTensor) for p in model.parameters()):
        return "a sharded (DTensor) parameter: the block packs whole local weights, without TP or FSDP2"
    layers = [(n, m) for n, m in model.named_modules() if type(m).__name__ == DECODER_LAYER_CLASS]
    if not layers:
        return f"no {DECODER_LAYER_CLASS} in the model"
    for name, layer in layers:
        if reason := _layer_refusal(name, layer):
            return reason
    return None
