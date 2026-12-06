"""PEFT's LoRA ``Linear`` with its up projection summed into the frozen base output in one streamed pass: each plain
adapter's ``base + lora_B(h) * scaling`` runs as :class:`~halo.kernels.lora_up_accumulate.LoRATerm` where the stream
takes its operands, so no ``[tokens, out]`` product, scaled copy or gradient copy is written. Any other call runs PEFT's
own forward."""

from __future__ import annotations

import functools

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

from halo.kernels.lora_up_accumulate import LoRATerm, lora_up_accumulate_refusal

# Set on a LoRA linear whose forward this module installed.
_INSTALLED = "_halo_streamed_lora_linear"


def _streamed_forward(module: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """``LoraLinear.forward`` for one active plain adapter, its sum streamed where the stream takes the operands; PEFT's
    own forward for any other call (extra arguments, adapters off or merged, several adapters, DoRA, a LoRA bias)."""
    adapters = module.active_adapters
    adapter = adapters[0] if len(adapters) == 1 else None
    plain = adapter in module.lora_A and adapter not in module.lora_variant and not module.lora_bias.get(adapter)
    if args or kwargs or module.disable_adapters or module.merged or not plain:
        return LoraLinear.forward(module, x, *args, **kwargs)
    lora_a, lora_b, scaling = module.lora_A[adapter], module.lora_B[adapter], module.scaling[adapter]
    base = module.base_layer(x)
    h = lora_a(module.lora_dropout[adapter](module._cast_input_dtype(x, lora_a.weight.dtype)))
    rows, rank = base.reshape(-1, base.shape[-1]), h.reshape(-1, h.shape[-1])
    if lora_up_accumulate_refusal(rows, rank, lora_b.weight) is None:
        return LoRATerm.apply(rows, rank, lora_b.weight, scaling).view(base.shape)
    return (base + lora_b(h) * scaling).to(base.dtype)


def _linear_refusal(module: LoraLinear) -> str | None:
    """Why this LoRA linear keeps PEFT's forward for the run, or None."""
    if any(type(p).__name__ == "DTensor" for p in module.parameters()):
        return "a sharded (DTensor) parameter"
    hooks = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    if "forward" in vars(module) or any(getattr(module, h) for h in hooks):
        return "an instance forward or a hook"
    return None


def install_streamed_lora_linears(model: nn.Module) -> tuple[int, list[str]]:
    """Gives each PEFT LoRA ``Linear`` of ``model`` (that exact class, a subclass keeps its own forward) the streamed
    forward. Returns how many have it, and one reason per LoRA linear that keeps PEFT's. Idempotent."""
    installed, refused = 0, []
    for name, module in model.named_modules():
        if type(module) is not LoraLinear:
            continue
        if not getattr(module, _INSTALLED, False):
            if reason := _linear_refusal(module):
                refused.append(f"{name}: {reason}")
                continue
            module.forward = functools.partial(_streamed_forward, module)
            setattr(module, _INSTALLED, True)
        installed += 1
    return installed, refused
