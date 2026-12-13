"""PEFT's LoRA ``Linear`` with its up projection summed into the frozen base output in one streamed pass: each plain
adapter's ``base + lora_B(h) * scaling`` runs as :class:`~halo.kernels.lora_up_accumulate.LoRATerm` where the stream
takes its operands, so no ``[tokens, out]`` product, scaled copy or gradient copy is written; under
``HALO_LORA_BASE_FP8`` the frozen base GEMMs run in block-scaled FP8. A call under ``HALO_LORA_UP_STREAM_MIN_TOKENS``
tokens, and any other call, runs PEFT's own forward."""

from __future__ import annotations

import functools

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

from halo.env import env_flag, env_non_negative_int
from halo.kernels.frozen_fp8_linear import blockwise_fp8_refusal, frozen_fp8_linear, quantize_weight_128x128
from halo.kernels.lora_up_accumulate import LoRATerm, lora_up_accumulate_refusal

# Tokens per forward under which a LoRA linear keeps PEFT's own forward: a step that small waits on the host, and the
# stream's autograd function and op take more host time per call than PEFT's three launches (measured on an H200).
MIN_TOKENS_SWITCH = "HALO_LORA_UP_STREAM_MIN_TOKENS"
MIN_TOKENS_DEFAULT = 8192
# On (0: bf16): each installed linear's frozen base runs its forward and input-gradient GEMMs in 128x128 block-scaled
# FP8 where the device takes them (SM90), from a copy quantized once at install; the bf16 weight stays for PEFT's own
# forward.
FP8_SWITCH = "HALO_LORA_BASE_FP8"
# Set on a LoRA linear whose forward this module installed, and its frozen base's FP8 copy (None: bf16).
_INSTALLED = "_halo_streamed_lora_linear"
_FP8_WEIGHT = "_halo_streamed_lora_linear_fp8_weight"


def _streamed_forward(module: LoraLinear, min_tokens: int, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """``LoraLinear.forward`` for one active plain adapter on at least ``min_tokens`` tokens, its sum streamed where
    the stream takes the operands; PEFT's own forward for any other call (fewer tokens, extra arguments, adapters off
    or merged, several adapters, DoRA, a LoRA bias)."""
    if x.numel() < min_tokens * x.shape[-1] or args or kwargs or module.disable_adapters or module.merged:
        return LoraLinear.forward(module, x, *args, **kwargs)
    adapters = module.active_adapters
    adapter = adapters[0] if len(adapters) == 1 else None
    if adapter not in module.lora_A or adapter in module.lora_variant or module.lora_bias.get(adapter):
        return LoraLinear.forward(module, x, *args, **kwargs)
    lora_a, lora_b, scaling = module.lora_A[adapter], module.lora_B[adapter], module.scaling[adapter]
    fp8_weight = getattr(module, _FP8_WEIGHT)
    if fp8_weight is not None and fp8_weight.qdata.device == x.device:
        base = frozen_fp8_linear(x, fp8_weight)
    else:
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


def fp8_base_refusal(base: nn.Module) -> str | None:
    """Why this frozen base keeps its bf16 GEMMs under ``HALO_LORA_BASE_FP8``, or None."""
    if type(base) is not nn.Linear or base.bias is not None or base.weight.requires_grad:
        return "the base is not a frozen bias-free nn.Linear"
    if base.weight.shape[0] % 16 or base.weight.shape[1] % 16:
        return f"base {tuple(base.weight.shape)}: the FP8 GEMM takes dims divisible by 16"
    return blockwise_fp8_refusal(base.weight.device)


def install_streamed_lora_linears(
    model: nn.Module, *, tokens_per_forward: int | None = None
) -> tuple[int, int, list[str]]:
    """Gives each PEFT LoRA ``Linear`` of ``model`` (that exact class, a subclass keeps its own forward) the streamed
    forward, and under ``HALO_LORA_BASE_FP8`` its frozen base's FP8 copy. Returns how many have the forward, how
    many of them the FP8 base, and why the others keep PEFT's forward or a bf16 base (one reason a linear, or one for
    the run when ``tokens_per_forward``, max_length x per-device batch, is under ``HALO_LORA_UP_STREAM_MIN_TOKENS``).
    Idempotent."""
    min_tokens = env_non_negative_int(MIN_TOKENS_SWITCH, MIN_TOKENS_DEFAULT)
    if tokens_per_forward is not None and tokens_per_forward < min_tokens:
        return 0, 0, [f"the run's {tokens_per_forward} tokens per forward are under {MIN_TOKENS_SWITCH}={min_tokens}"]
    use_fp8 = env_flag(FP8_SWITCH, False)
    installed, fp8, refused = 0, 0, []
    for name, module in model.named_modules():
        if type(module) is not LoraLinear:
            continue
        if not getattr(module, _INSTALLED, False):
            if reason := _linear_refusal(module):
                refused.append(f"{name}: {reason}")
                continue
            fp8_weight = None
            if use_fp8:
                if reason := fp8_base_refusal(module.get_base_layer()):
                    refused.append(f"{name}: bf16 base, {reason}")
                else:
                    fp8_weight = quantize_weight_128x128(module.get_base_layer().weight)
            setattr(module, _FP8_WEIGHT, fp8_weight)
            module.forward = functools.partial(_streamed_forward, module, min_tokens)
            setattr(module, _INSTALLED, True)
        installed += 1
        fp8 += getattr(module, _FP8_WEIGHT) is not None
    return installed, fp8, refused
