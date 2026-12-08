"""Tiny Muse Glimmer models with the reference row's LoRA recipe, one with the fused LoRA block installed beside one
without, holding the same parameters, and a training step's loss and gradients for each."""

from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from halo.models.fused_lora_block import install_fused_lora_blocks
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY, tiny_family_model

# The reference row's LoRA targets (scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml).
ROW_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj))"
)
# Four layers: the default layer_rope_theta makes the fourth a NoPE layer.
LAYERS = 4


def glimmer(layers: int = LAYERS, dtype: torch.dtype = torch.float32) -> nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(TINY_MUSE_GLIMMER_FAMILY, overrides={"num_hidden_layers": layers}).to(dtype)


def adapted(model: nn.Module | None = None, **lora) -> nn.Module:
    model = model if model is not None else glimmer()
    config = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": ROW_TARGETS, **lora}
    torch.manual_seed(1)
    return get_peft_model(model, LoraConfig(**config))


def installed_pair(
    *,
    install_before_adapters: bool = True,
    layers: int = LAYERS,
    adapter_dtype: torch.dtype | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[nn.Module, nn.Module]:
    """``(reference, fused)``: the same adapted model twice, the block installed on the second before the adapters
    wrap it (as the SFT script installs it) or after; every lora_B drawn non-zero so the adapters change the output.
    ``dtype`` is the base model's (PEFT keeps the adapters in fp32 over bf16); ``adapter_dtype`` casts both models'
    adapters as Halo's trainer does before the first step (bf16 in a bf16 run)."""
    reference = adapted(glimmer(layers, dtype))
    model = glimmer(layers, dtype)
    if install_before_adapters:
        assert install_fused_lora_blocks(model, use_liger_kernel=False) is None
        fused = adapted(model)
    else:
        fused = adapted(model)
        assert install_fused_lora_blocks(fused, use_liger_kernel=False) is None
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if "lora_B" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
        fused_parameters = dict(fused.named_parameters())
        assert fused_parameters.keys() == dict(reference.named_parameters()).keys()
        for name, parameter in reference.named_parameters():
            fused_parameters[name].copy_(parameter)
            if adapter_dtype is not None and ("lora_A" in name or "lora_B" in name):
                parameter.data = parameter.data.to(adapter_dtype)
                fused_parameters[name].data = fused_parameters[name].data.to(adapter_dtype)
    return reference.train(), fused.train()


def batch(model: nn.Module, rows: int = 2, length: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(3)
    ids = torch.randint(1, model.config.get_text_config().vocab_size, (rows, length), generator=generator)
    return ids, ids.clone()


def loss_and_grads(
    model: nn.Module, ids: torch.Tensor, labels: torch.Tensor, autocast: torch.dtype | None = None
) -> tuple[torch.Tensor, dict]:
    """One training forward and backward from the same RNG state, so both models draw the same dropout masks; with
    ``autocast`` the forward runs under it, as the trainer runs a bf16 run's."""
    model.zero_grad(set_to_none=True)
    torch.manual_seed(4)
    with torch.autocast("cpu", dtype=autocast or torch.bfloat16, enabled=autocast is not None):
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def pair_findings(
    reference: nn.Module, fused: nn.Module, *, rtol: float, atol: float, autocast: torch.dtype | None = None
) -> list[str]:
    """What differs between the two models' loss and gradients beyond the tolerance (0, 0: bit for bit)."""
    ids, labels = batch(reference)
    expected_loss, expected = loss_and_grads(reference, ids, labels, autocast)
    loss, grads = loss_and_grads(fused, ids, labels, autocast)
    findings = []
    if grads.keys() != expected.keys():
        findings.append(f"gradient names differ: {sorted(grads.keys() ^ expected.keys())[:4]}")

    def differs(a: torch.Tensor, b: torch.Tensor) -> bool:
        return not torch.equal(a, b) if rtol == atol == 0 else not torch.allclose(a, b, rtol=rtol, atol=atol)

    if differs(loss, expected_loss):
        findings.append(f"loss {loss.item()!r} vs {expected_loss.item()!r}")
    for name in sorted(grads.keys() & expected.keys()):
        if differs(grads[name], expected[name]):
            error = (grads[name] - expected[name]).abs().max().item()
            findings.append(f"{name}: max abs difference {error:.3g}")
    return findings
