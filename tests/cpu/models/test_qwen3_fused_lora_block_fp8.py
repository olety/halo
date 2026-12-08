"""The Qwen3 fused LoRA block's frozen bases under HALO_LORA_BASE_FP8 (on by default). On a forward under the stream
floor HALO_LORA_UP_STREAM_MIN_TOKENS no base is quantized and the loss and LoRA gradients equal the switch-off run's
bit for bit. From the floor every adapted base runs its forward and input gradient through the block-scaled FP8
linear (on CPU dequantized in fp32): each holds its FP8 copy, and the loss stays within 2 % and each LoRA gradient
within cosine 0.99 of the bf16 bases' run (HALO_QWEN3_LORA_FP8_ATTENTION_TOKENS=0); under its default the attention's
bases stay bf16 on a short forward and only the MLP's are quantized. HALO_LORA_BASE_FP8=0 quantizes no base at any
size."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.kernels.frozen_fp8_linear import FrozenFP8Weight
from halo.models import qwen3_fused_lora_block as block

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
LAYERS, ROWS, LENGTH = 2, 2, 32


def _step(monkeypatch, *, fp8: str, floor: str | None, attention_floor: str | None = "0"):
    monkeypatch.setenv("HALO_LORA_BASE_FP8", fp8)
    if attention_floor is None:
        monkeypatch.delenv("HALO_QWEN3_LORA_FP8_ATTENTION_TOKENS", raising=False)
    else:
        monkeypatch.setenv("HALO_QWEN3_LORA_FP8_ATTENTION_TOKENS", attention_floor)
    if floor is None:
        monkeypatch.delenv("HALO_LORA_UP_STREAM_MIN_TOKENS", raising=False)
    else:
        monkeypatch.setenv("HALO_LORA_UP_STREAM_MIN_TOKENS", floor)
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hidden_act="silu",
        tie_word_embeddings=True,
        use_cache=False,
        attn_implementation="eager",
    )
    base = Qwen3ForCausalLM(config).float().train()
    assert block.install_qwen3_fused_lora_blocks(base) is None
    torch.manual_seed(1)
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=TARGETS, init_lora_weights=False)
    model = get_peft_model(base, lora).train()
    ids = torch.randint(1, 256, (ROWS, LENGTH), generator=torch.Generator().manual_seed(2))
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    kept = [
        (name.rsplit(".", 1)[-1], getattr(module.get_base_layer(), block._FP8_BASE, None))
        for name, module in model.named_modules()
        if name.endswith(tuple(TARGETS)) and hasattr(module, "get_base_layer")
    ]
    return loss.detach(), grads, kept


def test_under_the_floor_no_base_is_quantized_and_the_step_is_unchanged(monkeypatch):
    loss, grads, kept = _step(monkeypatch, fp8="1", floor=None)
    off_loss, off_grads, _ = _step(monkeypatch, fp8="0", floor=None)
    assert [k for _, k in kept] == [None] * (LAYERS * len(TARGETS))
    assert torch.equal(loss, off_loss)
    assert grads.keys() == off_grads.keys()
    for name in grads:
        assert torch.equal(grads[name], off_grads[name]), name


@pytest.mark.parametrize("fp8, quantized", [("1", True), ("0", False)])
def test_from_the_floor_every_base_runs_in_fp8_near_the_bf16_step(monkeypatch, fp8, quantized):
    loss, grads, kept = _step(monkeypatch, fp8=fp8, floor="0")
    assert len(kept) == LAYERS * len(TARGETS)
    if not quantized:
        assert [k for _, k in kept] == [None] * len(kept)
        return
    assert all(isinstance(k, FrozenFP8Weight) for _, k in kept), kept
    ref_loss, ref_grads, _ = _step(monkeypatch, fp8="0", floor="0")
    assert torch.isfinite(loss) and abs(loss - ref_loss) <= 0.02 * abs(ref_loss)
    for name, grad in grads.items():
        cosine = torch.nn.functional.cosine_similarity(grad.flatten(), ref_grads[name].flatten(), dim=0)
        assert cosine > 0.99, (name, float(cosine))


def test_the_attention_bases_wait_for_their_own_floor(monkeypatch):
    _, _, kept = _step(monkeypatch, fp8="1", floor="0", attention_floor=None)
    assert len(kept) == LAYERS * len(TARGETS)
    for name, k in kept:
        assert (k is None) if name in ATTENTION else isinstance(k, FrozenFP8Weight), (name, k)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
