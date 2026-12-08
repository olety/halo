"""CPU unit tests for the Qwen3 LoRA I-196 stack composition: switch-off invariance to 025fea67, co-installation of
I-185 host collapse with I-160 v2 and I-012 fused chunked head loss, token-threshold delegation to v2, and zero
strong-reference retention when v2 releases BF16 base weights into cached FP8 storage."""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models import chunked_head_loss as chl
from halo.models import qwen3_fused_lora_block as block
from halo.models import qwen3_fused_lora_v2 as v2
from halo.models import qwen3_host_collapse as hc
from halo.models import streamed_lora_linear as sll

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _tiny_qwen3_lora(*, dtype: torch.dtype = torch.bfloat16):
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=True,
        use_cache=False,
        attn_implementation="eager",
    )
    base = Qwen3ForCausalLM(cfg).to(dtype).train()
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS, init_lora_weights=False)
    torch.manual_seed(1)
    model = get_peft_model(base, lora_cfg).train()
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype)
    return base, model


def test_all_stack_switches_default_off(monkeypatch):
    for key in (
        hc.HOST_COLLAPSE_SWITCH,
        v2.V2_SWITCH,
        block.SWITCH,
        chl.PLANNED_MICRO_BATCH_ENV,
        chl.FUSED_CHUNKED_HEAD_LOSS_ENV,
        sll.FP8_SWITCH,
    ):
        monkeypatch.delenv(key, raising=False)
    assert not hc.host_collapse_enabled()
    assert not v2.v2_enabled()
    assert not block.qwen3_fused_lora_enabled()
    base, _ = _tiny_qwen3_lora(dtype=torch.float32)
    assert chl.install_chunked_head_loss(base, max_micro_batch_rows=100_000)
    assert chl.find_planned_micro_batch_model(base) is None


def test_stack_coinstall_caps_graph_tokens_and_delegates_to_v2_without_leaking_bf16(monkeypatch):
    monkeypatch.setenv(hc.HOST_COLLAPSE_SWITCH, "1")
    monkeypatch.setenv(v2.V2_SWITCH, "1")
    monkeypatch.setenv(chl.FUSED_CHUNKED_HEAD_LOSS_ENV, "1")
    monkeypatch.setenv(sll.FP8_SWITCH, "1")
    monkeypatch.setenv(sll.MIN_TOKENS_SWITCH, "32")
    monkeypatch.setenv("HALO_QWEN3_LORA_FP8_ATTENTION_TOKENS", "32")
    monkeypatch.setattr(v2, "V2_FP8_MIN_TOKENS_DEFAULT", 32)

    base, model = _tiny_qwen3_lora(dtype=torch.bfloat16)
    assert chl.install_chunked_head_loss(base, max_micro_batch_rows=1)
    assert chl.find_planned_micro_batch_model(model) is base
    assert block.install_qwen3_fused_lora_blocks(base) is None
    runner, refusal = hc.install_qwen3_host_collapse(model)
    assert refusal is None and runner is not None
    assert runner.graph_max_tokens == 31

    # Step at >= 32 tokens delegates to v2, packs weights, and releases BF16 base weights to CachedFP8Weight.
    ids = torch.randint(1, 256, (2, 16), generator=torch.Generator().manual_seed(7))
    labels = ids.clone()
    labels[:, :4] = LABEL_IGNORE_INDEX
    out = model(input_ids=ids, labels=labels, use_cache=False)
    out.loss.backward()
    assert torch.isfinite(out.loss)

    for plan in runner.plans:
        state = getattr(plan.layer, v2._V2_STATE, None)
        assert state is not None and state.released_attn_bf16 and state.released_mlp_bf16
        # _LoraSpec reads live base_layer.weight dynamically rather than pinning released BF16 tensors.
        assert plan.q.base_w.numel() == 0
        assert plan.gate.base_w.numel() == 0
    assert not runner._layers_ready_for_graph()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
