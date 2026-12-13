#!/usr/bin/env python
"""CPU contract tests for Qwen3 adaptive causal attention: default-off switch, architecture candidate tables,
collator all-attended hints, mask-skip safety, RoPE cache, and fallback parity."""

from unittest.mock import patch

import pytest
import torch
from transformers import Gemma2Config, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3

from halo.data.collators.factory import select_data_collator
from halo.kernels.qk_norm_rope import supports_fused_qk_norm_rope
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.adaptive_causal import (
    ADAPTIVE_CAUSAL_ATTENTION_ENV,
    HALO_ALL_ATTENDED_KEY,
    adaptive_causal_attention_enabled,
    apply_qwen3_adaptive_causal_attention,
    candidate_backends_for,
    reset_adaptive_causal_caches,
)
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.packed_flash_varlen import EOS_ID, padding_tokenizer

RESPONSE_TEMPLATE = [30]
COMPLETION_ROW = {"input_ids": [5, 6, RESPONSE_TEMPLATE[0], 8, 9, 10, EOS_ID]}
SHORT_COMPLETION_ROW = {"input_ids": [5, RESPONSE_TEMPLATE[0], 8, EOS_ID]}


def _qwen3_config(attn_implementation: str = "sdpa", **overrides) -> Qwen3Config:
    cfg = Qwen3Config(**{**TINY_QWEN3_CONFIG, **overrides})
    cfg._attn_implementation = attn_implementation
    return cfg


def test_switch_defaults_off_and_does_not_patch_without_env(monkeypatch):
    monkeypatch.delenv(ADAPTIVE_CAUSAL_ATTENTION_ENV, raising=False)
    assert not adaptive_causal_attention_enabled()

    orig_model_fwd = modeling_qwen3.Qwen3Model.forward
    orig_attn_fwd = modeling_qwen3.Qwen3Attention.forward
    orig_rope_fwd = modeling_qwen3.Qwen3RotaryEmbedding.forward

    # Only assert non-installation if not already patched by an earlier test in the process.
    if not getattr(orig_attn_fwd, "_halo_adaptive_causal", False):
        apply_family_patches(_qwen3_config("sdpa"), "sdpa")
        assert modeling_qwen3.Qwen3Model.forward is orig_model_fwd
        assert modeling_qwen3.Qwen3Attention.forward is orig_attn_fwd
        assert modeling_qwen3.Qwen3RotaryEmbedding.forward is orig_rope_fwd


def test_candidate_backends_by_architecture_length_and_determinism():
    # Blackwell SM100+: direct cuDNN through 4k (no FA4 JIT), autotune cuDNN vs FA4 at >=8k on 1 GPU.
    assert candidate_backends_for(major=10, seq_len=1024, deterministic=False, world_size=1) == ("aten_cudnn",)
    assert candidate_backends_for(major=10, seq_len=4096, deterministic=False, world_size=1) == ("aten_cudnn",)
    assert candidate_backends_for(major=10, seq_len=8192, deterministic=False, world_size=1) == (
        "aten_cudnn",
        "fa4_dense",
    )
    assert candidate_backends_for(major=10, seq_len=32768, deterministic=False, world_size=8) == (
        "fa4_dense",
        "aten_cudnn",
    )
    assert "aten_cudnn" not in candidate_backends_for(major=10, seq_len=4096, deterministic=True, world_size=1)

    # Hopper SM90: probes direct unmasked cuDNN + FA3 knobs + aten_flash on 1 GPU; deterministic drops non-det ops.
    hopper_1g = candidate_backends_for(major=9, seq_len=8192, deterministic=False, world_size=1)
    assert hopper_1g[0] == "aten_cudnn"
    assert {"fa3_nopack_s1", "fa3_pack_s1", "fa3_nopack_auto", "fa3_pack_auto"} <= set(hopper_1g)
    hopper_det = candidate_backends_for(major=9, seq_len=8192, deterministic=True, world_size=1)
    assert "aten_cudnn" not in hopper_det and "aten_flash" not in hopper_det

    # Ampere/Ada SM80/SM89: probes FA3 + aten_flash + aten_cudnn + fa2_dense.
    ada_1g = candidate_backends_for(major=8, seq_len=4096, deterministic=False, world_size=1)
    assert "fa3_nopack_s1" in ada_1g and "aten_flash" in ada_1g
    assert candidate_backends_for(major=7, seq_len=1024, deterministic=False, world_size=1) == ()


def test_collator_emits_all_attended_hint_only_when_enabled_qwen3_and_unpadded(monkeypatch):
    tokenizer = padding_tokenizer()
    qwen_sdpa = _qwen3_config("sdpa")
    qwen_fa3 = _qwen3_config("flash_attention_3")
    gemma = Gemma2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
    )
    gemma._attn_implementation = "sdpa"

    # Switch OFF: never emits hint.
    monkeypatch.delenv(ADAPTIVE_CAUSAL_ATTENTION_ENV, raising=False)
    collator_off = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        assistant_message_template=RESPONSE_TEMPLATE,
        model_config=qwen_sdpa,
        emit_varlen_one_document=True,
    )
    batch_off = collator_off([dict(COMPLETION_ROW), dict(COMPLETION_ROW)])
    assert HALO_ALL_ATTENDED_KEY not in batch_off

    # Switch ON: emits non-tensor bool hint on equal-length Qwen3 batches (B=1 and B=2, sdpa and fa3),
    # leaves every tensor identical to switch OFF, and omits hint on padded or non-Qwen3 batches.
    monkeypatch.setenv(ADAPTIVE_CAUSAL_ATTENTION_ENV, "1")
    for cfg in (qwen_sdpa, qwen_fa3):
        collator_on = select_data_collator(
            tokenizer,
            train_on_completions_only=True,
            assistant_message_template=RESPONSE_TEMPLATE,
            model_config=cfg,
            emit_varlen_one_document=True,
        )
        batch_b2 = collator_on([dict(COMPLETION_ROW), dict(COMPLETION_ROW)])
        assert batch_b2.get(HALO_ALL_ATTENDED_KEY) is True
        for key in ("input_ids", "attention_mask", "labels"):
            assert torch.equal(batch_b2[key], batch_off[key])

        batch_b1 = collator_on([dict(COMPLETION_ROW)])
        assert batch_b1.get(HALO_ALL_ATTENDED_KEY) is True

        batch_padded = collator_on([dict(COMPLETION_ROW), dict(SHORT_COMPLETION_ROW)])
        assert HALO_ALL_ATTENDED_KEY not in batch_padded

    collator_gemma = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        assistant_message_template=RESPONSE_TEMPLATE,
        model_config=gemma,
        emit_varlen_one_document=True,
    )
    assert HALO_ALL_ATTENDED_KEY not in collator_gemma([dict(COMPLETION_ROW), dict(COMPLETION_ROW)])


def test_qwen3_cpu_mask_skip_rope_cache_and_fallback_parity(monkeypatch):
    torch.manual_seed(42)
    cfg = _qwen3_config("sdpa")
    model = Qwen3ForCausalLM(cfg).eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    full_mask = torch.ones_like(input_ids)
    padded_mask = full_mask.clone()
    padded_mask[1, 10:] = 0
    packed_ids = torch.randint(0, cfg.vocab_size, (1, 16))
    packed_pos = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]])

    # Reference outputs with switch OFF.
    monkeypatch.delenv(ADAPTIVE_CAUSAL_ATTENTION_ENV, raising=False)
    with torch.no_grad():
        ref_full = model(input_ids=input_ids, attention_mask=full_mask).logits
        ref_padded = model(input_ids=input_ids, attention_mask=padded_mask).logits
        ref_packed = model(input_ids=packed_ids, position_ids=packed_pos).logits

    # Install patch idempotently and verify switch ON.
    monkeypatch.setenv(ADAPTIVE_CAUSAL_ATTENTION_ENV, "1")
    apply_qwen3_adaptive_causal_attention()
    apply_qwen3_adaptive_causal_attention()
    reset_adaptive_causal_caches()

    # Unpadded with halo_all_attended=True skips create_causal_mask completely and caches RoPE cos/sin.
    with (
        patch.object(modeling_qwen3, "create_causal_mask", side_effect=AssertionError("must skip mask")),
        torch.no_grad(),
    ):
        out_full_1 = model(input_ids=input_ids, attention_mask=full_mask, **{HALO_ALL_ATTENDED_KEY: True}).logits
        out_full_2 = model(input_ids=input_ids, attention_mask=full_mask, **{HALO_ALL_ATTENDED_KEY: True}).logits
    assert torch.equal(out_full_1, ref_full)
    assert torch.equal(out_full_2, ref_full)
    assert getattr(model.model.rotary_emb, "_halo_rope_cache", None)

    # Padded and packed batches MUST NOT skip create_causal_mask and must match reference bit-for-bit.
    with torch.no_grad():
        out_padded = model(input_ids=input_ids, attention_mask=padded_mask).logits
        out_packed = model(input_ids=packed_ids, position_ids=packed_pos).logits
    assert torch.equal(out_padded, ref_padded)
    assert torch.equal(out_packed, ref_packed)

    # Eager attention MUST NOT skip create_causal_mask even when halo_all_attended=True.
    cfg_eager = _qwen3_config("eager")
    model_eager = Qwen3ForCausalLM(cfg_eager).eval()
    monkeypatch.delenv(ADAPTIVE_CAUSAL_ATTENTION_ENV, raising=False)
    with torch.no_grad():
        ref_eager = model_eager(input_ids=input_ids, attention_mask=full_mask).logits
    monkeypatch.setenv(ADAPTIVE_CAUSAL_ATTENTION_ENV, "1")
    with torch.no_grad():
        out_eager = model_eager(input_ids=input_ids, attention_mask=full_mask, **{HALO_ALL_ATTENDED_KEY: True}).logits
    assert torch.equal(out_eager, ref_eager)


def test_supports_fused_qk_norm_rope_rejects_cpu_and_bad_shapes():
    q = torch.randn(1, 8, 4, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 2, 64, dtype=torch.bfloat16)
    w = torch.ones(64, dtype=torch.bfloat16)
    cos = torch.ones(1, 8, 64, dtype=torch.bfloat16)
    assert not supports_fused_qk_norm_rope(q, k, w, w, cos, cos)
    assert not supports_fused_qk_norm_rope(q, k, None, w, cos, cos)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
