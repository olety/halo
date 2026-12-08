#!/usr/bin/env python
"""Chunked softcapped CE head path for Inkling 2 / Inkling-2-Mini: off by default, opt-in via
``HALO_CHUNKED_SOFTCAPPED_CE=1``, aligned geometry math, fallback guards, and fused dispatch contract."""

from __future__ import annotations

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model

from halo.kernels.chunked_softcapped_ce import (
    _CE_BLOCK_SIZE,
    _GEMM_ALIGNMENT,
    _resolve_chunk_rows,
    _split_vocab_geometry,
)
from halo.models.families import inkling2 as inkling2_family
from halo.models.gradient_checkpointing import patch_layer_forward
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, tiny_inkling2_loop_config

_HEAD_CLASSES = (
    inkling2_modeling.Inkling2ForCausalLM,
    inkling2_modeling.Inkling2ForConditionalGeneration,
    loop_modeling.Inkling2LoopForCausalLM,
    loop_modeling.Inkling2LoopForConditionalGeneration,
)


@pytest.fixture
def restore_head_forwards():
    originals = {cls: cls.forward for cls in _HEAD_CLASSES}
    try:
        yield originals
    finally:
        for cls, forward in originals.items():
            patch_layer_forward(cls, forward)


def test_switch_defaults_off_and_leaves_heads_untouched(monkeypatch, restore_head_forwards):
    monkeypatch.delenv("HALO_CHUNKED_SOFTCAPPED_CE", raising=False)
    assert not inkling2_family.chunked_softcapped_ce_enabled()
    inkling2_family.apply_inkling2_patches()
    for cls, original in restore_head_forwards.items():
        assert cls.forward is original
        assert not getattr(cls.forward, inkling2_family._CHUNKED_HEAD_MARKER, False)


def test_split_vocab_geometry_aligns_unaligned_widths():
    assert _split_vocab_geometry(200058) == (200000, 58, 200064)
    assert _split_vocab_geometry(200064) == (200064, 0, 200064)
    assert _split_vocab_geometry(500) == (448, 52, 512)
    assert _split_vocab_geometry(512) == (512, 0, 512)
    assert _split_vocab_geometry(50) == (0, 50, 64)
    for width in (50, 500, 200058, 200064):
        v_main, v_tail, v_aligned = _split_vocab_geometry(width)
        assert v_main + v_tail == width
        assert v_main % _GEMM_ALIGNMENT == 0 or v_tail == 0
        assert v_aligned % 8 == 0
        assert v_aligned >= width
        # Padding columns must fall within the last CE tile.
        block_size = min(_CE_BLOCK_SIZE, 1 << (max(width, 64) - 1).bit_length())
        n_tiles = (width + block_size - 1) // block_size
        assert n_tiles * block_size >= v_aligned


def test_resolve_chunk_rows_balances_and_avoids_tiny_floor():
    # Small/medium SFT shapes at V=200064 bf16 fit in a single chunk.
    assert _resolve_chunk_rows(614, 200064, 2) == 614
    assert _resolve_chunk_rows(2457, 200064, 2) == 2457
    # Large shapes split evenly into balanced chunks bounded by ~1 GiB.
    chunk_10k = _resolve_chunk_rows(9830, 200064, 2)
    assert 2000 <= chunk_10k <= 2684
    chunk_20k = _resolve_chunk_rows(19660, 200064, 2)
    assert 2000 <= chunk_20k <= 2684


def test_patch_applies_idempotently_to_all_four_head_classes(monkeypatch, restore_head_forwards):
    monkeypatch.setenv("HALO_CHUNKED_SOFTCAPPED_CE", "1")
    assert inkling2_family.chunked_softcapped_ce_enabled()
    inkling2_family.apply_inkling2_patches()
    patched = {cls: cls.forward for cls in _HEAD_CLASSES}
    for cls in _HEAD_CLASSES:
        assert getattr(cls.forward, inkling2_family._CHUNKED_HEAD_MARKER, False)
        assert cls.forward is not restore_head_forwards[cls]
    # Second call is a no-op rather than double-wrapping.
    inkling2_family.apply_inkling2_patches()
    for cls in _HEAD_CLASSES:
        assert cls.forward is patched[cls]


def test_guards_keep_non_training_and_incompatible_calls_on_upstream(monkeypatch, restore_head_forwards):
    monkeypatch.setenv("HALO_CHUNKED_SOFTCAPPED_CE", "1")
    inkling2_family.apply_inkling2_patches()

    cfg = tiny_inkling2_loop_config()
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    model = loop_modeling.Inkling2LoopForConditionalGeneration(cfg).train()
    labels = torch.randint(0, TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"], (1, 8))

    # CPU weight is never fused.
    assert not inkling2_family._can_use_chunked_head(model, labels, 0, {})

    # Pretend the head is fusable to exercise every other guard independently.
    monkeypatch.setattr(inkling2_family, "_is_fusable_head", lambda _m: True)
    assert inkling2_family._can_use_chunked_head(model, labels, 0, {})
    assert not inkling2_family._can_use_chunked_head(model, None, 0, {})
    assert not inkling2_family._can_use_chunked_head(model, labels, 1, {})
    assert not inkling2_family._can_use_chunked_head(model, labels, 0, {"skip_logits": False})
    assert not inkling2_family._can_use_chunked_head(model, labels, 0, {"return_dict": False})
    assert not inkling2_family._can_use_chunked_head(model, labels, 0, {"label_smoothing": 0.1})

    model.eval()
    assert not inkling2_family._can_use_chunked_head(model, labels, 0, {})
    assert inkling2_family._can_use_chunked_head(model, labels, 0, {"skip_logits": True})

    # PEFT adapter wrapping lm_head must fail _is_fusable_head.
    monkeypatch.undo()
    peft_model = get_peft_model(model.train(), LoraConfig(r=4, lora_alpha=8, target_modules=["lm_head"]))
    assert not inkling2_family._is_fusable_head(peft_model.base_model.model)


def test_fused_forward_returns_loss_and_accuracy_without_logits_and_handles_empty_batch(
    monkeypatch, restore_head_forwards
):
    monkeypatch.setenv("HALO_CHUNKED_SOFTCAPPED_CE", "1")
    inkling2_family.apply_inkling2_patches()

    cfg = tiny_inkling2_loop_config()
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    model = loop_modeling.Inkling2LoopForConditionalGeneration(cfg).train()

    input_ids = torch.randint(0, TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"], (1, 10))
    labels = input_ids.clone()
    labels[:, :4] = -100

    # Mock the CUDA check and kernel call to verify exact wiring on CPU.
    calls = []
    expected_loss = torch.tensor(3.14, requires_grad=True)
    expected_acc = torch.tensor(0.5)

    def fake_kernel(hidden, weight, **kwargs):
        calls.append((hidden.shape, weight.shape, kwargs))
        return expected_loss, expected_acc

    monkeypatch.setattr(inkling2_family, "_is_fusable_head", lambda _m: True)
    monkeypatch.setattr(inkling2_family, "chunked_softcapped_cross_entropy", fake_kernel)

    # Bypass the hidden_states.is_cuda check inside _score_fused_head by wrapping _score_fused_head's tensor check.
    orig_score = inkling2_family._score_fused_head

    def cpu_score(m, outputs, output_cls, **kw):
        hidden = outputs.last_hidden_state
        scored = inkling2_family.chunked_softcapped_cross_entropy(
            hidden,
            m.lm_head.weight,
            labels=kw["labels"],
            shift_labels=kw["shift_labels"],
            bias=m.lm_head.bias,
            softcap=m.logit_softcap.softcap,
            ignore_index=kw["ignore_index"],
            num_items_in_batch=kw["num_items_in_batch"],
            compute_accuracy=True,
        )
        if scored is None:
            return inkling2_family._eager_tail_output(m, outputs, output_cls, **kw)
        loss, acc = scored
        extra = (
            {"image_outputs": outputs.image_outputs, "video_outputs": outputs.video_outputs}
            if kw["is_conditional"]
            else {}
        )
        return output_cls(
            loss=loss,
            logits=None,
            token_accuracy=acc,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            **extra,
        )

    assert orig_score is not None
    monkeypatch.setattr(inkling2_family, "_score_fused_head", cpu_score)

    out = model(input_ids=input_ids, labels=labels, use_cache=False)
    assert out.logits is None
    assert out.loss is expected_loss
    assert out.token_accuracy is expected_acc
    assert len(calls) == 1
    assert calls[0][0] == (1, 10, TINY_INKLING2_LOOP_TEXT["hidden_size"])
    assert calls[0][1] == (TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"], TINY_INKLING2_LOOP_TEXT["hidden_size"])
    assert calls[0][2]["softcap"] == model.logit_softcap.softcap

    # When kernel returns None (0 supervised tokens), backbone must run only once and eager tail handles it.
    backbone_calls = 0
    orig_backbone = model.model.forward

    def counting_backbone(*args, **kwargs):
        nonlocal backbone_calls
        backbone_calls += 1
        return orig_backbone(*args, **kwargs)

    model.model.forward = counting_backbone
    monkeypatch.setattr(inkling2_family, "chunked_softcapped_cross_entropy", lambda *a, **k: None)
    empty_labels = torch.full_like(labels, -100)
    out_empty = model(input_ids=input_ids, labels=empty_labels, use_cache=False)
    assert backbone_calls == 1
    assert out_empty.logits is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
