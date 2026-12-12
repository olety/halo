#!/usr/bin/env python
"""The fused causal-LM loss is handed only the rows a shifted label supervises, gets back predicted tokens at full
length, and hands every row over when every row or none is supervised or the switch is off; the installer points an
upstream fused forward's ``LigerForCausalLMLoss`` at it; GptOss takes the fused loss by default."""

from __future__ import annotations

import sys
import types

import pytest
import torch
from liger_kernel.transformers.functional import CrossEntropyOutput

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS

IGNORE = -100


class RecordingLoss:
    """Stands in for Liger's Triton loss: records the rows and targets it is handed, predicts the target."""

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        hidden_states,
        lm_head_weight,
        labels,
        hidden_size,
        num_items_in_batch=None,
        ignore_index=IGNORE,
        shift_labels=None,
        **kwargs,
    ):
        rows = hidden_states.reshape(-1, hidden_size)
        self.calls.append({"rows": rows, "targets": shift_labels, "labels": labels, "kwargs": kwargs})
        kept = shift_labels != ignore_index
        loss = rows[kept].float().sum()
        predicted = torch.where(kept, shift_labels, torch.full_like(shift_labels, -1))
        return CrossEntropyOutput(loss=loss, token_accuracy=kept.float().mean(), predicted_tokens=predicted)


@pytest.fixture
def recording(monkeypatch):
    fake = RecordingLoss()
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", fake)
    monkeypatch.delenv(cross_entropy.SUPERVISED_ROWS_ENV, raising=False)
    return fake


def _batch(prompt: int, seq: int = 8, batch: int = 2, hidden: int = 4):
    hidden_states = torch.arange(batch * seq * hidden, dtype=torch.float32).reshape(batch, seq, hidden)
    labels = torch.arange(batch * seq).reshape(batch, seq) + 10
    labels[:, :prompt] = IGNORE
    return hidden_states, labels


def test_only_supervised_rows_reach_the_kernel(recording):
    hidden_states, labels = _batch(prompt=3)
    result = cross_entropy.supervised_rows_causal_lm_loss(
        hidden_states=hidden_states,
        lm_head_weight=torch.zeros(1),
        labels=labels,
        hidden_size=4,
        return_predicted_tokens=True,
    )
    shifted = torch.nn.functional.pad(labels, (0, 1), value=IGNORE)[..., 1:].reshape(-1)
    kept = (shifted != IGNORE).nonzero().squeeze(1)
    (call,) = recording.calls
    assert call["labels"] is None
    assert torch.equal(call["targets"], shifted[kept])
    assert torch.equal(call["rows"], hidden_states.reshape(-1, 4)[kept])
    # One chunk of at least HEAD_CHUNK_ELEMENTS logits over the 10 supervised rows of width 4.
    assert call["kwargs"] == {"return_predicted_tokens": True, "chunk_mem_const": -(-(1 << 30) // (10 * 4))}
    # Every scored row was handed over, so the loss is the one over all rows with the ignored ones masked.
    assert result.loss == hidden_states.reshape(-1, 4)[kept].sum()
    assert result.predicted_tokens.shape == shifted.shape
    assert torch.equal(result.predicted_tokens, torch.where(shifted != IGNORE, shifted, torch.full_like(shifted, -1)))


def test_shift_labels_given_are_used_as_they_are(recording):
    hidden_states, labels = _batch(prompt=2)
    shift = labels.clone()
    cross_entropy.supervised_rows_causal_lm_loss(
        hidden_states=hidden_states,
        lm_head_weight=torch.zeros(1),
        labels=None,
        hidden_size=4,
        shift_labels=shift,
    )
    (call,) = recording.calls
    assert torch.equal(call["targets"], shift.reshape(-1)[shift.reshape(-1) != IGNORE])


@pytest.mark.parametrize("prompt", [0, 8], ids=["every-row-but-the-last", "none"])
def test_all_or_no_rows_hand_over_every_row(recording, prompt):
    hidden_states, labels = _batch(prompt=prompt)
    if prompt == 0:
        labels[:, -1] = 5  # the shift still ignores each row's last position; supervise it through shift_labels
        shift = labels.clone()
    else:
        shift = None
    cross_entropy.supervised_rows_causal_lm_loss(
        hidden_states=hidden_states,
        lm_head_weight=torch.zeros(1),
        labels=labels,
        hidden_size=4,
        shift_labels=shift,
    )
    (call,) = recording.calls
    assert call["rows"].shape[0] == hidden_states.shape[0] * hidden_states.shape[1]


def test_the_switch_hands_every_row(monkeypatch, recording):
    monkeypatch.setenv(cross_entropy.SUPERVISED_ROWS_ENV, "0")
    assert cross_entropy.causal_lm_loss() is recording
    monkeypatch.setenv(cross_entropy.SUPERVISED_ROWS_ENV, "1")
    assert cross_entropy.causal_lm_loss() is cross_entropy.supervised_rows_causal_lm_loss


def test_install_points_an_upstream_forward_at_the_switch(monkeypatch):
    module = types.ModuleType("liger_kernel.transformers.model.halo_test_family")
    module.LigerForCausalLMLoss = cross_entropy.LigerForCausalLMLoss
    other = types.ModuleType("liger_kernel.transformers.model.halo_test_other")
    other.LigerForCausalLMLoss = object()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, other.__name__, other)
    cross_entropy.install_supervised_rows_loss()
    cross_entropy.install_supervised_rows_loss()
    assert module.LigerForCausalLMLoss is cross_entropy._upstream_supervised_rows_loss
    assert other.LigerForCausalLMLoss is not cross_entropy._upstream_supervised_rows_loss


def test_gpt_oss_takes_the_fused_loss_by_default():
    (spec,) = [s for s in LIGER_FAMILY_SPECS if "gpt_oss" in s.model_types]
    assert spec.flce_default is True


def test_a_callers_larger_chunk_constant_is_kept(recording):
    hidden_states, labels = _batch(prompt=3)
    cross_entropy.supervised_rows_causal_lm_loss(
        hidden_states=hidden_states,
        lm_head_weight=torch.zeros(1),
        labels=labels,
        hidden_size=4,
        chunk_mem_const=1 << 40,
    )
    (call,) = recording.calls
    assert call["kwargs"]["chunk_mem_const"] == 1 << 40


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
