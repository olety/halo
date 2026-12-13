#!/usr/bin/env python
"""Contract and numerical-parity tests for opt-in exact chunked head loss (HALO_EXACT_CHUNKED_HEAD_LOSS)."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.exact_chunked_ce import (
    add_sorted_embedding_grad_inplace,
    exact_chunked_linear_ce,
    resolve_chunk_rows,
    tied_embedding_lookup,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import apply_run_model_policies
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.exact_chunked_head_loss import (
    EXACT_CHUNKED_HEAD_LOSS_ENV,
    install_exact_chunked_head_loss,
    is_exact_chunked_head_loss_enabled,
)


def _tiny_dense(
    config_cls=Qwen3Config, model_cls=Qwen3ForCausalLM, *, tie_word_embeddings: bool = True, seed: int = 7
):
    cfg = config_cls(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        tie_word_embeddings=tie_word_embeddings,
        use_cache=False,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(seed)
    return model_cls(cfg).to(dtype=torch.float32)


def test_switch_defaults_off_and_leaves_model_untouched(monkeypatch):
    monkeypatch.delenv(EXACT_CHUNKED_HEAD_LOSS_ENV, raising=False)
    assert is_exact_chunked_head_loss_enabled() is False

    model = _tiny_dense()
    before_forward = model.forward
    apply_run_model_policies(
        model,
        model.config,
        sinks_policy=SinksPolicy.NEUTRALIZED,
        attn_implementation="eager",
        sinks_pretrained=False,
    )
    assert model.forward == before_forward

    monkeypatch.setenv(EXACT_CHUNKED_HEAD_LOSS_ENV, "1")
    assert is_exact_chunked_head_loss_enabled() is True
    apply_run_model_policies(
        model,
        model.config,
        sinks_policy=SinksPolicy.NEUTRALIZED,
        attn_implementation="eager",
        sinks_pretrained=False,
    )
    assert model.forward != before_forward
    # Idempotent second install does not double-wrap.
    installed_forward = model.forward
    assert install_exact_chunked_head_loss(model) is True
    assert model.forward is installed_forward


def test_resolve_chunk_rows_single_and_balanced_multi_chunk():
    assert resolve_chunk_rows(0, 151936) == 0
    # 4915 rows at V=151,936 bf16 = 1.42 GiB <= 1.5 GiB -> single chunk (direct bf16 dW).
    assert resolve_chunk_rows(4915, 151936, element_size=2) == 4915
    assert resolve_chunk_rows(614, 151936, element_size=2) == 614
    # 19,660 rows (32k @ 60% sup) splits into balanced 128-aligned chunks under budget.
    chunk = resolve_chunk_rows(19660, 151936, element_size=2)
    assert 0 < chunk <= 5120
    assert chunk % 128 == 0
    assert chunk * 151936 * 2 <= 1536 * 1024 * 1024


@pytest.mark.parametrize(
    ("hidden_scale", "logit_scale", "softcap", "vocab_cut", "use_bias"),
    [
        (None, None, None, None, False),
        (0.5, 1.25, 30.0, None, True),
        (None, None, 20.0, 96, False),
    ],
)
def test_exact_chunked_linear_ce_matches_reference_forward_and_gradients(
    hidden_scale, logit_scale, softcap, vocab_cut, use_bias
):
    torch.manual_seed(11)
    bsz, seq, hidden, vocab = 2, 16, 24, 128
    h_ref = torch.randn((bsz, seq, hidden), requires_grad=True)
    w_ref = torch.randn((vocab, hidden), requires_grad=True)
    b_ref = torch.randn((vocab,), requires_grad=True) if use_bias else None

    h_test = h_ref.detach().clone().requires_grad_(True)
    w_test = w_ref.detach().clone().requires_grad_(True)
    b_test = b_ref.detach().clone().requires_grad_(True) if use_bias else None

    labels = torch.randint(0, vocab_cut or vocab, (bsz, seq))
    labels[:, :6] = LABEL_IGNORE_INDEX
    num_items = torch.tensor(float((labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item()) + 7.0)

    # Reference path.
    h_in = h_ref if hidden_scale is None else h_ref * hidden_scale
    logits = F.linear(h_in, w_ref, b_ref)
    if vocab_cut is not None:
        logits = logits[..., :vocab_cut]
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    loss_ref = ForCausalLMLoss(logits=logits, labels=labels, vocab_size=logits.shape[-1], num_items_in_batch=num_items)
    (loss_ref * 0.25).backward()
    with torch.no_grad():
        sl = logits[:, :-1]
        sy = labels[:, 1:]
        mask = sy != LABEL_IGNORE_INDEX
        acc_ref = ((sl.argmax(dim=-1) == sy) & mask).sum().float() / mask.sum().float()

    # Exact chunked path.
    loss_test, acc_test = exact_chunked_linear_ce(
        h_test,
        w_test,
        labels,
        bias=b_test,
        num_items_in_batch=num_items,
        hidden_scale=hidden_scale,
        logit_scale=logit_scale,
        softcap=softcap,
        vocab_size=vocab_cut,
        return_token_accuracy=True,
    )
    (loss_test * 0.25).backward()

    assert torch.allclose(loss_test, loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(acc_test, acc_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(h_test.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_test.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    if use_bias:
        assert torch.allclose(b_test.grad, b_ref.grad, atol=1e-5, rtol=1e-5)


def test_exact_chunked_linear_ce_all_ignored_returns_zero_loss_and_zero_grads():
    h = torch.randn((2, 8, 16), requires_grad=True)
    w = torch.randn((32, 16), requires_grad=True)
    labels = torch.full((2, 8), LABEL_IGNORE_INDEX, dtype=torch.long)

    loss, acc = exact_chunked_linear_ce(h, w, labels)
    loss.backward()
    assert float(loss.item()) == 0.0
    assert float(acc.item()) == 0.0
    assert torch.all(h.grad == 0)
    assert torch.all(w.grad == 0)


def test_add_sorted_embedding_grad_inplace_matches_dense_backward_with_repeats_and_padding():
    torch.manual_seed(19)
    vocab, hidden = 64, 16
    base_dw = torch.randn((vocab, hidden))
    input_ids = torch.tensor([[3, 3, 5, 0, 3, 7, 5, 0]], dtype=torch.long)
    grad_out = torch.randn((1, 8, hidden))

    # Reference via PyTorch embedding_dense_backward.
    w_ref = torch.zeros((vocab, hidden), requires_grad=True)
    y_ref = F.embedding(input_ids, w_ref, padding_idx=0)
    y_ref.backward(grad_out)
    expected = base_dw + w_ref.grad

    actual = base_dw.clone()
    add_sorted_embedding_grad_inplace(actual, input_ids, grad_out, padding_idx=0)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
    # Padding row must stay untouched.
    assert torch.equal(actual[0], base_dw[0])


def test_tied_embedding_lookup_fuses_into_stashed_slot_and_falls_back_when_empty():
    torch.manual_seed(23)
    w = torch.randn((32, 16), requires_grad=True)
    ids = torch.tensor([[1, 2, 1, 5]], dtype=torch.long)
    grad_out = torch.randn((1, 4, 16))
    stashed = torch.randn((32, 16))
    slot: list[torch.Tensor | None] = [stashed.clone()]

    out = tied_embedding_lookup(ids, w, None, slot)
    out.backward(grad_out)
    assert slot[0] is None

    w_ref = w.detach().clone().requires_grad_(True)
    F.embedding(ids, w_ref).backward(grad_out)
    assert torch.allclose(w.grad, stashed + w_ref.grad, atol=1e-6, rtol=1e-6)

    # Empty slot falls back to standard embedding backward.
    w.grad = None
    empty_slot: list[torch.Tensor | None] = [None]
    tied_embedding_lookup(ids, w, None, empty_slot).backward(grad_out)
    assert torch.allclose(w.grad, w_ref.grad, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("config_cls,model_cls", [(Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)])
@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_dense_full_model_loss_accuracy_and_grad_accumulation_parity(config_cls, model_cls, tie_word_embeddings):
    base_model = _tiny_dense(config_cls, model_cls, tie_word_embeddings=tie_word_embeddings, seed=31)
    fused_model = copy.deepcopy(base_model)
    assert install_exact_chunked_head_loss(fused_model) is True

    torch.manual_seed(37)
    batches = []
    for _ in range(2):
        ids = torch.randint(0, 128, (2, 16))
        labels = ids.clone()
        labels[:, :6] = LABEL_IGNORE_INDEX
        batches.append((ids, labels))

    for ids, labels in batches:
        out_base = base_model(input_ids=ids, labels=labels)
        (out_base.loss * 0.5).backward()

        out_fused = fused_model(input_ids=ids, labels=labels)
        (out_fused.loss * 0.5).backward()

        assert out_fused.logits is None
        assert out_fused.token_accuracy is not None
        assert torch.allclose(out_fused.loss, out_base.loss, atol=1e-5, rtol=1e-5)
        with torch.no_grad():
            sl = out_base.logits[:, :-1]
            sy = labels[:, 1:]
            mask = sy != LABEL_IGNORE_INDEX
            acc_base = ((sl.argmax(dim=-1) == sy) & mask).sum().float() / mask.sum().float()
        assert torch.allclose(out_fused.token_accuracy, acc_base, atol=1e-6, rtol=1e-6)

    for (name, p_base), (_, p_fused) in zip(
        base_model.named_parameters(), fused_model.named_parameters(), strict=True
    ):
        assert p_base.grad is not None and p_fused.grad is not None, name
        assert torch.allclose(p_fused.grad, p_base.grad, atol=1e-5, rtol=1e-5), name


def test_qwen3_fallbacks_preserve_logits_and_raise_on_invalid_skip_logits():
    model = _tiny_dense(tie_word_embeddings=True, seed=41)
    assert install_exact_chunked_head_loss(model) is True
    ids = torch.randint(0, 128, (1, 10))
    labels = ids.clone()

    # Labels absent -> returns real logits.
    out_no_labels = model(input_ids=ids)
    assert out_no_labels.logits is not None and out_no_labels.logits.shape == (1, 10, 128)

    # Explicit skip_logits=False -> returns real logits.
    out_keep = model(input_ids=ids, labels=labels, skip_logits=False)
    assert out_keep.logits is not None and out_keep.loss is not None

    # logits_to_keep != 0 -> returns real sliced logits.
    out_sliced = model(input_ids=ids, labels=None, logits_to_keep=3)
    assert out_sliced.logits is not None and out_sliced.logits.shape == (1, 3, 128)

    # Eval mode without skip_logits=True -> returns real logits for eval metrics.
    model.eval()
    with torch.no_grad():
        out_eval = model(input_ids=ids, labels=labels)
        assert out_eval.logits is not None
        out_eval_skip = model(input_ids=ids, labels=labels, skip_logits=True)
        assert out_eval_skip.logits is None and out_eval_skip.loss is not None

    # skip_logits=True with no labels raises ValueError.
    with pytest.raises(ValueError, match="skip_logits is True"):
        model(input_ids=ids, skip_logits=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
