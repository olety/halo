"""``install_chunked_head_loss``: a training forward with labels scores its loss over the head's logits in row chunks,
equal to the model's own loss, gradients and token accuracy, with no logits plane; every other call is the model's
own, and a model whose forward adds a router aux loss keeps its forward."""

import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from halo.kernels import logprobs
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.chunked_head_loss import install_chunked_head_loss
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MUSE_GLIMMER_FAMILY, tiny_family_model

FAMILIES = {"qwen3": TINY_DENSE_FAMILY, "muse_glimmer": TINY_MUSE_GLIMMER_FAMILY}


def _model(family: str):
    torch.manual_seed(0)
    return tiny_family_model(FAMILIES[family]).train()


def _batch(model, rows: int = 2, length: int = 24):
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(1, model.config.get_text_config().vocab_size, (rows, length), generator=generator)
    labels = ids.clone()
    labels[:, : length // 3] = LABEL_IGNORE_INDEX  # an unsupervised prompt
    supervised = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()
    return ids, labels, supervised


def _loss_and_grads(model, ids, labels, supervised):
    model.zero_grad(set_to_none=True)
    outputs = model(input_ids=ids, labels=labels, num_items_in_batch=supervised, use_cache=False)
    outputs.loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return outputs, grads


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_chunked_loss_is_the_models_own_loss_and_gradients(family, monkeypatch):
    """Five rows per chunk, so the loss crosses several checkpointed chunks; the Glimmer composite scales and
    softcaps its logits, which the chunks apply as its forward does."""
    reference, chunked = _model(family), _model(family)
    ids, labels, supervised = _batch(reference)
    expected, expected_grads = _loss_and_grads(reference, ids, labels, supervised)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", 5 * reference.config.get_text_config().vocab_size)
    assert install_chunked_head_loss(chunked)
    outputs, grads = _loss_and_grads(chunked, ids, labels, supervised)
    torch.testing.assert_close(outputs.loss, expected.loss, rtol=1e-5, atol=1e-6)
    assert grads.keys() == expected_grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(grad, expected_grads[name], rtol=1e-4, atol=1e-6, msg=name)
    assert outputs.logits is None
    targets = labels[:, 1:]
    hits = (expected.logits[:, :-1].argmax(dim=-1) == targets) & (targets != LABEL_IGNORE_INDEX)
    torch.testing.assert_close(outputs.token_accuracy, hits.sum() / supervised)


def test_every_other_call_is_the_models_own_forward():
    reference, chunked = _model("muse_glimmer"), _model("muse_glimmer")
    assert install_chunked_head_loss(chunked)
    ids, labels, _ = _batch(reference)
    with torch.no_grad():
        no_labels = reference(input_ids=ids, use_cache=False).logits
        assert torch.equal(chunked(input_ids=ids, use_cache=False).logits, no_labels)
        reference.eval()
        chunked.eval()
        evaluated = reference(input_ids=ids, labels=labels, use_cache=False)
        outputs = chunked(input_ids=ids, labels=labels, use_cache=False)
    assert torch.equal(outputs.logits, evaluated.logits) and torch.equal(outputs.loss, evaluated.loss)


def test_a_forward_adding_a_router_aux_loss_keeps_its_own_forward():
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        router_aux_loss_coef=0.01,
        output_router_logits=True,
    )
    model = Qwen3MoeForCausalLM(config)
    forward = model.forward
    assert not install_chunked_head_loss(model)
    assert model.forward == forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
