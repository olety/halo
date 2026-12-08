"""The Qwen3 fused LoRA block (fused_lora_block: auto) inside the composition scripts/training/sft.py builds for the
row qwen3-4b-sft-lora-1gpu, against the same composition with the model's own layers: a Qwen3 with a tied frozen
head, the chunked frozen-head loss installed on the base model, the block installed on the base model before the
adapters wrap it, non-reentrant checkpointing of every decoder layer, LoRA on q, k, v, o, gate, up and down, LoRA
dropout 0.05 and 0, and each of the checkpointing planner's layer modes. In fp32 the loss and every LoRA gradient
equal the stock path's: the loss within rtol 1e-5, each gradient within rtol 1e-4. The same seed before each step
draws the same dropout masks on both paths only if the block draws them in the stock order. A spy on the block's LoRA
term counts its calls (none on the stock path; at least one per adapted projection on the block's), every layer
reports no refusal, and a spy on the chunked cross-entropy shows both paths ran the chunked loss in more than one
chunk. Batches: an unsupervised prompt on every row, and one row with no supervised token."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.kernels import logprobs
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models import chunked_head_loss
from halo.models import gradient_checkpointing_plan as plan_model
from halo.models import qwen3_fused_lora_block as block
from halo.models.chunked_head_loss import install_chunked_head_loss
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy, layer_modes_by_count, plan_layers

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LAYERS, ROWS, LENGTH, PROMPT = 4, 3, 32, 8
CHUNK_ROWS = 8  # logit rows per chunk here, so a step of ROWS * LENGTH positions is above the 8-chunk bound
SELECTIVE_MIN_WIDTH = 128  # the tiny model's width, so the selective modes save matmuls


def _base() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=True,
        use_cache=False,
        attn_implementation="eager",
    )
    return Qwen3ForCausalLM(config).float().train()


def _lora_model(fused: bool, dropout: float):
    base = _base()
    assert install_chunked_head_loss(base, max_micro_batch_rows=ROWS * LENGTH)
    if fused:
        assert block.is_qwen3_text_model(base)
        assert block.install_qwen3_fused_lora_blocks(base) is None
    enable_scoped_gradient_checkpointing(base, gradient_checkpointing_kwargs={"use_reentrant": False})
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=dropout, target_modules=TARGETS, init_lora_weights=False)
    torch.manual_seed(1)
    model = get_peft_model(base, config).train()
    assert not model.get_output_embeddings().weight.requires_grad
    return model


def _batch(kind: str):
    generator = torch.Generator().manual_seed(2)
    ids = torch.randint(1, 256, (ROWS, LENGTH), generator=generator)
    labels = ids.clone()
    labels[:, :PROMPT] = LABEL_IGNORE_INDEX
    if kind == "a-row-unsupervised":
        labels[1] = LABEL_IGNORE_INDEX
    return ids, labels, int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum())


def _step(model, ids, labels, supervised: int):
    model.zero_grad(set_to_none=True)
    torch.manual_seed(3)  # the same dropout masks on both paths when both draw them in the same order
    outputs = model(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=torch.tensor(supervised))
    outputs.loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return outputs, grads


@pytest.mark.parametrize("dropout", [0.05, 0.0])
@pytest.mark.parametrize("kind", ["prompt-unsupervised", "a-row-unsupervised"])
def test_the_qwen3_block_keeps_the_stock_loss_and_lora_gradients(kind, dropout, monkeypatch):
    monkeypatch.setattr(plan_model, "SELECTIVE_MIN_WIDTH", SELECTIVE_MIN_WIDTH)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * 256)
    reference = _lora_model(fused=False, dropout=dropout)
    fused = _lora_model(fused=True, dropout=dropout)

    lora_terms, chunks = [], []
    real_lora_output, real_cross_entropy = block._lora_output, chunked_head_loss.cross_entropy_sum

    def counted_lora_output(module, *args, **kwargs):
        lora_terms.append(module)
        return real_lora_output(module, *args, **kwargs)

    def counted_cross_entropy(logits, targets, *args, **kwargs):
        chunks.append(int(logits.shape[0]))
        return real_cross_entropy(logits, targets, *args, **kwargs)

    monkeypatch.setattr(block, "_lora_output", counted_lora_output)
    monkeypatch.setattr(chunked_head_loss, "cross_entropy_sum", counted_cross_entropy)
    layers = len(plan_layers(fused))
    assert layers == len(plan_layers(reference)) == LAYERS
    ids, labels, supervised = _batch(kind)
    lora = {name for name, p in reference.named_parameters() if p.requires_grad}
    assert lora == {name for name, p in fused.named_parameters() if p.requires_grad}
    assert len(lora) == 2 * len(TARGETS) * LAYERS and all("lora_" in name for name in lora)
    plans = {
        "full": layer_modes_by_count(layers, uncheckpointed=0, matmuls=0, high_k=0),
        "uncheckpointed": layer_modes_by_count(layers, uncheckpointed=layers, matmuls=0, high_k=0),
        "matmuls": layer_modes_by_count(layers, uncheckpointed=0, matmuls=layers, high_k=0),
        "high_k": layer_modes_by_count(layers, uncheckpointed=0, matmuls=0, high_k=layers),
        "mixed": layer_modes_by_count(layers, uncheckpointed=1, matmuls=1, high_k=1),
    }
    for name, modes in plans.items():
        apply_checkpointing_policy(reference, modes)
        apply_checkpointing_policy(fused, modes)
        lora_terms.clear()
        chunks.clear()
        expected, expected_grads = _step(reference, ids, labels, supervised)
        assert lora_terms == [], name
        assert expected.logits is None and len(chunks) >= 2 and sum(chunks) <= supervised, (name, chunks)
        chunks.clear()
        got, got_grads = _step(fused, ids, labels, supervised)
        assert len(lora_terms) >= len(TARGETS) * LAYERS, (name, len(lora_terms))
        assert len({id(module) for module in lora_terms}) == len(TARGETS) * LAYERS, name
        refusals = [getattr(layer, block._REFUSAL, None) for _, layer in block._qwen3_decoder_layers(fused)]
        assert refusals == [""] * LAYERS, (name, refusals)
        assert got.logits is None and len(chunks) >= 2 and sum(chunks) <= supervised, (name, chunks)
        torch.testing.assert_close(got.loss, expected.loss, rtol=1e-5, atol=1e-6, msg=name)
        assert got_grads.keys() == lora, name
        for param in lora:
            torch.testing.assert_close(
                got_grads[param], expected_grads[param], rtol=1e-4, atol=1e-6, msg=f"{name} {param}"
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
