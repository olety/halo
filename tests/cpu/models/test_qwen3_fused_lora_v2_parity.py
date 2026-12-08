"""End-to-end CPU parity tests for the v2 Qwen3 fused LoRA block (``HALO_QWEN3_FUSED_LORA_V2``): switch-off
invariance, packed BF16/FP32 loss and gradient parity across all checkpointing modes and micro-batches, cached FP8
weights with released BF16 storage + ``d_gate_up`` FP8 hand-off + cached generation restore, and ``emulate`` parity."""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.kernels import logprobs
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models import chunked_head_loss
from halo.models import gradient_checkpointing_plan as plan_model
from halo.models import qwen3_fused_lora_block as block
from halo.models import qwen3_fused_lora_v2 as v2
from halo.models.chunked_head_loss import install_chunked_head_loss
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy, layer_modes_by_count

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LAYERS, ROWS, LENGTH, PROMPT = 2, 4, 16, 4
CHUNK_ROWS = 4


def _build_qwen3_lora(*, fused: bool, dropout: float, dtype: torch.dtype, max_mb_rows: int = ROWS * LENGTH):
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=True,
        use_cache=False,
        attn_implementation="eager",
    )
    base = Qwen3ForCausalLM(config).to(dtype).train()
    assert install_chunked_head_loss(base, max_micro_batch_rows=max_mb_rows)
    if fused:
        assert block.install_qwen3_fused_lora_blocks(base) is None
    enable_scoped_gradient_checkpointing(base, gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=dropout, target_modules=TARGETS, init_lora_weights=False)
    torch.manual_seed(1)
    model = get_peft_model(base, lora_cfg).train()
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype)
    return model


def _batch(unsupervised_row: bool = False):
    gen = torch.Generator().manual_seed(2)
    ids = torch.randint(1, 256, (ROWS, LENGTH), generator=gen)
    labels = ids.clone()
    labels[:, :PROMPT] = LABEL_IGNORE_INDEX
    if unsupervised_row:
        labels[1] = LABEL_IGNORE_INDEX
    return ids, labels, int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum())


def _step(model, ids, labels, sup: int):
    model.zero_grad(set_to_none=True)
    torch.manual_seed(3)
    out = model(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=torch.tensor(sup))
    out.loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return out, grads


def test_switch_off_leaves_v1_untouched(monkeypatch):
    monkeypatch.delenv(v2.V2_SWITCH, raising=False)
    monkeypatch.setenv("HALO_LORA_BASE_FP8", "0")
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * 256)
    ids, labels, sup = _batch()
    m1 = _build_qwen3_lora(fused=True, dropout=0.0, dtype=torch.float32)
    out1, g1 = _step(m1, ids, labels, sup)
    for _, layer in block._qwen3_decoder_layers(m1):
        assert not hasattr(layer, v2._V2_STATE)

    monkeypatch.setenv(v2.V2_SWITCH, "0")
    m2 = _build_qwen3_lora(fused=True, dropout=0.0, dtype=torch.float32)
    out2, g2 = _step(m2, ids, labels, sup)
    assert torch.equal(out1.loss, out2.loss)
    for k in g1:
        assert torch.equal(g1[k], g2[k])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dropout", [0.0, 0.05])
def test_v2_matches_stock_across_checkpoint_modes(dtype: torch.dtype, dropout: float, monkeypatch):
    monkeypatch.setenv(v2.V2_SWITCH, "1")
    monkeypatch.setenv("HALO_LORA_UP_STREAM_MIN_TOKENS", "1")
    monkeypatch.setenv("HALO_LORA_BASE_FP8", "0")
    monkeypatch.setattr(plan_model, "SELECTIVE_MIN_WIDTH", 128)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * 256)

    ref = _build_qwen3_lora(fused=False, dropout=dropout, dtype=dtype)
    fused = _build_qwen3_lora(fused=True, dropout=dropout, dtype=dtype)
    ids, labels, sup = _batch(unsupervised_row=True)

    plans = {
        "full": layer_modes_by_count(LAYERS, uncheckpointed=0, matmuls=0, high_k=0),
        "uncheckpointed": layer_modes_by_count(LAYERS, uncheckpointed=LAYERS, matmuls=0, high_k=0),
        "matmuls": layer_modes_by_count(LAYERS, uncheckpointed=0, matmuls=LAYERS, high_k=0),
        "high_k": layer_modes_by_count(LAYERS, uncheckpointed=0, matmuls=0, high_k=LAYERS),
        "mixed": layer_modes_by_count(LAYERS, uncheckpointed=1, matmuls=1, high_k=0),
    }
    loss_tol = 1e-5 if dtype == torch.float32 else 3e-2
    grad_rtol = 1e-4 if dtype == torch.float32 else 5e-2
    grad_atol = 1e-5 if dtype == torch.float32 else 5e-2
    for name, modes in plans.items():
        apply_checkpointing_policy(ref, modes)
        apply_checkpointing_policy(fused, modes)
        out_r, gr = _step(ref, ids, labels, sup)
        out_f, gf = _step(fused, ids, labels, sup)
        torch.testing.assert_close(out_f.loss, out_r.loss, rtol=loss_tol, atol=loss_tol, msg=name)
        torch.testing.assert_close(out_f.token_accuracy, out_r.token_accuracy, rtol=loss_tol, atol=loss_tol, msg=name)
        assert gr.keys() == gf.keys()
        for k in gr:
            torch.testing.assert_close(gf[k], gr[k], rtol=grad_rtol, atol=grad_atol, msg=f"{name}:{k}")

    # Packed weights attached for every layer
    for _, layer in block._qwen3_decoder_layers(fused):
        state = getattr(layer, v2._V2_STATE)
        assert state.w_qkv is not None and state.w_gate_up is not None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_v2_micro_batched_foreach_grad_accum_matches_single_forward(dtype: torch.dtype, monkeypatch):
    monkeypatch.setenv(v2.V2_SWITCH, "1")
    monkeypatch.setenv("HALO_LORA_UP_STREAM_MIN_TOKENS", "1")
    monkeypatch.setenv("HALO_LORA_BASE_FP8", "0")
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, str(2 * LENGTH))
    monkeypatch.setenv(chunked_head_loss.MIN_BOUNDS_PER_BATCH_ENV, "2")
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * 256)

    ref = _build_qwen3_lora(fused=False, dropout=0.0, dtype=dtype)
    fused = _build_qwen3_lora(fused=True, dropout=0.0, dtype=dtype)
    ids, labels, sup = _batch()
    out_r, gr = _step(ref, ids, labels, sup)
    out_f, gf = _step(fused, ids, labels, sup)
    tol = 1e-4 if dtype == torch.float32 else 5e-2
    torch.testing.assert_close(out_f.loss, out_r.loss, rtol=tol, atol=tol)
    for k in gr:
        torch.testing.assert_close(gf[k], gr[k], rtol=tol, atol=tol)


def test_v2_cached_fp8_releases_bf16_matches_v1_fp8_and_restores_for_cache(monkeypatch):
    monkeypatch.setenv("HALO_LORA_UP_STREAM_MIN_TOKENS", "1")
    monkeypatch.setenv("HALO_QWEN3_LORA_FP8_ATTENTION_TOKENS", "1")
    monkeypatch.setattr(v2, "V2_FP8_MIN_TOKENS_DEFAULT", 1)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * 256)

    ids, labels, sup = _batch()

    # v1 FP8 reference
    monkeypatch.setenv(v2.V2_SWITCH, "0")
    monkeypatch.setenv("HALO_LORA_BASE_FP8", "1")
    m_v1 = _build_qwen3_lora(fused=True, dropout=0.0, dtype=torch.bfloat16)
    out_v1, g_v1 = _step(m_v1, ids, labels, sup)

    # v2 cached FP8 (releases BF16 frozen weights + stashes d_gate_up FP8)
    monkeypatch.setenv(v2.V2_SWITCH, "1")
    monkeypatch.setenv("HALO_LORA_BASE_FP8", "1")
    m_v2 = _build_qwen3_lora(fused=True, dropout=0.0, dtype=torch.bfloat16)
    out_v2, g_v2 = _step(m_v2, ids, labels, sup)

    torch.testing.assert_close(out_v2.loss, out_v1.loss, rtol=3e-2, atol=3e-2)
    for k in g_v1:
        torch.testing.assert_close(g_v2[k], g_v1[k], rtol=5e-2, atol=5e-2, msg=k)

    for _, layer in block._qwen3_decoder_layers(m_v2):
        state = getattr(layer, v2._V2_STATE)
        assert state.released_attn_bf16 and state.released_mlp_bf16
        assert state.fp8_qkv is not None and state.fp8_gate_up is not None
        assert layer.self_attn.q_proj.get_base_layer().weight.numel() == 0
        assert layer.mlp.gate_proj.get_base_layer().weight.numel() == 0
        assert len(state.dgu_fp8_stash) == 0

    # Cached generation call restores weights transiently and re-releases afterward
    with torch.no_grad():
        gen_out = m_v2.eval()(input_ids=ids[:1, :4], use_cache=True)
    assert gen_out.logits.shape == (1, 4, 256) and torch.isfinite(gen_out.logits).all()
    for _, layer in block._qwen3_decoder_layers(m_v2):
        assert layer.self_attn.q_proj.get_base_layer().weight.numel() == 0

    # Emulate mode on v2 matches v2 FP8 within BF16 tolerance
    monkeypatch.setenv("HALO_LORA_BASE_FP8", "emulate")
    m_emu = _build_qwen3_lora(fused=True, dropout=0.0, dtype=torch.bfloat16)
    out_emu, g_emu = _step(m_emu, ids, labels, sup)
    torch.testing.assert_close(out_emu.loss, out_v2.loss, rtol=3e-2, atol=3e-2)
    for k in g_v2:
        torch.testing.assert_close(g_emu[k], g_v2[k], rtol=5e-2, atol=5e-2, msg=k)


def test_v2_partial_fp8_mlp_only_keeps_attention_bf16(monkeypatch):
    monkeypatch.setenv(v2.V2_SWITCH, "1")
    monkeypatch.setenv("HALO_LORA_UP_STREAM_MIN_TOKENS", "1")
    monkeypatch.setenv("HALO_LORA_BASE_FP8", "1")
    monkeypatch.setenv("HALO_QWEN3_LORA_FP8_ATTENTION_TOKENS", "999999")
    monkeypatch.setattr(v2, "V2_FP8_MIN_TOKENS_DEFAULT", 1)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * 256)

    ids, labels, sup = _batch()
    m = _build_qwen3_lora(fused=True, dropout=0.0, dtype=torch.bfloat16)
    out, grads = _step(m, ids, labels, sup)
    assert torch.isfinite(out.loss) and len(grads) == 2 * len(TARGETS) * LAYERS
    for _, layer in block._qwen3_decoder_layers(m):
        state = getattr(layer, v2._V2_STATE)
        assert state.released_mlp_bf16 and not state.released_attn_bf16
        assert state.w_qkv is not None and state.fp8_qkv is None
        assert state.fp8_gate_up is not None and state.w_gate_up is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
