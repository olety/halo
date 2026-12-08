"""CPU unit tests for Qwen3 host collapse: opt-in switch, eligibility gates, eager parity, trainer fast-paths, and
SplitMix64 cached AdamWBF16 seed equivalence."""

from __future__ import annotations

import inspect
from collections import UserDict
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.kernels.qwen3_host_collapse import (
    fused_chunked_head_ce,
    llama_rms_norm_eager,
    qwen3_qk_norm_rope_pair_eager,
    residual_llama_rms_norm,
)
from halo.models.qwen3_host_collapse import (
    HOST_COLLAPSE_SWITCH,
    host_collapse_enabled,
    install_qwen3_host_collapse,
    install_qwen3_trainer_host_collapse,
    qwen3_model_refusal,
)
from halo.optimizers.adamw_bf16 import _SM64_ADD, _SM64_MUL1, _SM64_MUL2, _SR_KEY, AdamWBF16, _to_signed_int64
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.stochastic_rounding import _splitmix64, sr_param_index, sr_seed_pair


def _tiny_qwen3_lora(*, dtype: torch.dtype = torch.float32, dropout: float = 0.0, num_layers: int = 2):
    torch.manual_seed(42)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    config._attn_implementation = "eager"
    base = Qwen3ForCausalLM(config).to(dtype=dtype)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype=dtype)
    return model


def test_host_collapse_switch_defaults_off_and_toggles(monkeypatch):
    monkeypatch.delenv(HOST_COLLAPSE_SWITCH, raising=False)
    assert host_collapse_enabled() is False
    monkeypatch.setenv(HOST_COLLAPSE_SWITCH, "1")
    assert host_collapse_enabled() is True
    monkeypatch.setenv(HOST_COLLAPSE_SWITCH, "0")
    assert host_collapse_enabled() is False


def test_qwen3_model_refusal_gates():
    model = _tiny_qwen3_lora()
    assert qwen3_model_refusal(model) is None

    # Non-Qwen3 model is refused.
    assert qwen3_model_refusal(torch.nn.Linear(4, 4)) is not None

    # Trainable lm_head is refused.
    model.base_model.model.lm_head.weight.requires_grad_(True)
    assert qwen3_model_refusal(model) is not None
    model.base_model.model.lm_head.weight.requires_grad_(False)

    # Hook on a bypassed projection is refused.
    handle = model.base_model.model.model.layers[0].self_attn.q_proj.register_forward_hook(lambda *_: None)
    try:
        assert qwen3_model_refusal(model) is not None
    finally:
        handle.remove()
    assert qwen3_model_refusal(model) is None

    # PEFT/HF enable_input_require_grads() hook on embed_tokens is allowed; any other hook on embed_tokens is refused.
    model.enable_input_require_grads()
    assert qwen3_model_refusal(model) is None
    embed_handle = model.base_model.model.model.embed_tokens.register_forward_hook(lambda *_: None)
    try:
        assert qwen3_model_refusal(model) is not None
    finally:
        embed_handle.remove()
    assert qwen3_model_refusal(model) is None


def test_install_idempotent_and_cpu_eager_parity():
    ref = _tiny_qwen3_lora(dtype=torch.float32, dropout=0.0)
    cand = _tiny_qwen3_lora(dtype=torch.float32, dropout=0.0)
    cand.load_state_dict(ref.state_dict())

    runner1, refusal1 = install_qwen3_host_collapse(cand)
    runner2, refusal2 = install_qwen3_host_collapse(cand)
    assert refusal1 is None and refusal2 is None
    assert runner1 is runner2
    sig_params = inspect.signature(cand.base_model.model.forward).parameters
    assert {"input_ids", "attention_mask", "labels"} <= set(sig_params)

    input_ids = torch.randint(0, 128, (2, 16))
    labels = input_ids.clone()
    labels[:, :4] = -100

    ref_loss = ref(input_ids=input_ids, labels=labels).loss
    cand_out = cand(input_ids=input_ids, labels=labels)
    assert torch.allclose(cand_out.loss, ref_loss, atol=1e-5, rtol=1e-5)

    ref_loss.backward()
    cand_out.loss.backward()
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), cand.named_parameters(), strict=True):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p2.grad, p1.grad, atol=1e-4, rtol=1e-4), f"grad mismatch on {n1}"


def test_fused_head_ce_cpu_parity_and_all_ignored():
    torch.manual_seed(7)
    hidden = torch.randn(2, 10, 32, requires_grad=True)
    weight = torch.randn(64, 32)
    labels = torch.randint(0, 64, (2, 10))
    labels[:, :3] = -100

    loss, acc = fused_chunked_head_ce(hidden, weight, labels)
    logits = torch.nn.functional.linear(hidden, weight)
    shift_logits = logits[:, :-1, :].reshape(-1, 64)
    shift_labels = labels[:, 1:].reshape(-1)
    expected = torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
    assert torch.allclose(loss, expected, atol=1e-5, rtol=1e-5)
    assert 0.0 <= float(acc) <= 1.0

    # All-ignored labels must produce 0.0 loss and 0.0 accuracy without NaN.
    all_ignored = torch.full_like(labels, -100)
    zero_loss, zero_acc = fused_chunked_head_ce(hidden.detach(), weight, all_ignored)
    assert float(zero_loss) == 0.0 and float(zero_acc) == 0.0


def test_eager_kernel_references_match_qwen3_math():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 32, requires_grad=True)
    delta = torch.randn(2, 8, 32, requires_grad=True)
    w = torch.randn(32)
    h, y = residual_llama_rms_norm(x, delta, w, 1e-6)
    assert torch.allclose(h, x + delta)
    assert torch.allclose(y, llama_rms_norm_eager(x + delta, w, 1e-6))

    q = torch.randn(2, 8, 4, 16)
    k = torch.randn(2, 8, 2, 16)
    qw, kw = torch.randn(16), torch.randn(16)
    cos, sin = torch.randn(2, 8, 16), torch.randn(2, 8, 16)
    q_rot, k_rot = qwen3_qk_norm_rope_pair_eager(q, k, qw, kw, cos, sin, 1e-6, 1e-6)
    assert q_rot.shape == (2, 4, 8, 16)
    assert k_rot.shape == (2, 2, 8, 16)


def test_trainer_fast_paths_train_zero_grad_clip_and_prepare():
    model = _tiny_qwen3_lora(dtype=torch.float32, dropout=0.0)
    runner, refusal = install_qwen3_host_collapse(model)
    assert runner is not None and refusal is None

    train_calls = {"n": 0}
    orig_train = model.train

    def counting_train(mode: bool = True):
        train_calls["n"] += 1
        return orig_train(mode)

    model.train = counting_train

    class _FakeOpt:
        def __init__(self, params):
            self.param_groups = [{"params": list(params)}]
            self.deferred = None

        def defer_grad_scale(self, scale):
            self.deferred = scale

    fake_opt = _FakeOpt(runner.trainable_params)
    fake_trainer = SimpleNamespace(
        model=model,
        optimizer=fake_opt,
        accelerator=SimpleNamespace(clip_grad_norm_=torch.nn.utils.clip_grad_norm_),
        _prepare_inputs=lambda batch: batch,
    )
    install_qwen3_trainer_host_collapse(fake_trainer, runner)

    # First train(True) walks; repeated train(True) short-circuits; eval() -> train(True) walks again.
    model.train(True)
    assert train_calls["n"] == 1
    model.train(True)
    assert train_calls["n"] == 1
    model.eval()
    assert train_calls["n"] == 2 and not model.training
    model.train(True)
    assert train_calls["n"] == 3 and model.training

    # _prepare_inputs accepts Mapping (BatchEncoding-like) and records unpadded/non-restarting hint.
    batch = UserDict(
        {
            "input_ids": torch.zeros(1, 8, dtype=torch.long),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
            "position_ids": torch.arange(8, dtype=torch.long).unsqueeze(0),
        }
    )
    fake_trainer._prepare_inputs(batch)
    assert runner._batch_hint == (id(batch["input_ids"]), True, True)

    padded = UserDict(
        {
            "input_ids": torch.zeros(1, 8, dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]]),
        }
    )
    fake_trainer._prepare_inputs(padded)
    assert runner._batch_hint == (id(padded["input_ids"]), False, True)

    # clip_grad_norm_ handles unstarted model.parameters() generator and defers scaling.
    for p in runner.trainable_params:
        p.grad = torch.ones_like(p)
    expected_norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in runner.trainable_params]))
    norm = fake_trainer.accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
    assert torch.allclose(norm, expected_norm, atol=1e-5, rtol=1e-5)
    assert fake_opt.deferred is not None

    # fast zero_grad clears all trainable grads.
    model.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in runner.trainable_params)


def test_splitmix64_signed_constants_match_sr_seed_pair():
    mask64 = (1 << 64) - 1
    assert (_SM64_ADD.value & mask64) == 0x9E3779B97F4A7C15
    assert (_SM64_MUL1.value & mask64) == 0xBF58476D1CE4E5B9
    assert (_SM64_MUL2.value & mask64) == 0x94D049BB133111EB

    for step in (1, 2, 17, 1000):
        step_mix_u64 = _to_signed_int64(_splitmix64(_SR_KEY ^ step)) & mask64
        for name in ("model.layers.0.self_attn.q_proj.lora_A.default.weight", "x", "layer_35.mlp.down_proj"):
            pidx_u64 = _to_signed_int64(sr_param_index(name)) & mask64
            x = ((step_mix_u64 ^ pidx_u64) + (_SM64_ADD.value & mask64)) & mask64
            x = ((x ^ (x >> 30)) * (_SM64_MUL1.value & mask64)) & mask64
            x = ((x ^ (x >> 27)) * (_SM64_MUL2.value & mask64)) & mask64
            x = x ^ (x >> 31)
            derived = x & ((1 << 30) - 1)
            assert derived == sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0]


def test_adamw_bf16_cpu_unchanged_when_host_collapse_toggled(monkeypatch):
    def _run(flag: str):
        monkeypatch.setenv(HOST_COLLAPSE_SWITCH, flag)
        torch.manual_seed(9)
        m = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
        opt = AdamWBF16(decay_groups(m.named_parameters(), ["weight"], 0.01), lr=1e-3)
        for _ in range(3):
            m.weight.grad = torch.randn_like(m.weight) * 0.1
            opt.step()
            opt.zero_grad(set_to_none=True)
        return m.weight.detach().clone()

    assert torch.equal(_run("0").view(torch.int16), _run("1").view(torch.int16))


def test_fast_loss_gate_respects_skip_logits_and_token_scaling():
    model = _tiny_qwen3_lora(dtype=torch.float32, dropout=0.0)
    runner, refusal = install_qwen3_host_collapse(model)
    assert runner is not None and refusal is None
    labels = torch.ones(1, 4, dtype=torch.long)
    assert runner._can_take_fast_loss((), labels, {"skip_logits": True, "return_token_accuracy": True})
    assert not runner._can_take_fast_loss((), labels, {"skip_logits": False})
    assert not runner._can_take_fast_loss((), labels, {"use_token_scaling": True})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
