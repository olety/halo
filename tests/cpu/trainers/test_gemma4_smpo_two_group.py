"""CPU parity and contract tests for HALO_GEMMA4_SMPO_TWO_GROUP: default-off switch invariance, two-group length
partitioner, block-window BNSD attention parity, non-Gemma isolation, stacked-patch gradient checkpointing safety,
0 balancing updates/step, and exact forward/backward SMPO parity on Gemma 4 VLM and CausalLM models."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import Gemma4Config, Gemma4ForCausalLM, Gemma4ForConditionalGeneration, Gemma4TextConfig

from halo.entrypoints.smpo_fast_path import SMPO_FAST_PATH_ENV, install_smpo_fast_path
from halo.env import GEMMA4_SMPO_TWO_GROUP_ENV, gemma4_smpo_two_group_enabled
from halo.kernels.two_group_sdpa import block_window_attention_bnsd
from halo.models.families.gemma4_two_group import (
    apply_gemma4_two_group_patches,
    build_two_group_plan,
    get_gemma4_two_group_stats,
    partition_rows_two_groups,
    reset_gemma4_two_group_stats,
)
from halo.models.moe.balancing import BALANCING_BIASES_ATTR, resolve_balancing_mode
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

PAD_ID = 0


def _tiny_gemma4_text_config(*, k_eq_v: bool = True, sliding_window: int = 8) -> Gemma4TextConfig:
    return Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        moe_intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1 if k_eq_v else 2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=sliding_window,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        attention_k_eq_v=k_eq_v,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        final_logit_softcapping=30.0,
        attention_dropout=0.0,
        attn_implementation="sdpa",
    )


def _tiny_gemma4_model(*, vlm: bool, k_eq_v: bool = True, sliding_window: int = 8, seed: int = 17):
    torch.manual_seed(seed)
    tcfg = _tiny_gemma4_text_config(k_eq_v=k_eq_v, sliding_window=sliding_window)
    if vlm:
        cfg = Gemma4Config(text_config=tcfg, vision_config=None, audio_config=None, attn_implementation="sdpa")
        model = Gemma4ForConditionalGeneration(cfg)
    else:
        model = Gemma4ForCausalLM(tcfg)
    model.train()
    return model


def _pref_batch(
    vocab_size: int,
    *,
    prompt_lens: tuple[int, ...],
    chosen_lens: tuple[int, ...],
    rejected_lens: tuple[int, ...],
    seed: int = 23,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    batch_size = len(prompt_lens)
    max_p = max(max(prompt_lens), 1)
    max_c = max(max(chosen_lens), 1)
    max_r = max(max(rejected_lens), 1)

    p_ids = torch.full((batch_size, max_p), PAD_ID, dtype=torch.long)
    p_mask = torch.zeros((batch_size, max_p), dtype=torch.long)
    c_ids = torch.full((batch_size, max_c), PAD_ID, dtype=torch.long)
    c_mask = torch.zeros((batch_size, max_c), dtype=torch.long)
    r_ids = torch.full((batch_size, max_r), PAD_ID, dtype=torch.long)
    r_mask = torch.zeros((batch_size, max_r), dtype=torch.long)

    for i in range(batch_size):
        pl, cl, rl = prompt_lens[i], chosen_lens[i], rejected_lens[i]
        if pl > 0:
            p_ids[i, max_p - pl :] = torch.randint(1, vocab_size, (pl,), generator=g)
            p_mask[i, max_p - pl :] = 1
        if cl > 0:
            c_ids[i, :cl] = torch.randint(1, vocab_size, (cl,), generator=g)
            c_mask[i, :cl] = 1
        if rl > 0:
            r_ids[i, :rl] = torch.randint(1, vocab_size, (rl,), generator=g)
            r_mask[i, :rl] = 1

    return {
        "prompt_input_ids": p_ids,
        "prompt_attention_mask": p_mask,
        "chosen_input_ids": c_ids,
        "chosen_attention_mask": c_mask,
        "rejected_input_ids": r_ids,
        "rejected_attention_mask": r_mask,
    }


def _build_trainer(
    model,
    *,
    lower_clip_percentile: float | None = None,
    upper_clip_percentile: float | None = None,
    min_log_prob: float | None = None,
    real_pairs: int | None = None,
):
    trainer = smpo_trainer(
        pad_token_id=PAD_ID,
        padding_free=False,
        beta=1.0,
        loss_type="smooth_lower_bound",
        chosen_sft_ratio=0.75,
        target_margin=0.4,
        lower_clip_percentile=lower_clip_percentile,
        upper_clip_percentile=upper_clip_percentile,
        min_log_prob=min_log_prob,
    )
    trainer.model = model
    trainer.is_vlm = False
    trainer._pp_runner = None
    trainer._peft_has_been_casted_to_bf16 = False
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda m: m)
    if real_pairs is not None:
        trainer.eval_split_rows = lambda _n: real_pairs
    return trainer


def _run_step(trainer, model, batch, *, train_eval: str = "train"):
    model.zero_grad(set_to_none=True)
    loss, metrics, rewards = trainer.get_batch_loss_metrics(model, batch, train_eval=train_eval)
    if train_eval == "train":
        loss.backward()
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    else:
        grads = {}
    return loss.detach(), {k: v.detach().clone() for k, v in metrics.items()}, rewards.detach(), grads


def test_switch_off_by_default_and_non_gemma_isolated(monkeypatch):
    monkeypatch.delenv(GEMMA4_SMPO_TWO_GROUP_ENV, raising=False)
    monkeypatch.delenv(SMPO_FAST_PATH_ENV, raising=False)
    assert not gemma4_smpo_two_group_enabled()
    assert not apply_gemma4_two_group_patches()

    gemma_model = _tiny_gemma4_model(vlm=True)
    trainer = _build_trainer(gemma_model)
    assert not install_smpo_fast_path(trainer)
    assert "concatenated_forward" not in trainer.__dict__

    # Enabling HALO_GEMMA4_SMPO_TWO_GROUP=1 alone must not touch non-Gemma models.
    monkeypatch.setenv(GEMMA4_SMPO_TWO_GROUP_ENV, "1")
    other_model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"])
    other_trainer = _build_trainer(other_model)
    assert not install_smpo_fast_path(other_trainer)
    assert "concatenated_forward" not in other_trainer.__dict__


def test_partition_rows_two_groups_shapes():
    # Uniform lengths stay in one group (no extra launch).
    g0, g1 = partition_rows_two_groups([(i, 512) for i in range(8)])
    assert len(g0) == 8 and g1 == ()

    # Skewed Tulu-3-like lengths split into [6, 380] + [2, 992].
    lens = [160, 176, 238, 268, 340, 380, 960, 992]
    g0, g1 = partition_rows_two_groups(list(enumerate(lens)))
    assert len(g0) == 6 and max(ln for _, ln in g0) == 380
    assert len(g1) == 2 and max(ln for _, ln in g1) == 992

    # Single row and empty rows handled deterministically.
    g0, g1 = partition_rows_two_groups([(0, 0), (1, 128), (2, 0)])
    assert g0 == ((1, 128),) and g1 == ()
    assert partition_rows_two_groups([(0, 0), (1, 0)]) == ((), ())

    # Near-equal lengths stay 1 group under the 8% split threshold.
    g0, g1 = partition_rows_two_groups([(0, 100), (1, 101), (2, 102), (3, 103)])
    assert len(g0) == 4 and g1 == ()


def test_block_window_attention_bnsd_matches_eager():
    torch.manual_seed(7)
    for seq, window in ((10, 0), (10, 16), (20, 6)):
        q = torch.randn(2, 8, seq, 32, dtype=torch.float32, requires_grad=True)
        k = torch.randn(2, 2, seq, 32, dtype=torch.float32, requires_grad=True)
        v = torch.randn(2, 2, seq, 32, dtype=torch.float32, requires_grad=True)
        grad_out = torch.randn_like(q)

        q_ref = q.detach().clone().requires_grad_(True)
        k_ref = k.detach().clone().requires_grad_(True)
        v_ref = v.detach().clone().requires_grad_(True)

        pos = torch.arange(seq)
        mask = pos[None, :] <= pos[:, None]
        if window > 0:
            mask = mask & ((pos[:, None] - pos[None, :]) < window)
        out_ref = F.scaled_dot_product_attention(
            q_ref,
            k_ref.repeat_interleave(4, dim=1),
            v_ref.repeat_interleave(4, dim=1),
            attn_mask=mask[None, None],
            scale=1.0,
        )
        out_ref.backward(grad_out)

        out = block_window_attention_bnsd(q, k, v, scale=1.0, window=window)
        out.backward(grad_out)

        torch.testing.assert_close(out, out_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(q.grad, q_ref.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(k.grad, k_ref.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(v.grad, v_ref.grad, rtol=1e-4, atol=1e-4)


def test_block_window_attention_bnsd_bf16_delta_exact_centering():
    torch.manual_seed(13)
    for seq, window in ((24, 0), (24, 8)):
        # Constant-V invariance: when V is identical across keys, softmax shift-invariance forces dQ = dK = 0.
        # Centering with BF16-rounded out leaves non-zero rounding drift proportional to ||dO|| * ||V||.
        q_c = torch.randn(2, 8, seq, 32, dtype=torch.bfloat16, requires_grad=True)
        k_c = torch.randn(2, 2, seq, 32, dtype=torch.bfloat16, requires_grad=True)
        v0 = torch.randn(2, 2, 1, 32, dtype=torch.bfloat16)
        v_c = v0.expand(2, 2, seq, 32).contiguous().requires_grad_(True)
        grad_out = torch.randn(2, 8, seq, 32, dtype=torch.bfloat16)

        out_c = block_window_attention_bnsd(q_c, k_c, v_c, scale=1.0, window=window)
        out_c.backward(grad_out)
        assert q_c.grad.abs().max().item() < 1e-4, f"non-zero constant-V dQ: {q_c.grad.abs().max().item()}"
        assert k_c.grad.abs().max().item() < 1e-4, f"non-zero constant-V dK: {k_c.grad.abs().max().item()}"

        # Anisotropic-V BF16 vs FP64 reference: shared baseline plus small token delta tests cancellation.
        q = torch.randn(2, 8, seq, 32, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(2, 2, seq, 32, dtype=torch.bfloat16, requires_grad=True)
        v = (v0 + 0.05 * torch.randn(2, 2, seq, 32, dtype=torch.bfloat16)).detach().requires_grad_(True)
        q_ref = q.detach().double().requires_grad_(True)
        k_ref = k.detach().double().requires_grad_(True)
        v_ref = v.detach().double().requires_grad_(True)

        pos = torch.arange(seq)
        mask = pos[None, :] <= pos[:, None]
        if window > 0:
            mask = mask & ((pos[:, None] - pos[None, :]) < window)
        out_ref = F.scaled_dot_product_attention(
            q_ref,
            k_ref.repeat_interleave(4, dim=1),
            v_ref.repeat_interleave(4, dim=1),
            attn_mask=mask[None, None],
            scale=1.0,
        )
        out_ref.backward(grad_out.double())

        out = block_window_attention_bnsd(q, k, v, scale=1.0, window=window)
        out.backward(grad_out)

        for name, got, ref in (("dQ", q.grad, q_ref.grad), ("dK", k.grad, k_ref.grad), ("dV", v.grad, v_ref.grad)):
            cos = F.cosine_similarity(got.double().flatten(), ref.flatten(), dim=0).item()
            assert cos >= 0.999, f"window={window} {name} BF16 vs FP64 cosine too low: {cos}"


@pytest.mark.parametrize("vlm", [True, False], ids=["vlm", "causal_lm"])
@pytest.mark.parametrize("grad_ckpt", [True, False], ids=["gc_on", "gc_off"])
@pytest.mark.parametrize("k_eq_v", [True, False], ids=["k_eq_v", "sep_v"])
@pytest.mark.parametrize(
    "case",
    ["skewed_2g_window", "short_2g", "uniform_1g", "partial_real_pairs", "clipped"],
)
def test_gemma4_smpo_two_group_exact_parity(monkeypatch, vlm, grad_ckpt, k_eq_v, case):
    monkeypatch.delenv(SMPO_FAST_PATH_ENV, raising=False)
    monkeypatch.delenv(GEMMA4_SMPO_TWO_GROUP_ENV, raising=False)

    sliding_window = 6 if case == "skewed_2g_window" else 32
    stock_model = _tiny_gemma4_model(vlm=vlm, k_eq_v=k_eq_v, sliding_window=sliding_window, seed=31)
    fast_model = copy.deepcopy(stock_model)
    if grad_ckpt:
        stock_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        fast_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if case == "uniform_1g":
        batch = _pref_batch(
            64, prompt_lens=(4, 4, 4, 4), chosen_lens=(5, 5, 5, 5), rejected_lens=(5, 5, 5, 5), seed=41
        )
    elif case == "short_2g":
        batch = _pref_batch(
            64, prompt_lens=(2, 3, 2, 10), chosen_lens=(2, 3, 4, 10), rejected_lens=(3, 2, 3, 12), seed=42
        )
    else:
        batch = _pref_batch(
            64, prompt_lens=(2, 3, 4, 10), chosen_lens=(3, 2, 4, 12), rejected_lens=(2, 4, 3, 14), seed=43
        )

    clip_kwargs = (
        {"lower_clip_percentile": 0.1, "upper_clip_percentile": 0.9, "min_log_prob": -15.0}
        if case == "clipped"
        else {}
    )
    real_pairs = 2 if case == "partial_real_pairs" else None

    stock_trainer = _build_trainer(stock_model, real_pairs=real_pairs, **clip_kwargs)
    stock_out = _run_step(stock_trainer, stock_model, batch, train_eval="eval" if real_pairs is not None else "train")

    monkeypatch.setenv(GEMMA4_SMPO_TWO_GROUP_ENV, "1")
    fast_trainer = _build_trainer(fast_model, real_pairs=real_pairs, **clip_kwargs)
    assert install_smpo_fast_path(fast_trainer)

    reset_gemma4_two_group_stats()
    fast_out = _run_step(fast_trainer, fast_model, batch, train_eval="eval" if real_pairs is not None else "train")
    stats = get_gemma4_two_group_stats()
    assert stats["layer_calls"] > 0

    s_loss, s_metrics, s_rewards, s_grads = stock_out
    f_loss, f_metrics, f_rewards, f_grads = fast_out
    torch.testing.assert_close(f_loss, s_loss, rtol=1e-4, atol=1e-4)
    assert set(f_metrics) == set(s_metrics)
    for key in s_metrics:
        torch.testing.assert_close(f_metrics[key], s_metrics[key], rtol=1e-4, atol=1e-4, msg=f"metric {key}")
    torch.testing.assert_close(f_rewards, s_rewards, rtol=1e-4, atol=1e-4)
    assert set(f_grads) == set(s_grads)
    for name in s_grads:
        torch.testing.assert_close(f_grads[name], s_grads[name], rtol=1e-4, atol=1e-4, msg=f"grad {name}")
        if s_grads[name].norm().item() > 1e-6:
            cos = F.cosine_similarity(f_grads[name].flatten(), s_grads[name].flatten(), dim=0).item()
            assert cos >= 0.99999, f"low grad cosine for {name}: {cos}"


def test_patched_layer_non_two_group_fallback_with_gc_no_double_checkpoint():
    apply_gemma4_two_group_patches(force=True)
    model_a = _tiny_gemma4_model(vlm=False, k_eq_v=True, seed=55)
    model_b = copy.deepcopy(model_a)
    model_a.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    input_ids = torch.randint(1, 64, (2, 10))
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])

    reset_gemma4_two_group_stats()
    out_a = model_a(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    out_a.square().mean().backward()
    assert get_gemma4_two_group_stats()["layer_calls"] == 0

    out_b = model_b(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    out_b.square().mean().backward()

    torch.testing.assert_close(out_a, out_b, rtol=1e-5, atol=1e-5)
    for (na, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters(), strict=True):
        if pa.grad is not None or pb.grad is not None:
            torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-4, atol=1e-4, msg=f"grad {na}")


def test_gemma4_balancing_zero_updates_per_step():
    model = _tiny_gemma4_model(vlm=True)
    assert resolve_balancing_mode("none", model, is_moe=True) == "none"
    assert resolve_balancing_mode("auto", model, is_moe=True) == "none"
    bias_mods = [m for m in model.modules() if getattr(m, BALANCING_BIASES_ATTR, None) is not None]
    assert len(bias_mods) == 0


def test_build_two_group_plan_bijection():
    tcfg = _tiny_gemma4_text_config()
    built = build_two_group_plan([(0, 4), (1, 12), (2, 3), (3, 14)], model_config=tcfg, device=torch.device("cpu"))
    assert built is not None
    plan, starts = built
    assert plan.t_real == 4 + 12 + 3 + 14
    assert plan.b0 == 2 and plan.s0 == 4
    assert plan.b1 == 2 and plan.s1 == 14
    assert len(starts) == 4
    n0 = plan.b0 * plan.s0
    for flat_idx, slot in enumerate(plan.flat_to_slot.tolist()):
        if slot < n0:
            assert plan.slot_to_flat_0[slot].item() == flat_idx
        else:
            assert plan.slot_to_flat_1[slot - n0].item() == flat_idx


def test_balance_and_two_group_are_alternatives(monkeypatch):
    monkeypatch.setenv(SMPO_FAST_PATH_ENV, "1")
    monkeypatch.setenv(GEMMA4_SMPO_TWO_GROUP_ENV, "1")
    monkeypatch.setenv("HALO_SMPO_DP_BALANCE", "1")
    trainer = _build_trainer(_tiny_gemma4_model(vlm=False))
    with pytest.raises(ValueError, match="different row layouts"):
        install_smpo_fast_path(trainer, moe_balancing="none")
    assert "concatenated_forward" not in trainer.__dict__


def test_smpo_balance_requires_eight_ranks(monkeypatch):
    monkeypatch.setenv(SMPO_FAST_PATH_ENV, "1")
    monkeypatch.delenv(GEMMA4_SMPO_TWO_GROUP_ENV, raising=False)
    monkeypatch.setenv("HALO_SMPO_DP_BALANCE", "1")
    trainer = _build_trainer(_tiny_gemma4_model(vlm=False))
    with pytest.raises(ValueError, match="DP8"):
        install_smpo_fast_path(trainer, moe_balancing="none")
    assert "concatenated_forward" not in trainer.__dict__


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
