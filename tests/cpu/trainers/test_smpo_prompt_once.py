#!/usr/bin/env python
"""CPU parity and contract tests for ``HALO_SMPO_PROMPT_ONCE``: default-off contract, prompt-once plan geometry
(including sliding-window tail trimming and asymmetric ``r_i > c_i``), shared-boundary fp32 gather backward,
and full ``SMPOTrainer`` forward/backward parity on GptOss (sliding + full layers, ``EPGptOssMoELayer``,
balancing bias load-weighting), Qwen3, LoRA, edge cases, and fallbacks."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model

from halo.configs.preference import SMPOConfig
from halo.configs.script_arguments import ModelArguments
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints import smpo_fast_path
from halo.entrypoints.smpo_fast_path import (
    SMPO_FAST_PATH_ENV,
    install_smpo_fast_path,
    resolve_smpo_attn_default,
)
from halo.env import SMPO_PROMPT_ONCE_ENV, smpo_prompt_once_enabled
from halo.kernels.smpo_prompt_once import (
    PROMPT_ONCE_PLAN_KEY,
    build_prompt_once_plan,
    gather_prompt_once_rows,
)
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.moe.balancing import has_balancing_routers
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

PAD_ID = 0


def _pref_batch(
    vocab_size: int,
    *,
    batch_size: int = 4,
    prompt_lens: tuple[int, ...] = (9, 6, 8, 4),
    chosen_lens: tuple[int, ...] = (5, 4, 7, 3),
    rejected_lens: tuple[int, ...] = (6, 9, 4, 5),
    seed: int = 17,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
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
    *,
    padding_free: bool = False,
    lower_clip_percentile: float | None = None,
    upper_clip_percentile: float | None = None,
    min_log_prob: float | None = None,
    real_pairs: int | None = None,
):
    trainer = smpo_trainer(
        pad_token_id=PAD_ID,
        padding_free=padding_free,
        beta=1.0,
        loss_type="smooth_lower_bound",
        chosen_sft_ratio=0.75,
        target_margin=0.4,
        lower_clip_percentile=lower_clip_percentile,
        upper_clip_percentile=upper_clip_percentile,
        min_log_prob=min_log_prob,
    )
    trainer.is_vlm = False
    trainer._pp_runner = None
    trainer._peft_has_been_casted_to_bf16 = False
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda m: m)
    if real_pairs is not None:
        trainer.eval_split_rows = lambda _n: real_pairs
    return trainer


def _build_tiny_gpt_oss(*, sliding_window: int = 6, neutralize_sinks: bool = True, seed: int = 123):
    torch.manual_seed(seed)
    model = (
        tiny_family_model(
            TINY_MOE_FAMILIES["gpt_oss"],
            overrides={"sliding_window": sliding_window, "num_hidden_layers": 4},
        )
        .float()
        .eval()
    )
    model.config._attn_implementation = "sdpa"
    if neutralize_sinks:
        apply_sinks_policy(model, model.config, policy=SinksPolicy.NEUTRALIZED, attn_implementation="sdpa")
    return model


def _run_step(trainer, model, batch, *, train_eval: str = "train"):
    model.zero_grad(set_to_none=True)
    loss, metrics, rewards = trainer.get_batch_loss_metrics(model, batch, train_eval=train_eval)
    if train_eval == "train":
        loss.backward()
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    else:
        grads = {}
    return loss.detach(), {k: v.detach().clone() for k, v in metrics.items()}, rewards.detach(), grads


def _compare_steps(stock_out, fast_out, *, rtol: float = 1e-4, atol: float = 1e-4):
    s_loss, s_metrics, s_rewards, s_grads = stock_out
    f_loss, f_metrics, f_rewards, f_grads = fast_out
    torch.testing.assert_close(f_loss, s_loss, rtol=rtol, atol=atol, msg="loss mismatch")
    assert set(f_metrics) == set(s_metrics)
    for key in s_metrics:
        torch.testing.assert_close(f_metrics[key], s_metrics[key], rtol=rtol, atol=atol, msg=f"metric {key}")
    torch.testing.assert_close(f_rewards, s_rewards, rtol=rtol, atol=atol, msg="rewards mismatch")
    assert set(f_grads) == set(s_grads), f"grad keys differ: {set(f_grads) ^ set(s_grads)}"
    for name in s_grads:
        torch.testing.assert_close(f_grads[name], s_grads[name], rtol=rtol, atol=atol, msg=f"grad {name}")


def test_switch_is_off_by_default_and_leaves_trainer_untouched(monkeypatch, tmp_path):
    monkeypatch.delenv(SMPO_FAST_PATH_ENV, raising=False)
    monkeypatch.delenv(SMPO_PROMPT_ONCE_ENV, raising=False)
    assert not smpo_prompt_once_enabled()

    trainer = _build_trainer()
    assert not install_smpo_fast_path(trainer)
    assert "concatenated_forward" not in trainer.__dict__

    monkeypatch.setenv(SMPO_PROMPT_ONCE_ENV, "0")
    assert not smpo_prompt_once_enabled()
    assert not install_smpo_fast_path(trainer)
    assert "concatenated_forward" not in trainer.__dict__

    # Enabling HALO_SMPO_PROMPT_ONCE=1 alone activates varlen attention default on text runs.
    monkeypatch.setenv(SMPO_PROMPT_ONCE_ENV, "1")
    monkeypatch.setattr("halo.entrypoints.model_setup.preferred_flash_impl", lambda: "flash_attention_3")
    args = SimpleNamespace(reset_sinks=True)
    smpo_cfg = SMPOConfig(output_dir=str(tmp_path), bf16=True, use_cpu=True, report_to="none")
    unpinned = ModelArguments(model_name_or_path="dummy")
    assert resolve_smpo_attn_default(unpinned, smpo_cfg, args, ParallelismConfig(), is_vlm=False) is None


def test_build_prompt_once_plan_geometry_and_sliding_tail():
    p_lens = [10, 0, 4, 8]
    c_lens = [5, 6, 0, 3]
    r_lens = [7, 4, 5, 0]
    plan = build_prompt_once_plan(
        p_lens,
        c_lens,
        r_lens,
        device=torch.device("cpu"),
        sliding_window=6,
        need_load_weights=True,
    )

    assert plan.group_a_tokens == sum(p + c for p, c in zip(p_lens, c_lens, strict=True))
    assert plan.group_b_tokens == sum(r_lens)
    assert plan.total_tokens == plan.group_a_tokens + plan.group_b_tokens
    assert plan.group_a_lens == (15, 6, 4, 11)
    assert plan.cu_seqlens_a.tolist() == [0, 15, 21, 25, 36]
    assert plan.max_seqlen_a == 15

    # Full window part: pair 3 has r=0 so it is excluded; pair 1 has p=0.
    assert plan.full.pair_q_lens == (7, 4, 5)
    assert plan.full.pair_p_lens == (10, 0, 4)
    assert plan.full.cu_seqlens_q.tolist() == [0, 7, 11, 16]
    assert plan.full.cu_seqlens_k.tolist() == [0, 17, 21, 30]
    assert plan.full.max_seqlen_q == 7
    assert plan.full.max_seqlen_k == 17
    assert plan.full.prompt_dst_idx.unique().numel() == plan.full.prompt_dst_idx.numel()

    # Sliding window=6 trims prompt tail to min(p_i, 5) = (5, 0, 4).
    assert plan.sliding is not None
    assert plan.sliding.pair_p_lens == (5, 0, 4)
    assert plan.sliding.cu_seqlens_k.tolist() == [0, 12, 16, 25]
    assert plan.sliding.max_seqlen_k == 12
    # Prompt tail for pair 0 starts at p_start + (10 - 5) = 5.
    assert plan.sliding.pair_p_starts[0] == 5
    assert plan.sliding.prompt_dst_idx.unique().numel() == plan.sliding.prompt_dst_idx.numel()

    # Load weights: 2.0 on prompts, 1.0 on completions (total sum equals 2*P + C + R).
    assert plan.expert_load_weights is not None
    assert plan.expert_load_weights.shape == (plan.total_tokens,)
    expected_weight_sum = float(sum(2 * p + c + r for p, c, r in zip(p_lens, c_lens, r_lens, strict=True)))
    assert float(plan.expert_load_weights.sum().item()) == expected_weight_sum


def test_gather_prompt_once_rows_merges_shared_prompt_boundary_without_overwrite():
    g = torch.Generator().manual_seed(29)
    hidden = torch.randn((12, 8), generator=g, dtype=torch.bfloat16, requires_grad=True)
    hidden_ref = hidden.detach().clone().float().requires_grad_(True)
    # Positions 2 and 7 are shared prompt boundaries used by both chosen and rejected slots.
    positions = torch.tensor([2, 3, 4, 7, 8, 2, 9, 7, 10], dtype=torch.long)
    unique_slots = torch.tensor([0, 1, 2, 3, 4, 6, 8], dtype=torch.long)
    dup_slots = torch.tensor([5, 7], dtype=torch.long)
    grad_out = torch.randn((9, 8), generator=g, dtype=torch.bfloat16)

    out = gather_prompt_once_rows(hidden, positions, unique_slots, dup_slots)
    out.backward(grad_out)

    out_ref = hidden_ref.index_select(0, positions)
    out_ref.backward(grad_out.float())

    torch.testing.assert_close(out, out_ref.to(torch.bfloat16))
    torch.testing.assert_close(hidden.grad, hidden_ref.grad.to(torch.bfloat16), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("sliding_window", [4, 64])
def test_prompt_once_gpt_oss_matches_stock_forward_and_backward(sliding_window):
    model_stock = _build_tiny_gpt_oss(sliding_window=sliding_window, neutralize_sinks=True, seed=101)
    model_po = copy.deepcopy(model_stock)
    vocab = model_stock.config.vocab_size

    # Includes asymmetric r_i > c_i (pair 1) and p_i > sliding_window (pair 0, 2) to stress both sliding & full layers.
    batch = _pref_batch(
        vocab,
        batch_size=4,
        prompt_lens=(9, 3, 7, 5),
        chosen_lens=(4, 2, 6, 3),
        rejected_lens=(5, 8, 3, 6),
        seed=33,
    )

    ts = _build_trainer(padding_free=False, lower_clip_percentile=0.1, upper_clip_percentile=0.9, min_log_prob=-6.0)
    tp = _build_trainer(padding_free=False, lower_clip_percentile=0.1, upper_clip_percentile=0.9, min_log_prob=-6.0)
    install_smpo_fast_path(tp, force=True, prompt_once=True)

    # Confirm backbone actually receives T_once = P + C + R tokens (not 2P + C + R).
    seen_shapes: list[tuple[int, int]] = []
    seen_plans: list[bool] = []

    def _capture(_mod, _args, kwargs):
        seen_shapes.append(tuple(kwargs["input_ids"].shape))
        seen_plans.append(PROMPT_ONCE_PLAN_KEY in kwargs)

    handle = model_po.model.register_forward_pre_hook(_capture, with_kwargs=True)
    try:
        stock_out = _run_step(ts, model_stock, batch)
        po_out = _run_step(tp, model_po, batch)
    finally:
        handle.remove()

    expected_t_once = sum((9, 3, 7, 5)) + sum((4, 2, 6, 3)) + sum((5, 8, 3, 6))
    assert seen_shapes == [(1, expected_t_once)]
    assert seen_plans == [True]
    _compare_steps(stock_out, po_out, rtol=1e-4, atol=1e-4)


def test_prompt_once_qwen3_and_lora_match_stock():
    torch.manual_seed(77)
    base = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"]).float().eval()
    base.config._attn_implementation = "sdpa"
    batch = _pref_batch(base.config.vocab_size, seed=41)

    # Full fine-tune parity on dense Qwen3.
    model_stock = copy.deepcopy(base)
    model_po = copy.deepcopy(base)
    ts = _build_trainer()
    tp = _build_trainer()
    install_smpo_fast_path(tp, force=True, prompt_once=True)
    _compare_steps(_run_step(ts, model_stock, batch), _run_step(tp, model_po, batch), rtol=1e-4, atol=1e-4)

    # LoRA on lm_head + q_proj parity.
    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["lm_head", "q_proj"], bias="none")
    lora_stock = get_peft_model(copy.deepcopy(base), lora_cfg)
    lora_po = copy.deepcopy(lora_stock)
    ts_l = _build_trainer()
    tp_l = _build_trainer()
    install_smpo_fast_path(tp_l, force=True, prompt_once=True)
    _compare_steps(_run_step(ts_l, lora_stock, batch), _run_step(tp_l, lora_po, batch), rtol=1e-4, atol=1e-4)


def test_prompt_once_ep_gpt_oss_balancing_load_weights_match_stock():
    model_stock = _build_tiny_gpt_oss(sliding_window=5, neutralize_sinks=True, seed=55)
    ep_cfg = EPConfig(
        ep_size=1,
        stage_world_size=1,
        nvlink_domain_size=1,
        use_grouped_gemm=False,
        experts_fsdp_managed=False,
    )
    ep_cfg.finalize_expert_assignment(model_stock.config.num_local_experts)
    for layer in model_stock.model.layers:
        layer.mlp = EPGptOssMoELayer(layer.mlp, ep_cfg)
        layer.mlp.enable_bias_balancing()
    model_stock.train()

    assert has_balancing_routers(model_stock)
    model_po = copy.deepcopy(model_stock)
    # Equal lengths (zero padding) so stock counts exact 2P + C + R real tokens with no pad distortion.
    batch = _pref_batch(
        model_stock.config.vocab_size,
        prompt_lens=(6, 6, 6, 6),
        chosen_lens=(4, 4, 4, 4),
        rejected_lens=(4, 4, 4, 4),
        seed=61,
    )

    ts = _build_trainer()
    tp = _build_trainer()
    install_smpo_fast_path(tp, force=True, prompt_once=True)

    stock_out = _run_step(ts, model_stock, batch)
    po_out = _run_step(tp, model_po, batch)
    _compare_steps(stock_out, po_out, rtol=1e-4, atol=1e-4)

    # Prompt tokens are weighted 2.0 so per-expert load counts match 2*P + C + R exactly.
    for l_stock, l_po in zip(model_stock.model.layers, model_po.model.layers, strict=True):
        assert l_po.mlp.expert_load_counter is not None
        torch.testing.assert_close(l_po.mlp.expert_load_counter, l_stock.mlp.expert_load_counter, rtol=1e-4, atol=1e-4)


def test_prompt_once_edge_cases_and_fallbacks(monkeypatch):
    model_stock = _build_tiny_gpt_oss(sliding_window=5, neutralize_sinks=True, seed=88)
    model_po = copy.deepcopy(model_stock)
    vocab = model_stock.config.vocab_size

    # Edge case 1: p_i=0, c_i=0, r_i=0, c_i=1, r_i=1 mixed across pairs.
    edge_batch = _pref_batch(
        vocab,
        batch_size=4,
        prompt_lens=(6, 0, 5, 4),
        chosen_lens=(0, 4, 1, 5),
        rejected_lens=(4, 3, 5, 0),
        seed=71,
    )
    ts = _build_trainer()
    tp = _build_trainer()
    install_smpo_fast_path(tp, force=True, prompt_once=True)
    _compare_steps(_run_step(ts, model_stock, edge_batch), _run_step(tp, model_po, edge_batch), rtol=1e-4, atol=1e-4)

    # Edge case 2: eval with real_pairs < B and real_pairs == 0.
    for real_pairs in (2, 0):
        ts_e = _build_trainer(real_pairs=real_pairs)
        tp_e = _build_trainer(real_pairs=real_pairs)
        install_smpo_fast_path(tp_e, force=True, prompt_once=True)
        with torch.no_grad():
            _compare_steps(
                _run_step(ts_e, model_stock, edge_batch, train_eval="eval"),
                _run_step(tp_e, model_po, edge_batch, train_eval="eval"),
                rtol=1e-4,
                atol=1e-4,
            )

    # Edge case 3: non-contiguous mask and zero-prompt batch fall back cleanly with exact parity.
    non_contig = _pref_batch(vocab, seed=73)
    non_contig["prompt_attention_mask"][0, 2] = 0
    _compare_steps(_run_step(ts, model_stock, non_contig), _run_step(tp, model_po, non_contig), rtol=1e-4, atol=1e-4)

    zero_prompt = _pref_batch(
        vocab,
        batch_size=2,
        prompt_lens=(0, 0),
        chosen_lens=(4, 5),
        rejected_lens=(3, 6),
        seed=79,
    )
    _compare_steps(_run_step(ts, model_stock, zero_prompt), _run_step(tp, model_po, zero_prompt), rtol=1e-4, atol=1e-4)

    # Fallback gate 1: live GptOss attention sinks -> prompt-once refused.
    live_sinks_model = _build_tiny_gpt_oss(sliding_window=5, neutralize_sinks=False, seed=89)
    plan_live = smpo_fast_path._resolve_plan(_build_trainer(), live_sinks_model, prompt_once=True)
    assert plan_live.use_prompt_once is False

    # Fallback gate 2: hybrid Mamba/attention (Nemotron-H, markers.seq_idx=True) -> prompt-once refused.
    apply_nemotron_h_patches()
    nem = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).float().eval()
    nem.config._attn_implementation = "sdpa"
    plan_nem = smpo_fast_path._resolve_plan(_build_trainer(), nem, prompt_once=True)
    assert plan_nem.use_prompt_once is False

    # Toggle HALO_SMPO_PROMPT_ONCE=0 vs 1 dynamically on the same installed trainer.
    monkeypatch.setenv(SMPO_FAST_PATH_ENV, "1")
    monkeypatch.setenv(SMPO_PROMPT_ONCE_ENV, "0")
    t_toggle = _build_trainer()
    install_smpo_fast_path(t_toggle)
    assert smpo_fast_path._resolve_plan(t_toggle, model_po, prompt_once=False).use_prompt_once is False
    monkeypatch.setenv(SMPO_PROMPT_ONCE_ENV, "1")
    assert smpo_fast_path._resolve_plan(t_toggle, model_po, prompt_once=True).use_prompt_once is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
