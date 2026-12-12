#!/usr/bin/env python
"""CPU parity and contract tests for HALO_SMPO_FAST_PATH: switch default-off, attention default resolution,
chunked supervised SMPO head kernel (single-chunk retention, multi-chunk recompute, bias, logit_scale, softcap,
LoRA low-rank deltas, empty supervised batches), and full SMPOTrainer forward/backward parity across Nemotron-H,
GptOss, Gemma 4, Cohere2, and Inkling."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.configs.preference import SMPOConfig
from halo.configs.script_arguments import ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints import smpo_fast_path
from halo.entrypoints.model_setup import default_padded_attn_implementation
from halo.entrypoints.smpo_fast_path import (
    SMPO_FAST_PATH_ENV,
    install_smpo_fast_path,
    resolve_smpo_attn_default,
    smpo_fast_path_enabled,
)
from halo.kernels import smpo_head
from halo.kernels.head_logprobs import LowRankDelta
from halo.kernels.smpo_head import chunked_smpo_head_logprobs, gather_unique_rows
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.segment_markers import SegmentMarkers
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

PAD_ID = 0


def _pref_batch(
    vocab_size: int,
    *,
    batch_size: int = 4,
    prompt_lens: tuple[int, ...] = (6, 4, 5, 3),
    chosen_lens: tuple[int, ...] = (7, 5, 6, 3),
    rejected_lens: tuple[int, ...] = (4, 8, 5, 2),
    seed: int = 11,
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
    loss_type: str = "smooth_lower_bound",
    lower_clip_percentile: float | None = None,
    upper_clip_percentile: float | None = None,
    min_log_prob: float | None = None,
    real_pairs: int | None = None,
):
    trainer = smpo_trainer(
        pad_token_id=PAD_ID,
        padding_free=padding_free,
        beta=1.0,
        loss_type=loss_type,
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


def test_switch_is_off_by_default_and_leaves_trainer_untouched(monkeypatch):
    monkeypatch.delenv(SMPO_FAST_PATH_ENV, raising=False)
    assert not smpo_fast_path_enabled()

    trainer = _build_trainer()
    assert "concatenated_forward" not in trainer.__dict__
    assert not install_smpo_fast_path(trainer)
    assert "concatenated_forward" not in trainer.__dict__

    monkeypatch.setenv(SMPO_FAST_PATH_ENV, "0")
    assert not smpo_fast_path_enabled()
    assert not install_smpo_fast_path(trainer)
    assert "concatenated_forward" not in trainer.__dict__


def test_resolve_smpo_attn_default_respects_switch_pins_and_modes(monkeypatch, tmp_path):
    args = SimpleNamespace(reset_sinks=True)
    smpo_cfg = SMPOConfig(output_dir=str(tmp_path), bf16=True, use_cpu=True, report_to="none")
    pc_plain = ParallelismConfig()
    pc_cp = SimpleNamespace(is_cp_mode=True, is_pp_mode=False)
    pc_pp = SimpleNamespace(is_cp_mode=False, is_pp_mode=True)

    # Off: delegates identically to default_padded_attn_implementation.
    monkeypatch.delenv(SMPO_FAST_PATH_ENV, raising=False)
    unpinned = ModelArguments(model_name_or_path="dummy")
    assert resolve_smpo_attn_default(unpinned, smpo_cfg, args, pc_plain, is_vlm=False) == (
        default_padded_attn_implementation(unpinned, sinks_reset=True, context_parallel=False)
    )

    # On + unpinned text non-CP non-PP: resolves varlen flash default (None on non-Blackwell -> FA3/FA2) instead of sdpa.
    monkeypatch.setenv(SMPO_FAST_PATH_ENV, "1")
    monkeypatch.setattr("halo.entrypoints.model_setup.preferred_flash_impl", lambda: "flash_attention_3")
    assert resolve_smpo_attn_default(unpinned, smpo_cfg, args, pc_plain, is_vlm=False) is None

    # On + pinned sdpa (Gemma 4): keeps sdpa pinned.
    pinned_sdpa = ModelArguments(model_name_or_path="dummy", attn_implementation="sdpa")
    assert resolve_smpo_attn_default(pinned_sdpa, smpo_cfg, args, pc_plain, is_vlm=False) == "sdpa"

    # On + VLM / CP / PP: falls back to default_padded_attn_implementation.
    assert resolve_smpo_attn_default(unpinned, smpo_cfg, args, pc_plain, is_vlm=True) == "sdpa"
    assert resolve_smpo_attn_default(unpinned, smpo_cfg, args, pc_cp, is_vlm=False) is None
    assert resolve_smpo_attn_default(unpinned, smpo_cfg, args, pc_pp, is_vlm=False) == "sdpa"


@pytest.mark.parametrize("chunk_rows", [None, 3])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("logit_scale", [None, 0.5])
@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("with_lora", [False, True])
def test_chunked_smpo_head_kernel_matches_reference(chunk_rows, has_bias, logit_scale, softcap, with_lora):
    g = torch.Generator().manual_seed(7)
    n_rows, hidden_dim, vocab_size, rank = 11, 24, 97, 4
    hidden = torch.randn((n_rows, hidden_dim), generator=g, dtype=torch.float32, requires_grad=True)
    weight = torch.randn((vocab_size, hidden_dim), generator=g, dtype=torch.float32, requires_grad=True)
    bias = torch.randn((vocab_size,), generator=g, dtype=torch.float32, requires_grad=True) if has_bias else None
    targets = torch.randint(0, vocab_size, (n_rows,), generator=g, dtype=torch.long)
    grad_out = torch.randn((n_rows,), generator=g, dtype=torch.float32)
    grad_out[2] = 0.0  # exercise zero-grad row path

    if with_lora:
        lora_x = torch.randn((n_rows, hidden_dim), generator=g, dtype=torch.float32, requires_grad=True)
        lora_a = torch.randn((rank, hidden_dim), generator=g, dtype=torch.float32, requires_grad=True)
        lora_b = torch.randn((vocab_size, rank), generator=g, dtype=torch.float32, requires_grad=True)
        scaling = 1.5
    else:
        lora_x = lora_a = lora_b = None
        scaling = 0.0

    # Reference computation
    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True) if bias is not None else None
    lx_ref = lora_x.detach().clone().requires_grad_(True) if with_lora else None
    la_ref = lora_a.detach().clone().requires_grad_(True) if with_lora else None
    lb_ref = lora_b.detach().clone().requires_grad_(True) if with_lora else None

    logits_ref = F.linear(h_ref, w_ref, b_ref)
    if with_lora:
        logits_ref = logits_ref + F.linear(F.linear(lx_ref, la_ref), lb_ref) * scaling
    if logit_scale is not None:
        logits_ref = logits_ref * logit_scale
    if softcap is not None:
        logits_ref = torch.tanh(logits_ref / softcap) * softcap
    logps_ref = F.log_softmax(logits_ref, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    sums_ref = logits_ref.detach().sum(dim=-1)
    (logps_ref * grad_out).sum().backward()

    # Fast chunked SMPO head
    low_rank = [LowRankDelta(lora_x, lora_a, lora_b, scaling)] if with_lora else ()
    logps, sums = chunked_smpo_head_logprobs(
        hidden,
        weight,
        targets,
        bias,
        logit_scale=logit_scale,
        softcap=softcap,
        low_rank=low_rank,
        chunk_rows=chunk_rows,
    )
    (logps * grad_out).sum().backward()

    torch.testing.assert_close(logps, logps_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sums, sums_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad[2], torch.zeros_like(hidden.grad[2]))
    torch.testing.assert_close(weight.grad, w_ref.grad, rtol=1e-5, atol=1e-5)
    if has_bias:
        torch.testing.assert_close(bias.grad, b_ref.grad, rtol=1e-5, atol=1e-5)
    if with_lora:
        torch.testing.assert_close(lora_x.grad, lx_ref.grad, rtol=5e-5, atol=5e-5)
        torch.testing.assert_close(lora_a.grad, la_ref.grad, rtol=5e-5, atol=5e-5)
        torch.testing.assert_close(lora_b.grad, lb_ref.grad, rtol=5e-5, atol=5e-5)


def test_single_chunk_retention_skips_backward_recompute_gemm(monkeypatch):
    calls = 0
    orig = smpo_head._chunk_raw_logits

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(smpo_head, "_chunk_raw_logits", counted)

    h = torch.randn((11, 16), requires_grad=True)
    w = torch.randn((64, 16), requires_grad=True)
    y = torch.randint(0, 64, (11,), dtype=torch.long)

    # Single-chunk training: retains raw logits and runs _chunk_raw_logits once total (zero backward recompute).
    calls = 0
    logps, _ = chunked_smpo_head_logprobs(h, w, y)
    logps.sum().backward()
    assert calls == 1, f"expected 1 GEMM call with single-chunk retention, got {calls}"

    # Multi-chunk training: 4 forward chunks + 4 backward recompute chunks = 8 calls.
    h.grad = w.grad = None
    calls = 0
    logps_m, _ = chunked_smpo_head_logprobs(h, w, y, chunk_rows=3)
    logps_m.sum().backward()
    assert calls == 8, f"expected 8 GEMM calls for 4-chunk recompute, got {calls}"

    # Eval (no grad): does not attach grad_fn and runs 1 forward GEMM.
    calls = 0
    with torch.no_grad():
        logps_eval, _ = chunked_smpo_head_logprobs(h, w, y)
    assert calls == 1 and not logps_eval.requires_grad


def test_chunked_smpo_head_empty_rows_stays_connected_to_autograd():
    hidden = torch.randn((0, 16), requires_grad=True)
    weight = torch.randn((32, 16), requires_grad=True)
    targets = torch.empty((0,), dtype=torch.long)
    logps, sums = chunked_smpo_head_logprobs(hidden, weight, targets)
    assert logps.shape == (0,) and sums.shape == (0,)
    assert logps.requires_grad and not sums.requires_grad
    logps.sum().backward()
    assert hidden.grad is not None and hidden.grad.shape == (0, 16)
    assert weight.grad is not None and torch.equal(weight.grad, torch.zeros_like(weight))


def test_gather_unique_rows_matches_index_select():
    x = torch.randn((10, 8), requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    pos = torch.tensor([1, 4, 7, 9], dtype=torch.long)
    grad_out = torch.randn((4, 8))

    out = gather_unique_rows(x, pos)
    out.backward(grad_out)
    out_ref = x_ref.index_select(0, pos)
    out_ref.backward(grad_out)

    torch.testing.assert_close(out, out_ref)
    torch.testing.assert_close(x.grad, x_ref.grad)


@pytest.mark.parametrize(
    ("family", "padding_free"),
    [
        ("nemotron_h", True),
        ("nemotron_h", False),
        ("gpt_oss", True),
        ("gpt_oss", False),
        ("gemma4_text", False),
        ("cohere2_moe", False),
        ("inkling_text", False),
    ],
)
def test_smpo_fast_path_matches_stock_forward_and_backward(family, padding_free):
    if family == "nemotron_h":
        apply_nemotron_h_patches()
    spec = {**TINY_MOE_FAMILIES, **TINY_DENSE_FAMILIES}[family]
    torch.manual_seed(123)
    model_stock = tiny_family_model(spec).float().eval()
    # Keep dropout off while training gradients flow so stock vs fast path compare deterministically.
    model_stock.config._attn_implementation = "sdpa"
    if hasattr(model_stock.config, "text_config") and model_stock.config.text_config is not None:
        model_stock.config.text_config._attn_implementation = "sdpa"
    model_fast = copy.deepcopy(model_stock)

    vocab_size = getattr(model_stock.config, "unpadded_vocab_size", None) or getattr(
        getattr(model_stock.config, "text_config", model_stock.config), "vocab_size", 64
    )
    batch = _pref_batch(vocab_size)

    trainer_stock = _build_trainer(
        padding_free=padding_free,
        lower_clip_percentile=0.1,
        upper_clip_percentile=0.9,
        min_log_prob=-6.0,
    )
    trainer_fast = _build_trainer(
        padding_free=padding_free,
        lower_clip_percentile=0.1,
        upper_clip_percentile=0.9,
        min_log_prob=-6.0,
    )
    if padding_free:
        markers = SegmentMarkers(seq_idx=(family == "nemotron_h"), cu_seq_lens=False)
        trainer_stock._segment_markers = markers
        trainer_fast._segment_markers = markers
    install_smpo_fast_path(trainer_fast, force=True)

    stock_out = _run_step(trainer_stock, model_stock, batch)
    fast_out = _run_step(trainer_fast, model_fast, batch)
    _compare_steps(stock_out, fast_out, rtol=1e-4, atol=1e-4)


def test_smpo_fast_path_edge_cases_empty_prompt_eval_splits_and_non_contiguous_mask():
    apply_nemotron_h_patches()
    torch.manual_seed(42)
    model_stock = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).float().eval()
    model_stock.config._attn_implementation = "sdpa"
    model_fast = copy.deepcopy(model_stock)
    vocab = model_stock.config.vocab_size

    # Case 1: prompt_len == 0 on row 1, comp_len == 1 on row 3, padding_free=True
    batch_zero_prompt = _pref_batch(
        vocab,
        prompt_lens=(5, 0, 3, 2),
        chosen_lens=(4, 5, 3, 1),
        rejected_lens=(3, 4, 2, 1),
        seed=19,
    )
    for pf in (True, False):
        ts = _build_trainer(padding_free=pf)
        tf = _build_trainer(padding_free=pf)
        ts._segment_markers = SegmentMarkers(seq_idx=True, cu_seq_lens=False)
        tf._segment_markers = SegmentMarkers(seq_idx=True, cu_seq_lens=False)
        install_smpo_fast_path(tf, force=True)
        _compare_steps(_run_step(ts, model_stock, batch_zero_prompt), _run_step(tf, model_fast, batch_zero_prompt))

    # Case 2: eval with real_pairs < num_chosen and real_pairs == 0
    for real_pairs in (2, 0):
        for pf in (True, False):
            ts = _build_trainer(padding_free=pf, real_pairs=real_pairs)
            tf = _build_trainer(padding_free=pf, real_pairs=real_pairs)
            ts._segment_markers = SegmentMarkers(seq_idx=True, cu_seq_lens=False)
            tf._segment_markers = SegmentMarkers(seq_idx=True, cu_seq_lens=False)
            install_smpo_fast_path(tf, force=True)
            with torch.no_grad():
                _compare_steps(
                    _run_step(ts, model_stock, batch_zero_prompt, train_eval="eval"),
                    _run_step(tf, model_fast, batch_zero_prompt, train_eval="eval"),
                )

    # Case 3: non-contiguous synthetic mask (exercises fallback packing + max_pos trimming)
    non_contig = _pref_batch(vocab, seed=23)
    non_contig["prompt_attention_mask"][0, 2] = 0
    non_contig["chosen_attention_mask"][1, 1] = 0
    for pf in (True, False):
        ts = _build_trainer(padding_free=pf)
        tf = _build_trainer(padding_free=pf)
        ts._segment_markers = SegmentMarkers(seq_idx=True, cu_seq_lens=False)
        tf._segment_markers = SegmentMarkers(seq_idx=True, cu_seq_lens=False)
        install_smpo_fast_path(tf, force=True)
        _compare_steps(_run_step(ts, model_stock, non_contig), _run_step(tf, model_fast, non_contig))


def test_smpo_fast_path_lora_on_lm_head_matches_stock():
    torch.manual_seed(99)
    base = tiny_family_model(TINY_MOE_FAMILIES["cohere2_moe"]).float().eval()
    base.config._attn_implementation = "sdpa"
    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["lm_head", "q_proj"], bias="none")
    model_stock = get_peft_model(base, lora_cfg)
    model_fast = copy.deepcopy(model_stock)
    batch = _pref_batch(base.config.vocab_size, seed=31)

    ts = _build_trainer(padding_free=False)
    tf = _build_trainer(padding_free=False)
    install_smpo_fast_path(tf, force=True)
    _compare_steps(_run_step(ts, model_stock, batch), _run_step(tf, model_fast, batch), rtol=1e-4, atol=1e-4)


def test_smpo_fast_path_trims_trailing_pad_and_omits_mask_when_equal_length():
    torch.manual_seed(55)
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).float().eval()
    model.config._attn_implementation = "sdpa"
    vocab = model.config.get_text_config().vocab_size

    # Skewed prompt/completion: max_p=10, max_c=10 -> stock padded width 20, while max_real_len = 12!
    skewed = _pref_batch(
        vocab,
        batch_size=2,
        prompt_lens=(10, 2),
        chosen_lens=(2, 10),
        rejected_lens=(2, 10),
        seed=41,
    )
    captured: list[dict] = []

    def hook(_module, _args, kwargs):
        captured.append(dict(kwargs))

    tf = _build_trainer(padding_free=False)
    install_smpo_fast_path(tf, force=True)
    handle = model.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            tf.concatenated_forward(model, skewed)
    finally:
        handle.remove()

    assert len(captured) == 1
    assert captured[0]["input_ids"].shape == (4, 12), (
        f"expected trimmed width 12, got {captured[0]['input_ids'].shape}"
    )
    # Every row had real length 12, so zero padding remains -> attention_mask omitted!
    assert "attention_mask" not in captured[0]


def test_smpo_fast_path_emits_varlen_and_seq_idx_for_flash_nemotron(monkeypatch):
    apply_nemotron_h_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).float().eval()
    # Pretend flash_attention_3 was resolved so _can_auto_padding_free activates automatically even with padding_free=False.
    model.config._attn_implementation = "flash_attention_3"
    batch = _pref_batch(model.config.vocab_size, seed=77)
    tf = _build_trainer(padding_free=False)
    plan = smpo_fast_path._resolve_plan(tf, model)
    assert plan.use_padding_free is True
    assert plan.markers == SegmentMarkers(seq_idx=True, cu_seq_lens=True)

    packed = smpo_fast_path._pack_padding_free_inputs(
        batch,
        pad_token_id=PAD_ID,
        real_pairs=None,
        markers=plan.markers,
        device=torch.device("cpu"),
    )
    assert packed is not None
    backbone_inputs, sup_positions, sup_targets, _, _, num_chosen, n_chosen_sup = packed
    assert "attention_mask" not in backbone_inputs
    assert set(backbone_inputs) == {
        "input_ids",
        "position_ids",
        "use_cache",
        "seq_idx",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
    }
    assert num_chosen == 4
    assert n_chosen_sup == sum((7, 5, 6, 3))
    assert sup_positions.numel() == sum((7, 5, 6, 3)) + sum((4, 8, 5, 2))
    assert sup_targets.shape == sup_positions.shape


def test_chunked_smpo_head_accumulates_bf16_weight_grad_in_fp32():
    """Multi-chunk bf16 weight gradients accumulate in fp32 so small per-chunk updates do not vanish."""
    n_small = 64
    hidden_vals = torch.full((1 + n_small, 4), 2.0**-9, dtype=torch.bfloat16)
    hidden_vals[0] = 1.0
    targets = torch.zeros((1 + n_small,), dtype=torch.long)

    weight_single = torch.zeros((8, 4), dtype=torch.bfloat16, requires_grad=True)
    logps_single, _ = chunked_smpo_head_logprobs(
        hidden_vals.detach().requires_grad_(True), weight_single, targets, chunk_rows=1 + n_small
    )
    logps_single.sum().backward()

    weight_chunked = torch.zeros((8, 4), dtype=torch.bfloat16, requires_grad=True)
    logps_chunked, _ = chunked_smpo_head_logprobs(
        hidden_vals.detach().requires_grad_(True), weight_chunked, targets, chunk_rows=1
    )
    logps_chunked.sum().backward()

    assert weight_single.grad is not None and weight_chunked.grad is not None
    assert weight_chunked.grad.dtype == torch.bfloat16
    assert torch.allclose(weight_chunked.grad.float(), weight_single.grad.float(), rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_multi_chunk_weight_gradient_rounds_only_after_accumulation(dtype):
    # At equal logits each row contributes +/- half its hidden value; the outer rows cancel exactly.
    hidden = torch.tensor([[8192.0], [1.0], [-8192.0]], dtype=dtype)
    weight = torch.zeros((2, 1), dtype=dtype, requires_grad=True)
    targets = torch.zeros(3, dtype=torch.long)
    logps, _ = chunked_smpo_head_logprobs(hidden, weight, targets, chunk_rows=1)
    logps.sum().backward()
    assert torch.equal(weight.grad, torch.tensor([[0.5], [-0.5]], dtype=dtype))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
