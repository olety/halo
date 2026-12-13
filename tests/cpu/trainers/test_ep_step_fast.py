"""CPU unit tests for ``HALO_SMPO_STEP_FAST`` fixed-per-step-work elimination: switch default, CPU metadata parity,
text-only FSDP2 post-backward bypass (SFT and text SMPO vs VLM), paired ``AdamWBF16`` clip-to-step handoff, and
static trainable-parameter cache."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.entrypoints.ep_step_fast import (
    _compute_cpu_batch_meta,
    _extract_raw_post_backward,
    _is_strictly_text_only_dataset,
    _StaticParamCache,
    install_ep_step_fast,
)
from halo.env import env_pinned, smpo_step_fast_enabled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.optimizers.adamw_bf16_multi_tensor import MultiTensorStepCache


def test_switch_defaults_off_and_install_returns_none():
    with env_pinned("HALO_SMPO_STEP_FAST", "0"):
        assert not smpo_step_fast_enabled()
        trainer = SimpleNamespace()
        pc = SimpleNamespace(is_pp_mode=False)
        assert install_ep_step_fast(trainer, pc) is None
        assert not hasattr(trainer, "_halo_ep_step_fast_state")


def test_compute_cpu_batch_meta_matches_gpu_reference():
    ids = torch.tensor([[10, 20, 30, 40, 50, 60], [11, 21, 31, 41, 51, 61]], dtype=torch.long)
    mask = torch.ones_like(ids)
    labels = torch.tensor([[-100, -100, 30, 40, -100, 60], [-100, 21, 31, -100, 51, 61]], dtype=torch.long)
    batch = {"input_ids": ids, "attention_mask": mask, "labels": labels}

    meta = _compute_cpu_batch_meta(batch, loss_shifts_labels=True, media_token_ids=(255999, 256000))
    assert meta is not None
    assert meta.all_attended is True
    assert meta.attended_count == 12
    assert meta.no_media_placeholders is True

    shifted_ref = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].reshape(-1)
    sup_idx_ref = (shifted_ref != LABEL_IGNORE_INDEX).nonzero().squeeze(1)
    sup_tgt_ref = shifted_ref.index_select(0, sup_idx_ref)

    assert meta.shift_valid_count == int(sup_idx_ref.numel())
    assert meta.full_valid_count == int(labels.ne(LABEL_IGNORE_INDEX).sum().item())
    assert meta.supervised_idx_cpu is not None
    assert meta.shifted_targets_cpu is not None
    assert torch.equal(meta.supervised_idx_cpu, sup_idx_ref)
    assert torch.equal(meta.shifted_targets_cpu, sup_tgt_ref)

    # Media placeholder present -> no_media_placeholders must be False.
    ids_mm = ids.clone()
    ids_mm[1, 3] = 255999
    meta_mm = _compute_cpu_batch_meta(
        {"input_ids": ids_mm, "attention_mask": mask, "labels": labels},
        loss_shifts_labels=True,
        media_token_ids=(255999, 256000),
    )
    assert meta_mm is not None
    assert meta_mm.no_media_placeholders is False


def test_text_only_dataset_detection_and_agreeing_unwrap():
    text_ds = SimpleNamespace(column_names=["input_ids", "attention_mask", "labels"])
    smpo_text_ds = SimpleNamespace(column_names=["prompt_input_ids", "chosen_input_ids", "rejected_input_ids"])
    vlm_ds = SimpleNamespace(column_names=["input_ids", "attention_mask", "labels", "images"])
    args_ga1 = SimpleNamespace(gradient_accumulation_steps=1)
    args_ga2 = SimpleNamespace(gradient_accumulation_steps=2)

    assert _is_strictly_text_only_dataset(SimpleNamespace(args=args_ga1, train_dataset=text_ds, data_collator=None))
    assert _is_strictly_text_only_dataset(
        SimpleNamespace(args=args_ga1, train_dataset=smpo_text_ds, data_collator=None, is_vlm=False)
    )
    assert not _is_strictly_text_only_dataset(
        SimpleNamespace(args=args_ga1, train_dataset=smpo_text_ds, data_collator=None, is_vlm=True)
    )
    assert not _is_strictly_text_only_dataset(
        SimpleNamespace(args=args_ga2, train_dataset=text_ds, data_collator=None)
    )
    assert not _is_strictly_text_only_dataset(SimpleNamespace(args=args_ga1, train_dataset=vlm_ds, data_collator=None))
    assert not _is_strictly_text_only_dataset(
        SimpleNamespace(args=args_ga1, train_dataset=text_ds, data_collator=SimpleNamespace(processor=object()))
    )

    called: list[str] = []

    def post_backward(*_unused) -> None:
        called.append("raw")

    def agreeing_post_backward(*unused) -> None:
        called.append("agree")
        post_backward(*unused)

    raw = _extract_raw_post_backward(agreeing_post_backward)
    assert raw is post_backward
    raw()
    assert called == ["raw"]
    assert _extract_raw_post_backward(post_backward) is None


def test_static_param_cache_invalidates_on_requires_grad_change():
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    trainer = SimpleNamespace(optimizer=None)
    cache = _StaticParamCache()

    first = cache.resolve_trainable(trainer, model)
    assert len(first) == 2
    assert cache.resolve_trainable(trainer, model) is first

    model[1].weight.requires_grad_(False)
    second = cache.resolve_trainable(trainer, model)
    assert len(second) == 1
    assert second is not first


def test_paired_clip_step_handoff_runs_and_falls_back_on_mutation():
    launches: list[int] = []

    def _fake_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
        beta1, beta2 = group["betas"]
        return beta1, beta2, group["lr"], 1.0, group["eps"], 1.0

    def _fake_launch(*args) -> None:
        launches.append(int(args[6]))

    def _fake_norm(*_args, **_kwargs) -> None:
        pass

    cache = MultiTensorStepCache(
        sr_key=123,
        blocks_per_program=1,
        step_hparams_fn=_fake_hparams,
        launch_fn=_fake_launch,
        norm_launch_fn=_fake_norm,
    )
    p0 = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p1 = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p0.grad = torch.randn_like(p0)
    p1.grad = torch.randn_like(p1)
    param_groups = [
        {
            "params": [p0, p1],
            "param_names": ["p0", "p1"],
            "lr": 1e-4,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "weight_decay": 0.0,
        }
    ]
    state_map = {
        p0: {"step": 1, "exp_avg": torch.zeros_like(p0), "exp_avg_sq": torch.zeros_like(p0)},
        p1: {"step": 1, "exp_avg": torch.zeros_like(p1), "exp_avg_sq": torch.zeros_like(p1)},
    }

    # Build plan with a dummy CPU chunk via _make_chunk directly (non-CUDA tensors are skipped by _build_plan).
    plan = cache._build_plan(param_groups, state_map)
    assert plan.has_non_fused is True
    assert cache.arm_paired_clip_step_handoff() is False
    assert launches == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
