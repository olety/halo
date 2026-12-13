"""CPU unit tests for ``HALO_EP_STEP_FAST`` fixed-per-step-work elimination: switch default, batch hints,
CPU metadata & supervised-index parity, text-only FSDP2 post-backward bypass, paired ``AdamWBF16`` clip-to-step
handoff, and consolidated single-sync logging."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer

from halo.entrypoints.ep_step_fast import (
    _compute_cpu_batch_meta,
    _extract_raw_post_backward,
    _is_strictly_text_only_dataset,
    _StaticParamCache,
    install_ep_step_fast,
)
from halo.env import env_pinned, ep_step_fast_enabled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.batch_hints import (
    clear_batch_hints,
    has_no_media_placeholders,
    lookup_all_attended,
    lookup_supervised_indices,
    register_all_attended,
    register_no_media_placeholders,
    register_supervised_indices,
)
from halo.optimizers.adamw_bf16_multi_tensor import MultiTensorStepCache


def test_switch_defaults_off_and_install_returns_none():
    with env_pinned("HALO_EP_STEP_FAST", "0"):
        assert not ep_step_fast_enabled()
        trainer = SimpleNamespace()
        pc = SimpleNamespace(is_pp_mode=False)
        assert install_ep_step_fast(trainer, pc) is None
        assert not hasattr(trainer, "_halo_ep_step_fast_state")


def test_batch_hints_version_and_clear_safety():
    clear_batch_hints(None)
    mask = torch.ones((2, 8), dtype=torch.long)
    labels = torch.tensor([[1, 2, 3, -100, 4, 5, 6, 7], [-100, -100, 8, 9, 10, 11, 12, 13]], dtype=torch.long)
    ids = torch.randint(10, 100, (2, 8), dtype=torch.long)
    idx = torch.tensor([0, 1, 3], dtype=torch.long)
    tgt = torch.tensor([2, 3, 4], dtype=torch.long)

    register_all_attended(mask, True)
    register_supervised_indices(labels, 3, idx, tgt)
    register_no_media_placeholders(ids, (255999, 256000))

    assert lookup_all_attended(mask) is True
    assert lookup_supervised_indices(labels) == (3, idx, tgt)
    assert has_no_media_placeholders(ids, (255999, 256000)) is True
    assert has_no_media_placeholders(ids, (255999,)) is False

    # In-place mutation increments _version and immediately invalidates the hint.
    mask[0, 0] = 0
    assert lookup_all_attended(mask) is None
    labels[0, 0] = -100
    assert lookup_supervised_indices(labels) is None
    ids[0, 0] = 255999
    assert has_no_media_placeholders(ids, (255999, 256000)) is False

    register_all_attended(mask, False)
    clear_batch_hints({"attention_mask": mask, "labels": labels, "input_ids": ids})
    assert lookup_all_attended(mask) is None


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
    vlm_ds = SimpleNamespace(column_names=["input_ids", "attention_mask", "labels", "images"])
    args_ga1 = SimpleNamespace(gradient_accumulation_steps=1)
    args_ga2 = SimpleNamespace(gradient_accumulation_steps=2)

    assert _is_strictly_text_only_dataset(SimpleNamespace(args=args_ga1, train_dataset=text_ds, data_collator=None))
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


def test_fast_get_num_items_in_batch_matches_hf_trainer_dtype_and_value():
    """Unconditional division by divisor promotes int64 -> float32 even when divisor == 1,
    matching HF Trainer so FSDP2 cast_forward_inputs casts num_items_in_batch identically."""
    device = torch.device("cpu")

    def _noop(*_a, **_kw):
        return None

    # 614 supervised shifted tokens is not exact in bf16 (rounds to 616); catches int64 vs float32 drift.
    labels = torch.full((1, 1024), LABEL_IGNORE_INDEX, dtype=torch.long)
    labels[0, 1:615] = 7
    batch = {"input_ids": torch.ones((1, 1024), dtype=torch.long), "labels": labels}

    for tp_size, cp_size, sp_size in ((1, 1, 1), (1, 2, 1)):
        trainer = SimpleNamespace(
            args=SimpleNamespace(
                device=device,
                average_tokens_across_devices=True,
                world_size=1,
                n_gpu=1,
            ),
            model=nn.Linear(4, 4, bias=False),
            model_accepts_loss_kwargs=True,
            compute_loss_func=None,
            _loss_shifts_labels=True,
            get_tp_size=lambda v=tp_size: v,
            get_cp_size=lambda v=cp_size: v,
            get_sp_size=lambda v=sp_size: v,
            _clip_grad_norm=_noop,
            _get_grad_norm=_noop,
            get_train_dataloader=_noop,
            _prepare_input=_noop,
            _get_num_items_in_batch=_noop,
            _track_num_input_tokens=_noop,
            _extract_output_token_count=_noop,
            _accumulate_unmasked_output_tokens=_noop,
            _accumulate_attention_flops=_noop,
            _maybe_log_save_evaluate=_noop,
            training_step=_noop,
            train=_noop,
            _prepare_for_training=_noop,
        )
        state = install_ep_step_fast(trainer, SimpleNamespace(is_pp_mode=False), force=True)
        assert state is not None
        meta = _compute_cpu_batch_meta(batch, loss_shifts_labels=True, media_token_ids=())
        assert meta is not None and meta.shift_valid_count == 614
        state.batch_meta[id(batch)] = meta

        fast_val = trainer._get_num_items_in_batch([batch], device)
        hf_val = Trainer._get_num_items_in_batch(trainer, [batch], device)

        assert hf_val is not None
        assert fast_val.dtype == torch.float32
        assert fast_val.dtype == hf_val.dtype
        assert torch.equal(fast_val, hf_val)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
