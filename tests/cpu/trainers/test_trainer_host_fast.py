"""CPU unit tests for ``HALO_TRAINER_HOST_FAST``: feature parsing, default-off identity, static-param
caching, deferred multi-tensor clipping activation, single-sync logging parity (including non-finite skip guard,
``logging_nan_inf_filter``, zero-kernel SFT metrics, and schema fallback), and CPU batch metadata / Qwen3 stamps."""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import datasets
import pytest
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

import halo.entrypoints.trainer_host_fast as thf
import halo.env as env_mod
import halo.models.exact_chunked_head_loss as head_mod
from halo.callbacks.efficiency import EfficiencyCallback
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.trainer_host_fast import install_trainer_host_fast
from halo.env import (
    TRAINER_HOST_FAST_ENV,
    TRAINER_HOST_FAST_FEATURES,
    env_pinned,
    trainer_host_fast_enabled,
    trainer_host_fast_features,
)
from halo.models.attention.adaptive_causal import HALO_ALL_ATTENDED_KEY
from halo.models.exact_chunked_head_loss import SHIFT_VALID_COUNT_ATTR, install_exact_chunked_head_loss
from halo.models.families.qwen3 import MONOTONIC_POSITIONS_ATTR, UNPADDED_MASK_ATTR
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import word_level_tokenizer


def _make_sft_dataset(num_rows: int = 8, seq_len: int = 16, vocab_size: int = 32) -> datasets.Dataset:
    gen = torch.Generator().manual_seed(123)
    rows = []
    for _ in range(num_rows):
        ids = torch.randint(2, vocab_size, (seq_len,), generator=gen).tolist()
        labels = [-100] * 4 + ids[4:]
        rows.append({"input_ids": ids, "attention_mask": [1] * seq_len, "labels": labels})
    return datasets.Dataset.from_list(rows)


def _collate(features: list[dict]) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([f["input_ids"] for f in features], dtype=torch.long),
        "attention_mask": torch.tensor([f["attention_mask"] for f in features], dtype=torch.long),
        "labels": torch.tensor([f["labels"] for f in features], dtype=torch.long),
    }


def _build_trainer(
    tmp_path,
    *,
    max_steps: int = 4,
    logging_steps: int = 1,
    logging_nan_inf_filter: bool = False,
    bf16: bool = False,
    full_ft: bool = True,
) -> tuple[DistributedSFTTrainer, EfficiencyCallback]:
    torch.manual_seed(7)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            tie_word_embeddings=True,
        )
    )
    if not full_ft:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.model.layers[-1].parameters():
            p.requires_grad_(True)
    tok = word_level_tokenizer(("a", "b", "c"))
    pc = ParallelismConfig(ep_size=1, use_grouped_gemm=False)
    eff_cb = EfficiencyCallback(pc, n_warmup_steps=1, max_seq_len=16)
    cfg = SFTConfig(
        output_dir=str(tmp_path),
        max_steps=max_steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-2,
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=logging_steps,
        logging_first_step=True,
        logging_nan_inf_filter=logging_nan_inf_filter,
        include_num_input_tokens_seen="all",
        report_to="none",
        save_strategy="no",
        eval_strategy="no",
        bf16=bf16,
        use_cpu=True,
        seed=42,
        data_seed=42,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    trainer = DistributedSFTTrainer(
        model=model,
        args=cfg,
        train_dataset=_make_sft_dataset(),
        processing_class=tok,
        data_collator=_collate,
        callbacks=[eff_cb],
        parallelism_config=pc,
    )
    return trainer, eff_cb


def test_env_parsing_modes_and_unknown_warning(monkeypatch, caplog):
    monkeypatch.setattr(env_mod, "_warned_flags", set())
    monkeypatch.delenv(TRAINER_HOST_FAST_ENV, raising=False)
    assert trainer_host_fast_features() == frozenset()
    assert trainer_host_fast_enabled() is False

    for off_val in ("", "0", "false", "OFF"):
        monkeypatch.setenv(TRAINER_HOST_FAST_ENV, off_val)
        assert trainer_host_fast_features() == frozenset()
        assert trainer_host_fast_enabled() is False

    for on_val in ("1", "true", "YES", "all"):
        monkeypatch.setenv(TRAINER_HOST_FAST_ENV, on_val)
        assert trainer_host_fast_features() == TRAINER_HOST_FAST_FEATURES
        assert trainer_host_fast_enabled() is True
        assert trainer_host_fast_enabled("static_params") is True

    monkeypatch.setenv(TRAINER_HOST_FAST_ENV, "static_params, one_sync_logging")
    assert trainer_host_fast_features() == frozenset({"static_params", "one_sync_logging"})
    assert trainer_host_fast_enabled("static_params") is True
    assert trainer_host_fast_enabled("deferred_clip") is False

    monkeypatch.setenv(TRAINER_HOST_FAST_ENV, "static_params,bogus_lever")
    with caplog.at_level(logging.WARNING, logger=env_mod.__name__):
        assert trainer_host_fast_features() == frozenset({"static_params"})
        assert trainer_host_fast_features() == frozenset({"static_params"})
    warnings = [r.getMessage() for r in caplog.records if "bogus_lever" in r.getMessage()]
    assert len(warnings) == 1

    with pytest.raises(ValueError, match="Unknown HALO_TRAINER_HOST_FAST feature"):
        trainer_host_fast_enabled("not_a_feature")


def test_install_off_by_default_is_noop(tmp_path, monkeypatch):
    monkeypatch.delenv(TRAINER_HOST_FAST_ENV, raising=False)
    trainer, _ = _build_trainer(tmp_path / "off")
    orig_train = trainer.train
    orig_step = trainer.training_step
    assert install_trainer_host_fast(trainer, trainer.parallelism_config) is None
    assert trainer.train == orig_train
    assert trainer.training_step == orig_step


def test_deferred_clip_enables_adamw_bf16_multi_tensor_cache():
    p = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "0"), env_pinned(TRAINER_HOST_FAST_ENV, "0"):
        opt_off = AdamWBF16([("w", p)], lr=1e-3)
    assert opt_off._multi_tensor_cache is None

    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "0"), env_pinned(TRAINER_HOST_FAST_ENV, "deferred_clip"):
        opt_on = AdamWBF16([("w", p)], lr=1e-3)
    assert opt_on._multi_tensor_cache is not None


def test_compute_cpu_batch_meta_counts_and_stamps():
    batch = {
        "input_ids": torch.ones((2, 8), dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]]),
        "position_ids": torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 0, 1, 2, 3]]),
        "labels": torch.tensor([[-100, -100, 3, 4, 5, 6, -100, -100], [2, 3, 4, 5, 6, 7, 8, 9]]),
    }
    meta = thf._compute_cpu_batch_meta(batch, loss_shifts_labels=True)
    assert meta is not None
    assert meta.batch_size == 2 and meta.seq_len == 8
    assert meta.attended_count == 14
    assert meta.all_attended is False
    assert meta.monotonic_positions is False
    assert meta.shift_valid_count == 4 + 7
    assert meta.full_valid_count == 4 + 8

    thf._stamp_gpu_batch_meta(batch, meta, loss_shifts_labels=True)
    assert getattr(batch["attention_mask"], UNPADDED_MASK_ATTR) is False
    assert getattr(batch["position_ids"], MONOTONIC_POSITIONS_ATTR) is False
    assert getattr(batch["labels"], SHIFT_VALID_COUNT_ATTR) == 11

    meta_unshifted = thf._compute_cpu_batch_meta(batch, loss_shifts_labels=False)
    assert meta_unshifted is not None
    assert meta_unshifted.shift_valid_count == 12
    assert meta_unshifted.full_valid_count == 12

    all_att = {
        "input_ids": torch.ones((2, 6), dtype=torch.long),
        "attention_mask": torch.ones((2, 6), dtype=torch.long),
        "position_ids": torch.arange(6, dtype=torch.long).unsqueeze(0).expand(2, -1).contiguous(),
        HALO_ALL_ATTENDED_KEY: True,
        "shift_labels": torch.tensor([[1, 2, -100, 4, 5, 6], [-100, -100, 1, 2, 3, 4]]),
    }
    meta_shift = thf._compute_cpu_batch_meta(all_att, loss_shifts_labels=True)
    assert meta_shift is not None
    assert meta_shift.all_attended is True
    assert meta_shift.monotonic_positions is True
    assert meta_shift.attended_count == 12
    assert meta_shift.shift_valid_count == 9
    thf._stamp_gpu_batch_meta(all_att, meta_shift, loss_shifts_labels=True)
    assert getattr(all_att["attention_mask"], UNPADDED_MASK_ATTR) is True
    assert getattr(all_att["position_ids"], MONOTONIC_POSITIONS_ATTR) is True
    assert getattr(all_att["shift_labels"], SHIFT_VALID_COUNT_ATTR) == 9


def test_exact_chunked_head_uses_stamped_shift_valid_count(monkeypatch):
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=True,
        )
    )
    assert install_exact_chunked_head_loss(model) is True
    batch = {
        "input_ids": torch.randint(1, 32, (2, 8), dtype=torch.long),
        "attention_mask": torch.ones((2, 8), dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, -100, -100]]),
    }
    out_base = model(**batch)

    meta = thf._compute_cpu_batch_meta(batch, loss_shifts_labels=True)
    assert meta is not None and meta.shift_valid_count == 11
    thf._stamp_gpu_batch_meta(batch, meta, loss_shifts_labels=True)

    # Verify the stamped path skips AsyncCountBuffer.queue completely.
    def _forbid_queue(self, supervised_mask):
        raise AssertionError("Stamped SHIFT_VALID_COUNT_ATTR should skip AsyncCountBuffer.queue")

    monkeypatch.setattr(head_mod._AsyncCountBuffer, "queue", _forbid_queue)
    out_stamped = model(**batch)
    torch.testing.assert_close(out_stamped.loss, out_base.loss, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_stamped.token_accuracy, out_base.token_accuracy, rtol=0.0, atol=0.0)


def test_fast_get_num_items_in_batch_matches_hf_float32_dtype(tmp_path):
    trainer, _ = _build_trainer(tmp_path / "num_items", max_steps=1)
    batch = {
        "input_ids": torch.ones((2, 8), dtype=torch.long),
        "attention_mask": torch.ones((2, 8), dtype=torch.long),
        "labels": torch.tensor([[-100, 2, 3, 4, 5, 6, 7, 8], [-100, -100, 3, 4, 5, 6, 7, 8]]),
    }
    base_val = trainer._get_num_items_in_batch([batch], torch.device("cpu"))
    assert isinstance(base_val, torch.Tensor) and base_val.dtype == torch.float32

    state = install_trainer_host_fast(trainer, trainer.parallelism_config, features=frozenset({"pinned_async_h2d"}))
    assert state is not None
    meta = thf._compute_cpu_batch_meta(batch, loss_shifts_labels=True)
    assert meta is not None
    state.batch_meta[id(batch)] = meta

    fast_val = trainer._get_num_items_in_batch([batch], torch.device("cpu"))
    assert isinstance(fast_val, torch.Tensor) and fast_val.dtype == base_val.dtype
    torch.testing.assert_close(fast_val, base_val, rtol=0.0, atol=0.0)


def test_static_params_avoids_repeated_tree_walks_and_restores(tmp_path):
    trainer, _ = _build_trainer(tmp_path / "static", max_steps=4)
    install_trainer_host_fast(trainer, trainer.parallelism_config, features=frozenset({"static_params"}))

    orig_train_calls = 0
    orig_model_train = trainer.model.train

    def counting_train(mode: bool = True):
        nonlocal orig_train_calls
        orig_train_calls += 1
        return orig_model_train(mode)

    trainer.model.train = counting_train
    trainer.train()

    # Cached model.train() walks once on step 1 instead of all 4 steps.
    assert orig_train_calls <= 2
    # Restored after train() exits.
    assert trainer.model.train == counting_train


def test_static_params_handles_eval_to_train_transition(tmp_path):
    trainer, _ = _build_trainer(tmp_path / "eval_trans", max_steps=2)
    state = install_trainer_host_fast(trainer, trainer.parallelism_config, features=frozenset({"static_params"}))
    assert state is not None

    saw_eval_restored = []
    orig_step = trainer.training_step

    def step_with_eval(model, inputs, num_items_in_batch=None):
        model.eval()
        assert not model.training
        assert not state.static_cache.train_mode_clean
        model.train()
        assert model.training
        assert state.static_cache.train_mode_clean
        saw_eval_restored.append(True)
        return orig_step(model, inputs, num_items_in_batch)

    trainer.training_step = step_with_eval
    trainer.train()
    assert len(saw_eval_restored) == 2


def test_deferred_sft_token_accuracy_cpu_pack_parity():
    wm = WorldMetrics()
    wm.sum("attended_tokens", 16)
    mock_trainer = SimpleNamespace(
        args=SimpleNamespace(device=torch.device("cpu")),
        RECORDS_LOSS_METRICS=True,
        _pp_runner=None,
        _loss_metrics={"train": wm},
        _unsummed_input_tokens=16,
        _local_unmasked_token_accum=None,
        current_flos=100.0,
        _data_wait_seconds=0.01,
        _local_attention_work_accum=None,
    )
    state = thf._TrainerHostState(mock_trainer, frozenset({"one_sync_logging"}))
    state.sync_buffers = thf._ConsolidatedSyncBuffers(torch.device("cpu"))
    state.fast_token_acc_records = [(torch.tensor(0.75), 8), (torch.tensor(0.25), 4)]
    values, wm_ok = thf._pack_and_sync_logging_scalars(mock_trainer, state, torch.tensor(1.5), torch.tensor(2.0))
    assert wm_ok is True
    assert math.isclose(values[thf._SLOT_WM_ATTENDED], 16.0, rel_tol=1e-7)
    assert math.isclose(values[thf._SLOT_WM_ACC_NUM], 0.75 * 8 + 0.25 * 4, rel_tol=1e-7)
    assert math.isclose(values[thf._SLOT_WM_ACC_DEN], 12.0, rel_tol=1e-7)


@pytest.mark.parametrize(
    "features",
    [
        frozenset({"static_params"}),
        frozenset({"one_sync_logging"}),
        frozenset({"pinned_async_h2d"}),
        TRAINER_HOST_FAST_FEATURES,
    ],
)
@pytest.mark.parametrize("logging_steps", [1, 2])
@pytest.mark.parametrize("nan_filter", [False, True])
def test_end_to_end_cpu_parity_against_base(tmp_path, features, logging_steps, nan_filter):
    base_trainer, _ = _build_trainer(
        tmp_path / "base", max_steps=4, logging_steps=logging_steps, logging_nan_inf_filter=nan_filter
    )
    base_trainer.train()
    base_weights = {n: p.detach().clone() for n, p in base_trainer.model.named_parameters() if p.requires_grad}
    base_logs = [e for e in base_trainer.state.log_history if "loss" in e]

    fast_trainer, _ = _build_trainer(
        tmp_path / "fast", max_steps=4, logging_steps=logging_steps, logging_nan_inf_filter=nan_filter
    )
    install_trainer_host_fast(fast_trainer, fast_trainer.parallelism_config, features=features)
    fast_trainer.train()
    fast_weights = {n: p.detach().clone() for n, p in fast_trainer.model.named_parameters() if p.requires_grad}
    fast_logs = [e for e in fast_trainer.state.log_history if "loss" in e]

    assert fast_trainer.args.logging_nan_inf_filter is nan_filter
    assert len(fast_logs) == len(base_logs)
    for b, f in zip(base_logs, fast_logs, strict=True):
        assert f["step"] == b["step"]
        assert math.isclose(f["loss"], b["loss"], rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(f["grad_norm"], b["grad_norm"], rel_tol=1e-6, abs_tol=1e-6)
        assert f["num_input_tokens_seen"] == b["num_input_tokens_seen"]
        assert f["num_unmasked_output_tokens_seen"] == b["num_unmasked_output_tokens_seen"]
        assert f["num_attended_tokens_seen"] == b["num_attended_tokens_seen"]
        assert math.isclose(f["mean_token_accuracy"], b["mean_token_accuracy"], rel_tol=1e-6, abs_tol=1e-6)

    for name in base_weights:
        torch.testing.assert_close(fast_weights[name], base_weights[name], rtol=0.0, atol=0.0)


def test_one_sync_logging_nonfinite_skip_parity(tmp_path):
    """Injecting NaN grads on step 2 skips step 2 identically under base and ``one_sync_logging``."""

    def _run(use_fast: bool):
        trainer, _ = _build_trainer(tmp_path / ("fast" if use_fast else "base"), max_steps=3, logging_steps=1)
        if use_fast:
            install_trainer_host_fast(trainer, trainer.parallelism_config, features=frozenset({"one_sync_logging"}))
        step_counter = [0]
        orig_step = trainer.training_step

        def inject_nan(model, inputs, num_items_in_batch=None):
            step_counter[0] += 1
            loss = orig_step(model, inputs, num_items_in_batch)
            if step_counter[0] == 2:
                for p in model.parameters():
                    if p.requires_grad and p.grad is not None:
                        p.grad.fill_(float("nan"))
            return loss

        trainer.training_step = inject_nan
        trainer.train()
        logs = [e for e in trainer.state.log_history if "loss" in e]
        weights = {n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}
        return logs, weights, trainer._nonfinite_steps_skipped

    base_logs, base_w, base_skipped = _run(False)
    fast_logs, fast_w, fast_skipped = _run(True)

    assert fast_skipped == base_skipped == 1
    assert len(fast_logs) == len(base_logs) == 3
    assert math.isnan(base_logs[1]["loss"]) and math.isnan(fast_logs[1]["loss"])
    assert base_logs[1]["nonfinite_steps_skipped"] == fast_logs[1]["nonfinite_steps_skipped"] == 1
    assert math.isclose(fast_logs[2]["loss"], base_logs[2]["loss"], rel_tol=1e-6, abs_tol=1e-6)
    for name in base_w:
        torch.testing.assert_close(fast_w[name], base_w[name], rtol=0.0, atol=0.0)


def test_one_sync_logging_falls_back_on_nonstandard_world_metrics(tmp_path):
    trainer, _ = _build_trainer(tmp_path / "extra_wm", max_steps=2, logging_steps=1)
    install_trainer_host_fast(trainer, trainer.parallelism_config, features=frozenset({"one_sync_logging"}))
    orig_compute = trainer.compute_loss

    def compute_with_extra(model, inputs, return_outputs=False, num_items_in_batch=None):
        out = orig_compute(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        trainer._loss_metrics["train"].fraction("aux_loss", torch.tensor(0.25), 1)
        return out

    trainer.compute_loss = compute_with_extra
    trainer.train()
    logs = [e for e in trainer.state.log_history if "loss" in e]
    assert len(logs) == 2
    assert all(math.isclose(e["aux_loss"], 0.25, rel_tol=1e-6) for e in logs)


def test_static_classify_deferred_params_matches_stock(tmp_path):
    trainer, _ = _build_trainer(tmp_path / "classify", max_steps=1, full_ft=False)
    ep_cfg = SimpleNamespace(is_deferred_dp=False, ep_group_size=1)
    base_res = trainer._classify_deferred_params(ep_cfg)

    install_trainer_host_fast(trainer, trainer.parallelism_config, features=frozenset({"static_params"}))
    fast_res = trainer._classify_deferred_params(ep_cfg)

    for b_list, f_list in zip(base_res, fast_res, strict=True):
        assert [id(p) for p in f_list] == [id(p) for p in b_list]


def _gloo_pack_sync_worker(rank: int) -> None:
    wm = WorldMetrics()
    wm.sum("attended_tokens", 100 + 50 * rank)
    wm.fraction("mean_token_accuracy", torch.tensor(20.0 + 10.0 * rank), torch.tensor(40 + 20 * rank))

    mock_trainer = SimpleNamespace(
        args=SimpleNamespace(device=torch.device("cpu")),
        RECORDS_LOSS_METRICS=True,
        _pp_runner=None,
        _loss_metrics={"train": wm},
        _unsummed_input_tokens=torch.tensor(100 + 50 * rank),
        _local_unmasked_token_accum=torch.tensor(80 + 20 * rank),
        current_flos=1000.0 * (rank + 1),
        _data_wait_seconds=0.05 * (rank + 1),
        _local_attention_work_accum=torch.tensor([500.0 * (rank + 1), float(rank + 1)], dtype=torch.float64),
    )
    state = thf._TrainerHostState(mock_trainer, frozenset({"one_sync_logging"}))
    state.sync_buffers = thf._ConsolidatedSyncBuffers(torch.device("cpu"))
    tr_loss = torch.tensor(2.0 + 1.0 * rank, dtype=torch.float32)
    grad_norm = torch.tensor(3.5 + 0.5 * rank, dtype=torch.float32)

    values, wm_ok = thf._pack_and_sync_logging_scalars(mock_trainer, state, tr_loss, grad_norm)
    assert wm_ok is True
    # World-SUM slots [0..8] agree across both ranks.
    assert math.isclose(values[thf._SLOT_TR_LOSS], 5.0, rel_tol=1e-7)
    assert math.isclose(values[thf._SLOT_INPUT_TOKENS], 250.0, rel_tol=1e-7)
    assert math.isclose(values[thf._SLOT_OUTPUT_TOKENS], 180.0, rel_tol=1e-7)
    assert math.isclose(values[thf._SLOT_FLOS], 3000.0, rel_tol=1e-7)
    assert math.isclose(values[thf._SLOT_DATA_WAIT], 0.15, rel_tol=1e-7)
    assert values[thf._SLOT_WM_MISMATCH] == 0.0
    assert math.isclose(values[thf._SLOT_WM_ATTENDED], 250.0, rel_tol=1e-7)
    assert math.isclose(values[thf._SLOT_WM_ACC_NUM], 50.0, rel_tol=1e-7)
    assert math.isclose(values[thf._SLOT_WM_ACC_DEN], 100.0, rel_tol=1e-7)
    # Rank-local tail slots [9..11] stay unreduced per rank.
    assert math.isclose(values[thf._SLOT_GRAD_NORM], 3.5 + 0.5 * rank, rel_tol=1e-7)
    assert math.isclose(values[thf._SLOT_ATTN_FLOPS], 500.0 * (rank + 1), rel_tol=1e-7)
    assert math.isclose(values[thf._SLOT_ATTN_DOCS], float(rank + 1), rel_tol=1e-7)


def test_two_rank_gloo_pack_and_sync_logging_scalars():
    run_gloo_ranks(_gloo_pack_sync_worker, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
