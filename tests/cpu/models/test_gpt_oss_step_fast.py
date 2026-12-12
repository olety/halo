"""CPU unit tests for ``HALO_GPTOSS_FIXED_STEP_FAST`` (I-319): switch default-off, host batch metadata and
supervised-row precomputation, all-attended mask guard, host MoE metrics parity, and consolidated logging."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers.functional import CrossEntropyOutput

from halo.callbacks.moe_metrics import (
    MoEMetricsCallback,
    compute_moe_load_metrics,
    compute_moe_load_metrics_from_host,
)
from halo.entrypoints.gpt_oss_step_fast import (
    _compute_cpu_batch_meta,
    _StaticParamCache,
    install_gptoss_step_fast,
)
from halo.env import gptoss_fixed_step_fast_enabled
from halo.kernels import gpt_oss_block
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy as liger_ce
from halo.models.families import gpt_oss as gpt_oss_fast
from halo.trainers.metrics.world_metrics import WorldMetrics


def test_fixed_step_fast_switch_is_off_by_default_and_install_is_noop(monkeypatch):
    monkeypatch.delenv("HALO_GPTOSS_FIXED_STEP_FAST", raising=False)
    assert gptoss_fixed_step_fast_enabled() is False

    fake_trainer = SimpleNamespace(
        args=SimpleNamespace(device=torch.device("cpu")),
        model=nn.Linear(4, 4),
    )
    assert install_gptoss_step_fast(fake_trainer, SimpleNamespace(pp_size=1)) is None
    assert not hasattr(fake_trainer, "_halo_gptoss_step_fast_state")


def test_compute_cpu_batch_meta_matches_shifted_labels_and_partial_mask():
    input_ids = torch.arange(16, dtype=torch.long).view(2, 8)
    mask = torch.ones((2, 8), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX
    batch = {"input_ids": input_ids, "attention_mask": mask, "labels": labels}

    meta, sup_idx, sup_targets = _compute_cpu_batch_meta(batch, loss_shifts_labels=True)
    assert meta is not None
    assert meta.all_attended is True
    assert meta.attended_count == 16
    assert meta.full_valid_count == 10
    assert meta.shift_valid_count == 10
    assert meta.total_targets == 16
    assert meta.from_shift_labels is False

    shifted = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].reshape(-1)
    expected_idx = (shifted != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).squeeze(1)
    assert sup_idx is not None and torch.equal(sup_idx, expected_idx)
    assert sup_targets is not None and torch.equal(sup_targets, shifted[expected_idx])

    # Partial attention mask must report all_attended=False and exact sum.
    partial_mask = mask.clone()
    partial_mask[1, 6:] = 0
    meta_partial, _, _ = _compute_cpu_batch_meta(
        {"input_ids": input_ids, "attention_mask": partial_mask, "labels": labels},
        loss_shifts_labels=True,
    )
    assert meta_partial is not None
    assert meta_partial.all_attended is False
    assert meta_partial.attended_count == 14


def test_precomputed_supervised_rows_skips_nonzero_and_reconstructs_predictions(monkeypatch):
    monkeypatch.setenv("HALO_GPTOSS_FIXED_STEP_FAST", "1")
    B, S, H = 2, 6, 8
    hidden = torch.randn(B, S, H)
    lm_w = torch.randn(16, H)
    labels = torch.tensor(
        [
            [-100, -100, 3, 4, 5, 6],
            [-100, 1, 2, -100, 7, 8],
        ],
        dtype=torch.long,
    )
    meta, sup_idx, sup_targets = _compute_cpu_batch_meta(
        {"input_ids": torch.zeros_like(labels), "labels": labels},
        loss_shifts_labels=True,
    )
    assert meta is not None and sup_idx is not None and sup_targets is not None

    seen_calls: list[tuple[int, torch.Tensor]] = []

    def fake_liger_ce(*, hidden_states, shift_labels, **kwargs):
        seen_calls.append((hidden_states.shape[0], shift_labels.clone()))
        pred = torch.arange(shift_labels.numel(), dtype=torch.long)
        return CrossEntropyOutput(
            loss=torch.tensor(1.25),
            z_loss=None,
            token_accuracy=torch.tensor(0.5),
            predicted_tokens=pred,
        )

    monkeypatch.setattr(liger_ce, "LigerForCausalLMLoss", fake_liger_ce)

    with liger_ce.precomputed_supervised_rows(labels, sup_idx, sup_targets, meta.total_targets, is_shift_labels=False):
        out = liger_ce.supervised_rows_causal_lm_loss(hidden, lm_w, labels=labels, hidden_size=H)

    assert len(seen_calls) == 1
    assert seen_calls[0][0] == sup_idx.numel()
    assert torch.equal(seen_calls[0][1], sup_targets)
    assert out.predicted_tokens is not None
    assert out.predicted_tokens.shape == (B * S,)
    assert int((out.predicted_tokens != -1).sum().item()) == sup_idx.numel()

    # In-place mutation of labels invalidates version and falls back safely.
    with liger_ce.precomputed_supervised_rows(labels, sup_idx, sup_targets, meta.total_targets, is_shift_labels=False):
        labels[0, 1] = 9
        out2 = liger_ce.supervised_rows_causal_lm_loss(hidden, lm_w, labels=labels, hidden_size=H)
    assert len(seen_calls) == 2
    assert seen_calls[1][0] == sup_idx.numel() + 1
    assert out2.predicted_tokens is not None


def test_step_all_attended_mask_skips_mask_all_check(monkeypatch):
    class _SpyMask(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def all(self, *args, **kwargs):
            raise AssertionError("attention_mask.all() should be bypassed when host metadata proved all_attended")

    mask = _SpyMask(torch.ones((2, 8), dtype=torch.long))

    monkeypatch.setenv("HALO_GPTOSS_FIXED_STEP_FAST", "1")
    with gpt_oss_fast.gptoss_step_all_attended_mask(mask, True):
        ok, cu_q, cu_k, max_q, max_k, key_len = gpt_oss_fast._prepare_attention_geometry(mask, None, 2, 8, {})
    assert (ok, cu_q, cu_k, max_q, max_k, key_len) == (True, None, None, None, None, 8)

    # With switch off, stock mask.all() is invoked.
    monkeypatch.setenv("HALO_GPTOSS_FIXED_STEP_FAST", "0")
    with pytest.raises(AssertionError, match="attention_mask.all"):
        with gpt_oss_fast.gptoss_step_all_attended_mask(mask, True):
            gpt_oss_fast._prepare_attention_geometry(mask, None, 2, 8, {})


def test_compute_moe_load_metrics_from_host_matches_tensor_oracle():
    gen = torch.Generator().manual_seed(1337)
    counts = torch.randint(0, 200, (24, 32), generator=gen).to(torch.float32)
    counts[0, :5] = 0.0
    counts[12, :] = 0.0

    for exclude_last in (False, True):
        ref = compute_moe_load_metrics(counts, exclude_last_slot=exclude_last)
        got = compute_moe_load_metrics_from_host(
            counts.reshape(-1).to(torch.float64).tolist(), 24, 32, exclude_last_slot=exclude_last
        )
        assert set(ref) == set(got)
        for key in ref:
            assert got[key] == pytest.approx(ref[key], abs=1e-6, rel=1e-6), f"mismatch on {key}"


def test_consolidated_logging_folds_world_metrics_with_aux_loss_and_moe_metrics(monkeypatch):
    monkeypatch.setenv("HALO_GPTOSS_FIXED_STEP_FAST", "1")
    model = nn.Linear(4, 4)
    model.config = SimpleNamespace(num_hidden_layers=4, num_local_experts=8)

    wm = WorldMetrics()
    wm.sum("attended_tokens", 1024)
    wm.fraction("mean_token_accuracy", torch.tensor(300.0), torch.tensor(600.0))
    wm.fraction("aux_loss", torch.tensor(0.25), 1)

    moe_cb = MoEMetricsCallback(topk=2, log_every_n_steps=1)
    moe_cb._model_type = "gpt_oss"
    moe_cb._hook_handles = [object()]
    step_counts = torch.arange(1, 33, dtype=torch.float32).view(4, 8)
    moe_cb._fast_step_counts = step_counts
    moe_cb._fast_step_counts_owned = True
    expected_moe = compute_moe_load_metrics(step_counts)

    logged: list[dict[str, float]] = []

    class _FakeTrainer:
        RECORDS_LOSS_METRICS = True

        def __init__(self):
            self.args = SimpleNamespace(
                device=torch.device("cpu"),
                max_grad_norm=1.0,
                include_num_input_tokens_seen="all",
                logging_strategy="steps",
                logging_steps=1,
                logging_first_step=False,
                average_tokens_across_devices=True,
                world_size=1,
                n_gpu=1,
                gradient_accumulation_steps=1,
                logging_nan_inf_filter=False,
            )
            self.model = model
            self.is_deepspeed_enabled = False
            self.model_accepts_loss_kwargs = True
            self.compute_loss_func = None
            self.parallelism_config = SimpleNamespace(pp_size=1, non_dp_replication_factor=1)
            self.state = SimpleNamespace(global_step=1, max_steps=10, num_input_tokens_seen=0, total_flos=0.0)
            self.control = SimpleNamespace(should_log=True, should_evaluate=False, should_save=False)
            self.callback_handler = SimpleNamespace(callbacks=[moe_cb])
            self._loss_metrics = {"train": wm}
            self._metrics = {"train": defaultdict(list)}
            self._total_train_tokens = 0
            self._globalstep_last_logged = 0
            self._total_loss_scalar = 0.0
            self._unsummed_input_tokens = 1024
            self.current_flos = 1000.0
            self._data_wait_seconds = 0.01
            self._local_unmasked_token_accum = None
            self._local_attention_work_accum = None
            self._window_steps_skipped = 0
            self._window_loss_scale = 1.0
            self.accelerator = SimpleNamespace(sync_gradients=True, clip_grad_norm_=lambda p, m: torch.tensor(0.5))

        def _clip_grad_norm(self, m):
            return torch.tensor(0.5)

        def _get_grad_norm(self, m, grad_norm=None):
            return grad_norm

        def get_train_dataloader(self):
            return []

        def _prepare_input(self, d):
            return d

        def _get_num_items_in_batch(self, b, d):
            return torch.tensor(1)

        def _track_num_input_tokens(self, i):
            pass

        def _extract_output_token_count(self, i):
            return None

        def _accumulate_unmasked_output_tokens(self, c):
            pass

        def _accumulate_attention_flops(self, i):
            pass

        def _drain_token_counts(self):
            raise AssertionError("_drain_token_counts should be bypassed during consolidated log")

        def _drain_loss_metrics(self):
            raise AssertionError("_drain_loss_metrics should be bypassed during consolidated log")

        def _get_learning_rate(self):
            return 1e-4

        def log(self, logs, start_time=None):
            moe_cb.on_log(self.args, self.state, self.control, logs=logs)
            logged.append(dict(logs))

        def _maybe_log_save_evaluate(self, *args, **kwargs):
            raise AssertionError("stock _maybe_log_save_evaluate should not run when should_log=True only")

        def training_step(self, m, i, n=None):
            return torch.tensor(1.0)

        def train(self, *args, **kwargs):
            return None

        def _prepare_for_training(self, *args, **kwargs):
            return self.model, []

    trainer = _FakeTrainer()
    state = install_gptoss_step_fast(trainer, trainer.parallelism_config)
    assert state is not None

    # Simulate on_step_end deferring MoE counts, then _maybe_log_save_evaluate running consolidated sync.
    moe_cb.on_step_end(trainer.args, trainer.state, trainer.control)
    assert state.deferred_moe_counts is not None

    tr_loss = torch.tensor(2.5)
    trainer._maybe_log_save_evaluate(tr_loss, torch.tensor(0.75), model, None, 0.1, None, 0.0)

    assert len(logged) == 1
    assert logged[0]["loss"] == pytest.approx(2.5)
    assert logged[0]["grad_norm"] == pytest.approx(0.75)
    assert trainer._metrics["train"]["num_attended_tokens_seen"] == [1024]
    assert trainer._metrics["train"]["mean_token_accuracy"] == [pytest.approx(0.5)]
    assert trainer._metrics["train"]["aux_loss"] == [pytest.approx(0.25)]
    assert trainer.state.num_input_tokens_seen == 1024
    assert float(tr_loss.item()) == 0.0
    for key, val in expected_moe.items():
        assert logged[0][key] == pytest.approx(val, abs=1e-6, rel=1e-6)
    assert moe_cb._fast_run_counts is not None
    assert torch.equal(moe_cb._fast_run_counts, step_counts.to(torch.int64))


def test_static_param_cache_and_step_fast_cuda_symbols():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    model[0].weight.requires_grad_(False)
    trainer = SimpleNamespace(optimizer=None)
    cache = _StaticParamCache()
    p1 = cache.resolve_trainable(trainer, model)
    p2 = cache.resolve_trainable(trainer, model)
    assert p1 is p2
    assert len(p1) == 3

    for symbol in (
        "set_fixed_step_fast_enabled",
        "get_fixed_step_fast_enabled",
        "router_topk_softmax_fwd_e32_kernel",
        "router_topk_softmax_bwd_e32_kernel",
        "moe_sort_scan_checked_kernel",
        "batched_expert_bincount_kernel",
        "batched_expert_bincount",
    ):
        assert symbol in gpt_oss_block._CUDA_SRC


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
