#!/usr/bin/env python
"""``HALO_EP_ARENA_BOUND`` sizes the first elastic DeepEP arena from the loaded run's real input bound, eliminating
mid-run arena growth and retired buffers while staying strictly off by default."""

from __future__ import annotations

import datetime
import json
import os
from types import SimpleNamespace

import datasets
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep import capacity as capacity_mod
from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend, free_all_ep_buffers
from halo.distributed.expert_parallel.deepep.capacity import (
    arena_capacity,
    capacity_scope,
    ep_dispatch_capacity,
)
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.entrypoints.ep_arena_bound import compute_ep_arena_bound_tokens, install_ep_arena_bound
from halo.entrypoints.smpo_balance import rectangular_bins
from halo.env import EP_ARENA_BOUND_ENV, ep_arena_bound_enabled
from tests.common.gloo import run_gloo_ranks

HIDDEN, TOP_K = 2048, 8
PG_TIMEOUT = datetime.timedelta(seconds=90)


class _FakeBuffer:
    built: list[int] = []
    destroyed: list[int] = []

    def __init__(self, group, *, num_max_tokens_per_rank: int, **kwargs):
        self.capacity = num_max_tokens_per_rank
        _FakeBuffer.built.append(num_max_tokens_per_rank)

    def get_theoretical_num_sms(self, num_experts, num_topk):
        return 24

    def destroy(self) -> None:
        _FakeBuffer.destroyed.append(self.capacity)


class _StubEPLayer(EPMoELayerBase):
    """Minimal ``EPMoELayerBase`` subclass that owns a real ``_ElasticBackend`` without constructing expert weights."""

    def __init__(self, backend: _ElasticBackend, dispatcher: SimpleNamespace):
        nn.Module.__init__(self)
        self.dispatcher = dispatcher
        self.dispatcher.backend = backend

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        return hidden_states


class _StubModel(nn.Module):
    def __init__(self, layers: list[_StubEPLayer]):
        super().__init__()
        self.layers = nn.ModuleList(layers)


def _make_backend_and_model(
    *,
    num_layers: int = 2,
    ep_size: int = 8,
    ep_buffer_backend: str = "elastic",
    spans_domains: bool = False,
    dispatch_group: object | None = None,
) -> tuple[_StubModel, list[_ElasticBackend]]:
    group = object() if dispatch_group is None else dispatch_group
    layers: list[_StubEPLayer] = []
    backends: list[_ElasticBackend] = []
    for _ in range(num_layers):
        dispatcher = SimpleNamespace(
            hidden_dim=HIDDEN,
            dispatch_group=group,
            spans_domains=spans_domains,
            ep_size=ep_size,
            num_experts=128,
            ep_config=SimpleNamespace(expert_tp_size=1, ep_buffer_backend=ep_buffer_backend),
        )
        backend = _ElasticBackend(dispatcher)
        layers.append(_StubEPLayer(backend, dispatcher))
        backends.append(backend)
    return _StubModel(layers), backends


def _make_parallelism(
    *,
    dp_size: int = 1,
    dp_rank: int = 0,
    cp_size: int = 1,
    pp_size: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        data_parallel_size=dp_size,
        cp_size=cp_size,
        is_cp_mode=cp_size > 1,
        is_pp_mode=pp_size > 1,
        get_data_parallel_rank=lambda: dp_rank,
    )


def _make_pref_dataset(rows: list[tuple[int, int, int]]) -> datasets.Dataset:
    return datasets.Dataset.from_dict(
        {
            "prompt_input_ids": [[1] * p for p, _, _ in rows],
            "chosen_input_ids": [[2] * c for _, c, _ in rows],
            "rejected_input_ids": [[3] * r for _, _, r in rows],
        }
    )


def _make_trainer(
    model: nn.Module,
    train_dataset,
    *,
    batch_size: int = 4,
    eval_dataset=None,
    eval_batch_size: int = 2,
    eval_strategy: str = "no",
    sampling: str = "sequential",
    max_steps: int = -1,
    grad_accum: int = 1,
    padding_free: bool = False,
    drop_last: bool = False,
    presharded: bool = False,
    is_vlm: bool = False,
    fast_plan: SimpleNamespace | None = None,
    data_collator=None,
) -> SimpleNamespace:
    trainer = SimpleNamespace(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        is_vlm=is_vlm,
        _dataset_presharded=presharded,
        accelerator=SimpleNamespace(unwrap_model=lambda m: m, split_batches=False, even_batches=True),
        args=SimpleNamespace(
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=eval_batch_size,
            eval_strategy=eval_strategy,
            train_sampling_strategy=sampling,
            group_by_length=False,
            max_steps=max_steps,
            gradient_accumulation_steps=grad_accum,
            padding_free=padding_free,
            dataloader_drop_last=drop_last,
        ),
    )
    if fast_plan is not None:
        trainer._halo_smpo_fast_path_installed = True
        trainer._halo_smpo_fast_plan_cache = {id(model): fast_plan}
    return trainer


def _replay_steps(backends: list[_ElasticBackend], step_needs: list[int]) -> None:
    for needed in step_needs:
        capacity_scope.bump()
        for backend in backends:
            capacity_scope.store(backend._d.dispatch_group, id(backend._d.dispatch_group), TOP_K, needed)
            backend.ensure(needed, TOP_K, deterministic=False)


@pytest.fixture
def patched_deepep(monkeypatch):
    _FakeBuffer.built = []
    _FakeBuffer.destroyed = []
    monkeypatch.setattr(backends_mod, "deep_ep", lambda: SimpleNamespace(ElasticBuffer=_FakeBuffer))
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setattr(backends_mod, "EP_CAPACITY_DEDUP", True)
    monkeypatch.setattr(backends_mod, "has_process_group", lambda: False)
    monkeypatch.setattr(backends_mod, "_deepep_env_configured", True)
    yield
    free_all_ep_buffers()


def test_switch_is_off_by_default_and_leaves_stock_growth_untouched(patched_deepep, monkeypatch):
    monkeypatch.delenv(EP_ARENA_BOUND_ENV, raising=False)
    assert not ep_arena_bound_enabled()

    ds = _make_pref_dataset([(400, 400, 400)] * 4 + [(1000, 1200, 1100)] * 4)
    model, backends = _make_backend_and_model()
    orig_ensures = [b.ensure for b in backends]
    plan = SimpleNamespace(projected=object(), use_padding_free=True, use_gemma4_two_group=False)
    trainer = _make_trainer(model, ds, batch_size=4, fast_plan=plan)

    assert install_ep_arena_bound(trainer, _make_parallelism()) is None
    assert [b.ensure for b in backends] == orig_ensures

    _replay_steps(backends, [6400, 10496])
    assert _FakeBuffer.built == [arena_capacity(6400, spans_domains=False), arena_capacity(10496, spans_domains=False)]


def test_padding_free_smpo_eliminates_late_growth_and_unwraps_after_step_one(patched_deepep, monkeypatch):
    monkeypatch.setenv(EP_ARENA_BOUND_ENV, "1")
    # Step 0: 4 pairs * (2*400 + 400 + 400) = 6,400 tokens/rank.
    # Step 1: 4 pairs * (2*656 + 656 + 656) = 10,496 tokens/rank.
    rows = [(400, 400, 400)] * 4 + [(656, 656, 656)] * 4
    ds = _make_pref_dataset(rows)
    model, backends = _make_backend_and_model(num_layers=3)
    orig_ensures = [b.ensure for b in backends]
    plan = SimpleNamespace(projected=object(), use_padding_free=True, use_gemma4_two_group=False)
    trainer = _make_trainer(model, ds, batch_size=4, max_steps=2, fast_plan=plan)

    bound = install_ep_arena_bound(trainer, _make_parallelism())
    assert bound == 10496
    # Calling install a second time is idempotent.
    assert install_ep_arena_bound(trainer, _make_parallelism()) == 10496

    _replay_steps(backends, [6400, 10496])
    assert _FakeBuffer.built == [10496], "built once at the exact input bound, with zero growth"
    assert backends[0]._arena._retired == []
    assert [b.ensure for b in backends] == orig_ensures, "every layer unwraps itself after step 1"


def test_select_indices_and_max_steps_bound_only_selected_training_rows(patched_deepep, monkeypatch):
    monkeypatch.setenv(EP_ARENA_BOUND_ENV, "1")
    # Row 0..3: 6,400 tokens; Row 4..7: 10,496 tokens; Row 8..11: huge 24,000 tokens (outside select/max_steps).
    full_ds = _make_pref_dataset([(400, 400, 400)] * 4 + [(656, 656, 656)] * 4 + [(1500, 1500, 1500)] * 4)
    # Non-contiguous indices force an Arrow `_indices` indirection table while `_data` keeps all 12 rows.
    selected = full_ds.select([0, 1, 2, 3, 5, 4, 7, 6])
    assert selected._indices is not None and selected._data.num_rows == 12

    model, _ = _make_backend_and_model()
    plan = SimpleNamespace(projected=object(), use_padding_free=True, use_gemma4_two_group=False)

    trainer_selected = _make_trainer(model, selected, batch_size=4, max_steps=2, fast_plan=plan)
    assert compute_ep_arena_bound_tokens(trainer_selected, _make_parallelism()) == 10496

    # On full_ds, max_steps=1 stops after step 0 (6,400); resuming disables the max_steps cap (24,000).
    trainer_capped = _make_trainer(model, full_ds, batch_size=4, max_steps=1, fast_plan=plan)
    assert compute_ep_arena_bound_tokens(trainer_capped, _make_parallelism()) == 6400
    assert (
        compute_ep_arena_bound_tokens(trainer_capped, _make_parallelism(), resume_from_checkpoint="/tmp/ckpt") == 24000
    )


def test_trimmed_padded_stock_padded_cp_prompt_once_and_sft_modes(patched_deepep):
    # Preference modes: pairs of (p=300, c=500, r=200) and (p=700, c=100, r=100).
    # Untrimmed batch width = max(p) + max(c, r) = 700 + 500 = 1200 -> 2*2*1200 = 4800.
    # Trimmed batch width = max(300+500, 700+100) = 800 -> 2*2*800 = 3200.
    # Prompt-once tokens = (300+500+200) + (700+100+100) = 1000 + 900 = 1900.
    ds = _make_pref_dataset([(300, 500, 200), (700, 100, 100)])
    model, _ = _make_backend_and_model()

    stock_trainer = _make_trainer(model, ds, batch_size=2)
    assert compute_ep_arena_bound_tokens(stock_trainer, _make_parallelism()) == 4800
    assert compute_ep_arena_bound_tokens(stock_trainer, _make_parallelism(cp_size=2)) == 2400

    trimmed_plan = SimpleNamespace(projected=object(), use_padding_free=False, use_gemma4_two_group=False)
    trimmed_trainer = _make_trainer(model, ds, batch_size=2, fast_plan=trimmed_plan)
    assert compute_ep_arena_bound_tokens(trimmed_trainer, _make_parallelism()) == 3200

    prompt_once_plan = SimpleNamespace(
        projected=object(), use_padding_free=False, use_prompt_once=True, use_gemma4_two_group=False
    )
    po_trainer = _make_trainer(model, ds, batch_size=2, fast_plan=prompt_once_plan)
    assert compute_ep_arena_bound_tokens(po_trainer, _make_parallelism()) == 1900

    # Generic SFT input_ids: padded with pad_to_multiple_of=64 vs padding_free vs random shuffle.
    sft_ds = datasets.Dataset.from_dict({"input_ids": [[1] * 100, [1] * 300, [1] * 500, [1] * 700]})
    collator = SimpleNamespace(pad_to_multiple_of=64)
    sft_padded = _make_trainer(model, sft_ds, batch_size=2, data_collator=collator)
    # Step 0 max=300 -> 320*2=640; Step 1 max=700 -> 704*2=1408.
    assert compute_ep_arena_bound_tokens(sft_padded, _make_parallelism()) == 1408
    assert compute_ep_arena_bound_tokens(sft_padded, _make_parallelism(cp_size=2)) == 704

    sft_pf_rand = _make_trainer(model, sft_ds, batch_size=2, padding_free=True, sampling="random")
    assert compute_ep_arena_bound_tokens(sft_pf_rand, _make_parallelism()) == 1200


def test_eval_split_counts_only_when_eval_is_enabled(patched_deepep):
    train_ds = _make_pref_dataset([(200, 200, 200)] * 4)
    eval_ds = _make_pref_dataset([(900, 900, 900)] * 2)
    model, _ = _make_backend_and_model()
    plan = SimpleNamespace(projected=object(), use_padding_free=True, use_gemma4_two_group=False)

    # train: 4 * 800 = 3,200; eval: 2 * 3,600 = 7,200.
    no_eval = _make_trainer(model, train_ds, batch_size=4, eval_dataset=eval_ds, eval_strategy="no", fast_plan=plan)
    assert compute_ep_arena_bound_tokens(no_eval, _make_parallelism()) == 3200

    with_eval = _make_trainer(
        model, train_ds, batch_size=4, eval_dataset={"val": eval_ds}, eval_strategy="steps", fast_plan=plan
    )
    assert compute_ep_arena_bound_tokens(with_eval, _make_parallelism()) == 7200


def test_gin_ceiling_clamps_bound_and_oversize_batch_falls_back_to_stock_growth(patched_deepep, monkeypatch):
    monkeypatch.setenv(EP_ARENA_BOUND_ENV, "1")
    monkeypatch.setattr(capacity_mod, "GIN_MAX_TOKENS_PER_RANK", 8192)
    ds = _make_pref_dataset([(800, 800, 800)] * 4)  # 12,800 tokens/rank > 8,192 Gin ceiling
    model_gin, backends_gin = _make_backend_and_model(spans_domains=True)
    plan = SimpleNamespace(projected=object(), use_padding_free=True, use_gemma4_two_group=False)
    trainer_gin = _make_trainer(model_gin, ds, batch_size=4, fast_plan=plan)

    assert install_ep_arena_bound(trainer_gin, _make_parallelism()) == 8192
    _replay_steps(backends_gin, [4096])
    assert _FakeBuffer.built == [8192]

    # Intra-node unexpected batch exceeding bound_capacity falls back cleanly to stock arena_capacity.
    _FakeBuffer.built = []
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    small_ds = _make_pref_dataset([(200, 200, 200)] * 4)  # bound = 3,200 -> 3,328
    model, backends = _make_backend_and_model(spans_domains=False)
    trainer = _make_trainer(model, small_ds, batch_size=4, fast_plan=plan)
    assert install_ep_arena_bound(trainer, _make_parallelism()) == ep_dispatch_capacity(3200)
    _replay_steps(backends, [2048, 6144])
    assert _FakeBuffer.built == [ep_dispatch_capacity(3200), arena_capacity(6144, spans_domains=False)]


def test_unbounded_legacy_vlm_and_ep1_runs_are_no_ops(patched_deepep, monkeypatch):
    monkeypatch.setenv(EP_ARENA_BOUND_ENV, "1")
    ds = _make_pref_dataset([(400, 400, 400)] * 4)

    class _IterDS(torch.utils.data.IterableDataset):
        def __iter__(self):
            yield {"input_ids": [1, 2, 3]}

    model_legacy, _ = _make_backend_and_model(ep_buffer_backend="legacy")
    assert install_ep_arena_bound(_make_trainer(model_legacy, ds), _make_parallelism()) is None

    model_ep1, _ = _make_backend_and_model(ep_size=1)
    assert install_ep_arena_bound(_make_trainer(model_ep1, ds), _make_parallelism()) is None

    model_ok, _ = _make_backend_and_model()
    assert install_ep_arena_bound(_make_trainer(model_ok, _IterDS()), _make_parallelism()) is None
    assert install_ep_arena_bound(_make_trainer(model_ok, ds, is_vlm=True), _make_parallelism()) is None

    vlm_cols = datasets.Dataset.from_dict({"input_ids": [[1, 2]], "images": [[0]]})
    assert install_ep_arena_bound(_make_trainer(model_ok, vlm_cols), _make_parallelism()) is None


def _gloo_dp_balance_worker(rank: int, tmp_dir: str) -> None:
    """Real 8-rank Gloo verification of Gemma 4 ``HALO_SMPO_DP_BALANCE=1`` exact ``rectangular_bins`` bound:
    step 0 has max bin 5,376 (stock builds 8,192), step 19 spikes to 8,960 (stock grows 8,192 -> 13,568)."""
    world = dist.get_world_size()
    os.environ[EP_ARENA_BOUND_ENV] = "1"
    os.environ["HALO_SMPO_DP_BALANCE"] = "1"

    # Build 25 steps * 8 ranks * 4 pairs = 800 rows.
    # Normal steps: every doc length = 672 -> 8 docs/rank * 672 = 5,376 tokens/rank.
    # Step 19: every doc length = 1,120 -> 8 docs/rank * 1,120 = 8,960 tokens/rank.
    rows: list[tuple[int, int, int]] = []
    for step in range(25):
        doc_len = 1120 if step == 19 else 672
        p_len = doc_len // 2
        c_len = doc_len - p_len
        for _ in range(world * 4):
            rows.append((p_len, c_len, c_len))
    ds = _make_pref_dataset(rows)

    _FakeBuffer.built = []
    backends_mod.deep_ep = lambda: SimpleNamespace(ElasticBuffer=_FakeBuffer)
    backends_mod._Arena._registry = {}
    backends_mod.EP_CAPACITY_DEDUP = True
    backends_mod._deepep_env_configured = True

    model, backends = _make_backend_and_model(num_layers=2, ep_size=world, dispatch_group=dist.group.WORLD)
    plan = SimpleNamespace(projected=object(), use_padding_free=False, use_gemma4_two_group=False)
    trainer = _make_trainer(model, ds, batch_size=4, max_steps=25, fast_plan=plan)
    pc = _make_parallelism(dp_size=world, dp_rank=rank)

    bound = install_ep_arena_bound(trainer, pc)

    # Replay every step's exact rectangular_bins token count on this rank through the real _ElasticBackend.ensure.
    for step in range(25):
        step_rows = rows[step * world * 4 : (step + 1) * world * 4]
        doc_lens = [p + c for p, c, _ in step_rows for _ in range(2)]
        bins = rectangular_bins(doc_lens, world)
        mine = bins[rank]
        my_tokens = len(mine) * max(doc_lens[i] for i in mine)
        capacity_scope.bump()
        for backend in backends:
            # _resolve_capacity runs dist.all_reduce(MAX) across WORLD on CPU (gloo) when patched to cpu tensor.
            cap = torch.tensor([my_tokens], dtype=torch.int64)
            dist.all_reduce(cap, op=dist.ReduceOp.MAX, group=dist.group.WORLD)
            needed = ep_dispatch_capacity(int(cap.item()))
            capacity_scope.store(dist.group.WORLD, id(dist.group.WORLD), TOP_K, needed)
            backend.ensure(my_tokens, TOP_K, deterministic=False)

    # Also test presharded 8-rank gather on the same steps (each rank holds its own 100 rows).
    local_rows = [rows[step * world * 4 + rank * 4 + i] for step in range(25) for i in range(4)]
    presharded_ds = _make_pref_dataset(local_rows)
    presharded_trainer = _make_trainer(
        model, presharded_ds, batch_size=4, max_steps=25, presharded=True, fast_plan=plan
    )
    presharded_bound = compute_ep_arena_bound_tokens(presharded_trainer, pc)

    result = {
        "bound": bound,
        "built": list(_FakeBuffer.built),
        "retired": len(backends[0]._arena._retired),
        "presharded_bound": presharded_bound,
    }
    with open(os.path.join(tmp_dir, f"rank{rank}.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle)


def test_gemma4_dp_balance_eight_rank_gloo_eliminates_step20_growth(tmp_path):
    run_gloo_ranks(_gloo_dp_balance_worker, 8, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(8):
        out = json.loads((tmp_path / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert out["bound"] == 8960, f"rank {rank}: {out}"
        assert out["built"] == [8960], f"rank {rank} grew or mis-sized: {out}"
        assert out["retired"] == 0, f"rank {rank} retired buffers: {out}"
        assert out["presharded_bound"] == 8960, f"rank {rank} presharded: {out}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
