#!/usr/bin/env python
"""CPU and multi-rank Gloo tests for ``HALO_EP_ARENA_BOUND``: switch default-off, exact runtime
input-bound sizing across SMPO and single-sequence layouts, zero mid-run growths, cross-domain Gin
ceiling respect, fallback safety, and no dataset or RNG side effects."""

from __future__ import annotations

import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from datasets import Dataset

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep import capacity as capacity_mod
from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.distributed.expert_parallel.deepep.capacity import arena_capacity, capacity_scope, ep_dispatch_capacity
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.entrypoints.ep_arena_bound import install_ep_arena_bound, resolve_run_token_bound
from halo.env import EP_ARENA_BOUND_ENV, ep_arena_bound_enabled
from tests.common.gloo import run_gloo_ranks

HIDDEN = 2880
TOP_K = 4


class _FakeElasticBuffer:
    built: list[int] = []
    destroyed: int = 0

    def __init__(self, group, *, num_max_tokens_per_rank: int, **kwargs):
        self.capacity = num_max_tokens_per_rank
        _FakeElasticBuffer.built.append(num_max_tokens_per_rank)

    def get_theoretical_num_sms(self, num_experts, num_topk):
        return 24

    def destroy(self):
        _FakeElasticBuffer.destroyed += 1


class _StubEPLayer(EPMoELayerBase):
    """Minimal ``EPMoELayerBase`` subclass carrying one elastic ``DeepEPDispatcher``."""

    def __init__(self, dispatcher):
        nn.Module.__init__(self)
        self.dispatcher = dispatcher

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        return hidden_states


def _make_stub_model(
    *,
    num_layers: int = 4,
    ep_size: int = 8,
    backend_kind: str = "elastic",
    spans_domains: bool = False,
    dispatch_group=None,
) -> tuple[nn.Module, list[_ElasticBackend]]:
    group = dispatch_group if dispatch_group is not None else object()
    layers = nn.ModuleList()
    backends: list[_ElasticBackend] = []
    for _ in range(num_layers):
        ep_cfg = SimpleNamespace(expert_tp_size=1, ep_buffer_backend=backend_kind)
        dispatcher = SimpleNamespace(
            hidden_dim=HIDDEN,
            dispatch_group=group,
            spans_domains=spans_domains,
            ep_size=ep_size,
            num_experts=32,
            ep_config=ep_cfg,
            backend=None,
        )
        if ep_size > 1 and backend_kind != "legacy":
            backend = _ElasticBackend(dispatcher)
            dispatcher.backend = backend
            backends.append(backend)
        elif ep_size > 1 and backend_kind == "legacy":
            dispatcher.backend = SimpleNamespace(ensure=lambda *a, **k: None)
        layers.append(_StubEPLayer(dispatcher))
    model = nn.Module()
    model.layers = layers
    return model, backends


def _make_smpo_dataset(triples: list[tuple[int, int, int]]) -> Dataset:
    return Dataset.from_dict(
        {
            "prompt_input_ids": [[1] * p for p, _, _ in triples],
            "chosen_input_ids": [[2] * c for _, c, _ in triples],
            "rejected_input_ids": [[3] * r for _, _, r in triples],
        }
    )


def _make_trainer(
    model: nn.Module,
    train_dataset,
    *,
    batch_size: int = 4,
    max_steps: int = 100,
    strategy: str = "sequential",
    presharded: bool = True,
    padding_free: bool = False,
    fast_path: bool = True,
    plan_padding_free: bool = True,
    plan_prompt_once: bool = False,
    plan_two_group: bool = False,
    dp_balance: bool = False,
    balance_pairs: bool = False,
    eval_dataset=None,
    eval_strategy: str = "no",
    eval_batch_size: int = 1,
    is_vlm: bool = False,
    dataloader_num_workers: int = 2,
    dataloader_in_order: bool = True,
):
    args = SimpleNamespace(
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        eval_batch_size=eval_batch_size,
        max_steps=max_steps,
        gradient_accumulation_steps=1,
        train_sampling_strategy=strategy,
        padding_free=padding_free,
        dataloader_drop_last=False,
        dataloader_num_workers=dataloader_num_workers,
        dataloader_in_order=dataloader_in_order,
        eval_strategy=eval_strategy,
        eval_on_start=False,
    )
    trainer = SimpleNamespace(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        _dataset_presharded=presharded,
        is_vlm=is_vlm,
        accelerator=SimpleNamespace(split_batches=False, even_batches=True),
    )
    if fast_path:
        trainer._halo_smpo_fast_path_installed = True
        trainer._halo_smpo_fast_plan_cache = {
            (id(model), plan_prompt_once): SimpleNamespace(
                projected=object(),
                use_padding_free=plan_padding_free,
                use_prompt_once=plan_prompt_once,
                use_gemma4_two_group=plan_two_group,
            )
        }

        def _fake_concat_forward(*_a, **_kw):
            return (dp_balance, balance_pairs)

        trainer.concatenated_forward = _fake_concat_forward
    return trainer


def _make_parallelism(*, ep_size: int = 8, dp_size: int = 8, dp_rank: int = 0, cp_size: int = 1, pp_size: int = 1):
    return SimpleNamespace(
        ep_size=ep_size,
        data_parallel_size=dp_size,
        world_size=dp_size * cp_size * pp_size,
        cp_size=cp_size,
        pp_size=pp_size,
        is_cp_mode=cp_size > 1,
        is_pp_mode=pp_size > 1,
        get_data_parallel_rank=lambda: dp_rank,
    )


@pytest.fixture
def patch_fake_deepep(monkeypatch):
    _FakeElasticBuffer.built = []
    _FakeElasticBuffer.destroyed = 0
    monkeypatch.setattr(backends_mod, "deep_ep", lambda: SimpleNamespace(ElasticBuffer=_FakeElasticBuffer))
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setattr(backends_mod, "EP_CAPACITY_DEDUP", True)
    monkeypatch.setattr(backends_mod, "has_process_group", lambda: False)
    monkeypatch.setattr(backends_mod, "_deepep_env_configured", True)
    capacity_scope.clear()
    yield
    backends_mod._Arena._registry.clear()
    capacity_scope.clear()


def _replay_step(backends: list[_ElasticBackend], tokens: int) -> None:
    """One forward across all MoE layers, mimicking ``capacity_scope`` + ``backend.ensure``."""
    needed = ep_dispatch_capacity(tokens)
    capacity_scope.bump()
    group = backends[0]._d.dispatch_group
    capacity_scope.store(group, id(group), TOP_K, needed)
    for backend in backends:
        backend.ensure(tokens, TOP_K, deterministic=False)


def test_env_switch_is_off_by_default_and_noop(monkeypatch, patch_fake_deepep):
    monkeypatch.delenv(EP_ARENA_BOUND_ENV, raising=False)
    assert not ep_arena_bound_enabled()

    model, backends = _make_stub_model()
    ds = _make_smpo_dataset([(400, 400, 400)] * 16 + [(1200, 700, 700)] * 4)
    trainer = _make_trainer(model, ds, batch_size=4, max_steps=5)
    orig_ensures = [b.ensure for b in backends]

    assert install_ep_arena_bound(trainer, _make_parallelism()) is None
    assert [b.ensure for b in backends] == orig_ensures

    # Negative control: off reproduces stock growth from 9,728 -> 15,872 when step 5 spikes.
    _replay_step(backends, 6400)
    _replay_step(backends, 10496)
    assert _FakeElasticBuffer.built == [9728, 15872]


def test_padding_free_smpo_late_spike_eliminates_growth_and_lowers_peak(monkeypatch, patch_fake_deepep, caplog):
    """Reproduces the gpt-oss step-31 spike (6,400 -> 10,496 tokens/rank): base builds 9,728 then grows
    to 15,872 mid-window; HALO_EP_ARENA_BOUND=1 builds once at exact 10,496 with zero growths."""
    monkeypatch.setenv(EP_ARENA_BOUND_ENV, "1")
    # 30 batches of 4 pairs at 1,600 tokens/pair = 6,400 tokens/batch; batch 31 at 2,624/pair = 10,496 tokens.
    triples = [(400, 400, 400)] * (30 * 4) + [(656, 656, 656)] * 4 + [(400, 400, 400)] * (9 * 4)
    ds = _make_smpo_dataset(triples)
    model, backends = _make_stub_model(num_layers=6)
    trainer = _make_trainer(model, ds, batch_size=4, max_steps=40, plan_padding_free=True)

    state = install_ep_arena_bound(trainer, _make_parallelism())
    assert state is not None
    assert state.mode == "padding_free"
    assert state.local_raw_bound == 10496
    assert state.group_bounds == (10496,)
    assert state.wrapped_backends == 6
    assert state.batches_scanned == 40

    # Idempotent: second install wraps zero additional backends.
    state2 = install_ep_arena_bound(trainer, _make_parallelism())
    assert state2 is not None and state2.wrapped_backends == 0

    with caplog.at_level(logging.INFO, logger=backends_mod.__name__):
        for step_idx in range(40):
            batch_tokens = sum(2 * p + c + r for p, c, r in triples[step_idx * 4 : (step_idx + 1) * 4])
            _replay_step(backends, batch_tokens)

    assert _FakeElasticBuffer.built == [10496]
    assert not any("DeepEP arena grew" in rec.message for rec in caplog.records)
    assert backends[0]._arena.capacity == 10496
    assert backends[0]._arena._retired == []
    assert backends[0]._arena._users == 6


def test_random_sampling_uses_order_independent_top_b_bound(monkeypatch, patch_fake_deepep):
    monkeypatch.setenv(EP_ARENA_BOUND_ENV, "1")
    # Four large pairs scattered across the dataset could land in one batch under random shuffling.
    triples = [(100, 100, 100)] * 20
    for idx in (1, 7, 13, 19):
        triples[idx] = (500, 600, 400)  # 2*500 + 600 + 400 = 2000 tokens
    ds = _make_smpo_dataset(triples)
    model, backends = _make_stub_model(num_layers=2)
    trainer = _make_trainer(model, ds, batch_size=4, max_steps=10, strategy="random", plan_padding_free=True)

    state = install_ep_arena_bound(trainer, _make_parallelism())
    assert state is not None
    assert state.mode == "padding_free_top_b"
    assert state.local_raw_bound == 8000
    assert state.group_bounds == (ep_dispatch_capacity(8000),)

    _replay_step(backends, 1600)
    _replay_step(backends, 8000)
    assert _FakeElasticBuffer.built == [ep_dispatch_capacity(8000)]


def test_trimmed_padded_and_stock_padded_and_prompt_once_bounds(monkeypatch, patch_fake_deepep):
    monkeypatch.setenv(EP_ARENA_BOUND_ENV, "1")
    # Pair 0 has long prompt (800) + short comp (100); pair 1 has short prompt (100) + long comp (900).
    # Trimmed padded width = max(900, 1000) = 1000 -> 2*2*1000 = 4000.
    # Stock padded width = max_p(800) + max_c(900) = 1700 -> 2*2*1700 = 6800.
    # Prompt once = (800+100+100) + (100+900+100) = 2100.
    triples = [(800, 100, 100), (100, 900, 100)]
    ds = _make_smpo_dataset(triples)

    m_trim, _ = _make_stub_model(num_layers=1)
    t_trim = _make_trainer(m_trim, ds, batch_size=2, max_steps=1, fast_path=True, plan_padding_free=False)
    assert resolve_run_token_bound(t_trim, _make_parallelism()) == (4000, "trimmed_padded", 1)

    m_stock, _ = _make_stub_model(num_layers=1)
    t_stock = _make_trainer(m_stock, ds, batch_size=2, max_steps=1, fast_path=False, padding_free=False)
    assert resolve_run_token_bound(t_stock, _make_parallelism()) == (6800, "stock_padded", 1)
    # Under CP=4, stock padded width 1700 -> ceil(1700/4) = 425 -> 2*2*425 = 1700.
    assert resolve_run_token_bound(t_stock, _make_parallelism(cp_size=4, dp_size=2)) == (1700, "stock_padded", 1)

    m_po, _ = _make_stub_model(num_layers=1)
    t_po = _make_trainer(m_po, ds, batch_size=2, max_steps=1, fast_path=True, plan_prompt_once=True)
    assert resolve_run_token_bound(t_po, _make_parallelism()) == (2100, "prompt_once", 1)


def test_cross_domain_gin_ceiling_and_unexpected_overflow_fallback(monkeypatch, patch_fake_deepep):
    monkeypatch.setenv(EP_ARENA_BOUND_ENV, "1")
    monkeypatch.setattr(capacity_mod, "GIN_MAX_TOKENS_PER_RANK", 8192)
    triples = [(1200, 1000, 1000)] * 4  # 17,600 tokens > 8,192 Gin ceiling
    ds = _make_smpo_dataset(triples)
    model, backends = _make_stub_model(num_layers=2, spans_domains=True)
    trainer = _make_trainer(model, ds, batch_size=4, max_steps=1, plan_padding_free=True)

    state = install_ep_arena_bound(trainer, _make_parallelism())
    assert state is not None and state.group_bounds == (8192,)

    # Within ceiling: builds at 8,192 (clamped, never triggers oversized dispatch).
    _replay_step(backends, 4096)
    assert _FakeElasticBuffer.built == [8192]

    # Unexpected overflow on an intra-domain arena falls back cleanly to stock arena_capacity growth.
    _FakeElasticBuffer.built = []
    backends_mod._Arena._registry.clear()
    m2, b2 = _make_stub_model(num_layers=2, spans_domains=False)
    t2 = _make_trainer(m2, _make_smpo_dataset([(200, 200, 200)] * 4), batch_size=4, max_steps=1)
    state2 = install_ep_arena_bound(t2, _make_parallelism())
    assert state2 is not None and state2.group_bounds == (ep_dispatch_capacity(3200),)
    _replay_step(b2, 3200)
    _replay_step(b2, 5000)
    assert _FakeElasticBuffer.built == [
        ep_dispatch_capacity(3200),
        arena_capacity(ep_dispatch_capacity(5000), spans_domains=False),
    ]


def test_noop_on_legacy_ep1_vlm_and_dedup_off_per_layer(monkeypatch, patch_fake_deepep):
    monkeypatch.setenv(EP_ARENA_BOUND_ENV, "1")
    ds = _make_smpo_dataset([(400, 400, 400)] * 4)

    m_ep1, _ = _make_stub_model(ep_size=1)
    assert install_ep_arena_bound(_make_trainer(m_ep1, ds), _make_parallelism(ep_size=1)) is None

    m_leg, _ = _make_stub_model(ep_size=8, backend_kind="legacy")
    assert install_ep_arena_bound(_make_trainer(m_leg, ds), _make_parallelism()) is None

    m_vlm, _ = _make_stub_model(ep_size=8)
    assert install_ep_arena_bound(_make_trainer(m_vlm, ds, is_vlm=True), _make_parallelism()) is None

    # EP_CAPACITY_DEDUP=0: every layer gets its own private arena, each sized once to the bound.
    monkeypatch.setattr(backends_mod, "EP_CAPACITY_DEDUP", False)
    m_priv, b_priv = _make_stub_model(num_layers=3)
    ds_priv = _make_smpo_dataset([(300, 300, 300)] * 4 + [(600, 600, 600)] * 4)
    state = install_ep_arena_bound(_make_trainer(m_priv, ds_priv, batch_size=4, max_steps=2), _make_parallelism())
    assert state is not None and state.group_bounds == (ep_dispatch_capacity(9600),)
    for tokens in (4800, 9600):
        capacity_scope.bump()
        for b in b_priv:
            b._resolve_capacity = lambda n, k: ep_dispatch_capacity(n)
            b.ensure(tokens, TOP_K, deterministic=False)
    assert _FakeElasticBuffer.built == [ep_dispatch_capacity(9600)] * 3


def test_non_smpo_input_ids_and_eval_split_included(monkeypatch, patch_fake_deepep):
    monkeypatch.setenv(EP_ARENA_BOUND_ENV, "1")
    train_ds = Dataset.from_dict({"input_ids": [[1] * 500, [1] * 1000, [1] * 600, [1] * 700]})
    eval_ds = Dataset.from_dict({"input_ids": [[1] * 2500, [1] * 2500]})
    model, _ = _make_stub_model(num_layers=1)
    trainer = _make_trainer(
        model,
        train_ds,
        batch_size=2,
        max_steps=2,
        fast_path=False,
        padding_free=False,
        eval_dataset=eval_ds,
        eval_strategy="steps",
        eval_batch_size=2,
    )
    bound, mode, _ = resolve_run_token_bound(trainer, _make_parallelism())
    assert mode == "input_ids_padded"
    # Eval batch is 2 * 2500 = 5000 > train max 2 * 1000 = 2000.
    assert bound == 5000


def _rectangular_bins_reference(lengths: list[int], ranks: int) -> list[list[int]]:
    """Exact replica of Gemma 4's ``smpo_balance.rectangular_bins`` for multi-rank Gloo testing."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    costs = [n * (4096 + n) for n in lengths]

    def fill(cap):
        bins = []
        start = 0
        while start < len(order):
            stop = start + cap // costs[order[start]]
            bins.append(order[start:stop])
            start = stop
        return bins

    lo, hi = max(costs) - 1, len(order) * max(costs)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if len(fill(mid)) <= ranks:
            hi = mid
        else:
            lo = mid
    bins = fill(hi)
    while len(bins) < ranks:
        k = max((j for j, b in enumerate(bins) if len(b) > 1), key=lambda j: len(bins[j]) * costs[bins[j][0]])
        half = len(bins[k]) // 2
        bins[k : k + 1] = [bins[k][:half], bins[k][half:]]
    return bins


def _gloo_worker_multirank_bounds(rank: int, world_size: int) -> None:
    """Runs inside a real 4-rank Gloo process group: tests cross-rank MAX agreement (unequal presharded shards)
    and exact ``trimmed_padded_dp_balance`` (``rectangular_bins``) bound agreement."""
    group = dist.group.WORLD
    _FakeElasticBuffer.built = []
    backends_mod._Arena._registry.clear()
    capacity_scope.clear()

    orig_deep_ep = backends_mod.deep_ep
    orig_configured = backends_mod._deepep_env_configured
    backends_mod.deep_ep = lambda: SimpleNamespace(ElasticBuffer=_FakeElasticBuffer)
    backends_mod._deepep_env_configured = True
    try:
        # 1) Padding-free presharded: rank 3 has a late spike at step 3, and rank 0 has 1 extra trailing row
        #    that equalization must truncate on every rank.
        if rank == 3:
            triples = [(300, 300, 300)] * 4 + [(300, 300, 300)] * 4 + [(700, 700, 700)] * 4
        elif rank == 0:
            triples = [(300, 300, 300)] * 12 + [(2000, 2000, 2000)]  # trailing row past min_len=12!
        else:
            triples = [(300, 300, 300)] * 12
        ds = _make_smpo_dataset(triples)
        model, backends = _make_stub_model(num_layers=2, ep_size=world_size, dispatch_group=group)
        trainer = _make_trainer(model, ds, batch_size=4, max_steps=3, presharded=True, plan_padding_free=True)
        par = _make_parallelism(ep_size=world_size, dp_size=world_size, dp_rank=rank)

        state = install_ep_arena_bound(trainer, par, force=True)
        assert state is not None
        # Rank 3 step 3 = 4 * (1400 + 700 + 700) = 11,200; rank 0's trailing row 12 is truncated out!
        expected_cap = ep_dispatch_capacity(11200)
        assert state.group_bounds == (expected_cap,), f"rank {rank}: {state}"

        # Replay all 3 steps across all 4 ranks with real Gloo all_reduce in _resolve_capacity.
        for step in range(3):
            step_tokens = sum(2 * p + c + r for p, c, r in triples[step * 4 : (step + 1) * 4])
            capacity_scope.bump()
            for backend in backends:
                # Patch collective device to CPU for Gloo _resolve_capacity tensor.
                orig_tensor = torch.tensor

                def _cpu_tensor(data, *a, device=None, **kw):
                    return orig_tensor(data, *a, device="cpu", **kw)

                backends_mod.torch.tensor = _cpu_tensor
                try:
                    backend.ensure(step_tokens, TOP_K, deterministic=False)
                finally:
                    backends_mod.torch.tensor = orig_tensor
        assert _FakeElasticBuffer.built == [expected_cap], f"rank {rank} built {_FakeElasticBuffer.built}"

        # 2) Trimmed-padded + DP balance (rectangular_bins): verifies exact match with live balance_documents.
        fake_balance = ModuleType("halo.entrypoints.smpo_balance")
        fake_balance.rectangular_bins = _rectangular_bins_reference
        prev_mod = sys.modules.get("halo.entrypoints.smpo_balance")
        sys.modules["halo.entrypoints.smpo_balance"] = fake_balance
        try:
            # Step 0: short docs on all ranks; Step 1: long docs on ranks 2 & 3 -> exact balanced peak > step 0.
            triples_bal = [
                (200, 200, 200),
                (200, 200, 200),
                (1200 if rank >= 2 else 300, 800 if rank >= 2 else 300, 700 if rank >= 2 else 300),
                (1100 if rank >= 2 else 300, 900 if rank >= 2 else 300, 600 if rank >= 2 else 300),
            ]
            ds_bal = _make_smpo_dataset(triples_bal)
            m_bal, _ = _make_stub_model(num_layers=1, ep_size=world_size, dispatch_group=group)
            t_bal = _make_trainer(
                m_bal,
                ds_bal,
                batch_size=2,
                max_steps=2,
                presharded=True,
                fast_path=True,
                plan_padding_free=False,
                dp_balance=True,
            )
            bound_bal, mode_bal, scanned_bal = resolve_run_token_bound(t_bal, par)
            assert mode_bal == "trimmed_padded_dp_balance"
            assert scanned_bal == 2
            # Compute expected step-1 balanced peak directly.
            step1_docs = []
            for i in range(2):
                for r in range(world_size):
                    p = (1200 if i == 0 else 1100) if r >= 2 else 300
                    c = (800 if i == 0 else 900) if r >= 2 else 300
                    rj = (700 if i == 0 else 600) if r >= 2 else 300
                    step1_docs.extend((p + c, p + rj))
            bins = _rectangular_bins_reference(step1_docs, world_size)
            expected_peak = max(len(g) * max(step1_docs[idx] for idx in g) for g in bins)
            assert bound_bal == expected_peak, f"rank {rank}: got {bound_bal}, expected {expected_peak}"
        finally:
            if prev_mod is None:
                sys.modules.pop("halo.entrypoints.smpo_balance", None)
            else:
                sys.modules["halo.entrypoints.smpo_balance"] = prev_mod
    finally:
        backends_mod.deep_ep = orig_deep_ep
        backends_mod._deepep_env_configured = orig_configured
        backends_mod._Arena._registry.clear()
        capacity_scope.clear()


def test_multirank_gloo_presharded_and_dp_balance():
    run_gloo_ranks(_gloo_worker_multirank_bounds, 4, 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
