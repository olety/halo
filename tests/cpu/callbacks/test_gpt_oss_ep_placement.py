#!/usr/bin/env python
"""CPU and 8-rank Gloo tests for online load- and similarity-balanced GptOss EP expert placement (I-120)."""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from transformers import GptOssConfig, GptOssForCausalLM

from halo.callbacks.factory import build_run_callbacks
from halo.callbacks.gpt_oss_ep_placement import (
    GptOssEPPlacementCallback,
    _solve_min_cost_assignment,
    accumulate_coactivations,
    build_exchange_plan,
    compute_router_similarity,
    install_gptoss_placement_hooks,
    intra_rank_coactivation_sum,
    rank_load_skew,
    rebalance_gptoss_experts,
    restore_canonical_gptoss_experts,
    solve_balanced_expert_placement,
)
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.env import gptoss_ep_placement_enabled
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.param_groups import decay_groups
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import make_parallelism_config


def _tiny_gptoss_model(
    *, num_layers: int = 2, num_experts: int = 8, top_k: int = 2, seed: int = 17
) -> GptOssForCausalLM:
    torch.manual_seed(seed)
    config = GptOssConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=num_experts,
        num_experts_per_tok=top_k,
        sliding_window=4,
        output_router_logits=True,
        router_aux_loss_coef=0.01,
        use_cache=False,
    )
    model = GptOssForCausalLM(config)
    # Bias router logits slightly so experts have realistic non-uniform load counts during calibration.
    with torch.no_grad():
        for layer_idx, layer in enumerate(model.model.layers):
            ramp = torch.linspace(-0.8, 0.8, num_experts)
            layer.mlp.router.bias.copy_(torch.roll(ramp, shifts=-(layer_idx * 2)))
    return model


def _wrap_ep1_layers(model: GptOssForCausalLM) -> None:
    num_experts = model.config.num_local_experts
    ep_cfg = EPConfig(
        ep_size=1,
        stage_world_size=1,
        nvlink_domain_size=1,
        use_grouped_gemm=False,
        experts_fsdp_managed=False,
    )
    ep_cfg.finalize_expert_assignment(num_experts)
    for layer in model.model.layers:
        layer.mlp = EPGptOssMoELayer(layer.mlp, ep_cfg, weights_already_sharded=False)


def _callback_args() -> SimpleNamespace:
    return SimpleNamespace(
        enable_efficiency_metrics=False,
        enable_moe_metrics=False,
        enable_torch_profiler=False,
        router_balancing_rate=1e-3,
        num_full_model_params=None,
        report_mfu_diagnostics=False,
    )


def test_switch_is_off_by_default_and_factory_wiring(monkeypatch):
    monkeypatch.delenv("HALO_GPTOSS_EP_PLACEMENT", raising=False)
    assert gptoss_ep_placement_enabled() is False

    model = _tiny_gptoss_model(num_layers=1, num_experts=4, top_k=2)
    par = make_parallelism_config(world_size=1, gpus_per_node=1)
    train_cfg = SimpleNamespace(logging_steps=1, gradient_accumulation_steps=1)

    off_names = [
        cb.__name__ if isinstance(cb, type) else type(cb).__name__
        for cb in build_run_callbacks(_callback_args(), train_cfg, model, par, balancing_mode="aux_loss")
    ]
    assert "GptOssEPPlacementCallback" not in off_names

    monkeypatch.setenv("HALO_GPTOSS_EP_PLACEMENT", "1")
    assert gptoss_ep_placement_enabled() is True
    on_names = [
        cb.__name__ if isinstance(cb, type) else type(cb).__name__
        for cb in build_run_callbacks(_callback_args(), train_cfg, model, par, balancing_mode="aux_loss")
    ]
    assert "GptOssEPPlacementCallback" in on_names


def test_accumulate_coactivations_exact_across_chunks_and_determinism():
    torch.manual_seed(0)
    num_experts, top_k, num_tokens = 32, 4, 2500
    scores = torch.randn(num_tokens, num_experts)
    experts = scores.topk(top_k, dim=-1).indices

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        mat = accumulate_coactivations(None, experts[:1300], num_experts)
        mat = accumulate_coactivations(mat, experts[1300:], num_experts)
    finally:
        torch.use_deterministic_algorithms(prev_det)

    ref = torch.zeros((num_experts, num_experts), dtype=torch.int64)
    for row in experts.tolist():
        for a in row:
            ref[a, a] += 1
            for b in row:
                if a != b:
                    ref[a, b] += 1
    assert torch.equal(mat, ref)
    assert int(mat.diagonal().sum().item()) == num_tokens * top_k
    assert torch.equal(mat, mat.transpose(0, 1))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_hungarian_matches_bruteforce_minimum_cost(n: int):
    gen = torch.Generator().manual_seed(100 + n)
    for _ in range(5):
        cost = (torch.randn((n, n), generator=gen) * 3.0).tolist()
        assign = _solve_min_cost_assignment(cost)
        assert sorted(assign) == list(range(n))
        got = sum(cost[r][assign[r]] for r in range(n))
        best = min(sum(cost[r][perm[r]] for r in range(n)) for perm in itertools.permutations(range(n)))
        assert abs(got - best) < 1e-9


def test_solver_reduces_skew_packs_coactivations_and_balances_cumulative_memory():
    num_experts, ep_size, num_layers = 32, 8, 24
    # Four-tier skewed expert distribution concentrated by rank (skew_before > 1.7x, solvable to ~1.00x).
    base_counts = (
        [1520, 1480, 1440, 1400, 1360, 1320, 1280, 1240]
        + [1080, 1050, 1020, 990, 960, 930, 900, 870]
        + [760, 740, 720, 700, 680, 660, 640, 620]
        + [480, 460, 440, 420, 400, 380, 360, 340]
    )

    # Build clustered co-activation pairs crossing ranks: (e, (e + 8) % 32) frequently co-activate.
    coact = [[0] * num_experts for _ in range(num_experts)]
    for e in range(num_experts):
        coact[e][e] = base_counts[e]
    for e in range(num_experts):
        partner = (e + 8) % num_experts
        shared = min(base_counts[e], base_counts[partner]) // 3
        coact[e][partner] = shared
        coact[partner][e] = shared

    router_w = torch.randn(num_experts, 64, generator=torch.Generator().manual_seed(7))
    # Reinforce similarity between co-activated partners.
    for e in range(16):
        router_w[e + 8] = router_w[e] + 0.05 * router_w[e + 8]
    router_sim = compute_router_similarity(router_w, num_experts)

    identity = list(range(num_experts))
    skew_before = rank_load_skew(base_counts, identity, ep_size)
    dedup_before = intra_rank_coactivation_sum(coact, identity, ep_size)
    assert skew_before > 1.45

    # Compare pure makespan (zero affinity) vs full I-120 (co-activation + router similarity).
    perm_no_aff, inv_no_aff = solve_balanced_expert_placement(base_counts, ep_size)
    perm_full, inv_full = solve_balanced_expert_placement(coact, ep_size, router_sim=router_sim)
    perm_repeat, inv_repeat = solve_balanced_expert_placement(coact, ep_size, router_sim=router_sim)

    assert perm_full == perm_repeat and inv_full == inv_repeat
    assert sorted(perm_full) == identity and sorted(inv_full) == identity
    for i in range(num_experts):
        assert inv_full[perm_full[i]] == i

    skew_after = rank_load_skew(base_counts, inv_full, ep_size)
    dedup_after = intra_rank_coactivation_sum(coact, inv_full, ep_size)
    dedup_no_aff = intra_rank_coactivation_sum(coact, inv_no_aff, ep_size)
    assert skew_after < 1.02, f"expected near-unit skew, got {skew_after:.4f}x"
    assert dedup_after > dedup_before
    assert dedup_after > dedup_no_aff

    # Also verify extreme single-super-expert Zipf hits the mathematical lower bound (within slack).
    extreme_counts = [int(4000 / ((e + 1) ** 0.72)) for e in range(num_experts)]
    math_lb = (max(extreme_counts) + sum(sorted(extreme_counts)[:3])) / (sum(extreme_counts) / ep_size)
    _, inv_extreme = solve_balanced_expert_placement(extreme_counts, ep_size)
    assert rank_load_skew(extreme_counts, inv_extreme, ep_size) <= math_lb * 1.006

    # Verify hottest-first intra-rank ordering.
    e_local = num_experts // ep_size
    for r in range(ep_size):
        local_counts = [base_counts[inv_full[r * e_local + j]] for j in range(e_local)]
        assert local_counts == sorted(local_counts, reverse=True)

    # Verify Stage 3 cumulative 24-layer memory balance across ranks.
    cum_loads = [0] * ep_size
    for layer_idx in range(num_layers):
        shifted = base_counts[layer_idx % num_experts :] + base_counts[: layer_idx % num_experts]
        solve_balanced_expert_placement(shifted, ep_size, cumulative_rank_loads=cum_loads)
    cum_mean = sum(cum_loads) / ep_size
    cum_skew = max(cum_loads) / cum_mean
    assert cum_skew < 1.005, f"expected 24L cumulative load skew < 1.005x, got {cum_skew:.4f}x"


def test_router_similarity_breaks_ties_when_counts_uniform():
    num_experts, ep_size = 8, 2
    counts = [100] * num_experts
    # Cluster {0, 2, 4, 6} and {1, 3, 5, 7} have high router weight cosine similarity.
    w = torch.zeros(num_experts, 4)
    for e in range(num_experts):
        w[e, e % 2] = 1.0
        w[e, 2 + (e // 4)] = 0.05
    sim = compute_router_similarity(w, num_experts)
    _, inv_perm = solve_balanced_expert_placement(counts, ep_size, router_sim=sim)
    bin0 = set(inv_perm[:4])
    bin1 = set(inv_perm[4:])
    assert bin0 in ({0, 2, 4, 6}, {1, 3, 5, 7})
    assert bin1 in ({0, 2, 4, 6}, {1, 3, 5, 7})


def test_build_exchange_plan_roundtrips_arbitrary_permutation():
    ep_size, num_experts = 8, 32
    e_local = num_experts // ep_size
    inv_old = list(range(num_experts))
    inv_new = [(i * 7 + 3) % num_experts for i in range(num_experts)]

    # Simulate per-rank local buffers holding expert IDs and apply the exchange plan.
    local_old = [inv_old[r * e_local : (r + 1) * e_local] for r in range(ep_size)]
    plans = [build_exchange_plan(inv_old, inv_new, ep_size, r) for r in range(ep_size)]

    sent_buckets: dict[tuple[int, int], list[int]] = {}
    for src_r, (send_order, _, send_splits, _) in enumerate(plans):
        ordered = [local_old[src_r][idx] for idx in send_order]
        off = 0
        for dst_r, cnt in enumerate(send_splits):
            sent_buckets[(src_r, dst_r)] = ordered[off : off + cnt]
            off += cnt

    for dst_r, (_, recv_order, _, recv_splits) in enumerate(plans):
        recvd: list[int] = []
        for src_r, cnt in enumerate(recv_splits):
            chunk = sent_buckets[(src_r, dst_r)]
            assert len(chunk) == cnt
            recvd.extend(chunk)
        local_new = [-1] * e_local
        for val, dst_idx in zip(recvd, recv_order, strict=True):
            local_new[dst_idx] = val
        assert local_new == inv_new[dst_r * e_local : (dst_r + 1) * e_local]


def test_ep1_callback_rebalance_training_parity_and_checkpoint_restore():
    model_ref = _tiny_gptoss_model(num_layers=2, num_experts=8, top_k=2, seed=23)
    model_opt = _tiny_gptoss_model(num_layers=2, num_experts=8, top_k=2, seed=23)
    _wrap_ep1_layers(model_ref)
    _wrap_ep1_layers(model_opt)

    opt_ref = AdamWBF16(
        decay_groups(model_ref.named_parameters(), [], 0.0, keep_empty=True), lr=1e-3, use_triton=False
    )
    opt_opt = AdamWBF16(
        decay_groups(model_opt.named_parameters(), [], 0.0, keep_empty=True), lr=1e-3, use_triton=False
    )

    cb = GptOssEPPlacementCallback(calibration_steps=2)
    args = SimpleNamespace()
    state = SimpleNamespace(global_step=0)
    control = SimpleNamespace(should_save=False)
    cb.on_train_begin(args, state, control, model=model_opt)

    batches = [torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(1000 + s)) for s in range(5)]
    ptr_before: dict[int, int] = {}

    for step_idx, input_ids in enumerate(batches, start=1):
        cb.on_step_begin(args, state, control, model=model_opt, optimizer=opt_opt)
        out_ref = model_ref(input_ids=input_ids, labels=input_ids, output_router_logits=True)
        out_opt = model_opt(input_ids=input_ids, labels=input_ids, output_router_logits=True)

        if step_idx <= 2:
            assert torch.equal(out_ref.loss, out_opt.loss), f"step {step_idx} loss drifted before rebalance"
        else:
            assert torch.allclose(out_ref.loss, out_opt.loss, rtol=1e-5, atol=1e-5), (
                f"step {step_idx} loss mismatch: ref={out_ref.loss.item()} opt={out_opt.loss.item()}"
            )

        out_ref.loss.backward()
        out_opt.loss.backward()

        # Verify router and attention gradients match before stepping.
        for (n_r, p_r), (n_o, p_o) in zip(model_ref.named_parameters(), model_opt.named_parameters(), strict=True):
            assert n_r == n_o
            if "mlp.gate_up_proj" in n_r or "mlp.down_proj" in n_r:
                continue
            assert torch.allclose(p_r.grad, p_o.grad, rtol=1e-4, atol=1e-4), f"step {step_idx} grad mismatch on {n_r}"

        opt_ref.step()
        opt_opt.step()
        opt_ref.zero_grad(set_to_none=True)
        opt_opt.zero_grad(set_to_none=True)

        if step_idx == 2:
            for layer in model_opt.model.layers:
                for _, p in layer.mlp.expert_named_params():
                    ptr_before[id(p)] = p.data_ptr()
                    ptr_before[id(opt_opt.state[p]["exp_avg"])] = opt_opt.state[p]["exp_avg"].data_ptr()
                    ptr_before[id(opt_opt.state[p]["exp_avg_sq"])] = opt_opt.state[p]["exp_avg_sq"].data_ptr()

        state.global_step = step_idx
        cb.on_step_end(args, state, control, model=model_opt, optimizer=opt_opt)

        if step_idx == 2:
            assert cb.last_summary is not None
            assert cb.last_summary["layers_rebalanced"] == 2
            # Verify in-place exchange preserved every parameter and optimizer state pointer.
            for layer in model_opt.model.layers:
                for _, p in layer.mlp.expert_named_params():
                    assert p.data_ptr() == ptr_before[id(p)]
                    assert opt_opt.state[p]["exp_avg"].data_ptr() == ptr_before[id(opt_opt.state[p]["exp_avg"])]
                    assert opt_opt.state[p]["exp_avg_sq"].data_ptr() == ptr_before[id(opt_opt.state[p]["exp_avg_sq"])]

            # Verify mid-training gathered expert export un-permutes back to canonical logical order.
            for l_ref, l_opt in zip(model_ref.model.layers, model_opt.model.layers, strict=True):
                sd_ref = l_ref.mlp.gather_expert_state_dict()
                sd_opt = l_opt.mlp.gather_expert_state_dict()
                assert set(sd_ref) == set(sd_opt)
                for k in sd_ref:
                    assert torch.equal(sd_ref[k], sd_opt[k]), f"gathered export mismatch on {k}"

        if step_idx == 3:
            # Verify mid-run checkpoint save restores identity and next step re-applies placement.
            control.should_save = True
            cb.on_step_end(args, state, control, model=model_opt, optimizer=opt_opt)
            control.should_save = False
            for l_ref, l_opt in zip(model_ref.model.layers, model_opt.model.layers, strict=True):
                assert torch.allclose(l_ref.mlp.gate_up_proj, l_opt.mlp.gate_up_proj, rtol=1e-5, atol=1e-5)

    cb.on_train_end(args, state, control, model=model_opt, optimizer=opt_opt)
    for l_ref, l_opt in zip(model_ref.model.layers, model_opt.model.layers, strict=True):
        assert torch.allclose(l_ref.mlp.gate_up_proj, l_opt.mlp.gate_up_proj, rtol=1e-5, atol=1e-5)
        assert torch.allclose(l_ref.mlp.down_proj, l_opt.mlp.down_proj, rtol=1e-5, atol=1e-5)


class _GlooAllToAllDispatch(torch.autograd.Function):
    """Exact differentiable CPU/Gloo EP dispatch for testing real 8-rank all-to-all without DeepEP/CUDA."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        ep_size: int,
        ep_rank: int,
        group: dist.ProcessGroup,
    ):
        # Gather every rank's tokens/routing over a dedicated group (like DeepEP's own communicator).
        xs = [torch.empty_like(x) for _ in range(ep_size)]
        idxs = [torch.empty_like(topk_idx) for _ in range(ep_size)]
        wts = [torch.empty_like(topk_weights) for _ in range(ep_size)]
        dist.all_gather(xs, x.contiguous(), group=group)
        dist.all_gather(idxs, topk_idx.contiguous(), group=group)
        dist.all_gather(wts, topk_weights.contiguous(), group=group)
        all_x = torch.cat(xs, dim=0)
        all_idx = torch.cat(idxs, dim=0)
        all_wt = torch.cat(wts, dim=0)
        ctx.ep_size = ep_size
        ctx.ep_rank = ep_rank
        ctx.local_t = x.shape[0]
        ctx.group = group
        return all_x, all_idx, all_wt

    @staticmethod
    def backward(ctx, grad_all_x: torch.Tensor, _grad_idx, grad_all_wt: torch.Tensor):
        dist.all_reduce(grad_all_x, op=dist.ReduceOp.SUM, group=ctx.group)
        dist.all_reduce(grad_all_wt, op=dist.ReduceOp.SUM, group=ctx.group)
        s = ctx.ep_rank * ctx.local_t
        e = s + ctx.local_t
        return grad_all_x[s:e], None, grad_all_wt[s:e], None, None, None


class _GlooCombine(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        local_out: torch.Tensor,
        topk_weights: torch.Tensor,
        ep_size: int,
        ep_rank: int,
        local_t: int,
        group: dist.ProcessGroup,
    ):
        # Accept topk_weights (like DeepEPCombineFunction) so every rank attaches a backward node even at 0 hits.
        _ = topk_weights
        summed = local_out.clone()
        dist.all_reduce(summed, op=dist.ReduceOp.SUM, group=group)
        ctx.ep_size = ep_size
        ctx.ep_rank = ep_rank
        ctx.local_t = local_t
        ctx.group = group
        s = ep_rank * local_t
        return summed[s : s + local_t]

    @staticmethod
    def backward(ctx, grad_local: torch.Tensor):
        parts = [torch.empty_like(grad_local) for _ in range(ctx.ep_size)]
        dist.all_gather(parts, grad_local.contiguous(), group=ctx.group)
        return torch.cat(parts, dim=0), None, None, None, None, None


class _GlooTestDispatcher:
    def __init__(self, ep_size: int, ep_rank: int, e_local: int, group: dist.ProcessGroup):
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.e_local = e_local
        self.group = group
        self.start = ep_rank * e_local
        self.end = self.start + e_local

    def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, *, owner: nn.Module):
        all_x, all_idx, all_wt = _GlooAllToAllDispatch.apply(
            x, topk_idx, topk_weights, self.ep_size, self.ep_rank, self.group
        )
        in_range = (all_idx >= self.start) & (all_idx < self.end)
        local_idx = torch.where(in_range, all_idx - self.start, torch.full_like(all_idx, -1))
        counts = tuple(int((local_idx == j).sum().item()) for j in range(self.e_local))
        return all_x, local_idx, all_wt, x.shape[0], counts

    def combine(self, x: torch.Tensor, topk_weights: torch.Tensor, handle: int, *, owner: nn.Module) -> torch.Tensor:
        return _GlooCombine.apply(x, topk_weights, self.ep_size, self.ep_rank, handle, self.group)


def _ep8_gloo_worker(rank: int) -> None:
    """Real 8-rank Gloo EP8 test: skewed routing -> rebalance_gptoss_experts across 8 ranks (weights + AdamW moments)
    -> exact loss, router/attn grad, gather_expert_state_dict, and canonical restore parity vs unpermuted EP8."""
    ep_size = 8
    num_experts = 32
    e_local = num_experts // ep_size
    top_k = 4

    model_base = _tiny_gptoss_model(num_layers=2, num_experts=num_experts, top_k=top_k, seed=91)
    model_opt = _tiny_gptoss_model(num_layers=2, num_experts=num_experts, top_k=top_k, seed=91)
    # Four-tier router bias (~1.25 sigma vs init logits) -> initial EP8 skew > 1.5x with all ranks active.
    with torch.no_grad():
        skew_bias = torch.tensor([0.05] * 8 + [0.02] * 8 + [-0.02] * 8 + [-0.05] * 8)
        for m in (model_base, model_opt):
            for idx, layer in enumerate(m.model.layers):
                layer.mlp.router.bias.copy_(torch.roll(skew_bias, shifts=idx * 4))

    ep_cfg = EPConfig(
        ep_size=ep_size,
        stage_world_size=ep_size,
        nvlink_domain_size=ep_size,
        use_grouped_gemm=False,
        experts_fsdp_managed=False,
    )
    ep_cfg.finalize_expert_assignment(num_experts)
    disp_group = dist.new_group(list(range(ep_size)))
    with patch("halo.distributed.expert_parallel.moe_layer.layer.DeepEPDispatcher") as mock_disp:
        mock_disp.side_effect = lambda *_a, **_kw: _GlooTestDispatcher(ep_size, rank, e_local, disp_group)
        for m in (model_base, model_opt):
            for layer in m.model.layers:
                layer.mlp = EPGptOssMoELayer(layer.mlp, ep_cfg, weights_already_sharded=False)
                # Defer router grad all-reduce until after backward so CPU autograd branch scheduling cannot
                # interleave router hooks with the blocking Gloo test dispatcher collectives.
                for h in layer.mlp._grad_sync_hooks:
                    h.remove()
                layer.mlp._grad_sync_hooks.clear()

    opt_base = AdamWBF16(
        decay_groups(model_base.named_parameters(), [], 0.0, keep_empty=True), lr=1e-3, use_triton=False
    )
    opt_opt = AdamWBF16(
        decay_groups(model_opt.named_parameters(), [], 0.0, keep_empty=True), lr=1e-3, use_triton=False
    )
    install_gptoss_placement_hooks(model_opt, collect=True)

    base_ep_ids = {id(p) for layer in model_base.model.layers for _, p in layer.mlp.expert_named_params()}
    opt_ep_ids = {id(p) for layer in model_opt.model.layers for _, p in layer.mlp.expert_named_params()}

    for step in range(1, 5):
        g = torch.Generator().manual_seed(500 + step)
        global_ids = torch.randint(0, 64, (ep_size, 32), generator=g)
        local_ids = global_ids[rank : rank + 1]

        out_base = model_base(input_ids=local_ids, labels=local_ids, output_router_logits=True)
        out_opt = model_opt(input_ids=local_ids, labels=local_ids, output_router_logits=True)
        if step <= 2:
            assert torch.equal(out_opt.loss.detach(), out_base.loss.detach()), f"rank {rank} step {step} drifted"
        else:
            assert torch.allclose(out_opt.loss.detach(), out_base.loss.detach(), rtol=1e-5, atol=1e-5), (
                f"rank {rank} step {step}: loss_opt={out_opt.loss.item()} vs base={out_base.loss.item()}"
            )

        out_base.loss.backward()
        out_opt.loss.backward()
        for m, ep_ids in ((model_base, base_ep_ids), (model_opt, opt_ep_ids)):
            for p in m.parameters():
                if p.grad is None:
                    continue
                if id(p) in ep_ids:
                    p.grad.div_(ep_size)
                else:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(ep_size)

        for (nb, pb), (no, po) in zip(model_base.named_parameters(), model_opt.named_parameters(), strict=True):
            assert nb == no
            if id(pb) in base_ep_ids:
                continue
            assert torch.allclose(pb.grad, po.grad, rtol=1e-4, atol=1e-4), f"rank {rank} step {step} grad {nb}"

        opt_base.step()
        opt_opt.step()
        opt_base.zero_grad(set_to_none=True)
        opt_opt.zero_grad(set_to_none=True)

        if step == 2:
            ptrs = {
                id(p): (
                    p.data_ptr(),
                    opt_opt.state[p]["exp_avg"].data_ptr(),
                    opt_opt.state[p]["exp_avg_sq"].data_ptr(),
                )
                for layer in model_opt.model.layers
                for _, p in layer.mlp.expert_named_params()
            }
            summary = rebalance_gptoss_experts(model_opt, optimizer=opt_opt)
            assert summary["layers_rebalanced"] == 2
            assert summary["mean_skew_before"] > 1.5, summary
            assert summary["mean_skew_after"] < 1.25, summary
            assert summary["mean_skew_after"] < summary["mean_skew_before"] * 0.65, summary
            assert summary["cum_skew_after"] < 1.15, summary
            for layer in model_opt.model.layers:
                for _, p in layer.mlp.expert_named_params():
                    assert (
                        p.data_ptr(),
                        opt_opt.state[p]["exp_avg"].data_ptr(),
                        opt_opt.state[p]["exp_avg_sq"].data_ptr(),
                    ) == ptrs[id(p)]

            # Verify mid-run gather_expert_state_dict returns exact canonical logical experts matching base!
            for l_base, l_opt in zip(model_base.model.layers, model_opt.model.layers, strict=True):
                sd_base = l_base.mlp.gather_expert_state_dict()
                sd_opt = l_opt.mlp.gather_expert_state_dict()
                assert set(sd_base) == set(sd_opt)
                for k in sd_base:
                    assert torch.allclose(sd_opt[k], sd_base[k], rtol=1e-5, atol=1e-5), f"gather mismatch on {k}"

    # Restore canonical identity order and verify every rank's weights and optimizer moments match base.
    moved = restore_canonical_gptoss_experts(model_opt, optimizer=opt_opt)
    assert moved == 2
    for idx, (l_base, l_opt) in enumerate(zip(model_base.model.layers, model_opt.model.layers, strict=True)):
        assert torch.allclose(l_opt.mlp.gate_up_proj, l_base.mlp.gate_up_proj, rtol=1e-5, atol=1e-5), (
            f"rank {rank} layer {idx} gate_up_proj max_diff="
            f"{(l_opt.mlp.gate_up_proj - l_base.mlp.gate_up_proj).abs().max().item()}"
        )
        assert torch.allclose(l_opt.mlp.down_proj, l_base.mlp.down_proj, rtol=1e-5, atol=1e-5)
        assert torch.allclose(
            opt_opt.state[l_opt.mlp.gate_up_proj]["exp_avg"],
            opt_base.state[l_base.mlp.gate_up_proj]["exp_avg"],
            rtol=1e-5,
            atol=1e-5,
        )
        assert torch.allclose(
            opt_opt.state[l_opt.mlp.down_proj]["exp_avg_sq"],
            opt_base.state[l_base.mlp.down_proj]["exp_avg_sq"],
            rtol=1e-5,
            atol=1e-5,
        )


def test_ep8_gloo_real_exchange_forward_backward_adamw_and_gather_parity():
    run_gloo_ranks(_ep8_gloo_worker, 8)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
