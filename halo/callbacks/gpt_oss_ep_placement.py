"""Online load- and similarity-balanced EP expert placement (I-120) for GptOss layers behind
``HALO_GPTOSS_EP_PLACEMENT`` (default off). Collects exact logical co-activations during warmup steps 1..K,
solves a deterministic 4-stage balanced partition, and exchanges expert weights and optimizer moments in place."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers import TrainerCallback

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.models.families.gpt_oss import GPTOSS_COACT_COLLECTOR_ATTR, GPTOSS_EXPERT_PERM_ATTR
from halo.models.gradient_checkpointing import counts_toward_expert_load
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_DEFAULT_CALIBRATION_STEPS = 3
_DEFAULT_MIN_GAIN_RATIO = 1.005
_DEFAULT_MIN_DEDUP_GAIN = 0.02
_DEFAULT_SIMILARITY_WEIGHT = 0.05
_DEFAULT_MAKESPAN_SLACK = 0.005
_MAX_2OPT_PASSES = 256
_MAX_2FOR2_PASSES = 64
_MAX_AFFINITY_PASSES = 128
# 1024-row chunks keep float32 one-hot matmuls bit-exact even if a caller enables TF32 (exact through 2^11).
_COACT_CHUNK_ROWS = 1024
# Standard per-parameter optimizer state keys carrying tensor shapes identical to the parameter.
_KNOWN_TENSOR_STATE_KEYS = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")

_INV_PERM_CPU_ATTR = "_halo_gptoss_expert_inv_perm_cpu"
_COACT_BUF_ATTR = "_halo_gptoss_coact_buf"
_ORIG_DISPATCH_ATTR = "_halo_gptoss_orig_dispatch"
_ORIG_GATHER_ATTR = "_halo_gptoss_orig_gather_expert_tensors"


@torch.no_grad()
def accumulate_coactivations(
    coact_buf: torch.Tensor | None,
    experts: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Accumulate exact ``[E, E]`` logical expert counts (diagonal) and pairwise token co-activations
    (off-diagonal) on ``experts.device`` without host sync or nondeterministic atomics."""
    device = experts.device
    if coact_buf is None or coact_buf.shape != (num_experts, num_experts) or coact_buf.device != device:
        coact_buf = torch.zeros((num_experts, num_experts), device=device, dtype=torch.int64)
    if experts.numel() == 0:
        return coact_buf

    idx = experts.detach().reshape(-1, experts.shape[-1])
    expert_range = torch.arange(num_experts, device=device, dtype=idx.dtype).view(1, 1, num_experts)
    for start in range(0, idx.shape[0], _COACT_CHUNK_ROWS):
        sub = idx[start : start + _COACT_CHUNK_ROWS]
        mask = (sub.unsqueeze(-1) == expert_range).any(dim=1).to(torch.float32)
        coact_buf.add_((mask.transpose(0, 1) @ mask).round().to(torch.int64))
    return coact_buf


def compute_router_similarity(router_weight: torch.Tensor | None, num_experts: int) -> list[list[float]]:
    """Non-negative cosine similarity ``[E, E]`` of router projection rows (zero diagonal, float64 CPU)."""
    if router_weight is None:
        return [[0.0] * num_experts for _ in range(num_experts)]
    w = to_local(router_weight).detach().to(device="cpu", dtype=torch.float64)
    if w.ndim != 2 or w.shape[0] != num_experts:
        return [[0.0] * num_experts for _ in range(num_experts)]
    norms = w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    unit = w / norms
    sim = (unit @ unit.transpose(0, 1)).clamp(min=0.0)
    sim.fill_diagonal_(0.0)
    return sim.tolist()


def rank_load_skew(counts: Sequence[int], inv_perm: Sequence[int], ep_size: int) -> float:
    """``max_rank_load / mean_rank_load`` for ``inv_perm`` (physical slot -> logical id); ``1.0`` if empty."""
    total = sum(counts)
    if total <= 0 or ep_size <= 1:
        return 1.0
    e_local = len(inv_perm) // ep_size
    loads = [sum(counts[inv_perm[r * e_local + j]] for j in range(e_local)) for r in range(ep_size)]
    mean = total / ep_size
    return max(loads) / mean if mean > 0 else 1.0


def intra_rank_coactivation_sum(coact: Sequence[Sequence[int]], inv_perm: Sequence[int], ep_size: int) -> int:
    """Sum of unordered intra-rank pairwise token co-activations ``A[i][j]`` (``i < j`` on the same rank)."""
    if ep_size <= 1:
        return 0
    e_local = len(inv_perm) // ep_size
    total = 0
    for r in range(ep_size):
        members = inv_perm[r * e_local : (r + 1) * e_local]
        for a in range(e_local):
            ea = members[a]
            row = coact[ea]
            for b in range(a + 1, e_local):
                total += int(row[members[b]])
    return total


def _solve_min_cost_assignment(cost: Sequence[Sequence[float]]) -> list[int]:
    """Exact ``O(N^3)`` Hungarian algorithm returning ``col_for_row`` minimizing ``sum(cost[r][col_for_row[r]])``."""
    n = len(cost)
    if n == 0:
        return []
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    col_for_row = [0] * n
    for j in range(1, n + 1):
        col_for_row[p[j] - 1] = j - 1
    return col_for_row


def _parse_coact_input(
    coact_or_counts: Sequence[int] | Sequence[Sequence[int]] | torch.Tensor,
) -> tuple[list[int], list[list[int]]]:
    """Normalize either a 1D ``[E]`` count sequence or a 2D ``[E, E]`` co-activation matrix."""
    if isinstance(coact_or_counts, torch.Tensor):
        if coact_or_counts.ndim == 1:
            counts = [int(v) for v in coact_or_counts.tolist()]
            n = len(counts)
            return counts, [[0] * n for _ in range(n)]
        if coact_or_counts.ndim == 2:
            raw = coact_or_counts.tolist()
            n = len(raw)
            counts = [int(raw[i][i]) for i in range(n)]
            pairs = [[0 if i == j else int(raw[i][j]) for j in range(n)] for i in range(n)]
            return counts, pairs
        raise ValueError(f"Expected 1D counts or 2D coact matrix, got ndim={coact_or_counts.ndim}")

    seq = list(coact_or_counts)
    if not seq:
        return [], []
    if isinstance(seq[0], Sequence) and not isinstance(seq[0], (str, bytes)):
        n = len(seq)
        counts = [int(seq[i][i]) for i in range(n)]
        pairs = [[0 if i == j else int(seq[i][j]) for j in range(n)] for i in range(n)]
        return counts, pairs
    counts = [int(v) for v in seq]
    n = len(counts)
    return counts, [[0] * n for _ in range(n)]


def _pair_affinity_delta(
    bins: list[list[int]],
    r1: int,
    e_a: int,
    r2: int,
    e_b: int,
    affinity: list[list[float]],
) -> float:
    """Exact change in intra-rank affinity ``sum_r sum_{i<j in S_r} W[i][j]`` from swapping ``e_a`` and ``e_b``."""
    row_a = affinity[e_a]
    row_b = affinity[e_b]
    delta = 0.0
    for x in bins[r1]:
        if x != e_a:
            delta += row_b[x] - row_a[x]
    for y in bins[r2]:
        if y != e_b:
            delta += row_a[y] - row_b[y]
    return delta


def _polish_1for1_makespan(
    bins: list[list[int]],
    loads: list[int],
    counts: list[int],
    affinity: list[list[float]],
) -> None:
    """Deterministic all-pairs 2-opt minimizing ``(max_load, sum_sq_load, -affinity)`` in place."""
    ep_size = len(bins)
    for _ in range(_MAX_2OPT_PASSES):
        max_load = max(loads)
        best_move: tuple[tuple[int, int, float, int, int, int, int], int, int, int, int] | None = None
        for r1 in range(ep_size):
            l1 = loads[r1]
            b1 = bins[r1]
            for r2 in range(r1 + 1, ep_size):
                l2 = loads[r2]
                b2 = bins[r2]
                other_max = max((loads[r] for r in range(ep_size) if r != r1 and r != r2), default=0)
                for idx_a, e_a in enumerate(b1):
                    ca = counts[e_a]
                    for idx_b, e_b in enumerate(b2):
                        cb = counts[e_b]
                        if ca == cb:
                            continue
                        new_l1 = l1 - ca + cb
                        new_l2 = l2 - cb + ca
                        new_max = max(other_max, new_l1, new_l2)
                        if new_max > max_load:
                            continue
                        delta_ss = (new_l1 * new_l1 + new_l2 * new_l2) - (l1 * l1 + l2 * l2)
                        if new_max == max_load and delta_ss >= 0:
                            continue
                        d_aff = _pair_affinity_delta(bins, r1, e_a, r2, e_b, affinity)
                        key = (new_max, delta_ss, -d_aff, r1, r2, e_a, e_b)
                        if best_move is None or key < best_move[0]:
                            best_move = (key, r1, idx_a, r2, idx_b)
        if best_move is None:
            break
        _, r1, idx_a, r2, idx_b = best_move
        e_a = bins[r1][idx_a]
        e_b = bins[r2][idx_b]
        bins[r1][idx_a], bins[r2][idx_b] = e_b, e_a
        loads[r1] += counts[e_b] - counts[e_a]
        loads[r2] += counts[e_a] - counts[e_b]


def _polish_2for2_makespan(
    bins: list[list[int]],
    loads: list[int],
    counts: list[int],
    affinity: list[list[float]],
) -> None:
    """Deterministic 2-for-2 block swaps between the busiest rank and lighter ranks (small ``e_local`` only)."""
    ep_size = len(bins)
    e_local = len(bins[0]) if ep_size else 0
    if e_local < 2 or e_local > 8:
        return
    for _ in range(_MAX_2FOR2_PASSES):
        max_load = max(loads)
        max_r = loads.index(max_load)
        b_max = bins[max_r]
        best_move: tuple[tuple[int, int, int, int, int, int, int], int, int, int, int, int] | None = None
        for r_other in range(ep_size):
            if r_other == max_r or loads[r_other] >= max_load:
                continue
            b_oth = bins[r_other]
            l_oth = loads[r_other]
            other_max = max((loads[r] for r in range(ep_size) if r != max_r and r != r_other), default=0)
            for i1 in range(e_local):
                ea1 = b_max[i1]
                for i2 in range(i1 + 1, e_local):
                    ea2 = b_max[i2]
                    sa = counts[ea1] + counts[ea2]
                    for j1 in range(e_local):
                        eb1 = b_oth[j1]
                        for j2 in range(j1 + 1, e_local):
                            eb2 = b_oth[j2]
                            sb = counts[eb1] + counts[eb2]
                            if sa <= sb:
                                continue
                            new_max_r = max_load - sa + sb
                            new_oth = l_oth + sa - sb
                            new_max = max(other_max, new_max_r, new_oth)
                            if new_max > max_load:
                                continue
                            delta_ss = (new_max_r * new_max_r + new_oth * new_oth) - (
                                max_load * max_load + l_oth * l_oth
                            )
                            if new_max == max_load and delta_ss >= 0:
                                continue
                            key = (new_max, delta_ss, r_other, ea1, ea2, eb1, eb2)
                            if best_move is None or key < best_move[0]:
                                best_move = (key, r_other, i1, i2, j1, j2)
        if best_move is None:
            break
        _, r_other, i1, i2, j1, j2 = best_move
        ea1, ea2 = bins[max_r][i1], bins[max_r][i2]
        eb1, eb2 = bins[r_other][j1], bins[r_other][j2]
        bins[max_r][i1], bins[max_r][i2] = eb1, eb2
        bins[r_other][j1], bins[r_other][j2] = ea1, ea2
        diff = (counts[ea1] + counts[ea2]) - (counts[eb1] + counts[eb2])
        loads[max_r] -= diff
        loads[r_other] += diff
        _polish_1for1_makespan(bins, loads, counts, affinity)


def _pack_affinity_within_makespan(
    bins: list[list[int]],
    loads: list[int],
    counts: list[int],
    affinity: list[list[float]],
    makespan_slack: float,
) -> None:
    """Stage 2: pack co-activated and parameter-similar experts onto the same rank inside a tight makespan cap."""
    ep_size = len(bins)
    if ep_size <= 1 or not any(val > 0.0 for row in affinity for val in row):
        return
    l_star = max(loads)
    l_cap = max(l_star, int(math.floor(l_star * (1.0 + max(0.0, makespan_slack)))))
    mean_load = sum(loads) / ep_size
    min_floor = int(math.floor(mean_load * 0.90))

    for _ in range(_MAX_AFFINITY_PASSES):
        best_swap: tuple[tuple[float, int, int, int, int, int], int, int, int, int] | None = None
        for r1 in range(ep_size):
            l1 = loads[r1]
            b1 = bins[r1]
            for r2 in range(r1 + 1, ep_size):
                l2 = loads[r2]
                b2 = bins[r2]
                for idx_a, e_a in enumerate(b1):
                    ca = counts[e_a]
                    for idx_b, e_b in enumerate(b2):
                        cb = counts[e_b]
                        new_l1 = l1 - ca + cb
                        new_l2 = l2 - cb + ca
                        if new_l1 > l_cap or new_l2 > l_cap:
                            continue
                        if mean_load > 0 and (new_l1 < min_floor or new_l2 < min_floor):
                            continue
                        d_aff = _pair_affinity_delta(bins, r1, e_a, r2, e_b, affinity)
                        if d_aff <= 1e-9:
                            continue
                        delta_ss = (new_l1 * new_l1 + new_l2 * new_l2) - (l1 * l1 + l2 * l2)
                        key = (-d_aff, delta_ss, r1, r2, e_a, e_b)
                        if best_swap is None or key < best_swap[0]:
                            best_swap = (key, r1, idx_a, r2, idx_b)
        if best_swap is None:
            break
        _, r1, idx_a, r2, idx_b = best_swap
        e_a = bins[r1][idx_a]
        e_b = bins[r2][idx_b]
        bins[r1][idx_a], bins[r2][idx_b] = e_b, e_a
        loads[r1] += counts[e_b] - counts[e_a]
        loads[r2] += counts[e_a] - counts[e_b]


def solve_balanced_expert_placement(
    coact_or_counts: Sequence[int] | Sequence[Sequence[int]] | torch.Tensor,
    ep_size: int,
    *,
    router_sim: Sequence[Sequence[float]] | None = None,
    current_inv_perm: Sequence[int] | None = None,
    cumulative_rank_loads: list[int] | None = None,
    similarity_weight: float = _DEFAULT_SIMILARITY_WEIGHT,
    makespan_slack: float = _DEFAULT_MAKESPAN_SLACK,
) -> tuple[list[int], list[int]]:
    """Deterministic 4-stage placement solver returning ``(perm, inv_perm)`` where ``perm[logical] = physical``
    and ``inv_perm[physical] = logical``. Balances busiest-rank makespan, packs co-activated/router-similar
    experts for DeepEP deduplication, balances cross-layer cumulative rank memory, and orders local experts
    hottest-first."""
    counts, pair_coact = _parse_coact_input(coact_or_counts)
    num_experts = len(counts)
    if ep_size < 1 or num_experts == 0 or num_experts % ep_size != 0:
        raise ValueError(f"num_experts ({num_experts}) must be a positive multiple of ep_size ({ep_size})")
    e_local = num_experts // ep_size

    cur_rank: dict[int, int] = {}
    if current_inv_perm is not None:
        if len(current_inv_perm) != num_experts:
            raise ValueError(f"current_inv_perm length {len(current_inv_perm)} != num_experts {num_experts}")
        for phys_slot, log_id in enumerate(current_inv_perm):
            cur_rank[int(log_id)] = phys_slot // e_local
    else:
        for log_id in range(num_experts):
            cur_rank[log_id] = log_id // e_local

    if ep_size == 1:
        inv_perm = sorted(range(num_experts), key=lambda e: (-counts[e], e))
        perm = [0] * num_experts
        for phys, log_id in enumerate(inv_perm):
            perm[log_id] = phys
        if cumulative_rank_loads is not None and len(cumulative_rank_loads) == 1:
            cumulative_rank_loads[0] += sum(counts)
        return perm, inv_perm

    # Effective symmetric affinity combining empirical co-activation with router parameter cosine similarity.
    total_counts = sum(counts)
    affinity = [[0.0] * num_experts for _ in range(num_experts)]
    for i in range(num_experts):
        for j in range(i + 1, num_experts):
            sim_ij = float(router_sim[i][j]) if router_sim is not None else 0.0
            prior = (
                similarity_weight * math.sqrt(float(counts[i] * counts[j])) * max(0.0, sim_ij)
                if total_counts > 0
                else max(0.0, sim_ij)
            )
            w_ij = float(pair_coact[i][j]) + prior
            affinity[i][j] = w_ij
            affinity[j][i] = w_ij

    # Stage 1a: Cardinality-constrained LPT initialization with affinity and current-rank tie-breaks.
    bins: list[list[int]] = [[] for _ in range(ep_size)]
    loads: list[int] = [0] * ep_size
    order = sorted(range(num_experts), key=lambda e: (-counts[e], e))
    for e in order:
        row_aff = affinity[e]
        best_r = min(
            (r for r in range(ep_size) if len(bins[r]) < e_local),
            key=lambda r: (
                loads[r],
                -sum(row_aff[m] for m in bins[r]),
                0 if r == cur_rank[e] else 1,
                r,
            ),
        )
        bins[best_r].append(e)
        loads[best_r] += counts[e]

    # Stage 1b/1c: Makespan minimization (all-pairs 1-for-1 + 2-for-2 block swaps).
    _polish_1for1_makespan(bins, loads, counts, affinity)
    _polish_2for2_makespan(bins, loads, counts, affinity)

    # Stage 2: Co-activation and parameter-similarity packing inside tight makespan envelope.
    _pack_affinity_within_makespan(bins, loads, counts, affinity, makespan_slack)

    # Stage 3: Exact Hungarian bin-to-rank matching balancing cumulative 24L rank memory and minimizing migration.
    mean_bin = sum(loads) / ep_size
    mean_cum = (
        sum(cumulative_rank_loads) / ep_size
        if cumulative_rank_loads is not None and len(cumulative_rank_loads) == ep_size
        else 0.0
    )
    cost_matrix: list[list[float]] = []
    for b in range(ep_size):
        row: list[float] = []
        for r in range(ep_size):
            overlap = sum(1 for e in bins[b] if cur_rank[e] == r)
            mem_pen = 0.0
            if cumulative_rank_loads is not None and len(cumulative_rank_loads) == ep_size and mean_bin > 0.0:
                dev = ((cumulative_rank_loads[r] - mean_cum) + (loads[b] - mean_bin)) / mean_bin
                mem_pen = 100.0 * dev * dev
            row.append(mem_pen - float(overlap) + 1e-6 * abs(b - r))
        cost_matrix.append(row)
    rank_for_bin = _solve_min_cost_assignment(cost_matrix)

    assigned_bins: list[list[int]] = [[] for _ in range(ep_size)]
    for b, r in enumerate(rank_for_bin):
        assigned_bins[r] = bins[b]
        if cumulative_rank_loads is not None and len(cumulative_rank_loads) == ep_size:
            cumulative_rank_loads[r] += loads[b]

    # Stage 4: Hottest-first ordering within each rank for grouped-GEMM wave scheduling.
    inv_perm: list[int] = []
    for r in range(ep_size):
        assigned_bins[r].sort(key=lambda e: (-counts[e], e))
        inv_perm.extend(assigned_bins[r])
    perm = [0] * num_experts
    for phys, log_id in enumerate(inv_perm):
        perm[log_id] = phys
    return perm, inv_perm


def build_exchange_plan(
    inv_old: Sequence[int],
    inv_new: Sequence[int],
    ep_size: int,
    ep_rank: int,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Build deterministic ``(send_order, recv_order, send_splits, recv_splits)`` for exchanging expert dim-0
    slices from ``inv_old`` to ``inv_new`` across ``ep_size`` ranks."""
    num_experts = len(inv_old)
    if len(inv_new) != num_experts or num_experts % ep_size != 0:
        raise ValueError(f"Invalid permutation lengths {len(inv_old)}/{len(inv_new)} for ep_size={ep_size}")
    e_local = num_experts // ep_size

    perm_old = [0] * num_experts
    perm_new = [0] * num_experts
    for phys, log_id in enumerate(inv_old):
        perm_old[int(log_id)] = phys
    for phys, log_id in enumerate(inv_new):
        perm_new[int(log_id)] = phys

    send_items: list[tuple[int, int, int]] = []
    send_splits = [0] * ep_size
    for src_local in range(e_local):
        old_p = ep_rank * e_local + src_local
        log_id = int(inv_old[old_p])
        new_p = perm_new[log_id]
        dst_r = new_p // e_local
        send_items.append((dst_r, new_p, src_local))
        send_splits[dst_r] += 1
    send_items.sort()
    send_order = [src_local for _, _, src_local in send_items]

    recv_items: list[tuple[int, int, int]] = []
    recv_splits = [0] * ep_size
    for dst_local in range(e_local):
        new_p = ep_rank * e_local + dst_local
        log_id = int(inv_new[new_p])
        old_p = perm_old[log_id]
        src_r = old_p // e_local
        recv_items.append((src_r, new_p, dst_local))
        recv_splits[src_r] += 1
    recv_items.sort()
    recv_order = [dst_local for _, _, dst_local in recv_items]
    return send_order, recv_order, send_splits, recv_splits


def _is_eligible_gptoss_ep_layer(mlp: nn.Module) -> bool:
    """Eligible ``EPGptOssMoELayer``: non-FSDP-sharded experts (or world_size==1) with dim-0 expert params."""
    if not isinstance(mlp, EPGptOssMoELayer):
        return False
    if mlp.num_experts <= 1 or mlp.num_experts % mlp.ep_size != 0:
        return False
    if mlp.ep_config.experts_fsdp_managed and dist.is_initialized() and dist.get_world_size() > 1:
        return False
    expert_params = mlp.expert_named_params()
    if not expert_params:
        return False
    return all(
        to_local(p.data).ndim >= 1 and to_local(p.data).shape[0] == mlp.experts_per_rank for _, p in expert_params
    )


def _eligible_gptoss_ep_layers(model: nn.Module) -> list[EPGptOssMoELayer]:
    return [
        mod
        for _, mod in model.named_modules()
        if isinstance(mod, EPGptOssMoELayer) and _is_eligible_gptoss_ep_layer(mod)
    ]


def _build_coact_collector(mlp: EPGptOssMoELayer):
    num_experts = int(mlp.num_experts)

    def _collect(experts: torch.Tensor) -> None:
        buf = getattr(mlp, _COACT_BUF_ATTR, None)
        setattr(mlp, _COACT_BUF_ATTR, accumulate_coactivations(buf, experts, num_experts))

    return _collect


def install_gptoss_placement_hooks(model: nn.Module, *, collect: bool = True) -> int:
    """Install dispatch remapping, co-activation collection, and gather un-permutation hooks on eligible
    ``EPGptOssMoELayer`` modules. Idempotent."""
    layers = _eligible_gptoss_ep_layers(model)
    for mlp in layers:
        if collect:
            setattr(mlp, _COACT_BUF_ATTR, None)
            setattr(mlp, GPTOSS_COACT_COLLECTOR_ATTR, _build_coact_collector(mlp))
        else:
            setattr(mlp, GPTOSS_COACT_COLLECTOR_ATTR, None)

        dispatcher = mlp.dispatcher
        if not hasattr(dispatcher, _ORIG_DISPATCH_ATTR):
            orig_dispatch = dispatcher.dispatch

            def _permuted_dispatch(
                x: torch.Tensor,
                topk_idx: torch.Tensor,
                topk_weights: torch.Tensor,
                *,
                owner: nn.Module,
                _mlp: EPGptOssMoELayer = mlp,
                _orig=orig_dispatch,
            ):
                collector = getattr(_mlp, GPTOSS_COACT_COLLECTOR_ATTR, None)
                if collector is not None and counts_toward_expert_load():
                    collector(topk_idx)
                perm: torch.Tensor | None = getattr(_mlp, GPTOSS_EXPERT_PERM_ATTR, None)
                if perm is not None:
                    if perm.device != topk_idx.device or perm.dtype != topk_idx.dtype:
                        perm = perm.to(device=topk_idx.device, dtype=topk_idx.dtype)
                        setattr(_mlp, GPTOSS_EXPERT_PERM_ATTR, perm)
                    topk_idx = perm.index_select(0, topk_idx.reshape(-1)).view_as(topk_idx)
                return _orig(x, topk_idx, topk_weights, owner=owner)

            setattr(dispatcher, _ORIG_DISPATCH_ATTR, orig_dispatch)
            dispatcher.dispatch = _permuted_dispatch  # type: ignore[method-assign]

        if not hasattr(mlp, _ORIG_GATHER_ATTR):
            orig_gather = mlp.gather_expert_tensors

            def _unpermuted_gather_expert_tensors(
                local,
                *,
                retain: bool = True,
                dst: int | None = None,
                _mlp: EPGptOssMoELayer = mlp,
                _orig=orig_gather,
            ):
                gathered = _orig(local, retain=retain, dst=dst)
                perm: torch.Tensor | None = getattr(_mlp, GPTOSS_EXPERT_PERM_ATTR, None)
                if perm is None or not gathered:
                    return gathered
                out = {}
                for attr, tensor in gathered.items():
                    idx = perm.to(device=tensor.device, dtype=torch.long)
                    out[attr] = tensor.index_select(0, idx)
                return out

            setattr(mlp, _ORIG_GATHER_ATTR, orig_gather)
            mlp.gather_expert_tensors = _unpermuted_gather_expert_tensors  # type: ignore[method-assign]
    return len(layers)


def restore_gptoss_placement_hooks(model: nn.Module) -> int:
    """Remove dispatch and gather hooks installed by :func:`install_gptoss_placement_hooks`."""
    layers = _eligible_gptoss_ep_layers(model)
    for mlp in layers:
        setattr(mlp, GPTOSS_COACT_COLLECTOR_ATTR, None)
        setattr(mlp, _COACT_BUF_ATTR, None)
        dispatcher = mlp.dispatcher
        if hasattr(dispatcher, _ORIG_DISPATCH_ATTR):
            dispatcher.dispatch = getattr(dispatcher, _ORIG_DISPATCH_ATTR)  # type: ignore[method-assign]
            delattr(dispatcher, _ORIG_DISPATCH_ATTR)
        if hasattr(mlp, _ORIG_GATHER_ATTR):
            mlp.gather_expert_tensors = getattr(mlp, _ORIG_GATHER_ATTR)  # type: ignore[method-assign]
            delattr(mlp, _ORIG_GATHER_ATTR)
    return len(layers)


@torch.no_grad()
def _exchange_expert_tensor_inplace(
    tensor: torch.Tensor,
    send_order: list[int],
    recv_order: list[int],
    send_splits: list[int],
    recv_splits: list[int],
    ep_group: dist.ProcessGroup | None,
) -> None:
    """Exchange dim-0 expert slices across ``ep_group`` (or locally when ``ep_group is None``) in place,
    preserving storage pointers and allocating at most one single-tensor transient buffer."""
    local_t = to_local(tensor)
    if not local_t.is_contiguous():
        raise ValueError(
            f"GptOss EP placement requires contiguous dim-0 expert tensors, got strides {local_t.stride()}"
        )
    device = local_t.device
    e_local = int(local_t.shape[0])
    send_idx = torch.tensor(send_order, device=device, dtype=torch.long)
    recv_idx = torch.tensor(recv_order, device=device, dtype=torch.long)

    # View contiguous rows as uint8 bytes for dtype-agnostic all_to_all_single (bf16, fp32, fp16, fp8).
    raw_u8 = local_t.view(e_local, -1).view(torch.uint8)
    send_u8 = raw_u8.index_select(0, send_idx).contiguous()
    if ep_group is None:
        raw_u8.index_copy_(0, recv_idx, send_u8)
        del send_u8
        return
    recv_u8 = torch.empty_like(send_u8)
    dist.all_to_all_single(
        recv_u8,
        send_u8,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=ep_group,
    )
    raw_u8.index_copy_(0, recv_idx, recv_u8)
    del send_u8, recv_u8


@torch.no_grad()
def _exchange_layer_state_inplace(
    mlp: EPGptOssMoELayer,
    inv_old: list[int],
    inv_new: list[int],
    optimizer: torch.optim.Optimizer | None,
) -> None:
    """COLLECTIVE when ``mlp.ep_size > 1``. Exchange every expert parameter, matching optimizer state tensor,
    and any present gradient in place across ``mlp.ep_config.dispatch_ep_group``."""
    ep_size = int(mlp.ep_size)
    ep_rank = int(mlp.ep_rank)
    ep_group = mlp.ep_config.dispatch_ep_group if ep_size > 1 else None
    send_order, recv_order, send_splits, recv_splits = build_exchange_plan(inv_old, inv_new, ep_size, ep_rank)

    moved_params: list[nn.Parameter] = []
    for _name, param in mlp.expert_named_params():
        p_local = to_local(param.data)
        device = p_local.device
        _exchange_expert_tensor_inplace(p_local, send_order, recv_order, send_splits, recv_splits, ep_group)
        moved_params.append(param)

        # Defensively exchange grad if caller invoked rebalance before zero_grad().
        has_grad = 1 if param.grad is not None else 0
        if ep_group is not None:
            grad_flag = torch.tensor([has_grad], device=device, dtype=torch.int64)
            dist.all_reduce(grad_flag, op=dist.ReduceOp.MAX, group=ep_group)
            any_grad = int(grad_flag.item()) > 0
        else:
            any_grad = has_grad > 0
        if any_grad:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            _exchange_expert_tensor_inplace(param.grad, send_order, recv_order, send_splits, recv_splits, ep_group)

        if optimizer is None:
            continue
        state = optimizer.state.get(param)
        present_known = [
            1
            if (
                state is not None
                and isinstance(state.get(k), torch.Tensor)
                and to_local(state[k]).shape == p_local.shape
            )
            else 0
            for k in _KNOWN_TENSOR_STATE_KEYS
        ]
        # Fail loud if an unrecognized optimizer attaches another per-expert tensor we do not know how to sync.
        if state is not None:
            unknown = [
                k
                for k, v in state.items()
                if k not in _KNOWN_TENSOR_STATE_KEYS
                and isinstance(v, torch.Tensor)
                and to_local(v).shape == p_local.shape
            ]
            if unknown:
                if ep_group is not None:
                    raise RuntimeError(
                        f"GptOss EP placement encountered unsupported per-expert optimizer state keys {unknown} "
                        f"on {type(optimizer).__name__}; cannot exchange them safely across EP ranks."
                    )
                for k in unknown:
                    _exchange_expert_tensor_inplace(
                        state[k], send_order, recv_order, send_splits, recv_splits, ep_group
                    )

        step_val = 0
        step_is_tensor = 0
        if state is not None and "step" in state:
            raw_step = state["step"]
            if isinstance(raw_step, torch.Tensor):
                step_val = int(raw_step.item())
                step_is_tensor = 1
            else:
                step_val = int(raw_step)

        if ep_group is not None:
            flags = torch.tensor([*present_known, step_val, step_is_tensor], device=device, dtype=torch.int64)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=ep_group)
            flag_vals = flags.tolist()
            any_known = [int(v) > 0 for v in flag_vals[: len(_KNOWN_TENSOR_STATE_KEYS)]]
            max_step = int(flag_vals[len(_KNOWN_TENSOR_STATE_KEYS)])
            any_step_tensor = int(flag_vals[len(_KNOWN_TENSOR_STATE_KEYS) + 1]) > 0
        else:
            any_known = [v > 0 for v in present_known]
            max_step = step_val
            any_step_tensor = step_is_tensor > 0

        if any(any_known):
            if state is None or not state:
                state = optimizer.state[param]
            if "step" not in state and max_step > 0:
                state["step"] = torch.tensor(float(max_step)) if any_step_tensor else max_step
            for key, needed in zip(_KNOWN_TENSOR_STATE_KEYS, any_known, strict=True):
                if not needed:
                    continue
                if key not in state or not isinstance(state[key], torch.Tensor):
                    state[key] = torch.zeros_like(param)
                _exchange_expert_tensor_inplace(state[key], send_order, recv_order, send_splits, recv_splits, ep_group)

    if moved_params:
        torch.autograd.graph.increment_version(moved_params)


def _set_layer_permutation(mlp: EPGptOssMoELayer, perm: list[int], inv_perm: list[int]) -> None:
    identity = list(range(int(mlp.num_experts)))
    setattr(mlp, _INV_PERM_CPU_ATTR, list(inv_perm))
    if inv_perm == identity:
        setattr(mlp, GPTOSS_EXPERT_PERM_ATTR, None)
    else:
        device = next(mlp.parameters()).device
        setattr(mlp, GPTOSS_EXPERT_PERM_ATTR, torch.tensor(perm, device=device, dtype=torch.long))


@torch.no_grad()
def rebalance_gptoss_experts(
    model: nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    coact_by_layer: Sequence[torch.Tensor | Sequence[Sequence[int]] | Sequence[int]] | None = None,
    min_gain_ratio: float = _DEFAULT_MIN_GAIN_RATIO,
    min_dedup_gain: float = _DEFAULT_MIN_DEDUP_GAIN,
    similarity_weight: float = _DEFAULT_SIMILARITY_WEIGHT,
    makespan_slack: float = _DEFAULT_MAKESPAN_SLACK,
    force: bool = False,
) -> dict[str, Any]:
    """COLLECTIVE when distributed. Rebalance eligible ``EPGptOssMoELayer`` expert weights and optimizer
    states in place using observed logical co-activations and router parameter similarity."""
    layers = _eligible_gptoss_ep_layers(model)
    if not layers:
        return {
            "layers_total": 0,
            "layers_rebalanced": 0,
            "mean_skew_before": 1.0,
            "mean_skew_after": 1.0,
            "cum_skew_before": 1.0,
            "cum_skew_after": 1.0,
            "dedup_before": 0,
            "dedup_after": 0,
            "inv_perms": [],
            "elapsed_ms": 0.0,
        }

    install_gptoss_placement_hooks(model, collect=False)
    t0 = time.perf_counter()
    expert_widths = {int(mlp.num_experts) for mlp in layers}
    if len(expert_widths) != 1:
        raise ValueError(
            f"GptOss EP placement requires uniform num_experts across layers, got {sorted(expert_widths)}"
        )
    num_experts = int(layers[0].num_experts)
    ep_size = int(layers[0].ep_size)
    device = next(layers[0].parameters()).device
    all_coact = torch.zeros((len(layers), num_experts, num_experts), device=device, dtype=torch.int64)

    for idx, mlp in enumerate(layers):
        src = coact_by_layer[idx] if coact_by_layer is not None else getattr(mlp, _COACT_BUF_ATTR, None)
        if src is not None:
            if isinstance(src, torch.Tensor):
                if src.ndim == 1:
                    all_coact[idx].diagonal().copy_(src.to(device=device, dtype=torch.int64))
                else:
                    all_coact[idx].copy_(src.to(device=device, dtype=torch.int64))
            else:
                counts_l, pairs_l = _parse_coact_input(src)
                mat = [
                    [counts_l[i] if i == j else pairs_l[i][j] for j in range(num_experts)] for i in range(num_experts)
                ]
                all_coact[idx].copy_(torch.tensor(mat, device=device, dtype=torch.int64))
        setattr(mlp, GPTOSS_COACT_COLLECTOR_ATTR, None)
        setattr(mlp, _COACT_BUF_ATTR, None)

    if dist.is_initialized() and dist.get_world_size() > 1 and coact_by_layer is None:
        dist.all_reduce(all_coact, op=dist.ReduceOp.SUM)

    coact_cpu = all_coact.cpu().tolist()
    rebalanced = 0
    skews_before: list[float] = []
    skews_after: list[float] = []
    dedup_before_total = 0
    dedup_after_total = 0
    cum_before = [0] * ep_size
    cum_after = [0] * ep_size
    inv_perms: list[list[int]] = []

    for mlp, layer_coact in zip(layers, coact_cpu, strict=True):
        layer_ep = int(mlp.ep_size)
        e_local = int(mlp.experts_per_rank)
        counts = [int(layer_coact[i][i]) for i in range(num_experts)]
        inv_old: list[int] = list(getattr(mlp, _INV_PERM_CPU_ATTR, range(num_experts)))
        old_skew = rank_load_skew(counts, inv_old, layer_ep)
        old_dedup = intra_rank_coactivation_sum(layer_coact, inv_old, layer_ep)
        skews_before.append(old_skew)
        dedup_before_total += old_dedup
        if layer_ep == ep_size:
            for r in range(ep_size):
                cum_before[r] += sum(counts[inv_old[r * e_local + j]] for j in range(e_local))

        if sum(counts) == 0 and not force:
            skews_after.append(old_skew)
            dedup_after_total += old_dedup
            inv_perms.append(inv_old)
            continue

        router_w = getattr(getattr(mlp, "router", None), "weight", None)
        router_sim = compute_router_similarity(router_w, num_experts)
        cum_tracker = cum_after if layer_ep == ep_size else None
        cum_snapshot = list(cum_after) if cum_tracker is not None else None
        perm_new, inv_new = solve_balanced_expert_placement(
            layer_coact,
            layer_ep,
            router_sim=router_sim,
            current_inv_perm=inv_old,
            cumulative_rank_loads=cum_tracker,
            similarity_weight=similarity_weight,
            makespan_slack=makespan_slack,
        )
        new_skew = rank_load_skew(counts, inv_new, layer_ep)
        new_dedup = intra_rank_coactivation_sum(layer_coact, inv_new, layer_ep)

        improves_skew = (old_skew / max(new_skew, 1e-12)) >= min_gain_ratio
        improves_dedup = (
            new_skew <= old_skew * 1.002
            and new_dedup > old_dedup
            and (new_dedup - old_dedup) >= max(1.0, min_dedup_gain * max(old_dedup, 1))
        )
        should_apply = inv_new != inv_old and (force or layer_ep == 1 or improves_skew or improves_dedup)

        if not should_apply:
            if cum_tracker is not None and cum_snapshot is not None:
                for r in range(ep_size):
                    cum_after[r] = cum_snapshot[r] + sum(counts[inv_old[r * e_local + j]] for j in range(e_local))
            skews_after.append(old_skew)
            dedup_after_total += old_dedup
            inv_perms.append(inv_old)
            continue

        _exchange_layer_state_inplace(mlp, inv_old, inv_new, optimizer)
        _set_layer_permutation(mlp, perm_new, inv_new)
        rebalanced += 1
        skews_after.append(new_skew)
        dedup_after_total += new_dedup
        inv_perms.append(inv_new)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_before = sum(skews_before) / len(skews_before)
    mean_after = sum(skews_after) / len(skews_after)
    cum_before_mean = sum(cum_before) / max(ep_size, 1)
    cum_after_mean = sum(cum_after) / max(ep_size, 1)
    cum_skew_before = (max(cum_before) / cum_before_mean) if cum_before_mean > 0 else 1.0
    cum_skew_after = (max(cum_after) / cum_after_mean) if cum_after_mean > 0 else 1.0

    if is_global_main_process():
        logger.info(
            f"GptOss EP placement rebalanced {rebalanced}/{len(layers)} layers in {elapsed_ms:.1f} ms: "
            f"mean_skew {mean_before:.3f}x -> {mean_after:.3f}x, "
            f"cum_mem_skew {cum_skew_before:.3f}x -> {cum_skew_after:.3f}x, "
            f"intra_rank_pairs {dedup_before_total} -> {dedup_after_total}"
        )
    return {
        "layers_total": len(layers),
        "layers_rebalanced": rebalanced,
        "mean_skew_before": mean_before,
        "mean_skew_after": mean_after,
        "cum_skew_before": cum_skew_before,
        "cum_skew_after": cum_skew_after,
        "dedup_before": dedup_before_total,
        "dedup_after": dedup_after_total,
        "inv_perms": inv_perms,
        "elapsed_ms": elapsed_ms,
    }


@torch.no_grad()
def apply_gptoss_expert_placement(
    model: nn.Module,
    inv_perms: Sequence[Sequence[int]],
    *,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    """COLLECTIVE when ``ep_size > 1``. Move eligible layers to explicit ``inv_perms`` in place."""
    layers = _eligible_gptoss_ep_layers(model)
    if len(layers) != len(inv_perms):
        raise ValueError(f"Expected {len(layers)} layer permutations, got {len(inv_perms)}")
    install_gptoss_placement_hooks(model, collect=False)
    moved = 0
    for mlp, target_inv in zip(layers, inv_perms, strict=True):
        inv_old = list(getattr(mlp, _INV_PERM_CPU_ATTR, range(int(mlp.num_experts))))
        inv_new = [int(v) for v in target_inv]
        if inv_new == inv_old:
            continue
        perm_new = [0] * len(inv_new)
        for phys, log_id in enumerate(inv_new):
            perm_new[log_id] = phys
        _exchange_layer_state_inplace(mlp, inv_old, inv_new, optimizer)
        _set_layer_permutation(mlp, perm_new, inv_new)
        moved += 1
    return moved


@torch.no_grad()
def restore_canonical_gptoss_experts(
    model: nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    """COLLECTIVE when ``ep_size > 1``. Restore every rebalanced GptOss EP layer (weights and optimizer state)
    back to canonical identity placement ``[0..E-1]``."""
    layers = _eligible_gptoss_ep_layers(model)
    identity_perms = [list(range(int(mlp.num_experts))) for mlp in layers]
    return apply_gptoss_expert_placement(model, identity_perms, optimizer=optimizer)


class GptOssEPPlacementCallback(TrainerCallback):
    """Collects exact logical routing co-activations during warmup steps ``1..calibration_steps``, rebalances
    eligible ``EPGptOssMoELayer`` experts and optimizer states once before timed steps begin, and restores
    canonical identity placement before checkpoint saves and at training end."""

    def __init__(
        self,
        calibration_steps: int = _DEFAULT_CALIBRATION_STEPS,
        min_gain_ratio: float = _DEFAULT_MIN_GAIN_RATIO,
    ):
        if calibration_steps < 1:
            raise ValueError(f"calibration_steps must be >= 1, got {calibration_steps}")
        self.calibration_steps = int(calibration_steps)
        self.min_gain_ratio = float(min_gain_ratio)
        self._rebalanced = False
        self._saved_inv_perms: list[list[int]] | None = None
        self._restored_for_save = False
        self.last_summary: dict[str, Any] | None = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        n_layers = install_gptoss_placement_hooks(model, collect=True)
        self._rebalanced = False
        self._saved_inv_perms = None
        self._restored_for_save = False
        if n_layers and is_global_main_process():
            logger.info(
                f"GptOssEPPlacementCallback armed on {n_layers} layers "
                f"(calibration_steps={self.calibration_steps}, HALO_GPTOSS_EP_PLACEMENT=1)"
            )

    def on_step_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        if model is None or not self._restored_for_save or self._saved_inv_perms is None:
            return
        apply_gptoss_expert_placement(model, self._saved_inv_perms, optimizer=optimizer)
        self._restored_for_save = False

    def on_step_end(self, args, state, control, model=None, optimizer=None, **kwargs):
        if model is None:
            return
        if not self._rebalanced and state.global_step >= self.calibration_steps:
            summary = rebalance_gptoss_experts(model, optimizer=optimizer, min_gain_ratio=self.min_gain_ratio)
            self.last_summary = summary
            self._saved_inv_perms = summary["inv_perms"] if summary["layers_rebalanced"] > 0 else None
            self._rebalanced = True
        if control.should_save and self._saved_inv_perms is not None and not self._restored_for_save:
            restore_canonical_gptoss_experts(model, optimizer=optimizer)
            self._restored_for_save = True

    def on_train_end(self, args, state, control, model=None, optimizer=None, **kwargs):
        if model is None:
            return
        if self._saved_inv_perms is not None and not self._restored_for_save:
            restore_canonical_gptoss_experts(model, optimizer=optimizer)
            self._restored_for_save = True
        restore_gptoss_placement_hooks(model)
