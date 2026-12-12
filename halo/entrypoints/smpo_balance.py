"""Repartition packed SMPO work over DP ranks, leaving the objective on the source rank."""

from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn


def packed_bins(lengths: list[int], sizes: list[int], ranks: int, *, pairs: bool) -> list[list[int]]:
    """Rank-major input, chosen then rejected per rank. LPT, fixed documents per worker.

    Price only source work: per 4096 tokens, 78.4 ms linear, 14.4 ms causal attention (half
    window 128), 15.2 ms head at 60% supervision. Routed experts stay on their owners.
    """
    rows = len(lengths) // ranks
    half = rows // 2

    def tri(n):
        return n * (n + 1) // 2

    def work(d):
        n = lengths[d]
        attention = 2 * tri(n) - tri(max(n - 128, 0))
        return 78.4 / 4096 * n + 15.2 / (0.6 * 4096) * sizes[d] + 14.4 / (2 * tri(4096) - tri(3968)) * attention

    # Stable ties follow sampler order (strided by rank), then chosen before rejected.
    items = []
    for i in range(half):
        for r in range(ranks):
            d = r * rows + i
            if pairs:
                items.append((d, d + half))
            else:
                items.extend(((d,), (d + half,)))
    return _lpt([(sum(map(work, item)), item) for item in items], ranks, rows)


def _lpt(costs, ranks, rows):
    bins = [[] for _ in range(ranks)]
    load = [0.0] * ranks
    for cost, item in sorted(costs, key=lambda x: -x[0]):
        worker = min((r for r in range(ranks) if len(bins[r]) < rows), key=load.__getitem__)
        load[worker] += cost
        bins[worker].extend(item)
    return [sorted(group) for group in bins]


@dataclass
class ScoreReturn:
    send: list[int]
    receive: list[int]
    sizes: list[int]
    order: list[int]
    worker_sizes: list[int] | None = None

    def restore(self, logps, sums):
        """Return before any clipping or means. Autograd sends dlogp back with exactly reversed splits."""
        scores = torch.stack((logps, sums), dim=1)
        if self.worker_sizes is not None:
            # Prompt-once projects all C then all R. Send adjacent C,R chunks per pair.
            parts = scores.split(self.worker_sizes)
            half = len(parts) // 2
            scores = torch.cat([t for pair in zip(parts[:half], parts[half:], strict=True) for t in pair])
        received = dist_nn.all_to_all_single(scores.new_empty((sum(self.receive), 2)), scores, self.receive, self.send)
        chunks = received.split(self.sizes)
        original = torch.cat([chunks[i] for i in self.order])
        return original[:, 0].contiguous(), original[:, 1].detach().contiguous()


def _gather(x):
    result = x.new_empty((dist.get_world_size() * x.size(0), *x.shape[1:]))
    dist.all_gather_into_tensor(result, x.contiguous())
    return result


def balance_documents(inputs, row_sup_counts, *, pairs):
    """Exchange packed IDs only. Rebuild positions from lengths and supervised suffix sizes."""
    rank, world = dist.get_rank(), dist.get_world_size()
    ids = inputs["input_ids"][0]
    rows = row_sup_counts.numel()
    cu = inputs["cu_seq_lens_q"]
    # An incomplete or empty batch must not enter a differently sized collective on one rank.
    shapes = _gather(cu.new_tensor([[rows, cu.numel() - 1]])).tolist()
    if any(n != rows or docs != rows for n, docs in shapes):
        raise ValueError("SMPO DP balance requires equal batches of nonempty pairs")
    meta = _gather(torch.stack((cu.diff(), row_sup_counts.int()), dim=1))
    lengths, sizes = meta.t().tolist()
    if min(sizes) <= 0:
        raise ValueError("SMPO DP balance requires supervised tokens in every document")
    workers = packed_bins(lengths, sizes, world, pairs=pairs)
    mine = workers[rank]
    # Workers receive in source order. Invert the route for scores, then undo the
    # worker grouping before any source reduction. Backward follows the ID route.
    outgoing = [[d for d in group if d // rows == rank] for group in workers]
    incoming = [[d for d in mine if d // rows == r] for r in range(world)]
    order = [d for group in outgoing for d in group]

    def splits(groups, counts):
        return [sum(counts[d] for d in group) for group in groups]

    chunks = ids.split(lengths[rank * rows : (rank + 1) * rows])
    payload = torch.cat([chunks[d % rows] for d in order])
    receive = splits(incoming, lengths)
    moved = ids.new_empty(sum(receive))
    dist.all_to_all_single(moved, payload, receive, splits(outgoing, lengths))
    boundaries = list(accumulate((lengths[d] for d in mine), initial=0))
    ends = cu.new_tensor(boundaries)
    positions = torch.cat([torch.arange(lengths[d]) for d in mine]).to(ids.device, non_blocking=True)
    longest = max(lengths[d] for d in mine)
    packed = {
        "input_ids": moved.unsqueeze(0),
        "position_ids": positions.unsqueeze(0),
        "cu_seq_lens_q": ends,
        "cu_seq_lens_k": ends,
        "max_length_q": longest,
        "max_length_k": longest,
        "use_cache": False,
    }
    # Each token is predicted by its predecessor within the document.
    pos = torch.cat([torch.arange(end - sizes[d] - 1, end - 1) for d, end in zip(mine, boundaries[1:], strict=True)])
    pos = pos.to(ids.device, non_blocking=True)
    inverse = ScoreReturn(
        splits(incoming, sizes),
        splits(outgoing, sizes),
        [sizes[d] for d in order],
        sorted(range(rows), key=order.__getitem__),
    )
    return packed, pos, moved.index_select(0, pos + 1), inverse


def prompt_bins(lengths: list[tuple[int, int, int]], ranks: int) -> list[list[int]]:
    """Price the shared P prefix once in both the trunk and causal attention."""
    batch = len(lengths) // ranks

    def attention(n):
        tail = max(n - 128, 0)
        return n * (n + 1) - tail * (tail + 1) // 2

    def work(p, c, r):
        causal = attention(p + c) + attention(p + r) - attention(p)
        return 78.4 / 4096 * (p + c + r) + 15.2 / (0.6 * 4096) * (c + r) + 14.4 / attention(4096) * causal

    # Input is rank-major; break ties in strided sampler order.
    order = (rank * batch + i for i in range(batch) for rank in range(ranks))
    return _lpt([(work(*lengths[d]), (d,)) for d in order], ranks, batch)


def balance_prompt_pairs(prompt, chosen, rejected, meta):
    """Route packed P,C,R slices. Return unpadded worker views for the existing plan builder."""
    rank, world = dist.get_rank(), dist.get_world_size()
    batch = prompt.size(0)
    if any(n != batch or not n for n in _gather(meta.new_tensor([batch])).tolist()):
        return None
    # meta has B lengths for each of P, C and R, then the contiguous-mask flag.
    gathered = _gather(meta.unsqueeze(0)).tolist()
    if any(min(row) <= 0 for row in gathered):
        return None
    lengths = [(row[i], row[batch + i], row[2 * batch + i]) for row in gathered for i in range(batch)]
    workers = prompt_bins(lengths, world)
    mine = workers[rank]
    outgoing = [[d for d in group if d // batch == rank] for group in workers]
    incoming = [[d for d in mine if d // batch == r] for r in range(world)]
    order = [d for group in outgoing for d in group]

    def splits(groups, start):
        return [sum(sum(lengths[d][start:]) for d in group) for group in groups]

    pieces = []
    for d in order:
        i = d % batch
        p, c, r = lengths[d]
        pieces.extend((prompt[i, -p:], chosen[i, :c], rejected[i, :r]))
    receive = splits(incoming, 0)
    moved = prompt.new_empty(sum(receive))
    dist.all_to_all_single(moved, torch.cat(pieces), receive, splits(outgoing, 0))
    # Score receive order: by worker, then source slot, C,R interleaved.
    # Original objective order: C for every source slot, then R for every slot.
    slots = sorted(range(batch), key=order.__getitem__)
    inverse = ScoreReturn(
        splits(incoming, 1),
        splits(outgoing, 1),
        [n for d in order for n in lengths[d][1:]],
        [2 * i + side for side in (0, 1) for i in slots],
        [lengths[d][side] for side in (1, 2) for d in mine],
    )
    parts = moved.split([n for d in mine for n in lengths[d]])
    return parts, [lengths[d] for d in mine], inverse
