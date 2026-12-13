"""Distribute whole trimmed documents, not losses, across the data-parallel group."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX


def rectangular_bins(lengths: list[int], ranks: int) -> list[list[int]]:
    """Minimize peak rectangular work. Each bin pays for its longest document on every row.

    At a given cap the longest row fixes the first bin's capacity; exchanging shorter rows
    in that bin for the next longest never increases any other bin's width. Thus greedy
    longest-first feasibility is exact. 4096 is the linear/quadratic work crossover estimate.
    """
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


@dataclass
class ScoreReturn:
    send: list[int]
    receive: list[int]
    sizes: list[int]
    order: list[int]

    def restore(self, logps, sums):
        """Return before any clipping or means. Autograd sends dlogp back with exactly reversed splits."""
        scores = torch.stack((logps, sums), dim=1)
        received = dist_nn.all_to_all_single(scores.new_empty((sum(self.receive), 2)), scores, self.receive, self.send)
        chunks = received.split(self.sizes)
        original = torch.cat([chunks[i] for i in self.order])
        return original[:, 0].contiguous(), original[:, 1].detach().contiguous()


def _gather(x):
    result = x.new_empty((dist.get_world_size() * x.size(0), *x.shape[1:]))
    dist.all_gather_into_tensor(result, x.contiguous())
    return result


def balance_documents(inputs, positions, targets, pad_token_id):
    """Exchange IDs, masks and shifted targets only. Keep the source trainer's pair and token metadata."""
    world, rank = dist.get_world_size(), dist.get_rank()
    ids = inputs["input_ids"]
    rows, width = ids.shape
    shapes = _gather(ids.new_tensor([[rows, width]])).tolist()
    stride, max_width = map(max, zip(*shapes, strict=True))
    pad = (0, max_width - width, 0, stride - rows)
    mask = inputs.get("attention_mask")
    if mask is None:
        mask = torch.ones_like(ids)
    labels = torch.full_like(ids, LABEL_IGNORE_INDEX)
    labels.view(-1).index_copy_(0, positions, targets)
    payload = torch.stack(
        (F.pad(ids, pad, value=pad_token_id), F.pad(mask, pad), F.pad(labels, pad, value=LABEL_IGNORE_INDEX)), dim=1
    )
    all_rows = _gather(payload)
    last = (all_rows[:, 1] * torch.arange(1, max_width + 1, device=ids.device)).amax(1)
    counts = (all_rows[:, 2] != LABEL_IGNORE_INDEX).sum(1)
    lengths, sizes = torch.stack((last, counts)).tolist()
    # Tie-break by pair, then side, in the sampler's strided order.
    docs = [
        r * stride + i + side * (n // 2)
        for i in range(stride // 2)
        for r, (n, _) in enumerate(shapes)
        if i < n // 2
        for side in range(2)
    ]
    if any(sizes[d] == 0 for d in docs):
        raise ValueError("SMPO document balancing requires at least one supervised token per document")
    bins = rectangular_bins([lengths[d] for d in docs], world)
    workers = [sorted(docs[i] for i in b) for b in bins]
    mine = workers[rank]
    width = max(lengths[d] for d in mine)
    selected = all_rows.index_select(0, ids.new_tensor(mine))[:, :, :width]
    moved = {
        "input_ids": selected[:, 0].contiguous(),
        "attention_mask": selected[:, 1].contiguous(),
        "use_cache": False,
    }
    shifted = selected[:, 2].reshape(-1)
    pos = (shifted != LABEL_IGNORE_INDEX).nonzero(as_tuple=True)[0]

    # Each worker's scores are now in (source rank, original document, token) order.
    send = [sum(sizes[d] for d in mine if d // stride == r) for r in range(world)]
    incoming = [[d for d in group if d // stride == rank] for group in workers]
    receive = [sum(sizes[d] for d in group) for group in incoming]
    arrived = [d for group in incoming for d in group]
    restore = ScoreReturn(send, receive, [sizes[d] for d in arrived], sorted(range(rows), key=arrived.__getitem__))
    return moved, pos, shifted[pos], restore
