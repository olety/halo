"""SMPO layout and supervised-token maps. Scores always follow the source batch: chosen, then rejected."""

from dataclasses import dataclass
from typing import Any, NamedTuple

import torch

from halo.data.collators.smpo import concatenate_pairs
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.segment_markers import (
    SegmentMarkers,
    document_ids,
    flattened_document_positions,
    segment_marker_kwargs,
)


class PackedBatch(NamedTuple):
    backbone_inputs: dict[str, Any]
    sup_positions: torch.Tensor
    sup_targets: torch.Tensor
    sup_row_ids: torch.Tensor
    row_sup_counts: torch.Tensor
    num_chosen: int
    n_chosen_sup: int


@dataclass(frozen=True)
class FlatDocuments:
    prompts: torch.Tensor
    chosen: torch.Tensor
    rejected: torch.Tensor
    prompt_lengths: list[int]
    lengths: list[int]

    def pack(
        self, starts: dict[int, int], real_pairs: int | None, *, markers: SegmentMarkers | None = None
    ) -> PackedBatch:
        """Pack nonempty rows in the insertion order of their flat offsets, but supervise them in source order."""
        device = self.prompts.device
        pairs = self.prompts.size(0)
        pieces, positions, seq_ids = [], [], []
        for index, row in enumerate(starts):
            pair = row % pairs
            prompt = self.prompt_lengths[pair]
            length = self.lengths[row]
            if prompt:
                pieces.append(self.prompts[pair, -prompt:])
            if length > prompt:
                completions = self.chosen if row < pairs else self.rejected
                pieces.append(completions[pair, : length - prompt])
            positions.append(torch.arange(length, dtype=torch.long))
            if markers and markers.seq_idx:
                seq_ids.append(torch.full((length,), index, dtype=torch.int32))

        ids = torch.cat(pieces).unsqueeze(0)
        inputs: dict[str, Any] = {
            "input_ids": ids,
            "position_ids": torch.cat(positions).unsqueeze(0).to(device, non_blocking=True),
            "use_cache": False,
        }
        if seq_ids:
            inputs["seq_idx"] = torch.cat(seq_ids).unsqueeze(0).to(device, non_blocking=True)
        if markers and markers.cu_seq_lens:
            bounds = torch.tensor([*starts.values(), ids.size(1)], dtype=torch.int32).to(device, non_blocking=True)
            inputs["cu_seq_lens_q"] = inputs["cu_seq_lens_k"] = bounds
            inputs["max_length_q"] = inputs["max_length_k"] = max(self.lengths)

        counts = [0] * (2 * pairs)
        supervised, rows = [], []
        for row, length in enumerate(self.lengths):
            pair = row % pairs
            # The first token of an empty-prompt completion has no predecessor in this document.
            first = max(self.prompt_lengths[pair], 1)
            if length <= first or (real_pairs is not None and pair >= real_pairs):
                continue
            counts[row] = length - first
            offset = starts[row]
            supervised.append(torch.arange(offset + first - 1, offset + length - 1, dtype=torch.long))
            rows.append(torch.full((length - first,), row, dtype=torch.long))

        def indices(parts):
            return torch.cat(parts).to(device, non_blocking=True) if parts else ids.new_empty((0,), dtype=torch.long)

        pos = indices(supervised)
        targets = ids[0].index_select(0, pos + 1) if supervised else ids.new_empty((0,), dtype=torch.long)
        row_counts = torch.tensor(counts, dtype=torch.float32).to(device, non_blocking=True)
        return PackedBatch(inputs, pos, targets, indices(rows), row_counts, pairs, sum(counts[:pairs]))


def flat_documents(batch: dict[str, torch.Tensor], device: torch.device) -> FlatDocuments | None:
    """Read lengths and mask contiguity together. Holes require the collator-based fallback."""
    prompt_ids = batch["prompt_input_ids"].to(device, non_blocking=True)
    prompt_mask = batch["prompt_attention_mask"].to(device, non_blocking=True)
    chosen_ids = batch["chosen_input_ids"].to(device, non_blocking=True)
    chosen_mask = batch["chosen_attention_mask"].to(device, non_blocking=True)
    rejected_ids = batch["rejected_input_ids"].to(device, non_blocking=True)
    rejected_mask = batch["rejected_attention_mask"].to(device, non_blocking=True)

    p_bool = prompt_mask.bool()
    c_bool = chosen_mask.bool()
    r_bool = rejected_mask.bool()
    p_lens = p_bool.sum(dim=1)
    c_lens = c_bool.sum(dim=1)
    r_lens = r_bool.sum(dim=1)
    p_std = (p_bool.cumsum(dim=1) > 0).sum(dim=1) == p_lens
    c_std = (c_bool.flip(1).cumsum(dim=1) > 0).sum(dim=1) == c_lens
    r_std = (r_bool.flip(1).cumsum(dim=1) > 0).sum(dim=1) == r_lens

    meta_host = (
        torch.cat([p_lens, c_lens, r_lens, (p_std & c_std & r_std).all().to(p_lens.dtype).unsqueeze(0)]).cpu().tolist()
    )
    if not meta_host[-1]:
        return None
    pairs = prompt_ids.size(0)
    prompts = meta_host[:pairs]
    lengths = [p + c for p, c in zip(prompts * 2, meta_host[pairs:-1], strict=True)]
    return FlatDocuments(prompt_ids, chosen_ids, rejected_ids, prompts, lengths)


def _concatenate(batch, pad_token_id, real_pairs, device):
    concat_batch = concatenate_pairs(batch, pad_token_id, 1)
    num_chosen = concat_batch["num_chosen"]
    input_ids = concat_batch["input_ids"].to(device, non_blocking=True)
    attention_mask = concat_batch["attention_mask"].to(device, non_blocking=True)
    labels = concat_batch["labels"].to(device, non_blocking=True)
    if real_pairs is not None and real_pairs < num_chosen:
        pair = torch.arange(labels.size(0), device=device) % num_chosen
        labels = labels.masked_fill((pair >= real_pairs).unsqueeze(1), LABEL_IGNORE_INDEX)

    vision = {
        key: value.to(device, non_blocking=True)
        for key, value in concat_batch.items()
        if key not in ("input_ids", "attention_mask", "labels", "num_chosen")
    }
    return input_ids, attention_mask, labels, num_chosen, vision


def pack_padding_free_inputs(
    batch: dict[str, torch.Tensor],
    *,
    pad_token_id: int,
    real_pairs: int | None,
    markers: SegmentMarkers,
    device: torch.device,
) -> PackedBatch | None:
    docs = flat_documents(batch, device)
    if docs is not None:
        starts = {}
        offset = 0
        for row, length in enumerate(docs.lengths):
            if length:
                starts[row] = offset
                offset += length
        return docs.pack(starts, real_pairs, markers=markers) if starts else None

    input_ids, attention_mask, labels, num_chosen, _ = _concatenate(batch, pad_token_id, real_pairs, device)
    real_mask = attention_mask.bool()
    if not bool(real_mask.any()):
        return None
    flat_input_ids = input_ids[real_mask].unsqueeze(0)
    flat_labels = labels[real_mask].unsqueeze(0)
    position_ids = flattened_document_positions(attention_mask)
    flat_mask = (flat_labels[0, 1:] != LABEL_IGNORE_INDEX) & (position_ids[0, 1:] != 0)
    shift_seq_idx = document_ids(position_ids[0])[1:]

    # Empty documents have no compact index, but their rows still count in the loss.
    row_has_tokens = real_mask.any(dim=1)
    nonempty_rows = row_has_tokens.nonzero(as_tuple=True)[0]
    shift_row_ids = nonempty_rows[shift_seq_idx]

    sup_positions = flat_mask.nonzero(as_tuple=True)[0]
    sup_targets = flat_labels[0, 1:].index_select(0, sup_positions)
    sup_row_ids = shift_row_ids.index_select(0, sup_positions)
    row_sup_counts = torch.zeros((2 * num_chosen,), device=device, dtype=torch.float32).scatter_add(
        0, sup_row_ids, torch.ones((sup_row_ids.numel(),), device=device, dtype=torch.float32)
    )
    n_chosen_sup = int((sup_row_ids < num_chosen).sum().item())

    backbone_inputs = {
        "input_ids": flat_input_ids,
        "position_ids": position_ids,
        "use_cache": False,
        **segment_marker_kwargs(position_ids, markers),
    }
    return PackedBatch(
        backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, n_chosen_sup
    )


def pack_trimmed_padded_inputs(
    batch: dict[str, torch.Tensor], *, pad_token_id: int, real_pairs: int | None, device: torch.device
) -> PackedBatch:
    """Drop trailing all-pad columns on text rows only, before optional whole-document balancing."""
    input_ids, attention_mask, labels, num_chosen, vision_inputs = _concatenate(
        batch, pad_token_id, real_pairs, device
    )
    sup_mask_full = labels[:, 1:] != LABEL_IGNORE_INDEX
    chosen_sup_count_t = sup_mask_full[:num_chosen].sum()

    if not vision_inputs:
        attn_bool = attention_mask.bool()
        col_has_token = attn_bool.any(dim=0)
        max_pos = (col_has_token.long() * torch.arange(1, attention_mask.size(1) + 1, device=device)).max()
        min_len = attn_bool.sum(dim=1).min()
        max_pos_i, min_len_i, n_chosen_sup = torch.stack([max_pos, min_len, chosen_sup_count_t]).cpu().tolist()
        trim_len = max(int(max_pos_i), 1)
        if trim_len < input_ids.size(1):
            input_ids = input_ids[:, :trim_len].contiguous()
            attention_mask = attention_mask[:, :trim_len].contiguous()
            labels = labels[:, :trim_len].contiguous()
        pass_mask = None if (int(min_len_i) == trim_len and int(max_pos_i) > 0) else attention_mask
    else:
        n_chosen_sup = int(chosen_sup_count_t.item())
        pass_mask = attention_mask

    shift_labels = labels[:, 1:]
    sup_mask = shift_labels != LABEL_IGNORE_INDEX
    sup_rows, sup_cols = sup_mask.nonzero(as_tuple=True)
    width = labels.size(1)
    sup_positions = sup_rows * width + sup_cols
    sup_targets = shift_labels[sup_rows, sup_cols]
    sup_row_ids = sup_rows
    row_sup_counts = sup_mask.sum(dim=1, dtype=torch.float32)

    backbone_inputs: dict[str, Any] = {
        "input_ids": input_ids,
        "use_cache": False,
        **vision_inputs,
    }
    if pass_mask is not None:
        backbone_inputs["attention_mask"] = pass_mask

    return PackedBatch(
        backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, int(n_chosen_sup)
    )
