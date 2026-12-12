"""Projected preference batches: chosen rows first, shifted targets and their original row IDs.

The padding-free and padded layouts feed the same supervised-token head. A row without
any targets still has a count, so filtering it cannot move its paired completion.
"""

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


class PreferenceRows(NamedTuple):
    backbone_inputs: dict[str, Any]
    positions: torch.Tensor
    targets: torch.Tensor
    row_ids: torch.Tensor
    row_counts: torch.Tensor
    num_chosen: int
    n_chosen_sup: int


def _paired_inputs(batch, pad_token_id, real_pairs, device, *, non_blocking):
    pairs = concatenate_pairs(batch, pad_token_id, 1)
    num_chosen = pairs["num_chosen"]
    input_ids = pairs["input_ids"].to(device, non_blocking=non_blocking)
    attention_mask = pairs["attention_mask"].to(device, non_blocking=non_blocking)
    labels = pairs["labels"].to(device, non_blocking=non_blocking)
    if real_pairs is not None and real_pairs < num_chosen:
        pair = torch.arange(labels.size(0), device=device) % num_chosen
        labels = labels.masked_fill((pair >= real_pairs).unsqueeze(1), LABEL_IGNORE_INDEX)
    return input_ids, attention_mask, labels, pairs


def pack_padding_free_inputs(
    batch: dict[str, torch.Tensor],
    *,
    pad_token_id: int,
    real_pairs: int | None,
    markers: SegmentMarkers,
    device: torch.device,
) -> PreferenceRows | None:
    """Flatten to ``[1, T_real]`` with one host read of lengths. Return None for a batch without real tokens."""
    prompt_ids = batch["prompt_input_ids"].to(device, non_blocking=True)
    prompt_mask = batch["prompt_attention_mask"].to(device, non_blocking=True)
    chosen_ids = batch["chosen_input_ids"].to(device, non_blocking=True)
    chosen_mask = batch["chosen_attention_mask"].to(device, non_blocking=True)
    rejected_ids = batch["rejected_input_ids"].to(device, non_blocking=True)
    rejected_mask = batch["rejected_attention_mask"].to(device, non_blocking=True)

    num_chosen = prompt_ids.size(0)
    kept_pairs = num_chosen if real_pairs is None else max(0, min(real_pairs, num_chosen))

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
    p_list = meta_host[:num_chosen]
    c_list = meta_host[num_chosen : 2 * num_chosen]
    r_list = meta_host[2 * num_chosen : 3 * num_chosen]
    is_std = bool(meta_host[-1])

    if is_std:
        lp = prompt_ids.size(1)
        pieces: list[torch.Tensor] = []
        for ids, lengths in ((chosen_ids, c_list), (rejected_ids, r_list)):
            for i, (prompt_len, length) in enumerate(zip(p_list, lengths, strict=True)):
                if prompt_len:
                    pieces.append(prompt_ids[i, lp - prompt_len :])
                if length:
                    pieces.append(ids[i, :length])
        if not pieces:
            return None
        flat_input_ids = torch.cat(pieces, dim=0).unsqueeze(0)

        doc_prompts = [*p_list, *p_list]
        doc_comps = [*c_list, *r_list]
        pos_parts: list[torch.Tensor] = []
        seq_idx_parts: list[torch.Tensor] = []
        cu_lens: list[int] = [0]
        max_doc_len = 0
        sup_pos_parts: list[torch.Tensor] = []
        sup_row_parts: list[torch.Tensor] = []
        row_sup_counts_list = [0] * (2 * num_chosen)
        n_chosen_sup = 0
        offset = 0
        nonempty_doc_id = 0

        for row_idx, (p_len, comp_len) in enumerate(zip(doc_prompts, doc_comps, strict=True)):
            doc_len = p_len + comp_len
            if doc_len == 0:
                continue
            pos_parts.append(torch.arange(doc_len, dtype=torch.long))
            if markers.seq_idx:
                seq_idx_parts.append(torch.full((doc_len,), nonempty_doc_id, dtype=torch.int32))
            nonempty_doc_id += 1
            cu_lens.append(offset + doc_len)
            if doc_len > max_doc_len:
                max_doc_len = doc_len
            pair_idx = row_idx if row_idx < num_chosen else row_idx - num_chosen
            if pair_idx < kept_pairs and comp_len > 0:
                first_target = p_len if p_len > 0 else 1
                n_sup = max(0, doc_len - first_target)
                if n_sup > 0:
                    sup_pos_parts.append(
                        torch.arange(offset + first_target - 1, offset + doc_len - 1, dtype=torch.long)
                    )
                    sup_row_parts.append(torch.full((n_sup,), row_idx, dtype=torch.long))
                    row_sup_counts_list[row_idx] = n_sup
                    if row_idx < num_chosen:
                        n_chosen_sup += n_sup
            offset += doc_len

        position_ids = torch.cat(pos_parts, dim=0).unsqueeze(0).to(device, non_blocking=True)
        if sup_pos_parts:
            sup_positions = torch.cat(sup_pos_parts, dim=0).to(device, non_blocking=True)
            sup_row_ids = torch.cat(sup_row_parts, dim=0).to(device, non_blocking=True)
            sup_targets = flat_input_ids[0].index_select(0, sup_positions + 1)
        else:
            sup_positions = torch.empty((0,), device=device, dtype=torch.long)
            sup_row_ids = torch.empty((0,), device=device, dtype=torch.long)
            sup_targets = torch.empty((0,), device=device, dtype=torch.long)
        row_sup_counts = torch.tensor(row_sup_counts_list, dtype=torch.float32).to(device, non_blocking=True)

        backbone_inputs: dict[str, Any] = {
            "input_ids": flat_input_ids,
            "position_ids": position_ids,
            "use_cache": False,
        }
        if markers.seq_idx:
            backbone_inputs["seq_idx"] = torch.cat(seq_idx_parts, dim=0).unsqueeze(0).to(device, non_blocking=True)
        if markers.cu_seq_lens:
            cu_tensor = torch.tensor(cu_lens, dtype=torch.int32).to(device, non_blocking=True)
            backbone_inputs["cu_seq_lens_q"] = cu_tensor
            backbone_inputs["cu_seq_lens_k"] = cu_tensor
            backbone_inputs["max_length_q"] = max_doc_len
            backbone_inputs["max_length_k"] = max_doc_len

        return PreferenceRows(
            backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, n_chosen_sup
        )

    # Arbitrary non-contiguous mask fallback: reuse concatenate_pairs + exact mask selection.
    input_ids, attention_mask, labels, _ = _paired_inputs(batch, pad_token_id, real_pairs, device, non_blocking=False)

    real_mask = attention_mask.bool()
    if not bool(real_mask.any()):
        return None
    flat_input_ids = input_ids[real_mask].unsqueeze(0)
    flat_labels = labels[real_mask].unsqueeze(0)
    position_ids = flattened_document_positions(attention_mask)
    flat_mask = (flat_labels[0, 1:] != LABEL_IGNORE_INDEX) & (position_ids[0, 1:] != 0)
    shift_seq_idx = document_ids(position_ids[0])[1:]

    # Map compact document index back to original 0..2B-1 row index (matches concatenate_pairs when rows are non-empty).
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
    return PreferenceRows(
        backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, n_chosen_sup
    )


def pack_trimmed_padded_inputs(
    batch: dict[str, torch.Tensor],
    *,
    pad_token_id: int,
    real_pairs: int | None,
    device: torch.device,
) -> PreferenceRows:
    """Build flushed-left padded inputs, trimming trailing all-pad columns when no vision tensors are present."""
    input_ids, attention_mask, labels, concat_batch = _paired_inputs(
        batch, pad_token_id, real_pairs, device, non_blocking=True
    )
    num_chosen = concat_batch["num_chosen"]

    vision_inputs = {
        key: value.to(device, non_blocking=True)
        for key, value in concat_batch.items()
        if key not in ("input_ids", "attention_mask", "labels", "num_chosen")
    }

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

    return PreferenceRows(
        backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, int(n_chosen_sup)
    )
