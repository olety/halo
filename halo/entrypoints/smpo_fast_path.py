"""Opt-in SMPO training fast path (``HALO_SMPO_FAST_PATH``): varlen padding-free flattening on flash-attention
models (tail-trimmed padded on SDPA/VLM models), flash attention default on unpinned text runs, and a supervised-only
chunked Triton LM-head that never materializes ``[2B, L, V]`` logits or ``dlogits``. Off by default; switched off,
SMPO runs the stock path untouched."""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from trl.models.utils import _ForwardRedirection

from halo.data.collators.collator_rules import reject_multi_document_rows
from halo.data.collators.smpo import concatenate_pairs
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.entrypoints.model_setup import (
    default_padded_attn_implementation,
    default_training_rows_attn_implementation,
    evaluation_batch_size,
)
from halo.env import env_flag
from halo.kernels.head_logprobs import LowRankDelta
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.smpo_head import chunked_smpo_head_logprobs, gather_unique_rows, warm_smpo_head_kernels
from halo.model_loading.dtype import resolve_training_dtype
from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.segment_markers import (
    SegmentMarkers,
    document_ids,
    flattened_document_positions,
    segment_marker_kwargs,
    segment_markers_for,
)
from halo.runtime.ranks import is_global_main_process
from halo.trainers.head_projection import OutputEmbedding, resolve_output_embedding
from halo.trainers.hidden_state_forward import ProjectedModel, reject_backbone_without_image_inputs

logger = logging.getLogger(__name__)

SMPO_FAST_PATH_ENV = "HALO_SMPO_FAST_PATH"

_PREFERENCE_BATCH_KEYS = frozenset(
    {f"{side}_{suffix}" for side in ("prompt", "chosen", "rejected") for suffix in ("input_ids", "attention_mask")}
)
_INSTALLED_ATTR = "_halo_smpo_fast_path_installed"
_PLAN_CACHE_ATTR = "_halo_smpo_fast_plan_cache"


def smpo_fast_path_enabled() -> bool:
    """Whether the opt-in SMPO fast path is enabled (default off)."""
    return env_flag(SMPO_FAST_PATH_ENV, False)


def resolve_smpo_attn_default(
    model_config,
    smpo_config,
    args,
    parallelism_config,
    *,
    is_vlm: bool,
) -> str | None:
    """Attention request for ``scripts/training/preference/smpo.py``.

    Off, VLM, CP or PP keeps stock :func:`default_padded_attn_implementation`. On text-only non-CP non-PP runs with
    ``HALO_SMPO_FAST_PATH=1``, routes through :func:`default_training_rows_attn_implementation` (with
    ``padding_free=True``) so unpinned models resolve varlen FlashAttention (FA3 on Hopper, FA4 on Blackwell, FA2 on
    Ada/Ampere) instead of falling back to padded SDPA, while pinned backends (e.g. ``sdpa`` on Gemma 4) stay pinned.
    """
    if not smpo_fast_path_enabled() or is_vlm or parallelism_config.is_cp_mode or parallelism_config.is_pp_mode:
        return default_padded_attn_implementation(
            model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
        )
    return default_training_rows_attn_implementation(
        model_config,
        packing=False,
        padding_free=True,
        per_device_train_batch_size=smpo_config.per_device_train_batch_size,
        per_device_eval_batch_size=evaluation_batch_size(smpo_config),
        dtype=resolve_training_dtype(smpo_config),
    )


@dataclass(frozen=True)
class _SMPOFastPlan:
    """Per-model capabilities resolved once: projected backbone/head, padding-free eligibility, and segment markers."""

    projected: ProjectedModel | None
    can_project_vlm: bool
    use_padding_free: bool
    markers: SegmentMarkers


def _unwrap_model(trainer, model: nn.Module) -> nn.Module:
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None:
        return accelerator.unwrap_model(model)
    return model


def _try_resolve_projected(base: nn.Module) -> tuple[ProjectedModel | None, bool]:
    try:
        transform = resolve_head_transform(base)
        head: OutputEmbedding = resolve_output_embedding(base, transform)
        backbone = hidden_state_backbone(base)
    except (TypeError, ValueError, AttributeError):
        return None, False
    if backbone is None or backbone is base:
        return None, False
    try:
        reject_backbone_without_image_inputs(base)
        can_project_vlm = True
    except ValueError:
        can_project_vlm = False
    return ProjectedModel(backbone=backbone, head=head), can_project_vlm


def _can_auto_padding_free(trainer, base: nn.Module, attn_impl: str | None) -> bool:
    if getattr(trainer, "is_vlm", False):
        return False
    if getattr(trainer, "cp_config", None) is not None or getattr(trainer, "_pp_runner", None) is not None:
        return False
    if getattr(trainer.args, "padding_free", False):
        return True
    if not is_flash_attn_implementation(attn_impl):
        return False
    try:
        reject_multi_document_rows(
            base.config,
            "padding_free",
            attn_impl=attn_impl,
            allow_cross_document_linear_attention=getattr(
                trainer.args, "allow_cross_document_linear_attention", False
            ),
            keeps_packed_rows=False,
            varlen_rows=True,
        )
    except ValueError:
        return False
    return True


def _resolve_plan(trainer, model: nn.Module) -> _SMPOFastPlan:
    unwrapped = _unwrap_model(trainer, model)
    base = base_transformers_model(unwrapped)
    cache: dict[int, _SMPOFastPlan] = getattr(trainer, _PLAN_CACHE_ATTR, None)
    if cache is None:
        cache = {}
        setattr(trainer, _PLAN_CACHE_ATTR, cache)
    key = id(base)
    cached = cache.get(key)
    if cached is not None:
        return cached

    config = getattr(base, "config", None)
    attn_impl = effective_attn_implementation(config) if config is not None else None
    projected, can_project_vlm = _try_resolve_projected(base)
    use_padding_free = config is not None and _can_auto_padding_free(trainer, base, attn_impl)

    trainer_markers = getattr(trainer, "_segment_markers", None)
    if trainer_markers is not None and getattr(trainer.args, "padding_free", False):
        markers = trainer_markers
    else:
        family_markers = segment_markers_for(config) if config is not None else SegmentMarkers()
        markers = SegmentMarkers(
            seq_idx=family_markers.seq_idx,
            cu_seq_lens=family_markers.cu_seq_lens or is_flash_attn_implementation(attn_impl),
        )

    plan = _SMPOFastPlan(
        projected=projected,
        can_project_vlm=can_project_vlm,
        use_padding_free=use_padding_free,
        markers=markers,
    )
    cache[key] = plan
    return plan


def _warm_head_for_plan(plan: _SMPOFastPlan, model: nn.Module) -> None:
    if plan.projected is None:
        return
    linear = plan.projected.head.linear
    weight = getattr(linear, "weight", None)
    if weight is None or weight.device.type != "cuda":
        return
    transform = plan.projected.head.transform
    vocab_width = transform.vocab_size if transform.vocab_size is not None else weight.shape[0]
    tuner = plan.projected.head.tuner
    has_adapter_bias = False
    if tuner is not None and not tuner.disable_adapters and not tuner.merged:
        for adapter in tuner.active_adapters:
            if adapter in tuner.lora_B and getattr(tuner.lora_B[adapter], "bias", None) is not None:
                has_adapter_bias = True
                break
    has_bias = getattr(linear, "bias", None) is not None or has_adapter_bias
    dtype = weight.dtype
    if dtype == torch.float32 and next((p.dtype for p in model.parameters() if p.dtype == torch.bfloat16), None):
        dtype = torch.bfloat16
    warm_smpo_head_kernels(
        weight.device,
        vocab_width,
        dtype,
        has_bias=has_bias,
        logit_scale=transform.logit_scale,
        softcap=transform.softcap,
    )


def _redirection_for(trainer) -> _ForwardRedirection:
    fr = getattr(trainer, "_forward_redirection", None)
    if fr is None:
        fr = _ForwardRedirection()
        trainer._forward_redirection = fr
    return fr


def _pack_padding_free_inputs(
    batch: dict[str, torch.Tensor],
    *,
    pad_token_id: int,
    real_pairs: int | None,
    markers: SegmentMarkers,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None:
    """Pack a preference batch straight into ``[1, T_real]`` with one tiny host read of per-row lengths.

    Returns ``(backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, n_chosen_sup)``,
    or ``None`` if the batch has zero real tokens.
    """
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
        for i in range(num_chosen):
            if p_list[i] > 0:
                pieces.append(prompt_ids[i, lp - p_list[i] :])
            if c_list[i] > 0:
                pieces.append(chosen_ids[i, : c_list[i]])
        for i in range(num_chosen):
            if p_list[i] > 0:
                pieces.append(prompt_ids[i, lp - p_list[i] :])
            if r_list[i] > 0:
                pieces.append(rejected_ids[i, : r_list[i]])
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

        return backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, n_chosen_sup

    # Arbitrary non-contiguous mask fallback: reuse concatenate_pairs + exact mask selection.
    concat_batch = concatenate_pairs(batch, pad_token_id, 1)
    input_ids = concat_batch["input_ids"].to(device)
    attention_mask = concat_batch["attention_mask"].to(device)
    labels = concat_batch["labels"].to(device)
    if real_pairs is not None and real_pairs < num_chosen:
        pair = torch.arange(labels.size(0), device=device) % num_chosen
        labels = labels.masked_fill((pair >= real_pairs).unsqueeze(1), LABEL_IGNORE_INDEX)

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
    return backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, n_chosen_sup


def _pack_trimmed_padded_inputs(
    batch: dict[str, torch.Tensor],
    *,
    pad_token_id: int,
    real_pairs: int | None,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Build flushed-left padded inputs, trimming trailing all-pad columns when no vision tensors are present."""
    concat_batch = concatenate_pairs(batch, pad_token_id, 1)
    num_chosen = concat_batch["num_chosen"]
    input_ids = concat_batch["input_ids"].to(device, non_blocking=True)
    attention_mask = concat_batch["attention_mask"].to(device, non_blocking=True)
    labels = concat_batch["labels"].to(device, non_blocking=True)
    if real_pairs is not None and real_pairs < num_chosen:
        pair = torch.arange(labels.size(0), device=device) % num_chosen
        labels = labels.masked_fill((pair >= real_pairs).unsqueeze(1), LABEL_IGNORE_INDEX)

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

    return backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, int(n_chosen_sup)


def _run_projected_smpo_forward(
    trainer,
    model: nn.Module,
    unwrapped: nn.Module,
    projected: ProjectedModel,
    *,
    backbone_inputs: dict[str, Any],
    sup_positions: torch.Tensor,
    sup_targets: torch.Tensor,
    sup_row_ids: torch.Tensor,
    row_sup_counts: torch.Tensor,
    num_chosen: int,
    n_chosen_sup: int,
) -> dict[str, torch.Tensor]:
    vocab_width_box = [0]

    def _projected_body(**fwd_kwargs):
        bump_forward_generation()
        hidden = projected.backbone(**fwd_kwargs).last_hidden_state
        head = projected.head.projector()
        if head.adapters:
            gathered = [
                gather_unique_rows(inp.reshape(-1, inp.size(-1)), sup_positions) for inp in head.head_inputs(hidden)
            ]
            scaled_sup, *dropped_sup = gathered
        else:
            gathered_hidden = gather_unique_rows(hidden.reshape(-1, hidden.size(-1)), sup_positions)
            scaled_sup = head.transform.scale_hidden(gathered_hidden)
            dropped_sup = []
        bias = head.bias
        for adapter in head.adapters:
            if adapter.lora_b_bias is not None:
                scaled_bias = adapter.lora_b_bias * adapter.scaling
                bias = scaled_bias if bias is None else bias + scaled_bias
        low_rank = [
            LowRankDelta(x, adapter.lora_a, adapter.lora_b, adapter.scaling)
            for adapter, x in zip(head.adapters, dropped_sup, strict=True)
        ]
        sup_logps, sup_logit_sums = chunked_smpo_head_logprobs(
            scaled_sup,
            head.weight,
            sup_targets,
            bias,
            logit_scale=head.transform.logit_scale,
            softcap=head.transform.softcap,
            low_rank=low_rank,
        )
        vocab_width_box[0] = head.width
        return sup_logps, sup_logit_sums

    sup_logps, sup_logit_sums = _redirection_for(trainer)(model, unwrapped, _projected_body, **backbone_inputs)
    vocab_width = vocab_width_box[0]
    n_total_sup = sup_logps.numel()
    n_rejected_sup = n_total_sup - n_chosen_sup

    chosen_sup_logps = sup_logps[:n_chosen_sup]
    rejected_sup_logps = sup_logps[n_chosen_sup:]

    # Pre-clip NLL for the SFT term (matches SMPOTrainer.concatenated_forward).
    chosen_sft_loss = (-chosen_sup_logps).sum() / max(n_chosen_sup, 1)
    rejected_sft_loss = (-rejected_sup_logps).sum() / max(n_rejected_sup, 1)

    # Detached fp32 logit means (matches masked_logit_mean).
    with torch.no_grad():
        mean_chosen_logits = sup_logit_sums[:n_chosen_sup].sum() / max(n_chosen_sup * vocab_width, 1)
        mean_rejected_logits = sup_logit_sums[n_chosen_sup:].sum() / max(n_rejected_sup * vocab_width, 1)

    # Zero-sync contiguous-slice log-prob clipping (matches SMPOObjective.clip_log_probs).
    objective = trainer.objective
    if (
        objective.lower_clip_percentile is not None
        or objective.upper_clip_percentile is not None
        or objective.min_log_prob is not None
    ):
        if objective.lower_clip_percentile is not None and n_rejected_sup > 0:
            lower_bound = torch.quantile(rejected_sup_logps.detach().float(), objective.lower_clip_percentile).to(
                rejected_sup_logps.dtype
            )
            rejected_sup_logps = torch.where(rejected_sup_logps < lower_bound, lower_bound, rejected_sup_logps)
        if objective.upper_clip_percentile is not None and n_chosen_sup > 0:
            upper_bound = torch.quantile(chosen_sup_logps.detach().float(), objective.upper_clip_percentile).to(
                chosen_sup_logps.dtype
            )
            chosen_sup_logps = torch.where(chosen_sup_logps > upper_bound, upper_bound, chosen_sup_logps)
        if objective.min_log_prob is not None and n_rejected_sup > 0:
            rejected_sup_logps = torch.where(
                rejected_sup_logps < objective.min_log_prob, objective.min_log_prob, rejected_sup_logps
            )
        clipped_sup = torch.cat([chosen_sup_logps, rejected_sup_logps], dim=0)
    else:
        clipped_sup = sup_logps

    logp_sums = clipped_sup.new_zeros(2 * num_chosen).scatter_add(0, sup_row_ids, clipped_sup)
    seq_logps = logp_sums / row_sup_counts.clamp(min=1)

    return {
        "chosen_logps": seq_logps[:num_chosen],
        "rejected_logps": seq_logps[num_chosen:],
        "mean_chosen_logits": mean_chosen_logits,
        "mean_rejected_logits": mean_rejected_logits,
        "chosen_sft_loss": chosen_sft_loss,
        "rejected_sft_loss": rejected_sft_loss,
    }


def install_smpo_fast_path(trainer, *, force: bool = False) -> bool:
    """Bind the SMPO fast path onto ``trainer`` when ``HALO_SMPO_FAST_PATH=1`` (or ``force=True`` in tests).

    Idempotent. Returns ``True`` if installed, ``False`` if disabled.
    """
    if not force and not smpo_fast_path_enabled():
        return False
    if getattr(trainer, _INSTALLED_ATTR, False):
        return True

    orig_concatenated_forward = trainer.concatenated_forward

    model = getattr(trainer, "model", None)
    if model is not None:
        plan = _resolve_plan(trainer, model)
        _warm_head_for_plan(plan, model)
        if is_global_main_process():
            mode = "padding_free" if plan.use_padding_free else "trimmed_padded"
            head_mode = "chunked_triton_head" if plan.projected is not None else "stock_head"
            logger.info(f"HALO_SMPO_FAST_PATH=1 active on SMPOTrainer ({mode}, {head_mode})")

    @functools.wraps(orig_concatenated_forward)
    def fast_concatenated_forward(
        fwd_model: nn.Module, batch: dict[str, torch.Tensor], real_pairs: int | None = None
    ) -> dict[str, torch.Tensor]:
        if getattr(trainer, "cp_config", None) is not None or getattr(trainer, "_pp_runner", None) is not None:
            return orig_concatenated_forward(fwd_model, batch, real_pairs)

        plan = _resolve_plan(trainer, fwd_model)
        has_vision = any(key not in _PREFERENCE_BATCH_KEYS for key in batch)
        if plan.projected is None or (has_vision and not plan.can_project_vlm):
            return orig_concatenated_forward(fwd_model, batch, real_pairs)

        device = fwd_model.device if hasattr(fwd_model, "device") else next(fwd_model.parameters()).device
        unwrapped = _unwrap_model(trainer, fwd_model)

        if plan.use_padding_free and not has_vision:
            packed = _pack_padding_free_inputs(
                batch,
                pad_token_id=trainer.pad_token_id,
                real_pairs=real_pairs,
                markers=plan.markers,
                device=device,
            )
            if packed is None:
                return orig_concatenated_forward(fwd_model, batch, real_pairs)
            backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, n_chosen_sup = packed
        else:
            (
                backbone_inputs,
                sup_positions,
                sup_targets,
                sup_row_ids,
                row_sup_counts,
                num_chosen,
                n_chosen_sup,
            ) = _pack_trimmed_padded_inputs(
                batch,
                pad_token_id=trainer.pad_token_id,
                real_pairs=real_pairs,
                device=device,
            )

        return _run_projected_smpo_forward(
            trainer,
            fwd_model,
            unwrapped,
            plan.projected,
            backbone_inputs=backbone_inputs,
            sup_positions=sup_positions,
            sup_targets=sup_targets,
            sup_row_ids=sup_row_ids,
            row_sup_counts=row_sup_counts,
            num_chosen=num_chosen,
            n_chosen_sup=n_chosen_sup,
        )

    trainer.concatenated_forward = fast_concatenated_forward
    setattr(trainer, _INSTALLED_ATTR, True)
    return True
