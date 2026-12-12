"""Opt-in SMPO training fast path (``HALO_SMPO_FAST_PATH`` and ``HALO_SMPO_PROMPT_ONCE``): varlen padding-free or
prompt-once-per-pair flattening on flash-attention models (tail-trimmed padded on SDPA/VLM models), flash attention
default on unpinned text runs, optional cross-rank DP balance (``HALO_SMPO_DP_BALANCE``), and a supervised-only
chunked Triton LM-head that never materializes ``[2B, L, V]`` logits or ``dlogits``. Off by default; switched off,
SMPO runs the stock path untouched."""

from __future__ import annotations

import functools
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from trl.models.utils import _ForwardRedirection

from halo.data.collators.collator_rules import evaluation_batch_size, reject_multi_document_rows
from halo.data.collators.preference_rows import PreferenceRows
from halo.data.collators.preference_rows import pack_padding_free_inputs as _pack_padding_free_inputs
from halo.data.collators.preference_rows import pack_trimmed_padded_inputs as _pack_trimmed_padded_inputs
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.entrypoints.model_setup import (
    default_padded_attn_implementation,
    default_training_rows_attn_implementation,
)
from halo.entrypoints.smpo_balance import ScoreReturn, balance_documents, balance_prompt_pairs
from halo.env import env_flag, smpo_prompt_once_enabled
from halo.kernels.head_logprobs import LowRankDelta
from halo.kernels.smpo_head import chunked_smpo_head_logprobs, gather_unique_rows, warm_smpo_head_kernels
from halo.kernels.smpo_prompt_once import (
    PROMPT_ONCE_PLAN_KEY,
    build_prompt_once_plan,
    gather_prompt_once_rows,
)
from halo.model_loading.dtype import resolve_training_dtype
from halo.models.attention.gpt_oss_sinks import has_live_attention_sinks
from halo.models.attention.layout import has_latent_attention
from halo.models.attention.prefix_lm import has_prefix_lm_attention
from halo.models.attention.prompt_once import install_prompt_once_attention
from halo.models.attention.selection import (
    effective_attn_implementation,
    has_attention_logit_softcap,
    is_flash_attn_implementation,
)
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import expert_load_token_weights, has_balancing_routers
from halo.models.moe.family_specs import find_moe_family_spec_for_config
from halo.models.segment_markers import SegmentMarkers, segment_markers_for
from halo.runtime.ranks import is_global_main_process
from halo.trainers.head_projection import OutputEmbedding, resolve_output_embedding
from halo.trainers.hidden_state_forward import ProjectedModel, reject_backbone_without_image_inputs

logger = logging.getLogger(__name__)

SMPO_FAST_PATH_ENV = "HALO_SMPO_FAST_PATH"

_PREFERENCE_BATCH_KEYS = frozenset(
    {f"{side}_{suffix}" for side in ("prompt", "chosen", "rejected") for suffix in ("input_ids", "attention_mask")}
)
_PROMPT_ONCE_ATTN_IMPLS = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4", "sdpa"})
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
    if (
        not (smpo_fast_path_enabled() or smpo_prompt_once_enabled())
        or is_vlm
        or parallelism_config.is_cp_mode
        or parallelism_config.is_pp_mode
    ):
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
    """Per-model capabilities resolved once: projected backbone/head, padding-free/prompt-once eligibility, markers."""

    projected: ProjectedModel | None
    can_project_vlm: bool
    use_padding_free: bool
    use_prompt_once: bool
    sliding_window: int | None
    needs_expert_load_weights: bool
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


def _can_prompt_once(trainer, base: nn.Module, attn_impl: str | None, markers: SegmentMarkers) -> bool:
    if getattr(trainer, "is_vlm", False):
        return False
    if getattr(trainer, "cp_config", None) is not None or getattr(trainer, "_pp_runner", None) is not None:
        return False
    if attn_impl not in _PROMPT_ONCE_ATTN_IMPLS:
        return False
    if markers.seq_idx:
        return False
    config = getattr(base, "config", None)
    if config is None:
        return False
    if has_live_attention_sinks(base):
        return False
    if has_attention_logit_softcap(config) or has_prefix_lm_attention(config) or has_latent_attention(config):
        return False
    tcfg = text_config(config)
    if getattr(tcfg, "num_kv_shared_layers", 0):
        return False
    spec = find_moe_family_spec_for_config(config)
    if spec is not None and (
        spec.eager_only_attention
        or spec.toolkit_attention
        or spec.unmarked_sequence_mixer
        or spec.attention_reads_row_positions
    ):
        return False
    return install_prompt_once_attention(base)


def _resolve_plan(trainer, model: nn.Module, *, prompt_once: bool = False) -> _SMPOFastPlan:
    unwrapped = _unwrap_model(trainer, model)
    base = base_transformers_model(unwrapped)
    cache: dict[tuple[int, bool], _SMPOFastPlan] = getattr(trainer, _PLAN_CACHE_ATTR, None)
    if cache is None:
        cache = {}
        setattr(trainer, _PLAN_CACHE_ATTR, cache)
    key = (id(base), bool(prompt_once))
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

    use_prompt_once = bool(prompt_once) and config is not None and _can_prompt_once(trainer, base, attn_impl, markers)
    sliding_window = getattr(text_config(config), "sliding_window", None) if config is not None else None
    needs_expert_load_weights = use_prompt_once and has_balancing_routers(unwrapped)

    plan = _SMPOFastPlan(
        projected=projected,
        can_project_vlm=can_project_vlm,
        use_padding_free=use_padding_free,
        use_prompt_once=use_prompt_once,
        sliding_window=sliding_window,
        needs_expert_load_weights=needs_expert_load_weights,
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


def _pack_prompt_once_inputs(
    batch: dict[str, torch.Tensor],
    *,
    real_pairs: int | None,
    sliding_window: int | None,
    need_load_weights: bool,
    device: torch.device,
    balance: bool = False,
) -> (
    tuple[
        PreferenceRows,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        ScoreReturn | None,
    ]
    | None
):
    """Pack a preference batch as ``[P_0, C_0, ..., P_{B-1}, C_{B-1}, R_0, ..., R_{B-1}]`` (prompt once per pair).

    Returns ``None`` on non-contiguous masks or zero-prompt batches so the caller falls back cleanly to padding-free.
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

    meta = torch.cat([p_lens, c_lens, r_lens, (p_std & c_std & r_std).all().to(p_lens.dtype).unsqueeze(0)])
    moved = score_return = None
    if balance:
        routed = balance_prompt_pairs(prompt_ids, chosen_ids, rejected_ids, meta)
        if routed is None:
            # All ranks saw the same invalid layout. Fall back together without a second exchange.
            return None
        moved, lengths, score_return = routed
        p_list, c_list, r_list = map(list, zip(*lengths, strict=True))
    else:
        meta_host = meta.cpu().tolist()
        p_list = meta_host[:num_chosen]
        c_list = meta_host[num_chosen : 2 * num_chosen]
        r_list = meta_host[2 * num_chosen : 3 * num_chosen]
        if not meta_host[-1] or sum(p_list) == 0:
            return None

    lp = prompt_ids.size(1)
    pieces: list[torch.Tensor] = []
    pos_parts: list[torch.Tensor] = []
    p_starts: list[int] = [0] * num_chosen
    c_starts: list[int] = [0] * num_chosen
    r_starts: list[int] = [0] * num_chosen
    offset = 0

    for i in range(num_chosen):
        p_len = p_list[i]
        c_len = c_list[i]
        p_starts[i] = offset
        if p_len > 0:
            pieces.append(prompt_ids[i, lp - p_len :] if moved is None else moved[3 * i])
            pos_parts.append(torch.arange(p_len, dtype=torch.long))
            offset += p_len
        c_starts[i] = offset
        if c_len > 0:
            pieces.append(chosen_ids[i, :c_len] if moved is None else moved[3 * i + 1])
            pos_parts.append(torch.arange(p_len, p_len + c_len, dtype=torch.long))
            offset += c_len

    for i in range(num_chosen):
        p_len = p_list[i]
        r_len = r_list[i]
        r_starts[i] = offset
        if r_len > 0:
            pieces.append(rejected_ids[i, :r_len] if moved is None else moved[3 * i + 2])
            pos_parts.append(torch.arange(p_len, p_len + r_len, dtype=torch.long))
            offset += r_len

    if not pieces:
        return None

    flat_input_ids = torch.cat(pieces, dim=0).unsqueeze(0)
    position_ids = torch.cat(pos_parts, dim=0).unsqueeze(0).to(device, non_blocking=True)

    sup_pos_parts: list[torch.Tensor] = []
    sup_tgt_pos_parts: list[torch.Tensor] = []
    sup_row_parts: list[torch.Tensor] = []
    unique_slot_list: list[int] = []
    dup_slot_list: list[int] = []
    row_sup_counts_list = [0] * (2 * num_chosen)
    slot_cursor = 0

    # Chosen supervised slots first (contiguous [:n_chosen_sup]).
    for i in range(kept_pairs):
        p_len = p_list[i]
        c_len = c_list[i]
        if c_len == 0:
            continue
        if p_len > 0:
            # P_i[-1] predicts C_i[0], and C_i[0..c_len-2] predict C_i[1..c_len-1]; contiguous in Group A.
            sup_pos_parts.append(torch.arange(p_starts[i] + p_len - 1, c_starts[i] + c_len - 1, dtype=torch.long))
            sup_tgt_pos_parts.append(torch.arange(c_starts[i], c_starts[i] + c_len, dtype=torch.long))
            n_sup = c_len
        elif c_len > 1:
            sup_pos_parts.append(torch.arange(c_starts[i], c_starts[i] + c_len - 1, dtype=torch.long))
            sup_tgt_pos_parts.append(torch.arange(c_starts[i] + 1, c_starts[i] + c_len, dtype=torch.long))
            n_sup = c_len - 1
        else:
            continue
        sup_row_parts.append(torch.full((n_sup,), i, dtype=torch.long))
        row_sup_counts_list[i] = n_sup
        unique_slot_list.extend(range(slot_cursor, slot_cursor + n_sup))
        slot_cursor += n_sup

    n_chosen_sup = slot_cursor

    # Rejected supervised slots second (contiguous [n_chosen_sup:]).
    for i in range(kept_pairs):
        p_len = p_list[i]
        c_len = c_list[i]
        r_len = r_list[i]
        if r_len == 0:
            continue
        if p_len > 0:
            # First target R_i[0] is predicted from shared prompt boundary P_i[-1].
            sup_pos_parts.append(torch.tensor([p_starts[i] + p_len - 1], dtype=torch.long))
            sup_tgt_pos_parts.append(torch.tensor([r_starts[i]], dtype=torch.long))
            if c_len > 0:
                dup_slot_list.append(slot_cursor)
            else:
                unique_slot_list.append(slot_cursor)
            slot_cursor += 1
            if r_len > 1:
                sup_pos_parts.append(torch.arange(r_starts[i], r_starts[i] + r_len - 1, dtype=torch.long))
                sup_tgt_pos_parts.append(torch.arange(r_starts[i] + 1, r_starts[i] + r_len, dtype=torch.long))
                unique_slot_list.extend(range(slot_cursor, slot_cursor + r_len - 1))
                slot_cursor += r_len - 1
            n_sup = r_len
        elif r_len > 1:
            sup_pos_parts.append(torch.arange(r_starts[i], r_starts[i] + r_len - 1, dtype=torch.long))
            sup_tgt_pos_parts.append(torch.arange(r_starts[i] + 1, r_starts[i] + r_len, dtype=torch.long))
            n_sup = r_len - 1
            unique_slot_list.extend(range(slot_cursor, slot_cursor + n_sup))
            slot_cursor += n_sup
        else:
            continue
        sup_row_parts.append(torch.full((n_sup,), num_chosen + i, dtype=torch.long))
        row_sup_counts_list[num_chosen + i] = n_sup

    if score_return is not None:
        # The projection uses worker slots, but all reductions use the original source group.
        row_sup_counts_list = [score_return.sizes[i] for i in score_return.order]
        n_chosen_sup = sum(row_sup_counts_list[:num_chosen])
        sup_row_parts = [torch.full((n,), i, dtype=torch.long) for i, n in enumerate(row_sup_counts_list)]

    if sup_pos_parts:
        sup_positions = torch.cat(sup_pos_parts, dim=0).to(device, non_blocking=True)
        sup_tgt_positions = torch.cat(sup_tgt_pos_parts, dim=0).to(device, non_blocking=True)
        sup_row_ids = torch.cat(sup_row_parts, dim=0).to(device, non_blocking=True)
        sup_targets = flat_input_ids[0].index_select(0, sup_tgt_positions)
    else:
        sup_positions = torch.empty((0,), device=device, dtype=torch.long)
        sup_row_ids = torch.empty((0,), device=device, dtype=torch.long)
        sup_targets = torch.empty((0,), device=device, dtype=torch.long)

    unique_slots = torch.tensor(unique_slot_list, dtype=torch.long).to(device, non_blocking=True)
    dup_slots = torch.tensor(dup_slot_list, dtype=torch.long).to(device, non_blocking=True)
    row_sup_counts = torch.tensor(row_sup_counts_list, dtype=torch.float32).to(device, non_blocking=True)

    po_plan = build_prompt_once_plan(
        p_list,
        c_list,
        r_list,
        device=device,
        sliding_window=sliding_window,
        need_load_weights=need_load_weights,
    )
    backbone_inputs: dict[str, Any] = {
        "input_ids": flat_input_ids,
        "position_ids": position_ids,
        "use_cache": False,
        PROMPT_ONCE_PLAN_KEY: po_plan,
    }
    rows = PreferenceRows(
        backbone_inputs=backbone_inputs,
        positions=sup_positions,
        targets=sup_targets,
        row_ids=sup_row_ids,
        row_counts=row_sup_counts,
        num_chosen=num_chosen,
        n_chosen_sup=n_chosen_sup,
    )
    return rows, unique_slots, dup_slots, po_plan.expert_load_weights, score_return


def _run_projected_smpo_forward(
    trainer,
    model: nn.Module,
    unwrapped: nn.Module,
    projected: ProjectedModel,
    rows: PreferenceRows,
    *,
    unique_slots: torch.Tensor | None = None,
    dup_slots: torch.Tensor | None = None,
    expert_weights: torch.Tensor | None = None,
    score_return: ScoreReturn | None = None,
) -> dict[str, torch.Tensor]:
    backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, n_chosen_sup = rows
    vocab_width_box = [0]

    def _gather(flat_rows: torch.Tensor) -> torch.Tensor:
        if unique_slots is not None and dup_slots is not None:
            return gather_prompt_once_rows(flat_rows, sup_positions, unique_slots, dup_slots)
        return gather_unique_rows(flat_rows, sup_positions)

    def _projected_body(**fwd_kwargs):
        bump_forward_generation()
        load_ctx = expert_load_token_weights(expert_weights) if expert_weights is not None else nullcontext()
        with load_ctx:
            hidden = projected.backbone(**fwd_kwargs).last_hidden_state
        head = projected.head.projector()
        if head.adapters:
            gathered = [_gather(inp.reshape(-1, inp.size(-1))) for inp in head.head_inputs(hidden)]
            scaled_sup, *dropped_sup = gathered
        else:
            gathered_hidden = _gather(hidden.reshape(-1, hidden.size(-1)))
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
    if score_return is not None:
        sup_logps, sup_logit_sums = score_return.restore(sup_logps, sup_logit_sums)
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


def install_smpo_fast_path(trainer, *, force: bool = False, prompt_once: bool | None = None) -> bool:
    """Bind the SMPO fast path onto ``trainer`` when ``HALO_SMPO_FAST_PATH=1`` or ``HALO_SMPO_PROMPT_ONCE=1``.

    Idempotent. Returns ``True`` if installed, ``False`` if disabled.
    """
    prompt_once_active = smpo_prompt_once_enabled() if prompt_once is None else bool(prompt_once)
    if not force and not smpo_fast_path_enabled() and not prompt_once_active:
        return False
    if getattr(trainer, _INSTALLED_ATTR, False):
        return True

    dp_balance = env_flag("HALO_SMPO_DP_BALANCE", False)
    balance_pairs = dp_balance and env_flag("HALO_SMPO_DP_BALANCE_PAIRS", False)
    orig_concatenated_forward = trainer.concatenated_forward

    model = getattr(trainer, "model", None)
    if model is not None:
        plan = _resolve_plan(trainer, model, prompt_once=prompt_once_active)
        if dp_balance:
            parallel = trainer.parallelism_config
            config = base_transformers_model(_unwrap_model(trainer, model)).config.get_text_config()
            if not (
                parallel.world_size == parallel.data_parallel_size
                and config.model_type == "gpt_oss"
                and not config.attention_dropout
                and trainer._moe_balancing in ("auto", "none")
                and not trainer.is_vlm
                and plan.projected is not None
                and (plan.use_prompt_once or (plan.use_padding_free and plan.markers.cu_seq_lens))
                and (not prompt_once_active or plan.use_prompt_once)
                and not plan.markers.seq_idx
            ):
                raise ValueError(
                    "HALO_SMPO_DP_BALANCE requires packed gpt-oss text, pure DP, no dropout or bias update"
                )
            if is_global_main_process():
                unit = "pairs" if balance_pairs or plan.use_prompt_once else "documents"
                logger.info(
                    f"HALO_SMPO_DP_BALANCE=1 active on SMPOTrainer ({unit}, DP{parallel.world_size}, source loss)"
                )
        _warm_head_for_plan(plan, model)
        if is_global_main_process():
            if plan.use_prompt_once:
                mode = "prompt_once"
            elif plan.use_padding_free:
                mode = "padding_free"
            else:
                mode = "trimmed_padded"
            head_mode = "chunked_triton_head" if plan.projected is not None else "stock_head"
            flag_name = "HALO_SMPO_PROMPT_ONCE=1" if plan.use_prompt_once else "HALO_SMPO_FAST_PATH=1"
            logger.info(f"{flag_name} active on SMPOTrainer ({mode}, {head_mode})")

    trainer.smpo_path_counts = counts = {"projected": 0, "once": 0, "balanced": 0, "stock": 0}

    def stock(reason, fwd_model, batch, real_pairs):
        counts["stock"] += 1
        logger.warning("SMPO fallback to stock: %s", reason)
        return orig_concatenated_forward(fwd_model, batch, real_pairs)

    @functools.wraps(orig_concatenated_forward)
    def fast_concatenated_forward(
        fwd_model: nn.Module, batch: dict[str, torch.Tensor], real_pairs: int | None = None
    ) -> dict[str, torch.Tensor]:
        if getattr(trainer, "cp_config", None) is not None or getattr(trainer, "_pp_runner", None) is not None:
            return stock("CP or PP", fwd_model, batch, real_pairs)

        po_now = smpo_prompt_once_enabled() if prompt_once is None else bool(prompt_once)
        plan = _resolve_plan(trainer, fwd_model, prompt_once=po_now)
        has_vision = any(key not in _PREFERENCE_BATCH_KEYS for key in batch)
        if plan.projected is None or (has_vision and not plan.can_project_vlm):
            return stock("no projection", fwd_model, batch, real_pairs)

        device = fwd_model.device if hasattr(fwd_model, "device") else next(fwd_model.parameters()).device
        unwrapped = _unwrap_model(trainer, fwd_model)

        unique_slots: torch.Tensor | None = None
        dup_slots: torch.Tensor | None = None
        expert_weights: torch.Tensor | None = None
        packed_po = None
        score_return = None
        balance = dp_balance and real_pairs is None and not has_vision and trainer.parallelism_config.world_size > 1

        if plan.use_prompt_once and not has_vision:
            packed_po = _pack_prompt_once_inputs(
                batch,
                real_pairs=real_pairs,
                sliding_window=plan.sliding_window,
                need_load_weights=plan.needs_expert_load_weights,
                balance=balance,
                device=device,
            )

        if po_now and packed_po is None:
            logger.warning("SMPO prompt-once fallback to ordinary packing: unsupported model or batch layout")
        if packed_po is not None:
            rows, unique_slots, dup_slots, expert_weights, score_return = packed_po
        elif plan.use_padding_free and not has_vision:
            packed = _pack_padding_free_inputs(
                batch,
                pad_token_id=trainer.pad_token_id,
                real_pairs=real_pairs,
                markers=plan.markers,
                device=device,
            )
            if packed is None:
                return stock("empty pack", fwd_model, batch, real_pairs)
            if balance and not plan.use_prompt_once:
                backbone_inputs, sup_positions, sup_targets, score_return = balance_documents(
                    packed.backbone_inputs, packed.row_counts, pairs=balance_pairs
                )
                rows = packed._replace(
                    backbone_inputs=backbone_inputs,
                    positions=sup_positions,
                    targets=sup_targets,
                )
            else:
                rows = packed
        else:
            rows = _pack_trimmed_padded_inputs(
                batch,
                pad_token_id=trainer.pad_token_id,
                real_pairs=real_pairs,
                device=device,
            )

        counts["projected"] += 1
        counts["once"] += int(packed_po is not None)
        counts["balanced"] += int(score_return is not None)
        if counts["projected"] == 1:
            logger.info("SMPO first projected call: %s", counts)
        return _run_projected_smpo_forward(
            trainer,
            fwd_model,
            unwrapped,
            plan.projected,
            rows,
            unique_slots=unique_slots,
            dup_slots=dup_slots,
            expert_weights=expert_weights,
            score_return=score_return,
        )

    trainer.concatenated_forward = fast_concatenated_forward
    setattr(trainer, _INSTALLED_ATTR, True)
    return True
