"""Opt-in SMPO training fast path (``HALO_SMPO_FAST_PATH``): varlen padding-free flattening on flash-attention
models (tail-trimmed padded on SDPA/VLM models), flash attention default on unpinned text runs, and a supervised-only
chunked Triton LM-head that never materializes ``[2B, L, V]`` logits or ``dlogits``. Off by default; switched off,
SMPO runs the stock path untouched."""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass

import torch
import torch.nn as nn
from trl.models.utils import _ForwardRedirection

from halo.data.collators.collator_rules import evaluation_batch_size, reject_multi_document_rows
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.entrypoints.model_setup import (
    default_padded_attn_implementation,
    default_training_rows_attn_implementation,
)
from halo.entrypoints.smpo_balance import balance_documents
from halo.entrypoints.smpo_packing import PackedBatch, flat_documents
from halo.entrypoints.smpo_packing import pack_padding_free_inputs as _pack_padding_free_inputs
from halo.entrypoints.smpo_packing import pack_trimmed_padded_inputs as _pack_trimmed_padded_inputs
from halo.env import SMPO_FAST_PATH_ENV, env_flag, gemma4_smpo_two_group_enabled, smpo_fast_path_enabled
from halo.kernels.head_logprobs import LowRankDelta
from halo.kernels.smpo_head import chunked_smpo_head_logprobs, gather_unique_rows, warm_smpo_head_kernels
from halo.model_loading.dtype import resolve_training_dtype
from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation
from halo.models.families.gemma4_two_group import (
    apply_gemma4_two_group_patches,
    build_two_group_plan,
    is_gemma4_two_group_eligible,
    warm_gemma4_two_group_for_model,
)
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.segment_markers import SegmentMarkers, segment_markers_for
from halo.runtime.ranks import is_global_main_process
from halo.trainers.head_projection import OutputEmbedding, resolve_output_embedding
from halo.trainers.hidden_state_forward import ProjectedModel, reject_backbone_without_image_inputs

logger = logging.getLogger(__name__)

_PREFERENCE_BATCH_KEYS = frozenset(
    {f"{side}_{suffix}" for side in ("prompt", "chosen", "rejected") for suffix in ("input_ids", "attention_mask")}
)
_INSTALLED_ATTR = "_halo_smpo_fast_path_installed"
_PLAN_CACHE_ATTR = "_halo_smpo_fast_plan_cache"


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
    """Per-model capabilities resolved once: projected backbone/head, padding-free / two-group eligibility, and segment
    markers."""

    projected: ProjectedModel | None
    can_project_vlm: bool
    use_padding_free: bool
    use_gemma4_two_group: bool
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
    use_gemma4_two_group = (
        gemma4_smpo_two_group_enabled()
        and not use_padding_free
        and not getattr(trainer, "is_vlm", False)
        and getattr(trainer, "cp_config", None) is None
        and getattr(trainer, "_pp_runner", None) is None
        and is_gemma4_two_group_eligible(base)
    )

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
        use_gemma4_two_group=use_gemma4_two_group,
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


def _pack_gemma4_two_group_inputs(batch, *, model_config, real_pairs, device) -> PackedBatch | None:
    docs = flat_documents(batch, device)
    if docs is None:
        return None
    layout = build_two_group_plan(list(enumerate(docs.lengths)), model_config=model_config, device=device)
    if layout is None:
        return None
    plan, starts = layout
    packed = docs.pack(starts, real_pairs)
    packed.backbone_inputs["attention_mask"] = {"full_attention": plan, "sliding_attention": plan}
    return packed


def _run_projected_smpo_forward(
    trainer,
    model: nn.Module,
    unwrapped: nn.Module,
    projected: ProjectedModel,
    packed: PackedBatch,
    *,
    dp_balance: bool,
) -> dict[str, torch.Tensor]:
    backbone_inputs, sup_positions, sup_targets, sup_row_ids, row_sup_counts, num_chosen, n_chosen_sup = packed
    score_return = None
    if dp_balance:
        backbone_inputs, sup_positions, sup_targets, score_return = balance_documents(
            backbone_inputs, sup_positions, sup_targets, trainer.pad_token_id
        )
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


def install_smpo_fast_path(trainer, *, force: bool = False, moe_balancing: str | None = None) -> bool:
    """Bind the SMPO fast path onto ``trainer`` when ``HALO_SMPO_FAST_PATH=1`` or ``HALO_GEMMA4_SMPO_TWO_GROUP=1``
    (or ``force=True`` in tests).

    Idempotent. Returns ``True`` if installed, ``False`` if disabled.
    """
    two_group_on = gemma4_smpo_two_group_enabled()
    if not force and not smpo_fast_path_enabled() and not two_group_on:
        return False
    if getattr(trainer, _INSTALLED_ATTR, False):
        return True

    dp_balance = env_flag("HALO_SMPO_DP_BALANCE")
    if dp_balance and two_group_on:
        raise ValueError("HALO_SMPO_DP_BALANCE and HALO_GEMMA4_SMPO_TWO_GROUP require different row layouts")
    model = getattr(trainer, "model", None)
    if model is not None:
        plan = _resolve_plan(trainer, model)
        if not force and not smpo_fast_path_enabled() and not plan.use_gemma4_two_group:
            return False
        if dp_balance:
            parallel = trainer.parallelism_config
            config = base_transformers_model(_unwrap_model(trainer, model)).config.get_text_config()
            if not (
                parallel.world_size == parallel.data_parallel_size == 8
                and config.model_type == "gemma4_text"
                and not config.attention_dropout
                and moe_balancing == "none"
                and not trainer.is_vlm
                and plan.projected is not None
                and not plan.use_padding_free
            ):
                raise ValueError(
                    "HALO_SMPO_DP_BALANCE requires trimmed Gemma 4 text, DP8, no dropout or MoE balancing"
                )
            if is_global_main_process():
                logger.info("HALO_SMPO_DP_BALANCE=1 active on SMPOTrainer (rectangular documents, source loss)")
        if plan.use_gemma4_two_group:
            apply_gemma4_two_group_patches(force=True)
            warm_gemma4_two_group_for_model(base_transformers_model(_unwrap_model(trainer, model)))
        _warm_head_for_plan(plan, model)
        if is_global_main_process():
            if plan.use_padding_free:
                mode = "padding_free"
            elif plan.use_gemma4_two_group:
                mode = "two_group_flat"
            else:
                mode = "trimmed_padded"
            head_mode = "chunked_triton_head" if plan.projected is not None else "stock_head"
            flag = "HALO_GEMMA4_SMPO_TWO_GROUP=1" if plan.use_gemma4_two_group else f"{SMPO_FAST_PATH_ENV}=1"
            logger.info(f"{flag} active on SMPOTrainer ({mode}, {head_mode})")

    orig_concatenated_forward = trainer.concatenated_forward
    calls: dict[str, int] = {}
    trainer._smpo_path_calls = calls

    def count_path(path: str, fallback: str | None = None) -> None:
        calls[path] = calls.get(path, 0) + 1
        if fallback:
            logger.warning(f"SMPO fallback to {path} ({fallback}), call {calls[path]}")
        elif calls[path] == 1:
            logger.info(f"SMPO first call: {path}")

    @functools.wraps(orig_concatenated_forward)
    def fast_concatenated_forward(
        fwd_model: nn.Module, batch: dict[str, torch.Tensor], real_pairs: int | None = None
    ) -> dict[str, torch.Tensor]:
        if getattr(trainer, "cp_config", None) is not None or getattr(trainer, "_pp_runner", None) is not None:
            count_path("stock", "context or pipeline parallelism")
            return orig_concatenated_forward(fwd_model, batch, real_pairs)

        plan = _resolve_plan(trainer, fwd_model)
        has_vision = any(key not in _PREFERENCE_BATCH_KEYS for key in batch)
        if plan.projected is None or (has_vision and not plan.can_project_vlm):
            count_path("stock", "unsupported projection")
            return orig_concatenated_forward(fwd_model, batch, real_pairs)

        device = fwd_model.device if hasattr(fwd_model, "device") else next(fwd_model.parameters()).device
        unwrapped = _unwrap_model(trainer, fwd_model)

        packed = None
        fallback = None
        if plan.use_padding_free and not has_vision:
            path = "padding_free"
            packed = _pack_padding_free_inputs(
                batch,
                pad_token_id=trainer.pad_token_id,
                real_pairs=real_pairs,
                markers=plan.markers,
                device=device,
            )
            if packed is None:
                count_path("stock", "empty flat batch")
                return orig_concatenated_forward(fwd_model, batch, real_pairs)
        elif plan.use_gemma4_two_group and not has_vision:
            base = base_transformers_model(unwrapped)
            path = "two_group_flat"
            packed = _pack_gemma4_two_group_inputs(
                batch,
                model_config=base.config,
                real_pairs=real_pairs,
                device=device,
            )
            if packed is None:
                fallback = "nonstandard or empty two-group batch"

        balance = dp_balance and real_pairs is None and not has_vision
        if packed is None:
            path = "dp_balance" if balance else "trimmed_padded"
            packed = _pack_trimmed_padded_inputs(
                batch, pad_token_id=trainer.pad_token_id, real_pairs=real_pairs, device=device
            )
        count_path(path, fallback)
        return _run_projected_smpo_forward(trainer, fwd_model, unwrapped, plan.projected, packed, dp_balance=balance)

    trainer.concatenated_forward = fast_concatenated_forward
    setattr(trainer, _INSTALLED_ATTR, True)
    return True
