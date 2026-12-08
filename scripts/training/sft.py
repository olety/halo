#!/usr/bin/env python
"""Distributed SFT (text or VLM): the model class follows the checkpoint, the data path the run."""

import logging

import torch
from trl import SFTConfig

from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.callbacks.media_tower_offload import MediaTowerOffloadCallback
from halo.callbacks.mtp import MtpAcceptanceGate
from halo.callbacks.token_mix_checkpoint import TokenMixCheckpointCallback
from halo.config_validation import reject_non_default_args
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import TREE_PACKING_FIELDS, SFTScriptArguments
from halo.data.collators.collator_rules import (
    evaluation_batch_size,
    has_dense_kernel_row_refusal,
    rank_micro_batch_tokens,
    reject_context_parallel_packing,
    reject_multi_document_rows,
    resolve_multi_document_mode,
    supports_one_document_varlen_set,
)
from halo.data.collators.factory import select_data_collator
from halo.data.collators.tree_packing import DataCollatorWithTreePacking
from halo.data.collators.vlm import PreprocessedVLMDataCollator
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter, coordinated_pack, resolve_map_num_proc
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
from halo.data.pipeline.tree_rows import prepare_tree_dataset
from halo.data.preprocessed.metadata import (
    PreprocessedDatasetMetadata,
    load_preprocessed_metadata,
    verify_preprocessed_dataset,
)
from halo.data.sources.loading import load_datasets_auto
from halo.data.turn_markers import reject_unusable_response_marker, resolve_eos_token_ids
from halo.entrypoints.data_setup import (
    apply_vision_options,
    disable_trl_dataset_prep,
    load_script_datasets,
    load_token_sources,
    log_script_dataset_examples,
    prepare_chat_text_split,
    prepare_raw_vlm_split,
    reject_resume_from_a_token_run,
    reject_trl_dataset_prep_args,
    reject_unsupported_token_source_options,
    resolve_vlm_run,
    verify_token_sources_fit_model,
)
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
    plan_row_attention,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.dtype import resolve_quantization_config, resolve_training_dtype
from halo.model_loading.parallel.loader import resolve_policy_attn_implementation
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.model_loading.parallel.whole_model import warm_tree_attention_kernels
from halo.model_loading.tokenizer_setup import mark_processor_rendered_rows
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.tree import (
    install_tree_attention,
    reject_unsupported_tree_attention,
    resolve_tree_full_form,
    resolve_tree_plan_options,
)
from halo.models.chunked_head_loss import install_chunked_head_loss
from halo.models.fused_lora_block import install_fused_lora_blocks
from halo.models.qwen3_fused_lora_block import (
    install_qwen3_fused_lora_blocks,
    is_qwen3_text_model,
    qwen3_fused_lora_enabled,
)
from halo.models.qwen3_host_collapse import (
    host_collapse_enabled,
    install_qwen3_host_collapse,
    install_qwen3_trainer_host_collapse,
)
from halo.models.streamed_lora_linear import install_streamed_lora_linears
from halo.runtime.collectives import barrier
from halo.runtime.consensus import agree_probe_across_ranks
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer
from halo.trainers.sft_rules import (
    reject_unsupported_mtp_options,
    reject_unsupported_sft_data_options,
    reject_unsupported_tree_packing,
    reject_unsupported_vlm_sft_options,
    settle_mtp_balancing,
)

logger = logging.getLogger(__name__)


def _reject_empty_split(dataset, split: str, max_length: int) -> None:
    """COLLECTIVE: raise on a split the length filter emptied, before packing fails further from the cause; on a
    presharded corpus the length is per-rank, so the verdict is agreed and the raise lands on every rank at once."""
    if agree_probe_across_ranks(len(dataset) == 0, f"the {split} split", "split emptied by tokenization"):
        raise ValueError(
            f"All {split} rows were dropped after tokenization on at least one data-parallel rank: "
            f"every conversation exceeded max_length={max_length}. Increase max_length (e.g. for long "
            f"agent/tool traces) or use a dataset with shorter conversations."
        )


def _prepare_tree_rows(ds, args, sft_config, tokenizer, hf_config, generation_config, **processor_kwargs):
    """``processor_kwargs`` are the render and map arguments of the flat path."""
    reject_unusable_response_marker(
        tokenizer, args.assistant_message_template, args.train_on_completions_only, "tree packing"
    )
    ds = prepare_tree_dataset(
        ds,
        tokenizer,
        sft_config.max_length,
        share_markers=tuple(args.tree_share_markers),
        share_requires=args.tree_share_requires,
        eos_token_ids=resolve_eos_token_ids(tokenizer, hf_config, generation_config),
        assistant_message_template=args.assistant_message_template,
        train_on_last_assistant_only=args.train_on_last_assistant_only,
        **processor_kwargs,
    )
    return ds["train"], ds["test"]


def _prepare_raw_text_splits(ds, args, sft_config, tokenizer, hf_config, generation_config):
    """COLLECTIVE: ``(train, eval, generate)``, one chat-template tokenize as flat rows or trees, then the packing."""
    render_kwargs = text_render_kwargs(args)
    num_proc = resolve_map_num_proc(sft_config.dataset_num_proc)
    generate_dataset = None
    # Only for the examples callback, as the map tokenizes the whole test split; before the train map consumes it.
    if args.generate_eval_examples:
        generate_dataset = coordinated_map_and_filter(
            ds["test"],
            build_chat_row_processor(
                tokenizer=tokenizer,
                max_length=sft_config.max_length,
                add_generation_prompt=True,
                eos_token_ids=resolve_eos_token_ids(tokenizer, hf_config, generation_config),
                **render_kwargs,
            ),
            desc="Processing generate dataset",
            cache_key_extras={**render_kwargs, "add_generation_prompt": True},
            num_proc=num_proc,
        )
    if args.tree_packing:
        train_dataset, eval_dataset = _prepare_tree_rows(
            ds, args, sft_config, tokenizer, hf_config, generation_config, **render_kwargs, num_proc=num_proc
        )
    else:
        train_dataset, eval_dataset = prepare_chat_text_split(
            ds, tokenizer, args, sft_config, hf_config, generation_config, desc="Processing dataset"
        )
    _reject_empty_split(train_dataset, "training", sft_config.max_length)
    if sft_config.packing:
        pack = {"seq_length": sft_config.max_length, "strategy": sft_config.packing_strategy, "num_proc": num_proc}
        train_dataset = coordinated_pack(train_dataset, **pack, split="train")
        if sft_config.eval_packing is not False:
            _reject_empty_split(eval_dataset, "evaluation", sft_config.max_length)
            eval_dataset = coordinated_pack(eval_dataset, **pack, split="eval")
    return train_dataset, eval_dataset, generate_dataset


def _verify_metadata(metadata, args, sft_config, model_config, processing_class, eos_token_ids) -> None:
    verify_preprocessed_dataset(
        metadata,
        required_max_length=sft_config.max_length,
        required_model=model_config.model_name_or_path,
        required_train_on_completions_only=args.train_on_completions_only,
        render_args=args,
        required_packing=sft_config.packing,
        run_processing_class=processing_class,
        required_eos_token_ids=eos_token_ids,
    )


def _packs_rows(sft_config, metadata) -> bool:
    """A pre-processed corpus as it was baked, since offline-packed rows still need the packing collator's per-document
    position_ids; a raw one as ``packing`` says."""
    return metadata.packed if metadata is not None else sft_config.packing


def _flat_text_collator(
    args, sft_config, tokenizer, parallelism_config, hf_config, generation_config, *, packs_rows, masks_completions
):
    """The collator of flat text rows, packed or not."""
    # TRL's own setting outside CP: the full-sequence route then returns the collator TRL would build.
    pad_to_multiple_of = parallelism_config.cp_size if parallelism_config.is_cp_mode else sft_config.pad_to_multiple_of
    return select_data_collator(
        tokenizer=tokenizer,
        padding_free=sft_config.padding_free,
        packing=packs_rows,
        train_on_completions_only=masks_completions,
        assistant_message_template=args.assistant_message_template,
        pad_to_multiple_of=pad_to_multiple_of,
        use_context_parallel=parallelism_config.is_cp_mode,
        train_on_last_assistant_only=args.train_on_last_assistant_only,
        model_config=hf_config,
        generation_config=generation_config,
        per_device_train_batch_size=sft_config.per_device_train_batch_size,
        per_device_eval_batch_size=evaluation_batch_size(sft_config),
        keeps_packed_rows=parallelism_config.pp_size > 1,
        allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
        emit_varlen_one_document=True,
    )


def _prepare_text_data(
    ds,
    metadata: PreprocessedDatasetMetadata | None,
    args,
    sft_config,
    model_config,
    processing_class,
    tokenizer,
    parallelism_config,
    hf_config,
    generation_config,
):
    """Pre-processed splits as baked, or raw ones tokenized and packed; ``(train, eval, generate, collator)``."""
    if metadata is not None:
        _verify_metadata(
            metadata,
            args,
            sft_config,
            model_config,
            processing_class,
            resolve_eos_token_ids(tokenizer, hf_config, generation_config),
        )
        train_dataset, eval_dataset, generate_dataset = ds["train"], ds["test"], None
    else:
        train_dataset, eval_dataset, generate_dataset = _prepare_raw_text_splits(
            ds, args, sft_config, tokenizer, hf_config, generation_config
        )

    if args.tree_packing:
        if is_global_main_process():
            logger.info(f"Using DataCollatorWithTreePacking (full layers: {args.tree_full_attention})")
        collator = DataCollatorWithTreePacking(
            tokenizer, full_form=args.tree_full_attention, **resolve_tree_plan_options(hf_config)
        )
        return train_dataset, eval_dataset, generate_dataset, collator
    collator = _flat_text_collator(
        args,
        sft_config,
        tokenizer,
        parallelism_config,
        hf_config,
        generation_config,
        packs_rows=_packs_rows(sft_config, metadata),
        # Preprocessed labels are baked; re-masking a chunk whose marker landed in the previous chunk would drop
        # trained tokens.
        masks_completions=args.train_on_completions_only and metadata is None,
    )
    return train_dataset, eval_dataset, generate_dataset, collator


def _prepare_vlm_data(
    ds,
    metadata: PreprocessedDatasetMetadata | None,
    args,
    sft_config,
    model_config,
    processor,
    tokenizer,
    hf_config,
    generation_config,
):
    """The pre-processed splits as baked, or the raw VLM map; returns ``(train, eval, None, collator)``, since
    GenerateExamplesCallback needs tokenized input_ids."""
    if metadata is None:
        train_dataset, eval_dataset, collator = prepare_raw_vlm_split(
            ds,
            args,
            sft_config,
            processor,
            tokenizer,
            hf_config,
            generation_config,
            desc="Processing train/eval dataset",
        )
        return train_dataset, eval_dataset, None, collator
    _verify_metadata(
        metadata,
        args,
        sft_config,
        model_config,
        processor,
        resolve_eos_token_ids(tokenizer, hf_config, generation_config),
    )
    if not metadata.is_vlm:
        raise ValueError(f"Dataset at '{args.dataset}' is not a VLM preprocessed dataset.")
    collator = PreprocessedVLMDataCollator(tokenizer=tokenizer, max_length=sft_config.max_length)
    return ds["train"], ds["test"], None, collator


def main():
    args, sft_config, model_config, dist_args = parse_script_args(
        SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )

    reject_unsupported_sft_data_options(sft_config, dist_args)
    token_run = args.token_sources is not None
    if token_run:
        reject_unsupported_token_source_options(args, sft_config, dist_args)
    if args.tree_packing:
        reject_unsupported_tree_packing(args, sft_config, dist_args)
        # A tree row's plan segments the linear-attention layers of every family tree packing admits.
        reject_non_default_args("Halo SFT with tree_packing on", args, "allow_cross_document_linear_attention")
    else:
        reject_non_default_args("Halo SFT with tree_packing off", args, *TREE_PACKING_FIELDS)
    reject_trl_dataset_prep_args(
        "Halo SFT",
        sft_config,
        render_remedy="it renders conversation_field itself; tokenize a raw-text column offline with "
        "scripts/before_training/prepare_dataset.py --mode text",
    )

    # The modality names the run before the dataset exists. Pinned like the model load: hub `main`'s config can name
    # another modality than the commit this run trains.
    checkpoint_config, is_vlm_checkpoint = probe_checkpoint(
        model_config.model_name_or_path,
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    reject_unsupported_mtp_options(args, sft_config, model_config, dist_args, checkpoint_config)
    settle_mtp_balancing(args)
    sinks_policy = SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks)
    rows_plan = {
        "sinks_policy": sinks_policy,
        "padding_free": sft_config.padding_free,
        "checkpoint_config": checkpoint_config,
        "init_from_scratch": dist_args.init_from_scratch,
    }
    attn_default = plan_row_attention(model_config, sft_config, packing=sft_config.packing, **rows_plan).attn_default
    mode = resolve_multi_document_mode(packing=sft_config.packing, padding_free=sft_config.padding_free)
    # The backend the policy load resolves for rows as the packing flags shape them, read before the dataset and the
    # weights load; a config the probe could not read leaves the row checks to the collator factory after the load.
    planned_attn = None
    if mode is not None and checkpoint_config is not None:
        # Resolved only where a rule reads it, since the load resolves the backend again and repeats its warnings.
        if args.tree_packing or has_dense_kernel_row_refusal(
            checkpoint_config, padding_free=sft_config.padding_free, packing=sft_config.packing
        ):
            planned_attn = resolve_policy_attn_implementation(
                checkpoint_config,
                attn_default,
                resolve_training_dtype(sft_config),
                sinks_policy=sinks_policy,
                sinks_drawn=dist_args.init_from_scratch,
            )
        if not args.tree_packing:
            # The collator factory refuses the same rows, but only after the model load and the packing pass; the
            # FA4 varlen rule ran in plan_row_attention, on the backend the load keeps.
            reject_multi_document_rows(
                checkpoint_config,
                mode,
                attn_impl=planned_attn,
                allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
                keeps_packed_rows=dist_args.pipeline_parallel_size > 1,
                varlen_rows=False,
            )
    context = init_training_script(
        args,
        sft_config,
        model_config,
        dist_args,
        script_prefix=f"sft{'-vlm' if is_vlm_checkpoint and not args.text_only_model else ''}",
        trainer_cls=DistributedSFTTrainer,
        supports_init_from_scratch=True,
    )
    parallelism_config = context.parallelism_config
    if args.tree_packing:
        # Tree rows are packed text rows, never pre-processed, so the planned backend is the one the load makes.
        args.tree_full_attention = resolve_tree_full_form(checkpoint_config, planned_attn, args.tree_full_attention)
        reject_unsupported_tree_attention(
            checkpoint_config,
            planned_attn,
            args.tree_full_attention,
            lora_target_modules=model_config.lora_target_modules if model_config.use_peft else None,
            quantization_config=resolve_quantization_config(model_config, sft_config),
        )

    if token_run:
        # Before the model load, so a folder that cannot be read or a changed mix fails without paying for one.
        token_mix, token_eval = load_token_sources(
            args, sft_config, parallelism_config, resume_checkpoint=context.resume_checkpoint
        )
        ds, is_preprocessed, dataset_presharded = None, False, False
    else:
        reject_resume_from_a_token_run(context.resume_checkpoint)
        (ds, is_preprocessed), dataset_presharded = load_script_datasets(
            args, parallelism_config, loader=load_datasets_auto, conversation_field=args.conversation_field
        )
    if is_preprocessed:
        # Both splits are used as baked, so eval_packing has nothing to decide.
        reject_non_default_args("Halo SFT on a pre-processed dataset", sft_config, "eval_packing")
        # Baked images keep the geometry they were baked at.
        reject_non_default_args(
            "Halo SFT on a pre-processed dataset", args, "tree_packing", "min_pixels", "max_pixels"
        )

    # Before the model load, which needs the checkpoint's processor only for an image run: a multimodal checkpoint
    # carrying text-only rows is a text run, its model class unchanged.
    if token_run:
        # Token windows are text: a multimodal checkpoint trains them through its own class, as it does text rows.
        is_vlm = False
    else:
        is_vlm = resolve_vlm_run(
            args,
            model_config,
            ds,
            text_only_model=args.text_only_model,
            checkpoint_probe=(checkpoint_config, is_vlm_checkpoint),
        )
    if is_vlm:
        reject_unsupported_vlm_sft_options(args, sft_config, preprocessed=is_preprocessed)
        # Ahead of the load; the wrapper would refuse only at the first image batch.
        if parallelism_config.is_cp_mode:
            raise ValueError("SFT on image data does not support Context Parallelism: drop context_parallel_size.")
    metadata = load_preprocessed_metadata(args.dataset) if is_preprocessed else None
    reject_context_parallel_packing(
        packing=_packs_rows(sft_config, metadata), use_context_parallel=parallelism_config.is_cp_mode
    )
    if not (_packs_rows(sft_config, metadata) or sft_config.padding_free):
        reject_non_default_args("Halo SFT without multi-document rows", args, "allow_cross_document_linear_attention")
    if metadata is not None:
        attn_default = plan_row_attention(
            model_config, sft_config, packing=_packs_rows(sft_config, metadata), **rows_plan
        ).attn_default

    policy = load_policy_model(
        context,
        sft_config,
        model_config,
        args,
        vlm_run=is_vlm,
        attn_default=attn_default,
        init_from_scratch=dist_args.init_from_scratch,
        mtp_head=args.mtp_head_request,
    )
    model = policy.model
    if is_vlm:
        mark_processor_rendered_rows(policy.tokenizer)
    tokenizer = apply_max_length(sft_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, is_vlm)
    # With Liger off the loss would build the whole [tokens, vocab] logits plane. CP, TP and PP score the loss their
    # own way, and an MTP head adds its term from the labels the forward is called with. Installed before the adapters
    # wrap the model, once max_length is resolved: the micro-batch bound, padding included, picks the run's one head
    # path.
    padded_length, multiple = sft_config.max_length, sft_config.pad_to_multiple_of
    if padded_length and multiple:
        padded_length = -(-padded_length // multiple) * multiple
    max_micro_batch_rows = rank_micro_batch_tokens(sft_config.per_device_train_batch_size, padded_length, 1)
    if (
        not sft_config.use_liger_kernel
        and torch.cuda.is_available()
        and not sft_config.use_cpu
        and not (parallelism_config.is_cp_mode or parallelism_config.is_tp_mode or parallelism_config.is_pp_mode)
        and args.mtp_head_request is None
        and install_chunked_head_loss(
            model,
            max_micro_batch_rows=max_micro_batch_rows,
            one_document_varlen=supports_one_document_varlen_set(model.config),
        )
        and is_global_main_process()
    ):
        logger.info(
            f"SFT scores a labelled training forward's loss over the head's logits in row chunks: a micro-batch holds "
            f"up to {max_micro_batch_rows} rows; a head with a trainable parameter keeps the dense loss (Liger is off)."
        )
    # Before the adapters wrap the model: the block packs the frozen attention input weights now, and each layer reads
    # its adapters at its first call and reports to one log line per model.
    fused_lora_block = False
    qwen3_fused_lora = False
    tokens_per_forward = (
        sft_config.max_length * sft_config.per_device_train_batch_size if sft_config.max_length else None
    )
    if args.fused_lora_block != "off" and model_config.use_peft:
        qwen3 = is_qwen3_text_model(model)
        if qwen3 and not qwen3_fused_lora_enabled():
            refusal = "HALO_SFT_QWEN3_FUSED_LORA_BLOCK and HALO_QWEN3_FUSED_LORA_V2 are off"
        elif not torch.cuda.is_available() or sft_config.use_cpu:
            refusal = "it runs on CUDA only"
        elif parallelism_config.is_cp_mode or parallelism_config.is_tp_mode or parallelism_config.is_pp_mode:
            refusal = "it runs without CP, TP or PP"
        elif sft_config.deepspeed or sft_config.fsdp:
            refusal = "it runs without DeepSpeed or the trainer's FSDP"
        elif qwen3 and get_global_world_size() > 1:
            refusal = "it runs on one process only"
        elif qwen3:
            refusal = install_qwen3_fused_lora_blocks(model)
            qwen3_fused_lora = refusal is None
        else:
            refusal = install_fused_lora_blocks(
                model, use_liger_kernel=sft_config.use_liger_kernel, tokens_per_forward=tokens_per_forward
            )
        fused_lora_block = refusal is None
        if is_global_main_process():
            layers = "Qwen3" if qwen3 else "Muse Glimmer text"
            logger.info(
                f"SFT installs the fused LoRA block on each {layers} decoder layer."
                if refusal is None
                else f"SFT keeps the model's own decoder layers, without the fused LoRA block: {refusal}."
            )

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm)
    log_model_info(model, tokenizer)
    if args.tree_packing:
        install_tree_attention(model, args.tree_full_attention)
        warm_tree_attention_kernels(
            model, dtype=resolve_training_dtype(sft_config), full_form=args.tree_full_attention
        )

    if token_run:
        verify_token_sources_fit_model(
            token_mix, token_eval, model.config.get_text_config().vocab_size, tokenizer.name_or_path
        )
        train_dataset, eval_dataset, generate_dataset = token_mix, token_eval, None
        collator = _flat_text_collator(
            args,
            sft_config,
            tokenizer,
            parallelism_config,
            model.config,
            model.generation_config,
            packs_rows=True,
            masks_completions=False,
        )
    elif is_vlm:
        train_dataset, eval_dataset, generate_dataset, collator = _prepare_vlm_data(
            ds,
            metadata,
            args,
            sft_config,
            model_config,
            processing_class,
            tokenizer,
            model.config,
            model.generation_config,
        )
    else:
        train_dataset, eval_dataset, generate_dataset, collator = _prepare_text_data(
            ds,
            metadata,
            args,
            sft_config,
            model_config,
            processing_class,
            tokenizer,
            parallelism_config,
            model.config,
            model.generation_config,
        )

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset}, tokenizer, args, sft_config
    )

    generate_callback = GenerateExamplesCallback.from_config(args, sft_config, generate_dataset, tokenizer)
    if generate_callback is None and args.generate_eval_examples and is_global_main_process():
        logger.warning(
            "generate_eval_examples skipped: %s.",
            "not supported for VLM datasets" if is_vlm else "a pre-processed dataset carries no raw prompts",
        )
    callbacks = configure_balancing_and_build_callbacks(
        args,
        sft_config,
        model,
        context,
        generate_callback=generate_callback,
        packed_rows=_packs_rows(sft_config, metadata),
        multimodal_rows=is_vlm,
        # No row passes max_length: tokenization drops a longer raw row, and a pre-processed corpus must be baked at
        # the run's max_length (verify_preprocessed_dataset). A token window keeps its own length.
        sized_rows=not token_run,
    )
    if token_run:
        callbacks.append(TokenMixCheckpointCallback(token_mix.fingerprint()))
    # No text batch reaches a composite's towers. A generation reads model.device, which is their first parameter's.
    if (
        not is_vlm
        and generate_callback is None
        and torch.cuda.is_available()
        and not sft_config.use_cpu
        and get_global_world_size() == 1
        and not (sft_config.deepspeed or sft_config.fsdp)
    ):
        callbacks.append(MediaTowerOffloadCallback(model))
    if args.gates_mtp_acceptance:
        # The baseline: a resume scores the head it restored too, and the gate reads the log's first reading.
        sft_config.eval_on_start = True
        callbacks.append(MtpAcceptanceGate(args.mtp_min_acceptance_gain))

    disable_trl_dataset_prep(sft_config)

    barrier()

    trainer = DistributedSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
        data_collator=collator,
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    # Opt-in full-step host collapse for single-GPU Qwen3 LoRA (off by default: unchanged head).
    qwen3_host_collapsed = False
    if (
        host_collapse_enabled()
        and model_config.use_peft
        and (not fused_lora_block or qwen3_fused_lora)
        and torch.cuda.is_available()
        and not sft_config.use_cpu
        and get_global_world_size() == 1
        and not (parallelism_config.is_cp_mode or parallelism_config.is_tp_mode or parallelism_config.is_pp_mode)
        and not (sft_config.deepspeed or sft_config.fsdp)
        and args.mtp_head_request is None
        and not args.tree_packing
    ):
        hc_runner, hc_refusal = install_qwen3_host_collapse(trainer.model)
        if hc_runner is not None:
            install_qwen3_trainer_host_collapse(trainer, hc_runner)
            qwen3_host_collapsed = True
            if is_global_main_process():
                logger.info(
                    f"SFT installed Qwen3 host collapse ({len(hc_runner.plans)} layers, "
                    f"{len(hc_runner.trainable_params)} LoRA params, graph_max_tokens={hc_runner.graph_max_tokens})."
                )
        elif is_global_main_process():
            logger.info(f"SFT skipped Qwen3 host collapse: {hc_refusal}.")
    # After the wrap, where the fused block does not run: PEFT's LoRA linears exist only now.
    if model_config.use_peft and not fused_lora_block and not qwen3_host_collapsed:
        installed, fp8, refused = install_streamed_lora_linears(trainer.model, tokens_per_forward=tokens_per_forward)
        if is_global_main_process() and (installed or refused):
            logger.info(
                f"SFT streams the LoRA up projection on {installed} LoRA linears, {fp8} with an FP8 frozen base"
                f"{'; ' if refused else '.'}{'; '.join(refused[:3])}"
            )
    run_trainer(trainer, context, method_name="SFT", extra_start_log=[f"modality: {'vlm' if is_vlm else 'text'}"])


if __name__ == "__main__":
    with_distributed_teardown(main)()
