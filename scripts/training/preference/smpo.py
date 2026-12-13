#!/usr/bin/env python
"""Distributed SMPO training (text or VLM): reference-model-free preference training. The model class follows the
checkpoint, the data path the run, so a multimodal checkpoint on text-only pairs keeps CP, padding_free and PP.

A VLM run passes raw rows through: the trainer templates them and auto-selects ``DataCollatorForVLMSMPO``. It supports
none of CP, PP or padding_free."""

from contextlib import nullcontext

import torch

from halo.config_validation import reject_non_default_args, reject_unsupported_args
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.preference import SMPOConfig, SMPOScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.conversation import template_column_kwargs
from halo.data.pipeline.coordinated_map import private_preference_maps
from halo.entrypoints.data_setup import (
    apply_vision_options,
    load_script_datasets,
    prepare_script_preference_data,
    resolve_preference_vlm_run,
)
from halo.entrypoints.gpt_oss_precompile import (
    start_gptoss_async_precompile_from_config,
    wait_gptoss_async_precompile,
)
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.entrypoints.smpo_fast_path import install_smpo_fast_path, resolve_smpo_attn_default
from halo.env import env_flag, gptoss_async_precompile_enabled
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.introspection.config_access import model_type_matches
from halo.runtime.collectives import barrier
from halo.trainers.construction.optimizer_selection import resolve_bf16_optimizer
from halo.trainers.preference.smpo import SMPOTrainer


def _start_precompile(model_config, smpo_config, dist_args, context):
    if not gptoss_async_precompile_enabled() or smpo_config.use_cpu or not torch.cuda.is_available():
        return None, False
    # Collective probe reused by resolve_preference_vlm_run below so ranks agree once without a second Hub read.
    checkpoint_probe = probe_checkpoint(
        model_config.model_name_or_path,
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    checkpoint_config = checkpoint_probe[0]
    if checkpoint_config is None or not model_type_matches(checkpoint_config, "gpt_oss") or context.local_rank != 0:
        return checkpoint_probe, False
    parallelism_config = context.parallelism_config
    start_gptoss_async_precompile_from_config(
        checkpoint_config,
        dtype=resolve_training_dtype(smpo_config),
        use_liger_kernel=False,
        use_adamw_bf16=resolve_bf16_optimizer(
            dist_args.bf16_optimizer,
            parallelism_config,
            smpo_config,
            replicated_ddp=False,
        ),
        ep_size=parallelism_config.ep_size,
        local_rank=context.local_rank,
    )
    return checkpoint_probe, True


def main():
    args, smpo_config, model_config, dist_args = parse_script_args(
        SMPOScriptArguments, SMPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args, smpo_config, model_config, dist_args, script_prefix="smpo", trainer_cls=SMPOTrainer
    )
    parallelism_config = context.parallelism_config

    checkpoint_probe, precompile_active = _start_precompile(model_config, smpo_config, dist_args, context)

    ds, dataset_presharded = load_script_datasets(args, parallelism_config)

    # The data path, decided before the model load, which needs the processor for a VLM run, so the CP and PP refusals
    # below raise before any weight is read (the trainer repeats them and adds padding_free).
    is_vlm = resolve_preference_vlm_run(
        args, model_config, ds, text_only_model=args.text_only_model, method="SMPO", checkpoint_probe=checkpoint_probe
    )
    if dist_args.context_parallel_size > 1 and is_vlm:
        raise ValueError("SMPO VLM mode does not support Context Parallelism — drop --context_parallel_size.")
    if dist_args.pipeline_parallel_size > 1 and is_vlm:
        raise ValueError("SMPO VLM mode does not support Pipeline Parallelism — drop --pipeline_parallel_size.")
    if is_vlm:
        # The trainer's VLM row render (tokenize_vlm_preference_row) templates the prompt with no template column, so a
        # declared one would never reach the template.
        reject_unsupported_args("SMPO VLM mode", **template_column_kwargs(args))
        # The VLM collator refuses an over-length prompt instead of cutting one.
        reject_non_default_args("SMPO VLM mode", smpo_config, "truncation_mode")

    # Padded preference takes the shared padded-workload request (dropped under live sinks and under CP);
    # HALO_SMPO_FAST_PATH=1 opts text non-CP non-PP runs into varlen FlashAttention + chunked supervised head.
    policy = load_policy_model(
        context,
        smpo_config,
        model_config,
        args,
        vlm_run=is_vlm,
        attn_default=resolve_smpo_attn_default(model_config, smpo_config, args, parallelism_config, is_vlm=is_vlm),
    )
    model = policy.model
    tokenizer = apply_max_length(smpo_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, is_vlm)

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm)

    log_model_info(model, tokenizer)

    # Join background precompile threads before prepare_script_preference_data forks dataset map workers.
    if precompile_active:
        wait_gptoss_async_precompile()

    preparation = nullcontext()
    if not is_vlm and model_type_matches(model.config, "gpt_oss"):
        preparation = private_preference_maps(
            ds,
            requested=env_flag("HALO_SMPO_PRIVATE_MAPS") and context.resume_checkpoint is None,
            presharded=dataset_presharded,
            data_parallel_size=parallelism_config.data_parallel_size,
        )
    with preparation:
        # On the VLM arm the rows reach the trainer untemplated, the empty-reply pairs dropped: the trainer
        # normalizes and chat-templates them itself, through the processor it holds as processing_class.
        train_dataset, eval_dataset, generate_callback = prepare_script_preference_data(
            args,
            smpo_config,
            ds,
            tokenizer,
            is_vlm_data=is_vlm,
            generation_max_prompt_length=smpo_config.max_prompt_length,
        )

        callbacks = configure_balancing_and_build_callbacks(
            args, smpo_config, model, context, generate_callback=generate_callback
        )

        barrier()

        trainer = SMPOTrainer(
            model=model,
            args=smpo_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            peft_config=peft_config,
            callbacks=callbacks,
            **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
            is_vlm=is_vlm,
        )
    install_smpo_fast_path(trainer)
    run_trainer(
        trainer,
        context,
        method_name="SMPO",
        extra_start_log=[f"modality: {'vlm' if is_vlm else 'text'}"],
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
