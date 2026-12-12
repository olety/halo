#!/usr/bin/env python
"""A micro-batched step under FSDP2 and reentrant checkpointing, on 2 gloo ranks, against the same model run as one
forward: every sharded gradient, one reduce-scatter per shard group, every group sharded after the trainer's
completion, and accelerate's gradient state restored. A dense tiny model and a tiny MoE on EP layers at ep1."""

import datetime
import json
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate.state import GradientState
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torch.distributed.tensor import DTensor

from halo.callbacks.micro_batched_forward import hold_gradient_sync
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    complete_fsdp2_post_backward,
    fsdp2_param_groups,
    mixed_precision_policy,
    reject_unfinished_fsdp2_backward,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.micro_batched_forward import install_micro_batched_forward
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

WORLD = 2
PG_TIMEOUT = datetime.timedelta(seconds=120)
VOCAB = 128
ROWS = 6
ROW_TOKENS = 10
# Two rows a micro-batch: three micro-batches a step.
BOUND = 2 * ROW_TOKENS
STEPS = 3
# FSDP2's reduce-scatter sums the same per-rank terms in one order on both sides; the micro-batches add per rank first.
PARITY_RTOL = 1e-5
FAMILY_OVERRIDES = {
    "dense": {"num_hidden_layers": 2, "vocab_size": VOCAB},
    "moe_ep1": {
        "num_hidden_layers": 2,
        "vocab_size": VOCAB,
        "hidden_size": 64,
        "head_dim": 16,
        "intermediate_size": 64,
        "moe_intermediate_size": 32,
        "num_experts": 4,
    },
}


def _ep1_config() -> EPConfig:
    """COLLECTIVE: ep1 over the 2 ranks, experts sharded by FSDP2."""
    return EPConfig(
        ep_size=1, stage_world_size=WORLD, nvlink_domain_size=WORLD, use_grouped_gemm=False, experts_fsdp_managed=True
    )


def _sharded(family: str, ep_config: EPConfig, mesh) -> nn.Module:
    torch.manual_seed(0)
    if family == "dense":
        model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], overrides=FAMILY_OVERRIDES[family])
    else:
        model = tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"], overrides=FAMILY_OVERRIDES[family])
        apply_ep_layers(model, ep_config)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(
        model, mesh, policy, reshard_after_forward=False, ignored_params=IdentityParamSet(), layers_per_unit=1
    )
    return model.train()


def _batch(step: int, rank: int) -> dict:
    generator = torch.Generator().manual_seed(100 * step + rank)
    input_ids = torch.randint(0, VOCAB, (ROWS, ROW_TOKENS), generator=generator)
    labels = input_ids.clone()
    labels[:, : 2 + (step + rank) % 3] = LABEL_IGNORE_INDEX
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}


def _full(tensor: torch.Tensor) -> torch.Tensor:
    """COLLECTIVE for a DTensor."""
    return (tensor.full_tensor() if isinstance(tensor, DTensor) else tensor).detach().float().clone()


def _run(family: str, split: bool, ep_config: EPConfig, mesh) -> dict:
    """``STEPS`` trainer steps with no update; per step every full gradient and the reduce-scatters per group."""
    model = _sharded(family, ep_config, mesh)
    if split:
        install_micro_batched_forward(model, BOUND, ROW_TOKENS, lambda: hold_gradient_sync(model))
    groups = fsdp2_param_groups(model)
    real_reduce = _fsdp_param_group.foreach_reduce
    owner = {id(fsdp_param): index for index, group in enumerate(groups) for fsdp_param in group.fsdp_params}
    reduces: list[int] = []

    def foreach_reduce(fsdp_params, *args, **kwargs):
        reduces[owner[id(fsdp_params[0])]] += 1
        return real_reduce(fsdp_params, *args, **kwargs)

    record = {"grads": [], "reduces": [], "sync_after": [], "sharded_after": [], "loss": []}
    for step in range(STEPS):
        reduces[:] = [0] * len(groups)
        batch = _batch(step, dist.get_rank())
        targets = (batch["labels"][:, 1:] != LABEL_IGNORE_INDEX).sum()
        dist.all_reduce(targets)
        with patch.object(_fsdp_param_group, "foreach_reduce", foreach_reduce):
            output = model(**batch, use_cache=False, num_items_in_batch=targets)
            # The data-parallel trainer's average_tokens_across_devices scale.
            (output.loss * WORLD).backward()
            complete_fsdp2_post_backward(groups)
        reject_unfinished_fsdp2_backward(groups)
        record["loss"].append(float(output.loss))
        record["reduces"].append(list(reduces))
        record["sync_after"].append(GradientState().sync_gradients)
        record["sharded_after"].append(all(group.is_sharded for group in groups))
        record["grads"].append([_full(p.grad).flatten().tolist() for p in model.parameters() if p.grad is not None])
        model.zero_grad(set_to_none=True)
    return record


def _worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    ep_config = _ep1_config()
    results = {}
    for family in FAMILY_OVERRIDES:
        for split in (False, True):
            name = f"{family}-{'split' if split else 'whole'}"
            try:
                results[name] = _run(family, split, ep_config, mesh)
            except Exception as error:
                results[name] = {"error": f"{type(error).__name__}: {error}"}
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("micro_batched") / "runs")
    run_gloo_ranks(_worker, WORLD, out, pg_timeout=PG_TIMEOUT)
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


def _pair(rank_runs: dict, family: str) -> tuple[dict, dict]:
    whole, split = rank_runs[f"{family}-whole"], rank_runs[f"{family}-split"]
    for name, run in (("whole", whole), ("split", split)):
        if "error" in run:
            pytest.fail(f"{family}-{name} raised: {run['error']}")
    return whole, split


def _rel(actual: list[list[float]], reference: list[list[float]]) -> float:
    num = sum(((torch.tensor(a) - torch.tensor(r)) ** 2).sum() for a, r in zip(actual, reference, strict=True))
    den = sum((torch.tensor(r) ** 2).sum() for r in reference)
    return float((num / den).sqrt())


@pytest.mark.parametrize("family", list(FAMILY_OVERRIDES))
def test_split_steps_train_on_one_forwards_gradients(runs, family):
    for rank_runs in runs:
        whole, split = _pair(rank_runs, family)
        for step in range(STEPS):
            assert len(split["grads"][step]) == len(whole["grads"][step])
            assert _rel(split["grads"][step], whole["grads"][step]) < PARITY_RTOL, step
            assert split["loss"][step] == pytest.approx(whole["loss"][step], rel=PARITY_RTOL)


@pytest.mark.parametrize("family", list(FAMILY_OVERRIDES))
def test_a_split_step_reduces_each_group_once_and_leaves_it_sharded(runs, family):
    for rank_runs in runs:
        whole, split = _pair(rank_runs, family)
        assert split["reduces"] == whole["reduces"]
        assert all(split["sharded_after"]) and all(split["sync_after"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
