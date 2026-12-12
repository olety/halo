#!/usr/bin/env python
"""Tests for the opt-in cached 1024-tensor ``AdamWBF16`` launcher and fused dense/EP deferred clipping
(``HALO_ADAMW_BF16_MULTI_TENSOR``)."""

import collections
import re
import types
import weakref

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate.utils import DistributedType
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from triton.backends.compiler import GPUTarget

from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_pinned
from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _SR_KEY,
    AdamWBF16,
    _adam_bf16_sr_kernel,
    _specialization,
    adamw_bf16_optimizer_from_args,
)
from halo.optimizers.adamw_bf16_multi_tensor import (
    _NORM_BLOCKS_PER_PROGRAM,
    _NORM_NUM_WARPS,
    LEGACY_MULTI_TENSOR_TABLE_SIZE,
    MULTI_TENSOR_MAX_REGISTERS,
    MULTI_TENSOR_TABLE_SIZE,
    _adam_bf16_sr_prescaled_kernel,
    _multi_tensor_norm_sq_kernel,
    _reduce_ep_bucket_norm_sq,
    _splitmix64_scalar,
    _splitmix64_seeds,
    install_deferred_clip_grad_norm,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE, sr_param_index, sr_seed_pair
from tests.common.adamw_bf16_reference import _per_parameter_kernel
from tests.common.repo import probe_findings
from tests.cpu.optimizers.test_adamw_bf16_fused_launch import (
    _FLOAT_OP,
    _GLOBAL_ACCESS,
    _SKIP_FLAG_LOAD,
    _TABLE_LOADS,
    _compiled_asm,
    _store_dataflow,
)

_MARKER = "FAST_MULTI_TENSOR_MISMATCHES:"
_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["HALO_ADAMW_BF16_MULTI_TENSOR"] = "1"
os.environ["HALO_ADAMW_BF16_FUSED_CLIP"] = "1"
import torch
import torch.nn as nn
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.adamw_bf16_reference import PerParameterAdamWBF16
from tests.common.device_step_skip import adamw_bf16_builder, device_skip_mismatches

class _FakeCudaParam(nn.Parameter):
    @property
    def is_cuda(self):
        return True

shapes = [(4099,), (33, 65), (1,), (0,), (17,), (1024,), (3, 1031), (2048,)]
dtypes = [torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16, torch.bfloat16]
grad_dtypes = [torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16, torch.float32]

def make_pair():
    g = torch.Generator().manual_seed(11)
    pf, po = [], []
    for i, (s, dt, gdt) in enumerate(zip(shapes, dtypes, grad_dtypes, strict=True)):
        t = (torch.randn(s, generator=g) * 0.02).to(dt)
        p_fast = _FakeCudaParam(t.clone())
        p_oracle = _FakeCudaParam(t.clone())
        if gdt != dt:
            p_fast.grad_dtype = None
            p_oracle.grad_dtype = None
        pf.append((f"p{{i}}", p_fast))
        po.append((f"p{{i}}", p_oracle))
    return pf, po

named_f, named_o = make_pair()
groups_f = [
    {{"params": [p for _, p in named_f[:5]], "param_names": [n for n, _ in named_f[:5]], "weight_decay": 0.1}},
    {{"params": [p for _, p in named_f[5:]], "param_names": [n for n, _ in named_f[5:]], "weight_decay": 0.0, "lr": 3e-3}},
]
groups_o = [
    {{"params": [p for _, p in named_o[:5]], "param_names": [n for n, _ in named_o[:5]], "weight_decay": 0.1}},
    {{"params": [p for _, p in named_o[5:]], "param_names": [n for n, _ in named_o[5:]], "weight_decay": 0.0, "lr": 3e-3}},
]
opt_f = AdamWBF16(groups_f, lr=1e-2)
opt_o = PerParameterAdamWBF16(groups_o, lr=1e-2)
params_f = [p for _, p in named_f]
params_o = [p for _, p in named_o]

findings = []
for step in range(1, 6):
    g = torch.Generator().manual_seed(100 + step)
    for i, (pf, po, gdt) in enumerate(zip(params_f, params_o, grad_dtypes, strict=True)):
        if i == 5 and step % 2 == 1:
            pf.grad = None
            po.grad = None
        else:
            grad = torch.randn(pf.shape, generator=g).to(gdt)
            pf.grad = grad.clone()
            po.grad = grad.clone()
    if step in (2, 4):
        scale = torch.tensor(0.35)
        opt_f.defer_grad_scale(scale)
        opt_o.defer_grad_scale(scale)
    opt_f.step()
    opt_o.step()
    for i, (pf, po) in enumerate(zip(params_f, params_o, strict=True)):
        if not torch.equal(pf.detach(), po.detach()):
            findings.append(f"step {{step}} param[{{i}}] diverged")
        for key in ("exp_avg", "exp_avg_sq"):
            if not torch.equal(opt_f.state[pf][key], opt_o.state[po][key]):
                findings.append(f"step {{step}} {{key}}[{{i}}] diverged")

build = adamw_bf16_builder("cpu")
findings.extend(device_skip_mismatches(build, build))
print({_MARKER!r} + "|".join(findings))
"""

_NORM_MARKER = "NORM_KERNEL_MISMATCHES:"
_NORM_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["HALO_ADAMW_BF16_MULTI_TENSOR"] = "1"
os.environ["HALO_ADAMW_BF16_FUSED_CLIP"] = "1"
import torch
import torch.nn as nn
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.adamw_bf16_reference import PerParameterAdamWBF16

class _FakeCudaParam(nn.Parameter):
    @property
    def is_cuda(self):
        return True

findings = []
gen = torch.Generator().manual_seed(19)
shapes = [(64,), (2048,), (17, 19), (128, 32), (1,)]
params = [_FakeCudaParam((torch.randn(s, generator=gen) * 0.05).bfloat16()) for s in shapes]
opt = AdamWBF16([(f"w{{i}}", p) for i, p in enumerate(params)], lr=1e-3)
for p in params:
    p.grad = (torch.randn(p.shape, generator=gen) * 0.1).bfloat16()
opt.step()

# Dense steady state: fused norm vs torch.nn.utils.get_total_norm
for p in params:
    p.grad = (torch.randn(p.shape, generator=gen) * 0.25).bfloat16()
grads = [p.grad for p in params]
ref_norm = torch.nn.utils.get_total_norm(grads, 2.0)
got_norm = opt._multi_tensor_cache.prepare_and_grad_norm(opt.param_groups, opt.state)
if got_norm is None:
    findings.append("prepare_and_grad_norm returned None on steady state")
else:
    if got_norm.dtype != ref_norm.dtype:
        findings.append(f"dtype mismatch: {{got_norm.dtype}} != {{ref_norm.dtype}}")
    rel = abs(got_norm.float().item() - ref_norm.float().item()) / max(ref_norm.float().item(), 1e-12)
    if rel > 1e-2:
        findings.append(f"norm mismatch: got={{got_norm.item()}} ref={{ref_norm.item()}} rel={{rel}}")

# NaN and Inf propagation
opt._multi_tensor_cache.clear_prepared_clip()
params[2].grad = torch.full_like(params[2], float("nan"))
nan_norm = opt._multi_tensor_cache.prepare_and_grad_norm(opt.param_groups, opt.state)
if nan_norm is None or not torch.isnan(nan_norm).item():
    findings.append(f"expected NaN norm, got {{nan_norm}}")

params[2].grad = torch.full_like(params[2], float("inf"))
inf_norm = opt._multi_tensor_cache.prepare_and_grad_norm(opt.param_groups, opt.state)
if inf_norm is None or not torch.isinf(inf_norm).item():
    findings.append(f"expected inf norm, got {{inf_norm}}")

# EP prescaled norm + prescaled AdamWBF16 bit-exact parity vs in-place grad.div_(8) + PerParameterAdamWBF16
gen2 = torch.Generator().manual_seed(31)
ep_shapes = [(16, 64), (32, 32), (256,), (128, 16)]
base_w = [(torch.randn(s, generator=gen2) * 0.05).bfloat16() for s in ep_shapes]
pf_list = [_FakeCudaParam(w.clone()) for w in base_w]
po_list = [_FakeCudaParam(w.clone()) for w in base_w]
opt_ep = AdamWBF16([(f"e{{i}}", p) for i, p in enumerate(pf_list)], lr=1e-2, weight_decay=0.1)
opt_ref = PerParameterAdamWBF16([(f"e{{i}}", p) for i, p in enumerate(po_list)], lr=1e-2, weight_decay=0.1)
expert_ids = {{id(pf_list[0]), id(pf_list[1])}}

# Step 1: initialize state identically
g1 = [(torch.randn(s, generator=gen2) * 0.2).bfloat16() for s in ep_shapes]
for pf, po, g in zip(pf_list, po_list, g1, strict=True):
    pf.grad = g.clone()
    po.grad = g.clone()
opt_ep.step()
opt_ref.step()

# Step 2: compare fused register-level div_(8) norm + clip + step against in-place div_(8) + stock norm + step
g2 = [(torch.randn(s, generator=gen2) * 2.0).bfloat16() for s in ep_shapes]
for i, (pf, po, g) in enumerate(zip(pf_list, po_list, g2, strict=True)):
    pf.grad = g.clone()
    po.grad = g.clone()
    if i in (0, 1):
        po.grad.div_(8)

ref_exp_sq = sum(po.grad.float().pow(2).sum().item() for po in po_list[:2])
ref_oth_sq = sum(po.grad.float().pow(2).sum().item() for po in po_list[2:])
bucket_sq = opt_ep._multi_tensor_cache.prepare_and_ep_grad_norm_sq(
    opt_ep.param_groups,
    opt_ep.state,
    expert_param_ids=expert_ids,
    tp_sharded_plain_ids=set(),
    has_device_mesh=False,
    bucket_resolver=None,
    expert_divisor=8.0,
)
if bucket_sq is None:
    findings.append("prepare_and_ep_grad_norm_sq returned None")
else:
    if abs(bucket_sq[0].item() - ref_exp_sq) / max(ref_exp_sq, 1e-12) > 1e-5:
        findings.append(f"expert bucket_sq mismatch: {{bucket_sq[0].item()}} vs {{ref_exp_sq}}")
    if abs(bucket_sq[5].item() - ref_oth_sq) / max(ref_oth_sq, 1e-12) > 1e-5:
        findings.append(f"other bucket_sq mismatch: {{bucket_sq[5].item()}} vs {{ref_oth_sq}}")
    # Unmodified expert grad stays untouched before step
    if not torch.equal(pf_list[0].grad, g2[0]):
        findings.append("fused EP norm mutated expert grad in place")

clip_scale = torch.tensor(0.37)
opt_ep.defer_expert_grad_divisor(expert_ids, 8.0)
opt_ep.defer_grad_scale(clip_scale)
opt_ref.defer_grad_scale(clip_scale)
opt_ep.step()
opt_ref.step()

for i, (pf, po) in enumerate(zip(pf_list, po_list, strict=True)):
    if not torch.equal(pf.detach(), po.detach()):
        findings.append(f"prescaled EP param[{{i}}] diverged from div_(8) oracle")
    for key in ("exp_avg", "exp_avg_sq"):
        if not torch.equal(opt_ep.state[pf][key], opt_ref.state[po][key]):
            findings.append(f"prescaled EP {{key}}[{{i}}] diverged from div_(8) oracle")

print({_NORM_MARKER!r} + "|".join(findings))
"""


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def _fake_trainer(opt, *, distributed_type=DistributedType.NO, scaler=None, base_clip=None, ep_layers=()):
    clip_calls = []

    def default_clip(parameters, max_norm, norm_type=2):
        clip_calls.append((list(parameters), max_norm, norm_type))
        return torch.tensor(0.0)

    accel = types.SimpleNamespace(
        clip_grad_norm_=base_clip or default_clip,
        distributed_type=distributed_type,
        scaler=scaler,
    )
    trainer = types.SimpleNamespace(accelerator=accel, optimizer=opt, _ep_layers=lambda: list(ep_layers))
    return trainer, clip_calls


def _fake_ep_trainer(
    opt,
    expert_params,
    *,
    stage_world_size: int = 8,
    expert_tp_size: int = 1,
    runs_post_backward_sweep: bool = True,
    sweep_reduces_across_replicas: bool = False,
    fsdp_wrapped: bool = False,
    dispatch_ep_group=None,
    fsdp_group=None,
    with_state: bool = True,
):
    clip_calls = []
    sweep_calls = []
    norm_calls = []
    expert_ids = {id(p) for p in expert_params}

    def default_clip(parameters, max_norm, norm_type=2):
        clip_calls.append((list(parameters), max_norm, norm_type))
        return torch.tensor(1.0)

    def run_sweep():
        sweep_calls.append(1)

    def compute_norm(params):
        norm_calls.append(len(params))
        return torch.tensor(2.0)

    accel = types.SimpleNamespace(
        clip_grad_norm_=default_clip,
        distributed_type=DistributedType.NO,
        scaler=None,
    )
    ep_cfg = types.SimpleNamespace(
        stage_world_size=stage_world_size,
        expert_tp_size=expert_tp_size,
        runs_post_backward_sweep=runs_post_backward_sweep,
        sweep_reduces_across_replicas=sweep_reduces_across_replicas,
        dispatch_ep_group=dispatch_ep_group,
        expert_tp_group=None,
    )
    trainer = types.SimpleNamespace(
        accelerator=accel,
        optimizer=opt,
        state=types.SimpleNamespace(global_step=0) if with_state else None,
        _ep_layers=lambda: [object()],
        _ep_config=ep_cfg,
        _device_mesh=None,
        _fsdp_wrapped=fsdp_wrapped,
        _pp_stage_group=fsdp_group,
        _pp_chain_group=None,
        _get_sharded_expert_param_ids=lambda: expert_ids,
        _tp_sharded_plain_param_ids=set,
        _top_level_model=lambda: types.SimpleNamespace(parameters=lambda: []),
        _fsdp_shard_group=lambda _mesh: fsdp_group,
        _run_deferred_grad_sweep=run_sweep,
        _compute_global_grad_norm=compute_norm,
    )
    return trainer, clip_calls, sweep_calls, norm_calls


def _dense_pcfg(*, has_ep_group=False, is_tp_mode=False, is_pp_mode=False, is_cp_mode=False):
    if not (has_ep_group or is_tp_mode or is_pp_mode or is_cp_mode):
        return ParallelismConfig(world_size=1, gpus_per_node=1)
    return types.SimpleNamespace(
        has_ep_group=has_ep_group,
        is_tp_mode=is_tp_mode,
        is_pp_mode=is_pp_mode,
        is_cp_mode=is_cp_mode,
    )


def test_switch_defaults_off_and_leaves_base_path_untouched(monkeypatch, caplog):
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (10, 0))
    model = nn.Module()
    model.weight = _CudaParameter(torch.zeros(16, dtype=torch.bfloat16))
    args = types.SimpleNamespace(
        weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8
    )
    with (
        env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "0"),
        env_pinned("HALO_ADAMW_BF16_FUSED_CLIP", "0"),
        caplog.at_level("INFO", logger=adamw_bf16.logger.name),
    ):
        opt = adamw_bf16_optimizer_from_args(model, args, ["weight"])
    assert opt._multi_tensor_cache is None
    assert any("up to 256 per launch" in rec.getMessage() for rec in caplog.records)
    adamw_bf16._tensors_per_launch.cache_clear()


def test_legacy_multi_tensor_switch_keeps_512_launch_width(monkeypatch, caplog):
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))
    model = nn.Module()
    model.weight = _CudaParameter(torch.zeros(16, dtype=torch.bfloat16))
    args = types.SimpleNamespace(
        weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8
    )
    with (
        env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"),
        env_pinned("HALO_ADAMW_BF16_FUSED_CLIP", "0"),
        caplog.at_level("INFO", logger=adamw_bf16.logger.name),
    ):
        opt = adamw_bf16_optimizer_from_args(model, args, ["weight"])
    assert opt._multi_tensor_cache is not None
    assert opt._multi_tensor_cache.table_size == LEGACY_MULTI_TENSOR_TABLE_SIZE == 512
    assert any("up to 512 per launch" in rec.getMessage() for rec in caplog.records)
    adamw_bf16._tensors_per_launch.cache_clear()


def test_switch_on_enables_1024_launch_width_on_hopper_and_ada(monkeypatch, caplog):
    adamw_bf16._tensors_per_launch.cache_clear()
    for cap in ((8, 9), (9, 0)):
        caplog.clear()
        adamw_bf16._tensors_per_launch.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device, c=cap: c)
        model = nn.Module()
        model.weight = _CudaParameter(torch.zeros(16, dtype=torch.bfloat16))
        args = types.SimpleNamespace(
            weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8
        )
        with (
            env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"),
            env_pinned("HALO_ADAMW_BF16_FUSED_CLIP", "1"),
            caplog.at_level("INFO", logger=adamw_bf16.logger.name),
        ):
            opt = adamw_bf16_optimizer_from_args(model, args, ["weight"])
        assert opt._multi_tensor_cache is not None
        assert MULTI_TENSOR_TABLE_SIZE == 1024
        assert opt._multi_tensor_cache.table_size == 1024
        assert any(f"up to {MULTI_TENSOR_TABLE_SIZE} per launch" in rec.getMessage() for rec in caplog.records)
    adamw_bf16._tensors_per_launch.cache_clear()


def test_vectorized_splitmix64_seeds_match_sr_seed_pair_bit_for_bit():
    names = [f"model.layers.{i}.{part}.weight" for i in range(40) for part in ("q_proj", "gate_proj", "norm")]
    indices = np.array([sr_param_index(name) for name in names], dtype=np.uint64)
    for step in (1, 2, 7, 1000, 123456):
        step_mixed = _splitmix64_scalar(_SR_KEY ^ step)
        got = _splitmix64_seeds(step_mixed, indices).tolist()
        expected = [sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0] for name in names]
        assert got == expected, f"seed mismatch at step {step}"


def test_multi_tensor_batches_627_in_one_launch_and_splits_above_1024(monkeypatch):
    launches: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []

    def fake_launch(
        p, grad, ea, easq, index, hparams, num_tensors, num_programs, scale, skip, table_size, maxnreg, spec
    ):
        launches.append((num_tensors, table_size, maxnreg, index.clone(), hparams.clone()))

    monkeypatch.setattr(adamw_bf16, "_launch_fused_direct", fake_launch)
    # 627 aligned tensors (Gemma 4 26B-A4B EP8 rank count) fit in 1 launch under HALO_ADAMW_BF16_FUSED_CLIP=1.
    gemma_params = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(627)]
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"), env_pinned("HALO_ADAMW_BF16_FUSED_CLIP", "1"):
        opt_gemma = AdamWBF16([(f"g{i}", p) for i, p in enumerate(gemma_params)], lr=1e-3)
    for p in gemma_params:
        p.grad = torch.randn(32).bfloat16()
    opt_gemma.step()
    assert [row[0] for row in launches] == [627]
    assert {row[1] for row in launches} == {1024}
    assert {row[2] for row in launches} == {MULTI_TENSOR_MAX_REGISTERS}

    # Exact GPT-OSS-20B EP8 divisibility counts (362 div16 + 73 x 360 = 435 tensors) launch in [362, 73]
    # at TABLE_SIZE=512 when FUSED_CLIP=0 and TABLE_SIZE=1024 when FUSED_CLIP=1.
    gptoss_sizes = [32] * 362 + [360] * 73
    gptoss_params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in gptoss_sizes]
    for fc_val, expected_ts in (("0", 512), ("1", 1024)):
        with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"), env_pinned("HALO_ADAMW_BF16_FUSED_CLIP", fc_val):
            opt_gptoss = AdamWBF16([(f"go{i}", p) for i, p in enumerate(gptoss_params)], lr=1e-4)
        for p, n in zip(gptoss_params, gptoss_sizes, strict=True):
            p.grad = torch.randn(n).bfloat16()
        launches.clear()
        opt_gptoss.step()
        assert [row[0] for row in launches] == [362, 73]
        assert {row[1] for row in launches} == {expected_ts}

    # Past 1024 aligned tensors -> splits cleanly into [1024, 26] + odd + skips empty.
    sizes = [32] * 1050 + [33] * 3 + [0]
    params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"), env_pinned("HALO_ADAMW_BF16_FUSED_CLIP", "1"):
        opt = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)
    for step in (1, 2):
        for p, n in zip(params, sizes, strict=True):
            p.grad = torch.randn(n).bfloat16()
        launches.clear()
        opt.step()
        assert [row[0] for row in launches] == [1024, 26, 3], f"step {step}"


def test_multi_tensor_rejects_non_contiguous_grad(monkeypatch):
    monkeypatch.setattr(adamw_bf16, "_launch_fused_direct", lambda *args, **kwargs: None)
    p = _CudaParameter(torch.zeros(4, 8, dtype=torch.bfloat16))
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"):
        opt = AdamWBF16([("w", p)], lr=1e-3)
    p.grad = torch.zeros(8, 4, dtype=torch.bfloat16).t()
    with pytest.raises(ValueError, match="contiguous, element-aligned local shards"):
        opt.step()


@pytest.mark.parametrize("skipped", [False, True], ids=["finite", "skipped"])
def test_fast_skip_holds_no_strong_state_references(monkeypatch, skipped):
    monkeypatch.setattr(adamw_bf16, "_launch_fused_direct", lambda *args, **kwargs: None)
    params = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(4)]
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"):
        opt = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-3)
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    old_ref = weakref.ref(opt.state[params[0]]["exp_avg"])
    opt.skip_next_step_if(torch.tensor(skipped))
    opt.step()
    opt.settle_step(skipped=skipped)
    opt.state.clear()
    assert old_ref() is None, "fast multi-tensor cache or skip rollback retained replaced optimizer state"


def test_fast_skip_unflagged_settle_raises(monkeypatch):
    monkeypatch.setattr(adamw_bf16, "_launch_fused_direct", lambda *args, **kwargs: None)
    p = _CudaParameter(torch.zeros(32, dtype=torch.bfloat16))
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"):
        opt = AdamWBF16([("w", p)], lr=1e-3)
    p.grad = torch.ones_like(p)
    opt.skip_next_step_if(torch.tensor(True))
    opt.step()
    opt.step()
    with pytest.raises(RuntimeError, match="ran without a skip flag"):
        opt.settle_step(skipped=True)


def test_install_deferred_clip_guards_parallel_modes_and_is_idempotent():
    p = _CudaParameter(torch.zeros(32, dtype=torch.bfloat16))
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"):
        opt = AdamWBF16([("w", p)], lr=1e-3)

    for kwargs in ({"is_tp_mode": True}, {"is_pp_mode": True}, {"is_cp_mode": True}):
        trainer, _ = _fake_trainer(opt)
        assert not install_deferred_clip_grad_norm(trainer, _dense_pcfg(**kwargs))

    # A fake EP trainer missing GradientClippingMixin hooks is skipped safely.
    trainer_stub, _ = _fake_trainer(opt, ep_layers=[object()])
    assert not install_deferred_clip_grad_norm(trainer_stub, _dense_pcfg(has_ep_group=True))

    # Real EP trainer installs idempotently.
    ep_trainer, *_ = _fake_ep_trainer(opt, [p])
    assert install_deferred_clip_grad_norm(ep_trainer, _dense_pcfg(has_ep_group=True))
    wrapped_ep = ep_trainer.accelerator.clip_grad_norm_
    assert install_deferred_clip_grad_norm(ep_trainer, _dense_pcfg(has_ep_group=True))
    assert ep_trainer.accelerator.clip_grad_norm_ is wrapped_ep

    # Dense 1-GPU ParallelismConfig qualifies and installs idempotently.
    pcfg_dense = _dense_pcfg()
    trainer, _ = _fake_trainer(opt)
    assert install_deferred_clip_grad_norm(trainer, pcfg_dense)
    wrapped = trainer.accelerator.clip_grad_norm_
    assert install_deferred_clip_grad_norm(trainer, pcfg_dense)
    assert trainer.accelerator.clip_grad_norm_ is wrapped


def test_deferred_clip_reuses_staged_slot_and_handles_skip_rollback_and_lr_mutation(monkeypatch):
    adam_launches = []
    norm_launches = []

    def fake_adam(
        p, grad, ea, easq, index, hparams, num_tensors, num_programs, scale, skip, table_size, maxnreg, spec
    ):
        adam_launches.append((index.clone(), hparams.clone(), scale))

    def fake_norm(grad_base, norm_first_prog, dev_idx, num_tensors, norm_sq_buf, num_norm_programs, **kwargs):
        norm_launches.append(num_tensors)
        norm_sq_buf.fill_(4.0)

    monkeypatch.setattr(adamw_bf16, "_launch_fused_direct", fake_adam)
    params = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(4)]
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"), env_pinned("HALO_ADAMW_BF16_FUSED_CLIP", "1"):
        opt = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)
    opt._multi_tensor_cache._norm_launch_fn = fake_norm

    trainer, fallback_calls = _fake_trainer(opt)
    assert install_deferred_clip_grad_norm(trainer, _dense_pcfg())

    # Step 1: state not yet materialized -> falls back to get_total_norm, still defers clip scale.
    for p in params:
        p.grad = torch.ones_like(p)
    orig_grad_val = params[0].grad.clone()
    norm1 = trainer.accelerator.clip_grad_norm_(params, 1.0)
    assert not fallback_calls
    assert not norm_launches
    assert torch.equal(params[0].grad, orig_grad_val)
    assert opt._grad_scale is not None
    assert norm1.item() > 1.0
    opt.step()
    assert len(adam_launches) == 1

    # Step 2 (steady state): uses fused norm kernel and shares staging slot with step().
    for p in params:
        p.grad = torch.full_like(p, 0.5)
    norm2 = trainer.accelerator.clip_grad_norm_(params, 1.0)
    assert norm_launches == [4]
    assert abs(norm2.float().item() - 4.0) < 1e-2
    assert opt._multi_tensor_cache._prepared_clip is not None
    opt.step()
    assert opt._multi_tensor_cache._prepared_clip is None
    assert len(adam_launches) == 2
    expected_seed_step2 = sr_seed_pair(_SR_KEY, 2, sr_param_index("w0"))[0]
    assert adam_launches[-1][0][2, 0].item() == expected_seed_step2

    # Step 3 skip rollback refreshes seeds on step 4.
    for p in params:
        p.grad = torch.full_like(p, 0.5)
    opt.skip_next_step_if(torch.tensor(True))
    opt.step()
    for p in params:
        p.grad = torch.full_like(p, 0.5)
    trainer.accelerator.clip_grad_norm_(params, 1.0)
    assert opt._multi_tensor_cache._prepared_clip.chunks[0].expected_first_step == 4
    opt.settle_step(skipped=True)
    assert opt.state[params[0]]["step"] == 2
    opt.step()
    expected_seed_step3 = sr_seed_pair(_SR_KEY, 3, sr_param_index("w0"))[0]
    assert adam_launches[-1][0][2, 0].item() == expected_seed_step3

    # LR mutation between clip and step refreshes hparams.
    for p in params:
        p.grad = torch.full_like(p, 0.5)
    trainer.accelerator.clip_grad_norm_(params, 1.0)
    opt.param_groups[0]["lr"] = 5e-3
    opt.step()
    expected_step_size = 5e-3 / (1.0 - 0.9**4)
    assert abs(adam_launches[-1][1][2, 0].item() - expected_step_size) < 1e-6

    # zero_grad() clears deferred scale and prepared clip with no retained grad refs.
    g_obj = torch.full_like(params[0], 0.5)
    g_ref = weakref.ref(g_obj)
    params[0].grad = g_obj
    del g_obj
    trainer.accelerator.clip_grad_norm_(params, 1.0)
    opt.zero_grad(set_to_none=True)
    assert opt._grad_scale is None
    assert opt._multi_tensor_cache._prepared_clip is None
    assert g_ref() is None

    # Ineligible calls fall back cleanly to original clip_grad_norm_.
    for p in params:
        p.grad = torch.ones_like(p)
    trainer.accelerator.clip_grad_norm_(params[:2], 1.0)
    trainer.accelerator.clip_grad_norm_(params, 1.0, norm_type=1.0)
    trainer.accelerator.clip_grad_norm_(params, 0.0)
    assert len(fallback_calls) == 3


def test_ep_fast_clip_fuses_single_group_div_and_fallback_applies_div(monkeypatch):
    std_launches = []
    pre_launches = []
    norm_calls = []

    def fake_std(*args):
        std_launches.append(args)

    def fake_pre(*args):
        pre_launches.append(args)

    def fake_norm(
        grad_base, norm_first_prog, dev_idx, num_tensors, norm_sq_buf, num_norm_programs, *, grad_pre_scale=None, **kw
    ):
        norm_calls.append((num_tensors, None if grad_pre_scale is None else grad_pre_scale.tolist()))
        norm_sq_buf.fill_(1.0)

    monkeypatch.setattr(adamw_bf16, "_launch_fused_direct", fake_std)
    params = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(4)]
    expert_params = params[:2]
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"), env_pinned("HALO_ADAMW_BF16_FUSED_CLIP", "1"):
        opt = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2)
    opt._multi_tensor_cache._norm_launch_fn = fake_norm
    opt._multi_tensor_cache._prescaled_launch_fn = fake_pre

    trainer, clip_calls, sweep_calls, _ = _fake_ep_trainer(opt, expert_params, stage_world_size=8)
    assert install_deferred_clip_grad_norm(trainer, _dense_pcfg(has_ep_group=True))

    # Step 1: plan not built -> delegates to stock EP clip, builds plan in step().
    for p in params:
        p.grad = torch.full_like(p, 8.0)
    trainer.accelerator.clip_grad_norm_(params, 1.0)
    assert len(clip_calls) == 1
    opt.step()
    assert len(std_launches) == 1 and not pre_launches
    trainer.state.global_step = 1

    # Step 2: steady state -> single-launch prescaled norm (1/8 on experts, 1.0 on non-experts),
    # claims _deferred_sweep_last_step, does not mutate grads, launches prescaled AdamWBF16!
    for p in params:
        p.grad = torch.full_like(p, 8.0)
    norm = trainer.accelerator.clip_grad_norm_(params, 1.0)
    assert len(clip_calls) == 1  # did not fall back
    assert not sweep_calls
    assert norm_calls == [(4, [0.125, 0.125, 1.0, 1.0])]
    assert trainer._deferred_sweep_last_step == (trainer.state, 1)
    assert abs(norm.item() - 2.0) < 1e-5
    assert torch.equal(params[0].grad, torch.full_like(params[0], 8.0))
    opt.step()
    assert len(pre_launches) == 1
    assert len(std_launches) == 1
    trainer.state.global_step = 2

    # Step 3 safety net: if expert grad is replaced between clip and step(), prepared validation fails and
    # step() falls back cleanly by dividing expert grads in place before stepping!
    for p in params:
        p.grad = torch.full_like(p, 16.0)
    trainer.accelerator.clip_grad_norm_(params, 1.0)
    # Replace expert grad tensor so prepared pointer validation fails.
    params[0].grad = torch.full_like(params[0], 16.0)
    opt.step()
    assert len(std_launches) == 2
    assert torch.equal(params[0].grad, torch.full_like(params[0], 2.0)), "fallback must apply deferred expert div"
    assert torch.equal(params[2].grad, torch.full_like(params[2], 16.0)), "non-expert grad must remain untouched"


def test_ep_fast_clip_cross_replica_sweep_runs_once_even_on_norm_fallback(monkeypatch):
    monkeypatch.setattr(adamw_bf16, "_launch_fused_direct", lambda *args: None)
    params = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(3)]
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"):
        opt = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2)
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()

    # Force prepare_and_ep_grad_norm_sq to return None (e.g. grad layout changed) after cross-replica sweep.
    monkeypatch.setattr(opt._multi_tensor_cache, "prepare_and_ep_grad_norm_sq", lambda *a, **kw: None)
    trainer, clip_calls, sweep_calls, norm_calls = _fake_ep_trainer(
        opt, params[:1], stage_world_size=16, sweep_reduces_across_replicas=True
    )
    assert install_deferred_clip_grad_norm(trainer, _dense_pcfg(has_ep_group=True))
    got = trainer.accelerator.clip_grad_norm_(params, 1.0)
    assert len(sweep_calls) == 1, "cross-replica sweep must run exactly once"
    assert not clip_calls, "must not re-enter stock clip (which would sweep a second time)"
    assert norm_calls == [3]
    assert got.item() == 2.0
    assert opt._grad_scale is not None


def test_reduce_ep_bucket_norm_sq_fuses_same_group_all_reduce(monkeypatch):
    calls = []

    def fake_all_reduce(tensor, op=None, group=None):
        calls.append(group)
        tensor.mul_(2.0)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda g: list(g))

    # Identical rank lists -> 1 fused all_reduce
    same_a, same_b = [0, 1, 2, 3], [0, 1, 2, 3]
    trainer_same, *_ = _fake_ep_trainer(None, [], fsdp_wrapped=True, dispatch_ep_group=same_b, fsdp_group=same_a)
    bucket_sq = torch.tensor([3.0, 5.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    total = _reduce_ep_bucket_norm_sq(trainer_same, bucket_sq, set(), [])
    assert len(calls) == 1
    assert abs(total.item() - (1.0 + 2.0 * (3.0 + 5.0))) < 1e-6

    # Disjoint rank lists -> 2 separate all_reduces
    calls.clear()
    diff_a, diff_b = [0, 1, 2, 3], [0, 1]
    trainer_diff, *_ = _fake_ep_trainer(None, [], fsdp_wrapped=True, dispatch_ep_group=diff_b, fsdp_group=diff_a)
    total2 = _reduce_ep_bucket_norm_sq(trainer_diff, bucket_sq, set(), [])
    assert len(calls) == 2
    assert abs(total2.item() - (1.0 + 2.0 * 3.0 + 2.0 * 5.0)) < 1e-6


def test_ep_prepare_and_try_run_prepared_handles_fsdp2_dtensors_and_plain_experts(monkeypatch, tmp_path):
    """Verify mixed FSDP2 DTensor params + plain expert params run with zero fallback on Gloo."""
    pre_launches = []
    norm_calls = []

    def fake_norm(grad_base, norm_first_prog, dev_idx, num_tensors, norm_sq_buf, num_norm_programs, **kw):
        norm_calls.append(num_tensors)
        norm_sq_buf.fill_(1.0)

    def fake_pre(*args):
        pre_launches.append(args)

    monkeypatch.setattr(adamw_bf16, "_launch_fused_direct", lambda *args: None)
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg_mt_fsdp2'}")
    try:
        mesh = init_device_mesh("cpu", (1,))
        dense = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        fully_shard(dense, mesh=mesh)
        expert = nn.Parameter(torch.randn(2, 32, 32, dtype=torch.bfloat16))
        # Pretend both are CUDA parameters so MultiTensorStepCache takes the fused path on CPU.
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"), env_pinned("HALO_ADAMW_BF16_FUSED_CLIP", "1"):
            opt = AdamWBF16([("dense.weight", dense.weight), ("expert.w", expert)], lr=1e-3)
        opt._multi_tensor_cache._norm_launch_fn = fake_norm
        opt._multi_tensor_cache._prescaled_launch_fn = fake_pre

        # Step 1 builds plan with 1 DTensor + 1 plain tensor.
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        (dense(x).sum() + expert.sum()).backward()
        opt.step()
        plan = opt._multi_tensor_cache._plan
        assert plan is not None and not plan.all_plain_tensors and len(plan.chunks) == 1

        # Step 2: prepared EP norm + prepared prescaled step succeed with zero fallback on mixed DTensor+plain!
        opt.zero_grad(set_to_none=True)
        (dense(x).sum() + expert.sum()).backward()
        expert_ids = {id(expert)}
        bucket_sq = opt._multi_tensor_cache.prepare_and_ep_grad_norm_sq(
            opt.param_groups,
            opt.state,
            expert_param_ids=expert_ids,
            tp_sharded_plain_ids=set(),
            has_device_mesh=False,
            bucket_resolver=None,
            expert_divisor=8.0,
        )
        assert bucket_sq is not None
        assert norm_calls == [2]
        assert bucket_sq[0].item() == 1.0 and bucket_sq[1].item() == 1.0  # expert + fsdp_full
        opt.defer_expert_grad_divisor(expert_ids, 8.0)
        opt.step()
        assert len(pre_launches) == 1
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("arch", [89, 90, 100, 103], ids=lambda a: f"sm{a}")
@pytest.mark.parametrize("has_scale", [False, True], ids=["no_scale", "scale"])
def test_1024_maxreg40_compiled_kernel_matches_lone_tensor_ir(arch, has_scale):
    """Compiler IR proof that TABLE_SIZE=1024 at maxnreg=40 computes identical ops/dataflow to _per_parameter_kernel."""
    target = GPUTarget("cuda", arch, 32)
    divisible = (True, True, True, True, True)
    scale_ptr = "*fp32" if has_scale else "*bf16"
    oracle_sig = {
        "p_ptr": "*bf16",
        "grad_ptr": "*bf16",
        **dict.fromkeys(("ea_ptr", "easq_ptr"), "*bf16"),
        **dict.fromkeys(
            ("beta1", "beta2", "step_size", "bc2_sqrt", "eps", "wd_factor", "one_minus_beta1", "one_minus_beta2"),
            "fp32",
        ),
        "n_elements": "i32",
        "seed": "i32",
        "grad_scale_ptr": scale_ptr,
        "HAS_GRAD_SCALE": "constexpr",
        "BLOCK_SIZE": "constexpr",
    }
    oracle = _compiled_asm(
        _per_parameter_kernel,
        target,
        oracle_sig,
        {"HAS_GRAD_SCALE": has_scale, "BLOCK_SIZE": SR_BLOCK_SIZE},
        ("p_ptr", "grad_ptr", "ea_ptr", "easq_ptr", "grad_scale_ptr", "n_elements"),
    )
    spec = _specialization([divisible])
    fused_sig = {
        "p_base": "*bf16",
        "grad_base": "*bf16",
        **dict.fromkeys(("ea_base", "easq_base"), "*bf16"),
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": scale_ptr,
        "skip_ptr": "*i1",
        **dict.fromkeys(
            ("HAS_GRAD_SCALE", "HAS_SKIP", *spec, "TABLE_SIZE", "BLOCKS_PER_PROGRAM", "BLOCK_SIZE"),
            "constexpr",
        ),
    }
    fused = _compiled_asm(
        _adam_bf16_sr_kernel,
        target,
        fused_sig,
        {
            "HAS_GRAD_SCALE": has_scale,
            "HAS_SKIP": True,
            "TABLE_SIZE": MULTI_TENSOR_TABLE_SIZE,
            "BLOCKS_PER_PROGRAM": adamw_bf16._BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
            **spec,
        },
        ("p_base", "grad_base", "ea_base", "easq_base", "index_table", "hparam_table", "grad_scale_ptr"),
        maxnreg=MULTI_TENSOR_MAX_REGISTERS,
    )
    assert not re.search(r"\b(?:ld|st)\.local\b", fused["ptx"])
    interned: dict = {}
    assert _store_dataflow(fused["ttgir"], interned) == _store_dataflow(oracle["ttgir"], interned)

    def data_accesses(ptx: str) -> collections.Counter:
        return collections.Counter(
            op for op in _GLOBAL_ACCESS.findall(ptx) if op not in _TABLE_LOADS and op != _SKIP_FLAG_LOAD
        )

    def float_ops(ptx: str) -> collections.Counter:
        return collections.Counter(op for op in _FLOAT_OP.findall(ptx) if ".f32" in op or ".bf16" in op)

    assert data_accesses(fused["ptx"]) == data_accesses(oracle["ptx"])
    assert float_ops(fused["ptx"]) == float_ops(oracle["ptx"])


@pytest.mark.parametrize("arch", [89, 90, 100, 103], ids=lambda a: f"sm{a}")
def test_prescaled_adam_and_norm_kernels_compile_cleanly_at_1024(arch):
    """Real Triton compilation check for prescaled AdamWBF16 and norm_sq kernels at TABLE_SIZE=1024."""
    target = GPUTarget("cuda", arch, 32)
    spec = _specialization([(True, True, True, True, True)])
    pre_sig = {
        "p_base": "*bf16",
        "grad_base": "*bf16",
        **dict.fromkeys(("ea_base", "easq_base"), "*bf16"),
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "grad_pre_scale_ptr": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": "*fp32",
        "skip_ptr": "*i1",
        **dict.fromkeys(
            ("HAS_GRAD_SCALE", "HAS_SKIP", *spec, "TABLE_SIZE", "BLOCKS_PER_PROGRAM", "BLOCK_SIZE"),
            "constexpr",
        ),
    }
    pre_asm = _compiled_asm(
        _adam_bf16_sr_prescaled_kernel,
        target,
        pre_sig,
        {
            "HAS_GRAD_SCALE": True,
            "HAS_SKIP": True,
            "TABLE_SIZE": MULTI_TENSOR_TABLE_SIZE,
            "BLOCKS_PER_PROGRAM": adamw_bf16._BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
            **spec,
        },
        (
            "p_base",
            "grad_base",
            "ea_base",
            "easq_base",
            "index_table",
            "hparam_table",
            "grad_pre_scale_ptr",
            "grad_scale_ptr",
        ),
        maxnreg=MULTI_TENSOR_MAX_REGISTERS,
    )
    assert not re.search(r"\b(?:ld|st)\.local\b", pre_asm["ptx"])

    for has_pre in (False, True):
        norm_sig = {
            "grad_base": "*bf16",
            "norm_first_prog": "*i64",
            "index_table": "*i64",
            "grad_pre_scale_ptr": "*fp32",
            "num_tensors": "i32",
            "per_tensor_sq_ptr": "*fp32",
            **dict.fromkeys(
                (
                    "HAS_GRAD_PRE_SCALE",
                    "NUMEL_DIVISIBLE",
                    "GRAD_ALIGNED",
                    "TABLE_SIZE",
                    "BLOCKS_PER_PROGRAM",
                    "BLOCK_SIZE",
                ),
                "constexpr",
            ),
        }
        asm = _compiled_asm(
            _multi_tensor_norm_sq_kernel,
            target,
            norm_sig,
            {
                "HAS_GRAD_PRE_SCALE": has_pre,
                "NUMEL_DIVISIBLE": True,
                "GRAD_ALIGNED": True,
                "TABLE_SIZE": MULTI_TENSOR_TABLE_SIZE,
                "BLOCKS_PER_PROGRAM": _NORM_BLOCKS_PER_PROGRAM,
                "BLOCK_SIZE": SR_BLOCK_SIZE,
            },
            ("grad_base", "norm_first_prog", "index_table", "grad_pre_scale_ptr", "per_tensor_sq_ptr"),
            num_warps=_NORM_NUM_WARPS,
        )
        assert not re.search(r"\b(?:ld|st)\.local\b", asm["ptx"])


def test_fast_multi_tensor_matches_per_parameter_interpreted():
    assert probe_findings(_INTERPRET_PROBE, _MARKER) == []


def test_multi_tensor_norm_and_prescaled_ep_matches_oracle_interpreted():
    assert probe_findings(_NORM_INTERPRET_PROBE, _NORM_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
