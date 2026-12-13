#!/usr/bin/env python
"""Tests for the opt-in cached multi-tensor ``AdamWBF16`` launcher and deferred gradient clipping
(``HALO_ADAMW_BF16_MULTI_TENSOR``)."""

import collections
import re
import types
import weakref

import numpy as np
import pytest
import torch
import torch.nn as nn
from accelerate.utils import DistributedType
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
    MULTI_TENSOR_MAX_REGISTERS,
    MULTI_TENSOR_TABLE_SIZE,
    _multi_tensor_norm_sq_kernel,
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

# Skip rollback equivalence on both bf16 (through multi-tensor cache) and fp32 params.
build = adamw_bf16_builder("cpu")
findings.extend(device_skip_mismatches(build, build))
print({_MARKER!r} + "|".join(findings))
"""

_NORM_MARKER = "NORM_KERNEL_MISMATCHES:"
_NORM_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["HALO_ADAMW_BF16_MULTI_TENSOR"] = "1"
import torch
import torch.nn as nn
from halo.optimizers.adamw_bf16 import AdamWBF16

class _FakeCudaParam(nn.Parameter):
    @property
    def is_cuda(self):
        return True

findings = []
gen = torch.Generator().manual_seed(19)
shapes = [(64,), (2048,), (17, 19), (128, 32), (1,)]
params = [_FakeCudaParam((torch.randn(s, generator=gen) * 0.05).bfloat16()) for s in shapes]
opt = AdamWBF16([(f"w{{i}}", p) for i, p in enumerate(params)], lr=1e-3)
# Step 1 materializes state and builds plan
for p in params:
    p.grad = (torch.randn(p.shape, generator=gen) * 0.1).bfloat16()
opt.step()

# Step 2: test fused norm vs torch.nn.utils.get_total_norm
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

# Step 3: NaN gradient propagates NaN norm
opt._multi_tensor_cache.clear_prepared_clip()
params[2].grad = torch.full_like(params[2], float("nan"))
nan_norm = opt._multi_tensor_cache.prepare_and_grad_norm(opt.param_groups, opt.state)
if nan_norm is None or not torch.isnan(nan_norm).item():
    findings.append(f"expected NaN norm, got {{nan_norm}}")

# Step 4: inf gradient propagates inf norm
params[2].grad = torch.full_like(params[2], float("inf"))
inf_norm = opt._multi_tensor_cache.prepare_and_grad_norm(opt.param_groups, opt.state)
if inf_norm is None or not torch.isinf(inf_norm).item():
    findings.append(f"expected inf norm, got {{inf_norm}}")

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


def _dense_pcfg(*, has_ep_group=False, is_tp_mode=False, is_pp_mode=False, is_cp_mode=False):
    if not (has_ep_group or is_tp_mode or is_pp_mode or is_cp_mode):
        # Real 1-GPU ParallelismConfig has needs_ep_layers=True by default (use_grouped_gemm=True); dense models must
        # still qualify when _ep_layers() is empty.
        return ParallelismConfig(world_size=1, gpus_per_node=1)
    return types.SimpleNamespace(
        has_ep_group=has_ep_group,
        is_tp_mode=is_tp_mode,
        is_pp_mode=is_pp_mode,
        is_cp_mode=is_cp_mode,
    )


def test_switch_defaults_off_and_leaves_base_path_untouched(monkeypatch, caplog):
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))
    model = nn.Module()
    model.weight = _CudaParameter(torch.zeros(16, dtype=torch.bfloat16))
    args = types.SimpleNamespace(
        weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8
    )
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "0"), caplog.at_level("INFO", logger=adamw_bf16.logger.name):
        opt = adamw_bf16_optimizer_from_args(model, args, ["weight"])
    assert opt._multi_tensor_cache is None
    assert any("up to 1 per launch" in rec.getMessage() for rec in caplog.records)
    adamw_bf16._tensors_per_launch.cache_clear()


def test_switch_on_enables_512_launch_width_on_hopper(monkeypatch, caplog):
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))
    model = nn.Module()
    model.weight = _CudaParameter(torch.zeros(16, dtype=torch.bfloat16))
    args = types.SimpleNamespace(
        weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8
    )
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"), caplog.at_level("INFO", logger=adamw_bf16.logger.name):
        opt = adamw_bf16_optimizer_from_args(model, args, ["weight"])
    assert opt._multi_tensor_cache is not None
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


def test_multi_tensor_batches_up_to_512_and_tracks_reallocated_grads(monkeypatch):
    launches: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []

    def fake_launch(
        p, grad, ea, easq, index, hparams, num_tensors, num_programs, scale, skip, table_size, maxnreg, spec
    ):
        launches.append((num_tensors, table_size, maxnreg, index.clone(), hparams.clone()))

    monkeypatch.setattr(adamw_bf16, "_launch_fused_direct", fake_launch)
    sizes = [32] * 398 + [33] * 3 + [0] + [32] * 140
    params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"):
        opt = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)

    for step in (1, 2, 3):
        for p, n in zip(params, sizes, strict=True):
            p.grad = torch.randn(n).bfloat16()
        launches.clear()
        opt.step()
        # 538 aligned params -> chunks of 512 + 26; 3 odd params -> chunk of 3; empty param skipped.
        assert [row[0] for row in launches] == [512, 26, 3], f"step {step} launch counts"
        assert {row[1] for row in launches} == {MULTI_TENSOR_TABLE_SIZE}
        assert {row[2] for row in launches} == {MULTI_TENSOR_MAX_REGISTERS}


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

    for kwargs in ({"has_ep_group": True}, {"is_tp_mode": True}, {"is_pp_mode": True}, {"is_cp_mode": True}):
        trainer, _ = _fake_trainer(opt)
        assert not install_deferred_clip_grad_norm(trainer, _dense_pcfg(**kwargs))

    # A model with EP-patched layers (e.g. single-GPU MoE grouped GEMM) keeps Halo's EP clip.
    trainer_moe, _ = _fake_trainer(opt, ep_layers=[object()])
    assert not install_deferred_clip_grad_norm(trainer_moe, _dense_pcfg())

    # A dense 1-GPU ParallelismConfig (needs_ep_layers=True, empty _ep_layers) qualifies and installs idempotently.
    pcfg_dense = _dense_pcfg()
    assert pcfg_dense.needs_ep_layers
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
        norm_sq_buf.fill_(4.0)  # norm of 4 tensors -> sqrt(4 * 4) = 4.0

    monkeypatch.setattr(adamw_bf16, "_launch_fused_direct", fake_adam)
    params = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(4)]
    with env_pinned("HALO_ADAMW_BF16_MULTI_TENSOR", "1"):
        opt = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)
    opt._multi_tensor_cache._norm_launch_fn = fake_norm

    trainer, fallback_calls = _fake_trainer(opt)
    assert install_deferred_clip_grad_norm(trainer, _dense_pcfg())

    # Step 1: state not yet materialized -> falls back to torch.nn.utils.get_total_norm, still defers clip scale!
    for p in params:
        p.grad = torch.ones_like(p)
    orig_grad_val = params[0].grad.clone()
    norm1 = trainer.accelerator.clip_grad_norm_(params, 1.0)
    assert not fallback_calls
    assert not norm_launches
    assert torch.equal(params[0].grad, orig_grad_val), "deferred clip must not mutate p.grad in place"
    assert opt._grad_scale is not None
    assert norm1.item() > 1.0
    opt.step()
    assert len(adam_launches) == 1
    assert adam_launches[-1][2] is not None

    # Step 2 (steady state): uses fused norm kernel AND shares staging slot with AdamWBF16.step().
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

    # Step 3: simulate NonFiniteStepGuardMixin skipping step 3, then clip_grad_norm_ runs BEFORE settle_step(True)
    # on step 4 -> state["step"] rolls back from 3 to 2 before step() runs -> step() MUST refresh seeds to step 3!
    for p in params:
        p.grad = torch.full_like(p, 0.5)
    opt.skip_next_step_if(torch.tensor(True))
    opt.step()
    # Now state["step"] is 3 (unsettled). Next step's clip runs before settle_step(skipped=True):
    for p in params:
        p.grad = torch.full_like(p, 0.5)
    trainer.accelerator.clip_grad_norm_(params, 1.0)
    assert opt._multi_tensor_cache._prepared_clip.chunks[0].expected_first_step == 4
    # settle_step(True) rolls state["step"] back to 2!
    opt.settle_step(skipped=True)
    assert opt.state[params[0]]["step"] == 2
    # Now step() increments state["step"] to 3 -> mismatch with prepared expected_first_step=4 -> refreshes seeds!
    opt.step()
    expected_seed_step3 = sr_seed_pair(_SR_KEY, 3, sr_param_index("w0"))[0]
    assert adam_launches[-1][0][2, 0].item() == expected_seed_step3

    # LR mutation between clip_grad_norm_ and step() refreshes hparams!
    for p in params:
        p.grad = torch.full_like(p, 0.5)
    trainer.accelerator.clip_grad_norm_(params, 1.0)
    opt.param_groups[0]["lr"] = 5e-3
    opt.step()
    expected_step_size = 5e-3 / (1.0 - 0.9**4)
    assert abs(adam_launches[-1][1][2, 0].item() - expected_step_size) < 1e-6

    # zero_grad() after clip_grad_norm_ drops deferred scale and prepared clip, holding no grad refs.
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
    trainer.accelerator.clip_grad_norm_(params[:2], 1.0)  # subset of params
    trainer.accelerator.clip_grad_norm_(params, 1.0, norm_type=1.0)  # non-L2 norm
    trainer.accelerator.clip_grad_norm_(params, 0.0)  # clipping disabled
    assert len(fallback_calls) == 3


@pytest.mark.parametrize("arch", [89, 90, 100, 103], ids=lambda a: f"sm{a}")
@pytest.mark.parametrize("has_scale", [False, True], ids=["no_scale", "scale"])
def test_512_maxreg40_compiled_kernel_matches_lone_tensor_ir(arch, has_scale):
    """Compiler IR proof that TABLE_SIZE=512 at maxnreg=40 computes identical ops/dataflow to _per_parameter_kernel."""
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
def test_norm_sq_kernel_compiles_cleanly(arch):
    """Real Triton compilation check for the multi-tensor norm kernel across Ada, Hopper, and Blackwell targets."""
    target = GPUTarget("cuda", arch, 32)
    sig = {
        "grad_base": "*bf16",
        "norm_first_prog": "*i64",
        "index_table": "*i64",
        "num_tensors": "i32",
        "per_tensor_sq_ptr": "*fp32",
        **dict.fromkeys(
            ("NUMEL_DIVISIBLE", "GRAD_ALIGNED", "TABLE_SIZE", "BLOCKS_PER_PROGRAM", "BLOCK_SIZE"),
            "constexpr",
        ),
    }
    asm = _compiled_asm(
        _multi_tensor_norm_sq_kernel,
        target,
        sig,
        {
            "NUMEL_DIVISIBLE": True,
            "GRAD_ALIGNED": True,
            "TABLE_SIZE": MULTI_TENSOR_TABLE_SIZE,
            "BLOCKS_PER_PROGRAM": _NORM_BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
        },
        ("grad_base", "norm_first_prog", "index_table", "per_tensor_sq_ptr"),
        num_warps=_NORM_NUM_WARPS,
    )
    assert not re.search(r"\b(?:ld|st)\.local\b", asm["ptx"])


def test_fast_multi_tensor_matches_per_parameter_interpreted():
    assert probe_findings(_INTERPRET_PROBE, _MARKER) == []


def test_multi_tensor_norm_kernel_matches_get_total_norm_interpreted():
    assert probe_findings(_NORM_INTERPRET_PROBE, _NORM_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
