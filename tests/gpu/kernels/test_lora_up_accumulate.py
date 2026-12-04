#!/usr/bin/env python
"""The streamed LoRA up projection against ``torch.addmm`` (cuBLAS) bit for bit on a device it was measured on, at every
rank it takes there: exact and inexact scalings, row counts on both sides of the 64-row tile and up to 20,480, widths from
GQA's 256 to an MLP's 19,968 and two that end inside a column tile, a zero product over a -0.0 base and a base near the
bf16 maximum; the first-use probe's verdict and which op ran on either verdict; a cold probe inside a selective
checkpoint whose policy keeps ``addmm``; a launch on a side stream; the single-rounding form as the control the
comparison must catch; and ``addmm``'s own result for a rank it does not take and on every other device.

Run: torchrun --nproc_per_node=1 tests/gpu/kernels/test_lora_up_accumulate.py
"""

import functools

import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from halo.kernels import lora_up_accumulate as up
from halo.kernels.lora_up_accumulate import lora_up_accumulate, lora_up_accumulate_refusal
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

_SCALINGS = (0.5, 2.0, 4.0, 0.3, 1.5)
_RANKS = (16, 32, 64, 128, 256)
_ROWS = (1, 63, 64, 65, 1024, 16384, 20480)
_WIDTHS = (200, 256, 6600, 6656, 19968)


def _operands(rows: int, cols: int, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(rows * 7919 + cols * 31 + rank)
    base = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16, generator=generator)
    h = torch.randn(rows, rank, device="cuda", dtype=torch.bfloat16, generator=generator)
    lora_b = torch.randn(cols, rank, device="cuda", dtype=torch.bfloat16, generator=generator) * rank**-0.5
    if rows >= 3:
        h[1].zero_()
        base[1] = -0.0
        base[2] = 3.0e38
    return base, h, lora_b


def _differing(got: torch.Tensor, want: torch.Tensor) -> int:
    return int((got.view(torch.int16) != want.view(torch.int16)).sum())


def _counting_launches(saved: dict) -> list[int]:
    """Count the kernel's launches by wrapping the module's ``_launch``; restored by :func:`_restore_launch`."""
    calls = [0]
    original = up._launch

    def counted(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)

    saved["_launch"] = original
    up._launch = counted
    return calls


def _restore_launch(saved: dict) -> None:
    up._launch = saved["_launch"]


def check_the_stream_equals_addmm_bit_for_bit(max_rank: int) -> None:
    for scaling in _SCALINGS:
        for rank in (r for r in _RANKS if r <= max_rank):
            for cols in _WIDTHS:
                for rows in _ROWS:
                    base, h, lora_b = _operands(rows, cols, rank)
                    assert lora_up_accumulate_refusal(base, h, lora_b) is None
                    want = torch.addmm(base, h, lora_b.t(), alpha=scaling)
                    got = torch.ops.halo.lora_up_accumulate(base, h, lora_b, scaling)
                    differing = _differing(got, want)
                    assert differing == 0, (
                        f"{differing} elements differ at {rows}x{cols}, rank {rank}, scaling {scaling}"
                    )
        log(f"  scaling {scaling}: equal at ranks up to {max_rank}, widths {_WIDTHS}, rows {_ROWS}")


def check_the_comparison_catches_one_rounding() -> None:
    """The control: ``bf16(scaling * acc + base)`` with the product exact (fp64) differs from addmm, so equality above
    is not a comparison blind to the rounding form."""
    base, h, lora_b = _operands(1024, 6656, 64)
    product = (h.double() @ lora_b.double().t()).float()
    for scaling in (2.0, 0.3):
        one_rounding = (product * scaling + base.float()).to(torch.bfloat16)
        differing = _differing(one_rounding, torch.addmm(base, h, lora_b.t(), alpha=scaling))
        log(f"  scaling {scaling}: one rounding differs from addmm in {differing} of {one_rounding.numel()} elements")
        assert differing > 0


def check_the_probe_verdict_decides_which_op_runs() -> None:
    """A cold key probes, finds the stream equal and streams; a key held at a negative verdict runs addmm alone."""
    base, h, lora_b = _operands(4096, 6656, 64)
    want = torch.addmm(base, h, lora_b.t(), alpha=0.3)
    saved: dict = {}
    calls = _counting_launches(saved)
    try:
        up._probe_verdicts.clear()
        got = lora_up_accumulate(base, h, lora_b, 0.3)
        key = (base.device.index, 0.3, 64, 6656)
        assert up._probe_verdicts == {key: True}, up._probe_verdicts
        probe_launches = len(up._PROBE_ROWS)
        assert calls[0] == probe_launches + 1, calls[0]
        assert _differing(got, want) == 0
        up._probe_verdicts[key] = False
        got = lora_up_accumulate(base, h, lora_b, 0.3)
        assert calls[0] == probe_launches + 1, "a negative verdict still launched the stream"
        assert _differing(got, want) == 0
    finally:
        _restore_launch(saved)
        up._probe_verdicts.clear()


def check_a_cold_probe_inside_a_selective_checkpoint() -> None:
    """The policy keeps every ``addmm``. The first forward probes (cold key) between two kept ``addmm``s; its replay does
    not. The gradients equal those of a run whose key was warm: the probe left nothing in the checkpoint's cache."""
    rank, cols = 256, 512
    base, h, lora_b = _operands(256, cols, rank)
    weight = torch.randn(cols, cols, device="cuda", dtype=torch.bfloat16) * cols**-0.5

    def policy(_ctx, op, *_args, **_kwargs):
        return CheckpointPolicy.MUST_SAVE if op is torch.ops.aten.addmm.default else CheckpointPolicy.PREFER_RECOMPUTE

    def layer(x):
        first = torch.addmm(base, x, weight.t())
        with torch.no_grad():
            lora_up_accumulate(base, h, lora_b, 2.0)
        return torch.addmm(base, first.relu(), weight.t()).float().square().sum()

    def grad_of_layer(warm: bool) -> torch.Tensor:
        up._probe_verdicts.clear()
        if warm:
            lora_up_accumulate(base, h, lora_b, 2.0)
        x = torch.randn(
            256, cols, device="cuda", dtype=torch.bfloat16, generator=torch.Generator("cuda").manual_seed(3)
        )
        x.requires_grad_(True)
        context = functools.partial(create_selective_checkpoint_contexts, policy)
        checkpoint(layer, x, use_reentrant=False, context_fn=context).backward()
        return x.grad

    cold, warm = grad_of_layer(False), grad_of_layer(True)
    up._probe_verdicts.clear()
    assert _differing(cold, warm) == 0, "a cold probe inside the checkpoint changed the gradient"


def check_a_launch_on_a_side_stream() -> None:
    base, h, lora_b = _operands(16384, 6656, 64)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        got = torch.ops.halo.lora_up_accumulate(base, h, lora_b, 2.0)
    torch.cuda.current_stream().wait_stream(side)
    assert _differing(got, torch.addmm(base, h, lora_b.t(), alpha=2.0)) == 0


def check_a_refused_call_keeps_addmms_result(rank: int) -> None:
    base, h, lora_b = _operands(64, 256, rank)
    reason = lora_up_accumulate_refusal(base, h, lora_b)
    log(f"  rank {rank} refused here: {reason}")
    assert reason is not None
    got = lora_up_accumulate(base, h, lora_b, 0.3)
    assert _differing(got, torch.addmm(base, h, lora_b.t(), alpha=0.3)) == 0


@gpu_test_main(exact_world_size=1, prefix="lora_up_accumulate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    max_rank = up.MEASURED_MAX_RANK.get(torch.cuda.get_device_capability())
    if max_rank is None:
        record_check(checks, "unmeasured_device_keeps_addmm", lambda: check_a_refused_call_keeps_addmms_result(64))
        return {"checks": checks}
    record_check(checks, "stream_equals_addmm", lambda: check_the_stream_equals_addmm_bit_for_bit(max_rank))
    record_check(checks, "comparison_catches_one_rounding", check_the_comparison_catches_one_rounding)
    record_check(checks, "probe_verdict_decides_the_op", check_the_probe_verdict_decides_which_op_runs)
    if max_rank >= 256:
        record_check(
            checks, "cold_probe_inside_a_selective_checkpoint", check_a_cold_probe_inside_a_selective_checkpoint
        )
    record_check(checks, "side_stream", check_a_launch_on_a_side_stream)
    record_check(checks, "a_rank_not_a_power_of_two_keeps_addmm", lambda: check_a_refused_call_keeps_addmms_result(48))
    record_check(
        checks, "above_the_largest_rank_keeps_addmm", lambda: check_a_refused_call_keeps_addmms_result(2 * max_rank)
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
