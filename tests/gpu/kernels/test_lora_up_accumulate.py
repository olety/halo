#!/usr/bin/env python
"""The streamed LoRA up projection against ``torch.addmm`` (cuBLAS) bit for bit on a device it was measured on, at every
rank up to that device's largest: exact and inexact scalings, row counts on both sides of the 64-row tile and up to
20,480, widths from GQA's 256 to an MLP's 19,968, a zero product over a -0.0 base and a base near the bf16 maximum; the
first-use probe's verdict; the single-rounding form as the control the comparison must catch; and ``addmm``'s own result
above the largest rank and on every other device.

Run: torchrun --nproc_per_node=1 tests/gpu/kernels/test_lora_up_accumulate.py
"""

import torch

from halo.kernels import lora_up_accumulate as up
from halo.kernels.lora_up_accumulate import lora_up_accumulate, lora_up_accumulate_refusal
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

_SCALINGS = (0.5, 2.0, 4.0, 0.3, 1.5)
_RANKS = (16, 32, 64, 128, 256)
_ROWS = (1, 63, 64, 65, 1024, 16384, 20480)
_WIDTHS = (256, 6656, 19968)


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
        log(f"  scaling {scaling}: equal at ranks {_RANKS}, widths {_WIDTHS}, rows {_ROWS}")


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


def check_the_first_use_probe_finds_the_stream_equal() -> None:
    up._probe_verdicts.clear()
    base, h, lora_b = _operands(4096, 6656, 64)
    for scaling in (2.0, 0.3):
        assert torch.equal(
            lora_up_accumulate(base, h, lora_b, scaling), torch.addmm(base, h, lora_b.t(), alpha=scaling)
        )
    assert len(up._probe_verdicts) == 2 and all(up._probe_verdicts.values()), up._probe_verdicts


def check_a_refused_call_keeps_addmms_result(rank: int) -> None:
    base, h, lora_b = _operands(64, 256, rank)
    reason = lora_up_accumulate_refusal(base, h, lora_b)
    log(f"  refused here: {reason}")
    assert reason is not None
    assert torch.equal(lora_up_accumulate(base, h, lora_b, 0.3), torch.addmm(base, h, lora_b.t(), alpha=0.3))


@gpu_test_main(exact_world_size=1, prefix="lora_up_accumulate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    max_rank = up.MEASURED_MAX_RANK.get(torch.cuda.get_device_capability())
    if max_rank is None:
        record_check(checks, "unmeasured_device_keeps_addmm", lambda: check_a_refused_call_keeps_addmms_result(64))
        return {"checks": checks}
    record_check(checks, "stream_equals_addmm", lambda: check_the_stream_equals_addmm_bit_for_bit(max_rank))
    record_check(checks, "comparison_catches_one_rounding", check_the_comparison_catches_one_rounding)
    record_check(checks, "first_use_probe", check_the_first_use_probe_finds_the_stream_equal)
    if max_rank + up.RANK_MULTIPLE <= max(_RANKS):
        record_check(
            checks,
            "above_the_largest_rank_keeps_addmm",
            lambda: check_a_refused_call_keeps_addmms_result(max_rank + up.RANK_MULTIPLE),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
