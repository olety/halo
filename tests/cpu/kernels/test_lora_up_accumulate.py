"""``halo.kernels.lora_up_accumulate``: which operands the stream takes, ``torch.addmm``'s result everywhere else, the
op's shape contract. Its bits against cuBLAS, and its two roundings, are checked on the GPU
(tests/gpu/kernels/test_lora_up_accumulate.py): the Triton interpreter does not round a mid-kernel bf16 cast as a GPU does."""

import pytest
import torch

from halo.kernels import lora_up_accumulate as up
from halo.kernels.lora_up_accumulate import lora_up_accumulate, lora_up_accumulate_refusal


def _operands(rows: int = 8, cols: int = 32, rank: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(rows * 131 + cols * 7 + rank)
    return tuple(
        torch.randn(shape, generator=generator).to(torch.bfloat16)
        for shape in ((rows, cols), (rows, rank), (cols, rank))
    )


@pytest.mark.parametrize(
    ("rank", "taken"), [(0, False), (8, False), (16, True), (24, False), (64, True), (256, True), (272, False)]
)
def test_the_stream_takes_ranks_in_multiples_of_16_up_to_the_measured_largest(rank, taken):
    assert (up._operand_refusal(*_operands(rank=rank)) is None) is taken


def test_the_stream_refuses_other_dtypes_shapes_and_layouts():
    base, h, lora_b = _operands()
    assert up._operand_refusal(base, h, lora_b) is None
    assert up._operand_refusal(base.float(), h.float(), lora_b.float())
    assert up._operand_refusal(base, h.half(), lora_b)
    assert up._operand_refusal(base.unsqueeze(0), h, lora_b)
    assert up._operand_refusal(base, h[:-1], lora_b)
    assert up._operand_refusal(base, h, lora_b[:-1])
    assert up._operand_refusal(base.t().contiguous().t(), h, lora_b)
    assert up._operand_refusal(base, h, lora_b.t().contiguous().t())


def test_a_refused_call_and_the_switch_keep_addmms_result(monkeypatch):
    base, h, lora_b = _operands(rank=64)
    assert "cpu" in lora_up_accumulate_refusal(base, h, lora_b)
    for scaling in (2.0, 0.3):
        assert torch.equal(
            lora_up_accumulate(base, h, lora_b, scaling), torch.addmm(base, h, lora_b.t(), alpha=scaling)
        )
    monkeypatch.setattr(up, "_STREAM_ENABLED", False)
    assert lora_up_accumulate_refusal(base, h, lora_b) == "HALO_LORA_UP_STREAM=0"


def test_the_op_gives_the_base_shape_and_dtype_on_meta_tensors():
    base, h, lora_b = (t.to("meta") for t in _operands(rows=5, cols=48, rank=16))
    out = torch.ops.halo.lora_up_accumulate(base, h, lora_b, 2.0)
    assert out.shape == (5, 48) and out.dtype == torch.bfloat16 and out.device.type == "meta"
