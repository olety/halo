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


def _capability(monkeypatch, capability: tuple[int, int], hip: str | None = None) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args, **_kwargs: capability)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(up, "_warned_unmeasured", set())


@pytest.mark.parametrize(
    ("capability", "rank", "taken"),
    [
        ((9, 0), 0, False),
        ((9, 0), 8, False),
        ((9, 0), 16, True),
        ((9, 0), 24, False),
        ((9, 0), 256, True),
        ((9, 0), 272, False),
        ((10, 0), 64, True),
        ((10, 0), 80, False),
        ((10, 0), 128, False),
        ((10, 3), 64, True),
        ((10, 3), 80, False),
    ],
)
def test_the_stream_takes_ranks_in_multiples_of_16_up_to_each_devices_measured_largest(capability, rank, taken):
    assert (up._operand_refusal(*_operands(rank=rank), up.MEASURED_MAX_RANK[capability]) is None) is taken


def test_the_stream_refuses_other_dtypes_shapes_and_layouts():
    base, h, lora_b = _operands()
    assert up._operand_refusal(base, h, lora_b, 256) is None
    assert up._operand_refusal(base.float(), h.float(), lora_b.float(), 256)
    assert up._operand_refusal(base, h.half(), lora_b, 256)
    assert up._operand_refusal(base.unsqueeze(0), h, lora_b, 256)
    assert up._operand_refusal(base, h[:-1], lora_b, 256)
    assert up._operand_refusal(base, h, lora_b[:-1], 256)
    assert up._operand_refusal(base.t().contiguous().t(), h, lora_b, 256)
    assert up._operand_refusal(base, h, lora_b.t().contiguous().t(), 256)


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (10, 3)])
def test_the_stream_runs_on_each_measured_device(monkeypatch, capability):
    _capability(monkeypatch, capability)
    assert up._device_refusal(torch.device("cuda", 0)) is None


@pytest.mark.parametrize(("capability", "hip"), [((10, 1), None), ((8, 9), None), ((12, 0), None), ((9, 4), "6.4")])
def test_an_unmeasured_device_keeps_addmm_with_one_warning(monkeypatch, caplog, capability, hip):
    _capability(monkeypatch, capability, hip)
    with caplog.at_level("WARNING", logger=up.__name__):
        reasons = [up._device_refusal(torch.device("cuda", 0)) for _ in range(2)]
    assert reasons[0] == reasons[1] and "unmeasured on this device" in reasons[0]
    assert [r.levelname for r in caplog.records if "unmeasured on this device" in r.message] == ["WARNING"]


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
