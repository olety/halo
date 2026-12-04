"""``cuda_capability`` reads the raw compute capability of the device asked for, and ``unmeasured_refusal`` refuses
every CUDA device outside a kernel's measured set by name."""

import pytest
import torch

from halo.hardware import cuda_capability, unmeasured_refusal

_MEASURED = ((9, 0), (10, 0))


def _devices(monkeypatch, capabilities: dict[int, tuple[int, int]], current: int = 0, hip: str | None = None) -> list:
    read = []

    def get_device_capability(index):
        read.append(index)
        return capabilities[index]

    monkeypatch.setattr(torch.cuda, "get_device_capability", get_device_capability)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.version, "hip", hip)
    return read


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_no_capability_off_cuda(device):
    assert cuda_capability(torch.device(device)) is None
    assert unmeasured_refusal(torch.device("cpu"), _MEASURED, "x") is None


def test_an_unindexed_device_reads_the_current_one(monkeypatch):
    read = _devices(monkeypatch, {0: (9, 0), 1: (10, 3)}, current=1)
    assert cuda_capability(torch.device("cuda")) == (10, 3)
    assert cuda_capability(torch.device("cuda", 0)) == (9, 0)
    assert read == [1, 0]


def test_rocm_reports_no_cuda_capability(monkeypatch):
    _devices(monkeypatch, {0: (9, 4)}, hip="6.4")
    assert cuda_capability(torch.device("cuda", 0)) is None
    assert "device cuda: the kernel is unmeasured on this device" in unmeasured_refusal(
        torch.device("cuda", 0), _MEASURED, "the kernel"
    )


@pytest.mark.parametrize(
    ("capability", "measured"), [((9, 0), True), ((10, 0), True), ((10, 3), False), ((9, 4), False)]
)
def test_only_a_measured_capability_runs(monkeypatch, capability, measured):
    _devices(monkeypatch, {0: capability})
    reason = unmeasured_refusal(torch.device("cuda", 0), _MEASURED, "the kernel")
    if measured:
        assert reason is None
    else:
        assert (
            reason
            == f"SM{capability[0]}{capability[1]}: the kernel is unmeasured on this device (measured on SM90, SM100)"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
