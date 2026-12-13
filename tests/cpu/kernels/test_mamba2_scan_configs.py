"""The chunk scan's kernel config tables (``halo/kernels/mamba2_scan``): an entry per shape and GPU, the GPU read once
per CUDA device index from its name, and a default for every other GPU and shape."""

import pytest
import torch

from halo.kernels.mamba2_scan.backward import BACKWARD_KERNEL_CONFIGS, get_backward_kernel_configs
from halo.kernels.mamba2_scan.forward import (
    FORWARD_KERNEL_CONFIGS,
    NEMOTRON_H_SHAPE,
    get_forward_kernel_configs,
    resolve_kernel_config_gpu,
)

# The config names the launchers read.
_FORWARD_KERNELS = {"chunk_cumsum", "bmm_chunk", "chunk_state", "state_passing", "chunk_scan"}
_BACKWARD_KERNELS = {
    "bwd_dstates",
    "state_passing_bwd",
    "bwd_dx",
    "bwd_dcb_ddA",
    "bwd_db",
    "bwd_dc",
    "chunk_cumsum_bwd",
}


@pytest.fixture
def device_names(monkeypatch):
    """CUDA device ``i`` is named ``device_names[i]`` and device 0 is current, with the GPU key cache empty before and
    after the test."""
    names: list[str] = []
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device_index: names[device_index])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    resolve_kernel_config_gpu.cache_clear()
    yield names
    resolve_kernel_config_gpu.cache_clear()


@pytest.mark.parametrize(
    ("name", "gpu"),
    [
        ("NVIDIA H100 80GB HBM3", "H100"),
        ("NVIDIA H100 PCIe", "H100"),
        ("NVIDIA H200", "H200"),
        ("NVIDIA H200 NVL", "H200"),
        ("NVIDIA GH200 480GB", "default"),
        ("NVIDIA B200", "default"),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "default"),
    ],
)
def test_the_gpu_key_is_a_word_of_the_device_name(device_names, name, gpu):
    device_names.append(name)
    assert resolve_kernel_config_gpu(0) == gpu


def test_the_gpu_key_is_read_once_per_device(device_names):
    device_names.append("NVIDIA H100 80GB HBM3")
    assert resolve_kernel_config_gpu(0) == "H100"
    device_names[0] = "NVIDIA B200"
    assert resolve_kernel_config_gpu(0) == "H100"


def test_a_failed_name_lookup_is_not_cached(monkeypatch, device_names):
    def unavailable(device_index):
        raise RuntimeError("no CUDA device")

    monkeypatch.setattr(torch.cuda, "get_device_name", unavailable)
    with pytest.raises(RuntimeError, match="no CUDA device"):
        resolve_kernel_config_gpu(0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device_index: "NVIDIA H200")
    assert resolve_kernel_config_gpu(0) == "H200"


def test_a_bare_cuda_device_reads_the_current_device(monkeypatch, device_names):
    device_names += ["NVIDIA H100 80GB HBM3", "NVIDIA H200"]
    current = [0]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    bare = torch.device("cuda")
    assert get_forward_kernel_configs(*NEMOTRON_H_SHAPE, bare) is FORWARD_KERNEL_CONFIGS[NEMOTRON_H_SHAPE]["H100"]
    current[0] = 1
    assert get_forward_kernel_configs(*NEMOTRON_H_SHAPE, bare) is FORWARD_KERNEL_CONFIGS[NEMOTRON_H_SHAPE]["H200"]
    assert get_backward_kernel_configs(*NEMOTRON_H_SHAPE, bare) is BACKWARD_KERNEL_CONFIGS[NEMOTRON_H_SHAPE]["H200"]
    current[0] = 0
    assert get_backward_kernel_configs(*NEMOTRON_H_SHAPE, bare) is BACKWARD_KERNEL_CONFIGS[NEMOTRON_H_SHAPE]["H100"]


@pytest.mark.parametrize("get_configs", [get_forward_kernel_configs, get_backward_kernel_configs])
def test_a_device_that_is_not_cuda_is_refused(device_names, get_configs):
    with pytest.raises(ValueError, match="per CUDA device"):
        get_configs(*NEMOTRON_H_SHAPE, torch.device("cpu", 1))


def test_the_device_selects_the_entry(device_names):
    device_names += ["NVIDIA H200", "NVIDIA B200"]
    tuned, other = torch.device("cuda", 0), torch.device("cuda", 1)
    assert get_forward_kernel_configs(*NEMOTRON_H_SHAPE, tuned) is FORWARD_KERNEL_CONFIGS[NEMOTRON_H_SHAPE]["H200"]
    assert get_backward_kernel_configs(*NEMOTRON_H_SHAPE, tuned) is BACKWARD_KERNEL_CONFIGS[NEMOTRON_H_SHAPE]["H200"]
    assert get_forward_kernel_configs(*NEMOTRON_H_SHAPE, other) is FORWARD_KERNEL_CONFIGS[NEMOTRON_H_SHAPE]["default"]
    assert (
        get_backward_kernel_configs(*NEMOTRON_H_SHAPE, other) is BACKWARD_KERNEL_CONFIGS[NEMOTRON_H_SHAPE]["default"]
    )
    assert get_forward_kernel_configs(64, 32, 16, tuned) is FORWARD_KERNEL_CONFIGS["default"]["default"]
    assert get_backward_kernel_configs(64, 32, 16, tuned) is BACKWARD_KERNEL_CONFIGS["default"]["default"]


@pytest.mark.parametrize(
    ("block_m", "block_n", "refused"),
    [(64, 32, True), (128, 32, True), (128, 64, True), (64, 64, False), (32, 64, False), (64, 128, False)],
)
def test_a_dcb_ddA_tile_whose_columns_are_not_a_multiple_of_its_rows_is_refused(
    monkeypatch, device_names, block_m, block_n, refused
):
    device_names.append("NVIDIA H200")
    entry = {kernel: dict(config) for kernel, config in BACKWARD_KERNEL_CONFIGS[NEMOTRON_H_SHAPE]["H200"].items()}
    entry["bwd_dcb_ddA"].update(BLOCK_SIZE_M=block_m, BLOCK_SIZE_N=block_n)
    monkeypatch.setitem(BACKWARD_KERNEL_CONFIGS[NEMOTRON_H_SHAPE], "H200", entry)
    if refused:
        with pytest.raises(ValueError, match="not a multiple of BLOCK_SIZE_M"):
            get_backward_kernel_configs(*NEMOTRON_H_SHAPE, torch.device("cuda", 0))
    else:
        assert get_backward_kernel_configs(*NEMOTRON_H_SHAPE, torch.device("cuda", 0)) is entry


def test_both_tables_hold_the_same_shapes_and_gpus_with_a_default():
    forward = {shape: set(by_gpu) for shape, by_gpu in FORWARD_KERNEL_CONFIGS.items()}
    assert forward == {shape: set(by_gpu) for shape, by_gpu in BACKWARD_KERNEL_CONFIGS.items()}
    assert "default" in forward
    assert all("default" in gpus for gpus in forward.values())


@pytest.mark.parametrize(
    ("table", "kernels"), [(FORWARD_KERNEL_CONFIGS, _FORWARD_KERNELS), (BACKWARD_KERNEL_CONFIGS, _BACKWARD_KERNELS)]
)
def test_every_entry_configures_every_kernel(table, kernels):
    """Every entry names the same launch parameters per kernel as the default shape's default entry."""
    reference = table["default"]["default"]
    assert set(reference) == kernels
    for by_gpu in table.values():
        for configs in by_gpu.values():
            assert {kernel: set(config) for kernel, config in configs.items()} == {
                kernel: set(config) for kernel, config in reference.items()
            }
            assert all({"num_warps", "num_stages"} <= set(config) for config in configs.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
