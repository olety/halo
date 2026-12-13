"""FlashAttention backend selection and shared-memory limits for sliding heads."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.models.attention import flash_sliding
from halo.models.attention.flash_sliding import resolve_flash_sliding_kernels, supports_flash_sliding_shape


@pytest.fixture(autouse=True)
def _clear_backend_cache():
    flash_sliding._backend_cache.clear()
    yield
    flash_sliding._backend_cache.clear()


def _mock_gpu(cap: tuple[int, int], smem_bytes: int, kernels=None):
    props = SimpleNamespace(shared_memory_per_block_optin=smem_bytes)
    patches = [
        patch.object(torch.cuda, "is_available", lambda: True),
        patch.object(torch.cuda, "get_device_capability", lambda _dev=None: cap),
        patch.object(torch.cuda, "get_device_properties", lambda _dev=None: props),
    ]
    if kernels is not None:
        patches.append(patch.object(flash_sliding, "resolve_flash_sliding_kernels", lambda _dev: kernels))
    return patches


def test_resolve_kernels_architecture_and_fallback():
    stub_dense, stub_varlen = object(), object()

    def fake_flash_kernel(impl: str, *, varlen: bool):
        if impl == "flash_attention_3":
            return stub_varlen if varlen else stub_dense
        raise ImportError(impl)

    with (
        patch.object(torch.cuda, "is_available", lambda: True),
        patch.object(flash_sliding, "flash_kernel", fake_flash_kernel),
    ):
        with patch.object(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0)):
            assert resolve_flash_sliding_kernels(torch.device("cuda:0")) == (
                "flash_attention_3",
                stub_dense,
                stub_varlen,
            )
        with patch.object(torch.cuda, "get_device_capability", lambda _dev=None: (10, 0)):
            assert resolve_flash_sliding_kernels(torch.device("cuda:0")) is None
        with patch.object(torch.cuda, "get_device_capability", lambda _dev=None: (7, 5)):
            assert resolve_flash_sliding_kernels(torch.device("cuda:0")) is None
        assert resolve_flash_sliding_kernels(torch.device("cpu")) is None

    # Falls back to FA2 when FA3 is absent on SM80-90.
    flash_sliding._backend_cache.clear()
    fa2_dense, fa2_varlen = object(), object()

    def only_fa2(impl: str, *, varlen: bool):
        if impl == "flash_attention_2":
            return fa2_varlen if varlen else fa2_dense
        raise ImportError(impl)

    with (
        patch.object(torch.cuda, "is_available", lambda: True),
        patch.object(torch.cuda, "get_device_capability", lambda _dev=None: (8, 0)),
        patch.object(flash_sliding, "flash_kernel", only_fa2),
    ):
        assert resolve_flash_sliding_kernels(torch.device("cuda:0")) == ("flash_attention_2", fa2_dense, fa2_varlen)


def test_shape_support_smem_gate_for_wide_local_heads():
    kernels = ("flash_attention_3", object(), object())
    dev = torch.device("cuda:0")
    # Hopper SM90 (232 KiB SMEM): admits hd=256 both inside and beyond the window.
    p1, p2, p3, p4 = _mock_gpu((9, 0), 232_448, kernels)
    with p1, p2, p3, p4:
        assert supports_flash_sliding_shape(dev, head_dim=256, v_head_dim=256, seq_len=1024, window=1024)
        assert supports_flash_sliding_shape(dev, head_dim=256, v_head_dim=256, seq_len=4096, window=1024)
        assert not supports_flash_sliding_shape(dev, head_dim=512, v_head_dim=512, seq_len=1024, window=1024)
        assert not supports_flash_sliding_shape(dev, head_dim=128, v_head_dim=64, seq_len=1024, window=1024)
        assert not supports_flash_sliding_shape(dev, head_dim=130, v_head_dim=130, seq_len=1024, window=1024)
        assert not supports_flash_sliding_shape(dev, head_dim=128, v_head_dim=128, seq_len=1, window=1024)
        assert not supports_flash_sliding_shape(dev, head_dim=128, v_head_dim=128, seq_len=16, window=1)

    # Ada SM89 (101 KiB SMEM): admits hd=256 causal (S<=W) and hd=128 windowed, declines hd=256 windowed (S>W).
    p1, p2, p3, p4 = _mock_gpu((8, 9), 101_376, kernels)
    with p1, p2, p3, p4:
        assert supports_flash_sliding_shape(dev, head_dim=256, v_head_dim=256, seq_len=1024, window=1024)
        assert not supports_flash_sliding_shape(dev, head_dim=256, v_head_dim=256, seq_len=2048, window=1024)
        assert supports_flash_sliding_shape(dev, head_dim=128, v_head_dim=128, seq_len=8192, window=1024)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
