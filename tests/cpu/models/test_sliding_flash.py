"""A sliding layer whose rows fit its window attends causally with no mask, and a call no wider than flash takes flash
again after the wide-head patch turned it off (HALO_SLIDING_FLASH)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers.masking_utils import sdpa_mask, sliding_window_causal_mask_function
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import flex_sliding_sdpa_mask

WINDOW = 16


@pytest.fixture(autouse=True)
def smpo_attention(monkeypatch):
    monkeypatch.setenv("HALO_SMPO_FAST_PATH", "1")


def _masks(length, padding=None, **extra):
    kwargs = dict(
        batch_size=2,
        q_length=length,
        kv_length=length,
        mask_function=sliding_window_causal_mask_function(WINDOW),
        attention_mask=padding,
        local_size=WINDOW,
        allow_is_causal_skip=True,
        device="cpu",
        **extra,
    )
    return flex_sliding_sdpa_mask(**kwargs), sdpa_mask(**kwargs)


def test_a_row_the_window_covers_needs_no_mask():
    ours, stock = _masks(5)
    assert ours is None and stock is None, "a row shorter than the window: the stock rule drops it too"
    ours, stock = _masks(WINDOW)
    assert ours is None
    assert stock is not None and torch.equal(stock[0, 0], torch.ones(WINDOW, WINDOW, dtype=torch.bool).tril())


@pytest.mark.parametrize("length", [5, WINDOW, WINDOW + 7])
def test_any_mask_still_built_is_the_stock_one(length):
    padding = torch.ones(2, length, dtype=torch.long)
    padding[1, :2] = 0
    ours, stock = _masks(length, padding)
    assert ours is not None and torch.equal(ours, stock)
    if length > WINDOW:
        ours, stock = _masks(length)
        assert ours is not None and torch.equal(ours, stock), "a row longer than the window keeps its window"


def test_an_offset_or_the_switch_off_keeps_the_stock_rule(monkeypatch):
    ours, stock = _masks(WINDOW, q_offset=0, kv_offset=0)
    assert ours is None
    ours, stock = _masks(WINDOW, kv_offset=torch.tensor(0))
    assert ours is not None and torch.equal(ours, stock), "a tensor offset is not read"
    monkeypatch.setenv("HALO_SLIDING_FLASH", "0")
    ours, stock = _masks(WINDOW)
    assert ours is not None and torch.equal(ours, stock)


@pytest.fixture
def flash_off():
    """The flags the wide-head patch leaves (patch_sdpa_for_wide_heads), restored afterwards."""
    saved = (torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled())
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    yield
    torch.backends.cuda.enable_flash_sdp(saved[0])
    torch.backends.cuda.enable_mem_efficient_sdp(saved[1])


def _flash_seen(head_dim):
    seen = []

    def spy(module, query, key, value, attention_mask, **kwargs):
        seen.append(torch.backends.cuda.flash_sdp_enabled())
        return query.transpose(1, 2), None

    query = torch.randn(1, 4, 8, head_dim)
    key = value = torch.randn(1, 4, 8, head_dim)
    with patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping, {"sdpa": spy}):
        sdpa_flex_sliding.flex_sliding_attention(
            SimpleNamespace(is_causal=True), query, key, value, None, sliding_window=WINDOW
        )
    return seen[0]


def test_a_narrow_head_call_takes_flash_after_the_wide_head_patch(flash_off, monkeypatch):
    assert _flash_seen(256) is True
    assert torch.backends.cuda.flash_sdp_enabled() is False, "the process-wide flag is restored after the call"
    assert _flash_seen(512) is False
    monkeypatch.setenv("HALO_SLIDING_FLASH", "0")
    assert _flash_seen(256) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
