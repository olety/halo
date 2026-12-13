"""The blockwise causal attention a wide-head global layer runs past the matmul budget attends, and differentiates, as
grouped-query causal softmax attention does, over several query blocks."""

import pytest
import torch

from halo.models.attention import sdpa_flex_sliding


def _reference(query, key, value, scale):
    group = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(group, dim=1), value.repeat_interleave(group, dim=1)
    scores = query @ key.transpose(-1, -2) * scale
    seq = query.shape[-2]
    scores = scores.masked_fill(torch.ones(seq, seq, dtype=torch.bool).triu(1), float("-inf"))
    return scores.softmax(-1) @ value


@pytest.mark.parametrize(("batch", "heads", "kv_heads", "scale"), [(1, 8, 2, 1.0), (2, 4, 4, 0.125)])
def test_blockwise_matches_causal_attention_across_query_blocks(monkeypatch, batch, heads, kv_heads, scale):
    seq, dim = 37, 16
    # Blocks of four query rows: ten blocks, the last of one row.
    monkeypatch.setattr(sdpa_flex_sliding, "BLOCK_CAUSAL_SCORES", 4 * batch * heads * seq)
    monkeypatch.setattr(sdpa_flex_sliding, "BLOCK_CAUSAL_MIN_ROWS", 1)
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(batch, heads, seq, dim, generator=generator).requires_grad_()
    key = torch.randn(batch, kv_heads, seq, dim, generator=generator).requires_grad_()
    value = torch.randn(batch, kv_heads, seq, dim, generator=generator).requires_grad_()
    grad = torch.randn(batch, heads, seq, dim, generator=generator)

    out = sdpa_flex_sliding._BlockCausalAttention.apply(query, key, value, scale)
    mine = (out, *torch.autograd.grad(out, (query, key, value), grad))
    ref_out = _reference(query, key, value, scale)
    ref = (ref_out, *torch.autograd.grad(ref_out, (query, key, value), grad))

    for name, got, want in zip(("out", "dq", "dk", "dv"), mine, ref, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5, msg=name)


def test_a_block_holds_its_score_budget_and_at_least_its_floor_of_rows():
    """2^23 scores: 512 rows at 16 heads x 1,024 keys, 64 at 8,192; never fewer than 64 rows, never more than the row."""

    def rows(batch, seq):
        return min(
            seq,
            max(sdpa_flex_sliding.BLOCK_CAUSAL_MIN_ROWS, sdpa_flex_sliding.BLOCK_CAUSAL_SCORES // (batch * 16 * seq)),
        )

    assert (rows(1, 1024), rows(1, 8192), rows(1, 32768), rows(8, 32)) == (512, 64, 64, 32)


def test_the_switch_reads_halo_block_causal_attention(monkeypatch):
    monkeypatch.delenv("HALO_BLOCK_CAUSAL_ATTENTION", raising=False)
    assert not sdpa_flex_sliding.block_causal_enabled()
    monkeypatch.setenv("HALO_SMPO_FAST_PATH", "1")
    assert sdpa_flex_sliding.block_causal_enabled() is True
    monkeypatch.setenv("HALO_BLOCK_CAUSAL_ATTENTION", "0")
    assert sdpa_flex_sliding.block_causal_enabled() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
