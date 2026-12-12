"""Packed work assignment preserves every document and optionally every pair."""

import pytest

from halo.entrypoints.smpo_balance import packed_bins, prompt_bins


@pytest.mark.parametrize("pairs", [False, True])
def test_packed_assignment(pairs):
    lengths = [200, 150, 180, 120, 50, 32, 40, 30]
    bins = packed_bins(lengths, [20] * 8, 2, pairs=pairs)
    assert sorted(d for group in bins for d in group) == list(range(8))
    assert all(len(group) == 4 and group == sorted(group) for group in bins)
    assert max(sum(lengths[d] for d in group) for group in bins) < sum(lengths[:4])
    assert all((d ^ 2) in group for group in bins for d in group) == pairs


def test_prompt_assignment_shares_prefix():
    # The second pair is larger only if its long prefix is counted twice.
    lengths = [(20, 140, 120), (180, 20, 30), (25, 10, 10), (80, 15, 15)]
    assert prompt_bins(lengths, 2) == [[0, 2], [1, 3]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
