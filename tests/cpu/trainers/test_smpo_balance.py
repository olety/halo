"""Small exhaustive oracle for the trimmed SMPO document scheduler."""

from itertools import product

import pytest

from halo.entrypoints.smpo_balance import rectangular_bins


@pytest.mark.parametrize("lengths", [[16, 16, 16, 16, 16, 16], [30, 3, 5, 8, 1, 5], [2, 4096, 10, 2048, 2048, 1024]])
def test_rectangular_makespan(lengths):
    def cost(group):
        width = max((lengths[i] for i in group), default=0)
        return len(group) * width * (4096 + width)

    bins = rectangular_bins(lengths, 3)
    assert len(bins) == 3 and all(bins)
    assert sorted(i for group in bins for i in group) == list(range(len(lengths)))
    optimum = min(
        max(cost([i for i, r in enumerate(assign) if r == rank]) for rank in range(3))
        for assign in product(range(3), repeat=len(lengths))
    )
    assert max(map(cost, bins)) == optimum


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
