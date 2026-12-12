"""CPU tests for ``competition/fa3_launch.py`` (pinned byte-for-byte to ``a8299705`` / ``ce6ebbe9``)."""

from __future__ import annotations

import hashlib

import pytest

from competition import fa3_launch
from scripts.benchmarks.reference import compare

EXPECTED_FA3_LAUNCH_SHA256 = "172cc2b836b468a83735174c27879f3f598b258dbd28f03917256a50c6f41247"
EXPECTED_PREVIEW_SHA256 = "1242960dba788b1c55849dc49e384101f89d4f2a1778bba9f6553b3f949cd5d2"


def test_fa3_launch_and_relaxed_repeats_match_pinned_sha256():
    fa3_path = fa3_launch.PREVIEW.parent / "fa3_launch.py"
    assert hashlib.sha256(fa3_path.read_bytes()).hexdigest() == EXPECTED_FA3_LAUNCH_SHA256
    assert hashlib.sha256(fa3_launch.PREVIEW.read_bytes()).hexdigest() == EXPECTED_PREVIEW_SHA256
    assert fa3_launch.PREVIEW_SHA256 == EXPECTED_PREVIEW_SHA256
    assert set(fa3_launch.FA3_ROWS) == {"gpt-oss-20b-smpo-ep8"}
    assert fa3_launch.FLAG == "--attn_implementation=flash_attention_3"


def test_fa3_launch_refuses_non_preview_and_non_smpo_rows():
    with pytest.raises(SystemExit, match="preview run"):
        fa3_launch.main(["measure", "gpt-oss-20b-smpo-ep8"])
    with pytest.raises(SystemExit, match="gpt-oss-20b-smpo-ep8"):
        fa3_launch.main(["preview", "run", "gpt-oss-20b-sft-ep8"])


def test_fa3_launch_wraps_compare_launch_overrides_for_both_sides(monkeypatch):
    captured_argv: list[str] = []
    stock_fn = compare.launch_overrides

    def _fake_run_path(path, run_name=None):
        captured_argv.append(path)
        wrapped = compare.launch_overrides
        row = {
            "id": "gpt-oss-20b-smpo-ep8",
            "model": {"id": "unsloth/gpt-oss-20b-BF16", "revision": "cc89b3e7fd423253264883a80a4fa5abc619649f"},
        }
        template = {"model_name_or_path": "unsloth/gpt-oss-20b-BF16", "attn_implementation": "flash_attention_4"}
        assert wrapped(row, template) == [
            "--model_revision=cc89b3e7fd423253264883a80a4fa5abc619649f",
            "--attn_implementation=flash_attention_3",
        ]
        with pytest.raises(SystemExit, match="flash_attention_4"):
            wrapped(row, {"model_name_or_path": "unsloth/gpt-oss-20b-BF16", "attn_implementation": "sdpa"})

    monkeypatch.setattr(fa3_launch.runpy, "run_path", _fake_run_path)
    try:
        fa3_launch.main(["preview", "run", "gpt-oss-20b-smpo-ep8", "--points", "4096x4"])
    finally:
        compare.launch_overrides = stock_fn
    assert captured_argv == [str(fa3_launch.PREVIEW)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
