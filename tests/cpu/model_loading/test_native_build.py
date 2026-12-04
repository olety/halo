#!/usr/bin/env python3
"""The shared build of native C libraries: one compile per library and process, its errors through the future, and
rows split into ranges of about equal bytes."""

import ctypes
import subprocess

import numpy as np
import pytest

from halo.model_loading import native_build
from halo.model_loading.native_build import row_ranges, start_c_library_compile

_SOURCE = "#include <stdint.h>\nint64_t twice(int64_t x) { return 2 * x; }\n"


def test_a_library_compiles_once_per_process_and_loads(tmp_path):
    source = tmp_path / "twice.c"
    source.write_text(_SOURCE)
    compiled = start_c_library_compile("twice", [source])
    assert start_c_library_compile("twice", [source]) is compiled
    library = compiled.result(timeout=120)
    library.twice.restype, library.twice.argtypes = ctypes.c_int64, [ctypes.c_int64]
    assert library.twice(21) == 42
    assert start_c_library_compile("twice", [source], ("-O1",)) is not compiled


def test_a_source_that_does_not_compile_raises_through_the_future(tmp_path):
    source = tmp_path / "broken.c"
    source.write_text("int broken( {\n")
    with pytest.raises(subprocess.CalledProcessError):
        start_c_library_compile("broken", [source]).result(timeout=120)


def test_a_host_without_a_compiler_raises_oserror_through_the_future(tmp_path, monkeypatch):
    monkeypatch.setattr(native_build.shutil, "which", lambda name: None)
    source = tmp_path / "no_compiler.c"
    source.write_text(_SOURCE)
    with pytest.raises(OSError, match="no C compiler"):
        start_c_library_compile("no-compiler", [source]).result(timeout=120)


@pytest.mark.parametrize("threads", [1, 3, 16])
def test_row_ranges_cover_every_row_in_ranges_of_about_equal_bytes(threads):
    sizes = np.random.default_rng(threads).integers(0, 5000, 10_000)
    bounds = row_ranges(sizes, threads)
    assert bounds[0] == 0 and bounds[-1] == len(sizes) and bounds == sorted(set(bounds))
    assert len(bounds) - 1 == threads * 4
    per_range = [int(sizes[a:b].sum()) for a, b in zip(bounds, bounds[1:], strict=False)]
    assert max(per_range) <= sizes.sum() / (threads * 4) + sizes.max()


def test_row_ranges_never_split_a_row_and_hold_no_empty_range():
    sizes = np.array([10, 10, 5000, 10, 10])
    assert row_ranges(sizes, threads=1, per_thread=1, max_bytes=1000) == [0, 2, 5]
    assert row_ranges(np.zeros(0, np.int64), threads=4) == [0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
