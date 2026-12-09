#!/usr/bin/env python3
"""The shared build of native C libraries: one compile per library and process, its errors through the future, a
string column's rows read in place from its chunks, rows split into ranges of about equal bytes, and id buffers on huge
pages where the platform allows, plain memory where it does not."""

import concurrent.futures
import ctypes
import mmap
import shutil
import subprocess
import types
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from halo import env
from halo.model_loading import native_build
from halo.model_loading.native_build import column_rows, id_buffer, row_ranges, row_texts, start_c_library_compile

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


def test_a_compiler_failing_with_undecodable_output_still_answers_through_the_future(tmp_path, monkeypatch):
    compiler = tmp_path / "cc"
    compiler.write_text("#!/bin/sh\nprintf '\\377\\376 broken' >&2\nexit 1\n")
    compiler.chmod(0o755)
    monkeypatch.setattr(native_build.shutil, "which", lambda name: str(compiler))
    source = tmp_path / "undecodable.c"
    source.write_text("int one(void) { return 1; }\n")
    with pytest.raises(subprocess.CalledProcessError) as raised:
        start_c_library_compile("undecodable", [source]).result(timeout=60)
    assert "\ufffd" in raised.value.stderr


_UNITS_SOURCE = """#include <stdint.h>
#if UNIT == 1
int64_t unit_one(void);
int64_t sum(void) { return unit_one() + 2; }
#else
__attribute__((visibility("hidden"))) int64_t unit_one(void) { return 1; }
#endif
"""


def test_units_compile_at_once_and_link_into_one_library(tmp_path):
    source = tmp_path / "units.c"
    source.write_text(_UNITS_SOURCE)
    compiled = start_c_library_compile("units", [source], ("-O1",), [("-DUNIT=1",), ("-DUNIT=2",)])
    assert start_c_library_compile("units", [source], ("-O1",)) is not compiled
    library = compiled.result(timeout=120)
    library.sum.restype = ctypes.c_int64
    assert library.sum() == 3
    assert not hasattr(library, "unit_one")


def test_a_unit_that_does_not_compile_raises_through_the_future(tmp_path):
    source = tmp_path / "broken_unit.c"
    source.write_text("#if UNIT == 2\nint broken( {\n#else\nint fine(void) { return 1; }\n#endif\n")
    with pytest.raises(subprocess.CalledProcessError):
        start_c_library_compile("broken-unit", [source], ("-O1",), [("-DUNIT=1",), ("-DUNIT=2",)]).result(timeout=120)


def test_a_forked_child_starts_again_a_compile_its_parent_left_running(monkeypatch):
    running, done = concurrent.futures.Future(), concurrent.futures.Future()
    done.set_result("library")
    monkeypatch.setattr(native_build, "_compiles", {("running", (), ()): running, ("done", (), ()): done})
    native_build._forget_unfinished_compiles()
    assert native_build._compiles == {("done", (), ()): done}


# __builtin_cpu_supports reads __cpu_model, which only libgcc's archive defines.
_CPU_SOURCE = 'int has_avx2(void) { return __builtin_cpu_supports("avx2") != 0; }\n'


def _links(monkeypatch) -> list[str]:
    """The links the compile runs, each as its program's name (the compiles go through Popen, not run)."""
    links, run = [], subprocess.run

    def recorded(command, *args, **kwargs):
        if "-shared" in command:
            links.append(Path(command[0]).name)
        return run(command, *args, **kwargs)

    monkeypatch.setattr(native_build.subprocess, "run", recorded)
    return links


def test_a_library_links_with_ld_and_libgccs_archive_and_binds_every_symbol(tmp_path, monkeypatch):
    source = tmp_path / "cpu.c"
    source.write_text(_CPU_SOURCE)
    links = _links(monkeypatch)
    assert start_c_library_compile("linked-by-ld", [source], ("-O1",)).result(timeout=120).has_avx2() in (0, 1)
    assert links == ["ld"]


def test_a_library_ld_cannot_link_or_load_is_linked_by_the_driver(tmp_path, monkeypatch):
    source = tmp_path / "cpu.c"
    source.write_text(_CPU_SOURCE)
    links, which = _links(monkeypatch), shutil.which
    monkeypatch.setattr(native_build.shutil, "which", lambda name: None if name == "ld" else which(name))
    assert start_c_library_compile("no-ld", [source], ("-O1",)).result(timeout=120).has_avx2() in (0, 1)
    assert len(links) == 1 and links[0] != "ld"
    monkeypatch.undo()
    links, load, refused = _links(monkeypatch), ctypes.CDLL, []

    def refuse_first(path, *args, **kwargs):
        if not refused:
            refused.append(path)
            raise OSError(f"{path}: undefined symbol: __only_in_libgcc_s")
        return load(path, *args, **kwargs)

    monkeypatch.setattr(native_build.ctypes, "CDLL", refuse_first)
    assert start_c_library_compile("unloadable", [source], ("-O1",)).result(timeout=120).has_avx2() in (0, 1)
    assert len(links) == 2 and links[0] == "ld" != links[1] and refused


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


def test_row_ranges_stay_small_for_far_more_threads_than_rows():
    assert row_ranges(np.array([7], np.int64), 10**6) == [0, 1]
    assert row_ranges(np.array([3, 4], np.int64), 10**9)[-1] == 2


def test_row_ranges_never_split_a_row_and_hold_no_empty_range():
    sizes = np.array([10, 10, 5000, 10, 10])
    assert row_ranges(sizes, threads=1, per_thread=1, max_bytes=1000) == [0, 2, 5]
    assert row_ranges(np.zeros(0, np.int64), threads=4) == [0]


@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
def test_a_columns_rows_point_into_its_own_chunks_not_a_joined_copy(kind):
    values = [None if n % 7 == 0 else "" if n % 5 == 0 else f"text {n} é 中" * (n % 4) for n in range(300)]
    whole = pa.array(values, kind)
    column = pa.chunked_array([whole.slice(0, 120), whole.slice(120, 0), whole.slice(120, 1), whole.slice(121)], kind)
    rows, _chunks = column_rows(column)
    kept = [value for value in values if value]
    assert rows.dtype == np.int64 and rows.shape == (len(kept), 2)
    assert row_texts(rows) == kept
    start, size = whole.buffers()[2].address, whole.buffers()[2].size
    assert ((rows[:, 0] >= start) & (rows[:, 0] + rows[:, 1] <= start + size)).all(), (
        "every row reads the input's bytes"
    )
    assert column_rows(pa.array([None, ""], kind))[0].shape == (0, 2)
    offsets = np.array([0, 2, 3], np.int32 if kind == pa.string() else np.int64)
    invalid = pa.Array.from_buffers(kind, 2, [None, pa.py_buffer(offsets), pa.py_buffer(b"ok\xff")])
    with pytest.raises(UnicodeDecodeError):
        row_texts(column_rows(invalid)[0])


class _RefusedAdvice(mmap.mmap):
    def madvise(self, *args):
        raise OSError(22, "Invalid argument")


def _platform(**overrides) -> types.SimpleNamespace:
    names = ("mmap", "MAP_PRIVATE", "MAP_ANONYMOUS", "MADV_HUGEPAGE")
    return types.SimpleNamespace(**{name: getattr(mmap, name) for name in names if hasattr(mmap, name)} | overrides)


def test_an_id_buffer_from_2_mib_starts_on_a_huge_page_and_holds_what_is_written(monkeypatch):
    monkeypatch.setenv(env.ENCODER_HUGE_PAGES, "1")
    count = (2 << 20) // 4
    buffer = id_buffer(count)
    assert buffer.dtype == np.int32 and buffer.shape == (count,) and buffer.flags.writeable
    if hasattr(mmap, "MADV_HUGEPAGE"):
        assert buffer.ctypes.data % (2 << 20) == 0 and not buffer.flags.owndata
    buffer[:] = np.arange(count, dtype=np.int32)
    assert int(buffer[-1]) == count - 1 and int(buffer.sum(dtype=np.int64)) == count * (count - 1) // 2
    assert id_buffer(count - 1).flags.owndata, "under 2 MiB, numpy's"


def test_an_id_buffer_takes_plain_memory_unless_asked_for_huge_pages_or_where_the_advice_is_refused_or_missing(
    monkeypatch,
):
    count = 3 << 20
    monkeypatch.delenv(env.ENCODER_HUGE_PAGES, raising=False)
    monkeypatch.delenv(env.PARQUET_DIRECT_DECODE, raising=False)
    assert id_buffer(count).flags.owndata, "off unless set true"
    monkeypatch.setenv(env.PARQUET_DIRECT_DECODE, "1")
    pooled = id_buffer(count)
    assert pooled.dtype == np.int32 and pooled.shape == (count,) and pooled.flags.writeable
    owner = pooled.base.obj if isinstance(pooled.base, memoryview) else pooled.base
    assert isinstance(owner, pa.Buffer), "from 2 MiB up under PARQUET_DIRECT_DECODE=1, Arrow's buffer pool"
    pooled[0], pooled[-1] = 11, 29
    assert int(pooled[0]) == 11 and int(pooled[-1]) == 29
    monkeypatch.setenv(env.PARQUET_DIRECT_DECODE, "0")
    assert id_buffer(count).flags.owndata, "numpy's when PARQUET_DIRECT_DECODE is off"
    monkeypatch.delenv(env.PARQUET_DIRECT_DECODE, raising=False)
    monkeypatch.setenv(env.ENCODER_HUGE_PAGES, "1")
    monkeypatch.setattr(native_build, "mmap", _platform(mmap=_RefusedAdvice, MADV_HUGEPAGE=14))
    refused = id_buffer(count)
    assert refused.shape == (count,) and not refused.flags.owndata
    refused[-1] = 7
    assert int(refused[-1]) == 7
    monkeypatch.setattr(native_build, "mmap", types.SimpleNamespace())
    assert id_buffer(count).flags.owndata
    monkeypatch.undo()
    monkeypatch.setenv(env.ENCODER_HUGE_PAGES, "0")
    monkeypatch.delenv(env.PARQUET_DIRECT_DECODE, raising=False)
    assert id_buffer(count).flags.owndata


def _refused_mapping(*_args, **_kwargs):
    raise OSError(12, "Cannot allocate memory")


def test_an_id_buffer_takes_plain_memory_where_the_mapping_is_refused(monkeypatch):
    monkeypatch.setenv(env.ENCODER_HUGE_PAGES, "1")
    monkeypatch.setattr(native_build, "mmap", _platform(mmap=_refused_mapping))
    buffer = id_buffer(3 << 20)
    assert buffer.flags.owndata and buffer.shape == (3 << 20,)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
