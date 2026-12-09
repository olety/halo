"""``pack_split`` on the bake's pack pool: the rows, features and format coordinated_pack gives, in its order, for
every packer and for sizes under, at and over one batch and over the group count, with the workers forked at the
start or at the first request. In a fresh interpreter (the default) the block forks the server once at its top beside
the main thread alone, and beside a helper thread the bake's first pack forks it; with the late switch off the block
forks the whole pool once at its top beside the main thread alone, where a live helper thread means no fork and no
pool; the switch decides whether a pool starts, another whether the server forks its workers as it starts or at the first
request, and another whether the bake's last pack stops the server at once; a failure in the pool, or a dead server,
packs with coordinated_pack and leaves no group file. The
bake's tokenized rows, held in memory and written into the pool's memory file at the pack, or encoded straight into it
where a fresh page of one fills fast, reach the workers without a cache file and pack as coordinated_pack packs them;
the pool holds that file unless its switch reads false and the platform gives one."""

import json
import logging
import mmap
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
import types

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset

from halo import env
from halo.data.pipeline import bake_pack_pool
from halo.data.pipeline.bake_pack_pool import _BakePackPool, pack_split
from halo.data.pipeline.bake_pack_pool import bake_pack_pool as pack_pool_scope
from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.preprocessed import preparation
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources.loading import load_dataset_from_source, load_parquet_in_memory
from tests.common.models import QWEN3_0_6B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

_SEQ_LENGTH = 64


def _documents(path, count: int, seed: int = 0, shards: int = 1) -> Dataset:
    rng = np.random.default_rng(seed)
    lengths = np.where(rng.random(count) < 0.1, rng.integers(64, 200, count), rng.integers(0, 40, count))
    ids = [rng.integers(1, 1000, n).tolist() for n in lengths]
    rows = Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]})
    rows.save_to_disk(str(path), num_shards=shards)
    return Dataset.load_from_disk(str(path))


@pytest.fixture(params=[False, True], ids=["workers at the start", "workers at the first request"])
def pool(monkeypatch, request):
    """A pool started directly, with its memory file: pytest's own threads would keep the scope from starting one in
    this process."""
    monkeypatch.setenv("HALO_PACK_POOL_MEMORY_FILE", "1")
    started = _BakePackPool(2, workers_at_first_request=request.param)
    bake_pack_pool._pool = started
    yield started
    bake_pack_pool._close_pool()


def _packed(dataset: Dataset):
    return dataset.with_format("arrow")[:], dataset.features, dataset.format, dataset.column_names


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("count", [1, 999, 1_000, 1_001, 2_503, 9_100])
def test_the_pool_packs_the_rows_coordinated_pack_packs_in_its_order(pool, tmp_path, monkeypatch, strategy, count):
    documents = _documents(tmp_path / "documents", count, seed=count)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-pool"))
    pooled = pack_split(documents, _SEQ_LENGTH, strategy, "train", 2)
    assert all("-pool-" in entry["filename"] for entry in pooled.cache_files), "the pool did not pack"
    assert len(pooled.cache_files) <= pool.workers, "more group files than workers"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    mapped = coordinated_pack(documents, _SEQ_LENGTH, strategy, "train", 2)
    assert _packed(pooled) == _packed(mapped)


def test_a_pool_pack_logs_its_groups_start_read_pack_and_write(pool, tmp_path, monkeypatch, caplog):
    documents = _documents(tmp_path / "documents", 2_503, seed=3)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-pool"))
    with caplog.at_level(logging.INFO, logger=bake_pack_pool.__name__):
        pooled = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2)
    assert all("-pool-" in entry["filename"] for entry in pooled.cache_files), "the pool did not pack"
    lines = [record.getMessage() for record in caplog.records if "groups took" in record.getMessage()]
    assert len(lines) == 1, lines
    assert re.fullmatch(
        r"The pack pool's 2 groups took \d+ ms; per group \(median/slowest\) start \+-?\d+/-?\d+ ms, "
        r"read \d+/\d+ ms, pack \d+/\d+ ms, write \d+/\d+ ms; "
        r"over all groups CPU / minor faults / context switches: "
        r"read \d+ ms / \d+ / \d+, pack \d+ ms / \d+ / \d+, write \d+ ms / \d+ / \d+\.",
        lines[0],
    ), lines[0]


@pytest.mark.parametrize("switch", [None, "0"], ids=["unset", "off"])
def test_the_last_pack_stops_the_server_at_once_unless_its_switch_is_off(pool, tmp_path, monkeypatch, switch):
    """After the bake's last pack the server stops by itself, before the pool's close; with the switch off it serves
    until the close. The rows are the pool's either way."""
    if switch is None:
        monkeypatch.delenv("HALO_PACK_POOL_STOP_EARLY", raising=False)
    else:
        monkeypatch.setenv("HALO_PACK_POOL_STOP_EARLY", switch)
    documents = _documents(tmp_path / "documents", 2_503, seed=11)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-pool"))
    pooled = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2, last_pack=True)
    assert all("-pool-" in entry["filename"] for entry in pooled.cache_files), "the pool did not pack"
    pool._server.join(timeout=60 if switch is None else 1)
    assert pool._server.is_alive() == (switch == "0")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    assert _packed(pooled) == _packed(coordinated_pack(documents, _SEQ_LENGTH, "bfd", "train", 2))


@pytest.mark.parametrize("held", ["three files", "an indices mapping"])
def test_the_pool_packs_a_split_in_several_files_or_behind_an_indices_mapping_as_the_map_does(
    pool, tmp_path, monkeypatch, held
):
    """Three files: each worker reads only the files its group touches, across their boundaries. An indices mapping:
    the workers unpickle the split whole. The rows, features and format equal coordinated_pack's either way."""
    documents = _documents(tmp_path / "documents", 9_100, seed=7, shards=3)
    if held == "an indices mapping":
        documents = documents.select(range(len(documents) - 1, -1, -1))
    assert (bake_pack_pool._cache_file_rows(documents) is None) == (held == "an indices mapping")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-pool"))
    pooled = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2)
    assert all("-pool-" in entry["filename"] for entry in pooled.cache_files), "the pool did not pack"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    assert _packed(pooled) == _packed(coordinated_pack(documents, _SEQ_LENGTH, "bfd", "train", 2))


def test_only_a_split_its_files_hold_whole_is_read_from_its_files(tmp_path):
    """The files in row order with their row counts, for a split read from them whole or cut to some columns; none for
    rows held in memory, an indices mapping or a file read in part."""
    documents = _documents(tmp_path / "documents", 3_000, shards=3)
    files = bake_pack_pool._cache_file_rows(documents.remove_columns("attention_mask"))
    assert [count for _, count in files] == [1_000, 1_000, 1_000]
    assert [path for path, _ in files] == [entry["filename"] for entry in documents.cache_files]
    assert bake_pack_pool._cache_file_rows(Dataset.from_dict({"input_ids": [[1, 2]]})) is None
    assert bake_pack_pool._cache_file_rows(documents.select([2, 1, 0])) is None
    assert bake_pack_pool._cache_file_rows(documents.select(range(10))) is None


_FRESH_PROCESS = textwrap.dedent(
    """
    import json, os, sys, threading
    folder, helper = sys.argv[1], sys.argv[2] == "helper"
    forks = []
    os.register_at_fork(before=lambda: forks.append(sorted(t.name for t in threading.enumerate())))
    from datasets import Dataset
    from halo.data.pipeline.bake_pack_pool import bake_pack_pool, pack_split
    from halo.data.pipeline.coordinated_map import coordinated_pack
    from halo.model_loading.persistent_threads import run_on_persistent_thread
    if helper:
        run_on_persistent_thread("a-helper", lambda: None).result(timeout=10)  # a persistent thread stays alive
    alive = sorted(t.name for t in threading.enumerate())
    os.environ["HF_DATASETS_CACHE"] = folder + "/cache-pool"
    before = len(forks)
    with bake_pack_pool(2):  # where the bake opens it: before the input loads
        scope_forks = forks[before:]
        ids = [[1 + (i * 7 + j) % 900 for j in range(i % 37)] for i in range(2_500)]
        Dataset.from_dict({"input_ids": ids}).save_to_disk(folder + "/documents")
        documents = Dataset.load_from_disk(folder + "/documents")
        pooled = pack_split(documents, 64, "bfd", "train", 2)
        pooled_rows = pooled.with_format("arrow")[:]
        used_pool = all("-pool-" in entry["filename"] for entry in pooled.cache_files)
    block_forks = forks[before:]
    os.environ["HF_DATASETS_CACHE"] = folder + "/cache-map"
    mapped = coordinated_pack(documents, 64, "bfd", "train", 2).with_format("arrow")[:]
    print(json.dumps({"alive": alive, "scope_forks": scope_forks, "block_forks": block_forks, "pooled": used_pool,
                      "equal": pooled_rows == mapped}))
    """
)


@pytest.mark.parametrize("helper", [False, True], ids=["main thread alone", "a helper thread alive"])
def test_in_a_fresh_process_the_pool_forks_only_beside_the_main_thread(tmp_path, helper):
    """With HALO_PACK_POOL_LATE_FORK off, the bake's process forks the server once at the top of the block, with
    MainThread alone alive (the server forks its own workers); with a helper thread alive it forks nothing and the
    split packs in datasets' map. Rows equal either way."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    env.pop("HALO_PACK_POOL", None)
    env["HALO_PACK_POOL_LATE_FORK"] = "0"
    done = subprocess.run(
        [sys.executable, "-c", _FRESH_PROCESS, str(tmp_path), "helper" if helper else "alone"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads(done.stdout.strip().splitlines()[-1])
    if helper:
        assert report["scope_forks"] == [] and not report["pooled"], report
    else:
        assert report["alive"] == ["MainThread"], report
        assert report["scope_forks"] == [["MainThread"]], (
            f"the pool forked other than once beside MainThread: {report}"
        )
        assert report["pooled"], report
    assert report["equal"], report


@pytest.mark.parametrize("helper", [False, True], ids=["main thread alone", "a helper thread alive"])
def test_in_a_fresh_process_the_server_forks_at_the_top_beside_the_main_thread_alone(tmp_path, helper):
    """With HALO_PACK_POOL_LATE_FORK on (unset: the default) and MainThread alone, the block forks the server once at
    its top and the server forks its workers at the first pack, outside this process; with a helper thread alive the
    block forks nothing at its top and the pack forks the server once. The rows are coordinated_pack's either way."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    env.pop("HALO_PACK_POOL", None)
    env.pop("HALO_PACK_POOL_LATE_FORK", None)
    done = subprocess.run(
        [sys.executable, "-c", _FRESH_PROCESS, str(tmp_path), "helper" if helper else "alone"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads(done.stdout.strip().splitlines()[-1])
    if helper:
        assert report["scope_forks"] == [], f"the pool forked at the top of the block beside a thread: {report}"
        assert len(report["block_forks"]) == 1 and set(report["alive"]) <= set(report["block_forks"][0]), report
    else:
        assert report["alive"] == ["MainThread"], report
        assert report["scope_forks"] == report["block_forks"] == [["MainThread"]], (
            f"the server forked other than once, at the top, beside MainThread: {report}"
        )
    assert report["pooled"] and report["equal"], report


@pytest.mark.parametrize("threads", [1, 2], ids=["main thread alone", "a helper thread alive"])
@pytest.mark.parametrize(
    ("switch", "late"), [(None, True), ("0", False), ("false", False), ("1", True), ("yes!", True)]
)
def test_the_late_switch_moves_the_workers_or_the_whole_pool_from_the_top_of_the_block_to_the_pack(
    monkeypatch, switch, late, threads
):
    """Late, beside the main thread alone the block starts the server with its memory file and its workers at its
    start, beside a helper thread the pack starts the whole pool without one. Not late, the block starts the whole pool
    with its memory file beside the main thread alone and none beside a helper thread."""
    started = []
    monkeypatch.setenv("HALO_PACK_POOL", "1")
    if switch is None:
        monkeypatch.delenv("HALO_PACK_POOL_LATE_FORK", raising=False)
    else:
        monkeypatch.setenv("HALO_PACK_POOL_LATE_FORK", switch)
    monkeypatch.setattr(bake_pack_pool.threading, "enumerate", lambda: [threading.main_thread()] * threads)
    monkeypatch.setattr(bake_pack_pool.threading, "active_count", lambda: threads)

    class StubPool:
        def __init__(self, workers, memory_file=True, workers_at_first_request=False):
            started.append((workers, memory_file, workers_at_first_request))

        def pack(self, *args):
            raise RuntimeError("a stub pool packs nothing")

        def close(self):
            pass

    monkeypatch.setattr(bake_pack_pool, "_BakePackPool", StubPool)
    monkeypatch.setattr(bake_pack_pool, "coordinated_pack", lambda *args: "packed in the map")
    with pack_pool_scope(4):
        at_the_top = list(started)
        assert bake_pack_pool._late_workers == (4 if late and threads > 1 else 0)
        packed = pack_split(Dataset.from_dict({"input_ids": [[1, 2, 3]]}), 64, "bfd", "train", 4)
    assert packed == "packed in the map"
    expected = {
        (True, 1): ([(4, True, False)], [(4, True, False)]),
        (True, 2): ([], [(4, False, False)]),
        (False, 1): ([(4, True, False)], [(4, True, False)]),
        (False, 2): ([], []),
    }[(late, threads)]
    assert (at_the_top, started) == expected
    assert bake_pack_pool._pool is None and bake_pack_pool._late_workers == 0


@pytest.mark.parametrize(("switch", "at_first_request"), [(None, False), ("1", False), ("0", True)])
def test_the_early_workers_switch_decides_when_the_late_server_forks_its_workers(
    monkeypatch, switch, at_first_request
):
    started = []
    monkeypatch.setenv("HALO_PACK_POOL", "1")
    monkeypatch.delenv("HALO_PACK_POOL_LATE_FORK", raising=False)
    if switch is None:
        monkeypatch.delenv("HALO_PACK_POOL_EARLY_WORKERS", raising=False)
    else:
        monkeypatch.setenv("HALO_PACK_POOL_EARLY_WORKERS", switch)
    monkeypatch.setattr(bake_pack_pool.threading, "active_count", lambda: 1)
    monkeypatch.setattr(
        bake_pack_pool,
        "_BakePackPool",
        lambda workers, memory_file=True, workers_at_first_request=False: started.append(workers_at_first_request)
        or types.SimpleNamespace(close=dict),
    )
    with pack_pool_scope(4):
        pass
    assert started == [at_first_request]


def _pool_workers(server: int) -> list[int]:
    """The processes the server forked: its children that run its command line (a helper process execs another)."""
    with open(f"/proc/{server}/cmdline", "rb") as handle:
        command = handle.read()
    workers = []
    for entry in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{entry}/stat") as stat, open(f"/proc/{entry}/cmdline", "rb") as cmdline:
                parent = int(stat.read().rsplit(")", 1)[1].split()[1])
                if parent == server and cmdline.read() == command:
                    workers.append(int(entry))
        except (OSError, IndexError, ValueError):
            continue
    return workers


@pytest.mark.parametrize("at_first_request", [False, True], ids=["as it starts", "at the first request"])
def test_the_server_forks_its_workers_as_it_starts_or_at_the_first_request(at_first_request):
    """As it starts, the workers are up before any request; at the first request, none is."""
    started = _BakePackPool(2, memory_file=False, workers_at_first_request=at_first_request)
    try:
        deadline = time.monotonic() + (1 if at_first_request else 60)
        while len(_pool_workers(started._server.pid)) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(_pool_workers(started._server.pid)) == (0 if at_first_request else 2)
    finally:
        started.close()


@pytest.mark.parametrize("switch", ["0", "1"])
def test_the_switch_decides_whether_the_pool_starts(monkeypatch, switch):
    started = []
    monkeypatch.setenv("HALO_PACK_POOL", switch)
    monkeypatch.setenv("HALO_PACK_POOL_LATE_FORK", "0")
    monkeypatch.setattr(bake_pack_pool.threading, "enumerate", lambda: [threading.main_thread()])
    monkeypatch.setattr(
        bake_pack_pool, "_BakePackPool", lambda workers: started.append(workers) or types.SimpleNamespace(close=dict)
    )
    with pack_pool_scope(4):
        pass
    assert started == ([4] if switch == "1" else [])
    assert bake_pack_pool._pool is None


@pytest.mark.parametrize("failure", ["raises", "server killed"])
def test_a_failure_in_the_pool_packs_with_coordinated_pack(pool, tmp_path, monkeypatch, failure):
    documents = _documents(tmp_path / "documents", 2_100)
    if failure == "raises":
        monkeypatch.setattr(_BakePackPool, "pack", lambda *args: (_ for _ in ()).throw(RuntimeError("lost")))
    else:
        pool._server.kill()
        pool._server.join()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-fallback"))
    packed = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2)
    assert bake_pack_pool._pool is None, "a failed pool stays up"
    assert not any("-pool-" in entry["filename"] for entry in packed.cache_files)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    assert _packed(packed) == _packed(coordinated_pack(documents, _SEQ_LENGTH, "bfd", "train", 2))
    assert not [name for name in os.listdir(tmp_path / "cache-fallback") if "-pool-" in name]


def _exit_at_once(_task):
    os._exit(1)


def test_a_worker_that_dies_fails_the_request_and_the_split_packs_in_the_map(tmp_path, monkeypatch):
    """A worker killed mid-request (as by the kernel's out-of-memory killer) breaks the request at once: no wait for a
    result that never comes, no group file left, and the split packs with coordinated_pack."""
    monkeypatch.setattr(bake_pack_pool, "_pack_group", _exit_at_once)  # the server and its workers fork after this
    bake_pack_pool._pool = _BakePackPool(2)
    try:
        documents = _documents(tmp_path / "documents", 2_100)
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-fallback"))
        packed = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2)
    finally:
        bake_pack_pool._close_pool()
    assert not any("-pool-" in entry["filename"] for entry in packed.cache_files)
    assert not [name for name in os.listdir(tmp_path / "cache-fallback") if "-pool-" in name]


def _list_column(rows_file, rows: list[list[int]], ranges: int) -> pa.ChunkedArray:
    """``rows`` as int32 lists, a chunk per range of rows, each range's ids and offsets in buffers ``rows_file`` makes,
    as the C encoder leaves them."""
    chunks = []
    for part in np.array_split(np.arange(len(rows)), ranges):
        lengths = [len(rows[index]) for index in part]
        ids, offsets = rows_file.empty(sum(lengths), np.int32), rows_file.empty(len(part) + 1, np.int32)
        ids[:] = [value for index in part for value in rows[index]]
        offsets[0], offsets[1:] = 0, np.cumsum(lengths)
        chunks.append(pa.ListArray.from_arrays(pa.array(offsets), pa.array(ids)))
    return pa.chunked_array(chunks, pa.list_(pa.int32()))


def _places(layout: list[list[tuple]]) -> list[tuple[int, int, int]]:
    """Every buffer's place in a layout: its file, offset and bytes."""
    places = []
    for chunks in layout:
        for chunk in chunks:
            while chunk is not None:
                places.append(chunk[3])
                chunk = chunk[4]
    return places


def test_a_table_in_the_memory_file_reads_back_from_it_uncopied_and_one_held_elsewhere_is_written_in():
    """A buffer held elsewhere is written into the writing file that holds the fewest bytes, aligned, and freed by
    release(); an array made in the first file later still lies in it."""
    rows_file = bake_pack_pool._RowsMemoryFile(3)
    try:
        column = _list_column(rows_file, [[1, 2, 3], [], [4], [5, 6], [7, 8, 9, 10]], 2)
        held = pa.table({"input_ids": pa.chunked_array([*column.chunks, column.chunks[1].slice(1, 2)])})
        sizes = list(rows_file.sizes)
        layout = rows_file.layout(held)
        assert rows_file.sizes == sizes, "a buffer the file holds was copied"
        assert bake_pack_pool._table_from_layout(rows_file.files, held.schema, layout).equals(held)
        elsewhere = pa.table(
            {"input_ids": pa.array([[5, 6], [], [7]], pa.list_(pa.int32())), "length": pa.array([2, 0, 1], pa.int64())}
        ).slice(1)
        layout = rows_file.layout(elsewhere)
        assert rows_file.sizes[0] == sizes[0] and sum(rows_file.sizes[1:]) > 0
        read = bake_pack_pool._table_from_layout(rows_file.files, elsewhere.schema, layout)
        assert read.equals(elsewhere)
        rows_file.release()
        assert rows_file.sizes[1:] == [0, 0, 0]
        assert all(os.fstat(fd).st_size == 0 for fd in rows_file.fds[1:])
        rng = np.random.default_rng(5)
        lengths = rng.integers(0, 90, 400)
        large = pa.table(
            {
                "input_ids": pa.ListArray.from_arrays(
                    pa.array(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)),
                    pa.array(rng.integers(0, 1 << 30, int(lengths.sum())).astype(np.int32)),
                )
            }
        )
        layout = rows_file.layout(large)
        written = [size for size in rows_file.sizes[1:] if size]
        assert len(written) == 2, "the ids and the offsets went to one writing file"
        assert all(offset % 64 == 0 for _, offset, _ in _places(layout))
        assert bake_pack_pool._table_from_layout(rows_file.files, large.schema, layout).equals(large)
        rows_file.release()
        later = rows_file.empty(3, np.int32)
        later[:] = [7, 8, 9]
        assert rows_file.sizes[0] % mmap.ALLOCATIONGRANULARITY == 0
        assert rows_file._offset_of(pa.py_buffer(later), later.nbytes) is not None
        assert rows_file.layout(pa.table({"input_ids": pa.array([[1], None], pa.list_(pa.int32()))})) is None
        assert rows_file.layout(pa.table({"text": ["a"]})) is None
    finally:
        rows_file.close()


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("count", [1, 2_503, 9_100])
def test_the_pool_packs_rows_in_its_memory_file_as_coordinated_pack_packs_them(
    pool, tmp_path, monkeypatch, strategy, count
):
    """No split is unpickled (any would be refused), so the workers read the rows from the memory file."""
    rng = np.random.default_rng(count)
    lengths = np.where(rng.random(count) < 0.1, rng.integers(64, 200, count), rng.integers(1, 40, count))
    rows = [rng.integers(1, 1000, n).tolist() for n in lengths]
    ids = _list_column(pool.rows, rows, 3)
    mask = pa.chunked_array(
        [
            pa.ListArray.from_arrays(chunk.offsets, pa.array(np.ones(len(chunk.values), np.int8)))
            for chunk in ids.chunks
        ]
    )
    documents = Dataset(pa.table({"input_ids": ids, "attention_mask": mask}))
    monkeypatch.setattr(bake_pack_pool, "_LARGEST_REQUEST_BYTES", 0)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-pool"))
    pooled = pack_split(documents, _SEQ_LENGTH, strategy, "train", 2)
    assert pooled.cache_files and all("-pool-" in entry["filename"] for entry in pooled.cache_files), "no pool pack"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    assert _packed(pooled) == _packed(coordinated_pack(documents, _SEQ_LENGTH, strategy, "train", 2))


@pytest.mark.parametrize(
    ("held_rows", "memory_file", "page_seconds", "holds", "allocates"),
    [
        (None, None, 1e-6, True, True),
        (None, None, 1e-5, True, False),
        ("0", None, 1e-6, False, False),
        (None, "0", 1e-6, True, False),
        (None, "1", 1e-5, True, True),
        ("0", "true", 1e-5, True, True),
        (None, "yes!", 1e-5, True, False),
    ],
)
def test_the_pool_holds_a_memory_file_unless_its_switch_reads_false_and_is_encoded_into_where_a_page_fills_fast(
    monkeypatch, held_rows, memory_file, page_seconds, holds, allocates
):
    """HALO_PACK_POOL_HELD_ROWS (on unless false) or HALO_PACK_POOL_MEMORY_FILE set true gives the pool its memory
    file. The encoder writes into it where HALO_PACK_POOL_MEMORY_FILE is set true, or, unset (or unreadable), where a
    fresh page of one fills in at most 3.5 us (the timed fill patched to ``page_seconds``)."""
    for name, value in (("HALO_PACK_POOL_HELD_ROWS", held_rows), ("HALO_PACK_POOL_MEMORY_FILE", memory_file)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(bake_pack_pool, "_shared_page_fill_seconds", lambda: page_seconds)
    bake_pack_pool._pool = _BakePackPool(2)
    try:
        assert (bake_pack_pool._pool.rows is not None) == holds == bake_pack_pool.pack_pool_holds_rows()
        assert (bake_pack_pool.find_pack_pool_allocator() is not None) == allocates
    finally:
        bake_pack_pool._close_pool()
    assert bake_pack_pool.find_pack_pool_allocator() is None and not bake_pack_pool.pack_pool_holds_rows()


def test_a_fresh_memory_file_page_fills_in_a_measured_time_and_a_refused_fill_writes_the_rows_in(monkeypatch):
    seconds = bake_pack_pool._shared_page_fill_seconds()
    assert 0 < seconds < 1e-2
    monkeypatch.delenv("HALO_PACK_POOL_MEMORY_FILE", raising=False)

    def refused():
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(bake_pack_pool, "_shared_page_fill_seconds", refused)
    assert bake_pack_pool._encoder_fills_memory_file() is False


def test_a_platform_that_refuses_a_memory_file_packs_on_the_pool_from_files(monkeypatch):
    def refused(*_args):
        raise OSError(38, "Function not implemented")

    monkeypatch.setenv("HALO_PACK_POOL_MEMORY_FILE", "1")
    monkeypatch.setattr(os, "memfd_create", refused)
    bake_pack_pool._pool = _BakePackPool(2)
    try:
        assert bake_pack_pool._pool.rows is None
        assert bake_pack_pool.find_pack_pool_allocator() is None and not bake_pack_pool.pack_pool_holds_rows()
    finally:
        bake_pack_pool._close_pool()


_HANDOFFS = {
    "encoded into the memory file": {"HALO_PACK_POOL_MEMORY_FILE": "1"},
    "held in memory": {"HALO_PACK_POOL_MEMORY_FILE": "0"},
    "cache files": {"HALO_PACK_POOL_HELD_ROWS": "0"},
}


def _baked_and_packed(tmp_path, monkeypatch, handoff: str) -> tuple:
    """The packed train split the bake's tokenize and pack give on a pool under ``handoff``'s switches, and where the
    ids the pack read lay: the memory file, memory or cache files. No split is unpickled (any would be refused)."""
    monkeypatch.setattr(env, "_switched_off", set())
    for name in ("HALO_PACK_POOL_MEMORY_FILE", "HALO_PACK_POOL_HELD_ROWS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in _HANDOFFS[handoff].items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(bake_pack_pool, "_LARGEST_REQUEST_BYTES", 0)
    folder = handoff.replace(" ", "-")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"hf-datasets-{folder}"))
    path = str(tmp_path / "source.parquet")
    texts = [f"w{n % 13} said: it's {n} times naive, yes {'x' * (n % 40)} {'word ' * (n % 23)}" for n in range(2_600)]
    pq.write_table(pa.table({"text": texts}), path)
    source = (load_parquet_in_memory(path) or load_dataset_from_source(path))["train"]
    config = PreprocessingConfig(
        model_name_or_path="test/model", mode="text", max_length=64, num_proc=2, pack_sequences=True
    )
    places = []

    def pack_and_check(rows, **kwargs):
        rows_file = bake_pack_pool._pool.rows
        ids = [] if rows.cache_files else [chunk.values for chunk in rows.data.table.column("input_ids").chunks]
        in_file = rows_file is not None and all(
            rows_file._offset_of(i.buffers()[1], (i.offset + len(i)) * 4) is not None for i in ids
        )
        places.append("cache files" if rows.cache_files else "memory file" if ids and in_file else "memory")
        packed = bake_pack_pool.pack_split(rows, **kwargs)
        assert all("-pool-" in entry["filename"] for entry in packed.cache_files), "the pool did not pack"
        return packed

    monkeypatch.setattr(preparation, "pack_split", pack_and_check)
    bake_pack_pool._pool = _BakePackPool(2)
    try:
        with scratch_dataset_maps(str(tmp_path / f"scratch-{folder}")):
            packed = preparation._tokenize_splits({"train": source}, load_cached_tokenizer(QWEN3_0_6B), config, None)
            return _packed(packed["train"]), places
    finally:
        bake_pack_pool._close_pool()


def test_the_bake_hands_its_rows_to_the_pool_held_in_memory_or_in_the_memory_file_and_packs_what_files_pack(
    tmp_path, monkeypatch
):
    packed = {}
    for handoff, place in [
        ("held in memory", "memory"),
        ("encoded into the memory file", "memory file"),
        ("cache files", "cache files"),
    ]:
        packed[handoff], places = _baked_and_packed(tmp_path, monkeypatch, handoff)
        assert places == [place], f"{handoff}: the pack read the rows from {places}"
    assert packed["held in memory"] == packed["encoded into the memory file"] == packed["cache files"]


_GC_FREEZE_PROBE = textwrap.dedent(
    """
    import gc, json, os, sys
    from pathlib import Path
    from datasets import Dataset
    from halo.data.pipeline import bake_pack_pool
    from halo.data.pipeline.bake_pack_pool import _BakePackPool, pack_split
    from halo.data.pipeline.coordinated_map import coordinated_pack

    folder, parent_gc_on, at_first_request = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
    # Allocate tracked cyclic containers before the server forks so worker freezing is observable.
    anchor = [[i] for i in range(5_000)]
    if parent_gc_on:
        gc.enable()
    else:
        gc.disable()
    parent_freeze_before = gc.get_freeze_count()
    parent_enabled_before = gc.isenabled()
    reports = Path(folder) / "worker-gc"
    reports.mkdir(parents=True, exist_ok=True)
    orig_pack = bake_pack_pool._pack_batches

    def record_pack(*args, **kwargs):
        (reports / f"{os.getpid()}.json").write_text(
            json.dumps({"freeze": gc.get_freeze_count(), "enabled": gc.isenabled()})
        )
        return orig_pack(*args, **kwargs)

    bake_pack_pool._pack_batches = record_pack
    os.environ["HF_DATASETS_CACHE"] = folder + "/cache-pool"
    bake_pack_pool._pool = _BakePackPool(2, memory_file=False, workers_at_first_request=at_first_request)
    try:
        parent_freeze_after = gc.get_freeze_count()
        parent_enabled_after = gc.isenabled()
        ids = [[1 + (i * 7 + j) % 900 for j in range(1 + i % 37)] for i in range(2_500)]
        Dataset.from_dict({"input_ids": ids}).save_to_disk(folder + "/documents")
        documents = Dataset.load_from_disk(folder + "/documents")
        pooled = pack_split(documents, 64, "bfd", "train", 2)
        pooled_rows = pooled.with_format("arrow")[:]
        used_pool = all("-pool-" in entry["filename"] for entry in pooled.cache_files)
    finally:
        bake_pack_pool._close_pool()
    os.environ["HF_DATASETS_CACHE"] = folder + "/cache-map"
    mapped = coordinated_pack(documents, 64, "bfd", "train", 2).with_format("arrow")[:]
    workers = [json.loads(path.read_text()) for path in sorted(reports.iterdir())]
    print(
        json.dumps(
            {
                "anchor": len(anchor),
                "parent_freeze_before": parent_freeze_before,
                "parent_freeze_after": parent_freeze_after,
                "parent_enabled_before": parent_enabled_before,
                "parent_enabled_after": parent_enabled_after,
                "workers": workers,
                "pooled": used_pool,
                "equal": pooled_rows == mapped,
            }
        )
    )
    """
)


@pytest.mark.parametrize("switch", [None, "0"], ids=["unset", "off"])
@pytest.mark.parametrize("parent_gc_on", [True, False], ids=["gc on", "gc off"])
@pytest.mark.parametrize("at_first_request", [False, True], ids=["early workers", "at first request"])
def test_the_pack_server_freezes_inherited_objects_before_forking_workers_unless_switched_off(
    tmp_path, switch, parent_gc_on, at_first_request
):
    """With HALO_PACK_POOL_GC_FREEZE on (default), the server freezes pre-fork objects before forking its workers while
    leaving the parent's freeze count and both processes' gc.isenabled() state unchanged; off, nothing freezes."""
    proc_env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc_env.pop("HALO_PACK_POOL", None)
    if switch is None:
        proc_env.pop("HALO_PACK_POOL_GC_FREEZE", None)
    else:
        proc_env["HALO_PACK_POOL_GC_FREEZE"] = switch
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            _GC_FREEZE_PROBE,
            str(tmp_path),
            "1" if parent_gc_on else "0",
            "1" if at_first_request else "0",
        ],
        capture_output=True,
        text=True,
        env=proc_env,
        cwd=REPO_ROOT,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads(done.stdout.strip().splitlines()[-1])
    assert report["pooled"] and report["equal"], report
    assert report["parent_freeze_after"] == report["parent_freeze_before"], report
    assert report["parent_enabled_after"] is parent_gc_on, report
    assert len(report["workers"]) >= 1, report
    for worker in report["workers"]:
        assert worker["enabled"] is parent_gc_on, report
        if switch is None:
            assert worker["freeze"] >= report["parent_freeze_before"] + 5_000, report
        else:
            assert worker["freeze"] == report["parent_freeze_before"], report


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
