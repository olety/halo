"""``pack_split`` on the bake's pack pool: the rows, features and format coordinated_pack gives, in its order, for
every packer and for sizes under, at and over one batch and over the group count, with the workers forked at the
start or at the first request. In a fresh interpreter (the default) the block forks the server once at its top beside
the main thread alone, and beside a helper thread the bake's first pack forks it; with the late switch off the block
forks the whole pool once at its top beside the main thread alone, where a live helper thread means no fork and no
pool; the switch decides whether a pool starts; a failure in the pool, or a dead server, packs with coordinated_pack
and leaves no group file. Rows the bake encodes into the pool's memory file reach the workers unwritten and uncopied
and pack as coordinated_pack packs them; the pool holds that file only where its switch is set true and the platform
gives one."""

import json
import logging
import os
import re
import subprocess
import sys
import textwrap
import threading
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
    """Late, beside the main thread alone the block starts the server with its workers at the first request, beside
    a helper thread the pack starts the whole pool; neither holds a memory file. Not late, the block starts the whole
    pool with its memory file beside the main thread alone and none beside a helper thread."""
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
        (True, 1): ([(4, False, True)], [(4, False, True)]),
        (True, 2): ([], [(4, False, False)]),
        (False, 1): ([(4, True, False)], [(4, True, False)]),
        (False, 2): ([], []),
    }[(late, threads)]
    assert (at_the_top, started) == expected
    assert bake_pack_pool._pool is None and bake_pack_pool._late_workers == 0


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


def test_a_table_in_the_memory_file_reads_back_from_it_uncopied_and_one_held_elsewhere_is_copied_in():
    rows_file = bake_pack_pool._RowsMemoryFile()
    try:
        column = _list_column(rows_file, [[1, 2, 3], [], [4], [5, 6], [7, 8, 9, 10]], 2)
        held = pa.table({"input_ids": pa.chunked_array([*column.chunks, column.chunks[1].slice(1, 2)])})
        size = rows_file.size
        layout = rows_file.layout(held)
        assert rows_file.size == size, "a buffer the file holds was copied"
        assert bake_pack_pool._table_from_layout(rows_file.fd, rows_file.size, held.schema, layout).equals(held)
        elsewhere = pa.table(
            {"input_ids": pa.array([[5, 6], [], [7]], pa.list_(pa.int32())), "length": pa.array([2, 0, 1], pa.int64())}
        ).slice(1)
        layout = rows_file.layout(elsewhere)
        assert rows_file.size > size
        read = bake_pack_pool._table_from_layout(rows_file.fd, rows_file.size, elsewhere.schema, layout)
        assert read.equals(elsewhere)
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
    ("switch", "held"), [(None, False), ("0", False), ("1", True), ("true", True), ("yes!", False)]
)
def test_the_pool_holds_a_memory_file_only_where_its_switch_is_set_true(monkeypatch, switch, held):
    if switch is None:
        monkeypatch.delenv("HALO_PACK_POOL_MEMORY_FILE", raising=False)
    else:
        monkeypatch.setenv("HALO_PACK_POOL_MEMORY_FILE", switch)
    bake_pack_pool._pool = _BakePackPool(2)
    try:
        assert (bake_pack_pool._pool.rows is not None) == held
        assert (bake_pack_pool.find_pack_pool_allocator() is not None) == held
    finally:
        bake_pack_pool._close_pool()
    assert bake_pack_pool.find_pack_pool_allocator() is None


def test_a_platform_that_refuses_a_memory_file_packs_on_the_pool_from_files(monkeypatch):
    def refused(*_args):
        raise OSError(38, "Function not implemented")

    monkeypatch.setenv("HALO_PACK_POOL_MEMORY_FILE", "1")
    monkeypatch.setattr(os, "memfd_create", refused)
    bake_pack_pool._pool = _BakePackPool(2)
    try:
        assert bake_pack_pool._pool.rows is None
        assert bake_pack_pool.find_pack_pool_allocator() is None
    finally:
        bake_pack_pool._close_pool()


def _baked_and_packed(tmp_path, monkeypatch, memory_file: str) -> tuple:
    """The packed train split the bake's tokenize and pack give on a pool with the memory file switch at
    ``memory_file``, and whether every id the pack read lay in the memory file."""
    monkeypatch.setattr(env, "_switched_off", set())
    monkeypatch.setenv("HALO_PACK_POOL_MEMORY_FILE", memory_file)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"hf-datasets-{memory_file}"))
    path = str(tmp_path / "source.parquet")
    texts = [f"w{n % 13} said: it's {n} times naive, yes {'x' * (n % 40)} {'word ' * (n % 23)}" for n in range(2_600)]
    pq.write_table(pa.table({"text": texts}), path)
    source = (load_parquet_in_memory(path) or load_dataset_from_source(path))["train"]
    config = PreprocessingConfig(
        model_name_or_path="test/model", mode="text", max_length=64, num_proc=2, pack_sequences=True
    )
    held = []

    def pack_and_check(rows, **kwargs):
        rows_file = bake_pack_pool._pool.rows
        chunks = [] if rows.cache_files or rows_file is None else rows.data.table.column("input_ids").chunks
        ids = [chunk.values for chunk in chunks]
        held.append(
            bool(ids) and all(rows_file._offset_of(i.buffers()[1], (i.offset + len(i)) * 4) is not None for i in ids)
        )
        return bake_pack_pool.pack_split(rows, **kwargs)

    monkeypatch.setattr(preparation, "pack_split", pack_and_check)
    bake_pack_pool._pool = _BakePackPool(2)
    try:
        with scratch_dataset_maps(str(tmp_path / f"scratch-{memory_file}")):
            packed = preparation._tokenize_splits({"train": source}, load_cached_tokenizer(QWEN3_0_6B), config, None)
            return _packed(packed["train"]), held
    finally:
        bake_pack_pool._close_pool()


def test_the_bake_encodes_into_the_memory_file_and_packs_the_rows_it_packs_from_files(tmp_path, monkeypatch):
    in_memory_file, held = _baked_and_packed(tmp_path, monkeypatch, "1")
    assert held == [True], "the tokenized rows were not held in the memory file"
    from_files, held = _baked_and_packed(tmp_path, monkeypatch, "0")
    assert held == [False]
    assert in_memory_file == from_files


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
