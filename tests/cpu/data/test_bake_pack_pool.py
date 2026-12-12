"""``pack_split`` on the bake's pack pool: parity with ``coordinated_pack`` across strategies, sizes, multi-shard
splits, indices mappings, memfd handoff (direct and pwrite), ``gc.freeze()`` in the forked server, early stop on the
last pack, single-thread fork guard, ``HALO_PACK_POOL`` switch, and fallback on server/worker failures."""

import json
import mmap
import os
import subprocess
import sys
import textwrap
import types

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset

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


@pytest.fixture
def pool():
    started = _BakePackPool(2)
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


def test_the_last_pack_stops_the_server_at_once(pool, tmp_path, monkeypatch):
    documents = _documents(tmp_path / "documents", 2_503, seed=11)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-pool"))
    pooled = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2, last_pack=True)
    assert all("-pool-" in entry["filename"] for entry in pooled.cache_files), "the pool did not pack"
    pool._server.join(timeout=60)
    assert not pool._server.is_alive()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    assert _packed(pooled) == _packed(coordinated_pack(documents, _SEQ_LENGTH, "bfd", "train", 2))


@pytest.mark.parametrize("held", ["three files", "an indices mapping"])
def test_the_pool_packs_a_split_in_several_files_or_behind_an_indices_mapping_as_the_map_does(
    pool, tmp_path, monkeypatch, held
):
    documents = _documents(tmp_path / "documents", 9_100, seed=7, shards=3)
    if held == "an indices mapping":
        documents = documents.select(range(len(documents) - 1, -1, -1))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-pool"))
    pooled = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2)
    if held == "three files":
        assert all("-pool-" in entry["filename"] for entry in pooled.cache_files), "the pool did not pack"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    assert _packed(pooled) == _packed(coordinated_pack(documents, _SEQ_LENGTH, "bfd", "train", 2))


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
        run_on_persistent_thread("a-helper", lambda: None).result(timeout=10)
    alive = sorted(t.name for t in threading.enumerate())
    os.environ["HF_DATASETS_CACHE"] = folder + "/cache-pool"
    before = len(forks)
    with bake_pack_pool(2):
        scope_forks = forks[before:]
        ids = [[1 + (i * 7 + j) % 900 for j in range(i % 37)] for i in range(2_500)]
        Dataset.from_dict({"input_ids": ids}).save_to_disk(folder + "/documents")
        documents = Dataset.load_from_disk(folder + "/documents")
        pooled = pack_split(documents, 64, "bfd", "train", 2)
        pooled_rows = pooled.with_format("arrow")[:]
        used_pool = all("-pool-" in entry["filename"] for entry in pooled.cache_files)
    os.environ["HF_DATASETS_CACHE"] = folder + "/cache-map"
    mapped = coordinated_pack(documents, 64, "bfd", "train", 2).with_format("arrow")[:]
    print(json.dumps({"alive": alive, "scope_forks": scope_forks, "pooled": used_pool, "equal": pooled_rows == mapped}))
    """
)


@pytest.mark.parametrize("helper", [False, True], ids=["main thread alone", "a helper thread alive"])
def test_in_a_fresh_process_the_pool_forks_only_beside_the_main_thread(tmp_path, helper):
    proc_env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc_env.pop("HALO_PACK_POOL", None)
    done = subprocess.run(
        [sys.executable, "-c", _FRESH_PROCESS, str(tmp_path), "helper" if helper else "alone"],
        capture_output=True,
        text=True,
        env=proc_env,
        cwd=REPO_ROOT,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads(done.stdout.strip().splitlines()[-1])
    if helper:
        assert report["scope_forks"] == [] and not report["pooled"], report
    else:
        assert report["alive"] == ["MainThread"] and report["scope_forks"] == [["MainThread"]] and report["pooled"], (
            report
        )
    assert report["equal"], report


@pytest.mark.parametrize("switch", ["0", "1"])
def test_the_switch_decides_whether_the_pool_starts(monkeypatch, switch):
    started = []
    monkeypatch.setenv("HALO_PACK_POOL", switch)
    monkeypatch.setattr(bake_pack_pool.threading, "active_count", lambda: 1)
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
    monkeypatch.setattr(bake_pack_pool, "_pack_group", _exit_at_once)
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
    chunks = []
    for part in np.array_split(np.arange(len(rows)), ranges):
        lengths = [len(rows[index]) for index in part]
        ids, offsets = rows_file.empty(sum(lengths), np.int32), rows_file.empty(len(part) + 1, np.int32)
        ids[:] = [value for index in part for value in rows[index]]
        offsets[0], offsets[1:] = 0, np.cumsum(lengths)
        chunks.append(pa.ListArray.from_arrays(pa.array(offsets), pa.array(ids)))
    return pa.chunked_array(chunks, pa.list_(pa.int32()))


def _places(layout: list[list[tuple]]) -> list[tuple[int, int, int]]:
    places = []
    for chunks in layout:
        for chunk in chunks:
            while chunk is not None:
                places.append(chunk[3])
                chunk = chunk[4]
    return places


def test_a_table_in_the_memory_file_reads_back_from_it_uncopied_and_one_held_elsewhere_is_written_in():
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
        assert bake_pack_pool._table_from_layout(rows_file.files, elsewhere.schema, layout).equals(elsewhere)
        rows_file.release()
        assert rows_file.sizes[1:] == [0, 0, 0] and all(os.fstat(fd).st_size == 0 for fd in rows_file.fds[1:])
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
        assert len([size for size in rows_file.sizes[1:] if size]) == 2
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
    rng = np.random.default_rng(count)
    lengths = np.where(rng.random(count) < 0.1, rng.integers(64, 200, count), rng.integers(1, 40, count))
    rows = [rng.integers(1, 1000, n).tolist() for n in lengths]
    ids = _list_column(pool.rows, rows, 3)
    mask = pa.chunked_array(
        [pa.ListArray.from_arrays(c.offsets, pa.array(np.ones(len(c.values), np.int8))) for c in ids.chunks]
    )
    documents = Dataset(pa.table({"input_ids": ids, "attention_mask": mask}))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-pool"))
    pooled = pack_split(documents, _SEQ_LENGTH, strategy, "train", 2)
    assert pooled.cache_files and all("-pool-" in entry["filename"] for entry in pooled.cache_files), "no pool pack"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    assert _packed(pooled) == _packed(coordinated_pack(documents, _SEQ_LENGTH, strategy, "train", 2))


@pytest.mark.parametrize(("page_seconds", "allocates"), [(1e-6, True), (1e-5, False)])
def test_the_auto_probe_enables_direct_memfd_writes_only_on_fast_hosts(monkeypatch, page_seconds, allocates):
    monkeypatch.setattr(bake_pack_pool, "_shared_page_fill_seconds", lambda: page_seconds)
    bake_pack_pool._pool = _BakePackPool(2)
    try:
        assert bake_pack_pool.pack_pool_holds_rows()
        assert (bake_pack_pool.find_pack_pool_allocator() is not None) == allocates
    finally:
        bake_pack_pool._close_pool()
    assert bake_pack_pool.find_pack_pool_allocator() is None and not bake_pack_pool.pack_pool_holds_rows()


def test_a_fresh_memory_file_page_fills_in_a_measured_time_and_a_refused_fill_writes_the_rows_in(monkeypatch):
    seconds = bake_pack_pool._shared_page_fill_seconds()
    assert 0 < seconds < 1e-2

    def refused():
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(bake_pack_pool, "_shared_page_fill_seconds", refused)
    assert bake_pack_pool._encoder_fills_memory_file() is False


def test_a_platform_that_refuses_a_memory_file_falls_back_cleanly(monkeypatch):
    def refused(*_args):
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(os, "memfd_create", refused)
    bake_pack_pool._pool = _BakePackPool(2)
    try:
        assert bake_pack_pool._pool.rows is None
        assert bake_pack_pool.find_pack_pool_allocator() is None and not bake_pack_pool.pack_pool_holds_rows()
    finally:
        bake_pack_pool._close_pool()


def _baked_and_packed(tmp_path, monkeypatch, fill_seconds: float, folder: str) -> tuple:
    monkeypatch.setattr(bake_pack_pool, "_shared_page_fill_seconds", lambda: fill_seconds)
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


def test_the_bake_hands_its_rows_to_the_pool_held_in_memory_or_in_the_memory_file(tmp_path, monkeypatch):
    mem, places_mem = _baked_and_packed(tmp_path, monkeypatch, 1e-5, "mem")
    mf, places_mf = _baked_and_packed(tmp_path, monkeypatch, 1e-6, "mf")
    assert places_mem == ["memory"] and places_mf == ["memory file"] and mem == mf


_GC_FREEZE_PROBE = textwrap.dedent(
    """
    import gc, json, os, sys
    from pathlib import Path
    from datasets import Dataset
    from halo.data.pipeline import bake_pack_pool
    from halo.data.pipeline.bake_pack_pool import _BakePackPool, pack_split
    from halo.data.pipeline.coordinated_map import coordinated_pack

    folder, parent_gc_on = sys.argv[1], sys.argv[2] == "1"
    anchor = [[i] for i in range(5_000)]
    (gc.enable if parent_gc_on else gc.disable)()
    parent_freeze_before = gc.get_freeze_count()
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
    bake_pack_pool._pool = _BakePackPool(2)
    try:
        parent_freeze_after, parent_enabled_after = gc.get_freeze_count(), gc.isenabled()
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
    workers = [json.loads(p.read_text()) for p in sorted(reports.iterdir())]
    print(json.dumps({
        "anchor": len(anchor),
        "parent_freeze_before": parent_freeze_before,
        "parent_freeze_after": parent_freeze_after,
        "parent_enabled_after": parent_enabled_after,
        "workers": workers,
        "pooled": used_pool,
        "equal": pooled_rows == mapped,
    }))
    """
)


@pytest.mark.parametrize("parent_gc_on", [True, False], ids=["gc on", "gc off"])
def test_the_pack_server_freezes_inherited_objects_before_forking_workers(tmp_path, parent_gc_on):
    proc_env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc_env.pop("HALO_PACK_POOL", None)
    done = subprocess.run(
        [sys.executable, "-c", _GC_FREEZE_PROBE, str(tmp_path), "1" if parent_gc_on else "0"],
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
        assert worker["freeze"] >= report["parent_freeze_before"] + 5_000, report


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
