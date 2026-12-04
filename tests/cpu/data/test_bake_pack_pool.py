"""``pack_split`` on the bake's pack pool: the rows, features and format coordinated_pack gives, in its order, for every
packer and for sizes under, at and over one batch and over the group count. In a fresh interpreter the pool forks once,
beside the main thread alone, and a live helper thread means no fork and no pool; the switch decides whether a pool
starts; a failure in the pool, or a dead server, packs with coordinated_pack and leaves no group file."""

import json
import os
import subprocess
import sys
import textwrap
import threading
import types

import numpy as np
import pytest
from datasets import Dataset

from halo.data.pipeline import bake_pack_pool
from halo.data.pipeline.bake_pack_pool import _BakePackPool, pack_split
from halo.data.pipeline.bake_pack_pool import bake_pack_pool as pack_pool_scope
from halo.data.pipeline.coordinated_map import coordinated_pack
from tests.common.repo import REPO_ROOT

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
    """A pool started directly: pytest's own threads would keep the scope from starting one in this process."""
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
    os.environ["HF_DATASETS_CACHE"] = folder + "/cache-map"
    mapped = coordinated_pack(documents, 64, "bfd", "train", 2).with_format("arrow")[:]
    print(json.dumps({"alive": alive, "scope_forks": scope_forks, "pooled": used_pool, "equal": pooled_rows == mapped}))
    """
)


@pytest.mark.parametrize("helper", [False, True], ids=["main thread alone", "a helper thread alive"])
def test_in_a_fresh_process_the_pool_forks_only_beside_the_main_thread(tmp_path, helper):
    """The bake's process forks the server once, with MainThread alone alive (the server forks its own workers); with a
    helper thread alive it forks nothing and the split packs in datasets' map. Rows equal either way."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    env.pop("HALO_PACK_POOL", None)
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


@pytest.mark.parametrize("switch", ["0", "1"])
def test_the_switch_decides_whether_the_pool_starts(monkeypatch, switch):
    started = []
    monkeypatch.setenv("HALO_PACK_POOL", switch)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
