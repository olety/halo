"""``HALO_PACK_VECTOR_SINK``: default-OFF switch, bit-exact parity with ``coordinated_pack`` across strategies,
sizes, integer widths, ``large_list``, sliced chunks/values, empty batches, single-batch zero-copy mmap aliasing,
clean fallbacks, and ``bake_pack_pool`` + hard-link save integration."""

import os

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from halo.data.pipeline import bake_pack_pool, vector_pack_sink
from halo.data.pipeline.bake_pack_pool import bake_pack_pool as pack_pool_scope
from halo.data.pipeline.bake_pack_pool import find_pack_pool_allocator, pack_pool_holds_rows, pack_split
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.linked_save import save_dataset_dict
from halo.env import PACK_VECTOR_SINK

_SEQ_LENGTH = 64


def _packed(dataset: Dataset):
    return dataset.with_format("arrow")[:], dataset.features, dataset.format, dataset.column_names


def _make_documents(count: int, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    lengths = np.where(rng.random(count) < 0.12, rng.integers(64, 210, count), rng.integers(0, 40, count))
    ids = [rng.integers(1, 5000, int(n), dtype=np.int32).tolist() for n in lengths]
    arr = pa.array(ids, type=pa.list_(pa.int32()))
    mask = pa.array([[1] * len(row) for row in ids], type=pa.list_(pa.int8()))
    return Dataset(pa.table({"input_ids": arr, "attention_mask": mask}))


def test_switch_is_off_by_default_and_never_compiles_when_off(monkeypatch):
    monkeypatch.delenv(PACK_VECTOR_SINK, raising=False)
    assert not vector_pack_sink.is_vector_pack_sink_enabled()
    monkeypatch.setattr(
        vector_pack_sink,
        "start_c_library_compile",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("compiled while off")),
    )
    assert vector_pack_sink.start_vector_pack_sink_compile() is None
    monkeypatch.setenv(PACK_VECTOR_SINK, "0")
    assert not vector_pack_sink.is_vector_pack_sink_enabled()
    assert vector_pack_sink.start_vector_pack_sink_compile() is None


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize("count", [1, 999, 1_000, 1_001, 2_503, 9_100])
def test_vector_sink_matches_coordinated_pack_across_strategies_and_sizes(tmp_path, monkeypatch, strategy, count):
    documents = _make_documents(count, seed=count)
    monkeypatch.setenv(PACK_VECTOR_SINK, "1")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-vsink"))
    sunk = pack_split(documents, _SEQ_LENGTH, strategy, "train", 4)
    assert sunk.cache_files and all("-vsink-" in entry["filename"] for entry in sunk.cache_files)
    assert len(sunk.cache_files) <= 4
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-map"))
    mapped = coordinated_pack(documents, _SEQ_LENGTH, strategy, "train", 2)
    assert _packed(sunk) == _packed(mapped)


@pytest.mark.parametrize("list_factory", [pa.list_, pa.large_list])
@pytest.mark.parametrize("val_type", [pa.int32(), pa.int64()])
def test_vector_sink_handles_list_types_widths_sliced_chunks_and_ties(tmp_path, monkeypatch, list_factory, val_type):
    rng = np.random.default_rng(17)
    # Heavy ties + empty rows + overflow rows across sliced chunks and sliced child values arrays
    raw_lengths = [0, 17, 17, 17, 70, 0, 17, 32, 32, 129, 5, 5, 0] + rng.integers(0, 80, 1_200).tolist()
    vals = pa.array(rng.integers(1, 10_000, sum(raw_lengths) + 25), type=val_type)
    sliced_vals = vals.slice(13)  # non-zero child values.offset
    off_dtype = np.int64 if list_factory is pa.large_list else np.int32
    offsets = pa.array(np.concatenate([[0], np.cumsum(raw_lengths)]).astype(off_dtype))
    list_cls = pa.LargeListArray if list_factory is pa.large_list else pa.ListArray
    full = list_cls.from_arrays(offsets, sliced_vals)
    chunks = [full.slice(0, 0), full.slice(0, 410), full.slice(410, 500), full.slice(910)]
    documents = Dataset(pa.table({"input_ids": pa.chunked_array(chunks, list_factory(val_type))}))

    monkeypatch.setenv(PACK_VECTOR_SINK, "1")
    for strategy in ("bfd", "bfd_split"):
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"vs-{strategy}"))
        sunk = pack_split(documents, 32, strategy, "train", 3)
        assert all("-vsink-" in entry["filename"] for entry in sunk.cache_files)
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"map-{strategy}"))
        mapped = coordinated_pack(documents, 32, strategy, "train", 2)
        assert _packed(sunk) == _packed(mapped)


def test_vector_sink_handles_mostly_empty_batch_and_falls_back_on_all_empty(tmp_path, monkeypatch):
    monkeypatch.setenv(PACK_VECTOR_SINK, "1")
    all_empty = Dataset(pa.table({"input_ids": pa.array([[], [], [], []], type=pa.list_(pa.int32()))}))
    res = vector_pack_sink.pack_documents_to_vector_sink(all_empty, _SEQ_LENGTH, "bfd", str(tmp_path), "t", 2, 1000)
    assert res is None
    rows = [[]] * 500 + [[7, 8, 9]] + [[]] * 499
    mostly_empty = Dataset(pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))}))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "vs-mostly-empty"))
    sunk = pack_split(mostly_empty, _SEQ_LENGTH, "bfd", "train", 2)
    assert all("-vsink-" in entry["filename"] for entry in sunk.cache_files)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "map-mostly-empty"))
    mapped = coordinated_pack(mostly_empty, _SEQ_LENGTH, "bfd", "train", 2)
    assert _packed(sunk) == _packed(mapped)


def test_single_batch_pyarrow_alias_contract_is_zero_copy_and_64b_aligned(tmp_path, monkeypatch):
    documents = _make_documents(2_300, seed=42)
    monkeypatch.setenv(PACK_VECTOR_SINK, "1")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-alias"))
    sunk = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2)
    pool = pa.default_memory_pool()
    for entry in sunk.cache_files:
        path = entry["filename"]
        assert "-vsink-" in path
        before = pool.bytes_allocated()
        with pa.memory_map(path, "r") as mm:
            mm_buf = mm.read_buffer()
            lo, hi = mm_buf.address, mm_buf.address + mm_buf.size
            reader = pa.ipc.open_stream(mm_buf)
            batches = list(reader)
            table = pa.Table.from_batches(batches, schema=reader.schema)
            after = pool.bytes_allocated()
            assert len(batches) == 1
            assert [col.num_chunks for col in table.columns] == [1, 1]
            assert after - before == 0
            for col in table.columns:
                chunk = col.chunks[0]
                for buf in (chunk.buffers()[1], chunk.values.buffers()[1]):
                    if buf is not None and buf.size > 0:
                        assert lo <= buf.address and buf.address + buf.size <= hi
                        assert buf.address % 64 == 0


@pytest.mark.parametrize("case", ["wrapped", "multi_column", "nulls", "indices", "huge_seq_length", "runtime_failure"])
def test_ineligible_or_failed_inputs_fall_back_cleanly(tmp_path, monkeypatch, case):
    monkeypatch.setenv(PACK_VECTOR_SINK, "1")
    documents = _make_documents(150, seed=9)
    strategy, seq_length = "bfd", _SEQ_LENGTH
    if case == "wrapped":
        strategy = "wrapped"
    elif case == "multi_column":
        documents = Dataset(
            pa.table(
                {
                    "input_ids": documents.data.table.column("input_ids"),
                    "labels": documents.data.table.column("input_ids"),
                }
            )
        )
    elif case == "nulls":
        documents = Dataset(pa.table({"input_ids": pa.array([[1, 2], None, [3]], type=pa.list_(pa.int32()))}))
    elif case == "indices":
        documents = documents.select(range(len(documents) - 1, -1, -1))
    elif case == "huge_seq_length":
        seq_length = 70_000
    elif case == "runtime_failure":
        monkeypatch.setattr(
            bake_pack_pool,
            "pack_documents_to_vector_sink",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )

    cache_vs = tmp_path / f"cache-vs-{case}"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache_vs))
    if case == "nulls":
        # Both vector sink (returns None) and TRL _pack_bfd reject null rows cleanly without crashing in C.
        res = vector_pack_sink.pack_documents_to_vector_sink(
            documents, seq_length, strategy, str(cache_vs), "t", 2, 1000
        )
        assert res is None
        return
    packed = pack_split(documents, seq_length, strategy, "train", 2)
    assert not any("-vsink-" in entry["filename"] for entry in packed.cache_files)
    assert not [name for name in os.listdir(cache_vs) if "-vsink-" in name]
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-map-{case}"))
    assert _packed(packed) == _packed(coordinated_pack(documents, seq_length, strategy, "train", 2))


def test_bake_pack_pool_with_vector_sink_skips_fork_and_hardlinks_output(tmp_path, monkeypatch):
    documents = _make_documents(2_200, seed=5)
    monkeypatch.setenv(PACK_VECTOR_SINK, "1")
    monkeypatch.setattr(
        bake_pack_pool,
        "_BakePackPool",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("forked pack pool should not start")),
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-vs"))
    with pack_pool_scope(2):
        assert pack_pool_holds_rows()
        assert find_pack_pool_allocator() is None
        packed = pack_split(documents, _SEQ_LENGTH, "bfd", "train", 2)
        assert all("-vsink-" in entry["filename"] for entry in packed.cache_files)
        save_dir = tmp_path / "saved"
        save_dataset_dict(DatasetDict({"train": packed}), str(save_dir))
    assert not pack_pool_holds_rows()
    reloaded = load_from_disk(str(save_dir))["train"]
    monkeypatch.delenv(PACK_VECTOR_SINK)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-ref"))
    expected = coordinated_pack(documents, _SEQ_LENGTH, "bfd", "train", 2)
    assert _packed(reloaded) == _packed(expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
