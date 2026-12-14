#!/usr/bin/env python
"""The bake's input read straight from a local parquet file into memory: its rows and features as datasets' parquet
builder gives them, a key every rank and run computes alike, a refusal of what it does not cover, and its rows written
to a file before any multi-process map, so no worker gets the table pickled."""

import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset

from halo.data.pipeline import coordinated_map
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR, stamp_cache_key
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import loading
from halo.data.sources.loading import load_dataset_from_source, load_parquet_in_memory
from halo.model_loading.tokenizer_backend import encode_texts
from tests.common.gloo import run_gloo_ranks
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer
from tests.cpu.word_level_tokenizer import build_word_level_tokenizer

_TEXTS = [f"w{n % 13} w{n % 7} said: it's {n} times naïve — “yes”" for n in range(600)] + ["", None]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _write_source(directory: Path) -> str:
    path = str(directory / "source.parquet")
    table = pa.table({"text": _TEXTS, "score": [n / 3 for n in range(len(_TEXTS))], "id": list(range(len(_TEXTS)))})
    pq.write_table(table, path)
    return path


def test_a_parquet_file_read_in_memory_holds_the_rows_and_features_the_builder_gives(tmp_path):
    path = _write_source(tmp_path)
    direct, built = load_parquet_in_memory(path)["train"], load_dataset_from_source(path)["train"]
    assert direct.features == built.features and direct.with_format("arrow")[:] == built.with_format("arrow")[:]
    assert not direct.cache_files and getattr(direct, CACHE_KEY_ATTR) == f"parquet_{direct._fingerprint}"
    assert direct.split == built.split == "train"
    assert load_parquet_in_memory(path)["train"]._fingerprint == direct._fingerprint
    os.utime(path, ns=(1, 1))
    assert load_parquet_in_memory(path)["train"]._fingerprint != direct._fingerprint


def test_what_the_in_memory_read_does_not_cover_takes_the_builder(tmp_path):
    nested = str(tmp_path / "nested.parquet")
    pq.write_table(pa.table({"text": ["a"], "tags": [["x"]]}), nested)
    assert load_parquet_in_memory(nested) is None
    assert load_parquet_in_memory(str(tmp_path / "absent.parquet")) is None
    assert load_parquet_in_memory("org/dataset") is None


def test_the_in_memory_read_takes_a_file_up_to_a_quarter_of_the_memory_available(tmp_path, monkeypatch):
    path = _write_source(tmp_path)
    metadata = pq.read_metadata(path)
    uncompressed = sum(metadata.row_group(group).total_byte_size for group in range(metadata.num_row_groups))
    for available, taken in [(4 * uncompressed, True), (4 * uncompressed - 1, False), (None, True)]:
        monkeypatch.setattr(loading, "available_memory_bytes", lambda available=available: available)
        assert (load_parquet_in_memory(path) is not None) == taken, available


def test_a_file_whose_strings_decode_past_the_memory_share_loads_through_datasets(tmp_path, monkeypatch):
    # One 10 kB string a thousand times: a dictionary page of one entry, about 19 kB on disk, 10 MB decoded.
    path = str(tmp_path / "repeated.parquet")
    pq.write_table(pa.table({"text": ["x" * 10_000] * 1000, "id": list(range(1000))}), path)
    monkeypatch.setattr(loading, "available_memory_bytes", lambda: 4 << 20)
    assert load_parquet_in_memory(path) is None
    monkeypatch.setattr(loading, "available_memory_bytes", lambda: None)
    in_memory = load_parquet_in_memory(path)["train"].with_format("arrow")[:]
    assert in_memory == load_dataset_from_source(path)["train"].with_format("arrow")[:]


def test_a_multi_process_map_reads_a_large_in_memory_table_from_a_file_with_its_stamp(monkeypatch):
    source = Dataset.from_dict({"text": ["a", "b", "c"], "n": [1, 2, 3]})
    stamp_cache_key(source, "stamp")
    assert coordinated_map.file_backed(source, 2) is source
    monkeypatch.setattr(coordinated_map, "_IN_MEMORY_MAP_BYTES", 0)
    assert coordinated_map.file_backed(source, 1) is source
    backed = coordinated_map.file_backed(source, 2)
    assert backed.cache_files and getattr(backed, CACHE_KEY_ATTR) == "stamp"
    assert backed.with_format("arrow")[:] == source.with_format("arrow")[:] and backed.features == source.features
    assert coordinated_map.file_backed(source.select([2, 0]), 2)["text"] == ["c", "a"]


def test_a_tokenizer_without_the_c_encoder_bakes_the_in_memory_rows_as_the_builders(tmp_path, monkeypatch):
    path = _write_source(tmp_path)
    tokenizer = build_word_level_tokenizer([f"w{n}" for n in range(13)])
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=8, num_proc=2)
    built = tokenize_dataset(load_dataset_from_source(path)["train"], tokenizer, config).with_format("arrow")[:]
    monkeypatch.setattr(coordinated_map, "_IN_MEMORY_MAP_BYTES", 0)
    direct = tokenize_dataset(load_parquet_in_memory(path)["train"], tokenizer, config).with_format("arrow")[:]
    assert direct == built
    assert any(name.startswith("in-memory-") for name in os.listdir(tmp_path / "hf_datasets"))


def _bake_on_rank(rank: int, out: str) -> None:
    baked_here = []
    bake = tokenization.bake_text_rows
    tokenization.bake_text_rows = lambda *args, **kwargs: baked_here.append(rank) or bake(*args, **kwargs)
    source = load_parquet_in_memory(str(Path(out, "source.parquet")))["train"]
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=2)
    baked = tokenize_dataset(source, load_cached_tokenizer(QWEN3_0_6B), config)
    record = {
        "rows": list(baked["input_ids"]),
        "baked": len(baked_here),
        "source": getattr(source, CACHE_KEY_ATTR),
        "stamp": getattr(baked, CACHE_KEY_ATTR),
        "files": [entry["filename"] for entry in baked.cache_files],
    }
    Path(out, f"rank-{rank}.json").write_text(json.dumps(record))


def test_rank_zero_bakes_the_in_memory_rows_and_the_other_rank_reads_the_same_cache(tmp_path):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    _write_source(tmp_path)
    env = {"ACCELERATE_USE_CPU": "1", "HF_DATASETS_CACHE": str(tmp_path / "shared")}
    run_gloo_ranks(_bake_on_rank, 2, str(tmp_path), env=env)
    first, second = (json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2))
    expected = [ids[:15] + [tokenizer.eos_token_id] for ids in encode_texts(tokenizer, [t for t in _TEXTS if t])]
    assert first["rows"] == expected and (first["baked"], second["baked"]) == (1, 0)
    assert {key: first[key] for key in ("rows", "source", "stamp", "files")} == {
        key: second[key] for key in ("rows", "source", "stamp", "files")
    }


def test_column_pruning_skips_unused_columns_and_keeps_guard_sensitive_schemas(tmp_path):
    path = _write_source(tmp_path)
    full = load_parquet_in_memory(path)["train"]
    pruned = load_parquet_in_memory(path, columns=("text",))["train"]
    assert pruned.column_names == ["text"]
    assert pruned["text"] == full["text"]
    assert pruned._fingerprint != full._fingerprint

    # Guard-sensitive schemas (VLM image or output-shadowing columns) are never pruned.
    for extra in ("images", "input_ids"):
        guarded = str(tmp_path / f"guarded-{extra}.parquet")
        pq.write_table(pa.table({"text": ["a", "b"], extra: ["x", "y"]}), guarded)
        loaded = load_parquet_in_memory(guarded, columns=("text",))["train"]
        assert sorted(loaded.column_names) == sorted(["text", extra])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
