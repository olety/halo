"""The ten module-level switches for Halo's CPU data-preparation and tokenization fast paths: each reads on by
default via ``env_flag(NAME, default=True)``, disables its module cleanly when set false, and a bake with every switch
off gives identical rows to a bake with all switches on."""

import gc
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict

from halo import env
from halo.data.pipeline import bake_pack_pool, linked_save
from halo.data.pipeline.coordinated_map import scratch_dataset_maps
from halo.data.preprocessed import preparation, prepare_dataset_tool, tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import parquet_strings
from halo.data.sources.loading import load_dataset_from_source, load_parquet_in_memory
from halo.env import env_flag
from halo.model_loading import bpe_model_json, byte_level_bpe, gemma_spm_bpe, lazy_tokenizer
from halo.model_loading.bpe_model_json import parse_bpe_model
from halo.model_loading.byte_level_bpe import resolve_byte_level_bpe_encoder
from halo.model_loading.gc_pause import cyclic_gc_paused
from halo.model_loading.lazy_tokenizer import is_lazy_byte_level_bpe_tokenizer
from tests.common.models import GEMMA4_26B_A4B, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer
from tests.cpu.word_level_tokenizer import build_word_level_tokenizer

_SWITCHES = (
    env.PARQUET_IN_MEMORY,
    env.PARQUET_C_DECODER,
    env.GC_PAUSE,
    env.LAZY_TOKENIZER,
    env.BPE_MODEL_JSON,
    env.BYTE_LEVEL_BPE,
    env.GEMMA_SPM_BPE,
    env.TEXT_BAKE_ONE_CALL,
    env.ARTIFACT_HARDLINKS,
    env.PACK_POOL,
)
_TEXTS = [f"w{n % 13} said: it's {n} times naïve — “yes” 中文 {'x' * (n % 40)}" for n in range(300)] + ["", None]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    before = dict(os.environ)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    for switch in _SWITCHES:
        monkeypatch.delenv(switch, raising=False)
    yield
    for name in [name for name in os.environ if name not in before]:
        del os.environ[name]
    for name, value in before.items():
        if os.environ.get(name) != value:
            os.environ[name] = value


def _off(monkeypatch, *switches: str) -> None:
    for switch in switches:
        monkeypatch.setenv(switch, "0")


def _never(*_args, **_kwargs):
    raise AssertionError("a switched-off fast path ran")


def _source(tmp_path) -> str:
    path = str(tmp_path / "source.parquet")
    pq.write_table(pa.table({"text": _TEXTS, "id": list(range(len(_TEXTS)))}), path)
    return path


@pytest.mark.parametrize("switch", _SWITCHES)
def test_a_switch_is_on_unless_its_variable_reads_false(switch, monkeypatch):
    assert env_flag(switch, default=True)
    for value, on in (("1", True), ("true", True), ("on", True), ("0", False), ("false", False), ("off", False)):
        monkeypatch.setenv(switch, value)
        assert env_flag(switch, default=True) is on, value


def test_parquet_in_memory_off_loads_through_the_builder(tmp_path, monkeypatch):
    path = _source(tmp_path)
    assert load_parquet_in_memory(path) is not None
    _off(monkeypatch, env.PARQUET_IN_MEMORY)
    assert load_parquet_in_memory(path) is None


def test_parquet_c_decoder_off_reads_with_pyarrow_and_compiles_nothing(tmp_path, monkeypatch):
    path = _source(tmp_path)
    _off(monkeypatch, env.PARQUET_C_DECODER)
    monkeypatch.setattr(parquet_strings, "start_c_library_compile", _never)
    assert parquet_strings.start_parquet_strings_build() is None
    assert parquet_strings.read_parquet_table(path, threads=2).equals(pq.read_table(path, memory_map=True))


def test_column_pruning_is_default_on_for_text_bakes(tmp_path):
    path = _source(tmp_path)
    build_word_level_tokenizer(["a", "b"]).save_pretrained(tmp_path / "tok")
    config = PreprocessingConfig(model_name_or_path=str(tmp_path / "tok"), mode="text", text_field="text")
    args = prepare_dataset_tool.PrepareDatasetArguments(input=path, output=str(tmp_path / "out"))
    try:
        prepare_dataset_tool.load_tokenizer(config)
        pruned = prepare_dataset_tool.load_input_dataset(args)["train"]
        assert pruned.column_names == ["text"]
    finally:
        byte_level_bpe.join_byte_level_bpe_prebuilds()
        gc.unfreeze()


def test_gc_pause_off_keeps_the_collector_on_inside_the_block(monkeypatch):
    gc.enable()
    _off(monkeypatch, env.GC_PAUSE)
    with cyclic_gc_paused():
        assert gc.isenabled()
    assert gc.isenabled()


def test_lazy_tokenizer_off_loads_the_stock_tokenizer(tmp_path, monkeypatch):
    load_cached_tokenizer(QWEN3_0_6B).save_pretrained(tmp_path)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", text_field="text")
    _off(monkeypatch, env.LAZY_TOKENIZER)
    monkeypatch.setattr(lazy_tokenizer, "LazyByteLevelBpeTokenizer", _never)
    try:
        assert not is_lazy_byte_level_bpe_tokenizer(prepare_dataset_tool.load_tokenizer(config))
    finally:
        byte_level_bpe.join_byte_level_bpe_prebuilds()
        gc.unfreeze()


def test_bpe_model_json_off_reads_the_model_with_json_loads(monkeypatch):
    serialized = load_cached_tokenizer(QWEN3_0_6B).backend_tokenizer.to_str()
    expected = parse_bpe_model(serialized, 2)
    _off(monkeypatch, env.BPE_MODEL_JSON)
    monkeypatch.setattr(bpe_model_json, "start_bpe_model_json_compile", _never)
    read = parse_bpe_model(serialized, 2)
    for field in ("names", "name_offsets", "code_points", "code_point_offsets", "ids", "merges"):
        assert np.array_equal(getattr(read, field), getattr(expected, field)), field


def test_byte_level_bpe_off_tokenizes_with_the_backend_and_compiles_nothing(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    assert resolve_byte_level_bpe_encoder(tokenizer) is not None
    _off(monkeypatch, env.BYTE_LEVEL_BPE)
    assert resolve_byte_level_bpe_encoder(tokenizer) is None
    tokenizer.save_pretrained(tmp_path)
    monkeypatch.setattr(byte_level_bpe, "start_byte_level_bpe_compile", _never)
    monkeypatch.setattr(byte_level_bpe, "start_bpe_model_json_compile", _never)
    byte_level_bpe.start_byte_level_bpe_compile_for(str(tmp_path))


def test_gemma_spm_bpe_off_tokenizes_with_the_backend_and_compiles_nothing(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B)
    _off(monkeypatch, env.GEMMA_SPM_BPE)
    assert resolve_byte_level_bpe_encoder(tokenizer) is None
    tokenizer.backend_tokenizer.save(str(tmp_path / "tokenizer.json"))
    monkeypatch.setattr(gemma_spm_bpe, "start_gemma_spm_compile", _never)
    assert not gemma_spm_bpe.start_gemma_spm_compile_for(tmp_path / "tokenizer.json")


def test_both_encoders_off_read_no_model(monkeypatch):
    _off(monkeypatch, env.BYTE_LEVEL_BPE, env.GEMMA_SPM_BPE)
    monkeypatch.setattr(byte_level_bpe, "parse_bpe_model", _never)
    assert resolve_byte_level_bpe_encoder(build_word_level_tokenizer(["a"])) is None


def test_artifact_hardlinks_off_saves_without_linking(tmp_path, monkeypatch):
    source = Dataset.from_dict({"input_ids": [[1, 2], [3]]})
    source.save_to_disk(str(tmp_path / "src"))
    loaded = Dataset.load_from_disk(str(tmp_path / "src"))
    _off(monkeypatch, env.ARTIFACT_HARDLINKS)
    monkeypatch.setattr(linked_save, "save_to_disk_by_link", _never)
    linked_save.save_dataset_dict(DatasetDict({"train": loaded}), str(tmp_path / "dst"))
    assert DatasetDict.load_from_disk(str(tmp_path / "dst"))["train"]["input_ids"] == [[1, 2], [3]]


def test_pack_pool_off_starts_no_pool(monkeypatch):
    _off(monkeypatch, env.PACK_POOL)
    monkeypatch.setattr(bake_pack_pool, "_BakePackPool", _never)
    monkeypatch.setattr(bake_pack_pool.threading, "active_count", lambda: 1)
    with bake_pack_pool.bake_pack_pool(4):
        assert bake_pack_pool._pool is None


def _bake(path: str, tokenizer, cache, monkeypatch) -> list[list[int]]:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=2)
    source = (load_parquet_in_memory(path) or load_dataset_from_source(path))["train"]
    return list(tokenize_dataset(source, tokenizer, config)["input_ids"])


def test_text_bake_one_call_off_bakes_per_row(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    path = _source(tmp_path)
    one_call = _bake(path, tokenizer, tmp_path / "cache-on", monkeypatch)
    _off(monkeypatch, env.TEXT_BAKE_ONE_CALL)
    monkeypatch.setattr(tokenization, "_bake_in_one_call", _never)
    assert _bake(path, tokenizer, tmp_path / "cache-off", monkeypatch) == one_call


@pytest.mark.parametrize("model", [QWEN3_0_6B, GEMMA4_26B_A4B])
def test_a_bake_with_every_switch_off_gives_the_rows_of_one_with_all_on(model, tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(model)
    path = _source(tmp_path)
    on = _bake(path, tokenizer, tmp_path / "cache-on", monkeypatch)
    _off(monkeypatch, *_SWITCHES)
    off = _bake(path, tokenizer, tmp_path / "cache-off", monkeypatch)
    assert on == off and len(on) > 0


def test_scratch_scope_holds_rows_in_memory_and_keyed_bake_writes_files(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    path = _source(tmp_path)
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=2)
    source = (load_parquet_in_memory(path) or load_dataset_from_source(path))["train"]
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        held = tokenize_dataset(source, tokenizer, config)
        assert not held.cache_files
        written = tokenize_dataset(source, tokenizer, config, keep_rows_in_memory=False)
        assert written.cache_files and list(held["input_ids"]) == list(written["input_ids"])
    assert tokenize_dataset(source, tokenizer, config).cache_files


def test_the_bake_keeps_its_tokenized_rows_in_files(monkeypatch):
    seen = []
    monkeypatch.setattr(preparation, "tokenize_dataset", lambda rows, *args, **kwargs: seen.append(kwargs) or rows)
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text")
    preparation._tokenize_splits({"train": Dataset.from_dict({"text": ["a b"]})}, None, config, None)
    assert [kwargs["keep_rows_in_memory"] for kwargs in seen] == [False]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
