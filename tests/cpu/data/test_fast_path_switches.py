"""The data preparation's fast-path switches (``fast_path_on``): each reads on unless its variable is false, and off,
its method gives way to the path it replaced; a bake with every switch off gives the rows a bake with all on gives."""

import concurrent.futures
import gc
import logging
import os
import subprocess
import threading

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset

from halo import env
from halo.data.pipeline import coordinated_map
from halo.data.pipeline.coordinated_map import scratch_dataset_maps
from halo.data.pipeline.map_cache_key import kwargs_fingerprint
from halo.data.preprocessed import preparation, prepare_dataset_tool, tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import parquet_strings
from halo.data.sources.loading import load_dataset_from_source, load_parquet_in_memory
from halo.env import FAST_PATH_SWITCHES, fast_path_on
from halo.model_loading import bpe_model_json, byte_level_bpe, gemma_spm_bpe, lazy_tokenizer, tokenizer_backend
from halo.model_loading.bpe_model_json import parse_bpe_model
from halo.model_loading.byte_level_bpe import resolve_byte_level_bpe_encoder
from halo.model_loading.gc_pause import cyclic_gc_paused
from halo.model_loading.lazy_tokenizer import is_lazy_byte_level_bpe_tokenizer
from halo.model_loading.tokenizer_backend import encode_texts
from tests.common.models import GEMMA4_26B_A4B, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer
from tests.cpu.word_level_tokenizer import build_word_level_tokenizer

_TEXTS = [f"w{n % 13} said: it's {n} times naïve — “yes” 中文 {'x' * (n % 40)}" for n in range(300)] + ["", None]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    before = dict(os.environ)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    monkeypatch.setattr(env, "_switched_off", set())
    for switch in FAST_PATH_SWITCHES:
        monkeypatch.delenv(switch, raising=False)
    monkeypatch.delenv(env.PARQUET_DIRECT_DECODE, raising=False)
    yield
    _restore_environ(before)


def _restore_environ(before: dict[str, str]) -> None:
    """``os.environ`` as it was in ``before``. A multi-process ``Dataset.map`` assigns ``os.environ`` a deep copy it took
    when it began, so a switch a test turned off before a bake would outlive monkeypatch's undo, which edits the object
    it patched, and read off for every later test in the process."""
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


@pytest.mark.parametrize("switch", FAST_PATH_SWITCHES)
def test_a_switch_is_on_unless_its_variable_reads_false(switch, monkeypatch):
    assert fast_path_on(switch)
    for value, on in (("1", True), ("true", True), ("on", True), ("0", False), ("false", False), ("off", False)):
        monkeypatch.setenv(switch, value)
        assert fast_path_on(switch) is on, value


def test_a_name_that_is_no_switch_is_refused():
    with pytest.raises(ValueError, match="not a fast-path switch"):
        fast_path_on("HALO_DATASET_NUM_PROC")


def test_a_switch_read_off_is_logged_once(monkeypatch, caplog):
    _off(monkeypatch, env.GC_PAUSE)
    with caplog.at_level(logging.INFO, logger=env.__name__):
        assert not fast_path_on(env.GC_PAUSE) and not fast_path_on(env.GC_PAUSE)
    assert [record.getMessage() for record in caplog.records] == [
        f"{env.GC_PAUSE} is off: its fast path gives way to the path it replaced."
    ]


def test_parquet_in_memory_off_loads_through_the_builder(tmp_path, monkeypatch):
    path = _source(tmp_path)
    assert load_parquet_in_memory(path) is not None
    _off(monkeypatch, env.PARQUET_IN_MEMORY)
    assert load_parquet_in_memory(path) is None


def test_parquet_c_decoder_off_reads_with_pyarrow_and_compiles_nothing(tmp_path, monkeypatch):
    path = _source(tmp_path)
    _off(monkeypatch, env.PARQUET_C_DECODER)
    monkeypatch.setattr(parquet_strings, "_build", None)
    monkeypatch.setattr(parquet_strings, "_compiled_library", _never)
    parquet_strings.start_parquet_strings_build()
    table = parquet_strings.read_parquet_table(path, threads=2)
    assert parquet_strings._build is None
    assert table.equals(pq.read_table(path, memory_map=True))


def test_gc_pause_off_keeps_the_collector_on_inside_the_block(monkeypatch):
    gc.enable()
    _off(monkeypatch, env.GC_PAUSE)
    with cyclic_gc_paused():
        assert gc.isenabled()
    assert gc.isenabled()


def test_load_tokenizer_with_early_compile_and_freeze_off_starts_no_compile_and_freezes_nothing(tmp_path, monkeypatch):
    build_word_level_tokenizer(["a", "b"]).save_pretrained(tmp_path)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", text_field="text")
    _off(monkeypatch, env.ENCODER_EARLY_COMPILE, env.GC_FREEZE)
    monkeypatch.setattr(prepare_dataset_tool, "start_byte_level_bpe_compile_for", _never)
    monkeypatch.setattr(prepare_dataset_tool, "start_gemma_spm_compile_for", _never)
    frozen = gc.get_freeze_count()
    try:
        tokenizer = prepare_dataset_tool.load_tokenizer(config)
        assert gc.get_freeze_count() == frozen
        assert tokenizer("a b", add_special_tokens=False)["input_ids"] == [2, 3]
    finally:
        byte_level_bpe.join_byte_level_bpe_prebuilds()
        gc.unfreeze()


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


def _compile_plan(monkeypatch) -> tuple[bool, int, str, list[str]]:
    """Whether the encoder compiles in units, the JSON reader's units, the JSON reader's level, and the optimization
    level(s) of the parquet decoder's compile command(s)."""
    started, commands = [], []

    def refused_run(command, **kwargs):
        commands.append(command)
        raise subprocess.CalledProcessError(1, command)

    def refused_compiles(batch):
        batch = list(batch)
        commands.extend(batch)
        raise subprocess.CalledProcessError(1, batch[0])

    monkeypatch.setattr(byte_level_bpe, "start_c_library_compile", lambda *args: started.append(args))
    monkeypatch.setattr(bpe_model_json, "start_c_library_compile", lambda *args: started.append(args))
    monkeypatch.setattr(parquet_strings.subprocess, "run", refused_run)
    monkeypatch.setattr(parquet_strings, "_run_compiles", refused_compiles)
    monkeypatch.setattr(parquet_strings, "_build", None)
    byte_level_bpe.start_byte_level_bpe_compile("qwen2")
    bpe_model_json.start_bpe_model_json_compile()
    parquet_strings.start_parquet_strings_build()
    assert parquet_strings._build.result() is None
    return (
        bool(started[0][3]),
        len(started[1][3]) if len(started[1]) > 3 else 0,
        started[1][2][0],
        [command[1] for command in commands],
    )


def test_native_compile_units_off_compiles_the_encoder_and_reader_whole_and_the_reader_and_decoder_at_o2(monkeypatch):
    assert _compile_plan(monkeypatch) == (True, 4, "-O1", ["-O1"])
    monkeypatch.setenv(env.PARQUET_DIRECT_DECODE, "1")
    assert _compile_plan(monkeypatch) == (True, 4, "-O1", ["-O0", "-O0", "-O1", "-O1", "-O1"])
    _off(monkeypatch, env.NATIVE_COMPILE_UNITS)
    assert _compile_plan(monkeypatch) == (False, 0, "-O2", ["-O2"])
    monkeypatch.delenv(env.PARQUET_DIRECT_DECODE, raising=False)
    assert _compile_plan(monkeypatch) == (False, 0, "-O2", ["-O2"])


def test_parquet_direct_decode_is_off_by_default_and_prunes_columns_when_enabled(tmp_path, monkeypatch):
    path = _source(tmp_path)
    build_word_level_tokenizer(["a", "b"]).save_pretrained(tmp_path / "tok")
    config = PreprocessingConfig(model_name_or_path=str(tmp_path / "tok"), mode="text", text_field="text")
    args = prepare_dataset_tool.PrepareDatasetArguments(input=path, output=str(tmp_path / "out"))
    try:
        prepare_dataset_tool.load_tokenizer(config)
        default_ds = prepare_dataset_tool.load_input_dataset(args)["train"]
        assert sorted(default_ds.column_names) == ["id", "text"]
        monkeypatch.setenv(env.PARQUET_DIRECT_DECODE, "0")
        prepare_dataset_tool.load_tokenizer(config)
        off_ds = prepare_dataset_tool.load_input_dataset(args)["train"]
        assert sorted(off_ds.column_names) == ["id", "text"]
        monkeypatch.setenv(env.PARQUET_DIRECT_DECODE, "1")
        prepare_dataset_tool.load_tokenizer(config)
        pruned = prepare_dataset_tool.load_input_dataset(args)["train"]
        assert pruned.column_names == ["text"]
        assert default_ds["text"] == off_ds["text"] == pruned["text"]
    finally:
        byte_level_bpe.join_byte_level_bpe_prebuilds()
        gc.unfreeze()


def test_encoder_prebuild_off_starts_no_build_thread(monkeypatch):
    tokenizer = build_word_level_tokenizer(["a", "b"])
    assert byte_level_bpe.is_stock_fast_tokenizer(tokenizer)
    _off(monkeypatch, env.ENCODER_PREBUILD)
    monkeypatch.setattr(byte_level_bpe, "_Prebuild", _never)
    monkeypatch.setattr(byte_level_bpe, "start_bpe_model_json_compile", _never)
    byte_level_bpe.prebuild_byte_level_bpe_encoder(tokenizer)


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


def test_gemma_piece_cache_off_encodes_the_same_ids(monkeypatch):
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B)
    encoder = resolve_byte_level_bpe_encoder(tokenizer)
    assert encoder is not None
    column = pa.array([text for text in _TEXTS if text] * 4, pa.large_string())

    def encoded():
        pieces = encoder.encode_column(column, [tokenizer.eos_token_id], None, 2)
        return [np.concatenate(part) for part in zip(*pieces, strict=True)]

    cached = encoded()
    _off(monkeypatch, env.GEMMA_PIECE_CACHE)
    uncached = encoded()
    assert all(np.array_equal(a, b) for a, b in zip(cached, uncached, strict=True))


def test_gemma_pair_barriers_off_encodes_the_same_ids(monkeypatch):
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B)
    encoder = resolve_byte_level_bpe_encoder(tokenizer)
    assert encoder is not None
    column = pa.array([text for text in _TEXTS if text] * 4, pa.large_string())

    def encoded():
        pieces = encoder.encode_column(column, [tokenizer.eos_token_id], None, 2)
        return [np.concatenate(part) for part in zip(*pieces, strict=True)]

    fast = encoded()
    _off(monkeypatch, env.GEMMA_PAIR_BARRIERS)
    legacy = encoded()
    assert all(np.array_equal(a, b) for a, b in zip(fast, legacy, strict=True))


# Words of 9 bytes and more, each again and again: the shared long-word cache's hits, misses, a word past its 64 bytes,
# one that merges into many ids, and one with non-ASCII bytes; rows of 1 to 17 words, so a cap cuts some inside a word.
_LONG_WORDS = [
    "phosphorus",
    "Byzantine",
    "microorganisms",
    "osteoporosis",
    "deforestation",
    "internationalization",
    "qzxjvkwpfqzxjvkwpfqzxjvkwpf",
    "x" * 70,
    "naïveté-résumé",
    "wetlands",
]
_LONG_WORD_TEXTS = [" ".join(_LONG_WORDS[(n + k) % len(_LONG_WORDS)] for k in range(n % 17 + 1)) for n in range(400)]


@pytest.mark.parametrize("cap", [None, 7])
@pytest.mark.parametrize("threads", [1, 3, 16])
def test_byte_level_bpe_word_cache_off_encodes_the_same_ids(monkeypatch, threads, cap):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    encoder = resolve_byte_level_bpe_encoder(tokenizer)
    assert encoder is not None
    column = pa.array(_LONG_WORD_TEXTS * 4, pa.large_string())

    def encoded():
        pieces = encoder.encode_column(column, [tokenizer.eos_token_id], cap, threads)
        return [np.concatenate(part) for part in zip(*pieces, strict=True)]

    cached = encoded()
    _off(monkeypatch, env.BYTE_LEVEL_BPE_WORD_CACHE)
    uncached = encoded()
    assert all(np.array_equal(a, b) for a, b in zip(cached, uncached, strict=True))


def test_byte_level_bpe_nfc_check_off_leaves_a_flagged_row_to_python(monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    _off(monkeypatch, env.BYTE_LEVEL_BPE_NFC_CHECK)
    encoder = resolve_byte_level_bpe_encoder(tokenizer)
    calls = []
    normalize = byte_level_bpe._known_nfc
    monkeypatch.setattr(byte_level_bpe, "_known_nfc", lambda text: calls.append(text) or normalize(text))
    pieces = encoder.encode_column(pa.array(["नमस्ते दुनिया", "plain"], pa.large_string()), [], None, 1)
    assert np.concatenate([ids for ids, _ in pieces]).tolist() == sum(
        encode_texts(tokenizer, ["नमस्ते दुनिया", "plain"]), []
    )
    assert calls == ["नमस्ते दुनिया"]


def test_bpe_model_json_off_reads_the_model_with_json_loads(monkeypatch):
    serialized = load_cached_tokenizer(QWEN3_0_6B).backend_tokenizer.to_str()
    expected = parse_bpe_model(serialized, 2)
    _off(monkeypatch, env.BPE_MODEL_JSON)
    monkeypatch.setattr(bpe_model_json, "start_bpe_model_json_compile", _never)
    read = parse_bpe_model(serialized, 2)
    for field in ("names", "name_offsets", "code_points", "code_point_offsets", "ids", "merges"):
        assert np.array_equal(getattr(read, field), getattr(expected, field)), field


def test_tokenizer_signer_process_off_signs_in_this_process(monkeypatch):
    _off(monkeypatch, env.TOKENIZER_SIGNER_PROCESS)
    monkeypatch.setattr(tokenizer_backend, "run_on_persistent_thread", _never)
    future = tokenizer_backend.request_content_signature("{}")
    assert future.done() and future.result() is None


def _bake(path: str, tokenizer, cache, monkeypatch) -> list[list[int]]:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=2)
    source = (load_parquet_in_memory(path) or load_dataset_from_source(path))["train"]
    return list(tokenize_dataset(source, tokenizer, config)["input_ids"])


@pytest.mark.parametrize("model", [QWEN3_0_6B, GEMMA4_26B_A4B])
def test_a_bake_with_every_switch_off_gives_the_rows_of_one_with_all_on(model, tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(model)
    path = _source(tmp_path)
    on = _bake(path, tokenizer, tmp_path / "cache-on", monkeypatch)
    _off(monkeypatch, *FAST_PATH_SWITCHES)
    off = _bake(path, tokenizer, tmp_path / "cache-off", monkeypatch)
    assert on == off and len(on) > 0


def _transform_shards(monkeypatch) -> list[int]:
    shards = []
    transform = tokenization.coordinated_dataset_transform
    monkeypatch.setattr(
        tokenization,
        "coordinated_dataset_transform",
        lambda *args, **kwargs: shards.append(kwargs["write_shards"]) or transform(*args, **kwargs),
    )
    return shards


def test_text_batch_map_off_bakes_per_row_without_a_c_encoder(tmp_path, monkeypatch):
    tokenizer = build_word_level_tokenizer([f"w{n}" for n in range(13)])
    path = _source(tmp_path)
    batched = _bake(path, tokenizer, tmp_path / "cache-on", monkeypatch)
    _off(monkeypatch, env.TEXT_BATCH_MAP)
    monkeypatch.setattr(tokenization, "resolve_byte_level_bpe_encoder", _never)
    assert _bake(path, tokenizer, tmp_path / "cache-off", monkeypatch) == batched


def test_text_bake_one_call_off_bakes_through_the_batch_map(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    path = _source(tmp_path)
    shards = _transform_shards(monkeypatch)
    one_call = _bake(path, tokenizer, tmp_path / "cache-on", monkeypatch)
    assert shards == [2]
    _off(monkeypatch, env.TEXT_BAKE_ONE_CALL)
    monkeypatch.setattr(tokenization, "_bake_in_one_call", _never)
    assert _bake(path, tokenizer, tmp_path / "cache-off", monkeypatch) == one_call


def test_bake_write_shards_off_writes_the_one_call_bake_as_one_file(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    path = _source(tmp_path)
    shards = _transform_shards(monkeypatch)
    sharded = _bake(path, tokenizer, tmp_path / "cache-on", monkeypatch)
    _off(monkeypatch, env.BAKE_WRITE_SHARDS)
    assert _bake(path, tokenizer, tmp_path / "cache-off", monkeypatch) == sharded
    assert shards == [2, 1]


def _transform_extras(monkeypatch) -> list:
    extras = []
    transform = tokenization.coordinated_dataset_transform
    monkeypatch.setattr(
        tokenization,
        "coordinated_dataset_transform",
        lambda *args, **kwargs: (
            extras.append(args[3]() if callable(args[3]) else args[3]) or transform(*args, **kwargs)
        ),
    )
    return extras


def test_early_cache_key_off_takes_the_same_key_on_the_preparing_thread(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    path = _source(tmp_path)
    extras = _transform_extras(monkeypatch)
    early = _bake(path, tokenizer, tmp_path / "cache-on", monkeypatch)
    _off(monkeypatch, env.EARLY_CACHE_KEY)
    monkeypatch.setattr(tokenization, "_EarlyCacheKey", _never)
    assert _bake(path, tokenizer, tmp_path / "cache-off", monkeypatch) == early
    taken_early, taken_after = extras
    assert isinstance(taken_early, str) and isinstance(taken_after, dict)
    assert taken_early == kwargs_fingerprint(taken_after)


def test_an_early_key_taken_before_the_lazy_tokenizer_loaded_is_taken_again_once_it_has(tmp_path, monkeypatch):
    """The key's tokenizer term changes when a lazy tokenizer loads: a fingerprint taken before is not used after."""
    load_cached_tokenizer(QWEN3_0_6B).save_pretrained(tmp_path)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", text_field="text")
    try:
        tokenizer = prepare_dataset_tool.load_tokenizer(config)
        assert lazy_tokenizer.is_unmaterialized_lazy_tokenizer(tokenizer)
        early = tokenization._EarlyCacheKey(tokenizer, config)
        early.join()
        assert early.fingerprint() == kwargs_fingerprint(tokenization._one_call_key_extras(tokenizer, config))
        assert tokenizer.backend_tokenizer is not None  # loads the stock tokenizer
        assert not lazy_tokenizer.is_unmaterialized_lazy_tokenizer(tokenizer)
        assert early.fingerprint() == kwargs_fingerprint(tokenization._one_call_key_extras(tokenizer, config))
    finally:
        byte_level_bpe.join_byte_level_bpe_prebuilds()
        gc.unfreeze()


def test_a_transform_takes_a_key_except_in_a_single_process_scratch_scope(tmp_path, monkeypatch):
    assert coordinated_map.transform_takes_key()
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        assert not coordinated_map.transform_takes_key()
        _off(monkeypatch, env.UNKEYED_SCRATCH_TRANSFORMS)
        assert coordinated_map.transform_takes_key()


def _bake_in_scratch(path: str, tokenizer, scratch) -> list[list[int]]:
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=2)
    source = (load_parquet_in_memory(path) or load_dataset_from_source(path))["train"]
    with scratch_dataset_maps(str(scratch)):
        return list(tokenize_dataset(source, tokenizer, config)["input_ids"])


def test_unkeyed_scratch_transforms_off_keys_the_one_call_bake_inside_a_scratch_scope(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    path = _source(tmp_path)
    extras, early_key = tokenization._one_call_key_extras, tokenization._EarlyCacheKey
    monkeypatch.setattr(tokenization, "_one_call_key_extras", _never)
    monkeypatch.setattr(tokenization, "_EarlyCacheKey", _never)
    unkeyed = _bake_in_scratch(path, tokenizer, tmp_path / "scratch-on")
    taken = []
    monkeypatch.setattr(tokenization, "_one_call_key_extras", lambda *args: taken.append(1) or extras(*args))
    monkeypatch.setattr(tokenization, "_EarlyCacheKey", early_key)
    _off(monkeypatch, env.UNKEYED_SCRATCH_TRANSFORMS)
    assert _bake_in_scratch(path, tokenizer, tmp_path / "scratch-off") == unkeyed and taken


def _scratch_bake(path: str, tokenizer, scratch, **kwargs) -> tuple:
    """The bake's rows, features and format inside a scratch scope, and whether they were held unwritten."""
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=2)
    source = (load_parquet_in_memory(path) or load_dataset_from_source(path))["train"]
    with scratch_dataset_maps(str(scratch)):
        tokenized = tokenize_dataset(source, tokenizer, config, **kwargs)
        return (list(tokenized["input_ids"]), tokenized.features, tokenized.format), not tokenized.cache_files


def test_scratch_transform_in_memory_holds_the_one_call_bake_unwritten_where_it_may(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    path = _source(tmp_path)
    held, unwritten = _scratch_bake(path, tokenizer, tmp_path / "scratch-held")
    assert unwritten
    assert _scratch_bake(path, tokenizer, tmp_path / "scratch-files", keep_rows_in_memory=False) == (held, False)
    monkeypatch.setattr(coordinated_map, "available_memory_bytes", lambda: 4 * 1024)
    assert _scratch_bake(path, tokenizer, tmp_path / "scratch-small") == (held, False)
    monkeypatch.setattr(coordinated_map, "available_memory_bytes", lambda: None)
    assert _scratch_bake(path, tokenizer, tmp_path / "scratch-unknown") == (held, False)


def test_scratch_transform_in_memory_off_writes_the_one_call_bake_and_reads_it_back(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    path = _source(tmp_path)
    held, unwritten = _scratch_bake(path, tokenizer, tmp_path / "scratch-on")
    _off(monkeypatch, env.SCRATCH_TRANSFORM_IN_MEMORY)
    assert unwritten and _scratch_bake(path, tokenizer, tmp_path / "scratch-off") == (held, False)


def test_a_keyed_bake_is_never_held_in_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=2)
    source = (load_parquet_in_memory(_source(tmp_path)) or load_dataset_from_source(_source(tmp_path)))["train"]
    assert tokenize_dataset(source, load_cached_tokenizer(QWEN3_0_6B), config).cache_files


def test_the_bake_keeps_its_tokenized_rows_in_files(monkeypatch):
    seen = []
    monkeypatch.setattr(preparation, "tokenize_dataset", lambda rows, *args, **kwargs: seen.append(kwargs) or rows)
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text")
    preparation._tokenize_splits({"train": Dataset.from_dict({"text": ["a b"]})}, None, config, None)
    assert [kwargs["keep_rows_in_memory"] for kwargs in seen] == [False]


def _same_row(row: dict) -> dict:
    return row


def test_a_switch_turned_off_around_a_multi_process_map_reads_on_once_the_environment_is_restored():
    before = dict(os.environ)
    with pytest.MonkeyPatch.context() as patch:
        _off(patch, env.TEXT_BAKE_ONE_CALL)
        Dataset.from_dict({"n": list(range(8))}).map(_same_row, num_proc=2)
    _restore_environ(before)
    assert env.TEXT_BAKE_ONE_CALL not in os.environ and fast_path_on(env.TEXT_BAKE_ONE_CALL)


def _signing_held_until(monkeypatch, release: threading.Event) -> None:
    """Every content signature the signing process is asked for answers once ``release`` is set (or after 30 s)."""

    def held(serialized: str) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        threading.Thread(target=lambda: (release.wait(30), future.set_result(None)), daemon=True).start()
        return future

    monkeypatch.setattr(byte_level_bpe, "request_content_signature", held)


def _bake_in_scratch_with_a_signing_prebuild(path: str, scratch, monkeypatch) -> tuple[list[list[int]], list[bool]]:
    """The rows of a scratch-scope bake whose encoder was prebuilt, and for each bake call whether it began while the
    prebuild's signing ran."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    release = threading.Event()
    _signing_held_until(monkeypatch, release)
    timer = threading.Timer(10.0, release.set)
    timer.start()
    began_while_signing = []
    bake = tokenization.bake_text_rows

    def recorded(*args, **kwargs):
        began_while_signing.append(not release.is_set())
        release.set()
        return bake(*args, **kwargs)

    monkeypatch.setattr(tokenization, "bake_text_rows", recorded)
    try:
        byte_level_bpe.prebuild_byte_level_bpe_encoder(tokenizer)
        rows = _bake_in_scratch(path, tokenizer, scratch)
        assert not byte_level_bpe._prebuilds and not byte_level_bpe._signing_prebuilds
    finally:
        timer.cancel()
        release.set()
        byte_level_bpe.join_byte_level_bpe_prebuilds()
    return rows, began_while_signing


def test_unkeyed_scratch_transforms_bake_while_the_prebuild_signs_and_join_it_after(tmp_path, monkeypatch):
    path = _source(tmp_path)
    unkeyed, began_while_signing = _bake_in_scratch_with_a_signing_prebuild(path, tmp_path / "on", monkeypatch)
    assert began_while_signing == [True]  # one bake, begun while the signing was held
    _off(monkeypatch, env.UNKEYED_SCRATCH_TRANSFORMS)
    keyed, began_while_signing = _bake_in_scratch_with_a_signing_prebuild(path, tmp_path / "off", monkeypatch)
    assert began_while_signing == [False]  # one bake, begun once the signing had ended
    assert keyed == unkeyed and len(unkeyed) > 0


def test_a_failed_unkeyed_bake_still_joins_the_prebuild_signing(tmp_path, monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    release = threading.Event()
    _signing_held_until(monkeypatch, release)
    threading.Timer(1.0, release.set).start()

    def failed(*args, **kwargs):
        raise RuntimeError("the bake failed")

    monkeypatch.setattr(tokenization, "_bake_in_one_call", failed)
    try:
        byte_level_bpe.prebuild_byte_level_bpe_encoder(tokenizer)
        with pytest.raises(RuntimeError, match="the bake failed"):
            _bake_in_scratch(_source(tmp_path), tokenizer, tmp_path / "scratch")
        assert not byte_level_bpe._prebuilds and not byte_level_bpe._signing_prebuilds
    finally:
        release.set()
        byte_level_bpe.join_byte_level_bpe_prebuilds()


def test_a_join_without_signing_hands_over_the_builds_and_leaves_their_signing_to_the_next_join(monkeypatch):
    release = threading.Event()
    _signing_held_until(monkeypatch, release)
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    try:
        byte_level_bpe.prebuild_byte_level_bpe_encoder(tokenizer)
        joined = byte_level_bpe.join_byte_level_bpe_prebuilds(signing=False)
        assert len(joined) == 1 and joined[0].ready.is_set() and joined[0].built is not None
        assert byte_level_bpe._signing_prebuilds == joined and not joined[0].signed.is_set()
        release.set()
        byte_level_bpe.join_byte_level_bpe_prebuilds()
        assert not byte_level_bpe._signing_prebuilds and joined[0].signed.is_set()
    finally:
        release.set()
        byte_level_bpe.join_byte_level_bpe_prebuilds()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
