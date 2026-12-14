"""The lazy tokenizer (``HALO_LAZY_TOKENIZER``) against ``AutoTokenizer.from_pretrained`` on the same snapshot: it
answers the bake's reads as the stock tokenizer does without loading it, its C encoder and its bake give the stock rows,
its map cache key loads nothing and follows its file, it pickles lazy, what it does not serve loads the stock tokenizer
once, a mapping of named special tokens (Inkling 2's extra_special_tokens) is served as the stock load names them, and a
checkpoint it cannot prove loads stock."""

import gc
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer

from halo import env
from halo.data.pipeline.map_cache_key import kwargs_fingerprint
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source, load_parquet_in_memory
from halo.model_loading.byte_level_bpe import (
    join_byte_level_bpe_prebuilds,
    prebuild_byte_level_bpe_encoder,
    resolve_byte_level_bpe_encoder,
)
from halo.model_loading.lazy_tokenizer import (
    _find_added_in_vocab_bytes,
    _strip_tokenizer_json_header,
    is_lazy_byte_level_bpe_tokenizer,
    is_unmaterialized_lazy_tokenizer,
    try_load_lazy_tokenizer_from_dir,
)
from halo.model_loading.tokenizer_backend import is_stock_fast_tokenizer
from tests.common.models import (
    GEMMA4_26B_A4B,
    GPT_OSS_20B_OPENAI,
    MISTRAL3_119B_MOE,
    MUSE_SPARK_OPEN,
    NEMOTRON_3_5_LIGHTNING,
    QWEN3_0_6B,
)

# The checkpoint of the Inkling CPU rows, whose tokenizer_config.json names 15 special tokens in a mapping.
INKLING_2_SMALL = "thinkingmachines/Inkling-2-Small"
from tests.common.tokenizers import skip_uncached

# What the bake, its cache key and the kit read of a tokenizer before the clock stops.
_SERVED = (
    "name_or_path",
    "is_fast",
    "vocab_size",
    "bos_token",
    "bos_token_id",
    "eos_token",
    "eos_token_id",
    "unk_token",
    "unk_token_id",
    "pad_token",
    "pad_token_id",
    "model_max_length",
    "split_special_tokens",
    "padding_side",
    "truncation_side",
    "model_input_names",
    "all_special_tokens",
    "all_special_ids",
    "added_tokens_encoder",
    "chat_template",
)
# Rows NFC changes, rows holding added tokens, long words (the shared long-word cache) and an empty one.
_TEXTS = [
    "Hello world, it's 12 o'clock",
    "Byzantine phosphorus microorganisms internationalization deforestation",
    "café été Å ﬁne",
    "中文 テキスト 한국어 naïveté",
    "<|im_end|> inside a row <|endoftext|> and <|return|>",
    "  spaces\n\nnewlines\t tabs",
    "",
    "x" * 300,
]
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    before = dict(os.environ)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    for name in (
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
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    join_byte_level_bpe_prebuilds()
    # A multi-process Dataset.map assigns os.environ the copy it took when it began, past monkeypatch's undo: a switch
    # a bake here turned off would read off for every later test in the process.
    for name in [name for name in os.environ if name not in before]:
        del os.environ[name]
    for name, value in before.items():
        if os.environ.get(name) != value:
            os.environ[name] = value


@pytest.fixture
def loads(monkeypatch) -> list[str]:
    """The path of every ``AutoTokenizer.from_pretrained`` call from here on."""
    calls: list[str] = []
    original = AutoTokenizer.from_pretrained.__func__

    def counted(cls, path, *args, **kwargs):
        calls.append(str(path))
        return original(cls, path, *args, **kwargs)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", classmethod(counted))
    return calls


def _snapshot(model: str) -> Path:
    """The cached snapshot directory of ``model``'s tokenizer files, as the kit passes a row's model."""
    found = [try_to_load_from_cache(model, name) for name in ("tokenizer.json", "tokenizer_config.json")]
    if not all(isinstance(path, str) for path in found):
        skip_uncached(model, "tokenizer")
    return Path(found[0]).parent


def _copy(model: str, target: Path) -> Path:
    target.mkdir(parents=True)
    for name in _TOKENIZER_FILES:
        if (_snapshot(model) / name).is_file():
            shutil.copyfile(_snapshot(model) / name, target / name)
    return target


def _source(tmp_path: Path) -> str:
    path = str(tmp_path / "source.parquet")
    pq.write_table(pa.table({"text": _TEXTS * 25}), path)
    return path


def _bake(source: str, tokenizer, config: PreprocessingConfig) -> list[list[int]]:
    dataset = (load_parquet_in_memory(source) or load_dataset_from_source(source))["train"]
    return list(tokenize_dataset(dataset, tokenizer, config)["input_ids"])


def _added(tokenizer) -> dict[int, tuple]:
    decoder = tokenizer.added_tokens_decoder
    return {i: (str(t), t.special, t.normalized, t.lstrip, t.rstrip, t.single_word) for i, t in decoder.items()}


@pytest.mark.parametrize("model", [QWEN3_0_6B, GPT_OSS_20B_OPENAI, MUSE_SPARK_OPEN, MISTRAL3_119B_MOE])
def test_a_lazy_tokenizer_answers_as_the_stock_one_without_loading_it(model, loads):
    stock = AutoTokenizer.from_pretrained(str(_snapshot(model)))
    loads.clear()
    lazy = try_load_lazy_tokenizer_from_dir(str(_snapshot(model)))
    assert is_lazy_byte_level_bpe_tokenizer(lazy)
    assert len(lazy) == len(stock)
    for name in _SERVED:
        assert getattr(lazy, name) == getattr(stock, name), name
    assert _added(lazy) == _added(stock)
    assert isinstance(lazy, type(stock))
    assert is_stock_fast_tokenizer(lazy)
    assert loads == []
    assert is_unmaterialized_lazy_tokenizer(lazy)


@pytest.mark.parametrize("prebuilt", [True, False])
def test_the_c_encoder_of_a_lazy_tokenizer_encodes_as_the_stock_one(prebuilt, loads):
    stock_encoder = resolve_byte_level_bpe_encoder(AutoTokenizer.from_pretrained(str(_snapshot(QWEN3_0_6B))))
    loads.clear()
    lazy = try_load_lazy_tokenizer_from_dir(str(_snapshot(QWEN3_0_6B)))
    if prebuilt:
        prebuild_byte_level_bpe_encoder(lazy)
    lazy_encoder = resolve_byte_level_bpe_encoder(lazy)
    assert stock_encoder is not None
    assert lazy_encoder is not None
    column = pa.array(_TEXTS * 8, pa.large_string())
    for cap in (None, 7):
        ours = lazy_encoder.encode_column(column, [lazy.eos_token_id], cap, 3)
        theirs = stock_encoder.encode_column(column, [lazy.eos_token_id], cap, 3)
        assert all(
            np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(ours, theirs, strict=True)
        ), cap
    assert loads == []
    assert is_unmaterialized_lazy_tokenizer(lazy)


@pytest.mark.parametrize("model", [QWEN3_0_6B, GPT_OSS_20B_OPENAI, MUSE_SPARK_OPEN, MISTRAL3_119B_MOE])
def test_the_bake_of_a_lazy_tokenizer_gives_the_stock_rows_and_loads_nothing(model, tmp_path, monkeypatch, loads):
    source = _source(tmp_path)
    config = PreprocessingConfig(
        model_name_or_path=str(_snapshot(model)), mode="text", text_field="text", max_length=16, num_proc=2
    )
    try:
        lazy = prepare_dataset_tool.load_tokenizer(config)
        assert is_lazy_byte_level_bpe_tokenizer(lazy)
        lazy_rows = _bake(source, lazy, config)
        assert loads == []
        assert is_unmaterialized_lazy_tokenizer(lazy)
        monkeypatch.setenv(env.LAZY_TOKENIZER, "0")
        stock = prepare_dataset_tool.load_tokenizer(config)
        assert not is_lazy_byte_level_bpe_tokenizer(stock)
        assert lazy_rows == _bake(source, stock, config)
    finally:
        join_byte_level_bpe_prebuilds()
        gc.unfreeze()


def test_the_map_cache_key_of_a_lazy_tokenizer_loads_nothing_and_follows_its_file(tmp_path, loads):
    copy = _copy(QWEN3_0_6B, tmp_path / "copy")
    key = kwargs_fingerprint({"tokenizer": try_load_lazy_tokenizer_from_dir(str(_snapshot(QWEN3_0_6B)))})
    assert kwargs_fingerprint({"tokenizer": try_load_lazy_tokenizer_from_dir(str(copy))}) == key
    spec = json.loads((copy / "tokenizer.json").read_text(encoding="utf-8"))
    spec["model"]["merges"] = spec["model"]["merges"][:-1]
    (copy / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    assert kwargs_fingerprint({"tokenizer": try_load_lazy_tokenizer_from_dir(str(copy))}) != key
    assert loads == []


def test_what_a_lazy_tokenizer_does_not_serve_loads_the_stock_tokenizer_once(loads):
    path = str(_snapshot(QWEN3_0_6B))
    lazy = try_load_lazy_tokenizer_from_dir(path)
    stock = AutoTokenizer.from_pretrained(path)
    loads.clear()
    assert lazy("Hello world")["input_ids"] == stock("Hello world")["input_ids"]
    # The kit's tokenizer_sha256, taken once its clock has stopped.
    assert lazy.backend_tokenizer.to_str() == stock.backend_tokenizer.to_str()
    assert loads == [path]
    assert not is_unmaterialized_lazy_tokenizer(lazy)


def test_a_lazy_tokenizer_pickles_lazy(loads):
    lazy = try_load_lazy_tokenizer_from_dir(str(_snapshot(QWEN3_0_6B)))
    clone = pickle.loads(pickle.dumps(lazy))
    assert is_unmaterialized_lazy_tokenizer(clone)
    assert clone.eos_token_id == lazy.eos_token_id
    assert loads == []


def _added_normalized(spec: dict, config: dict) -> None:
    spec["added_tokens"][0]["normalized"] = True
    config["added_tokens_decoder"][str(spec["added_tokens"][0]["id"])]["normalized"] = True


def _split_pattern(spec: dict, config: dict) -> None:
    spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = r"\s+"


def _special_added(spec: dict, count: int) -> list[str]:
    return [entry["content"] for entry in spec["added_tokens"] if entry["special"] and not entry["normalized"]][:count]


def _name_specials(copy: Path) -> dict[str, str]:
    """Names three of ``copy``'s special added tokens in an extra_special_tokens mapping, as Inkling 2 writes one."""
    spec = json.loads((copy / "tokenizer.json").read_text(encoding="utf-8"))
    config = json.loads((copy / "tokenizer_config.json").read_text(encoding="utf-8"))
    named = {f"named_{i}": content for i, content in enumerate(reversed(_special_added(spec, 3)))}
    config["extra_special_tokens"] = named
    config.pop("additional_special_tokens", None)  # beside a mapping, the lazy tokenizer leaves it to the stock load
    (copy / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return named


@pytest.mark.parametrize("model", [QWEN3_0_6B, GPT_OSS_20B_OPENAI])
def test_named_special_tokens_are_served_as_the_stock_load_names_them(model, tmp_path, loads):
    copy = _copy(model, tmp_path / "copy")
    named = _name_specials(copy)
    stock = AutoTokenizer.from_pretrained(str(copy))
    loads.clear()
    lazy = try_load_lazy_tokenizer_from_dir(str(copy))
    assert is_lazy_byte_level_bpe_tokenizer(lazy)
    assert set(named.values()) <= set(stock.all_special_tokens)
    for name in _SERVED:
        assert getattr(lazy, name) == getattr(stock, name), name
    assert lazy.extra_special_tokens == stock.extra_special_tokens
    assert _added(lazy) == _added(stock)
    assert loads == []
    assert is_unmaterialized_lazy_tokenizer(lazy)
    clone = pickle.loads(pickle.dumps(lazy))
    assert clone.all_special_ids == stock.all_special_ids
    # A name of the mapping is not served: it loads the stock tokenizer, which answers it.
    assert lazy.named_0 == named["named_0"]
    assert loads == [str(copy)]


def test_the_bake_with_named_special_tokens_gives_the_stock_rows(tmp_path, monkeypatch, loads):
    copy = _copy(GPT_OSS_20B_OPENAI, tmp_path / "copy")
    _name_specials(copy)
    source = _source(tmp_path)
    config = PreprocessingConfig(
        model_name_or_path=str(copy), mode="text", text_field="text", max_length=16, num_proc=2
    )
    try:
        lazy = prepare_dataset_tool.load_tokenizer(config)
        assert is_lazy_byte_level_bpe_tokenizer(lazy)
        lazy_rows = _bake(source, lazy, config)
        assert loads == []
        assert is_unmaterialized_lazy_tokenizer(lazy)
        monkeypatch.setenv(env.LAZY_TOKENIZER, "0")
        stock = prepare_dataset_tool.load_tokenizer(config)
        assert not is_lazy_byte_level_bpe_tokenizer(stock)
        assert lazy_rows == _bake(source, stock, config)
    finally:
        join_byte_level_bpe_prebuilds()
        gc.unfreeze()


def test_the_mistral_regex_fix_declared_off_is_served(tmp_path, loads):
    copy = _copy(GPT_OSS_20B_OPENAI, tmp_path / "copy")
    config = json.loads((copy / "tokenizer_config.json").read_text(encoding="utf-8"))
    config["fix_mistral_regex"] = False
    (copy / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    stock = AutoTokenizer.from_pretrained(str(copy))
    loads.clear()
    lazy = try_load_lazy_tokenizer_from_dir(str(copy))
    assert is_lazy_byte_level_bpe_tokenizer(lazy)
    for name in _SERVED:
        assert getattr(lazy, name) == getattr(stock, name), name
    assert loads == []
    assert lazy.backend_tokenizer.to_str() == stock.backend_tokenizer.to_str()


def _rewrite(path: Path, **changes) -> None:
    content = json.loads(path.read_text(encoding="utf-8"))
    content.update(changes)
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize("model", [QWEN3_0_6B, GPT_OSS_20B_OPENAI, GEMMA4_26B_A4B])
def test_the_bos_and_eos_flags_the_stock_load_drops_are_served_lazy(model, tmp_path, loads):
    """Muse Spark's tokenizer_config.json sets add_bos_token, which from_pretrained drops beside a tokenizer.json."""
    copy = _copy(model, tmp_path / "copy")
    _rewrite(copy / "tokenizer_config.json", add_bos_token=True, add_eos_token=True)
    stock = AutoTokenizer.from_pretrained(str(copy))
    assert (
        stock.backend_tokenizer.to_str()
        == AutoTokenizer.from_pretrained(str(_snapshot(model))).backend_tokenizer.to_str()
    )
    loads.clear()
    lazy = try_load_lazy_tokenizer_from_dir(str(copy))
    assert is_lazy_byte_level_bpe_tokenizer(lazy)
    for name in _SERVED:
        assert getattr(lazy, name) == getattr(stock, name), name
    assert loads == []
    assert lazy(_TEXTS)["input_ids"] == stock(_TEXTS)["input_ids"]


def test_a_mistral_config_older_than_transformers_5_loads_stock(tmp_path):
    copy = _copy(MISTRAL3_119B_MOE, tmp_path / "copy")
    assert is_lazy_byte_level_bpe_tokenizer(try_load_lazy_tokenizer_from_dir(str(copy)))
    _rewrite(copy / "config.json", transformers_version="4.57.1")  # the stock load warns of its regex
    assert try_load_lazy_tokenizer_from_dir(str(copy)) is None


@pytest.mark.parametrize("lazy_on", [True, False])
def test_inkling_2_bakes_lazy_as_stock(lazy_on, tmp_path, monkeypatch, loads):
    path = str(_snapshot(INKLING_2_SMALL))
    source = _source(tmp_path)
    config = PreprocessingConfig(model_name_or_path=path, mode="text", text_field="text", max_length=16, num_proc=2)
    try:
        if not lazy_on:
            monkeypatch.setenv(env.LAZY_TOKENIZER, "0")
        tokenizer = prepare_dataset_tool.load_tokenizer(config)
        assert is_lazy_byte_level_bpe_tokenizer(tokenizer) == lazy_on
        rows = _bake(source, tokenizer, config)
        assert (loads == []) == lazy_on  # the lazy bake loads no stock tokenizer
        stock = AutoTokenizer.from_pretrained(path)
        for name in _SERVED:
            assert getattr(tokenizer, name) == getattr(stock, name), name
        monkeypatch.setenv(env.LAZY_TOKENIZER, "0" if lazy_on else "1")
        other = prepare_dataset_tool.load_tokenizer(config)
        assert is_lazy_byte_level_bpe_tokenizer(other) != lazy_on
        assert rows == _bake(source, other, config)
    finally:
        join_byte_level_bpe_prebuilds()
        gc.unfreeze()


def _named_under_a_standard_name(spec: dict, config: dict) -> None:
    config["extra_special_tokens"] = {"eos_token": _special_added(spec, 1)[0]}


def _named_outside_added_tokens(spec: dict, config: dict) -> None:
    config["extra_special_tokens"] = {"image_token": "<|not an added token|>"}


def _named_beside_additional(spec: dict, config: dict) -> None:
    config["extra_special_tokens"] = {"named_0": _special_added(spec, 1)[0]}
    config["additional_special_tokens"] = _special_added(spec, 2)[1:]


def _named_not_a_string(spec: dict, config: dict) -> None:
    config["extra_special_tokens"] = {"named_0": {"content": _special_added(spec, 1)[0], "special": True}}


_PADDING = {"strategy": "BatchLongest", "direction": "Right", "pad_to_multiple_of": None, "pad_id": 0}
_REFUSED = {
    "remote code": lambda spec, config: config.update(auto_map={"AutoTokenizer": ["custom.Tokenizer", None]}),
    "a normalized added token": _added_normalized,
    "padding in tokenizer.json": lambda spec, config: spec.update(
        padding={**_PADDING, "pad_type_id": 0, "pad_token": "!"}
    ),
    "another split pattern": _split_pattern,
    "byte fallback": lambda spec, config: spec["model"].update(byte_fallback=True),
    "a named special token under a standard name": _named_under_a_standard_name,
    "a named special token outside added_tokens": _named_outside_added_tokens,
    "a named special token mapping beside additional_special_tokens": _named_beside_additional,
    "a named special token that is not a string": _named_not_a_string,
    "the Mistral regex fix asked for": lambda spec, config: config.update(fix_mistral_regex=True),
}


@pytest.mark.parametrize("change", sorted(_REFUSED))
def test_a_checkpoint_the_lazy_tokenizer_cannot_prove_loads_stock(change, tmp_path):
    copy = _copy(QWEN3_0_6B, tmp_path / "copy")
    spec = json.loads((copy / "tokenizer.json").read_text(encoding="utf-8"))
    config = json.loads((copy / "tokenizer_config.json").read_text(encoding="utf-8"))
    _REFUSED[change](spec, config)
    (copy / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    (copy / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    assert try_load_lazy_tokenizer_from_dir(str(copy)) is None


_KEYS = [f"<SPECIAL_{i}>" for i in range(1000)] + [
    "<SPECIAL_1>x",
    "a<SPECIAL_2>",
    'q"uote',
    "back\\slash",
    "naïve",
    " lead",
    ":colon",
    "]bracket",
    "-dash",
    "^caret",
    "",
    ":a key after one that ends the vocab's line",
    " spaced",
    "\u00e9t\u00e9",
]


@pytest.mark.parametrize("separators", [(",", ":"), (", ", ": "), (" , ", " : ")])
def test_many_added_tokens_are_found_as_whole_keys_of_the_vocab(separators):
    vocab = {key: index for index, key in enumerate(_KEYS)}
    raw = json.dumps({"model": {"vocab": vocab, "merges": []}}, ensure_ascii=False, separators=separators).encode()
    _, vocab_raw, vocab_cleaned, count = _strip_tokenizer_json_header(raw)
    assert count == len(vocab)
    contents = [key for key in _KEYS[::7] if key] + [
        "<SPECIAL_1000>",
        "SPECIAL_1",
        "<SPECIAL_1",
        " lead ",
        "]bracket",
        "^caret",
        "-dash",
        ":colon",
        'q"uote',
        "naïve",
        "back\\slash",
        ":a key after one that ends the vocab's line",
        " spaced",
        "été",
    ]
    assert _find_added_in_vocab_bytes(vocab_raw, vocab_cleaned, contents) == {c for c in contents if c in vocab}


def test_a_token_beginning_with_a_colon_is_found_after_any_key():
    """A key's closing quote is followed by ':' too: the search must not start a key there and skip the next one."""
    vocab = {"x": 0, ":colon": 1, "y:": 2, "::": 3}
    for separators in ((",", ":"), (", ", ": ")):
        raw = json.dumps({"model": {"vocab": vocab, "merges": []}}, separators=separators).encode()
        _, vocab_raw, vocab_cleaned, _ = _strip_tokenizer_json_header(raw)
        contents = [":colon", "::", ":", "y:"]
        assert _find_added_in_vocab_bytes(vocab_raw, vocab_cleaned, contents) == {":colon", "::", "y:"}


@pytest.mark.parametrize("model", [QWEN3_0_6B, GPT_OSS_20B_OPENAI, NEMOTRON_3_5_LIGHTNING, INKLING_2_SMALL])
def test_the_added_tokens_found_in_a_vocab_are_its_keys(model):
    spec, vocab_raw, vocab_cleaned, _ = _strip_tokenizer_json_header(
        (_snapshot(model) / "tokenizer.json").read_bytes()
    )
    vocab = json.loads(vocab_raw)
    contents = [entry["content"] for entry in spec["added_tokens"]]
    assert _find_added_in_vocab_bytes(vocab_raw, vocab_cleaned, contents) == {c for c in contents if c in vocab}


# Gemma 4: GemmaTokenizer rebuilds the backend's steps around the file's vocabulary, merges, post-processor and added
# tokens, and its tokenizer_config.json names 22 special tokens by *_token keys and one in an extra_special_tokens list.
_GEMMA_TEXTS = [*_TEXTS, "<start_of_turn>model\n<|turn>user <|image|> ok<turn|>", "▁ a▁b  c", "\U00030ede rare ﬁ"]


def test_a_lazy_gemma_tokenizer_answers_as_the_stock_one_without_loading_it(loads):
    path = str(_snapshot(GEMMA4_26B_A4B))
    stock = AutoTokenizer.from_pretrained(path)
    loads.clear()
    lazy = try_load_lazy_tokenizer_from_dir(path)
    assert is_lazy_byte_level_bpe_tokenizer(lazy)
    assert len(lazy) == len(stock)
    for name in _SERVED:
        assert getattr(lazy, name) == getattr(stock, name), name
    assert lazy.extra_special_tokens == stock.extra_special_tokens
    assert _added(lazy) == _added(stock)
    assert isinstance(lazy, type(stock)) and type(stock).__name__ == "GemmaTokenizer"
    assert is_stock_fast_tokenizer(lazy)
    assert loads == []
    # What the stock load holds is the file: the lazy tokenizer's own backend encodes as the stock one.
    assert json.loads(stock.backend_tokenizer.to_str()) == json.loads(
        (_snapshot(GEMMA4_26B_A4B) / "tokenizer.json").read_text(encoding="utf-8")
    )
    ours = lazy.halo_lazy_untruncated_rust_backend().encode_batch_fast(_GEMMA_TEXTS, add_special_tokens=False)
    theirs = stock.backend_tokenizer.encode_batch_fast(_GEMMA_TEXTS, add_special_tokens=False)
    assert [encoding.ids for encoding in ours] == [encoding.ids for encoding in theirs]
    assert loads == []
    assert lazy.backend_tokenizer.to_str() == stock.backend_tokenizer.to_str()  # the kit's tokenizer_sha256
    assert loads == [path]


def test_the_gemma_encoder_of_a_lazy_tokenizer_encodes_as_the_stock_one_and_pickles_lazy(loads):
    path = str(_snapshot(GEMMA4_26B_A4B))
    stock_encoder = resolve_byte_level_bpe_encoder(AutoTokenizer.from_pretrained(path))
    loads.clear()
    lazy = try_load_lazy_tokenizer_from_dir(path)
    prebuild_byte_level_bpe_encoder(lazy)
    lazy_encoder = resolve_byte_level_bpe_encoder(lazy)
    assert type(lazy_encoder).__name__ == type(stock_encoder).__name__ == "GemmaSpmEncoder"
    assert (
        lazy_encoder.identity
        == hashlib.sha256((_snapshot(GEMMA4_26B_A4B) / "tokenizer.json").read_bytes()).hexdigest()
    )
    column = pa.array(_GEMMA_TEXTS * 8, pa.large_string())
    for cap in (None, 7):
        ours = lazy_encoder.encode_column(column, [lazy.eos_token_id], cap, 3)
        theirs = stock_encoder.encode_column(column, [lazy.eos_token_id], cap, 3)
        assert all(
            np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(ours, theirs, strict=True)
        ), cap
    again = pickle.loads(pickle.dumps(lazy_encoder))
    assert again.identity == lazy_encoder.identity
    assert [p[0].tolist() for p in again.encode_column(column, [], None, 2)] == [
        p[0].tolist() for p in lazy_encoder.encode_column(column, [], None, 2)
    ]
    assert loads == []
    assert is_unmaterialized_lazy_tokenizer(lazy)


def test_the_bake_of_a_lazy_gemma_tokenizer_gives_the_stock_rows_and_loads_nothing(tmp_path, monkeypatch, loads):
    source = _source(tmp_path)
    config = PreprocessingConfig(
        model_name_or_path=str(_snapshot(GEMMA4_26B_A4B)), mode="text", text_field="text", max_length=16, num_proc=2
    )
    try:
        lazy = prepare_dataset_tool.load_tokenizer(config)
        assert is_lazy_byte_level_bpe_tokenizer(lazy)
        lazy_rows = _bake(source, lazy, config)
        assert loads == []
        assert is_unmaterialized_lazy_tokenizer(lazy)
        monkeypatch.setenv(env.LAZY_TOKENIZER, "0")
        stock = prepare_dataset_tool.load_tokenizer(config)
        assert not is_lazy_byte_level_bpe_tokenizer(stock)
        assert lazy_rows == _bake(source, stock, config)
    finally:
        join_byte_level_bpe_prebuilds()
        gc.unfreeze()


def _gemma_with_an_added_token_outside_the_vocab(copy: Path, offset: int) -> None:
    """Adds <outside> as a special added token at the vocabulary's size + ``offset``, named by a custom *_token key."""
    spec = json.loads((copy / "tokenizer.json").read_text(encoding="utf-8"))
    config = json.loads((copy / "tokenizer_config.json").read_text(encoding="utf-8"))
    entry = {"id": len(spec["model"]["vocab"]) + offset, "content": "<outside>", "single_word": False, "lstrip": False}
    spec["added_tokens"].append({**entry, "rstrip": False, "normalized": False, "special": True})
    config["outside_token"] = "<outside>"
    (copy / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    (copy / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")


def test_a_gemma_added_token_outside_the_vocab_is_served_at_the_id_the_stock_load_gives_it(tmp_path, loads):
    copy = _copy(GEMMA4_26B_A4B, tmp_path / "next")
    _gemma_with_an_added_token_outside_the_vocab(copy, 0)
    stock = AutoTokenizer.from_pretrained(str(copy))
    loads.clear()
    lazy = try_load_lazy_tokenizer_from_dir(str(copy))
    assert is_lazy_byte_level_bpe_tokenizer(lazy)
    assert len(lazy) == len(stock) and lazy.all_special_ids == stock.all_special_ids and _added(lazy) == _added(stock)
    assert loads == []
    gap = _copy(GEMMA4_26B_A4B, tmp_path / "gap")
    _gemma_with_an_added_token_outside_the_vocab(gap, 7)
    assert try_load_lazy_tokenizer_from_dir(str(gap)) is None


def test_named_and_listed_special_tokens_are_listed_in_the_stock_order(tmp_path, loads):
    copy = _copy(GEMMA4_26B_A4B, tmp_path / "copy")
    config = json.loads((copy / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert config["extra_special_tokens"] and any(key.endswith("_token") and key not in _SERVED for key in config)
    stock = AutoTokenizer.from_pretrained(str(copy))
    loads.clear()
    lazy = try_load_lazy_tokenizer_from_dir(str(copy))
    assert lazy.all_special_tokens == stock.all_special_tokens and lazy.all_special_ids == stock.all_special_ids
    assert loads == []


_GEMMA_REFUSED = {
    "another normalizer": lambda spec, config: spec.update(normalizer={"type": "NFC"}),
    "a pre-tokenizer that isolates": lambda spec, config: spec["pre_tokenizer"].update(behavior="Isolated"),
    "another decoder": lambda spec, config: spec["decoder"]["decoders"].pop(),
    "no fused unknowns": lambda spec, config: spec["model"].update(fuse_unk=False),
    "an unknown token the config does not name": lambda spec, config: config.update(unk_token="<pad>"),
    "a named token outside added_tokens": lambda spec, config: config.update(foo_token="<not an added token>"),
    "a named token that is no string": lambda spec, config: config.update(
        foo_token={"content": "<bos>", "special": True}
    ),
}


@pytest.mark.parametrize("change", sorted(_GEMMA_REFUSED))
def test_a_gemma_checkpoint_the_lazy_tokenizer_cannot_prove_loads_stock(change, tmp_path):
    copy = _copy(GEMMA4_26B_A4B, tmp_path / "copy")
    spec = json.loads((copy / "tokenizer.json").read_text(encoding="utf-8"))
    config = json.loads((copy / "tokenizer_config.json").read_text(encoding="utf-8"))
    _GEMMA_REFUSED[change](spec, config)
    (copy / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    (copy / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    assert try_load_lazy_tokenizer_from_dir(str(copy)) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
