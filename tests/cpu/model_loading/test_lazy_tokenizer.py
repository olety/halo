"""The lazy tokenizer (``HALO_LAZY_TOKENIZER``) against ``AutoTokenizer.from_pretrained`` on the same snapshot: it
answers the bake's reads as the stock tokenizer does without loading it, its C encoder and its bake give the stock rows,
its map cache key loads nothing and follows its file, it pickles lazy, what it does not serve loads the stock tokenizer
once, and a checkpoint it cannot prove loads stock."""

import gc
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
    is_lazy_byte_level_bpe_tokenizer,
    is_unmaterialized_lazy_tokenizer,
    try_load_lazy_tokenizer_from_dir,
)
from halo.model_loading.tokenizer_backend import is_stock_fast_tokenizer
from tests.common.models import GEMMA4_26B_A4B, GPT_OSS_20B_OPENAI, QWEN3_0_6B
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
    monkeypatch.setattr(env, "_switched_off", set())
    for switch in env.FAST_PATH_SWITCHES:
        monkeypatch.delenv(switch, raising=False)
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


@pytest.mark.parametrize("model", [QWEN3_0_6B, GPT_OSS_20B_OPENAI])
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


@pytest.mark.parametrize("model", [QWEN3_0_6B, GPT_OSS_20B_OPENAI])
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


_PADDING = {"strategy": "BatchLongest", "direction": "Right", "pad_to_multiple_of": None, "pad_id": 0}
_REFUSED = {
    "remote code": lambda spec, config: config.update(auto_map={"AutoTokenizer": ["custom.Tokenizer", None]}),
    "a BOS added to every sequence": lambda spec, config: config.update(add_bos_token=True),
    "a normalized added token": _added_normalized,
    "padding in tokenizer.json": lambda spec, config: spec.update(
        padding={**_PADDING, "pad_type_id": 0, "pad_token": "!"}
    ),
    "another split pattern": _split_pattern,
    "byte fallback": lambda spec, config: spec["model"].update(byte_fallback=True),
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


def test_a_gemma_checkpoint_loads_stock():
    assert try_load_lazy_tokenizer_from_dir(str(_snapshot(GEMMA4_26B_A4B))) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
