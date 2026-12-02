#!/usr/bin/env python
"""The batched text bake against the per-row map and filter it replaces, run from their own code
(``build_text_row_processor``, ``is_valid_example``). Rows, order and column types match at one and several map
workers, and through packing across its 1,000-row batches."""

import contextlib
import functools
import logging
import pickle

import pytest
from datasets import Dataset, Features, LargeList, List, Value
from transformers import PreTrainedTokenizerFast

import halo.data.pipeline.coordinated_map as coordination
from halo.data.pipeline import text_rows
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading.tokenizer_backend import encode_texts
from tests.cpu.word_level_tokenizer import build_word_level_tokenizer

_WORDS = [f"w{i}" for i in range(50)]
# The types datasets inferred for the per-row map's lists.
_ROW_FEATURES = Features({"input_ids": List(Value("int32")), "attention_mask": List(Value("int8"))})


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


_word_level_tokenizer = functools.partial(build_word_level_tokenizer, _WORDS)


class _ScalarTokenizer:
    """A custom tokenizer whose call takes one string, as a remote-code tokenizer may."""

    name_or_path = "test/scalar-tokenizer"
    vocab_size = 64
    bos_token = None
    bos_token_id = None
    eos_token_id = 1
    chat_template = None

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        ids = [2 + len(word) for word in text.split()]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _texts() -> list[str | None]:
    """The first third only empty or None, so the first of three map workers keeps nothing; then every rejected shape
    among documents of 0 to 11 words, past 1,000 kept rows."""
    mixed = []
    for index in range(2000):
        if index % 7 == 0:
            mixed.append("")
        elif index % 11 == 0:
            mixed.append(None)
        elif index % 13 == 0:
            mixed.append(" \n\t")
        else:
            mixed.append(" ".join(_WORDS[(index * position) % len(_WORDS)] for position in range(index % 12)))
    return ["", None] * 500 + mixed


def _per_row_rows(tokenizer, texts, max_length: int, append_eos: bool, packed: bool) -> list[list[int]]:
    """The ids of the rows the per-row map writes and its filter keeps, in one process."""
    process_row = text_rows.build_text_row_processor(tokenizer, max_length, append_eos=append_eos, truncate=not packed)
    rows = (process_row({"text": text}) for text in texts)
    return [row["input_ids"] for row in rows if is_valid_example(row)]


_CASES = {
    "fast": (_word_level_tokenizer, True, 4, False),
    "fast-without-eos-appended": (_word_level_tokenizer, False, 4, False),
    "fast-eos-only-rows": (_word_level_tokenizer, True, 1, False),
    "fast-tokenizer-without-eos": (lambda: _word_level_tokenizer(with_eos=False), True, 1, False),
    "scalar": (_ScalarTokenizer, True, 4, False),
    "fast-packed": (_word_level_tokenizer, True, 8, True),
    "scalar-packed": (_ScalarTokenizer, True, 8, True),
}


@pytest.mark.parametrize("num_proc", [1, 3])
@pytest.mark.parametrize(("build_tokenizer", "append_eos", "max_length", "packed"), _CASES.values(), ids=_CASES.keys())
def test_the_text_bake_writes_the_per_row_rows(
    monkeypatch, tmp_path, num_proc, build_tokenizer, append_eos, max_length, packed
):
    tokenizer = build_tokenizer()
    texts = _texts()
    config = PreprocessingConfig(
        model_name_or_path="test/model",
        mode="text",
        max_length=max_length,
        append_eos=append_eos,
        pack_sequences=packed,
        num_proc=num_proc,
    )
    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)

    expected = _per_row_rows(tokenizer, texts, max_length, append_eos, packed)
    assert tokenized.features == _ROW_FEATURES
    assert list(tokenized["input_ids"]) == expected
    assert list(tokenized["attention_mask"]) == [[1] * len(row) for row in expected]
    if packed:
        assert len(expected) > 1000
        reference = Dataset.from_dict(
            {"input_ids": expected, "attention_mask": [[1] * len(row) for row in expected]}, features=_ROW_FEATURES
        )
        baked = coordinated_pack(tokenized, seq_length=max_length, num_proc=num_proc).with_format("arrow")[:]
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "reference"))
        assert baked == coordinated_pack(reference, seq_length=max_length, num_proc=num_proc).with_format("arrow")[:]


def test_a_batch_splits_into_runs_within_the_character_budget_and_a_longer_text_alone():
    chunks = list(text_rows._character_bounded_chunks(["ab", "cd", "e", "fghijk", "l", "mn"], 5))
    assert chunks == [["ab", "cd", "e"], ["fghijk"], ["l", "mn"]]
    assert list(text_rows._character_bounded_chunks([], 5)) == []


def test_the_text_map_encodes_each_run_within_the_budget_in_one_call_and_no_text_in_none(monkeypatch):
    calls = []

    def recording_encode(tokenizer, texts):
        calls.append(list(texts))
        return encode_texts(tokenizer, texts)

    monkeypatch.setattr(text_rows, "encode_texts", recording_encode)
    monkeypatch.setattr(text_rows, "_ENCODE_CHARACTER_BUDGET", 5)
    process = text_rows.build_text_batch_processor(_word_level_tokenizer(), max_length=8)
    rows = process({"text": ["w1 w2", "w3", "", None, "w4 w5 w6"]})
    assert calls == [["w1 w2"], ["w3"], ["w4 w5 w6"]]
    assert rows.column("input_ids").to_pylist() == [[3, 4, 1], [5, 1], [6, 7, 8, 1]]
    process({"text": ["", None]})
    assert len(calls) == 3


@pytest.mark.parametrize("num_proc", [1, 3])
def test_a_bake_encoding_in_chunks_writes_the_per_row_rows_and_reports_the_rest(caplog, monkeypatch, num_proc):
    """Every kit batch is over the character budget; here every batch is, and some texts alone are."""
    caplog.set_level(logging.INFO, logger="halo.data.pipeline.rejected_rows")
    monkeypatch.setattr(text_rows, "_ENCODE_CHARACTER_BUDGET", 16)
    tokenizer = _word_level_tokenizer()
    texts = _texts()
    assert max(len(text) for text in texts if text) > 16
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=4, num_proc=num_proc)
    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)
    expected = _per_row_rows(tokenizer, texts, 4, True, False)
    assert list(tokenized["input_ids"]) == expected
    assert f"Filtered out {len(texts) - len(expected)}/{len(texts)} examples" in caplog.text


# A source column named like an output column, per case: its name, values and type.
_SHADOWING_COLUMNS = {
    "int64-lists": ("input_ids", [[5], [6], [7]], List(Value("int64"))),
    "int16-lists": ("input_ids", [[5], [6], [7]], List(Value("int16"))),
    "large-lists": ("input_ids", [[5], [6], [7]], LargeList(Value("int64"))),
    "float-lists": ("input_ids", [[0.5], [], [1.5]], List(Value("float32"))),
    "strings": ("input_ids", ["a", "b", "c"], Value("string")),
    "string-lists": ("attention_mask", [["a"], [], ["c"]], List(Value("string"))),
    "bool-lists": ("attention_mask", [[True], [False], [True]], List(Value("bool"))),
}


def _per_row_bake(source: Dataset, tokenizer, max_length: int) -> Dataset:
    """datasets' own map and filter over the per-row processor and its filter, so its writer types the output."""
    process_row = text_rows.build_text_row_processor(tokenizer, max_length)
    return source.map(process_row, remove_columns=source.column_names).filter(is_valid_example)


@pytest.mark.parametrize(("column", "values", "feature"), _SHADOWING_COLUMNS.values(), ids=_SHADOWING_COLUMNS.keys())
def test_a_source_column_named_like_an_output_column_types_it_as_the_per_row_map_does(caplog, column, values, feature):
    """The per-row writer tries the source column's type for the output column of its name, though the map removes
    the source column."""
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    source = Dataset.from_dict(
        {"text": ["w1 w2", "", "w3"], column: values}, features=Features({"text": Value("string"), column: feature})
    )
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=8)
    tokenized = tokenize_dataset(source, _word_level_tokenizer(), config)

    expected = _per_row_bake(source, _word_level_tokenizer(), config.max_length)
    assert tokenized.features == expected.features
    assert tokenized.with_format("arrow")[:] == expected.with_format("arrow")[:]
    assert f"per row: its source columns ['{column}']" in caplog.text


class _ListReusingTokenizer(_ScalarTokenizer):
    """Hands back one list it refills on every call."""

    def __init__(self):
        self._ids = []

    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        self._ids[:] = [2 + len(text)]
        return {"input_ids": self._ids, "attention_mask": [1]}


class _WideIdTokenizer(_ScalarTokenizer):
    """Ids past the int32 range, for which the per-row writer falls back to int64."""

    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        ids = [2**31] * len(text.split())
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


# A source or tokenizer the batch map does not take, per case: the source and the tokenizer's builder.
_PER_ROW_CASES = {
    "tokenizer-reusing-its-list": (lambda: Dataset.from_dict({"text": ["aa", "", "bbbb"]}), _ListReusingTokenizer),
    "ids-past-int32": (lambda: Dataset.from_dict({"text": ["w1 w2", "", "w3"]}), _WideIdTokenizer),
    "numpy-formatted-source": (
        lambda: Dataset.from_dict({"text": ["w1 w2", "", "w3"]}).with_format("numpy"),
        _word_level_tokenizer,
    ),
}


@pytest.mark.parametrize(("build_source", "build_tokenizer"), _PER_ROW_CASES.values(), ids=_PER_ROW_CASES.keys())
def test_a_source_or_tokenizer_the_batch_map_does_not_take_gets_the_per_row_rows(
    caplog, build_source, build_tokenizer
):
    """The batch map encodes through the Rust backend into fixed column types: a custom tokenizer, whose ids or
    returned lists it cannot vouch for, and a formatted source keep datasets' per-row map and writer."""
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=8, num_proc=1)
    tokenized = tokenize_dataset(build_source(), build_tokenizer(), config)

    expected = _per_row_bake(build_source(), build_tokenizer(), config.max_length)
    assert tokenized.features == expected.features
    assert tokenized.with_format("arrow")[:] == expected.with_format("arrow")[:]
    assert "Tokenizing train per row: " in caplog.text


def test_a_stock_fast_tokenizer_with_ids_past_int32_keeps_the_per_row_map(caplog, monkeypatch):
    """The batch map's int32 column would refuse such an id, which the per-row writer widens to int64. transformers
    takes gigabytes to wrap a vocabulary reaching 2**31, so this tokenizer only reports one."""
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    tokenizer = _word_level_tokenizer()
    vocabulary = {**tokenizer.get_vocab(), "w-wide": 2**31}
    monkeypatch.setattr(tokenizer, "get_vocab", lambda: vocabulary)
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=8, num_proc=1)
    tokenized = tokenize_dataset(Dataset.from_dict({"text": ["w1 w2", "", "w3"]}), tokenizer, config)
    assert "Tokenizing train per row: its vocabulary holds ids past int32" in caplog.text
    assert list(tokenized["input_ids"]) == [[3, 4, 1], [5, 1]]


def test_a_bake_through_a_tokenizer_that_is_not_stock_fast_says_it_maps_per_row(caplog):
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=8)
    tokenize_dataset(Dataset.from_dict({"text": ["w1 w2"]}), _ScalarTokenizer(), config)
    assert "per row: _ScalarTokenizer is not a stock fast tokenizer" in caplog.text
    caplog.clear()
    tokenize_dataset(Dataset.from_dict({"text": ["w1 w2"]}), _word_level_tokenizer(), config)
    assert "per row" not in caplog.text


class _RebuiltOnUnpickle(PreTrainedTokenizerFast):
    """Unpickles rebuilt from its words, without the tokens added since: a class that reloads from its files does so."""

    def __reduce__(self):
        return _rebuilt_word_level_tokenizer, ()


def _rebuilt_word_level_tokenizer() -> _RebuiltOnUnpickle:
    tokenizer = _word_level_tokenizer()
    tokenizer.__class__ = _RebuiltOnUnpickle
    return tokenizer


def test_workers_of_a_tokenizer_rebuilt_on_unpickling_encode_with_the_rebuilt_one(caplog):
    """Each map worker unpickles its own copy, which drops a token the mapping process added: the bake writes the
    copy's ids, as the per-row map does, not the ids of the tokenizer it was handed."""
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    tokenizer = _rebuilt_word_level_tokenizer()
    tokenizer.add_tokens(["<x>"])
    texts = ["w1 <x> w2", "<x>", "", "w3"] * 500
    unpickled = pickle.loads(pickle.dumps(tokenizer))
    assert encode_texts(unpickled, ["<x>"]) != encode_texts(tokenizer, ["<x>"])
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=8, num_proc=2)
    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)

    assert list(tokenized["input_ids"]) == _per_row_rows(unpickled, texts, 8, True, False)
    assert "per row: _RebuiltOnUnpickle is not a stock fast tokenizer" in caplog.text


@pytest.mark.parametrize(
    ("build_tokenizer", "lends"), [(_word_level_tokenizer, True), (_ScalarTokenizer, False)], ids=["batch", "per-row"]
)
def test_a_multi_worker_text_bake_lends_its_callable_to_its_workers_only_from_the_batch_map(
    monkeypatch, build_tokenizer, lends
):
    lent = []
    lent_to_forked_workers = coordination._PickledOnceCallable.lent_to_forked_workers

    @contextlib.contextmanager
    def recording(self):
        lent.append(self._cache_key)
        with lent_to_forked_workers(self):
            yield

    monkeypatch.setattr(coordination._PickledOnceCallable, "lent_to_forked_workers", recording)
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=8, num_proc=2)
    tokenize_dataset(Dataset.from_dict({"text": _texts()}), build_tokenizer(), config)
    assert len(lent) == lends


@pytest.mark.parametrize("num_proc", [1, 2])
def test_each_special_token_mode_bakes_the_per_row_rows_of_that_mode(monkeypatch, tmp_path, num_proc):
    """Unsplit, a special token's text bakes to its id; split, to the ids of its text. At two workers the forked
    workers take the tokenizer the bake was handed, its mode included. The cache name does not hold the mode, so each
    bakes into its own cache."""
    texts = ["w1 <s1> w2", "<s1>", "w3"] * 4
    baked = {}
    for split in (False, True):
        tokenizer = build_word_level_tokenizer(_WORDS, special_tokens=["<s1>"])
        tokenizer.split_special_tokens = split
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"split-{split}"))
        config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=8, num_proc=num_proc)
        baked[split] = list(tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)["input_ids"])
        assert baked[split] == _per_row_rows(tokenizer, texts, 8, True, False)
    assert baked[False] != baked[True]


def test_a_text_bake_without_its_text_field_names_the_field():
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=8)
    with pytest.raises(ValueError, match=r"Every example in the 'train' split was dropped.*text_field"):
        tokenize_dataset(Dataset.from_dict({"body": ["w1 w2"]}), _word_level_tokenizer(), config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
