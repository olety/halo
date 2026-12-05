#!/usr/bin/env python3
"""The C reader of a BPE model's vocabulary and merges (bpe_model_json.c) against json.loads and dict lookups: Qwen's
and Gemma's serializations on one and several threads, escapes, surrogates, string merges, a missing merge, and the JSON
it leaves to Python, which then answers as json.loads does."""

import json

import numpy as np
import pytest

from halo import env
from halo.model_loading import bpe_model_json
from halo.model_loading.bpe_model_json import bpe_model_from_spec, parse_bpe_model, start_bpe_model_json_compile
from tests.common.models import GEMMA4_26B_A4B, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

# JSON the reader takes: each reads as json.loads and dict lookups read it.
_TAKEN = {
    "escapes": r'{"model": {"vocab": {"a\"b": 0, "\\": 1, "\/": 2, "\b\f\n\r\t": 3, "é": 4, "éx": 5}, "merges": []}}',
    "a surrogate pair joined": r'{"model": {"vocab": {"😀": 0, "\ud83d": 1, "\ude00": 2}, "merges": [["\ud83d", "\ude00"]]}}',
    "lone surrogates kept apart": r'{"model": {"vocab": {"\ud83d": 1, "\ude00": 2, "\ud83dA": 3}, "merges": []}}',
    "string merges split at the first space": '{"model": {"vocab": {"a": 0, "b": 1, "ab": 2, "a b": 3, "bab": 4}, '
    '"merges": ["a b", "b ab"]}}',
    "a merge naming a token outside the vocabulary": '{"model": {"vocab": {"a": 0, "b": 1}, "merges": [["a", "b"]]}}',
    "negative and int64 ids": '{"model": {"vocab": {"a": -5, "b": 9223372036854775807, "ab": -0}, "merges": [["a", "b"]]}}',
    "merges before the vocabulary, braces in strings": '{"x": [1, {"model": 2}], "model": {"merges": [["a", "b"]], '
    '"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}}, "z": "}"}',
    "raw non-ASCII": '{"model": {"vocab": {"中文": 0, "Ġthe": 1, "Ġ": 2, "the": 3}, "merges": [["Ġ", "the"]]}}',
    "empty": '{"model": {"vocab": {}, "merges": []}}',
}
# JSON the reader leaves to Python.
_LEFT_TO_PYTHON = {
    "a duplicate name": '{"model": {"vocab": {"a": 0, "a": 1}, "merges": []}}',
    "a float id": '{"model": {"vocab": {"a": 1.0}, "merges": []}}',
    "an exponent id": '{"model": {"vocab": {"a": 1e2}, "merges": []}}',
    "a leading zero": '{"model": {"vocab": {"a": 01}, "merges": []}}',
    "an id past int64": '{"model": {"vocab": {"a": 9223372036854775808}, "merges": []}}',
    "a raw control character": '{"model": {"vocab": {"a\tb": 0}, "merges": []}}',
    "an unknown escape": r'{"model": {"vocab": {"a\qb": 0}, "merges": []}}',
    "a merge of three names": '{"model": {"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b", "c"]]}}',
    "a string merge without a space": '{"model": {"vocab": {"a": 0}, "merges": ["ab"]}}',
    "no model": '{"normalizer": null}',
    "a word-level model": '{"model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"}}',
    "a unigram model": '{"model": {"type": "Unigram", "vocab": [["a", -1.0]]}}',
    "two models": '{"model": {"vocab": {}, "merges": []}, "model": {"vocab": {"a": 0}, "merges": []}}',
    "data after the object": '{"model": {"vocab": {}, "merges": []}} x',
}


def _c_read(serialized: str, threads: int = 4):
    library = bpe_model_json._bound(start_bpe_model_json_compile().result())
    return bpe_model_json._read(library, serialized.encode("utf-8", "surrogatepass"), threads)


def _assert_same(got, want, names) -> None:
    for field in ("names", "name_offsets", "code_points", "code_point_offsets", "ids"):
        np.testing.assert_array_equal(getattr(got, field), getattr(want, field), err_msg=field)
    assert (got.merges is None) == (want.merges is None)
    if want.merges is not None:
        np.testing.assert_array_equal(got.merges, want.merges)
    assert got.spec == want.spec
    for name in names:
        assert got.find(name) == want.find(name), name


@pytest.mark.parametrize("threads", [1, 7])
@pytest.mark.parametrize("name", [QWEN3_0_6B, GEMMA4_26B_A4B])
def test_a_tokenizer_serialization_reads_as_json_loads_reads_it(name, threads):
    serialized = load_cached_tokenizer(name).backend_tokenizer.to_str()
    got = _c_read(serialized, threads)
    assert got is not None and got.merges is not None
    vocab = json.loads(serialized)["model"]["vocab"]
    _assert_same(got, bpe_model_from_spec(json.loads(serialized)), [*list(vocab)[::997], "not in it", ""])


@pytest.mark.parametrize("name", [QWEN3_0_6B, GEMMA4_26B_A4B])
def test_the_reader_compiled_in_units_at_o1_reads_as_the_one_whole_at_o2(name, monkeypatch):
    serialized = load_cached_tokenizer(name).backend_tokenizer.to_str()
    builds, reads = [], []
    compile_ = bpe_model_json.start_c_library_compile
    monkeypatch.setattr(
        bpe_model_json,
        "start_c_library_compile",
        lambda *args: builds.append((args[2][0], len(args[3]) if len(args) > 3 else 0)) or compile_(*args),
    )
    for on in (True, False):
        if not on:
            monkeypatch.setenv(env.NATIVE_COMPILE_UNITS, "0")
        reads.append(_c_read(serialized, 4))
    assert builds == [("-O1", 4), ("-O2", 0)]
    assert reads[0] is not None and reads[0].merges is not None
    _assert_same(reads[0], reads[1], [*list(json.loads(serialized)["model"]["vocab"])[::997], "not in it", ""])


@pytest.mark.parametrize("text", _TAKEN.values(), ids=_TAKEN.keys())
def test_json_the_reader_takes_reads_as_json_loads_reads_it(text):
    got = _c_read(text)
    assert got is not None
    _assert_same(got, bpe_model_from_spec(json.loads(text)), [*json.loads(text)["model"]["vocab"], "zz", "\ud83d"])


@pytest.mark.parametrize("text", _LEFT_TO_PYTHON.values(), ids=_LEFT_TO_PYTHON.keys())
def test_json_the_reader_leaves_to_python_gets_json_loads_answer(text):
    assert _c_read(text) is None
    try:
        want = bpe_model_from_spec(json.loads(text))
    except (ValueError, OverflowError) as exc:
        with pytest.raises(type(exc)):
            parse_bpe_model(text, 2)
    else:
        _assert_same(parse_bpe_model(text, 2), want, ["a", "zz"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
