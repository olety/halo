#!/usr/bin/env python3
"""encode_texts: each text's ids as ``tokenizer(text, add_special_tokens=False, truncation=False)`` gives them, in one
batch for a stock fast tokenizer and one call per text for any other."""

import copyreg
import sys

import dill
import pytest
from multiprocess.reduction import ForkingPickler

from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_backend import encode_texts, is_stock_fast_tokenizer
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer
from tests.cpu.word_level_tokenizer import build_word_level_tokenizer

TEXTS = [
    "Hello, world.",
    "  spaced\n\ttext \r\n",
    "<|im_start|>user\nHi<|im_end|>",
    "Ünïcodé — “quotes” and emoji 🚀🔥 漢字かな",
    "word " * 300,
    " ",
]


def _called(tokenizer, texts):
    return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


@pytest.fixture
def tokenizer():
    return load_cached_tokenizer(QWEN3_0_6B)


def test_a_stock_fast_tokenizer_encodes_a_batch_with_the_ids_of_its_call(tokenizer):
    assert is_stock_fast_tokenizer(tokenizer)
    assert encode_texts(tokenizer, TEXTS) == _called(tokenizer, TEXTS)
    assert encode_texts(tokenizer, []) == []


def test_backend_truncation_and_padding_are_dropped_as_the_call_drops_them(tokenizer):
    expected = _called(tokenizer, TEXTS)
    tokenizer.backend_tokenizer.enable_truncation(max_length=4)
    tokenizer.backend_tokenizer.enable_padding(length=4096)
    assert encode_texts(tokenizer, TEXTS) == expected


@pytest.mark.parametrize("split", [False, True])
def test_special_tokens_split_as_the_call_splits_them(tokenizer, split):
    tokenizer.split_special_tokens = split
    special = ["<|im_start|>user<|im_end|>"]
    assert encode_texts(tokenizer, special) == _called(tokenizer, special)
    assert (len(encode_texts(tokenizer, special)[0]) > 3) is split


def test_a_tokenizer_overriding_its_call_gets_it_once_per_text(tokenizer):
    class MarkedTokenizer(type(tokenizer)):
        def __call__(self, text=None, **kwargs):
            assert isinstance(text, str)
            encoded = super().__call__(text, **kwargs)
            encoded["input_ids"] = [7, *encoded["input_ids"]]
            return encoded

    tokenizer.__class__ = MarkedTokenizer
    assert not is_stock_fast_tokenizer(tokenizer)
    assert [ids[0] for ids in encode_texts(tokenizer, ["a b", "c"])] == [7, 7]


class _RecordingBackend:
    """Forwards to a Rust backend and records each encode method read off it."""

    def __init__(self, backend):
        object.__setattr__(self, "_backend", backend)
        object.__setattr__(self, "encodes", [])

    def __getattr__(self, name):
        if name.startswith("encode"):
            self.encodes.append(name)
        return getattr(self._backend, name)

    def __setattr__(self, name, value):
        setattr(self._backend, name, value)


def test_a_stock_fast_tokenizer_encodes_a_batch_in_one_backend_call_without_offsets():
    """``encode_batch_fast`` leaves out the character offsets that the call's ``encode_batch`` computes."""
    tokenizer = build_word_level_tokenizer(["a", "b"])
    texts = ["a b", "b", "a a"]
    expected = _called(tokenizer, texts)
    tokenizer._tokenizer = _RecordingBackend(tokenizer.backend_tokenizer)
    assert is_stock_fast_tokenizer(tokenizer)
    assert encode_texts(tokenizer, texts) == expected
    assert tokenizer.backend_tokenizer.encodes == ["encode_batch_fast"]


@pytest.mark.parametrize("split", [False, True])
def test_an_added_special_token_splits_as_the_call_splits_it_without_a_hub_tokenizer(split):
    """The backend starts set the other way, as a call with the other setting leaves it."""
    tokenizer = build_word_level_tokenizer(["a", "b"], special_tokens=["<s1>"])
    tokenizer.split_special_tokens = split
    tokenizer.backend_tokenizer.encode_special_tokens = not split
    texts = ["a <s1> b", "<s1>"]
    batched = encode_texts(tokenizer, texts)
    assert batched == _called(tokenizer, texts)
    assert (tokenizer.convert_tokens_to_ids("<s1>") in batched[0]) is not split
    assert batched[0][0::2] == [2, 3]


def test_an_in_memory_fast_tokenizer_encodes_a_batch_with_the_ids_of_its_call_whatever_its_backend_settings():
    """Needs no cached hub tokenizer."""
    tokenizer = build_word_level_tokenizer(["a", "b", "c"])
    texts = ["a b c a", "c", " ", "b b d"]
    expected = _called(tokenizer, texts)
    tokenizer.backend_tokenizer.enable_truncation(max_length=2)
    tokenizer.backend_tokenizer.enable_padding(length=16)
    assert is_stock_fast_tokenizer(tokenizer)
    assert encode_texts(tokenizer, texts) == expected
    assert expected[0] == [2, 3, 4, 2]


@pytest.mark.parametrize(
    "step",
    [
        "_get_padding_truncation_strategies",
        "_eventual_warn_about_too_long_sequence",
        "_encode_plus",
        "set_truncation_and_padding",
        "_convert_encoding",
        "backend_tokenizer",
        "_switch_to_input_mode",
        "__reduce__",
        "__reduce_ex__",
        "__getstate__",
        "__setstate__",
    ],
)
def test_a_fast_tokenizer_overriding_an_encode_step_encodes_through_its_call(step):
    """An override may change ids (an input-mode switch may install a normalizer, a reduction may rebuild the tokenizer
    from its files): the stock batch is not taken."""
    tokenizer = build_word_level_tokenizer(["a"])
    assert is_stock_fast_tokenizer(tokenizer)
    tokenizer.__class__ = type("SteppedTokenizer", (type(tokenizer),), {step: lambda self, *args, **kwargs: None})
    assert not is_stock_fast_tokenizer(tokenizer)


def test_the_call_enters_no_tokenizer_method_but_the_steps_the_stock_check_compares():
    """A transformers release that adds a step to the call fails here, until the check compares that step too."""
    tokenizer = build_word_level_tokenizer(["a"])
    entered = set()

    def record(frame, event, arg):
        if event == "call" and frame.f_locals.get("self") is tokenizer:
            entered.add((frame.f_code.co_name, frame.f_locals.get("key")))

    sys.setprofile(record)
    try:
        tokenizer("a a", add_special_tokens=False, truncation=False)
    finally:
        sys.setprofile(None)
    compared = {name for _, names in tokenizer_backend._FAST_ENCODE_STEPS for name in names}
    # The call's lookup of an input-mode switch, which the stock check makes too.
    assert {(name, key) for name, key in entered if name not in compared} == {("__getattr__", "_switch_to_input_mode")}


def test_an_encode_step_set_on_the_instance_keeps_the_call():
    tokenizer = build_word_level_tokenizer(["a"])
    original = tokenizer._encode_plus
    tokenizer._encode_plus = lambda *args, **kwargs: original(*args, **kwargs)
    assert not is_stock_fast_tokenizer(tokenizer)


@pytest.mark.parametrize("table", ["copyreg", "pool-pickler", "dill"])
@pytest.mark.parametrize("registered", ["tokenizer", "backend"])
def test_a_reducer_registered_for_the_tokenizer_or_its_backend_keeps_the_call(monkeypatch, table, registered):
    """A map task's pickle takes a registered reduction over the class's own, which a worker handed the mapping
    process's tokenizer would skip."""
    tokenizer = build_word_level_tokenizer(["a"])
    kind = type(tokenizer) if registered == "tokenizer" else type(tokenizer.backend_tokenizer)
    reducers = {
        "copyreg": copyreg.dispatch_table,
        "pool-pickler": ForkingPickler._extra_reducers,
        "dill": dill.Pickler.dispatch,
    }[table]
    monkeypatch.setitem(reducers, kind, lambda obj: (kind, ()))
    assert not is_stock_fast_tokenizer(tokenizer)


def test_a_text_over_the_model_length_warns_as_the_call_warns():
    """transformers warns once per tokenizer and records it in ``deprecation_warnings``."""
    warned = "sequence-length-is-longer-than-the-specified-maximum"
    called, batched = build_word_level_tokenizer(["a"]), build_word_level_tokenizer(["a"])
    for tokenizer in (called, batched):
        tokenizer.model_max_length = 2
    encode_texts(batched, ["a", "a a"])
    assert not batched.deprecation_warnings.get(warned)
    _called(called, ["a a a"])
    encode_texts(batched, ["a", "a a a", "a"])
    assert batched.deprecation_warnings.get(warned) is called.deprecation_warnings.get(warned) is True


def test_a_custom_tokenizer_reusing_its_returned_list_gets_each_text_its_own_ids():
    class ListReusingTokenizer:
        def __init__(self):
            self.ids = []

        def __call__(self, text, add_special_tokens=True, truncation=False):
            self.ids[:] = [len(text)]
            return {"input_ids": self.ids}

    assert encode_texts(ListReusingTokenizer(), ["ab", "cdef"]) == [[2], [4]]


def test_a_custom_tokenizer_gets_one_call_per_text_and_none_for_no_text():
    calls = []

    class ScalarTokenizer:
        def __call__(self, text, add_special_tokens=True, truncation=False):
            calls.append(text)
            return {"input_ids": [len(word) for word in text.split()]}

    assert encode_texts(ScalarTokenizer(), ["ab c", "def"]) == [[2, 1], [3]]
    assert encode_texts(ScalarTokenizer(), []) == []
    assert calls == ["ab c", "def"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
