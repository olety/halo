#!/usr/bin/env python3
"""The C byte-level BPE encoder against the Rust backend it stands in for: every ASCII string of up to two characters
and every triple of edge characters, texts with non-ASCII spans and added tokens, cut rows, the text bake through it,
a Gemma tokenizer handed to the Gemma encoder, and the warning that keeps the Rust backend where it cannot run."""

import itertools
import json
import logging
import mmap
import os
import pickle
import random
import shutil
import signal
import string
import subprocess
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from halo import env
from halo.data.pipeline import text_rows
from halo.data.pipeline.map_cache_key import map_cache_file_name, stamp_cache_key, transform_cache_name
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import byte_level_bpe, gemma_spm_bpe, native_build, tokenizer_backend
from halo.model_loading.bpe_model_json import bpe_model_from_spec, parse_bpe_model
from halo.model_loading.byte_level_bpe import resolve_byte_level_bpe_encoder
from halo.model_loading.gemma_spm_bpe import GemmaSpmEncoder
from halo.model_loading.tokenizer_backend import encode_texts
from tests.common.gloo import run_gloo_ranks
from tests.common.models import GEMMA4_26B_A4B, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer
from tests.cpu.word_level_tokenizer import build_word_level_tokenizer

# Characters each regex alternative and cut rule turns on, non-ASCII ones NFC or the regex's classes treat apart, and
# added tokens whole and cut short.
_EDGE = list("aZstrvel07' \t\n\r\v\f.<|\0\x1c")
_WIDE = ["é", "é", "́", " ", "\u0085", " ", "　", "中文", "🚀", "K", ";", "ſ", "’"]
_WIDE += list("\u0661\u00b2\u2163\u0338\u1fef\u2029\u2000\u1680\u200b\ufeff\u00ad\uac00")
_WIDE += list("“”–—…ª²¼\u00ad×")
# The characters the C encoder reads itself: Latin-1 Supplement and two runs of General Punctuation.
_SIMPLE = [chr(code) for code in (*range(0xA0, 0x100), *range(0x2010, 0x2028), *range(0x2030, 0x205F))]
# Texts beside a cut the fuzz draws rarely: contractions of three characters, digits and composing marks next to
# ASCII, Unicode whitespace, whitespace runs beside a span, and words past the 32 bytes the cache keeps.
_NAMED = ["'re", "'rE", "'VE", "'Ll", "1\u0661", "12\u0662 3", "a1\u00b2", "x\u2163y", "a<\u0338b", "x=\u0338"]
_NAMED += ["a\u1fef", "a\u2029 b", "z\u2000 z", "a\u1680\n", "a \u0085\r\n", "\u00e9a   ", "word\u3000", "x\n \u00e9"]
_NAMED += ["a" * 33, "Supercalifragilisticexpialidocious!", "\u00e9" + "a" * 40 + " " + "b" * 40]
_ADDED = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|im", "<thin"]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(QWEN3_0_6B)


@pytest.fixture(scope="module")
def encoder(tokenizer):
    return resolve_byte_level_bpe_encoder(tokenizer)


def _rows(encoder, texts, eos=(), cap=None, threads=1):
    column = texts if isinstance(texts, pa.Array | pa.ChunkedArray) else pa.array(texts, pa.large_string())
    pieces = encoder.encode_column(column, list(eos), cap, threads)
    assert all(ids.dtype == np.int32 and offsets.dtype == np.int32 and offsets[0] == 0 for ids, offsets in pieces)
    return [ids[start:end].tolist() for ids, offsets in pieces for start, end in itertools.pairwise(offsets)]


def test_encode_column_writes_ids_and_offsets_into_the_buffers_allocate_makes(encoder):
    texts = [f"row {n}: " + "abc def, " * (n % 17) for n in range(500)]
    made = []

    def allocate(count, dtype):
        made.append(np.empty(count, dtype))
        return made[-1]

    pieces = encoder.encode_column(pa.array(texts, pa.large_string()), [7], None, 4, allocate)
    rows = [ids[start:end].tolist() for ids, offsets in pieces for start, end in itertools.pairwise(offsets)]
    assert rows == _rows(encoder, texts, eos=[7], threads=4)
    assert made and all(
        any(np.shares_memory(part, buffer) for buffer in made) for piece in pieces for part in piece
    ), "a piece is not in the buffers allocate made"


def _fuzz(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    pools = [rng.choices((_EDGE, _WIDE, _ADDED), weights=(80, 17, 3), k=30) for _ in range(count)]
    return ["".join(rng.choice(pool) for pool in row[: rng.randint(1, 30)]) for row in pools]


def test_every_short_ascii_string_and_edge_triple_encodes_as_the_rust_backend(tokenizer, encoder):
    ascii_characters = [chr(code) for code in range(128)]
    texts = ascii_characters + ["".join(pair) for pair in itertools.product(ascii_characters, repeat=2)]
    texts += ["".join(triple) for triple in itertools.product(_EDGE, repeat=3)]
    assert _rows(encoder, texts) == encode_texts(tokenizer, texts)


@pytest.mark.parametrize("split_special_tokens", [False, True])
def test_texts_with_non_ascii_spans_and_added_tokens_encode_as_the_rust_backend(
    tokenizer, encoder, monkeypatch, split_special_tokens
):
    monkeypatch.setattr(tokenizer, "split_special_tokens", split_special_tokens)
    texts = _fuzz(4000, seed=split_special_tokens) + ["Ünïcodé — “quotes” 🚀 漢字 <|im_start|>user", "word " * 300]
    assert _rows(encoder, texts) == encode_texts(tokenizer, texts)


def test_a_long_s_after_an_apostrophe_encodes_as_the_rust_backend(tokenizer, encoder):
    # U+017F folds to "s" under the contraction group's case-insensitive match, so "'\u017f" splits as "'s" does; the
    # only other code points whose simple fold is one of s t r e v m l d are those ASCII letters' capitals.
    long_s = "\u017f"
    texts = [
        f"A'{long_s}x",
        f"it'{long_s}",
        f"'{long_s}",
        f"x'{long_s}t",
        f"'{long_s}'{long_s} '{long_s}",
        f"DON'{long_s}",
    ]
    texts += [f"{a}'{b}{c}" for a in ("I", "we", "3") for b in "STREVMLD" for c in ("", "x", " y")]
    assert _rows(encoder, texts) == encode_texts(tokenizer, texts)


def test_named_texts_beside_a_cut_encode_as_the_rust_backend(tokenizer, encoder):
    rng = random.Random(17)
    texts = _NAMED + ["".join(rng.choices(string.ascii_lowercase, k=20)) for _ in range(20)]
    assert _rows(encoder, texts) == encode_texts(tokenizer, texts)


def test_ascii_words_beside_non_ascii_characters_encode_as_the_rust_backend(tokenizer, encoder):
    # A row holding a non-ASCII character goes to the Unicode lexer, which cuts a word on ASCII text by the ASCII branches
    # until they read a byte past ASCII or one an added token may start with: each edge pair on every side of each.
    pairs = ["".join(pair) for pair in itertools.product(_EDGE, repeat=2)]
    texts = [text for wide in _WIDE for pair in pairs for text in (pair + wide, wide + pair, pair[0] + wide + pair[1])]
    texts += [added + pair + "é" for added in _ADDED for pair in pairs]
    assert _rows(encoder, texts) == encode_texts(tokenizer, texts)


def _sent_to_rust(monkeypatch) -> list[str]:
    sent = []
    batches = byte_level_bpe.encode_text_batches
    monkeypatch.setattr(
        byte_level_bpe,
        "encode_text_batches",
        lambda tok, texts, threads: sent.extend(t for batch in texts for t in batch) or batches(tok, texts, threads),
    )
    return sent


def test_simple_characters_encode_in_c_as_the_rust_backend(tokenizer, encoder, monkeypatch):
    texts = (
        _SIMPLE
        + [a + c + b for c in _SIMPLE for a in _EDGE for b in _EDGE]
        + [c + d for c in _SIMPLE for d in _SIMPLE]
    )
    sent = _sent_to_rust(monkeypatch)
    assert _rows(encoder, texts) == encode_texts(tokenizer, texts)
    assert sent == []


def test_a_row_with_a_combining_mark_is_normalized_and_encoded_in_c(tokenizer, encoder, monkeypatch):
    marks = ["\u0301", "\u0338", "\u0301\u0327", "\u0327\u0301"]
    texts = [a + c + mark + b for c in _SIMPLE for mark in marks for a, b in (("x", " y"), (" ", "."), ("1", "1"))]
    texts += ["\u212b and \u2126", "cafe\u0301 " * 400, "\u1100\u1161\u11a8 x", "e\u0301" * 50_000]
    sent = _sent_to_rust(monkeypatch)
    assert _rows(encoder, texts, threads=3) == encode_texts(tokenizer, texts)
    assert sent == []


def _left_for_nfc(monkeypatch) -> list[str]:
    """The rows the C side leaves for a code point NFC may change, as Python checks them from here on."""
    calls = []
    normalize = byte_level_bpe._known_nfc
    monkeypatch.setattr(byte_level_bpe, "_known_nfc", lambda text: calls.append(text) or normalize(text))
    return calls


def test_a_row_the_nfc_check_proves_nfc_stays_in_c(tokenizer, encoder, monkeypatch):
    # Marks in canonical order that NFC composes with nothing: the quick check proves the first six NFC; in the rest a
    # Maybe code point (a nukta whose composite is excluded, U+0301 and U+0300 after "x", Tamil's AA after KA, a
    # trailing jamo after an LVT syllable) composes with no starter before it.
    kept = ["नमस्ते दुनिया", "مَرْحَبًا بِكُمْ", "ש\u05b8\u05c1לוֹם", "a\u0334 b", "ಕನ್ನಡ", "தமிழ்"]
    kept += ["मंज़िल", "x\u0301", "x\u0316\u0300", "\u0b95\u0bbe", "\uac01\u11a8"]
    # Two marks out of canonical order, or a Maybe code point NFC composes (e + U+0301, Tamil's E + AA, Hangul's L + V,
    # U+0300 past a lower mark onto "a", U+0323 that reorders before the U+0301 inside é): Python's NFC decides.
    left = ["ש\u05c1\u05b8לוֹם", "a\u0300\u0316", "\u0f40\u0f72\u0f71", "e\u0301", "\u0bc6\u0bbe", "\u1100\u1161"]
    left += ["a\u0316\u0300", "\u00e9\u0323"]
    calls = _left_for_nfc(monkeypatch)
    assert _rows(encoder, kept + left, threads=2) == encode_texts(tokenizer, kept + left)
    assert sorted(calls) == sorted(left)


def test_rows_of_marks_in_any_order_encode_as_the_rust_backend(tokenizer, encoder, monkeypatch):
    rng = random.Random(15)
    marks = [chr(cp) for cp in range(0x300, 0x2000) if unicodedata.combining(chr(cp))] + ["\u093c", "\u0f71", "\u05c1"]
    # Maybe code points of class 0 and the starters they compose with (Tamil, Kannada, Hangul jamo and syllables).
    marks += ["\u0bbe", "\u0bd7", "\u0cd5", "\u1161", "\u1175", "\u11a8", "\u11c2"]
    letters = [*"aeiouxyz <>", "क", "ש", "ب", "ಕ", "த", "é", "ê", "Å", "\u212b", "\u0f40"]
    letters += ["\u0bc6", "\u0bc7", "\u0cbf", "\u1100", "\u1112", "\uac00", "\uac01", "\u1ee5", "\u01d7"]
    texts = [
        "".join(rng.choice(marks if rng.random() < 0.4 else letters) for _ in range(rng.randint(1, 24)))
        for _ in range(3000)
    ]
    calls = _left_for_nfc(monkeypatch)
    assert _rows(encoder, texts, threads=3) == encode_texts(tokenizer, texts)
    assert 0 < len(calls) < len(texts)


def test_a_row_with_a_combining_mark_and_an_added_token_goes_to_rust(tokenizer, encoder, monkeypatch):
    # NFC joins ">" and U+0338 into U+226F: matched before normalization, "<|im_end|>" would not be matched after it.
    texts = ["x<|im_end|>\u0338", "cafe\u0301 <think>"]
    # "<" and U+0338 join into U+226E, but no added token occurs: the row stays in C.
    texts_in_c = ["<\u0338 a", "a <\u0338 <|im_en \u0301", "x<thin\u0301k>"]
    sent = _sent_to_rust(monkeypatch)
    assert _rows(encoder, texts + texts_in_c) == encode_texts(tokenizer, texts + texts_in_c)
    assert sent == texts


def test_a_row_python_cannot_normalize_goes_through_the_tokenizers_normalizer(tokenizer, encoder, monkeypatch):
    # U+16D63 + U+16D68 and U+113C2 + U+113B8 compose in Unicode 16.0; a Python whose database is older does not know
    # them. The C side proves the second row NFC under 16.0 (U+0301 blocks U+113B8 from U+113C2), and so under every
    # version: it never reaches Python.
    texts = ["\U00016d63\U00016d68 cafe\u0301", "x\U000113c2\u0301\U000113b8", "e\u0301 \u212b \u1e0b\u0323"]
    texts += ["x\U000113c2\U000113b8"]
    calls = []
    normalize = byte_level_bpe._known_nfc
    monkeypatch.setattr(byte_level_bpe, "_known_nfc", lambda text: calls.append(text) or normalize(text))
    assert _rows(encoder, texts, threads=2) == encode_texts(tokenizer, texts)
    assert sorted(calls) == sorted(texts[:1] + texts[2:])


def test_a_range_the_c_side_wrote_whole_is_returned_as_its_own_buffers(tokenizer, encoder):
    texts = ["plain words"] * 50 + ["cafe\u0301 <think>"] + ["more words"] * 50
    pieces = encoder.encode_column(pa.array(texts, pa.large_string()), [], None, 2)
    # Two threads, four ranges each: the range holding the row Rust encodes is cut around it into two views of its
    # buffer, that row's ids a piece between them; the other ranges are C's buffers whole.
    assert len(pieces) == 10
    assert sum(ids.base is not None for ids, _ in pieces) == 9
    assert _rows(encoder, texts, threads=2) == encode_texts(tokenizer, texts)


@pytest.mark.parametrize("threads", [1, 3])
def test_ranges_with_fallback_and_empty_rows_keep_every_other_row_as_a_view(tokenizer, encoder, threads):
    rows = ["cafe\u0301", "", "a <think> b", "x", "\u00e9\u0301 y", None, "zzz", "cafe\u0301 <think>"]
    texts = [rows[(7 * index) % len(rows)] for index in range(400)]
    kept = [text for text in texts if text]
    eos = [tokenizer.eos_token_id]
    pieces = encoder.encode_column(pa.array(texts, pa.large_string()), [], None, threads)
    assert all(len(offsets) > 1 and (np.diff(offsets) > 0).all() for _, offsets in pieces)
    assert _rows(encoder, texts, (), None, threads) == encode_texts(tokenizer, kept)
    assert _rows(encoder, texts, eos, 5, threads) == [ids[:5] + eos for ids in encode_texts(tokenizer, kept)]
    assert _rows(encoder, texts, eos, 0, threads) == [eos] * len(kept)
    assert _rows(encoder, texts, (), 0, threads) == []


def test_a_batch_holding_each_text_twice_encodes_both_copies_alike(tokenizer, encoder):
    rng = random.Random(13)
    words = [
        " ".join("".join(rng.choices(string.ascii_letters, k=rng.randint(2, 40))) for _ in range(5))
        for _ in range(2000)
    ]
    texts = words + _fuzz(2000, seed=13)
    assert _rows(encoder, texts + texts) == encode_texts(tokenizer, texts) * 2


@pytest.mark.parametrize("cap", [None, 0, 3, -2, 2**64, -(2**64)])
def test_rows_are_cut_as_a_slice_cuts_them_and_end_with_eos(tokenizer, encoder, cap):
    texts = ["Hello there, world.", "naïve café", "x", "<think>yes</think>"]
    eos = [tokenizer.eos_token_id]
    assert _rows(encoder, texts, eos, cap) == [ids[:cap] + eos for ids in encode_texts(tokenizer, texts)]
    assert _rows(encoder, texts, (), cap) == [row for ids in encode_texts(tokenizer, texts) if (row := ids[:cap])]


def test_truncation_and_padding_set_on_the_backend_leave_the_ids_alike(tokenizer):
    configured = load_cached_tokenizer(QWEN3_0_6B)
    configured.backend_tokenizer.enable_truncation(max_length=3)
    configured.backend_tokenizer.enable_padding(length=64)
    texts = _fuzz(300, seed=11)
    assert _rows(resolve_byte_level_bpe_encoder(configured), texts) == encode_texts(tokenizer, texts)


def test_the_batch_writes_its_declared_id_type_through_the_encoder(tokenizer, encoder):
    batch = {"text": _fuzz(200, seed=5)}
    value_types = {"input_ids": "int64", "attention_mask": "int8"}
    args = {"tokenizer": tokenizer, "text_field": "text", "eos": [tokenizer.eos_token_id], "cap": 8}
    rust = text_rows._tokenize_text_batch(batch, **args, value_types=value_types)
    native = text_rows._tokenize_text_batch(batch, **args, value_types=value_types, byte_level_bpe_encoder=encoder)
    assert native == rust


def test_an_encoder_refuses_a_tokenizer_whose_added_tokens_changed(tokenizer):
    changed = load_cached_tokenizer(QWEN3_0_6B)
    encoder = resolve_byte_level_bpe_encoder(changed)
    changed.add_tokens(["hello"])
    assert encode_texts(changed, ["say hello"]) != encode_texts(tokenizer, ["say hello"])
    with pytest.raises(RuntimeError, match="added tokens changed after its C encoder was built"):
        _rows(encoder, ["say hello"])


def test_the_map_cache_name_is_the_same_with_and_without_the_encoder(tokenizer, encoder):
    native = text_rows.build_text_batch_processor(tokenizer, max_length=16, byte_level_bpe_encoder=encoder)
    rust = text_rows.build_text_batch_processor(tokenizer, max_length=16)
    assert native.keywords["byte_level_bpe_encoder"] is not None and rust.keywords["byte_level_bpe_encoder"] is None
    source = Dataset.from_dict({"text": ["a"]})
    assert map_cache_file_name("map", native, source, None, {}) == map_cache_file_name("map", rust, source, None, {})


def _prebuild(tokenizer):
    byte_level_bpe.prebuild_byte_level_bpe_encoder(tokenizer)
    return byte_level_bpe._prebuilds[-1]


def test_a_prebuilt_encoder_serves_only_its_own_unchanged_tokenizer(caplog):
    loaded, twin = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(QWEN3_0_6B)
    assert loaded is not twin
    first = _prebuild(loaded)
    assert resolve_byte_level_bpe_encoder(loaded) is first.built[0] and byte_level_bpe._prebuilds == []
    other = _prebuild(loaded)
    assert resolve_byte_level_bpe_encoder(twin) not in (None, other.built[0])
    changed = _prebuild(loaded)
    loaded.add_tokens(["hello"], special_tokens=True)
    rebuilt = resolve_byte_level_bpe_encoder(loaded)
    assert rebuilt not in (None, changed.built[0])
    assert _rows(rebuilt, ["say hello"]) == encode_texts(loaded, ["say hello"])
    _prebuild(twin)
    twin.backend_tokenizer.normalizer = normalizers.NFKC()
    with caplog.at_level(logging.INFO, logger=byte_level_bpe.__name__):
        assert resolve_byte_level_bpe_encoder(twin) is None
    assert "its normalizer NFKC is neither NFC nor absent" in caplog.text


def test_the_cache_name_signed_on_the_prebuild_thread_is_the_one_computed_without_it(monkeypatch):
    signed, plain = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(QWEN3_0_6B)
    source = Dataset.from_dict({"text": ["a"]})
    stamp_cache_key(source, "stamp")

    def name(tokenizer):
        return transform_cache_name("tokenizing train", source, {"tokenizer": tokenizer, "max_length": 16}, "run")

    expected = name(plain)
    _prebuild(signed)
    byte_level_bpe.join_byte_level_bpe_prebuilds()
    computed = []
    content_signature = tokenizer_backend._content_signature

    def counted(text):
        computed.append(text)
        return content_signature(text)

    monkeypatch.setattr(tokenizer_backend, "_content_signature", counted)
    assert name(signed) == expected and computed == []
    for tokenizer in (signed, plain):
        tokenizer.add_tokens(["hello"], special_tokens=True)
    assert name(signed) == name(plain) != expected and len(computed) == 2


def test_a_cache_name_asked_while_the_prebuild_signs_waits_for_its_signature(monkeypatch):
    signed, plain = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(QWEN3_0_6B)
    source = Dataset.from_dict({"text": ["a"]})
    stamp_cache_key(source, "stamp")

    def name(tokenizer):
        return transform_cache_name("tokenizing train", source, {"tokenizer": tokenizer, "max_length": 16}, "run")

    expected = name(plain)
    slow, computed = tokenizer_backend._parsed_content_signature, []
    monkeypatch.setattr(tokenizer_backend, "_parsed_content_signature", lambda state: time.sleep(0.5) or slow(state))
    content_signature = tokenizer_backend._content_signature
    monkeypatch.setattr(
        tokenizer_backend, "_content_signature", lambda text: computed.append(text) or content_signature(text)
    )
    _prebuild(signed)
    assert resolve_byte_level_bpe_encoder(signed) is not None, "the encoder is taken before the signing ends"
    assert name(signed) == expected and computed == [], "the cache name read the prebuild's signature"
    byte_level_bpe.join_byte_level_bpe_prebuilds()


def test_a_bake_through_the_c_encoder_reads_its_largest_id_not_the_vocabulary(monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    largest = max(tokenizer.get_vocab().values())
    assert resolve_byte_level_bpe_encoder(tokenizer).largest_id == largest

    def no_vocabulary():
        raise AssertionError("get_vocab() builds the whole vocabulary as a dict")

    monkeypatch.setattr(tokenizer, "get_vocab", no_vocabulary)
    config = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=16, num_proc=1)
    tokenized = tokenize_dataset(Dataset.from_dict({"text": ["one row", "", "two"]}), tokenizer, config)
    assert len(tokenized) == 2


def test_an_added_token_id_past_int32_keeps_the_rust_backend():
    spec = json.loads(load_cached_tokenizer(QWEN3_0_6B).backend_tokenizer.to_str())
    spec["added_tokens"][0]["id"] = 2**31
    assert byte_level_bpe._unsupported_reason(spec) == "an added token's id is outside int32"


class _UnhashableFastTokenizer(PreTrainedTokenizerFast):
    """A fast tokenizer that cannot be a dictionary key, as a class defining ``__eq__`` alone."""

    __hash__ = None


def test_a_tokenizer_that_cannot_be_a_weak_key_gets_its_signature_computed(tokenizer):
    unhashable = _UnhashableFastTokenizer(tokenizer_object=tokenizer.backend_tokenizer)
    serialized = unhashable.backend_tokenizer.to_str()
    with pytest.raises(TypeError):
        tokenizer_backend.sign_backend_ahead(unhashable, serialized)
    expected = tokenizer_backend._content_signature(serialized)
    assert tokenizer_backend.backend_content_signature(unhashable, serialized) == expected
    assert tokenizer_backend.backend_content_signature(1, serialized) == expected  # no weak reference to an int
    source = Dataset.from_dict({"text": ["a"]})
    stamp_cache_key(source, "stamp")
    assert transform_cache_name("tokenizing train", source, {"tokenizer": unhashable}, "run")


def test_a_child_forked_while_a_thread_holds_the_signature_lock_reads_signatures(tokenizer):
    serialized = tokenizer.backend_tokenizer.to_str()
    tokenizer_backend.sign_backend_ahead(tokenizer, serialized)
    with tokenizer_backend._signed_ahead_lock:
        child = os.fork()
        if child == 0:
            code = 1
            try:
                signal.alarm(20)  # a child stuck on the copied lock dies here instead of hanging the run
                signature = tokenizer_backend.backend_content_signature(tokenizer, serialized)
                code = 0 if signature == tokenizer_backend._content_signature(serialized) else 2
            finally:
                os._exit(code)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0, "the forked child could not read the signatures"


def test_a_bake_that_takes_no_encoder_joins_the_prebuild_before_it_maps(tokenizer):
    source = Dataset.from_dict({"text": _fuzz(50, seed=2), "input_ids": [[1]] * 50})
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=2)
    prebuilt = load_cached_tokenizer(QWEN3_0_6B)
    byte_level_bpe.prebuild_byte_level_bpe_encoder(prebuilt)
    tokenize_dataset(source, prebuilt, config)
    assert byte_level_bpe._prebuilds == []
    assert not [thread for thread in threading.enumerate() if thread.name == "byte-level-bpe-prebuild"]


def test_invalid_utf8_is_refused_as_the_rust_path_refuses_it(encoder):
    for raw in (b"ab\xc2\xc0cd", b"x\xe2AB y", b"\xc3A", b"ok \xe2\x80", b"\xff"):
        column = pa.Array.from_buffers(
            pa.large_string(), 1, [None, pa.py_buffer(np.array([0, len(raw)], np.int64).tobytes()), pa.py_buffer(raw)]
        )
        with pytest.raises(UnicodeDecodeError):
            _rows(encoder, column)


def test_an_encode_whose_rust_rows_raise_raises(tokenizer, monkeypatch):
    encoder = resolve_byte_level_bpe_encoder(load_cached_tokenizer(QWEN3_0_6B))

    def failing(*args):
        raise RuntimeError("the fallback encode failed")

    monkeypatch.setattr(byte_level_bpe, "encode_text_batches", failing)
    # A combining accent may change under NFC, and "<" may start an added token: the C side hands that row to Rust.
    with pytest.raises(RuntimeError, match="the fallback encode failed"):
        _rows(encoder, ["cafe\u0301 <think>", "plain"], threads=2)
    monkeypatch.undo()
    assert _rows(encoder, ["cafe\u0301 <think>", "plain"], threads=2) == encode_texts(
        tokenizer, ["cafe\u0301 <think>", "plain"]
    )


def test_a_selection_and_a_split_that_keeps_no_id_bake_through_the_map(tokenizer, encoder, caplog):
    source = Dataset.from_dict({"text": ["", None, *_fuzz(300, seed=9)]})
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=1)
    with caplog.at_level(logging.WARNING, logger=tokenization.__name__):
        selected = tokenize_dataset(source.select(range(2, 302, 3)), tokenizer, config)
    rows = [ids[:15] + [tokenizer.eos_token_id] for ids in encode_texts(tokenizer, _fuzz(300, seed=9)[::3])]
    assert list(selected["input_ids"]) == rows and "not in one call: its rows are a selection." in caplog.text
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(source.select([0, 1]), tokenizer, config)
    empty = PreprocessingConfig(
        model_name_or_path="test/model", mode="text", max_length=0, append_eos=False, num_proc=1
    )
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(source, tokenizer, empty)


def test_an_unpickled_encoder_is_rebuilt_and_encodes_alike(encoder):
    texts = _fuzz(200, seed=7)
    assert _rows(pickle.loads(pickle.dumps(encoder)), texts) == _rows(encoder, texts)


def _bakes_in_one_call(monkeypatch) -> list[int]:
    threads = []
    bake = tokenization.bake_text_rows
    monkeypatch.setattr(
        tokenization,
        "bake_text_rows",
        lambda *args, **kwargs: threads.append(kwargs["threads"]) or bake(*args, **kwargs),
    )
    return threads


@pytest.mark.parametrize("num_proc", [1, 2, 4, 16])
def test_the_text_bake_writes_the_rust_backend_rows_in_one_call_on_each_thread_count(
    tokenizer, encoder, monkeypatch, tmp_path, num_proc
):
    assert encoder is not None
    texts = [*_fuzz(3000, seed=num_proc), "", None, " \n"]
    source = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path="test/model", mode="text", max_length=16, append_eos=True, num_proc=num_proc
    )
    threads = _bakes_in_one_call(monkeypatch)
    tokenized = tokenize_dataset(source, tokenizer, config)
    baked = tokenized.with_format("arrow")[:]
    assert threads == [num_proc]
    assert len(tokenized.cache_files) == num_proc, "the bake writes one file per thread"
    eos = [tokenizer.eos_token_id]
    assert baked["input_ids"].to_pylist() == [
        ids[:15] + eos for ids in encode_texts(tokenizer, [t for t in texts if t])
    ]
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "rust"))
    monkeypatch.setattr(tokenization, "resolve_byte_level_bpe_encoder", lambda tokenizer: None)
    rust = PreprocessingConfig(
        model_name_or_path="test/model", mode="text", max_length=16, append_eos=True, num_proc=2
    )
    assert baked == tokenize_dataset(source, tokenizer, rust).with_format("arrow")[:]
    assert threads == [num_proc]


def test_a_text_past_the_one_call_bound_bakes_through_the_map_with_the_encoder_and_a_warning(
    tokenizer, encoder, monkeypatch, caplog
):
    source = Dataset.from_dict({"text": _fuzz(1500, seed=17)})
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=1)
    baked = tokenize_dataset(source, tokenizer, config).with_format("arrow")[:]
    longest = max(len(text.encode()) for text in source["text"])
    # One EOS id per row: the bound holds the longest text's ids at 3 * longest + 1.
    monkeypatch.setattr(tokenization, "_ONE_CALL_BOUND", 3 * longest + 2)
    assert tokenization._one_call_reason(source, config, tokenizer) is None
    monkeypatch.setattr(tokenization, "_ONE_CALL_BOUND", 3 * longest + 1)
    threads, encoded = _bakes_in_one_call(monkeypatch), []
    encode = byte_level_bpe.ByteLevelBpeEncoder.encode_column
    monkeypatch.setattr(
        byte_level_bpe.ByteLevelBpeEncoder, "encode_column", lambda *a: encoded.append(a[-1]) or encode(*a)
    )
    with caplog.at_level(logging.WARNING, logger=tokenization.__name__):
        assert tokenize_dataset(source, tokenizer, config).with_format("arrow")[:] == baked
    assert threads == [] and encoded and set(encoded) == {1}
    assert "through the batch map, not in one call: a text and its EOS id may reach 2**31 ids." in caplog.text


def test_texts_past_2_31_bytes_together_bake_in_one_call_while_memory_holds_their_ids(tokenizer, monkeypatch):
    """The bake writes a chunk per row range, so only a row's ids meet the int32 offsets. The 40 chunks share one
    80 MiB buffer: 3.1 GiB of text, never encoded."""
    text = pa.array(["word " * (1 << 24) + "end"], pa.string())
    # Fingerprinted by hand, as every reader of a source names its table: datasets would hash it by pickling it whole.
    source = Dataset(pa.table({"text": pa.chunked_array([text] * 40)}), fingerprint="text-past-2-31-bytes")
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=1)
    reserved = 4 * (40 * len(text[0].as_py()) + 40) + 40 * tokenization._ONE_CALL_ROW_BYTES
    assert reserved > 4 * 2**31
    for available, taken in [(2 * reserved, True), (2 * reserved - 1, False), (None, True)]:
        monkeypatch.setattr(tokenization, "available_memory_bytes", lambda available=available: available)
        reason = tokenization._one_call_reason(source, config, tokenizer)
        assert (reason is None) == taken, reason
    monkeypatch.setattr(tokenization, "available_memory_bytes", lambda: 2 * reserved - 1)
    assert tokenization._one_call_reason(source, config, tokenizer) == (
        f"its id buffers and row records would reserve {reserved} bytes, more than 50% of the {2 * reserved - 1} "
        "bytes of memory available"
    )


def test_a_bake_on_a_box_too_small_for_its_ids_takes_the_map_and_writes_the_same_rows(
    tokenizer, encoder, monkeypatch, caplog
):
    source = Dataset.from_dict({"text": _fuzz(1200, seed=29)})
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=2)
    text_bytes = sum(len(text.encode()) for text in source["text"])
    reserved = 4 * (text_bytes + len(source)) + len(source) * tokenization._ONE_CALL_ROW_BYTES
    bakes = _bakes_in_one_call(monkeypatch)
    monkeypatch.setattr(tokenization, "available_memory_bytes", lambda: 2 * reserved)
    baked = tokenize_dataset(source, tokenizer, config).with_format("arrow")[:]
    assert bakes == [2]
    monkeypatch.setenv("HF_DATASETS_CACHE", str(Path(os.environ["HF_DATASETS_CACHE"]) / "small"))
    monkeypatch.setattr(tokenization, "available_memory_bytes", lambda: 2 * reserved - 1)
    with caplog.at_level(logging.WARNING, logger=tokenization.__name__):
        assert tokenize_dataset(source, tokenizer, config).with_format("arrow")[:] == baked
    assert bakes == [2], "the second bake took the map"
    assert (
        f"not in one call: its id buffers and row records would reserve {reserved} bytes, more than 50%" in caplog.text
    )


def test_the_memory_rule_counts_each_rows_records_besides_its_ids(tokenizer, monkeypatch):
    source = Dataset.from_dict({"text": ["a"] * 1000})
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=1)
    ids = 4 * (1000 + 1000)
    reserved = ids + 1000 * tokenization._ONE_CALL_ROW_BYTES
    for available, taken in [(2 * ids, False), (2 * reserved - 1, False), (2 * reserved, True)]:
        monkeypatch.setattr(tokenization, "available_memory_bytes", lambda available=available: available)
        assert (tokenization._one_call_reason(source, config, tokenizer) is None) == taken, available


def test_a_range_of_one_byte_rows_keeps_its_ids_and_eos_within_the_range_bound(tokenizer, encoder, monkeypatch):
    # 64 bytes stands in for 2**30: a range of one-byte rows cut by bytes alone holds twice its bound in ids.
    monkeypatch.setattr(byte_level_bpe, "_RANGE_BYTES", 64)
    rows, _chunks = native_build.column_rows(pa.array(["a"] * 1000))
    bounds, _outputs, _buffers = encoder._encode_rows(rows, [tokenizer.eos_token_id], None, 1, text_is_nfc=False)
    capacities = [int(rows[first:last, 1].sum()) + last - first for first, last in itertools.pairwise(bounds)]
    assert bounds[-1] == 1000 and max(capacities) <= 64 + 2, capacities


@pytest.mark.parametrize("threads", [1, 3])
def test_a_bake_past_many_row_range_bounds_writes_the_rust_backend_rows_a_chunk_per_range(
    tokenizer, encoder, monkeypatch, threads
):
    texts = [*_fuzz(2000, seed=23), "", None, "x" * 300]
    column = pa.chunked_array([pa.array(texts[:700], pa.string()), pa.array(texts[700:], pa.string())])
    monkeypatch.setattr(byte_level_bpe, "_RANGE_BYTES", 256)
    eos = [tokenizer.eos_token_id]
    pieces = encoder.encode_column(column, eos, None, threads)
    assert len(pieces) > 10 * threads * byte_level_bpe._RANGES_PER_THREAD, "a chunk per range of at most 256 bytes"
    expected = [ids + eos for ids in encode_texts(tokenizer, [text for text in texts if text])]
    assert _rows(encoder, column, eos, threads=threads) == expected
    source = Dataset(pa.table({"text": column}))
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=threads)
    bakes = _bakes_in_one_call(monkeypatch)
    baked = tokenize_dataset(source, tokenizer, config)
    assert bakes == [threads]
    assert baked["input_ids"] == [ids[:15] + eos for ids in encode_texts(tokenizer, [t for t in texts if t])]


@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
def test_a_column_of_slices_chunks_nulls_and_empty_strings_encodes_its_other_strings(tokenizer, encoder, kind):
    values = [None if n % 7 == 0 else "" if n % 11 == 0 else text for n, text in enumerate(_fuzz(900, seed=21))]
    whole = pa.array(values, kind)
    chunks = pa.chunked_array([whole.slice(0, 250), whole.slice(250, 1), whole.slice(251, 0), whole.slice(251)], kind)
    eos = [tokenizer.eos_token_id]
    expected = [ids + eos for ids in encode_texts(tokenizer, [text for text in values if text])]
    assert _rows(encoder, chunks, eos, threads=3) == expected
    sliced = [ids + eos for ids in encode_texts(tokenizer, [text for text in values[100:400] if text])]
    assert _rows(encoder, whole.slice(100, 300), eos, threads=2) == sliced
    # A null's bytes need not be empty: it yields no row all the same.
    validity = pa.py_buffer(np.packbits([1, 0, 1], bitorder="little").tobytes())
    offsets = pa.py_buffer(np.array([0, 2, 4, 6], np.int64 if kind == pa.large_string() else np.int32).tobytes())
    masked = pa.Array.from_buffers(kind, 3, [validity, offsets, pa.py_buffer(b"abcdef")], null_count=1)
    assert _rows(encoder, masked) == encode_texts(tokenizer, ["ab", "ef"])


def test_the_token_table_takes_only_tokens_whose_own_bpe_gives_them(tokenizer):
    spec = json.loads(tokenizer.backend_tokenizer.to_str())
    tables = byte_level_bpe._encoder_tables(spec)
    library = byte_level_bpe._bound(byte_level_bpe.start_byte_level_bpe_compile("qwen2").result())
    the, hello, world = tokenizer.convert_tokens_to_ids(["the", "hello", "Ġworld"])
    # Of the three entries only "hello" -> hello is the token its own bytes' BPE gives; the other two name wrong ids.
    tables["tokens"] = np.frombuffer(b"thehello world", np.uint8)
    tables["token_offsets"] = np.array([0, 3, 8, 14], np.int64)
    tables["token_ids"] = np.array([hello, hello, the], np.int32)
    encoder = byte_level_bpe.ByteLevelBpeEncoder(tokenizer, tables, library, "")
    texts = ["the hello world", "then theworld hello"]
    assert _rows(encoder, texts, threads=2) == encode_texts(tokenizer, texts)


@pytest.mark.parametrize("reader", ["dicts", "c"])
def test_the_token_table_holds_only_entries_of_byte_characters_as_their_bytes(reader):
    space, newline = byte_level_bpe._byte_characters()[32], byte_level_bpe._byte_characters()[10]
    vocab = {"a": 0, f"{space}the": 1, "日本": 2, "": 3, f"x{newline}": 4, "ab\ud800": 5, "\u0100\u0101": 6}
    spec = {"model": {"vocab": vocab, "merges": []}}
    model = bpe_model_from_spec(spec) if reader == "dicts" else parse_bpe_model(json.dumps(spec), 2)
    tokens, offsets, ids = byte_level_bpe._token_table(model)
    assert [tokens[a:b].tobytes() for a, b in itertools.pairwise(offsets)] == [b" the", b"x\n", b"\x00\x01"]
    assert ids.tolist() == [1, 4, 6]


@pytest.mark.parametrize("kind", ["qwen", "o200k", "tekken"])
def test_the_tables_from_the_c_reader_are_the_tables_from_the_parsed_dicts(tokenizer, kind):
    patterns = {"o200k": byte_level_bpe.O200K_SPLIT_PATTERN, "tekken": byte_level_bpe.TEKKEN_SPLIT_PATTERN}
    serialized = (tokenizer if kind == "qwen" else _trained_tokenizer(patterns[kind])).backend_tokenizer.to_str()
    model = parse_bpe_model(serialized, 4)
    assert byte_level_bpe._gate(model.spec, model) is None
    from_c, from_dicts = (
        byte_level_bpe._encoder_tables(model.spec, model),
        byte_level_bpe._encoder_tables(json.loads(serialized)),
    )
    assert from_c.keys() == from_dicts.keys()
    for key, value in from_dicts.items():
        assert np.array_equal(from_c[key], value) if isinstance(value, np.ndarray) else from_c[key] == value, key


# Texts the cased regexes split apart: case changes inside a word, title-case and modifier letters, marks, contractions
# after either case, digit runs past three, "/" after punctuation and newlines.
_CASED = [
    "HTMLParser",
    "camelCase",
    "XMLHttpRequest",
    "aB",
    "Ab",
    "\u01c5abc",
    "\u01c5ABC",
    "\u65e5\u672cABC",
    "abc\u02b0DEF",
]
_CASED += ["A\u0301B", "A\u0301b", "\ufe0fHello", "don't", "DON'T", "it'\u017f", "IT'S", "we'RE", "12345", " 1234567"]
_CASED += [
    "\u0660\u0661\u0662\u0663",
    "a/b\n/",
    "!\r\n///\r\n!",
    " //\n//a",
    "x\u2163y",
    "\u00b2\u00b3",
    "HTMLParser's",
]
_CASED_ADDED = ["<|endoftext|>", "<|start|>", "[INST]", "[/INST]"]
# Whole words no merge of the trained tokenizer reaches: with merges ignored, each is one id.
_WHOLE_WORDS = ["\u0120the", "HTMLParser", "\u0120delirtilen", "camelCase"]


def _trained_tokenizer(pattern: str) -> PreTrainedTokenizerFast:
    """A byte-level BPE trained here on fuzz rows with ``pattern`` as its Split regex, merges ignored where a whole
    word is in its vocabulary, ``_WHOLE_WORDS`` added to that vocabulary, and ``_CASED_ADDED`` as special tokens."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(
        vocab_size=1500, initial_alphabet=alphabet, special_tokens=_CASED_ADDED, show_progress=False
    )
    backend.train_from_iterator(_fuzz(3000, seed=5) + _CASED * 20, trainer)
    spec = json.loads(backend.to_str())
    spec["model"]["ignore_merges"] = True
    vocab = spec["model"]["vocab"]
    for word in _WHOLE_WORDS:
        vocab.setdefault(word, max(vocab.values()) + 1)
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(spec)), eos_token=_CASED_ADDED[0])


@pytest.mark.parametrize(
    "pattern",
    [byte_level_bpe.O200K_SPLIT_PATTERN, byte_level_bpe.TEKKEN_SPLIT_PATTERN],
    ids=["o200k", "tekken"],
)
def test_a_tokenizer_of_a_cased_split_regex_that_ignores_merges_encodes_as_the_rust_backend(pattern, monkeypatch):
    tokenizer = _trained_tokenizer(pattern)
    encoder = resolve_byte_level_bpe_encoder(tokenizer)
    assert encoder is not None
    texts = _fuzz(3000, seed=11) + _CASED + ["x " + word.replace("\u0120", " ") + "!" for word in _WHOLE_WORDS]
    texts += [a + b for a in _CASED for b in ("", " x", "'s", "<|start|>", "[INST]", "\n\n", "1234")]
    sent = _sent_to_rust(monkeypatch)
    assert _rows(encoder, texts, threads=3) == encode_texts(tokenizer, texts)
    # Without a normalizer every valid row stays in C.
    assert sent == []


@pytest.mark.parametrize(
    "pattern",
    [byte_level_bpe.O200K_SPLIT_PATTERN, byte_level_bpe.TEKKEN_SPLIT_PATTERN],
    ids=["o200k", "tekken"],
)
def test_ascii_words_beside_non_ascii_characters_encode_as_the_rust_backend_under_a_cased_regex(pattern):
    # As under Qwen2's regex, plus what a cased regex reads past a letter run: a contraction, a mark, more digits.
    tokenizer = _trained_tokenizer(pattern)
    encoder = resolve_byte_level_bpe_encoder(tokenizer)
    pairs = ["".join(pair) for pair in itertools.product(_EDGE, repeat=2)]
    texts = [text for wide in _WIDE for pair in pairs for text in (pair + wide, wide + pair, pair[0] + wide + pair[1])]
    tails = ["'ſ", "'ſx", "'sé", "'ré", "́", "é'll", "'Lé"]
    texts += [word + tail for word in ("Ab", "AB", "ab", "aB", "x") for tail in tails]
    texts += [digits + wide for digits in ("1", "12", "123") for wide in ("²", "١", "Ⅳ", "é")]
    texts += [added + pair + "é" for added in _CASED_ADDED for pair in pairs]
    assert _rows(encoder, texts, threads=3) == encode_texts(tokenizer, texts)


def _bake_on_rank(rank: int, out: str) -> None:
    source = Dataset.from_dict({"text": _fuzz(2000, seed=3)})
    config = PreprocessingConfig(model_name_or_path="test/model", mode="text", max_length=16, num_proc=2)
    rows = list(tokenize_dataset(source, load_cached_tokenizer(QWEN3_0_6B), config)["input_ids"])
    Path(out, f"rank-{rank}.json").write_text(json.dumps(rows))


def test_rank_zero_bakes_and_the_other_rank_reads_the_rust_backend_rows(tokenizer, tmp_path):
    env = {"ACCELERATE_USE_CPU": "1", "HF_DATASETS_CACHE": str(tmp_path / "shared")}
    run_gloo_ranks(_bake_on_rank, 2, str(tmp_path), env=env)
    expected = [ids[:15] + [tokenizer.eos_token_id] for ids in encode_texts(tokenizer, _fuzz(2000, seed=3))]
    assert [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)] == [expected, expected]


def test_a_tokenizer_of_another_shape_keeps_the_rust_backend_and_says_why_at_info(tokenizer, caplog):
    normalized, repeated = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(QWEN3_0_6B)
    normalized.backend_tokenizer.normalizer = normalizers.NFKC()
    repeated.backend_tokenizer.post_processor = processors.TemplateProcessing(single="$A $A", pair="$A $B")
    assert encode_texts(repeated, ["a"]) == [encode_texts(tokenizer, ["a"])[0] * 2]
    with caplog.at_level(logging.INFO, logger=byte_level_bpe.__name__):
        assert resolve_byte_level_bpe_encoder(normalized) is None
        assert resolve_byte_level_bpe_encoder(repeated) is None
        assert resolve_byte_level_bpe_encoder(build_word_level_tokenizer(["w"])) is None
    assert "Rust backend alone: its normalizer NFKC is neither NFC nor absent." in caplog.text
    assert "Rust backend alone: its post-processor changes a sequence's ids with special tokens off." in caplog.text
    assert "Rust backend alone: its pre-tokenizer is not a regex Split the C encoder lexes" in caplog.text
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_a_tokenizer_the_encoder_does_not_serve_starts_no_compile(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(byte_level_bpe, "start_byte_level_bpe_compile", started.append)
    word_level = build_word_level_tokenizer(["w"])
    word_level.save_pretrained(tmp_path / "word")
    load_cached_tokenizer(QWEN3_0_6B).save_pretrained(tmp_path / "qwen")
    _trained_tokenizer(byte_level_bpe.TEKKEN_SPLIT_PATTERN).save_pretrained(tmp_path / "tekken")
    byte_level_bpe.start_byte_level_bpe_compile_for(str(tmp_path / "word"))
    byte_level_bpe.start_byte_level_bpe_compile_for(str(tmp_path / "missing"))
    assert resolve_byte_level_bpe_encoder(word_level) is None
    assert started == []
    byte_level_bpe.start_byte_level_bpe_compile_for(str(tmp_path / "qwen"))
    byte_level_bpe.start_byte_level_bpe_compile_for(str(tmp_path / "tekken"))
    assert started == ["qwen2", "cased"]


def test_a_library_built_for_one_family_refuses_the_other_familys_tables():
    tekken = _trained_tokenizer(byte_level_bpe.TEKKEN_SPLIT_PATTERN)
    tables = byte_level_bpe._encoder_tables(json.loads(tekken.backend_tokenizer.to_str()))
    qwen2_only = byte_level_bpe._bound(byte_level_bpe.start_byte_level_bpe_compile("qwen2").result())
    with pytest.raises(RuntimeError, match="a pattern this build left out"):
        byte_level_bpe.ByteLevelBpeEncoder(tekken, tables, qwen2_only, "")


def test_a_gemma_tokenizer_gets_the_gemma_encoder_built_or_prebuilt_and_bakes_the_rust_backend_rows(
    monkeypatch, caplog
):
    gemma = load_cached_tokenizer(GEMMA4_26B_A4B)
    with caplog.at_level(logging.INFO, logger=byte_level_bpe.__name__):
        built = resolve_byte_level_bpe_encoder(gemma)
        prebuilt = _prebuild(gemma)
        assert resolve_byte_level_bpe_encoder(gemma) is prebuilt.built[0]
    assert isinstance(built, GemmaSpmEncoder) and isinstance(prebuilt.built[0], GemmaSpmEncoder)
    assert "Rust backend alone" not in caplog.text
    added = [f"a{token} b" for token in gemma.all_special_tokens[:6]]
    texts = [*_fuzz(2000, seed=11), *added, "", None, " \n"]
    source = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path="test/model", mode="text", max_length=16, append_eos=True, num_proc=2
    )
    threads = _bakes_in_one_call(monkeypatch)
    baked = tokenize_dataset(source, gemma, config).with_format("arrow")[:]
    assert threads == [2]
    eos = [gemma.eos_token_id]
    assert baked["input_ids"].to_pylist() == [ids[:15] + eos for ids in encode_texts(gemma, [t for t in texts if t])]


_SPEC_CHANGES = {
    "pre-tokenizer type": (lambda spec: spec["pre_tokenizer"].update(type="Chain"), "its pre-tokenizer is not"),
    "merge outside vocabulary": (
        lambda spec: spec["model"]["merges"].append(["zqxjvw", "y"]),
        "a merge names a token",
    ),
    "id past int32": (lambda spec: spec["model"]["vocab"].update(zq=2**31), "its vocabulary holds ids outside int32"),
    "negative id": (lambda spec: spec["model"]["vocab"].update(zq=-1), "its vocabulary holds ids outside int32"),
    "another regex": (
        lambda spec: spec["pre_tokenizer"]["pretokenizers"][0]["pattern"].update(Regex=r"\s+|\S+"),
        "its pre-tokenizer is not",
    ),
    "byte fallback": (lambda spec: spec["model"].update(byte_fallback=True), "its model is not a plain BPE"),
    "a long entry when merges are ignored": (
        lambda spec: spec["model"].update(ignore_merges=True) or spec["model"]["vocab"].update({"a" * 65536: 7}),
        "it ignores merges and holds a vocabulary entry past 65535 bytes",
    ),
}


@pytest.mark.parametrize(("change", "reason"), _SPEC_CHANGES.values(), ids=_SPEC_CHANGES.keys())
def test_a_serialized_tokenizer_out_of_the_encoder_scope_is_refused(tokenizer, change, reason):
    spec = json.loads(tokenizer.backend_tokenizer.to_str())
    assert byte_level_bpe._unsupported_reason(spec) is None
    change(spec)
    assert byte_level_bpe._unsupported_reason(spec).startswith(reason)


def _silent_failure(command, **kwargs):
    raise subprocess.CalledProcessError(1, command[:1], "", " \n")


@pytest.mark.parametrize("failure", ["no compiler", "broken source", "silent compiler"])
def test_a_host_that_cannot_build_the_encoder_keeps_the_rust_backend_with_a_warning(
    tokenizer, monkeypatch, tmp_path, caplog, failure
):
    # A source path of its own, so this process compiles it afresh rather than reusing the encoder's compile.
    source = tmp_path / "byte_level_bpe.c"
    shutil.copy(byte_level_bpe._SOURCE.with_suffix(".h"), tmp_path)
    if failure == "broken source":
        source.write_text("int bpe_build(;\n")
    else:
        shutil.copy(byte_level_bpe._SOURCE, source)
        if failure == "no compiler":
            monkeypatch.setattr(native_build.shutil, "which", lambda name: None)
        else:
            monkeypatch.setattr(native_build.subprocess, "run", _silent_failure)
    monkeypatch.setattr(byte_level_bpe, "_SOURCE", source)
    with caplog.at_level(logging.WARNING, logger=byte_level_bpe.__name__):
        assert resolve_byte_level_bpe_encoder(tokenizer) is None
    assert "Rust backend alone: byte_level_bpe.c did not build (" in caplog.text
    details = {"no compiler": "no C compiler (cc or gcc) on PATH", "broken source": "byte_level_bpe.c:1:"}
    assert details.get(failure, "returned non-zero exit status 1.") in caplog.text


def test_a_gemma_tokenizer_on_a_host_where_its_encoder_does_not_build_keeps_the_rust_backend_with_a_warning(
    tmp_path, monkeypatch, caplog
):
    broken = tmp_path / "gemma_spm_bpe.c"
    broken.write_text("int broken( {\n")
    monkeypatch.setattr(gemma_spm_bpe, "_SOURCE", broken)
    with caplog.at_level(logging.WARNING, logger=byte_level_bpe.__name__):
        assert resolve_byte_level_bpe_encoder(load_cached_tokenizer(GEMMA4_26B_A4B)) is None
    assert "Rust backend alone: gemma_spm_bpe.c did not build (" in caplog.text


def test_a_compile_group_names_each_of_its_units_once_in_its_mask(monkeypatch):
    compiles = []
    monkeypatch.setattr(byte_level_bpe, "_FAMILY_UNITS", {"qwen2": ((1, 1), (2, 9))})
    monkeypatch.setattr(byte_level_bpe, "start_c_library_compile", lambda *args: compiles.append(args[3]))
    byte_level_bpe.start_byte_level_bpe_compile("qwen2")
    assert [flag for flag, _ in compiles[0]] == ["-DBPE_UNITS=2", "-DBPE_UNITS=516"]


def _on_mapped_memory(ids: np.ndarray) -> bool:
    while isinstance(ids.base, np.ndarray):
        ids = ids.base
    # np.frombuffer keeps a memoryview of the mapping as its base.
    owner = ids.base.obj if isinstance(ids.base, memoryview) else ids.base
    return isinstance(owner, mmap.mmap)


def test_huge_page_id_buffers_are_off_unless_set_and_hold_the_ids_plain_buffers_hold(tokenizer, monkeypatch):
    encoder = resolve_byte_level_bpe_encoder(tokenizer)
    # About 7 MB of text on one thread: four row ranges, each with an id buffer past 2 MiB.
    texts = [f"w{n % 13} said: it's {n} times naïve — “yes” 中文 {'x' * (n % 40)}" for n in range(300)]
    column = pa.array(texts * 400, pa.large_string())
    monkeypatch.delenv(env.ENCODER_HUGE_PAGES, raising=False)
    plain = encoder.encode_column(column, [tokenizer.eos_token_id], None, 1)
    assert not any(_on_mapped_memory(ids) for ids, _ in plain)
    monkeypatch.setenv(env.ENCODER_HUGE_PAGES, "1")
    huge = encoder.encode_column(column, [tokenizer.eos_token_id], None, 1)
    assert any(_on_mapped_memory(ids) for ids, _ in huge) == hasattr(mmap, "MADV_HUGEPAGE") and len(huge) == len(plain)
    for (ids, offsets), (plain_ids, plain_offsets) in zip(huge, plain, strict=True):
        assert np.array_equal(ids, plain_ids) and np.array_equal(offsets, plain_offsets)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
