#!/usr/bin/env python3
"""The C byte-level BPE encoder against the Rust backend it stands in for: every ASCII string of up to two characters
and every triple of edge characters, texts with non-ASCII spans and added tokens, cut rows, the text bake through it,
and the warning that keeps the Rust backend where it cannot run."""

import itertools
import json
import logging
import pickle
import random
import string
import subprocess
from pathlib import Path

import pytest
from datasets import Dataset
from tokenizers import normalizers, processors

from halo.data.pipeline import text_rows
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import byte_level_bpe
from halo.model_loading.byte_level_bpe import resolve_byte_level_bpe_encoder
from halo.model_loading.tokenizer_backend import encode_texts
from tests.common.gloo import run_gloo_ranks
from tests.common.models import QWEN3_0_6B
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


def _rows(encoder, texts, eos=(), cap=None):
    ids, offsets = encoder.encode_rows(texts, list(eos), cap)
    return [ids[start:end].tolist() for start, end in itertools.pairwise(offsets)]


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


def test_named_texts_beside_a_cut_encode_as_the_rust_backend(tokenizer, encoder):
    rng = random.Random(17)
    texts = _NAMED + ["".join(rng.choices(string.ascii_lowercase, k=20)) for _ in range(20)]
    assert _rows(encoder, texts) == encode_texts(tokenizer, texts)


def _sent_to_rust(monkeypatch) -> list[str]:
    sent = []
    monkeypatch.setattr(
        byte_level_bpe, "encode_texts", lambda tok, texts: sent.extend(texts) or encode_texts(tok, texts)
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


def test_a_combining_mark_goes_to_rust_with_the_simple_character_before_it(tokenizer, encoder, monkeypatch):
    marks = ["\u0301", "\u0338"]
    texts = [a + c + mark + b for c in _SIMPLE for mark in marks for a, b in (("x", " y"), (" ", "."), ("1", "1"))]
    sent = _sent_to_rust(monkeypatch)
    assert _rows(encoder, texts) == encode_texts(tokenizer, texts)
    assert all(any(c + mark in span for span in sent) for c in _SIMPLE for mark in marks)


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
        encoder.encode_rows(["say hello"], [], None)


def test_the_map_cache_name_is_the_same_with_and_without_the_encoder(tokenizer, monkeypatch):
    native = text_rows.build_text_batch_processor(tokenizer, max_length=16)
    monkeypatch.setattr(text_rows, "resolve_byte_level_bpe_encoder", lambda tokenizer: None)
    rust = text_rows.build_text_batch_processor(tokenizer, max_length=16)
    assert native.keywords["byte_level_bpe_encoder"] is not None and rust.keywords["byte_level_bpe_encoder"] is None
    source = Dataset.from_dict({"text": ["a"]})
    assert map_cache_file_name("map", native, source, None, {}) == map_cache_file_name("map", rust, source, None, {})


def test_an_unpickled_encoder_is_rebuilt_and_encodes_alike(encoder):
    texts = _fuzz(200, seed=7)
    assert _rows(pickle.loads(pickle.dumps(encoder)), texts) == _rows(encoder, texts)


@pytest.mark.parametrize("num_proc", [1, 2])
def test_the_text_bake_writes_the_rust_backend_rows_through_the_encoder(
    tokenizer, encoder, monkeypatch, tmp_path, num_proc
):
    assert encoder is not None
    source = Dataset.from_dict({"text": [*_fuzz(3000, seed=num_proc), "", None, " \n"]})
    config = PreprocessingConfig(
        model_name_or_path="test/model", mode="text", max_length=16, append_eos=True, num_proc=num_proc
    )
    baked = tokenize_dataset(source, tokenizer, config).with_format("arrow")[:]
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "rust"))
    monkeypatch.setattr(text_rows, "resolve_byte_level_bpe_encoder", lambda tokenizer: None)
    assert baked == tokenize_dataset(source, tokenizer, config).with_format("arrow")[:]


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


def test_a_tokenizer_of_another_shape_keeps_the_rust_backend_with_a_warning(tokenizer, caplog):
    normalized, repeated = load_cached_tokenizer(QWEN3_0_6B), load_cached_tokenizer(QWEN3_0_6B)
    normalized.backend_tokenizer.normalizer = normalizers.NFKC()
    repeated.backend_tokenizer.post_processor = processors.TemplateProcessing(single="$A $A", pair="$A $B")
    assert encode_texts(repeated, ["a"]) == [encode_texts(tokenizer, ["a"])[0] * 2]
    with caplog.at_level(logging.WARNING, logger=byte_level_bpe.__name__):
        assert resolve_byte_level_bpe_encoder(normalized) is None
        assert resolve_byte_level_bpe_encoder(repeated) is None
        assert resolve_byte_level_bpe_encoder(build_word_level_tokenizer(["w"])) is None
    assert "Rust backend alone: its normalizer NFKC is neither NFC nor absent." in caplog.text
    assert "Rust backend alone: its post-processor changes a sequence's ids with special tokens off." in caplog.text
    assert "Rust backend alone: its pre-tokenizer is not Qwen2's regex Split" in caplog.text


_SPEC_CHANGES = {
    "pre-tokenizer type": (lambda spec: spec["pre_tokenizer"].update(type="Chain"), "its pre-tokenizer is not"),
    "merge outside vocabulary": (
        lambda spec: spec["model"]["merges"].append(["zqxjvw", "y"]),
        "a merge names a token",
    ),
    "id past int32": (lambda spec: spec["model"]["vocab"].update(zq=2**31), "its vocabulary holds ids outside int32"),
    "negative id": (lambda spec: spec["model"]["vocab"].update(zq=-1), "its vocabulary holds ids outside int32"),
}


@pytest.mark.parametrize(("change", "reason"), _SPEC_CHANGES.values(), ids=_SPEC_CHANGES.keys())
def test_a_serialized_tokenizer_out_of_the_encoder_scope_is_refused(tokenizer, change, reason):
    spec = json.loads(tokenizer.backend_tokenizer.to_str())
    assert byte_level_bpe._unsupported_reason(spec, byte_level_bpe._merge_ids(spec["model"])) is None
    change(spec)
    assert byte_level_bpe._unsupported_reason(spec, byte_level_bpe._merge_ids(spec["model"])).startswith(reason)


def _silent_failure(command, **kwargs):
    raise subprocess.CalledProcessError(1, command[:1], "", " \n")


@pytest.mark.parametrize("failure", ["no compiler", "broken source", "silent compiler"])
def test_a_host_that_cannot_build_the_encoder_keeps_the_rust_backend_with_a_warning(
    tokenizer, monkeypatch, tmp_path, caplog, failure
):
    if failure == "no compiler":
        monkeypatch.setattr(byte_level_bpe.shutil, "which", lambda name: None)
    elif failure == "silent compiler":
        monkeypatch.setattr(byte_level_bpe.subprocess, "run", _silent_failure)
    else:
        broken = tmp_path / "byte_level_bpe.c"
        broken.write_text("int bpe_build(;\n")
        monkeypatch.setattr(byte_level_bpe, "_SOURCE", broken)
    byte_level_bpe._compiled_library.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger=byte_level_bpe.__name__):
            assert resolve_byte_level_bpe_encoder(tokenizer) is None
    finally:
        byte_level_bpe._compiled_library.cache_clear()
    assert "Rust backend alone: byte_level_bpe.c did not build (" in caplog.text
    details = {"no compiler": "no C compiler (cc or gcc) on PATH", "broken source": "byte_level_bpe.c:1:"}
    assert details.get(failure, "returned non-zero exit status 1.") in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
