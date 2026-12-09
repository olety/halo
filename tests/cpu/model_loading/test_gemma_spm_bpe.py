#!/usr/bin/env python3
"""The Gemma SentencePiece-style C encoder against the Rust backend it stands in for, on Gemma 4's tokenizer: every
ASCII string of up to two characters, edge triples, "▁" and byte-fallback characters, every Unicode category boundary,
added tokens split or not, cut rows with EOS, columns of slices, chunks and nulls, the gate's and the build's refusals,
pickling, and a host where the encoder does not build."""

import copy
import itertools
import json
import pickle
import random
import string
import unicodedata

import numpy as np
import pyarrow as pa
import pytest

from halo import env
from halo.model_loading import gemma_spm_bpe
from halo.model_loading.bpe_model_json import bpe_model_from_spec, parse_bpe_model
from halo.model_loading.gemma_spm_bpe import build_gemma_spm_encoder, gemma_spm_unsupported_reason
from halo.model_loading.native_build import row_ranges
from halo.model_loading.tokenizer_backend import encode_texts
from tests.common.models import GEMMA4_26B_A4B
from tests.common.tokenizers import load_cached_tokenizer

_EDGE = list("aZ07' \t\n\r.<>|_-▁") + ["é", "é", "中", "\U0001f680", "\U00030ede", "　"]


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(GEMMA4_26B_A4B)


@pytest.fixture(scope="module")
def spec(tokenizer):
    return json.loads(tokenizer.backend_tokenizer.to_str())


@pytest.fixture(scope="module")
def model(tokenizer):
    return parse_bpe_model(tokenizer.backend_tokenizer.to_str(), 4)


@pytest.fixture(scope="module")
def encoder(tokenizer, model):
    built, reason = build_gemma_spm_encoder(tokenizer, tokenizer.backend_tokenizer.to_str(), model)
    assert built is not None, reason
    return built


def _rows(encoder, texts, eos=(), cap=None, threads=1):
    """The rows of the pieces encode_column returns, each piece checked: int32 ids, int32 offsets from 0 to its last
    id, no empty row."""
    column = texts if isinstance(texts, pa.Array | pa.ChunkedArray) else pa.array(texts, pa.large_string())
    rows = []
    for ids, offsets in encoder.encode_column(column, list(eos), cap, threads):
        assert ids.dtype == offsets.dtype == np.int32 and offsets[0] == 0 and offsets[-1] == len(ids)
        assert (np.diff(offsets) > 0).all()
        rows += [ids[start:end].tolist() for start, end in itertools.pairwise(offsets)]
    return rows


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


def _category_edges() -> list[str]:
    """Each code point where the Unicode general category changes, and the one before, inside text."""
    texts, previous = [], None
    for code in range(0x110000):
        if 0xD800 <= code <= 0xDFFF:
            continue
        category = unicodedata.category(chr(code))
        if category != previous:
            for edge in (code - 1, code):
                if edge >= 0 and not 0xD800 <= edge <= 0xDFFF:
                    texts += [f"a{chr(edge)}b", f" {chr(edge)}\n", f"{chr(edge)}{chr(edge)} x"]
            previous = category
    return texts


def _added_texts(tokenizer) -> list[str]:
    added = [token.content for token in tokenizer.backend_tokenizer.get_added_tokens_decoder().values()][:40]
    return [f"{a}{b}" for a in added for b in ("", " x", "\n", "▁y")] + [f"text {a} more{a}" for a in added]


def test_every_short_ascii_string_and_edge_triple_encodes_as_the_rust_backend(tokenizer, encoder):
    characters = [chr(code) for code in range(128)]
    texts = characters + ["".join(pair) for pair in itertools.product(characters, repeat=2)]
    texts += ["".join(triple) for triple in itertools.product(_EDGE, repeat=3)]
    assert _rows(encoder, texts, threads=3) == encode_texts(tokenizer, texts)


@pytest.mark.parametrize("split_special_tokens", [False, True])
def test_category_edges_byte_fallback_and_added_tokens_encode_as_the_rust_backend(
    tokenizer, encoder, monkeypatch, split_special_tokens
):
    monkeypatch.setattr(tokenizer, "split_special_tokens", split_special_tokens)
    rng = random.Random(split_special_tokens)
    pool = _EDGE + list(string.ascii_letters) + [" ", "  ", "▁▁", "\U00030ede\U00030edf", "�"]
    texts = _category_edges() + _added_texts(tokenizer)
    texts += ["".join(rng.choices(pool, k=rng.randint(1, 60))) for _ in range(3000)]
    texts += ["word " * 400, "▁" * 300, " " * 200 + "x", "\U0001f680" * 50, "中文" * 200]
    assert _rows(encoder, texts, threads=4) == encode_texts(tokenizer, texts)


@pytest.mark.parametrize("cap", [None, 5, 37])
def test_repeated_long_pieces_and_digit_runs_from_the_piece_cache_encode_as_the_rust_backend(tokenizer, encoder, cap):
    words = [" photosynthesis", " 12345678901", " " + "x" * 31, " " + "qz" * 16, "1234", " 00000000", " a1b2c3d4e5"]
    texts = ["".join(random.Random(seed).choices(words, k=40)) for seed in range(200)]
    eos = [tokenizer.eos_token_id]
    assert _rows(encoder, texts, eos, cap, threads=1) == [ids[:cap] + eos for ids in encode_texts(tokenizer, texts)]


@pytest.mark.parametrize("cap", [None, 0, 3, -2, 2**64, -(2**64)])
def test_rows_are_cut_as_a_slice_cuts_them_and_end_with_eos(tokenizer, encoder, cap):
    texts = ["Hello there, world.", "naïve café", "x", "<start_of_turn>user\nhi", "▁▁ lead"]
    eos = [tokenizer.eos_token_id, tokenizer.pad_token_id]
    assert _rows(encoder, texts, eos, cap) == [ids[:cap] + eos for ids in encode_texts(tokenizer, texts)]
    assert _rows(encoder, texts, (), cap) == [row for ids in encode_texts(tokenizer, texts) if (row := ids[:cap])]


@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
def test_a_column_of_slices_chunks_nulls_and_empty_strings_encodes_its_other_strings(tokenizer, encoder, kind):
    values = ["first", None, "", "second ▁ row", "third\U0001f680", None, "fourth one"] * 30
    column = pa.chunked_array([pa.array(values[:50], kind), pa.array(values[50:], kind).slice(3)])
    kept = [text for text in values[:50] + values[53:] if text]
    assert _rows(encoder, column, threads=3) == encode_texts(tokenizer, kept)
    assert _rows(encoder, pa.array([None, ""], kind)) == []


_SPEC_CHANGES = {
    "unigram": (lambda spec: spec["model"].update(type="Unigram"), "not BPE"),
    "dropout": (lambda spec: spec["model"].update(dropout=0.1), "dropout"),
    "nfc": (lambda spec: spec.update(normalizer={"type": "NFC"}), "normalizer"),
    "metaspace": (lambda spec: spec.update(pre_tokenizer={"type": "Metaspace"}), "pre-tokenizer"),
    "no byte fallback": (lambda spec: spec["model"].update(byte_fallback=False), "byte fallback"),
    "ignore merges": (lambda spec: spec["model"].update(ignore_merges=True), "ignores merges"),
    "no space piece": (lambda spec: spec["model"]["vocab"].pop("▁"), "lacks"),
    "no byte token": (lambda spec: spec["model"]["vocab"].pop("<0x41>"), "byte tokens"),
    "normalized added": (lambda spec: spec["added_tokens"][0].update(normalized=True), "after normalization"),
    "wide id": (lambda spec: spec["added_tokens"][0].update(id=2**31), "int32"),
    "unknown merge": (
        lambda spec: spec["model"]["merges"].__setitem__(7, ["<not a token>", "x"]),
        "outside the vocab",
    ),
}


@pytest.mark.parametrize(("change", "reason"), _SPEC_CHANGES.values(), ids=_SPEC_CHANGES.keys())
def test_a_tokenizer_out_of_the_encoders_shape_is_refused(spec, change, reason):
    assert gemma_spm_unsupported_reason(spec) is None
    changed = copy.deepcopy(spec)
    change(changed)
    assert reason in gemma_spm_unsupported_reason(changed)


def _vocabulary_tables(vocab: dict) -> dict:
    """The character and ASCII-piece tables as a loop over the vocabulary dict builds them."""
    tables = {"char_codes": [], "char_ids": [], "pieces": [], "piece_ids": []}
    allowed = {chr(code) for code in range(128) if code != ord(" ")} | {"▁"}
    for name, index in vocab.items():
        if len(name) == 1 and ord(name) >= 0x80:
            tables["char_codes"].append(ord(name))
            tables["char_ids"].append(index)
        elif len(name) >= 2 and allowed.issuperset(name):
            tables["pieces"].append(name.replace("▁", " ").encode("ascii"))
            tables["piece_ids"].append(index)
    return tables


def test_the_tables_from_the_c_reader_equal_those_a_loop_over_the_vocabulary_builds(spec, model):
    assert gemma_spm_unsupported_reason(model.spec, model) is None
    tables, from_dicts = gemma_spm_bpe._encoder_tables(model.spec, model), bpe_model_from_spec(spec)
    for key, value in gemma_spm_bpe._encoder_tables(spec, from_dicts).items():
        assert np.array_equal(tables[key], value), key
    want = _vocabulary_tables(spec["model"]["vocab"])
    assert tables["char_codes"].tolist() == want["char_codes"] and tables["char_ids"].tolist() == want["char_ids"]
    assert tables["piece_ids"].tolist() == want["piece_ids"]
    assert tables["pieces"].tobytes() == b"".join(want["pieces"]) + b"\0"
    assert np.diff(tables["piece_offsets"]).tolist() == list(map(len, want["pieces"]))


def test_a_tokenizer_of_the_encoders_shape_with_no_added_token_passes_the_gate_and_builds_its_tables(spec):
    changed = copy.deepcopy(spec)
    changed["added_tokens"] = []
    model = bpe_model_from_spec(changed)
    assert gemma_spm_unsupported_reason(changed, model) is None
    tables = gemma_spm_bpe._encoder_tables(changed, model)
    assert len(tables["added_ids"]) == 0 and tables["largest_id"] == int(model.ids.max())


def test_an_unpickled_encoder_is_rebuilt_and_encodes_alike(tokenizer, encoder):
    texts = ["one ▁ two", "\U00030ede rare", "<start_of_turn>model"]
    again = pickle.loads(pickle.dumps(encoder))
    assert again is not encoder and _rows(again, texts) == _rows(encoder, texts) == encode_texts(tokenizer, texts)
    assert again.identity == encoder.identity and again.largest_id == encoder.largest_id


def test_the_encoder_compiled_in_units_at_o1_encodes_as_the_one_whole_at_o3(tokenizer, model, monkeypatch):
    texts = [*_EDGE, "one ▁ two", "\U00030ede rare", "<start_of_turn>model", "Hello world, it's 12 o'clock " * 40]
    serialized = tokenizer.backend_tokenizer.to_str()
    builds, rows = [], []
    compile_ = gemma_spm_bpe.start_c_library_compile
    monkeypatch.setattr(
        gemma_spm_bpe,
        "start_c_library_compile",
        lambda *args: builds.append((args[2][0], len(args[3]) if len(args) > 3 else 0)) or compile_(*args),
    )
    for on in (True, False):
        if not on:
            monkeypatch.setenv(env.NATIVE_COMPILE_UNITS, "0")
        built, reason = build_gemma_spm_encoder(tokenizer, serialized, model)
        assert built is not None, reason
        rows.append(_rows(built, texts))
    assert builds == [("-O1", 4), ("-O3", 0)]
    assert rows[0] == rows[1] == encode_texts(tokenizer, texts)


def test_an_encoder_refuses_a_tokenizer_whose_added_tokens_changed():
    changed = load_cached_tokenizer(GEMMA4_26B_A4B)
    serialized = changed.backend_tokenizer.to_str()
    built, _ = build_gemma_spm_encoder(changed, serialized, parse_bpe_model(serialized, 4))
    changed.add_tokens(["<an added token>"])
    with pytest.raises(RuntimeError, match="added tokens changed"):
        built.encode_column(pa.array(["x"]), [], None, 1)


def test_a_host_where_the_encoder_does_not_build_gets_none_and_the_reason(tokenizer, model, tmp_path, monkeypatch):
    broken = tmp_path / "gemma_spm_bpe.c"
    broken.write_text("int broken( {\n")
    monkeypatch.setattr(gemma_spm_bpe, "_SOURCE", broken)
    built, reason = build_gemma_spm_encoder(tokenizer, tokenizer.backend_tokenizer.to_str(), model)
    assert built is None and reason.startswith("gemma_spm_bpe.c did not build")


def test_the_compile_starts_early_only_for_a_tokenizer_file_of_the_encoders_shape(tokenizer, tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(gemma_spm_bpe, "start_gemma_spm_compile", lambda: started.append(True))
    monkeypatch.setattr(gemma_spm_bpe, "start_bpe_model_json_compile", lambda: None)
    gemma = tmp_path / "gemma.json"
    tokenizer.backend_tokenizer.save(str(gemma))
    assert gemma_spm_bpe.start_gemma_spm_compile_for(gemma) and started == [True]
    other = tmp_path / "other.json"
    spec = json.loads(gemma.read_text())
    other.write_text(json.dumps(spec | {"normalizer": {"type": "NFC"}}))
    assert not gemma_spm_bpe.start_gemma_spm_compile_for(other)
    assert not gemma_spm_bpe.start_gemma_spm_compile_for(tmp_path / "missing.json")
    other.write_text('{"version": "1.0", "normalizer": {"type": "Replace", "pattern"')
    assert not gemma_spm_bpe.start_gemma_spm_compile_for(other) and started == [True]


def test_the_row_ranges_are_cut_by_each_rows_bytes_and_eos_ids(tokenizer, encoder, monkeypatch):
    cut = []
    monkeypatch.setattr(
        gemma_spm_bpe, "row_ranges", lambda sizes, threads: cut.append(sizes.tolist()) or row_ranges(sizes, threads)
    )
    encoder.encode_column(pa.array(["ab", "c", ""]), [tokenizer.eos_token_id, tokenizer.pad_token_id], None, 1)
    assert cut == [[4, 3]]


@pytest.mark.parametrize("pair_barriers", ["1", "0"])
@pytest.mark.parametrize("piece_cache", ["1", "0"])
@pytest.mark.parametrize("cap", [None, 7, -3])
def test_pair_barrier_and_fast_lower_edge_cases_match_rust(
    tokenizer, encoder, monkeypatch, pair_barriers, piece_cache, cap
):
    monkeypatch.setenv(env.GEMMA_PAIR_BARRIERS, pair_barriers)
    monkeypatch.setenv(env.GEMMA_PIECE_CACHE, piece_cache)
    texts = [
        "qf qg qj yq quick aqua quality requirement " * 4,
        " " + "abcdefghijklmnoprstuvwxyz" * 3 + " end.",
        "The quick brown fox jumps over 1234567890 lazy dogs, don't stop!",
        "“Hello”—it’s naïve café ‘yes’—‘no’ 中文 🚀 " * 12,
        "a" * 64 + " " + "b" * 33 + "q" + "c" * 20,
        "<start_of_turn>user\nWhat’s 2+2? “4”!<end_of_turn>\n",
        "▁▁literal▁metaspace▁between▁words",
    ]
    eos = [tokenizer.eos_token_id]
    assert _rows(encoder, texts, eos, cap, threads=4) == [ids[:cap] + eos for ids in encode_texts(tokenizer, texts)]


def test_duplicate_merges_keep_last_rank_in_pair_barriers(spec, tokenizer, monkeypatch):
    changed = copy.deepcopy(spec)
    # Duplicate an early merge at the end so last-rank-wins deduplication (has_dup=1) runs and changes merge priority.
    changed["model"]["merges"].append(list(changed["model"]["merges"][0]))
    serialized = json.dumps(changed)
    model = bpe_model_from_spec(changed)
    built, reason = build_gemma_spm_encoder(tokenizer, serialized, model)
    assert built is not None, reason
    texts = ["hello world, it's 123 — “test”", "the quick brown fox"]
    fast = _rows(built, texts, threads=2)
    monkeypatch.setenv(env.GEMMA_PAIR_BARRIERS, "0")
    legacy = _rows(built, texts, threads=2)
    assert fast == legacy and len(fast) == len(texts)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
