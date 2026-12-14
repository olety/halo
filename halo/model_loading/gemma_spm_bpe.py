"""C encoder for Gemma 4 SentencePiece-style BPE (``Replace(" " -> "▁")``, byte fallback, added tokens
before normalization) via ``gemma_spm_bpe.c``; rows it cannot prove fall back whole to Rust."""

import concurrent.futures
import ctypes
import hashlib
import subprocess
import weakref
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

from halo.env import BPE_MODEL_JSON, DATA_PROCESSING_FAST, GEMMA_SPM_BPE, env_flag
from halo.hardware import available_cpu_count
from halo.model_loading.bpe_model_json import (
    ParsedBpeModel,
    bpe_model_from_spec,
    parse_bpe_model,
    parse_bpe_model_bytes,
    start_bpe_model_json_compile,
)
from halo.model_loading.lazy_tokenizer import (
    ADDED_FLAGS,
    added_tokens_snapshot,
    adds_ids_without_specials,
    is_unmaterialized_lazy_tokenizer,
)
from halo.model_loading.native_build import (
    COMPACT_ID_MAX,
    COMPACT_RANK_MAX,
    assemble_range_pieces,
    bind_library,
    build_error_reason,
    column_rows,
    encode_rust_rows,
    pack_added_tokens,
    peek_tokenizer_json_fields,
    row_texts,
    run_chunk_encode,
    start_c_library_compile,
)
from halo.model_loading.tokenizer_backend import encode_text_batches

_SOURCE, _INCLUDE_FLAG = Path(__file__).with_suffix(".c"), f"-I{Path(__file__).parent}"
_NORMALIZER = {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
_BYTE_FALLBACK_NAMES = [f"<0x{byte:02X}>" for byte in range(256)]
_SPACE_PIECE, _INT32_MAX, _BUILD_THREADS = 0x2581, (1 << 31) - 1, 16
_SIGNATURES = {
    "gemma_model_create": "p:ppiippqpppqppppi",
    "gemma_model_build_ascii_vocab": "q:ppppqi",
    "gemma_model_free": "v:p",
    "gemma_encode_chunks": "i:pipppi",
}
_UNITS = tuple((f"-DGEMMA_UNITS={1 << u}",) for u in (1, 2, 3, 4))
_FAST_UNITS = (
    ("-O1", "-DGEMMA_UNITS=2"),
    ("-O0", "-DGEMMA_UNITS=4"),
    ("-O1", "-DGEMMA_UNITS=8"),
    ("-O1", "-DGEMMA_UNITS=16"),
    ("-O1", "-DGEMMA_UNITS=32"),
    ("-O1", "-DGEMMA_UNITS=64"),
)


def _leaves_text_whole(pre: dict | None) -> bool:
    if pre is None:
        return True
    return pre.get("type") == "Split" and pre.get("pattern") == {"String": " "} and pre.get("invert") is False


def gemma_spm_unsupported_reason(spec: dict, model: ParsedBpeModel | None = None) -> str | None:
    """Returns why ``gemma_spm_bpe.c`` does not serve ``spec``, or ``None`` if accepted."""
    s = spec.get("model") or {}
    pre = (
        (s.get("type") != "BPE", f"its model is {s.get('type')!r}, not BPE"),
        (s.get("dropout") not in (None, 0.0), f"its BPE drops merges at random (dropout {s.get('dropout')!r})"),
        (
            bool(s.get("continuing_subword_prefix") or s.get("end_of_word_suffix")),
            "its BPE sets a continuing-subword prefix or an end-of-word suffix",
        ),
        (
            spec.get("normalizer") != _NORMALIZER,
            f"its normalizer is {spec.get('normalizer')!r}, not Replace(' ' -> '▁')",
        ),
        (
            not _leaves_text_whole(spec.get("pre_tokenizer")),
            f"its pre-tokenizer {spec.get('pre_tokenizer')!r} splits the normalized text",
        ),
        (s.get("byte_fallback") is not True, "its BPE has no byte fallback"),
        (s.get("ignore_merges", False) is not False, "its BPE ignores merges for whole-word vocabulary hits"),
    )
    if (reason := next((msg for bad, msg in pre if bad), None)) is not None:
        return reason
    model = bpe_model_from_spec(spec) if model is None else model
    if not len(model.ids):
        return "its vocabulary is empty"
    added = spec.get("added_tokens") or []
    post = (
        (
            not (0 <= model.ids.min() <= max([int(model.ids.max()), *(t["id"] for t in added)]) <= _INT32_MAX),
            "its vocabulary or added tokens hold ids outside int32",
        ),
        (model.merges is None, "a merge names a token outside the vocabulary"),
        (
            model.ids.max() > COMPACT_ID_MAX
            or (model.merges is not None and model.merges.shape[1] > COMPACT_RANK_MAX),
            "its vocabulary or merges exceed the compact C merge table",
        ),
        (model.find("▁") is None, "its vocabulary lacks '▁'"),
        (
            any(model.find(name) is None for name in _BYTE_FALLBACK_NAMES),
            "its vocabulary lacks one of the 256 byte tokens <0x00>..<0xFF>",
        ),
        (any(t.get("normalized") for t in added), "it has an added token matched after normalization"),
        (
            adds_ids_without_specials(spec.get("post_processor")),
            "its post-processor adds ids even without special tokens",
        ),
    )
    return next((msg for bad, msg in post if bad), None)


def _encoder_tables(spec: dict, model: ParsedBpeModel) -> dict:
    added = spec.get("added_tokens") or []
    ab, ao, ai, af = pack_added_tokens(added, ADDED_FLAGS)
    points, sizes, first = model.code_points, np.diff(model.code_point_offsets), model.code_point_offsets[:-1]
    piece_points = ((points < 0x80) & (points != ord(" "))) | (points == _SPACE_PIECE)
    pieces_only, filled = np.zeros(len(sizes), bool), sizes > 0
    if filled.any():
        pieces_only[filled] = np.logical_and.reduceat(piece_points, first[filled])
    chars = np.zeros(len(sizes), bool)
    chars[sizes == 1] = points[first[sizes == 1]] >= 0x80
    pieces = (sizes >= 2) & pieces_only
    pbytes = points[np.repeat(pieces, sizes)]
    byte_ids = np.array([model.find(name) for name in _BYTE_FALLBACK_NAMES], np.int32)
    nl = model.find("\n")
    return {
        "byte_ids": byte_ids,
        "ascii_ids": np.array([-1 if (fid := model.find(chr(c))) is None else fid for c in range(128)], np.int32),
        "space_id": int(model.find("▁")),
        "newline_id": int(byte_ids[ord("\n")] if nl is None else nl),
        "char_codes": points[first[chars]].astype(np.uint32),
        "char_ids": model.ids[chars].astype(np.int32),
        "merges": model.merges.astype(np.int32),
        "added": ab,
        "added_offsets": ao,
        "added_ids": ai,
        "added_flags": af,
        "pieces": np.append(np.where(pbytes == _SPACE_PIECE, ord(" "), pbytes).astype(np.uint8), np.uint8(0)),
        "piece_offsets": np.concatenate(([0], np.cumsum(sizes[pieces]))).astype(np.int64),
        "piece_ids": model.ids[pieces].astype(np.int32),
        "largest_id": max([int(model.ids.max()), *(t["id"] for t in added)]),
    }


def start_gemma_spm_compile() -> concurrent.futures.Future:
    """Starts compiling the Gemma SPM C encoder in parallel units once per process."""
    if env_flag(DATA_PROCESSING_FAST, default=False):
        return start_c_library_compile(
            "gemma_spm_bpe", [_SOURCE], ("-pipe", _INCLUDE_FLAG, "-DGEMMA_SPLIT_HOT=1"), _FAST_UNITS
        )
    return start_c_library_compile("gemma_spm_bpe", [_SOURCE], ("-O1", "-pipe", _INCLUDE_FLAG), _UNITS)


def start_gemma_spm_compile_for(tokenizer_json: Path, *, fields: dict | None = None) -> bool:
    """Starts compiling ``gemma_spm_bpe.c`` (and ``bpe_model_json.c``) if ``tokenizer_json`` has Gemma 4's shape."""
    if fields is None:
        fields = peek_tokenizer_json_fields(tokenizer_json, ("normalizer", "pre_tokenizer"))
    if (
        fields is None
        or fields["normalizer"] != _NORMALIZER
        or not _leaves_text_whole(fields["pre_tokenizer"])
        or not env_flag(GEMMA_SPM_BPE, default=True)
    ):
        return False
    start_gemma_spm_compile()
    if env_flag(BPE_MODEL_JSON, default=True):
        start_bpe_model_json_compile()
    return True


def _addr(array: np.ndarray) -> int:
    return array.ctypes.data if len(array) else 0


class GemmaSpmEncoder:
    """Thread-safe C SentencePiece BPE encoder for Gemma 4; pickles as the tokenizer."""

    def __init__(self, tokenizer: PreTrainedTokenizer, tables: dict, library: ctypes.CDLL, identity: str):
        merges, ao = tables["merges"], tables["added_offsets"]
        model = library.gemma_model_create(
            tables["byte_ids"].ctypes.data,
            tables["ascii_ids"].ctypes.data,
            tables["space_id"],
            tables["newline_id"],
            _addr(tables["char_codes"]),
            _addr(tables["char_ids"]),
            len(tables["char_codes"]),
            *(r.ctypes.data for r in merges),
            merges.shape[1],
            tables["added"].ctypes.data,
            ao.ctypes.data,
            _addr(tables["added_ids"]),
            _addr(tables["added_flags"]),
            len(ao) - 1,
        )
        if not model:
            raise MemoryError("gemma_model_create could not allocate the encoder's tables")
        weakref.finalize(self, library.gemma_model_free, model).atexit = False
        built = library.gemma_model_build_ascii_vocab(
            model,
            *(_addr(tables[k]) for k in ("pieces", "piece_offsets", "piece_ids")),
            len(tables["piece_ids"]),
            min(_BUILD_THREADS, available_cpu_count()),
        )
        if built < 0:
            raise MemoryError(f"gemma_model_build_ascii_vocab could not build its piece table (status {built})")
        self._tokenizer, self._library, self._model = tokenizer, library, model
        self._added_tokens = added_tokens_snapshot(tokenizer)
        self.identity, self.largest_id = identity, tables["largest_id"]

    def encode_column(
        self,
        column: pa.Array | pa.ChunkedArray,
        eos: list[int],
        cap: int | None,
        threads: int,
        allocate: Callable[[int, type], np.ndarray] | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Encodes every non-empty string of ``column`` into ``(ids, offsets)`` pieces on ``threads`` threads."""
        if added_tokens_snapshot(self._tokenizer) != self._added_tokens:
            raise RuntimeError("the tokenizer's added tokens changed after its C encoder was built; build it again")
        rows, _chunks = column_rows(column)
        if not len(rows):
            return []
        split_special = bool(getattr(self._tokenizer, "split_special_tokens", False))
        bounds, outputs, buffers = run_chunk_encode(
            self._library.gemma_encode_chunks, self._model, rows, eos, cap, threads, split_special, allocate
        )
        longest = max(o.longest_uncut for o in outputs)
        fb_rows = np.concatenate([b[2][: o.n_fallback] for o, b in zip(outputs, buffers, strict=True)])
        spliced = {}
        if len(fb_rows):
            encoded, longest_fb = encode_rust_rows(
                encode_text_batches, self._tokenizer, row_texts(rows[fb_rows]), eos, cap, threads
            )
            longest = max(longest, longest_fb)
            spliced = dict(zip(fb_rows.tolist(), encoded, strict=True))
        self._tokenizer._eventual_warn_about_too_long_sequence(range(longest), None, True)
        return assemble_range_pieces(bounds, outputs, buffers, spliced)

    def __reduce__(self):
        return rebuild_gemma_spm_encoder, (self._tokenizer,)


def build_gemma_spm_encoder(
    tokenizer: PreTrainedTokenizer, serialized: str | None, model: ParsedBpeModel, *, identity: str | None = None
) -> tuple[GemmaSpmEncoder | None, str]:
    """Builds a :class:`GemmaSpmEncoder` from ``model``, or returns ``(None, reason)``."""
    if (reason := gemma_spm_unsupported_reason(model.spec, model)) is not None:
        return None, reason
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return None, "this host's pointers are not 64-bit, as the row views gemma_spm_bpe.c reads are laid out"
    compiled, tables = start_gemma_spm_compile(), _encoder_tables(model.spec, model)
    ident = identity if identity is not None else hashlib.md5(serialized.encode()).hexdigest()
    try:
        return GemmaSpmEncoder(tokenizer, tables, bind_library(compiled.result(), _SIGNATURES), ident), ""
    except (OSError, AttributeError, subprocess.CalledProcessError) as exc:
        return None, build_error_reason("gemma_spm_bpe.c", exc)


def rebuild_gemma_spm_encoder(tokenizer: PreTrainedTokenizer) -> GemmaSpmEncoder:
    """Rebuilds a pickled :class:`GemmaSpmEncoder` for ``tokenizer``."""
    threads = min(_BUILD_THREADS, available_cpu_count())
    if is_unmaterialized_lazy_tokenizer(tokenizer):
        raw = tokenizer.halo_lazy_raw_json_bytes()
        model = parse_bpe_model_bytes(raw, threads)
        encoder, reason = build_gemma_spm_encoder(tokenizer, None, model, identity=hashlib.sha256(raw).hexdigest())
    else:
        serialized = tokenizer.backend_tokenizer.to_str()
        encoder, reason = build_gemma_spm_encoder(tokenizer, serialized, parse_bpe_model(serialized, threads))
    if encoder is None:
        raise RuntimeError(f"the Gemma C encoder cannot be rebuilt for this tokenizer: {reason}")
    return encoder
