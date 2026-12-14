"""Lazy proxy for verified local stock fast BPE tokenizers (``HALO_LAZY_TOKENIZER``).
Serves raw-text bake attributes directly from ``tokenizer.json`` and ``tokenizer_config.json`` without loading
``AutoTokenizer``; any unserved attribute, call, or mutation transparently materializes the stock tokenizer."""

from __future__ import annotations

import fnmatch
import hashlib
import inspect
import json
import logging
import os
import re
import threading
import weakref
from pathlib import Path
from typing import Any

import numpy as np
from packaging.version import InvalidVersion, Version
from tokenizers import AddedToken, Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.auto.tokenization_auto import (
    MODEL_IDS_TO_TOKENIZERS_BACKEND,
    MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS,
    TOKENIZER_MAPPING_NAMES,
    tokenizer_class_from_name,
)

from halo.env import DP_COLD_COLLAPSE, LAZY_TOKENIZER, env_flag
from halo.model_loading.tokenizer_backend import is_stock_fast_tokenizer, is_stock_fast_tokenizer_class

logger = logging.getLogger(__name__)
_ga, _sa = object.__getattribute__, object.__setattr__

_SPECIAL_TOKENS_ATTRIBUTES = (
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
)
_VERY_LARGE_INTEGER, _INT32_MAX, _HEAD_SCAN_BYTES = int(1e30), int(np.iinfo(np.int32).max), 1 << 20

QWEN2_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
O200K_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
TEKKEN_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
SUPPORTED_SPLIT_PATTERNS = (QWEN2_SPLIT_PATTERN, O200K_SPLIT_PATTERN, TEKKEN_SPLIT_PATTERN)
SPLIT_STEP = {"type": "Split", "behavior": "Isolated", "invert": False}
BYTE_LEVEL_STEP = {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}
BPE_SETTINGS = {"type": "BPE", "dropout": None, "byte_fallback": False}
ADDED_FLAGS = ("special", "normalized", "lstrip", "rstrip", "single_word")

_GEMMA_STEPS = {
    "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
    "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False},
    "decoder": {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
        ],
    },
}
_GEMMA_BPE_SETTINGS = {
    "type": "BPE",
    "dropout": None,
    "continuing_subword_prefix": None,
    "end_of_word_suffix": None,
    "fuse_unk": True,
    "byte_fallback": True,
    "ignore_merges": False,
}
_MISTRAL_PATCH_TYPES = frozenset({"mistral", "mistral3", "voxtral", "ministral", "pixtral"})
_ABSENT_ON_STOCK_FAST = frozenset({"tokenizer", "_switch_to_input_mode", "image_processor", "feature_extractor"})
_BACKEND_NAMES = frozenset({"TokenizersBackend", "PythonBackend", "PreTrainedTokenizerFast"})
_SERVED_ATTRS = (
    frozenset(
        "is_fast backend name_or_path vocab_size model_max_length padding_side truncation_side model_input_names "
        "split_special_tokens verbose clean_up_tokenization_spaces deprecation_warnings pad_token_type_id "
        "extra_special_tokens all_special_tokens all_special_ids added_tokens_decoder added_tokens_encoder "
        "chat_template".split()
    )
    | set(_SPECIAL_TOKENS_ATTRIBUTES)
    | {f"{a}_id" for a in _SPECIAL_TOKENS_ATTRIBUTES}
)
_MODEL_OBJ_RE = re.compile(rb'"model"\s*:\s*\{')
_VOCAB_OBJ_RE = re.compile(rb'"vocab"\s*:\s*\{')
_MERGES_KEY_RE = re.compile(rb'"merges"\s*:\s*\[')
_COMMA_WS_RE, _TAIL_MERGES_RE = re.compile(rb"\s*,\s*"), re.compile(rb"\]\s*\}\s*\}\s*\Z")
_ASCII_UNICODE_ESCAPE_RE = re.compile(rb"\\(?:u00[2-7][0-9a-fA-F]|/)")
_UPPER_HEX_ESCAPE_RE = re.compile(rb"\\u[0-9a-fA-F]*[A-F]")

_live_lazy_tokenizers: weakref.WeakSet[LazyByteLevelBpeTokenizer] = weakref.WeakSet()
_live_set_lock = threading.Lock()


class _Reject(Exception):
    pass


def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise _Reject(msg)


def _reset_lazy_locks_in_child() -> None:
    global _live_set_lock
    _live_set_lock = threading.Lock()
    for tok in list(_live_lazy_tokenizers):
        _sa(tok, "_lock", threading.RLock())


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lazy_locks_in_child)


def is_lazy_byte_level_bpe_tokenizer(tokenizer: Any) -> bool:
    """True for :class:`LazyByteLevelBpeTokenizer` without triggering ``__getattr__``."""
    return bool(getattr(type(tokenizer), "halo_lazy_bpe_proxy", False))


def is_unmaterialized_lazy_tokenizer(tokenizer: Any) -> bool:
    """True for a lazy proxy that has not loaded its stock tokenizer yet."""
    return is_lazy_byte_level_bpe_tokenizer(tokenizer) and tokenizer.halo_lazy_is_unmaterialized()


def added_tokens_snapshot(tokenizer: Any) -> list[tuple]:
    """Sorted added-token tuples ``(id, content, special, normalized, lstrip, rstrip, single_word)``."""
    if is_unmaterialized_lazy_tokenizer(tokenizer):
        return tokenizer.halo_lazy_added_tokens_tuple()
    decoder = tokenizer.backend_tokenizer.get_added_tokens_decoder()
    return sorted((idx, tok.content, *(getattr(tok, flag) for flag in ADDED_FLAGS)) for idx, tok in decoder.items())


def adds_ids_without_specials(processor: dict | None) -> bool:
    """Whether ``processor`` adds tokens even when ``add_special_tokens=False``."""
    if processor is None or processor.get("type") == "ByteLevel":
        return False
    if processor.get("type") == "Sequence":
        return any(adds_ids_without_specials(step) for step in (processor.get("processors") or ()))
    single = [list(p) for p in (processor.get("single") or ())]
    return processor.get("type") != "TemplateProcessing" or single.count(["Sequence"]) != 1


def extract_split_pattern(spec: dict) -> str | None:
    """Split regex where ``pre_tokenizer`` is a supported ``Split`` followed by ``ByteLevel(use_regex=False)``."""
    pre = spec.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers") or []
    if pre.get("type") != "Sequence" or len(steps) != 2:
        return None
    pairs = zip(steps, (SPLIT_STEP, BYTE_LEVEL_STEP), strict=True)
    if any(step.get(k) != v for step, want in pairs for k, v in want.items()):
        return None
    pat = (steps[0].get("pattern") or {}).get("Regex")
    return pat if pat in SUPPORTED_SPLIT_PATTERNS else None


def _count_unescaped_quotes(buf: bytes, stop: int) -> int:
    total = buf.count(b'"', 0, stop)
    if total == 0:
        return 0
    escaped, pos = 0, 0
    while (hit := buf.find(b'\\"', pos, stop)) >= 0:
        bs = hit
        while bs > 0 and buf[bs - 1] == 92:
            bs -= 1
        if (hit + 1 - bs) & 1:
            escaped += 1
        pos = hit + 2
    return total - escaped


def _has_unescaped_pattern(buf: bytes, pattern: re.Pattern[bytes]) -> bool:
    for match in pattern.finditer(buf):
        hit = match.start()
        bs = hit
        while bs > 0 and buf[bs - 1] == 92:
            bs -= 1
        if ((hit - bs) & 1) == 0:
            return True
    return False


def _vocab_contains_key(vocab_raw: bytes, needle: bytes) -> bool:
    pat = b'"' + needle + b'"'
    pos, end = 0, len(vocab_raw)
    while (hit := vocab_raw.find(pat, pos)) >= 0:
        bs = hit
        while bs > 0 and vocab_raw[bs - 1] == 92:
            bs -= 1
        if ((hit - bs) & 1) == 0:
            before = hit - 1
            while before >= 0 and vocab_raw[before] in (32, 9, 10, 13):
                before -= 1
            if before >= 0 and vocab_raw[before] in (123, 44):
                after = hit + len(pat)
                while after < end and vocab_raw[after] in (32, 9, 10, 13):
                    after += 1
                if after < end and vocab_raw[after] == 58:
                    return True
        pos = hit + 1
    return False


def _strip_tokenizer_json_header(raw: bytes) -> tuple[dict, bytes, bytes, int] | None:
    n, head = len(raw), min(len(raw), _HEAD_SCAN_BYTES)
    if (m := _MODEL_OBJ_RE.search(raw, 0, head)) is None or (
        v := _VOCAB_OBJ_RE.search(raw, m.end() - 1, head)
    ) is None:
        return None
    v_start = v.end() - 1
    if (tail := _TAIL_MERGES_RE.search(raw, max(v_start, n - 64))) is None:
        return None
    mg_end = tail.start() + 1
    zero_alloc = env_flag(DP_COLD_COLLAPSE, default=False)
    for match in _MERGES_KEY_RE.finditer(raw, v_start):
        mg_start = match.end() - 1
        if mg_start >= mg_end:
            break
        vslice = raw[v_start : match.start()]
        if zero_alloc:
            close_rel = vslice.rfind(b"}")
            if close_rel <= 0 or not _COMMA_WS_RE.fullmatch(vslice[close_rel + 1 :]):
                continue
            if (quotes := _count_unescaped_quotes(vslice, close_rel)) & 1:
                continue
            vclean_slice = b""
        else:
            vclean = vslice.replace(b"\\\\", b"  ").replace(b'\\"', b"  ")
            close_rel = vclean.rfind(b"}")
            if close_rel <= 0 or not _COMMA_WS_RE.fullmatch(vslice[close_rel + 1 :]):
                continue
            if (quotes := vclean.count(b'"', 0, close_rel)) & 1:
                continue
            vclean_slice = vclean[: close_rel + 1]
        v_end = v_start + close_rel + 1
        try:
            spec = json.loads(raw[:v_start] + b"{}" + raw[v_end:mg_start] + b"[]" + raw[mg_end:])
        except ValueError:
            continue
        if (
            isinstance(spec, dict)
            and isinstance(spec.get("model"), dict)
            and spec["model"].get("vocab") == {}
            and spec["model"].get("merges") == []
        ):
            return spec, raw[v_start:v_end], vclean_slice, quotes // 2
    return None


def _find_added_in_vocab_bytes(vocab_raw: bytes, vocab_cleaned: bytes, contents: list[str]) -> set[str] | None:
    if not contents:
        return set()
    non_ascii = any(not c.isascii() for c in contents)
    if not vocab_cleaned:
        if (b"\\u00" in vocab_raw or b"\\/" in vocab_raw) and _has_unescaped_pattern(
            vocab_raw, _ASCII_UNICODE_ESCAPE_RE
        ):
            return None
        if non_ascii and b"\\u" in vocab_raw and _has_unescaped_pattern(vocab_raw, _UPPER_HEX_ESCAPE_RE):
            return None
    elif _ASCII_UNICODE_ESCAPE_RE.search(vocab_cleaned) or (non_ascii and _UPPER_HEX_ESCAPE_RE.search(vocab_cleaned)):
        return None

    def needles(s: str) -> set[bytes]:
        out = {json.dumps(s, ensure_ascii=False).encode("utf-8")[1:-1]}
        if not s.isascii():
            out.add(json.dumps(s, ensure_ascii=True).encode("ascii")[1:-1])
        return out

    if not vocab_cleaned:
        return {c for c in contents if any(_vocab_contains_key(vocab_raw, needle) for needle in needles(c))}

    found: set[str] = set()
    plain: dict[bytes, str] = {}
    escaped: list[str] = []
    for c in contents:
        if '"' in c or "\\" in c:
            escaped.append(c)
        else:
            for needle in needles(c):
                plain[needle] = c
    if plain:
        keys = set(vocab_cleaned.split(b'"')[1::2])
        found.update(c for needle, c in plain.items() if needle in keys)
    if escaped:
        raw_keys, pos = set(), 0
        for idx, part in enumerate(vocab_cleaned.split(b'"')):
            if idx & 1:
                raw_keys.add(vocab_raw[pos : pos + len(part)])
            pos += len(part) + 1
        found.update(c for c in escaped if needles(c) & raw_keys)
    return found


def _parse_token_entry(value: Any) -> tuple[str, dict[str, bool] | None] | None:
    if value is None or isinstance(value, str):
        return None if value is None else (value, None)
    if isinstance(value, dict) and value.get("__type") == "AddedToken" and isinstance(value.get("content"), str):
        sp, norm = bool(value.get("special", False)), value.get("normalized")
        rest = {f: bool(value.get(f, False)) for f in ("lstrip", "rstrip", "single_word")}
        return value["content"], {"special": sp, "normalized": (not sp) if norm is None else bool(norm), **rest}
    raise _Reject(f"unsupported special token descriptor {type(value).__name__}")


def _resolve_local_tokenizer_class(directory: Path, tokenizer_config: dict) -> tuple[type | None, str]:
    if "auto_map" in tokenizer_config or tokenizer_config.get("fix_mistral_regex", False) is not False:
        return None, "tokenizer_config.json sets auto_map or fix_mistral_regex"
    model_config: dict[str, Any] = {}
    if (cfg_path := directory / "config.json").is_file():
        try:
            model_config = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"config.json unreadable ({exc})"
        if (
            not isinstance(model_config, dict)
            or "auto_map" in model_config
            or model_config.get("is_encoder_decoder")
            or model_config.get("model_type") == "encoder-decoder"
        ):
            return None, "unsupported config.json (non-dict, auto_map, or encoder-decoder)"

    mtype, mname = model_config.get("model_type"), model_config.get("model_name")
    try:
        tf5 = Version(str(model_config.get("transformers_version") or "0")) >= Version("5.0.0")
    except InvalidVersion:
        tf5 = False
    if mtype in _MISTRAL_PATCH_TYPES and not tf5:
        return None, f"model_type={mtype!r} may invoke Mistral regex patching"

    tok_cls, cfg_cls = tokenizer_config.get("tokenizer_class"), model_config.get("tokenizer_class")
    hub_cls = tok_cls or cfg_cls
    mapped = TOKENIZER_MAPPING_NAMES.get(mtype) if mtype else None
    reg_name = mapped.removesuffix("Fast") if mapped else None
    bad_hub = mtype in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS or mname in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS
    name_lo = raw_name.lower() if isinstance((raw_name := model_config.get("_name_or_path")), str) else ""

    resolved: type | None = None
    if any(fnmatch.fnmatch(name_lo, pat) for pat in MODEL_IDS_TO_TOKENIZERS_BACKEND) or (
        hub_cls
        and hub_cls.removesuffix("Fast") == "LlamaTokenizer"
        and reg_name != "MistralCommonBackend"
        and not bad_hub
    ):
        resolved = PreTrainedTokenizerFast
    elif hub_cls and reg_name and reg_name != hub_cls.removesuffix("Fast"):
        if reg_name == "MistralCommonBackend":
            return None, "MistralCommonBackend model_type"
        if reg_name not in _BACKEND_NAMES:
            cand = tokenizer_class_from_name(reg_name if bad_hub else hub_cls)
            if cand is not None and cand.__name__ not in _BACKEND_NAMES:
                resolved = cand
        resolved = resolved or PreTrainedTokenizerFast
    elif tok_cls:
        if tok_cls in ("TokenizersBackend", "PreTrainedTokenizerFast"):
            resolved = PreTrainedTokenizerFast
        else:
            stem = tok_cls.removesuffix("Fast")
            cand = tokenizer_class_from_name(stem) or tokenizer_class_from_name(stem + "Fast")
            resolved = PreTrainedTokenizerFast if cand is None or cand.__name__ == "PythonBackend" else cand
    elif cfg_cls:
        is_fast_name = cfg_cls in ("TokenizersBackend", "PreTrainedTokenizerFast")
        resolved = PreTrainedTokenizerFast if is_fast_name else tokenizer_class_from_name(cfg_cls.removesuffix("Fast"))
    elif mtype is not None:
        if mapped == "MistralCommonBackend":
            return None, "MistralCommonBackend model_type"
        resolved = tokenizer_class_from_name(mapped) if mapped is not None else PreTrainedTokenizerFast

    if resolved is None:
        return None, "could not resolve tokenizer class from local config"
    plain = resolved is PreTrainedTokenizerFast or (
        issubclass(resolved, PreTrainedTokenizerFast)
        and "__init__" not in resolved.__dict__
        and resolved.__module__.startswith("transformers.")
    )
    known = issubclass(resolved, PreTrainedTokenizerFast) and (resolved.__name__, resolved.__module__) in {
        ("Qwen2Tokenizer", "transformers.models.qwen2.tokenization_qwen2"),
        ("GemmaTokenizer", "transformers.models.gemma.tokenization_gemma"),
    }
    if not (plain or known) or not is_stock_fast_tokenizer_class(resolved):
        return None, f"tokenizer class {resolved.__module__}.{resolved.__name__} unsupported"
    return resolved, ""


def _class_special_defaults(target_cls: type) -> dict[str, Any]:
    defaults: dict[str, Any] = dict.fromkeys(_SPECIAL_TOKENS_ATTRIBUTES)
    try:
        params = inspect.signature(target_cls.__init__).parameters
    except (TypeError, ValueError):
        return defaults
    for key in _SPECIAL_TOKENS_ATTRIBUTES:
        if (p := params.get(key)) is not None and p.default is not inspect.Parameter.empty:
            defaults[key] = p.default
    return defaults


def _check_special_ref(
    content: str, flags: dict[str, bool] | None, by_content: dict, is_qwen2: bool, label: str
) -> dict:
    ref = by_content.get(content)
    _need(ref is not None and ref["special"] and not ref["normalized"], f"{label} {content!r} not reconciled")
    _need(
        not (is_qwen2 and any(ref[f] for f in ("lstrip", "rstrip", "single_word"))),
        f"Qwen2 resets flags on {content!r}",
    )
    if flags is not None:
        _need(
            all(flags[f] == ref[f] for f in ("lstrip", "rstrip", "single_word", "normalized")),
            f"{label} flags disagree",
        )
    return ref


def _verify_and_build_state(
    model_name_or_path: str | os.PathLike[str],
    directory: Path,
    tok_cfg: dict[str, Any],
    target_cls: type,
    raw_bytes: bytes,
) -> tuple[dict[str, Any] | None, str]:
    try:
        return _build_state_or_reject(model_name_or_path, directory, tok_cfg, target_cls, raw_bytes), ""
    except _Reject as exc:
        return None, str(exc)


def _build_state_or_reject(
    model_name_or_path: str | os.PathLike[str],
    directory: Path,
    tok_cfg: dict[str, Any],
    target_cls: type,
    raw_bytes: bytes,
) -> dict[str, Any]:
    stripped = _strip_tokenizer_json_header(raw_bytes)
    _need(stripped is not None, "tokenizer.json layout not supported by fast header scanner")
    spec, vocab_raw, vocab_cleaned, vocab_size = stripped  # type: ignore[misc]
    _need(vocab_size >= 256 and spec.get("padding") is None and spec.get("truncation") is None, "vocab or pad/trunc")

    is_qwen2, is_gemma = target_cls.__name__ == "Qwen2Tokenizer", target_cls.__name__ == "GemmaTokenizer"
    ms, defaults = spec.get("model") or {}, _class_special_defaults(target_cls)
    if is_gemma:
        _need(
            all(spec.get(k) == v for k, v in _GEMMA_STEPS.items())
            and all(ms.get(k) == v for k, v in _GEMMA_BPE_SETTINGS.items()),
            "tokenizer.json differs from GemmaTokenizer BPE",
        )
        unk = _parse_token_entry(tok_cfg.get("unk_token", defaults["unk_token"]))
        _need(unk is not None and ms.get("unk_token") == unk[0], "Gemma BPE unk_token disagrees with config")
    else:
        norm = spec.get("normalizer")
        _need(
            not (is_qwen2 and (norm != {"type": "NFC"} or bool(tok_cfg.get("add_prefix_space", False)))),
            "Qwen2 norm/prefix",
        )
        _need(is_qwen2 or norm in (None, {"type": "NFC"}), f"normalizer {norm!r} is neither NFC nor absent")
        pat = extract_split_pattern(spec)
        _need(pat is not None and (not is_qwen2 or pat == QWEN2_SPLIT_PATTERN), "unsupported pre_tokenizer")
        qwen_bad = is_qwen2 and (
            ms.get("unk_token") is not None or bool(ms.get("fuse_unk")) or bool(ms.get("ignore_merges"))
        )
        _need(
            all(ms.get(k) == v for k, v in BPE_SETTINGS.items())
            and not ms.get("continuing_subword_prefix")
            and not ms.get("end_of_word_suffix")
            and isinstance(ms.get("ignore_merges", False), bool)
            and not qwen_bad,
            "model settings unsupported",
        )
    _need(not adds_ids_without_specials(spec.get("post_processor")), "post_processor adds ids without specials")

    spec_added = spec.get("added_tokens")
    _need(isinstance(spec_added, list), "added_tokens is not a list")
    by_id: dict[int, dict[str, Any]] = {}
    by_content: dict[str, dict[str, Any]] = {}
    for entry in spec_added:
        _need(isinstance(entry, dict), "malformed added_tokens entry")
        idx, content = entry.get("id"), entry.get("content")
        valid = (
            isinstance(idx, int)
            and not isinstance(idx, bool)
            and 0 <= idx <= _INT32_MAX
            and isinstance(content, str)
            and bool(content)
            and all(isinstance(entry.get(f), bool) for f in ADDED_FLAGS)
            and not entry["normalized"]
            and idx not in by_id
            and content not in by_content
        )
        _need(valid, f"unsupported or duplicate added token {content!r}")
        by_id[idx] = by_content[content] = entry

    if "added_tokens_decoder" in tok_cfg:
        cfg_dec = tok_cfg["added_tokens_decoder"]
        _need(isinstance(cfg_dec, dict) and len(cfg_dec) == len(by_id), "added_tokens_decoder size mismatch")
        for raw_idx, raw_tok in cfg_dec.items():
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError) as exc:
                raise _Reject(f"non-integer added_tokens_decoder key {raw_idx!r}") from exc
            _need(idx in by_id and isinstance(raw_tok, dict), f"added_tokens_decoder id {idx} missing")
            ref, sp, nval = by_id[idx], bool(raw_tok.get("special", False)), raw_tok.get("normalized")
            ok = (
                raw_tok.get("content") == ref["content"]
                and sp == ref["special"]
                and ((not sp) if nval is None else bool(nval)) == ref["normalized"]
                and all(bool(raw_tok.get(f, False)) == ref[f] for f in ("lstrip", "rstrip", "single_word"))
            )
            _need(ok, f"added_tokens_decoder entry {idx} disagrees with tokenizer.json")

    sorted_ids = sorted(by_id)
    in_vocab = _find_added_in_vocab_bytes(vocab_raw, vocab_cleaned, [by_id[i]["content"] for i in sorted_ids])
    _need(in_vocab is not None, "ambiguous JSON escaping while verifying added tokens")
    outside_ids = [i for i in sorted_ids if by_id[i]["content"] not in in_vocab]
    if is_qwen2 or is_gemma:
        _need(
            all(i < vocab_size for i in sorted_ids if by_id[i]["content"] in in_vocab),
            "in-vocab added id >= vocab_size",
        )
        _need(
            not outside_ids or outside_ids == list(range(vocab_size, vocab_size + len(outside_ids))),
            "non-contiguous added ids",
        )

    named_extra: dict[str, str] = {}
    for key, val in tok_cfg.items():
        if (
            key in ("add_bos_token", "add_eos_token")
            or key in _SPECIAL_TOKENS_ATTRIBUTES
            or not key.endswith("_token")
            or val is None
        ):
            continue
        _need(
            isinstance(val, str) and key not in _SERVED_ATTRS and not hasattr(LazyByteLevelBpeTokenizer, key),
            f"custom {key!r}",
        )
        named_extra[key] = val
    raw_extra = None if (re_val := tok_cfg.get("extra_special_tokens")) == {} else re_val
    if isinstance(raw_extra, dict):
        _need("additional_special_tokens" not in tok_cfg, "extra_special_tokens beside additional_special_tokens")
        for name, val in raw_extra.items():
            ok = (
                isinstance(name, str)
                and name.isidentifier()
                and name not in _SPECIAL_TOKENS_ATTRIBUTES
                and not name.endswith(("_id", "_ids"))
                and name not in _SERVED_ATTRS
                and not hasattr(LazyByteLevelBpeTokenizer, name)
                and isinstance(val, str)
            )
            _need(ok, f"extra_special_tokens entry {name!r} unsupported")
        named_extra, raw_extra = {**named_extra, **raw_extra}, None
    if raw_extra is None and "additional_special_tokens" in tok_cfg:
        raw_extra = tok_cfg.get("additional_special_tokens")
    _need(raw_extra is None or isinstance(raw_extra, (list, tuple)), "extra_special_tokens unsupported type")

    special_map: dict[str, str | None] = {}
    special_ids: dict[str, int | None] = {}
    extra_special: list[str] = []
    for attr in (*_SPECIAL_TOKENS_ATTRIBUTES, *named_extra):
        raw_val = named_extra[attr] if attr in named_extra else tok_cfg.get(attr, defaults[attr])
        if (parsed := _parse_token_entry(raw_val)) is None:
            special_map[attr] = special_ids[attr] = None
        else:
            ref = _check_special_ref(parsed[0], parsed[1], by_content, is_qwen2, f"special token {attr}")
            special_map[attr], special_ids[attr] = parsed[0], ref["id"]
    for item in raw_extra or ():
        if (parsed := _parse_token_entry(item)) is not None:
            _check_special_ref(parsed[0], parsed[1], by_content, is_qwen2, "extra special token")
            extra_special.append(parsed[0])

    max_len = tok_cfg.get("model_max_length", tok_cfg.get("max_len"))
    if max_len is None:
        sizes = getattr(target_cls, "max_model_input_sizes", None) or {}
        max_len = sizes.get(str(model_name_or_path), _VERY_LARGE_INTEGER)
    _need(isinstance(max_len, int) and not isinstance(max_len, bool), f"non-integer model_max_length {max_len!r}")
    pad_side = tok_cfg.get("padding_side", getattr(target_cls, "padding_side", "right"))
    trunc_side = tok_cfg.get("truncation_side", getattr(target_cls, "truncation_side", "right"))
    _need(pad_side in ("right", "left") and trunc_side in ("right", "left"), "invalid padding_side or truncation_side")
    has_ext_tpl = (directory / "chat_template.json").exists() or (directory / "additional_chat_templates").exists()
    chat_tpl = tok_cfg.get("chat_template")
    if (directory / "chat_template.jinja").exists():
        if chat_tpl is None:
            chat_tpl = (directory / "chat_template.jinja").read_text(encoding="utf-8")
        else:
            has_ext_tpl = True
    if isinstance(chat_tpl, (list, tuple)):
        try:
            chat_tpl = {item["name"]: item["template"] for item in chat_tpl}
        except (TypeError, KeyError) as exc:
            raise _Reject("unrecognized list chat_template format") from exc

    eos_ref = by_content.get(special_map["eos_token"]) if special_map["eos_token"] is not None else None
    default_inputs = getattr(target_cls, "model_input_names", ["input_ids", "attention_mask"])
    served: dict[str, Any] = {
        "is_fast": True,
        "backend": "tokenizers",
        "name_or_path": str(model_name_or_path),
        "vocab_size": vocab_size,
        "model_max_length": max_len,
        "padding_side": pad_side,
        "truncation_side": trunc_side,
        "model_input_names": list(tok_cfg.get("model_input_names", default_inputs)),
        "split_special_tokens": bool(tok_cfg.get("split_special_tokens", False)),
        "verbose": bool(tok_cfg.get("verbose", False)),
        "clean_up_tokenization_spaces": bool(tok_cfg.get("clean_up_tokenization_spaces", False)),
        "pad_token_type_id": 0,
        **{a: special_map[a] for a in _SPECIAL_TOKENS_ATTRIBUTES},
        **{f"{a}_id": special_ids[a] for a in _SPECIAL_TOKENS_ATTRIBUTES},
    }
    if not has_ext_tpl:
        served["chat_template"] = chat_tpl
    return {
        "model_name_or_path": str(model_name_or_path),
        "tokenizer_file": directory / "tokenizer.json",
        "target_cls": target_cls,
        "total_len": vocab_size + len(outside_ids),
        "special_map": special_map,
        "special_ids": special_ids,
        "special_attributes": (*_SPECIAL_TOKENS_ATTRIBUTES, *named_extra),
        "extra_special_tokens": extra_special,
        "spec_by_id": by_id,
        "spec_by_content": by_content,
        "added_tokens_tuple": sorted((i, e["content"], *(e[f] for f in ADDED_FLAGS)) for i, e in by_id.items()),
        "eos_is_plain_special": bool(eos_ref and eos_ref["special"] and not any(eos_ref[f] for f in ADDED_FLAGS[1:])),
        "raw_json_bytes": raw_bytes,
        "served": served,
    }


def _rebuild_lazy_tokenizer(path: str | os.PathLike[str], pad_eq_eos: bool, warnings_state: dict[str, bool]) -> Any:
    tok = try_load_lazy_tokenizer_from_dir(path) or AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    if pad_eq_eos and tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.deprecation_warnings.update(warnings_state)
    return tok


def _identity_unpickle(obj: Any) -> Any:
    return obj


class LazyByteLevelBpeTokenizer:
    """Lazy proxy for a verified local stock fast BPE tokenizer; materializes ``AutoTokenizer`` on unserved access."""

    halo_lazy_bpe_proxy = True

    def __init__(self, state: dict[str, Any]) -> None:
        state["served"]["deprecation_warnings"] = {}
        init = {
            "_lock": threading.RLock(),
            "_materialized": None,
            "_raw_rust_backend": None,
            "_file_sha256": None,
            "_deferred_pad_equals_eos": False,
            "_added_tokens_decoder_cache": None,
            "_state": state,
        }
        for k, v in init.items():
            _sa(self, k, v)
        with _live_set_lock:
            _live_lazy_tokenizers.add(self)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(mat) if (mat := _ga(self, "_materialized")) is not None else _ga(self, "_state")["target_cls"]

    def _materialize(self) -> Any:
        if (mat := _ga(self, "_materialized")) is not None:
            return mat
        with _ga(self, "_lock"):
            if (mat := _ga(self, "_materialized")) is not None:
                return mat
            st = _ga(self, "_state")
            real = AutoTokenizer.from_pretrained(st["model_name_or_path"], trust_remote_code=False)
            if _ga(self, "_deferred_pad_equals_eos") and real.pad_token is None:
                real.pad_token = real.eos_token
            if warnings := st["served"]["deprecation_warnings"]:
                real.deprecation_warnings.update(warnings)
            _sa(self, "_materialized", real)
            st["raw_json_bytes"] = None
            _sa(self, "_raw_rust_backend", None)
            return real

    def halo_lazy_is_unmaterialized(self) -> bool:
        return _ga(self, "_materialized") is None

    def halo_lazy_is_stock_fast_tokenizer(self) -> bool:
        if (mat := _ga(self, "_materialized")) is not None:
            return is_stock_fast_tokenizer(mat)
        return is_stock_fast_tokenizer_class(_ga(self, "_state")["target_cls"])

    def halo_lazy_raw_json_bytes(self) -> bytes:
        st = _ga(self, "_state")
        return st["raw_json_bytes"] if st["raw_json_bytes"] is not None else Path(st["tokenizer_file"]).read_bytes()

    def halo_lazy_release_raw_json_bytes(self) -> None:
        _ga(self, "_state")["raw_json_bytes"] = None

    def halo_lazy_set_file_sha256(self, digest: str) -> None:
        _sa(self, "_file_sha256", digest)

    def halo_lazy_added_tokens_tuple(self) -> list[tuple]:
        return list(_ga(self, "_state")["added_tokens_tuple"])

    def halo_lazy_untruncated_rust_backend(self) -> Any:
        if (mat := _ga(self, "_materialized")) is not None:
            backend = mat.backend_tokenizer
        elif (backend := _ga(self, "_raw_rust_backend")) is None:
            with _ga(self, "_lock"):
                if (backend := _ga(self, "_raw_rust_backend")) is None:
                    backend = Tokenizer.from_file(str(_ga(self, "_state")["tokenizer_file"]))
                    _sa(self, "_raw_rust_backend", backend)
        if backend.truncation is not None:
            backend.no_truncation()
        if backend.padding is not None:
            backend.no_padding()
        backend.encode_special_tokens = self.split_special_tokens
        return backend

    def halo_lazy_content_signature(self) -> str:
        if (digest := _ga(self, "_file_sha256")) is None:
            digest = hashlib.sha256(self.halo_lazy_raw_json_bytes()).hexdigest()
            _sa(self, "_file_sha256", digest)
        return f"lazy-tokenizer-json:{digest}"

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        return len(mat) if (mat := _ga(self, "_materialized")) is not None else _ga(self, "_state")["total_len"]

    def __repr__(self) -> str:
        if (mat := _ga(self, "_materialized")) is not None:
            return repr(mat)
        st = _ga(self, "_state")
        cls_name, path, total = st["target_cls"].__name__, st["model_name_or_path"], st["total_len"]
        return f"LazyByteLevelBpeTokenizer(target={cls_name}, name_or_path={path!r}, len={total})"

    def get_added_vocab(self) -> dict[str, int]:
        return mat.get_added_vocab() if (mat := _ga(self, "_materialized")) is not None else self.added_tokens_encoder

    def _eventual_warn_about_too_long_sequence(self, ids: Any, max_length: int | None, verbose: bool) -> None:
        if (mat := _ga(self, "_materialized")) is not None:
            mat._eventual_warn_about_too_long_sequence(ids, max_length, verbose)
            return
        max_len = self.model_max_length
        if max_length is None and len(ids) > max_len and verbose and max_len != 0:
            warnings = _ga(self, "_state")["served"]["deprecation_warnings"]
            key = "sequence-length-is-longer-than-the-specified-maximum"
            if not warnings.get(key, False):
                logger.warning(
                    "Token indices sequence length is longer than the specified maximum sequence length "
                    f"for this model ({len(ids)} > {max_len}). Running this sequence through the model "
                    "will result in indexing errors"
                )
            warnings[key] = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._materialize()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if (mat := _ga(self, "_materialized")) is not None:
            return getattr(mat, name)
        st = _ga(self, "_state")
        if name in st["served"]:
            return st["served"][name]
        if name == "extra_special_tokens":
            return list(st["extra_special_tokens"])
        if name == "all_special_tokens":
            seen = [t for a in st["special_attributes"] if (t := st["special_map"][a]) is not None]
            return list(dict.fromkeys([*seen, *st["extra_special_tokens"]]))
        if name == "all_special_ids":
            return [st["spec_by_content"][t]["id"] for t in self.all_special_tokens]
        if name == "added_tokens_encoder":
            return {e["content"]: i for i, e in sorted(st["spec_by_id"].items())}
        if name == "added_tokens_decoder":
            if (cached := _ga(self, "_added_tokens_decoder_cache")) is None:
                cached = {
                    i: AddedToken(e["content"], **{f: e[f] for f in ADDED_FLAGS})
                    for i, e in sorted(st["spec_by_id"].items())
                }
                _sa(self, "_added_tokens_decoder_cache", cached)
            return dict(cached)
        if name in _ABSENT_ON_STOCK_FAST and not hasattr(st["target_cls"], name):
            raise AttributeError(name)
        return getattr(self._materialize(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if (mat := _ga(self, "_materialized")) is not None:
            setattr(mat, name, value)
            return
        st = _ga(self, "_state")
        if (
            name == "pad_token"
            and value is not None
            and st["special_map"]["pad_token"] is None
            and st["eos_is_plain_special"]
            and str(value) == st["special_map"]["eos_token"]
        ):
            st["special_map"]["pad_token"] = st["served"]["pad_token"] = st["special_map"]["eos_token"]
            st["special_ids"]["pad_token"] = st["served"]["pad_token_id"] = st["special_ids"]["eos_token"]
            _sa(self, "_deferred_pad_equals_eos", True)
            return
        setattr(self._materialize(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(self._materialize(), name)

    def __reduce__(self):
        if (mat := _ga(self, "_materialized")) is not None:
            return (_identity_unpickle, (mat,))
        st = _ga(self, "_state")
        if not Path(st["model_name_or_path"]).is_dir():
            return (_identity_unpickle, (self._materialize(),))
        args = (
            st["model_name_or_path"],
            _ga(self, "_deferred_pad_equals_eos"),
            dict(st["served"]["deprecation_warnings"]),
        )
        return (_rebuild_lazy_tokenizer, args)


def _fallback(path: Any, reason: str) -> None:
    logger.info("Using stock AutoTokenizer for %s: %s.", path, reason)
    return None


def try_load_lazy_tokenizer_from_dir(model_name_or_path: str | os.PathLike[str]) -> LazyByteLevelBpeTokenizer | None:
    """Build a :class:`LazyByteLevelBpeTokenizer` for a verified local directory, else log and return None."""
    if not env_flag(LAZY_TOKENIZER, default=True):
        return None
    directory = Path(model_name_or_path)
    tok_json, tok_cfg_path = directory / "tokenizer.json", directory / "tokenizer_config.json"
    if not directory.is_dir() or not tok_json.is_file() or not tok_cfg_path.is_file():
        return _fallback(model_name_or_path, "missing local tokenizer.json or tokenizer_config.json")
    try:
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return _fallback(model_name_or_path, f"tokenizer_config.json unreadable ({exc})")
    if not isinstance(tok_cfg, dict) or "fast_tokenizer_files" in tok_cfg:
        return _fallback(model_name_or_path, "unsupported tokenizer_config.json shape")
    has_legacy = (directory / "added_tokens.json").exists() or (directory / "special_tokens_map.json").exists()
    if "added_tokens_decoder" not in tok_cfg and has_legacy:
        return _fallback(model_name_or_path, "legacy added_tokens.json/special_tokens_map.json")
    target_cls, reason = _resolve_local_tokenizer_class(directory, tok_cfg)
    if target_cls is None:
        return _fallback(model_name_or_path, reason)
    try:
        raw_bytes = tok_json.read_bytes()
    except OSError as exc:
        return _fallback(model_name_or_path, f"tokenizer.json unreadable ({exc})")
    state, reason = _verify_and_build_state(model_name_or_path, directory, tok_cfg, target_cls, raw_bytes)
    if state is None:
        return _fallback(model_name_or_path, reason)
    logger.info("Using lazy byte-level BPE tokenizer (%s) for %s.", target_cls.__name__, model_name_or_path)
    return LazyByteLevelBpeTokenizer(state)


def maybe_load_lazy_tokenizer(config: Any) -> LazyByteLevelBpeTokenizer | None:
    """Fast-path entry for ``prepare_dataset_tool.load_tokenizer`` on plain local raw-text HF bakes."""
    if not env_flag(LAZY_TOKENIZER, default=True):
        return None
    path = config.model_name_or_path
    if getattr(config, "mode", None) != "text" or getattr(config, "tokenizer_backend", "hf") != "hf":
        return _fallback(path, "non-text or non-hf backend")
    overrides = any(getattr(config, a, None) for a in ("pad_token", "eos_token", "bos_token", "chat_template"))
    if getattr(config, "trust_remote_code", False) or overrides:
        return _fallback(path, "trust_remote_code or explicit tokenizer overrides configured")
    return try_load_lazy_tokenizer_from_dir(path)
