"""Collapsed cold C library bundles and fast local config packability checks (``HALO_DP_COLD_COLLAPSE``)."""

import json
from pathlib import Path
from typing import Any

from halo.data.pipeline.vector_pack_sink import is_vector_pack_sink_enabled
from halo.env import (
    BPE_MODEL_JSON,
    BYTE_LEVEL_BPE,
    DP_COLD_COLLAPSE,
    GEMMA_SPM_BPE,
    PARQUET_C_DECODER,
    env_flag,
)
from halo.model_loading.lazy_tokenizer import (
    O200K_SPLIT_PATTERN,
    QWEN2_SPLIT_PATTERN,
    TEKKEN_SPLIT_PATTERN,
    extract_split_pattern,
)
from halo.model_loading.native_build import (
    find_native_bundle,
    peek_tokenizer_json_fields,
    register_native_bundle,
    start_c_bundle_compile,
)
from halo.models.attention.layout import compressed_layer_types
from halo.models.segment_markers import (
    find_unmarked_sequence_mixer,
    has_dense_packing_leak,
    packing_isolation_is_measured,
)

_HALO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_LOADING_DIR = _HALO_ROOT / "model_loading"
_INCLUDE_FLAG = f"-I{_MODEL_LOADING_DIR}"
_PARQUET_SRC = _HALO_ROOT / "data" / "sources" / "parquet_strings.c"
_BMJ_SRC = _MODEL_LOADING_DIR / "bpe_model_json.c"
_BPE_SRC = _MODEL_LOADING_DIR / "byte_level_bpe.c"
_GEMMA_SRC = _MODEL_LOADING_DIR / "gemma_spm_bpe.c"
_VSINK_SRC = _HALO_ROOT / "data" / "pipeline" / "vector_pack_sink.c"

_GEMMA_NORMALIZER = {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}
_BPE_PATTERN_VARIANTS = {
    QWEN2_SPLIT_PATTERN: "qwen2",
    O200K_SPLIT_PATTERN: "o200k",
    TEKKEN_SPLIT_PATTERN: "tekken",
}
_O200K_FLAGS = (_INCLUDE_FLAG, "-DBPE_FAMILY_QWEN2=0", "-DBPE_FAMILY_O200K=1", "-DBPE_FAMILY_TEKKEN=0")
_TEKKEN_FLAGS = (_INCLUDE_FLAG, "-DBPE_FAMILY_QWEN2=0", "-DBPE_FAMILY_O200K=0", "-DBPE_FAMILY_TEKKEN=1")
_QWEN2_FLAGS = (_INCLUDE_FLAG, "-DBPE_FAMILY_QWEN2=1", "-DBPE_FAMILY_CASED=0")
_VARIANT_SPECS: dict[str, tuple[tuple[Path, tuple[str, ...]], ...]] = {
    "qwen2": (
        (_BPE_SRC, ("-O0", *_QWEN2_FLAGS, "-DBPE_UNITS=4")),
        (_BPE_SRC, ("-O1", *_QWEN2_FLAGS, "-DBPE_UNITS=258")),
        (_BPE_SRC, ("-O1", *_QWEN2_FLAGS, "-DBPE_UNITS=520")),
        (_BPE_SRC, ("-O1", *_QWEN2_FLAGS, "-DBPE_UNITS=16")),
    ),
    "o200k": (
        (_BPE_SRC, ("-O0", *_O200K_FLAGS, "-DBPE_UNITS=4")),
        (_BPE_SRC, ("-O1", *_O200K_FLAGS, "-DBPE_UNITS=258")),
        (_BPE_SRC, ("-O1", *_O200K_FLAGS, "-DBPE_UNITS=544")),
        (_BPE_SRC, ("-O1", *_O200K_FLAGS, "-DBPE_UNITS=64")),
    ),
    "tekken": (
        (_BPE_SRC, ("-O0", *_TEKKEN_FLAGS, "-DBPE_UNITS=4")),
        (_BPE_SRC, ("-O1", *_TEKKEN_FLAGS, "-DBPE_UNITS=258")),
        (_BPE_SRC, ("-O1", *_TEKKEN_FLAGS, "-DBPE_UNITS=544")),
        (_BPE_SRC, ("-O1", *_TEKKEN_FLAGS, "-DBPE_UNITS=128")),
    ),
    "gemma": (
        (_GEMMA_SRC, ("-O1", _INCLUDE_FLAG, "-DGEMMA_UNITS=2")),
        (_GEMMA_SRC, ("-O0", _INCLUDE_FLAG, "-DGEMMA_UNITS=4")),
        (_GEMMA_SRC, ("-O0", _INCLUDE_FLAG, "-DGEMMA_UNITS=8")),
        (_GEMMA_SRC, ("-O1", _INCLUDE_FLAG, "-DGEMMA_UNITS=16")),
    ),
}
_FLASH_DECLARED_LEAKY_TYPES = frozenset({"gpt_oss"})


def is_cold_collapse_enabled() -> bool:
    """Whether ``HALO_DP_COLD_COLLAPSE`` is enabled (off by default)."""
    return env_flag(DP_COLD_COLLAPSE, default=False)


def _leaves_text_whole(pre: dict | None) -> bool:
    if pre is None:
        return True
    return pre.get("type") == "Split" and pre.get("pattern") == {"String": " "} and pre.get("invert") is False


def _detect_tokenizer_variant(model_dir: str) -> str | None:
    fields = peek_tokenizer_json_fields(Path(model_dir) / "tokenizer.json", ("normalizer", "pre_tokenizer"))
    if fields is None:
        return None
    norm, pre = fields["normalizer"], fields["pre_tokenizer"]
    if norm in (None, {"type": "NFC"}) and (pat := extract_split_pattern(fields)) is not None:
        return _BPE_PATTERN_VARIANTS.get(pat)
    if norm == _GEMMA_NORMALIZER and _leaves_text_whole(pre):
        return "gemma"
    return None


def start_cold_data_bundles(model_dir: str, *, with_pack: bool) -> None:
    """Starts at most two collapsed C shared-library builds (I/O+JSON and encoder+vector-sink) in parallel."""
    if not is_cold_collapse_enabled():
        return
    variant = _detect_tokenizer_variant(model_dir)
    want_pq = env_flag(PARQUET_C_DECODER, default=True) and find_native_bundle("parquet_strings") is None
    want_bmj = (
        variant is not None
        and env_flag(BPE_MODEL_JSON, default=True)
        and (
            (variant == "gemma" and env_flag(GEMMA_SPM_BPE, default=True))
            or (variant != "gemma" and env_flag(BYTE_LEVEL_BPE, default=True))
        )
        and find_native_bundle("bpe_model_json") is None
    )
    early_specs: list[tuple[Path, tuple[str, ...]]] = []
    early_roles: list[str] = []
    if want_pq:
        early_specs.extend(((_PARQUET_SRC, ("-O0", "-DPQ_UNITS=22")), (_PARQUET_SRC, ("-O1", "-DPQ_UNITS=40"))))
        early_roles.append("parquet_strings")
    if want_bmj:
        early_specs.extend(((_BMJ_SRC, ("-O1", "-DBMJ_UNITS=6")), (_BMJ_SRC, ("-O1", "-DBMJ_UNITS=24"))))
        early_roles.append("bpe_model_json")
    if early_specs:
        early = start_c_bundle_compile("dp_early_io_json", early_specs, need_libgcc=False)
        register_native_bundle(early_roles, early)

    late_specs: list[tuple[Path, tuple[str, ...]]] = []
    late_roles: list[str] = []
    need_libgcc = False
    if variant == "gemma" and env_flag(GEMMA_SPM_BPE, default=True):
        if find_native_bundle("gemma_spm_bpe") is None:
            late_specs.extend(_VARIANT_SPECS["gemma"])
            late_roles.append("gemma_spm_bpe")
            need_libgcc = True
    elif variant in _VARIANT_SPECS and env_flag(BYTE_LEVEL_BPE, default=True):
        role = f"byte_level_bpe:{variant}"
        if find_native_bundle(role) is None:
            late_specs.extend(_VARIANT_SPECS[variant])
            late_roles.append(role)
            need_libgcc = True
    if with_pack and is_vector_pack_sink_enabled() and find_native_bundle("vector_pack_sink") is None:
        late_specs.append((_VSINK_SRC, ("-O0",)))
        late_roles.append("vector_pack_sink")
    if late_specs:
        name = f"dp_late_{variant or 'pack'}"
        late = start_c_bundle_compile(name, late_specs, need_libgcc=need_libgcc)
        register_native_bundle(late_roles, late)


class _LocalConfig:
    """Lightweight read-only view over a local ``config.json`` dict matching :func:`text_config`."""

    def __init__(self, data: dict[str, Any]):
        self._data = data
        text_raw = data.get("text_config")
        self._text = _LocalConfig(text_raw) if isinstance(text_raw, dict) else None

    def get_text_config(self) -> "_LocalConfig":
        return self._text if self._text is not None else self

    def __getattr__(self, name: str) -> Any:
        if name in self._data:
            val = self._data[name]
            return _LocalConfig(val) if isinstance(val, dict) else val
        raise AttributeError(name)


def _has_auto_map(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    if "auto_map" in data:
        return True
    return any(_has_auto_map(v) for v in data.values() if isinstance(v, dict))


def is_local_config_known_packable(model_name_or_path: str) -> bool:
    """True when a local ``config.json`` is provably accepted by ``reject_unpackable_family``."""
    cfg_path = Path(model_name_or_path) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(raw, dict) or _has_auto_map(raw):
        return False
    cfg = _LocalConfig(raw)
    if not packing_isolation_is_measured(cfg) or compressed_layer_types(cfg):
        return False
    if has_dense_packing_leak(cfg) and getattr(cfg, "model_type", None) not in _FLASH_DECLARED_LEAKY_TYPES:
        return False
    return find_unmarked_sequence_mixer(cfg) is None
