"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call. The body is
stdlib-only, but importing it runs ``halo/__init__.py``."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TypeGuard, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    raw = os.environ.get(name)
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# The data preparation's fast paths, one switch per method, so each can be timed alone. Each is on unless its variable
# reads false (`0`, `false`, `no`, `off`); off, the path it replaced runs, as for an input the fast path's own gate
# refuses, and the rows come out the same: a switch changes the time, never the output.
PARQUET_IN_MEMORY = "HALO_PARQUET_IN_MEMORY"
PARQUET_C_DECODER = "HALO_PARQUET_C_DECODER"
GC_PAUSE = "HALO_GC_PAUSE"
GC_FREEZE = "HALO_GC_FREEZE"
LAZY_TOKENIZER = "HALO_LAZY_TOKENIZER"
ENCODER_EARLY_COMPILE = "HALO_ENCODER_EARLY_COMPILE"
ENCODER_PREBUILD = "HALO_ENCODER_PREBUILD"
BYTE_LEVEL_BPE = "HALO_BYTE_LEVEL_BPE"
GEMMA_SPM_BPE = "HALO_GEMMA_SPM_BPE"
GEMMA_PIECE_CACHE = "HALO_GEMMA_PIECE_CACHE"
GEMMA_PAIR_BARRIERS = "HALO_GEMMA_PAIR_BARRIERS"
BYTE_LEVEL_BPE_WORD_CACHE = "HALO_BYTE_LEVEL_BPE_WORD_CACHE"
BYTE_LEVEL_BPE_NFC_CHECK = "HALO_BYTE_LEVEL_BPE_NFC_CHECK"
NATIVE_COMPILE_UNITS = "HALO_NATIVE_COMPILE_UNITS"
BPE_MODEL_JSON = "HALO_BPE_MODEL_JSON"
TOKENIZER_SIGNER_PROCESS = "HALO_TOKENIZER_SIGNER_PROCESS"
TEXT_BATCH_MAP = "HALO_TEXT_BATCH_MAP"
TEXT_BAKE_ONE_CALL = "HALO_TEXT_BAKE_ONE_CALL"
BAKE_WRITE_SHARDS = "HALO_BAKE_WRITE_SHARDS"
EARLY_CACHE_KEY = "HALO_EARLY_CACHE_KEY"
UNKEYED_SCRATCH_TRANSFORMS = "HALO_UNKEYED_SCRATCH_TRANSFORMS"
SCRATCH_TRANSFORM_IN_MEMORY = "HALO_SCRATCH_TRANSFORM_IN_MEMORY"
ARTIFACT_HARDLINKS = "HALO_ARTIFACT_HARDLINKS"
PACK_POOL = "HALO_PACK_POOL"
PACK_POOL_LATE_FORK = "HALO_PACK_POOL_LATE_FORK"
PACK_POOL_EARLY_WORKERS = "HALO_PACK_POOL_EARLY_WORKERS"
PACK_POOL_HELD_ROWS = "HALO_PACK_POOL_HELD_ROWS"
PACK_POOL_STOP_EARLY = "HALO_PACK_POOL_STOP_EARLY"
PACK_POOL_GC_FREEZE = "HALO_PACK_POOL_GC_FREEZE"
FAST_PATH_SWITCHES = (
    PARQUET_IN_MEMORY,
    PARQUET_C_DECODER,
    GC_PAUSE,
    GC_FREEZE,
    LAZY_TOKENIZER,
    ENCODER_EARLY_COMPILE,
    ENCODER_PREBUILD,
    BYTE_LEVEL_BPE,
    GEMMA_SPM_BPE,
    GEMMA_PIECE_CACHE,
    GEMMA_PAIR_BARRIERS,
    BYTE_LEVEL_BPE_WORD_CACHE,
    BYTE_LEVEL_BPE_NFC_CHECK,
    NATIVE_COMPILE_UNITS,
    BPE_MODEL_JSON,
    TOKENIZER_SIGNER_PROCESS,
    TEXT_BATCH_MAP,
    TEXT_BAKE_ONE_CALL,
    BAKE_WRITE_SHARDS,
    EARLY_CACHE_KEY,
    UNKEYED_SCRATCH_TRANSFORMS,
    SCRATCH_TRANSFORM_IN_MEMORY,
    ARTIFACT_HARDLINKS,
    PACK_POOL,
    PACK_POOL_LATE_FORK,
    PACK_POOL_EARLY_WORKERS,
    PACK_POOL_HELD_ROWS,
    PACK_POOL_STOP_EARLY,
    PACK_POOL_GC_FREEZE,
)
_switched_off: set[str] = set()


def fast_path_on(switch: str) -> bool:
    """Whether the data-preparation fast path ``switch`` (one of :data:`FAST_PATH_SWITCHES`) runs: its variable unset or
    true. The first time a switch reads off, it is logged at INFO."""
    if switch not in FAST_PATH_SWITCHES:
        raise ValueError(f"{switch} is not a fast-path switch: {', '.join(FAST_PATH_SWITCHES)}")
    on = env_flag(switch, default=True)
    if not on and switch not in _switched_off:
        _switched_off.add(switch)
        logger.info(f"{switch} is off: its fast path gives way to the path it replaced.")
    return on


# Off unless set true, and not a fast-path switch: the C encoders' id buffers as huge-page mappings
# (``native_build.id_buffer``). On or off, the rows come out the same.
ENCODER_HUGE_PAGES = "HALO_ENCODER_HUGE_PAGES"
# Off unless set true, and not a fast-path switch: 5-unit parallel header-minimal ``parquet_strings_direct.c``,
# raw-text column pruning, L2-windowed direct Snappy streaming into Arrow buffers, and Arrow buffer pool for
# 2 MiB+ encoder id buffers (``native_build.id_buffer``). Off, the exact 1571861c path runs.
PARQUET_DIRECT_DECODE = "HALO_PARQUET_DIRECT_DECODE"
# Not a fast-path switch: the bake's tokenized rows encoded straight into the memory file the pack pool's workers map
# (``bake_pack_pool``); unset, where a fresh page of one fills fast on the host. On or off, the rows come out the same.
PACK_POOL_MEMORY_FILE = "HALO_PACK_POOL_MEMORY_FILE"


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()
