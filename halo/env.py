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


def adamw_bf16_multi_tensor_enabled() -> bool:
    """Whether AdamWBF16 runs its opt-in zero-spill multi-tensor launch and deferred clipping path."""
    return env_flag("HALO_ADAMW_BF16_MULTI_TENSOR")


QWEN3_ASYNC_PRECOMPILE_ENV = "HALO_QWEN3_ASYNC_PRECOMPILE"


def qwen3_async_precompile_enabled() -> bool:
    """Whether Qwen3 SFT runs parallel background CUDA/Triton precompilation behind ``HALO_QWEN3_ASYNC_PRECOMPILE``."""
    return env_flag(QWEN3_ASYNC_PRECOMPILE_ENV)


TUNABLE_GEMM_CACHE_ENV = "HALO_TUNABLE_GEMM_CACHE"


def tunable_gemm_cache_enabled() -> bool:
    """Whether ``HALO_TUNABLE_GEMM`` uses persistent cached builds, header probes, async pool overlap, and saved plans."""
    return env_flag(TUNABLE_GEMM_CACHE_ENV)


TUNABLE_GEMM_FIXED_SHAPES_ONLY_ENV = "HALO_TUNABLE_GEMM_FIXED_SHAPES_ONLY"


def tunable_gemm_fixed_shapes_only_enabled() -> bool:
    """Whether ``HALO_TUNABLE_GEMM`` tunes only fixed-shape 2D GEMMs and keeps variable-row calls on native torch."""
    return env_flag(TUNABLE_GEMM_FIXED_SHAPES_ONLY_ENV)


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


TRAINER_HOST_FAST_ENV = "HALO_TRAINER_HOST_FAST"
TRAINER_HOST_FAST_FEATURES = frozenset({"static_params", "deferred_clip", "one_sync_logging", "pinned_async_h2d"})


def trainer_host_fast_features() -> frozenset[str]:
    """Active ``HALO_TRAINER_HOST_FAST`` feature set: ``1/true/yes/on/all`` enables all four levers, ``0/false/no/off``
    or unset disables all, and a comma-separated subset enables only the named levers for ablations."""
    raw = os.environ.get(TRAINER_HOST_FAST_ENV)
    if not _is_set(raw):
        return frozenset()
    flag = parse_flag(raw)
    if flag is True:
        return TRAINER_HOST_FAST_FEATURES
    if flag is False:
        return frozenset()
    tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if tokens == ["all"]:
        return TRAINER_HOST_FAST_FEATURES
    valid = frozenset(tok for tok in tokens if tok in TRAINER_HOST_FAST_FEATURES)
    unknown = [tok for tok in tokens if tok not in TRAINER_HOST_FAST_FEATURES]
    if unknown:
        warn_key = f"{TRAINER_HOST_FAST_ENV}:{','.join(sorted(set(unknown)))}"
        if warn_key not in _warned_flags:
            _warned_flags.add(warn_key)
            logger.warning(
                f"Ignoring unknown {TRAINER_HOST_FAST_ENV} feature(s) {unknown!r} "
                f"(expected 1/0/all or comma-separated subset of {sorted(TRAINER_HOST_FAST_FEATURES)})."
            )
    return valid


def trainer_host_fast_enabled(feature: str | None = None) -> bool:
    """Whether ``HALO_TRAINER_HOST_FAST`` is active (or a specific named feature within it)."""
    features = trainer_host_fast_features()
    if feature is None:
        return bool(features)
    if feature not in TRAINER_HOST_FAST_FEATURES:
        raise ValueError(
            f"Unknown {TRAINER_HOST_FAST_ENV} feature {feature!r}; "
            f"expected one of {sorted(TRAINER_HOST_FAST_FEATURES)}."
        )
    return feature in features


PARALLEL_PYCACHE_ENV = "HALO_PARALLEL_PYCACHE"
LAZY_IMPORTS_ENV = "HALO_LAZY_IMPORTS"


def parallel_pycache_enabled() -> bool:
    """Whether ``HALO_PARALLEL_PYCACHE`` compiles uncached Python imports in parallel worker processes at startup."""
    return env_flag(PARALLEL_PYCACHE_ENV, False)


def lazy_imports_enabled() -> bool:
    """Whether ``HALO_LAZY_IMPORTS`` enables demand-loaded imports and fast metadata discovery at startup."""
    return env_flag(LAZY_IMPORTS_ENV, False)
