"""Persistent ``HALO_DATA_ROOT/cuda_ops`` cache, sub-second CUDA header probe, async build pool,
atomic tuned-plan store, and minimal pure-C++ 2D cuBLASLt engine behind ``HALO_TUNABLE_GEMM_CACHE``
(default off). Reusable across Qwen3, Inkling-2, GptOss, and Nemotron GEMM tuners."""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import sysconfig
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils import cpp_extension

from halo.env import HALO_DATA_ROOT, env_str
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_BUILD_SCHEMA = "tg_cache_v1"
_PLAN_CACHE_VERSION = 1
_MAX_WORKSPACE_BYTES = 32 * 1024 * 1024
_MID_WORKSPACE_BYTES = 8 * 1024 * 1024
_MIN_WORKSPACE_BYTES = 4 * 1024 * 1024
_SUMMARY_CHUNK_ELEMS = 8 * 1024 * 1024

_C_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_DEFINE_INT_RE = re.compile(r"^\s*#\s*define\s+(CUBLAS_VER_(?:MAJOR|MINOR|PATCH))\s+(\d+)", re.MULTILINE)


@dataclass(frozen=True)
class HeaderProbeResult:
    """Result of probing a CUDA header for required C/C++ symbols."""

    header_name: str
    header_path: str | None
    found_symbols: tuple[str, ...]
    missing_symbols: tuple[str, ...]
    header_version: str
    elapsed_s: float

    @property
    def ok(self) -> bool:
        return self.header_path is not None and not self.missing_symbols


@dataclass
class _PoolEntry:
    thread: threading.Thread
    result: Any = None
    error: BaseException | None = None
    build_s: float = 0.0
    warm_hit: bool = False


_header_probe_lock = threading.Lock()
_header_probe_cache: dict[
    tuple[str, tuple[str, ...], tuple[str, ...]], tuple[tuple[int, int] | None, HeaderProbeResult]
] = {}


def resolve_cuda_ops_root() -> Path:
    """Fixed persistent root ``<HALO_DATA_ROOT>/cuda_ops``, read dynamically so env overrides apply."""
    root = env_str("HALO_DATA_ROOT") or HALO_DATA_ROOT
    candidate = Path(root) / "cuda_ops"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe = candidate / f".write_probe.{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
        return candidate
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "halo_cuda_ops"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def resolve_cuda_toolchain_paths() -> tuple[list[str], list[str]]:
    """Locate CUDA include and library directories, prioritizing the active PyTorch wheel's cuBLAS library."""
    inc_dirs: list[str] = []
    lib_dirs: list[str] = []

    def _add_dir(dst: list[str], path: str | None) -> None:
        if path and os.path.isdir(path) and path not in dst:
            dst.append(path)

    # Prioritize pip-installed nvidia.cublas / nvidia.cuda_runtime libs so DT_NEEDED matches PyTorch's cuBLAS.
    for pkg_name in ("nvidia.cublas", "nvidia.cuda_runtime"):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is not None and spec.submodule_search_locations:
            for base in spec.submodule_search_locations:
                _add_dir(inc_dirs, os.path.join(base, "include"))
                _add_dir(lib_dirs, os.path.join(base, "lib"))

    _add_dir(lib_dirs, os.path.join(os.path.dirname(torch.__file__), "lib"))

    cuda_home = (
        os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or cpp_extension.CUDA_HOME or "/usr/local/cuda"
    )
    for inc in (os.path.join(cuda_home, "include"), "/usr/local/cuda/include"):
        _add_dir(inc_dirs, inc)
    for lib in (os.path.join(cuda_home, "lib64"), os.path.join(cuda_home, "lib"), "/usr/local/cuda/lib64"):
        _add_dir(lib_dirs, lib)

    return inc_dirs, lib_dirs


def _read_cublas_header_version(header_dir: str) -> str:
    parts: dict[str, str] = {}
    for fname in ("cublas_api.h", "cublasLt.h"):
        fpath = os.path.join(header_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            text = Path(fpath).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for match in _DEFINE_INT_RE.finditer(text):
            parts.setdefault(match.group(1), match.group(2))
        if len(parts) == 3:
            break
    if "CUBLAS_VER_MAJOR" in parts:
        return f"{parts['CUBLAS_VER_MAJOR']}_{parts.get('CUBLAS_VER_MINOR', '0')}_{parts.get('CUBLAS_VER_PATCH', '0')}"
    return "unknown"


def probe_cuda_header_symbols(
    header_name: str,
    symbols: Sequence[str],
    *,
    include_dirs: Sequence[str] | None = None,
) -> HeaderProbeResult:
    """Check in < 2 ms whether ``header_name`` declares every symbol in ``symbols`` (ignoring comments)."""
    t0 = time.perf_counter()
    dirs = tuple(include_dirs) if include_dirs is not None else tuple(resolve_cuda_toolchain_paths()[0])
    sym_tuple = tuple(symbols)

    header_path: str | None = None
    stat_sig: tuple[int, int] | None = None
    for d in dirs:
        cand = os.path.join(d, header_name)
        if os.path.isfile(cand):
            header_path = cand
            try:
                st = os.stat(cand)
                stat_sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                stat_sig = None
            break

    cache_key = (header_name, sym_tuple, dirs)
    with _header_probe_lock:
        cached = _header_probe_cache.get(cache_key)
        if cached is not None and cached[0] == stat_sig:
            prev = cached[1]
            return HeaderProbeResult(
                header_name=prev.header_name,
                header_path=prev.header_path,
                found_symbols=prev.found_symbols,
                missing_symbols=prev.missing_symbols,
                header_version=prev.header_version,
                elapsed_s=time.perf_counter() - t0,
            )

    if header_path is None:
        res = HeaderProbeResult(
            header_name=header_name,
            header_path=None,
            found_symbols=(),
            missing_symbols=sym_tuple,
            header_version="missing",
            elapsed_s=time.perf_counter() - t0,
        )
        with _header_probe_lock:
            _header_probe_cache[cache_key] = (stat_sig, res)
        return res

    try:
        raw_text = Path(header_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        res = HeaderProbeResult(
            header_name=header_name,
            header_path=None,
            found_symbols=(),
            missing_symbols=sym_tuple,
            header_version="unreadable",
            elapsed_s=time.perf_counter() - t0,
        )
        return res

    stripped = _C_COMMENT_RE.sub(" ", raw_text)
    found: list[str] = []
    missing: list[str] = []
    for sym in sym_tuple:
        if re.search(rf"\b{re.escape(sym)}\b", stripped):
            found.append(sym)
        else:
            missing.append(sym)

    hdr_ver = _read_cublas_header_version(os.path.dirname(header_path))
    res = HeaderProbeResult(
        header_name=header_name,
        header_path=header_path,
        found_symbols=tuple(found),
        missing_symbols=tuple(missing),
        header_version=hdr_ver,
        elapsed_s=time.perf_counter() - t0,
    )
    with _header_probe_lock:
        _header_probe_cache[cache_key] = (stat_sig, res)
    return res


def detect_cuda_cache_version(include_dirs: Sequence[str] | None = None) -> str:
    """Compact CUDA + cuBLAS header version token for cache-directory isolation."""
    torch_cu = (torch.version.cuda or "none").replace(".", "_")
    probe = probe_cuda_header_symbols("cublasLt.h", (), include_dirs=include_dirs)
    return f"cu{torch_cu}_lt{probe.header_version}"


def resolve_cuda_ops_dir(
    name: str,
    source_blob: str,
    *,
    arch_tag: str | None = None,
    extra_key: str = "",
    include_dirs: Sequence[str] | None = None,
) -> Path:
    """Content- and CUDA-version-keyed directory under ``HALO_DATA_ROOT/cuda_ops``."""
    py_tag = f"py{sysconfig.get_python_version().replace('.', '')}"
    cu_tag = detect_cuda_cache_version(include_dirs=include_dirs)
    arch = arch_tag or _resolve_arch_tag(None)
    digest = hashlib.sha256(f"{_BUILD_SCHEMA}\n{name}\n{extra_key}\n{source_blob}".encode()).hexdigest()[:12]
    return resolve_cuda_ops_root() / f"{name}_{digest}_{cu_tag}_{py_tag}_{arch}"


def _resolve_arch_tag(arch_tag: str | None) -> str:
    if arch_tag is not None:
        return arch_tag
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return f"sm{major}{minor}"
    return "cpu"


def _device_slug(dev: int) -> str:
    if not torch.cuda.is_available():
        return "cpu"
    props = torch.cuda.get_device_properties(dev)
    name_h = hashlib.sha256(props.name.encode("utf-8")).hexdigest()[:8]
    return f"sm{props.major}{props.minor}_{name_h}"


def _find_library_flag(lib_dirs: Sequence[str], stem: str) -> str:
    for d in lib_dirs:
        if os.path.exists(os.path.join(d, f"lib{stem}.so")):
            return f"-l{stem}"
    for d in lib_dirs:
        try:
            for entry in sorted(os.listdir(d)):
                if entry.startswith(f"lib{stem}.so."):
                    return os.path.join(d, entry)
        except OSError:
            continue
    return f"-l{stem}"


def _load_so(module_name: str, so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load extension module {module_name!r} from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TunablePlanStore:
    """Atomic, flock-guarded persistent plan store beside a cached extension in ``HALO_DATA_ROOT/cuda_ops``."""

    def __init__(self, cache_dir: Path) -> None:
        self._dir = Path(cache_dir)

    @property
    def cache_dir(self) -> Path:
        return self._dir

    def plan_path(self, stem: str, *, suffix: str = ".bin") -> Path:
        return self._dir / f"{stem}_v{_PLAN_CACHE_VERSION}{suffix}"

    def load_bytes(self, stem: str, *, suffix: str = ".bin") -> bytes:
        path = self.plan_path(stem, suffix=suffix)
        if not path.is_file():
            return b""
        try:
            return path.read_bytes()
        except OSError:
            return b""

    def save_bytes(
        self,
        stem: str,
        build_blob: Callable[[bytes], bytes],
        *,
        suffix: str = ".bin",
    ) -> bool:
        """Atomically read-merge-write binary plans under an exclusive advisory file lock."""
        path = self.plan_path(stem, suffix=suffix)
        lock_path = Path(f"{path}.lock")
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            with open(lock_path, "w", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    existing = path.read_bytes() if path.is_file() else b""
                    blob = build_blob(existing)
                    if not blob:
                        return False
                    tmp_path = self._dir / f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                    tmp_path.write_bytes(blob)
                    os.replace(tmp_path, path)
                    return True
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            return False

    def load_json(self, stem: str) -> dict[str, Any]:
        raw = self.load_bytes(stem, suffix=".json")
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, UnicodeDecodeError):
            return {}

    def save_json_merge(self, stem: str, entries: Mapping[str, Any]) -> bool:
        """Atomically merge ``entries`` into a JSON plan dictionary (usable by grouped/Mini/gpt-oss/Nemotron tuners)."""
        if not entries:
            return False

        def _merge(existing: bytes) -> bytes:
            merged: dict[str, Any] = {}
            if existing:
                with contextlib.suppress(ValueError, UnicodeDecodeError):
                    loaded = json.loads(existing.decode("utf-8"))
                    if isinstance(loaded, dict):
                        merged.update(loaded)
            merged.update(entries)
            return json.dumps(merged, sort_keys=True).encode("utf-8")

        return self.save_bytes(stem, _merge, suffix=".json")


class TunableBuildPool:
    """Shared daemon build pool overlapping tuner C++/CUDA builds with dataset and model loading."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._completed: dict[str, tuple[Any, float, bool]] = {}
        self._pending: dict[str, _PoolEntry] = {}

    def start_async(self, key: str, build_fn: Callable[[], tuple[Any, float, bool]]) -> bool:
        """Launch ``build_fn() -> (result, build_s, warm_hit)`` on a daemon thread if not already running/cached."""
        with self._lock:
            if key in self._completed or key in self._pending:
                return False

            def _worker(entry: _PoolEntry) -> None:
                try:
                    res, dt, warm = build_fn()
                    entry.result = res
                    entry.build_s = float(dt)
                    entry.warm_hit = bool(warm)
                except BaseException as exc:  # noqa: BLE001
                    entry.error = exc

            placeholder = threading.Thread(name=f"halo-tuner-{key}", daemon=True)
            entry = _PoolEntry(thread=placeholder)
            worker = threading.Thread(target=_worker, args=(entry,), name=f"halo-tuner-{key}", daemon=True)
            entry.thread = worker
            self._pending[key] = entry
            worker.start()
            return True

    def has_pending(self, key: str) -> bool:
        with self._lock:
            return key in self._pending

    def wait(self, key: str) -> tuple[Any | None, float, float, bool]:
        """Join an in-flight build for ``key`` and return ``(result, wait_s, build_s, warm_hit)``."""
        with self._lock:
            if key in self._completed:
                res, build_s, warm = self._completed[key]
                return res, 0.0, build_s, warm
            entry = self._pending.get(key)
        if entry is None:
            return None, 0.0, 0.0, False
        t0 = time.perf_counter()
        entry.thread.join()
        wait_s = time.perf_counter() - t0
        with self._lock:
            self._pending.pop(key, None)
            if entry.error is None and entry.result is not None:
                self._completed[key] = (entry.result, entry.build_s, entry.warm_hit)
        if entry.error is not None:
            raise entry.error
        return entry.result, wait_s, entry.build_s, entry.warm_hit

    def get_or_build(
        self, key: str, build_fn: Callable[[], tuple[Any, float, bool]]
    ) -> tuple[Any | None, float, float, bool]:
        """Return cached result, join an active background build, or build synchronously now."""
        with self._lock:
            if key in self._completed:
                res, build_s, warm = self._completed[key]
                return res, 0.0, build_s, warm
            is_pending = key in self._pending
        if is_pending:
            return self.wait(key)
        t0 = time.perf_counter()
        res, build_s, warm = build_fn()
        wait_s = time.perf_counter() - t0
        with self._lock:
            if res is not None:
                self._completed[key] = (res, build_s, warm)
        return res, wait_s, build_s, warm

    def reset(self) -> None:
        """Join all active daemon threads and clear cached entries (for tests)."""
        with self._lock:
            keys = list(self._pending)
        for key in keys:
            with contextlib.suppress(Exception):
                self.wait(key)
        with self._lock:
            self._pending.clear()
            self._completed.clear()


def build_or_load_cached_torch_extension(
    name: str,
    cpp_sources: Sequence[str],
    cuda_sources: Sequence[str] = (),
    *,
    extra_cflags: Sequence[str] = ("-O3",),
    extra_cuda_cflags: Sequence[str] = ("-O3",),
    extra_ldflags: Sequence[str] = ("-lcublasLt",),
    required_header_symbols: Mapping[str, Sequence[str]] | None = None,
    arch_tag: str | None = None,
    include_dirs: Sequence[str] | None = None,
) -> tuple[Any | None, Path, float, bool]:
    """Build or load a PyTorch C++/CUDA extension in a fixed ``HALO_DATA_ROOT/cuda_ops`` dir.

    Probes ``required_header_symbols`` in < 2 ms first so missing toolkit APIs (e.g.
    ``cublasLtGroupedMatrixLayoutInit`` on CUDA 13.0) fail immediately without invoking ``nvcc``/``g++``.
    Returns ``(module_or_none, cache_dir, elapsed_s, warm_hit)``.
    """
    t0 = time.perf_counter()
    source_blob = "\n---CPP---\n".join(cpp_sources) + "\n---CUDA---\n" + "\n---CUDA---\n".join(cuda_sources)
    arch = _resolve_arch_tag(arch_tag)
    cache_dir = resolve_cuda_ops_dir(name, source_blob, arch_tag=arch, include_dirs=include_dirs)

    if required_header_symbols:
        for hdr, syms in required_header_symbols.items():
            probe = probe_cuda_header_symbols(hdr, syms, include_dirs=include_dirs)
            if not probe.ok:
                logger.warning(
                    "Skipping %s build in %.3fs: header %s (%s) missing required symbol(s) %s.",
                    name,
                    time.perf_counter() - t0,
                    hdr,
                    probe.header_path or "not found",
                    ", ".join(probe.missing_symbols),
                )
                return None, cache_dir, time.perf_counter() - t0, False

    ext_name = f"_{cache_dir.name}"
    so_path = cache_dir / f"{ext_name}.so"
    if so_path.is_file():
        try:
            return _load_so(ext_name, so_path), cache_dir, time.perf_counter() - t0, True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cached extension %s failed to load (%s); rebuilding.", so_path, exc)

    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir / ".build.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if so_path.is_file():
                try:
                    return _load_so(ext_name, so_path), cache_dir, time.perf_counter() - t0, True
                except Exception:  # noqa: BLE001
                    pass

            prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
            prev_jobs = os.environ.get("MAX_JOBS")
            pinned_arch = False
            if arch.startswith("sm") and arch[2:].isdigit():
                digits = arch[2:]
                os.environ["TORCH_CUDA_ARCH_LIST"] = f"{digits[:-1]}.{digits[-1]}"
                pinned_arch = True
            if prev_jobs is None:
                os.environ["MAX_JOBS"] = str(max(1, min(4, available_cpu_count())))
            try:
                mod = cpp_extension.load_inline(
                    name=ext_name,
                    cpp_sources=list(cpp_sources),
                    cuda_sources=list(cuda_sources),
                    extra_cflags=list(extra_cflags),
                    extra_cuda_cflags=list(extra_cuda_cflags),
                    extra_ldflags=list(extra_ldflags),
                    with_cuda=bool(cuda_sources),
                    build_directory=str(cache_dir),
                    verbose=False,
                )
            finally:
                if prev_jobs is None:
                    os.environ.pop("MAX_JOBS", None)
                if pinned_arch:
                    if prev_arch is None:
                        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                    else:
                        os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    return mod, cache_dir, time.perf_counter() - t0, False


_FAST2D_CPP_SRC = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

constexpr size_t kMaxWorkspaceBytes = static_cast<size_t>(32) * 1024 * 1024;
constexpr float kMinGainRatio = 0.995f;

constexpr int kModeTorchDefault = 0;
constexpr int kModeCublasLtExact = 1;
constexpr int kModeCublasLtUnfusedBgrad = 2;
constexpr uint32_t kPlanCacheMagic = 0x48544750u; // 'HTGP'
constexpr uint32_t kPlanCacheVersion = 1u;

struct DeviceGuard {
    int prev = -1;
    bool switched = false;
    explicit DeviceGuard(int dev) {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) {
                switched = true;
            }
        }
    }
    ~DeviceGuard() {
        if (switched && prev >= 0) {
            cudaSetDevice(prev);
        }
    }
};

struct DeviceInfo {
    int32_t cc_major = 0;
    int32_t cc_minor = 0;
    uint64_t name_hash = 0;
};

int64_t bucket_dim(int64_t v) {
    static constexpr int64_t kBounds[] = {
        32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576
    };
    for (int64_t b : kBounds) {
        if (v <= b) return b;
    }
    return 32768;
}

int64_t bucket_coarse(int64_t v) {
    if (v <= 1024) return 1024;
    if (v <= 2048) return 2048;
    if (v <= 4096) return 4096;
    return bucket_dim(v);
}

int64_t apply_bucket(int64_t v, int bucket_mode) {
    if (bucket_mode == 2) return bucket_coarse(v);
    if (bucket_mode == 1) return bucket_dim(v);
    return v;
}

struct Gemm2DKey {
    int device;
    int dtype_id;
    int64_t m_key, k_key, n, lda, ldb, ldc;
    int op_a, op_b;
    int epilogue;
    int beta_nonzero;
    int bucket_mode;

    bool operator==(const Gemm2DKey& o) const {
        return device == o.device && dtype_id == o.dtype_id &&
               m_key == o.m_key && k_key == o.k_key && n == o.n &&
               lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
               op_a == o.op_a && op_b == o.op_b && epilogue == o.epilogue &&
               beta_nonzero == o.beta_nonzero && bucket_mode == o.bucket_mode;
    }
};

struct Gemm2DKeyHash {
    size_t operator()(const Gemm2DKey& x) const {
        size_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(x.device));
        mix(static_cast<uint64_t>(x.dtype_id));
        mix(static_cast<uint64_t>(x.m_key));
        mix(static_cast<uint64_t>(x.k_key));
        mix(static_cast<uint64_t>(x.n));
        mix(static_cast<uint64_t>(x.lda));
        mix(static_cast<uint64_t>(x.ldb));
        mix(static_cast<uint64_t>(x.ldc));
        mix(static_cast<uint64_t>(x.op_a));
        mix(static_cast<uint64_t>(x.op_b));
        mix(static_cast<uint64_t>(x.epilogue));
        mix(static_cast<uint64_t>(x.beta_nonzero));
        mix(static_cast<uint64_t>(x.bucket_mode));
        return h;
    }
};

struct Plan2D {
    int mode = kModeTorchDefault;
    cublasLtMatmulAlgo_t algo{};
    size_t workspace_size = 0;
    int64_t tuned_m = 0;
    int64_t tuned_k = 0;
    float base_ms = 0.0f;
    float best_ms = 0.0f;
    bool needs_check = false;
};

struct AlgoCand {
    cublasLtMatmulAlgo_t algo;
    size_t ws;
    int algo_id;
};

struct AlgoCapInfo {
    int algo_id = 0;
    cublasLtMatmulAlgo_t base{};
    std::vector<uint32_t> tiles;
    std::vector<uint32_t> stages;
    int32_t splitk_sup = 0;
    uint32_t swizzle_sup = 0;
    int32_t custom_max = 0;
};

struct PlanCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t cublas_lt_ver;
    int32_t cc_major;
    int32_t cc_minor;
    uint64_t device_name_hash;
    uint32_t record_size;
    uint32_t count;
};

struct SerializedPlan2D {
    int32_t dtype_id;
    int64_t m_key, k_key, n, lda, ldb, ldc;
    int32_t op_a, op_b, epilogue, beta_nonzero, bucket_mode;
    int32_t mode;
    uint64_t algo_data[8];
    uint64_t workspace_size;
    int64_t tuned_m;
    int64_t tuned_k;
    float base_ms;
    float best_ms;
};

static_assert(sizeof(cublasLtMatmulAlgo_t) == sizeof(uint64_t) * 8, "unexpected cublasLtMatmulAlgo_t size");

static std::mutex g_mutex;
static cublasLtHandle_t g_fast_handles[64] = {};
static std::unordered_map<int, cublasLtHandle_t> g_handles;
static std::unordered_map<int, DeviceInfo> g_dev_info;
static std::unordered_map<int, std::pair<cudaEvent_t, cudaEvent_t>> g_timing_events;
static std::unordered_map<uint64_t, std::vector<AlgoCapInfo>> g_algo_caps_cache;
static std::unordered_map<Gemm2DKey, Plan2D, Gemm2DKeyHash> g_plan2d_cache;
static bool g_plan2d_dirty = false;

DeviceInfo get_device_info(int dev) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_dev_info.find(dev);
        if (it != g_dev_info.end()) return it->second;
    }
    DeviceInfo info{};
    cudaDeviceGetAttribute(&info.cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&info.cc_minor, cudaDevAttrComputeCapabilityMinor, dev);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        uint64_t h = 1469598103934665603ULL;
        for (const char* p = prop.name; *p != '\0'; ++p) {
            h ^= static_cast<uint64_t>(static_cast<unsigned char>(*p));
            h *= 1099511628211ULL;
        }
        info.name_hash = h;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    auto [it, _] = g_dev_info.emplace(dev, info);
    return it->second;
}

cublasLtHandle_t get_lt_handle(int dev) {
    if (dev >= 0 && dev < 64 && g_fast_handles[dev] != nullptr) {
        return g_fast_handles[dev];
    }
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_handles.find(dev);
        if (it != g_handles.end()) return it->second;
    }
    DeviceGuard guard(dev);
    cublasLtHandle_t handle = nullptr;
    if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    auto [it, inserted] = g_handles.emplace(dev, handle);
    if (!inserted) {
        cublasLtDestroy(handle);
        handle = it->second;
    }
    if (dev >= 0 && dev < 64) {
        g_fast_handles[dev] = handle;
    }
    return handle;
}

std::pair<cudaEvent_t, cudaEvent_t> get_timing_events(int dev) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_timing_events.find(dev);
        if (it != g_timing_events.end()) return it->second;
    }
    DeviceGuard guard(dev);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::lock_guard<std::mutex> lock(g_mutex);
    auto [it, inserted] = g_timing_events.emplace(dev, std::make_pair(ev0, ev1));
    if (!inserted) {
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
    return it->second;
}

bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

cudaDataType_t lt_data_type(int dtype_id) {
    return (dtype_id == 0) ? CUDA_R_16BF : CUDA_R_32F;
}

cublasComputeType_t lt_compute_type(int dtype_id) {
    if (dtype_id == 0) return CUBLAS_COMPUTE_32F;
    if (dtype_id == 1) return CUBLAS_COMPUTE_32F_PEDANTIC;
    return CUBLAS_COMPUTE_32F_FAST_TF32;
}

const std::vector<AlgoCapInfo>& get_algo_cap_infos(cublasLtHandle_t handle, int dev, int dtype_id) {
    uint64_t key = (static_cast<uint64_t>(dev) << 8) | static_cast<uint64_t>(dtype_id & 0xff);
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_algo_caps_cache.find(key);
        if (it != g_algo_caps_cache.end()) return it->second;
    }
    cudaDataType_t dt = lt_data_type(dtype_id);
    cublasComputeType_t ctype = lt_compute_type(dtype_id);
    int algo_ids[64];
    int n_ids = 0;
    std::vector<AlgoCapInfo> infos;
    if (cublasLtMatmulAlgoGetIds(handle, ctype, CUDA_R_32F, dt, dt, dt, dt, 64, algo_ids, &n_ids) == CUBLAS_STATUS_SUCCESS) {
        infos.reserve(static_cast<size_t>(n_ids));
        for (int i = 0; i < n_ids; ++i) {
            AlgoCapInfo info;
            info.algo_id = algo_ids[i];
            if (cublasLtMatmulAlgoInit(handle, ctype, CUDA_R_32F, dt, dt, dt, dt, info.algo_id, &info.base) != CUBLAS_STATUS_SUCCESS) {
                continue;
            }
            uint32_t tiles[128];
            size_t sz = 0;
            if (cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_TILE_IDS, tiles, sizeof(tiles), &sz) == CUBLAS_STATUS_SUCCESS) {
                info.tiles.assign(tiles, tiles + sz / sizeof(uint32_t));
            }
            uint32_t stages[64];
            size_t ssz = 0;
            if (cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_STAGES_IDS, stages, sizeof(stages), &ssz) == CUBLAS_STATUS_SUCCESS) {
                info.stages.assign(stages, stages + ssz / sizeof(uint32_t));
            }
            size_t sksz = 0;
            cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &info.splitk_sup, sizeof(info.splitk_sup), &sksz);
            size_t swsz = 0;
            cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &info.swizzle_sup, sizeof(info.swizzle_sup), &swsz);
            size_t csz = 0;
            cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, &info.custom_max, sizeof(info.custom_max), &csz);
            infos.push_back(std::move(info));
        }
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    auto [it, _] = g_algo_caps_cache.emplace(key, std::move(infos));
    return it->second;
}

void init_2d_descs(
    int dtype_id,
    int64_t m, int64_t k, int64_t n, int64_t lda, int64_t ldb, int64_t ldc,
    int op_a, int op_b, int epilogue,
    const void* bias_ptr,
    cublasLtMatmulDescOpaque_t& desc_buf,
    cublasLtMatrixLayoutOpaque_t& la_buf,
    cublasLtMatrixLayoutOpaque_t& lb_buf,
    cublasLtMatrixLayoutOpaque_t& lc_buf
) {
    cudaDataType_t dt = lt_data_type(dtype_id);
    cublasComputeType_t ctype = lt_compute_type(dtype_id);
    cublasLtMatmulDesc_t desc = &desc_buf;
    cublasLtMatmulDescInit(desc, ctype, CUDA_R_32F);
    cublasOperation_t ta = op_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = op_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));

    if (epilogue == 1 || epilogue == 2 || epilogue == 3) {
        cublasLtEpilogue_t epi =
            (epilogue == 1) ? CUBLASLT_EPILOGUE_BIAS :
            (epilogue == 2) ? CUBLASLT_EPILOGUE_BGRADB :
                              CUBLASLT_EPILOGUE_BGRADA;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &dt, sizeof(dt));
    }

    uint64_t a_rows = static_cast<uint64_t>(op_a ? k : n);
    uint64_t a_cols = static_cast<uint64_t>(op_a ? n : k);
    uint64_t b_rows = static_cast<uint64_t>(op_b ? m : k);
    uint64_t b_cols = static_cast<uint64_t>(op_b ? k : m);
    int64_t eff_lda = (lda > 0) ? lda : static_cast<int64_t>(a_rows);
    int64_t eff_ldb = (ldb > 0) ? ldb : static_cast<int64_t>(b_rows);
    cublasLtMatrixLayoutInit(&la_buf, dt, a_rows, a_cols, eff_lda);
    cublasLtMatrixLayoutInit(&lb_buf, dt, b_rows, b_cols, eff_ldb);
    cublasLtMatrixLayoutInit(&lc_buf, dt, static_cast<uint64_t>(n), static_cast<uint64_t>(m), ldc);
}

bool call_py_void(PyObject* cb) {
    if (cb == nullptr || cb == Py_None) return true;
    PyObject* r = PyObject_CallNoArgs(cb);
    if (r == nullptr) {
        PyErr_Clear();
        return false;
    }
    Py_DECREF(r);
    return true;
}

bool call_summary_cb(PyObject* cb, double& sum_v, double& norm_v) {
    PyObject* r = PyObject_CallNoArgs(cb);
    if (r == nullptr) {
        PyErr_Clear();
        return false;
    }
    bool ok = PyArg_ParseTuple(r, "dd", &sum_v, &norm_v) != 0;
    if (!ok) PyErr_Clear();
    Py_DECREF(r);
    return ok;
}

bool parity_ok(double cand_sum, double cand_norm, double ref_sum, double ref_norm, int64_t numel, int dtype_id) {
    if (!std::isfinite(cand_sum) || !std::isfinite(cand_norm)) return false;
    double tol = (dtype_id == 1) ? 1e-3 : 2e-2;
    double scale_norm = std::max(1e-6, std::abs(ref_norm));
    if (std::abs(cand_norm - ref_norm) > tol * scale_norm) return false;
    double scale_sum = std::max(1e-3, std::sqrt(std::max(0.0, ref_norm) * static_cast<double>(numel)));
    if (std::abs(cand_sum - ref_sum) > tol * scale_sum) return false;
    return true;
}

float time_cb_ms(int dev, PyObject* cb, cudaStream_t stream, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        if (!call_py_void(cb)) return -1.0f;
    }
    auto [ev0, ev1] = get_timing_events(dev);
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
        if (!call_py_void(cb)) return -1.0f;
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    return ms / iters;
}

float time_lt_2d_ms(
    int dev,
    cublasLtHandle_t handle,
    cublasLtMatmulDesc_t desc,
    const void* a_ptr, cublasLtMatrixLayout_t la,
    const void* b_ptr, cublasLtMatrixLayout_t lb,
    const void* c_in_ptr, cublasLtMatrixLayout_t lc,
    void* d_out_ptr,
    float alpha,
    float beta,
    const cublasLtMatmulAlgo_t& algo,
    void* ws_ptr,
    size_t ws_size,
    cudaStream_t stream,
    int warmup,
    int iters,
    PyObject* extra_sum_cb
) {
    for (int i = 0; i < warmup; ++i) {
        auto st = cublasLtMatmul(handle, desc, &alpha, a_ptr, la, b_ptr, lb, &beta,
                                 c_in_ptr, lc, d_out_ptr, lc, &algo, ws_ptr, ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return -1.0f;
        if (extra_sum_cb != nullptr && extra_sum_cb != Py_None) {
            if (!call_py_void(extra_sum_cb)) return -1.0f;
        }
    }
    auto [ev0, ev1] = get_timing_events(dev);
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
        auto st = cublasLtMatmul(handle, desc, &alpha, a_ptr, la, b_ptr, lb, &beta,
                                 c_in_ptr, lc, d_out_ptr, lc, &algo, ws_ptr, ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return -1.0f;
        if (extra_sum_cb != nullptr && extra_sum_cb != Py_None) {
            if (!call_py_void(extra_sum_cb)) return -1.0f;
        }
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    return ms / iters;
}

bool algo_eq(const cublasLtMatmulAlgo_t& a, const cublasLtMatmulAlgo_t& b) {
    return std::memcmp(a.data, b.data, sizeof(a.data)) == 0;
}

std::pair<bool, AlgoCand> search_best_lt_algo(
    int dev,
    cublasLtHandle_t handle,
    int cc_major,
    int dtype_id,
    int64_t k,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t la,
    cublasLtMatrixLayout_t lb,
    cublasLtMatrixLayout_t lc,
    cublasLtMatmulPreference_t pref,
    const void* a_ptr,
    const void* b_ptr,
    const void* c_in_ptr,
    void* d_out_ptr,
    float alpha,
    float beta,
    void* ws_ptr,
    size_t max_ws,
    cudaStream_t stream,
    float rough_ms,
    PyObject* extra_sum_cb,
    float& out_best_ms
) {
    int coarse_w = 1, coarse_it = 2, fine_w = 2, fine_it = 5;
    size_t max_pass1 = 96;
    double budget_ms = 90.0;
    if (rough_ms >= 2.0f) {
        coarse_w = 0; coarse_it = 1; fine_w = 1; fine_it = 3;
        max_pass1 = 64; budget_ms = 350.0;
    } else if (rough_ms >= 0.35f) {
        coarse_w = 1; coarse_it = 1; fine_w = 2; fine_it = 6;
        max_pass1 = 110; budget_ms = 180.0;
    }

    auto t_start = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    };

    std::vector<AlgoCand> candidates;
    auto add_cand = [&](const cublasLtMatmulAlgo_t& algo, size_t ws, int aid) -> bool {
        if (ws > max_ws) return false;
        for (const auto& c : candidates) {
            if (algo_eq(c.algo, algo)) return false;
        }
        candidates.push_back(AlgoCand{algo, ws, aid});
        return true;
    };

    constexpr int kMaxHeur = 32;
    cublasLtMatmulHeuristicResult_t hres[kMaxHeur];
    int n_heur = 0;
    if (cublasLtMatmulAlgoGetHeuristic(handle, desc, la, lb, lc, lc, pref, kMaxHeur, hres, &n_heur) == CUBLAS_STATUS_SUCCESS) {
        for (int i = 0; i < n_heur; ++i) {
            if (hres[i].state == CUBLAS_STATUS_SUCCESS) {
                int32_t aid = 0;
                size_t sw = 0;
                cublasLtMatmulAlgoConfigGetAttribute(&hres[i].algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &sw);
                add_cand(hres[i].algo, hres[i].workspaceSize, aid);
            }
        }
    }

    const std::vector<AlgoCapInfo>& infos = get_algo_cap_infos(handle, dev, dtype_id);
    if (!infos.empty()) {
        size_t max_tiles = 0;
        for (const auto& info : infos) max_tiles = std::max(max_tiles, info.tiles.size());

        for (size_t ti = 0; ti < max_tiles && candidates.size() < max_pass1; ++ti) {
            for (const auto& info : infos) {
                if (candidates.size() >= max_pass1) break;
                if (ti >= info.tiles.size()) continue;
                cublasLtMatmulAlgo_t a = info.base;
                uint32_t tile = info.tiles[ti];
                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, desc, la, lb, lc, lc, &a, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS) {
                    add_cand(a, chk.workspaceSize, info.algo_id);
                }
            }
        }
        for (int si = 0; si < 3 && candidates.size() < max_pass1; ++si) {
            for (const auto& info : infos) {
                if (candidates.size() >= max_pass1) break;
                if (static_cast<size_t>(si) >= info.stages.size()) continue;
                uint32_t stg = info.stages[si];
                size_t tcap = std::min<size_t>(info.tiles.size(), 6);
                for (size_t ti = 0; ti < tcap && candidates.size() < max_pass1; ++ti) {
                    cublasLtMatmulAlgo_t as = info.base;
                    uint32_t tile = info.tiles[ti];
                    cublasLtMatmulAlgoConfigSetAttribute(&as, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
                    cublasLtMatmulAlgoConfigSetAttribute(&as, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stg, sizeof(stg));
                    cublasLtMatmulHeuristicResult_t chks{};
                    if (cublasLtMatmulAlgoCheck(handle, desc, la, lb, lc, lc, &as, &chks) == CUBLAS_STATUS_SUCCESS &&
                        chks.state == CUBLAS_STATUS_SUCCESS) {
                        add_cand(as, chks.workspaceSize, info.algo_id);
                    }
                }
            }
        }
    }

    if (candidates.empty()) return {false, AlgoCand{}};

    std::vector<std::pair<float, size_t>> pass1;
    pass1.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (i >= 16 && elapsed_ms() > budget_ms * 0.60) break;
        float ms = time_lt_2d_ms(
            dev, handle, desc, a_ptr, la, b_ptr, lb, c_in_ptr, lc, d_out_ptr, alpha, beta,
            candidates[i].algo, ws_ptr, candidates[i].ws, stream,
            coarse_w, coarse_it, extra_sum_cb
        );
        if (ms > 0.0f && std::isfinite(ms)) {
            pass1.push_back({ms, i});
        }
    }
    if (pass1.empty()) return {false, AlgoCand{}};
    std::sort(pass1.begin(), pass1.end());

    std::vector<AlgoCand> refined;
    auto add_ref = [&](const cublasLtMatmulAlgo_t& algo, size_t ws, int aid) {
        if (ws > max_ws) return;
        for (const auto& c : refined) {
            if (algo_eq(c.algo, algo)) return;
        }
        refined.push_back(AlgoCand{algo, ws, aid});
    };

    size_t top_n = std::min<size_t>(6, pass1.size());
    for (size_t rank_i = 0; rank_i < top_n; ++rank_i) {
        const auto& base_c = candidates[pass1[rank_i].second];
        add_ref(base_c.algo, base_c.ws, base_c.algo_id);

        const AlgoCapInfo* cap_ptr = nullptr;
        for (const auto& info : infos) {
            if (info.algo_id == base_c.algo_id) {
                cap_ptr = &info;
                break;
            }
        }
        if (cap_ptr == nullptr) continue;

        if (rank_i < 4) {
            size_t stg_cap = std::min<size_t>(cap_ptr->stages.size(), 8);
            for (size_t si = 0; si < stg_cap; ++si) {
                cublasLtMatmulAlgo_t a = base_c.algo;
                uint32_t stg = cap_ptr->stages[si];
                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stg, sizeof(stg));
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, desc, la, lb, lc, lc, &a, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS) {
                    add_ref(a, chk.workspaceSize, base_c.algo_id);
                }
            }
        }
        if (cap_ptr->splitk_sup && rank_i < 3) {
            for (int32_t sk : {2, 4, 8, 16}) {
                if (sk == 16 && k < 1024) continue;
                cublasLtMatmulAlgo_t a = base_c.algo;
                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
                uint32_t rscheme = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rscheme, sizeof(rscheme));
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, desc, la, lb, lc, lc, &a, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS) {
                    add_ref(a, chk.workspaceSize, base_c.algo_id);
                }
            }
        }
        if (cap_ptr->swizzle_sup && rank_i < 2) {
            for (uint32_t sw : {1u, 2u, 4u}) {
                cublasLtMatmulAlgo_t a = base_c.algo;
                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw));
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, desc, la, lb, lc, lc, &a, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS) {
                    add_ref(a, chk.workspaceSize, base_c.algo_id);
                }
            }
        }
        if (cap_ptr->custom_max > 0 && rank_i < 2) {
            int32_t cmax = std::min<int32_t>(cap_ptr->custom_max, 3);
            for (int32_t co = 1; co <= cmax; ++co) {
                cublasLtMatmulAlgo_t a = base_c.algo;
                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &co, sizeof(co));
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, desc, la, lb, lc, lc, &a, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS) {
                    add_ref(a, chk.workspaceSize, base_c.algo_id);
                }
            }
        }
        if (cc_major >= 9 && rank_i < 3) {
            for (uint32_t cl : {
                CUBLASLT_CLUSTER_SHAPE_1x1x1,
                CUBLASLT_CLUSTER_SHAPE_2x1x1,
                CUBLASLT_CLUSTER_SHAPE_1x2x1,
                CUBLASLT_CLUSTER_SHAPE_2x2x1,
                CUBLASLT_CLUSTER_SHAPE_4x1x1,
                CUBLASLT_CLUSTER_SHAPE_1x4x1
            }) {
                cublasLtMatmulAlgo_t a = base_c.algo;
                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, desc, la, lb, lc, lc, &a, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS) {
                    add_ref(a, chk.workspaceSize, base_c.algo_id);
                }
            }
        }
    }

    float best_ms = 1e30f;
    size_t best_idx = 0;
    bool found = false;
    for (size_t i = 0; i < refined.size(); ++i) {
        if (i >= top_n && elapsed_ms() > budget_ms) break;
        float ms = time_lt_2d_ms(
            dev, handle, desc, a_ptr, la, b_ptr, lb, c_in_ptr, lc, d_out_ptr, alpha, beta,
            refined[i].algo, ws_ptr, refined[i].ws, stream,
            fine_w, fine_it, extra_sum_cb
        );
        if (ms > 0.0f && std::isfinite(ms) && ms < best_ms) {
            best_ms = ms;
            best_idx = i;
            found = true;
        }
    }
    if (!found) return {false, AlgoCand{}};
    out_best_ms = best_ms;
    return {true, refined[best_idx]};
}

// Returns:
//   1 = executed via cuBLASLt (exact)
//   2 = executed via cuBLASLt (unfused bgrad), caller should run bgrad sum
//   0 = cached as torch default (or stream capturing on unseen/invalid shape), caller runs torch
//  -1 = cache miss (caller calls tune_2d)
// > 2 = needs workspace of size rc bytes (caller allocates and retries)
PyObject* py_dispatch_2d(PyObject*, PyObject* args) {
    int dev, dtype_id, op_a, op_b, epilogue, bucket_mode;
    long long m, k, n, lda, ldb, ldc;
    double alpha_d, beta_d;
    unsigned long long a_u, b_u, c_u, d_u, bias_u, ws_u, ws_cap_u, stream_u;
    if (!PyArg_ParseTuple(
            args, "iiLLLLLLiiiddiKKKKKKKK",
            &dev, &dtype_id, &m, &k, &n, &lda, &ldb, &ldc,
            &op_a, &op_b, &epilogue, &alpha_d, &beta_d, &bucket_mode,
            &a_u, &b_u, &c_u, &d_u, &bias_u, &ws_u, &ws_cap_u, &stream_u)) {
        return nullptr;
    }
    float alpha = static_cast<float>(alpha_d);
    float beta = static_cast<float>(beta_d);
    if (beta != 0.0f && epilogue != 0) {
        return PyLong_FromLongLong(0);
    }

    int64_t eff_lda = (lda > 0) ? lda : (op_a ? k : n);
    int64_t eff_ldb = (ldb > 0) ? ldb : (op_b ? m : k);
    int64_t m_key = (bucket_mode > 0 && op_b == 0) ? apply_bucket(m, bucket_mode) : m;
    int64_t k_key = (bucket_mode > 0 && op_b == 1) ? apply_bucket(k, bucket_mode) : k;
    Gemm2DKey key{
        dev, dtype_id, m_key, k_key, n, eff_lda, eff_ldb, ldc,
        op_a, op_b, epilogue, (beta != 0.0f) ? 1 : 0, bucket_mode
    };

    Plan2D plan;
    bool hit = false;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_plan2d_cache.find(key);
        if (it != g_plan2d_cache.end()) {
            plan = it->second;
            hit = true;
        }
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_u));
    if (!hit) {
        if (stream_is_capturing(stream)) {
            return PyLong_FromLongLong(0);
        }
        return PyLong_FromLongLong(-1);
    }
    if (plan.mode == kModeTorchDefault) {
        return PyLong_FromLongLong(0);
    }

    DeviceGuard guard(dev);
    cublasLtHandle_t handle = get_lt_handle(dev);
    if (handle == nullptr) {
        return PyLong_FromLongLong(0);
    }

    int run_epi = (plan.mode == kModeCublasLtExact) ? epilogue : 0;
    const void* run_bptr = (plan.mode == kModeCublasLtExact) ? reinterpret_cast<const void*>(static_cast<uintptr_t>(bias_u)) : nullptr;
    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, lc_buf;
    init_2d_descs(
        dtype_id, m, k, n, eff_lda, eff_ldb, ldc, op_a, op_b, run_epi, run_bptr, desc_buf, la_buf, lb_buf, lc_buf
    );

    size_t ws_size = plan.workspace_size;
    if (plan.needs_check || (bucket_mode > 0 && (m != plan.tuned_m || k != plan.tuned_k))) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(handle, &desc_buf, &la_buf, &lb_buf, &lc_buf, &lc_buf, &plan.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= kMaxWorkspaceBytes) {
            ws_size = chk.workspaceSize;
            if (plan.needs_check && m == plan.tuned_m && k == plan.tuned_k) {
                std::lock_guard<std::mutex> lock(g_mutex);
                auto it = g_plan2d_cache.find(key);
                if (it != g_plan2d_cache.end()) {
                    it->second.needs_check = false;
                    it->second.workspace_size = chk.workspaceSize;
                }
            }
        } else {
            if (plan.needs_check && m == plan.tuned_m && k == plan.tuned_k && !stream_is_capturing(stream)) {
                std::lock_guard<std::mutex> lock(g_mutex);
                g_plan2d_cache.erase(key);
                return PyLong_FromLongLong(-1);
            }
            return PyLong_FromLongLong(0);
        }
    }
    if (ws_size > static_cast<size_t>(ws_cap_u)) {
        return PyLong_FromLongLong(std::max<long long>(256, static_cast<long long>(ws_size)));
    }

    const void* a_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(a_u));
    const void* b_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(b_u));
    const void* c_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(c_u));
    void* d_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(d_u));
    void* ws_ptr = (ws_size > 0) ? reinterpret_cast<void*>(static_cast<uintptr_t>(ws_u)) : nullptr;
    auto st = cublasLtMatmul(handle, &desc_buf, &alpha, a_ptr, &la_buf, b_ptr, &lb_buf,
                             &beta, c_ptr, &lc_buf, d_ptr, &lc_buf,
                             &plan.algo, ws_ptr, ws_size, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return PyLong_FromLongLong(0);
    }
    return PyLong_FromLongLong(plan.mode == kModeCublasLtUnfusedBgrad ? 2 : 1);
}

PyObject* py_tune_2d(PyObject*, PyObject* args) {
    int dev, dtype_id, op_a, op_b, epilogue, bucket_mode;
    long long m, k, n, lda, ldb, ldc, out_numel, bgrad_numel;
    double alpha_d, beta_d;
    unsigned long long a_u, b_u, c_u, d_u, bias_u, ws_u, ws_cap_u, stream_u;
    PyObject* run_torch_cb = nullptr;
    PyObject* out_summary_cb = nullptr;
    PyObject* bgrad_summary_cb = nullptr;
    PyObject* extra_sum_cb = nullptr;
    if (!PyArg_ParseTuple(
            args, "iiLLLLLLLLiiiddiKKKKKKKKOOOO",
            &dev, &dtype_id, &m, &k, &n, &lda, &ldb, &ldc, &out_numel, &bgrad_numel,
            &op_a, &op_b, &epilogue, &alpha_d, &beta_d, &bucket_mode,
            &a_u, &b_u, &c_u, &d_u, &bias_u, &ws_u, &ws_cap_u, &stream_u,
            &run_torch_cb, &out_summary_cb, &bgrad_summary_cb, &extra_sum_cb)) {
        return nullptr;
    }

    float alpha = static_cast<float>(alpha_d);
    float beta = static_cast<float>(beta_d);
    int64_t eff_lda = (lda > 0) ? lda : (op_a ? k : n);
    int64_t eff_ldb = (ldb > 0) ? ldb : (op_b ? m : k);
    int64_t m_key = (bucket_mode > 0 && op_b == 0) ? apply_bucket(m, bucket_mode) : m;
    int64_t k_key = (bucket_mode > 0 && op_b == 1) ? apply_bucket(k, bucket_mode) : k;
    Gemm2DKey key{
        dev, dtype_id, m_key, k_key, n, eff_lda, eff_ldb, ldc,
        op_a, op_b, epilogue, (beta != 0.0f) ? 1 : 0, bucket_mode
    };

    DeviceGuard guard(dev);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_u));
    cublasLtHandle_t handle = get_lt_handle(dev);

    Plan2D plan;
    plan.mode = kModeTorchDefault;
    plan.tuned_m = m;
    plan.tuned_k = k;

    if (handle == nullptr) {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_plan2d_cache[key] = plan;
        g_plan2d_dirty = true;
        return PyLong_FromLongLong(0);
    }

    float rough_ms = time_cb_ms(dev, run_torch_cb, stream, 1, 2);
    if (rough_ms <= 0.0f || !std::isfinite(rough_ms)) {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_plan2d_cache[key] = plan;
        g_plan2d_dirty = true;
        return PyLong_FromLongLong(0);
    }
    int fine_w = (rough_ms >= 2.0f) ? 1 : 2;
    int fine_it = (rough_ms >= 2.0f) ? 3 : 5;
    float base_ms = time_cb_ms(dev, run_torch_cb, stream, fine_w, fine_it);
    plan.base_ms = base_ms;
    plan.best_ms = base_ms;

    double ref_sum = 0.0, ref_norm = 0.0;
    double ref_bg_sum = 0.0, ref_bg_norm = 0.0;
    if (!call_summary_cb(out_summary_cb, ref_sum, ref_norm)) {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_plan2d_cache[key] = plan;
        g_plan2d_dirty = true;
        return PyLong_FromLongLong(0);
    }
    if ((epilogue == 2 || epilogue == 3) && bgrad_summary_cb != Py_None) {
        if (!call_summary_cb(bgrad_summary_cb, ref_bg_sum, ref_bg_norm)) {
            std::lock_guard<std::mutex> lock(g_mutex);
            g_plan2d_cache[key] = plan;
            g_plan2d_dirty = true;
            return PyLong_FromLongLong(0);
        }
    }

    size_t max_ws = static_cast<size_t>(ws_cap_u);
    void* ws_ptr = (max_ws > 0) ? reinterpret_cast<void*>(static_cast<uintptr_t>(ws_u)) : nullptr;
    const void* a_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(a_u));
    const void* b_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(b_u));
    const void* c_in_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(c_u));
    void* d_out_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(d_u));
    const void* bias_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(bias_u));

    int cc_major = get_device_info(dev).cc_major;
    cublasLtMatmulPreferenceOpaque_t pref_buf;
    cublasLtMatmulPreferenceInit(&pref_buf);
    cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, lc_buf;
    init_2d_descs(
        dtype_id, m, k, n, eff_lda, eff_ldb, ldc, op_a, op_b, epilogue, bias_ptr, desc_buf, la_buf, lb_buf, lc_buf
    );

    float exact_ms = 1e30f;
    auto [exact_ok, exact_cand] = search_best_lt_algo(
        dev, handle, cc_major, dtype_id, k,
        &desc_buf, &la_buf, &lb_buf, &lc_buf, &pref_buf,
        a_ptr, b_ptr, c_in_ptr, d_out_ptr, alpha, beta,
        ws_ptr, max_ws, stream, rough_ms, nullptr, exact_ms
    );

    if (exact_ok && exact_ms < base_ms * 1.01f) {
        float b1 = time_cb_ms(dev, run_torch_cb, stream, 1, fine_it);
        float c1 = time_lt_2d_ms(
            dev, handle, &desc_buf, a_ptr, &la_buf, b_ptr, &lb_buf, c_in_ptr, &lc_buf, d_out_ptr,
            alpha, beta, exact_cand.algo, ws_ptr, exact_cand.ws, stream, 1, fine_it, nullptr
        );
        float b2 = time_cb_ms(dev, run_torch_cb, stream, 0, fine_it);
        float c2 = time_lt_2d_ms(
            dev, handle, &desc_buf, a_ptr, &la_buf, b_ptr, &lb_buf, c_in_ptr, &lc_buf, d_out_ptr,
            alpha, beta, exact_cand.algo, ws_ptr, exact_cand.ws, stream, 0, fine_it, nullptr
        );
        float ab_base = 0.5f * (b1 + b2);
        float ab_cand = 0.5f * (c1 + c2);
        if (c1 > 0.0f && c2 > 0.0f && ab_cand < ab_base * kMinGainRatio) {
            auto st = cublasLtMatmul(handle, &desc_buf, &alpha, a_ptr, &la_buf, b_ptr, &lb_buf,
                                     &beta, c_in_ptr, &lc_buf, d_out_ptr, &lc_buf,
                                     &exact_cand.algo, ws_ptr, exact_cand.ws, stream);
            if (st == CUBLAS_STATUS_SUCCESS) {
                double cs = 0.0, cn = 0.0;
                bool ok = call_summary_cb(out_summary_cb, cs, cn) &&
                          parity_ok(cs, cn, ref_sum, ref_norm, out_numel, dtype_id);
                if (ok && (epilogue == 2 || epilogue == 3) && bgrad_summary_cb != Py_None) {
                    double bgs = 0.0, bgn = 0.0;
                    ok = call_summary_cb(bgrad_summary_cb, bgs, bgn) &&
                         parity_ok(bgs, bgn, ref_bg_sum, ref_bg_norm, bgrad_numel, dtype_id);
                }
                if (ok) {
                    plan.mode = kModeCublasLtExact;
                    plan.algo = exact_cand.algo;
                    plan.workspace_size = exact_cand.ws;
                    plan.base_ms = ab_base;
                    plan.best_ms = ab_cand;
                }
            }
        }
    }

    if ((epilogue == 2 || epilogue == 3) && (plan.mode != kModeCublasLtExact || plan.best_ms > plan.base_ms * 0.96f)) {
        cublasLtMatmulDescOpaque_t d2_buf;
        cublasLtMatrixLayoutOpaque_t la2_buf, lb2_buf, lc2_buf;
        init_2d_descs(
            dtype_id, m, k, n, eff_lda, eff_ldb, ldc, op_a, op_b, 0, nullptr, d2_buf, la2_buf, lb2_buf, lc2_buf
        );
        float unfused_ms = 1e30f;
        auto [uf_ok, uf_cand] = search_best_lt_algo(
            dev, handle, cc_major, dtype_id, k,
            &d2_buf, &la2_buf, &lb2_buf, &lc2_buf, &pref_buf,
            a_ptr, b_ptr, c_in_ptr, d_out_ptr, alpha, beta,
            ws_ptr, max_ws, stream, rough_ms, extra_sum_cb, unfused_ms
        );
        float thresh = (plan.mode == kModeCublasLtExact) ? plan.best_ms : (plan.base_ms * kMinGainRatio);
        if (uf_ok && unfused_ms < thresh) {
            auto st = cublasLtMatmul(handle, &d2_buf, &alpha, a_ptr, &la2_buf, b_ptr, &lb2_buf,
                                     &beta, c_in_ptr, &lc2_buf, d_out_ptr, &lc2_buf,
                                     &uf_cand.algo, ws_ptr, uf_cand.ws, stream);
            if (st == CUBLAS_STATUS_SUCCESS && call_py_void(extra_sum_cb)) {
                double cs = 0.0, cn = 0.0;
                if (call_summary_cb(out_summary_cb, cs, cn) &&
                    parity_ok(cs, cn, ref_sum, ref_norm, out_numel, dtype_id)) {
                    plan.mode = kModeCublasLtUnfusedBgrad;
                    plan.algo = uf_cand.algo;
                    plan.workspace_size = uf_cand.ws;
                    plan.best_ms = unfused_ms;
                }
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_plan2d_cache[key] = plan;
        g_plan2d_dirty = true;
    }
    return PyLong_FromLongLong(static_cast<long long>(plan.workspace_size));
}

PyObject* py_export_2d_plans(PyObject*, PyObject* args) {
    int dev = 0;
    if (!PyArg_ParseTuple(args, "i", &dev)) return nullptr;
    DeviceInfo info = get_device_info(dev);
    std::vector<SerializedPlan2D> recs;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        for (const auto& kv : g_plan2d_cache) {
            if (kv.first.device != dev) continue;
            SerializedPlan2D r{};
            r.dtype_id = kv.first.dtype_id;
            r.m_key = kv.first.m_key;
            r.k_key = kv.first.k_key;
            r.n = kv.first.n;
            r.lda = kv.first.lda;
            r.ldb = kv.first.ldb;
            r.ldc = kv.first.ldc;
            r.op_a = kv.first.op_a;
            r.op_b = kv.first.op_b;
            r.epilogue = kv.first.epilogue;
            r.beta_nonzero = kv.first.beta_nonzero;
            r.bucket_mode = kv.first.bucket_mode;
            r.mode = kv.second.mode;
            std::memcpy(r.algo_data, kv.second.algo.data, sizeof(r.algo_data));
            r.workspace_size = static_cast<uint64_t>(kv.second.workspace_size);
            r.tuned_m = kv.second.tuned_m;
            r.tuned_k = kv.second.tuned_k;
            r.base_ms = kv.second.base_ms;
            r.best_ms = kv.second.best_ms;
            recs.push_back(r);
        }
    }
    PlanCacheHeader hdr{};
    hdr.magic = kPlanCacheMagic;
    hdr.version = kPlanCacheVersion;
    hdr.cublas_lt_ver = static_cast<uint32_t>(cublasLtGetVersion());
    hdr.cc_major = info.cc_major;
    hdr.cc_minor = info.cc_minor;
    hdr.device_name_hash = info.name_hash;
    hdr.record_size = static_cast<uint32_t>(sizeof(SerializedPlan2D));
    hdr.count = static_cast<uint32_t>(recs.size());

    std::string buf;
    buf.resize(sizeof(hdr) + recs.size() * sizeof(SerializedPlan2D));
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    if (!recs.empty()) {
        std::memcpy(buf.data() + sizeof(hdr), recs.data(), recs.size() * sizeof(SerializedPlan2D));
    }
    return PyBytes_FromStringAndSize(buf.data(), static_cast<Py_ssize_t>(buf.size()));
}

PyObject* py_import_2d_plans(PyObject*, PyObject* args) {
    int dev = 0;
    const char* data = nullptr;
    Py_ssize_t size = 0;
    if (!PyArg_ParseTuple(args, "iy#", &dev, &data, &size)) return nullptr;
    if (size < static_cast<Py_ssize_t>(sizeof(PlanCacheHeader))) {
        return Py_BuildValue("(iK)", 0, static_cast<unsigned long long>(0));
    }
    PlanCacheHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    DeviceInfo info = get_device_info(dev);
    if (hdr.magic != kPlanCacheMagic ||
        hdr.version != kPlanCacheVersion ||
        hdr.cublas_lt_ver != static_cast<uint32_t>(cublasLtGetVersion()) ||
        hdr.cc_major != info.cc_major ||
        hdr.cc_minor != info.cc_minor ||
        hdr.device_name_hash != info.name_hash ||
        hdr.record_size != static_cast<uint32_t>(sizeof(SerializedPlan2D))) {
        return Py_BuildValue("(iK)", 0, static_cast<unsigned long long>(0));
    }
    size_t expected = sizeof(PlanCacheHeader) + static_cast<size_t>(hdr.count) * sizeof(SerializedPlan2D);
    if (static_cast<size_t>(size) != expected) {
        return Py_BuildValue("(iK)", 0, static_cast<unsigned long long>(0));
    }
    int loaded = 0;
    size_t max_ws = 0;
    std::lock_guard<std::mutex> lock(g_mutex);
    for (uint32_t i = 0; i < hdr.count; ++i) {
        SerializedPlan2D r{};
        std::memcpy(&r, data + sizeof(PlanCacheHeader) + i * sizeof(SerializedPlan2D), sizeof(r));
        Gemm2DKey key{
            dev, r.dtype_id, r.m_key, r.k_key, r.n, r.lda, r.ldb, r.ldc,
            r.op_a, r.op_b, r.epilogue, r.beta_nonzero, r.bucket_mode
        };
        if (g_plan2d_cache.find(key) != g_plan2d_cache.end()) continue;
        Plan2D plan;
        plan.mode = r.mode;
        std::memcpy(plan.algo.data, r.algo_data, sizeof(r.algo_data));
        plan.workspace_size = static_cast<size_t>(r.workspace_size);
        plan.tuned_m = r.tuned_m;
        plan.tuned_k = r.tuned_k;
        plan.base_ms = r.base_ms;
        plan.best_ms = r.best_ms;
        plan.needs_check = (plan.mode != kModeTorchDefault);
        if (plan.mode != kModeTorchDefault && plan.workspace_size > max_ws) {
            max_ws = plan.workspace_size;
        }
        g_plan2d_cache.emplace(key, plan);
        ++loaded;
    }
    return Py_BuildValue("(iK)", loaded, static_cast<unsigned long long>(max_ws));
}

PyObject* py_has_dirty_2d_plans(PyObject*, PyObject*) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return PyBool_FromLong(g_plan2d_dirty ? 1 : 0);
}

PyObject* py_mark_2d_plans_clean(PyObject*, PyObject*) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_plan2d_dirty = false;
    Py_RETURN_NONE;
}

PyObject* py_cublaslt_version(PyObject*, PyObject*) {
    return PyLong_FromUnsignedLong(static_cast<unsigned long>(cublasLtGetVersion()));
}

PyObject* py_warm_device(PyObject*, PyObject* args) {
    int dev = 0;
    if (!PyArg_ParseTuple(args, "i", &dev)) return nullptr;
    (void)get_device_info(dev);
    (void)get_lt_handle(dev);
    Py_RETURN_NONE;
}

PyObject* py_cache_stats(PyObject*, PyObject*) {
    std::lock_guard<std::mutex> lock(g_mutex);
    int lt_2d = 0;
    for (const auto& kv : g_plan2d_cache) {
        if (kv.second.mode != kModeTorchDefault) ++lt_2d;
    }
    return Py_BuildValue("(iii)", static_cast<int>(g_plan2d_cache.size()), lt_2d, 0);
}

PyObject* py_cache_entries_2d(PyObject*, PyObject*) {
    std::lock_guard<std::mutex> lock(g_mutex);
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(g_plan2d_cache.size()));
    if (out == nullptr) return nullptr;
    Py_ssize_t idx = 0;
    for (const auto& kv : g_plan2d_cache) {
        PyObject* item = Py_BuildValue(
            "(LLLiiiiff)",
            static_cast<long long>(kv.first.m_key),
            static_cast<long long>(kv.first.k_key),
            static_cast<long long>(kv.first.n),
            kv.first.op_a,
            kv.first.op_b,
            kv.first.beta_nonzero,
            kv.second.mode,
            static_cast<double>(kv.second.base_ms),
            static_cast<double>(kv.second.best_ms)
        );
        if (item == nullptr) {
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(out, idx++, item);
    }
    return out;
}

PyObject* py_clear_caches(PyObject*, PyObject*) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_plan2d_cache.clear();
    g_plan2d_dirty = false;
    Py_RETURN_NONE;
}

static PyMethodDef Fast2DMethods[] = {
    {"warm_device", py_warm_device, METH_VARARGS, "Initialize per-device cuBLASLt handle and metadata."},
    {"cublaslt_version", py_cublaslt_version, METH_NOARGS, "Return runtime cublasLtGetVersion()."},
    {"dispatch_2d", py_dispatch_2d, METH_VARARGS, "Fast cached 2D cuBLASLt dispatch."},
    {"tune_2d", py_tune_2d, METH_VARARGS, "Runtime 2D cuBLASLt algorithm search with parity check."},
    {"export_2d_plans", py_export_2d_plans, METH_VARARGS, "Serialize 2D plans for a device."},
    {"import_2d_plans", py_import_2d_plans, METH_VARARGS, "Load serialized 2D plans for a device."},
    {"has_dirty_2d_plans", py_has_dirty_2d_plans, METH_NOARGS, "Whether new 2D plans were tuned since last save."},
    {"mark_2d_plans_clean", py_mark_2d_plans_clean, METH_NOARGS, "Clear dirty flag after saving 2D plans."},
    {"cache_stats", py_cache_stats, METH_NOARGS, "Return (total_2d, tuned_2d, 0)."},
    {"cache_entries_2d", py_cache_entries_2d, METH_NOARGS, "Return 2D tuning entries."},
    {"clear_caches", py_clear_caches, METH_NOARGS, "Clear in-memory 2D tuning cache."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef Fast2DModule = {
    PyModuleDef_HEAD_INIT,
    "halo_tunable_gemm_2d_cached",
    "Minimal pure-C++ 2D cuBLASLt runtime autotuner with persistent plan serialization.",
    -1,
    Fast2DMethods
};

} // namespace

PyMODINIT_FUNC PyInit_halo_tunable_gemm_2d_cached(void) {
    return PyModule_Create(&Fast2DModule);
}
"""


def build_or_load_fast2d_c_ext(
    *,
    include_dirs: Sequence[str] | None = None,
    lib_dirs: Sequence[str] | None = None,
) -> tuple[Any | None, Path, float, bool]:
    """Compile (on cold miss, ~0.4 s) or ``dlopen`` (on warm hit, < 2 ms) the pure-C++ 2D cuBLASLt module.

    Stored in a fixed ``HALO_DATA_ROOT/cuda_ops`` folder keyed by source hash, CUDA/cuBLASLt header version,
    and Python ABI. Gives up in < 5 ms when ``cublasLt.h`` lacks required 2D symbols or ``g++`` is missing.
    """
    t0 = time.perf_counter()
    inc_d, lib_d = resolve_cuda_toolchain_paths()
    if include_dirs is not None:
        inc_d = list(include_dirs)
    if lib_dirs is not None:
        lib_d = list(lib_dirs)

    probe = probe_cuda_header_symbols("cublasLt.h", ("cublasLtMatmul", "cublasLtMatrixLayoutInit"), include_dirs=inc_d)
    cache_dir = resolve_cuda_ops_dir(
        "tunable_gemm_2d",
        _FAST2D_CPP_SRC,
        arch_tag="host",
        include_dirs=inc_d,
    )
    if not probe.ok:
        logger.warning(
            "HALO_TUNABLE_GEMM_CACHE: skipping 2D cuBLASLt build in %.3fs (cublasLt.h %s missing %s).",
            time.perf_counter() - t0,
            probe.header_path or "not found",
            ", ".join(probe.missing_symbols),
        )
        return None, cache_dir, time.perf_counter() - t0, False

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = cache_dir / f"halo_tunable_gemm_2d_cached{ext_suffix}"
    if so_path.is_file():
        try:
            return _load_so("halo_tunable_gemm_2d_cached", so_path), cache_dir, time.perf_counter() - t0, True
        except Exception as exc:  # noqa: BLE001
            logger.warning("HALO_TUNABLE_GEMM_CACHE: warm .so load failed (%s); rebuilding.", exc)

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        logger.warning(
            "HALO_TUNABLE_GEMM_CACHE: no C++ compiler found in %.3fs; keeping default GEMMs.",
            time.perf_counter() - t0,
        )
        return None, cache_dir, time.perf_counter() - t0, False

    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir / ".build.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if so_path.is_file():
                try:
                    return _load_so("halo_tunable_gemm_2d_cached", so_path), cache_dir, time.perf_counter() - t0, True
                except Exception:  # noqa: BLE001
                    pass

            py_incs: list[str] = []
            for key in ("include", "platinclude"):
                p = sysconfig.get_path(key)
                if p and p not in py_incs:
                    py_incs.append(p)
            src_path = cache_dir / "halo_tunable_gemm_2d_cached.cpp"
            tmp_so = cache_dir / f"halo_tunable_gemm_2d_cached.{os.getpid()}.{threading.get_ident()}.tmp{ext_suffix}"
            if not src_path.is_file() or src_path.read_text(encoding="utf-8") != _FAST2D_CPP_SRC:
                src_path.write_text(_FAST2D_CPP_SRC, encoding="utf-8")

            cublas_arg = _find_library_flag(lib_d, "cublasLt")
            cudart_arg = _find_library_flag(lib_d, "cudart")
            cmd = [
                cxx,
                "-O3",
                "-shared",
                "-fPIC",
                "-std=c++17",
                *[f"-I{p}" for p in py_incs],
                *[f"-I{d}" for d in inc_d],
                str(src_path),
                *[f"-L{d}" for d in lib_d],
                *[f"-Wl,-rpath,{d}" for d in lib_d],
                cublas_arg,
                cudart_arg,
                "-o",
                str(tmp_so),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                with contextlib.suppress(OSError):
                    tmp_so.unlink()
                raise RuntimeError(f"tunable_gemm_2d build failed (rc={proc.returncode}): {proc.stderr[:1200]}")
            os.replace(tmp_so, so_path)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    return _load_so("halo_tunable_gemm_2d_cached", so_path), cache_dir, time.perf_counter() - t0, False


def _run_torch_2d(
    lt_a: torch.Tensor,
    lt_b: torch.Tensor,
    op_a: int,
    op_b: int,
    epilogue: int,
    bias_opt: torch.Tensor | None,
    c_in: torch.Tensor,
    out: torch.Tensor,
    bgrad_out: torch.Tensor | None,
    alpha: float,
    beta: float,
    zero_scalars: dict[tuple[int, torch.dtype], torch.Tensor],
) -> None:
    left = lt_b.t() if op_b else lt_b
    right = lt_a.t() if op_a else lt_a
    if epilogue == 1 and bias_opt is not None:
        torch.addmm(bias_opt, left, right, beta=1.0, alpha=float(alpha), out=out)
    elif beta != 0.0:
        torch.addmm(c_in, left, right, beta=float(beta), alpha=float(alpha), out=out)
    elif alpha != 1.0:
        dev = out.device.index if out.device.index is not None else torch.cuda.current_device()
        key = (dev, out.dtype)
        zero_c = zero_scalars.get(key)
        if zero_c is None:
            zero_c = torch.zeros((1, 1), dtype=out.dtype, device=out.device)
            if not torch.cuda.is_current_stream_capturing():
                zero_scalars[key] = zero_c
        torch.addmm(zero_c, left, right, beta=0.0, alpha=float(alpha), out=out)
    else:
        torch.mm(left, right, out=out)
    if epilogue == 2 and bgrad_out is not None:
        torch.sum(lt_b, dim=0, out=bgrad_out)
    elif epilogue == 3 and bgrad_out is not None:
        torch.sum(lt_a, dim=0, out=bgrad_out)


def _summary_stats_zero_spike(t: torch.Tensor) -> tuple[float, float]:
    """FP32 ``(sum, sum_of_squares)`` without allocating full-tensor fp32 or squared copies."""
    n = t.numel()
    if n == 0:
        return 0.0, 0.0
    if t.dim() == 2 and n > _SUMMARY_CHUNK_ELEMS:
        rows, cols = t.shape
        step = max(1, _SUMMARY_CHUNK_ELEMS // max(1, cols))
        acc_s = 0.0
        acc_sq = 0.0
        for r0 in range(0, rows, step):
            sl = t[r0 : min(rows, r0 + step)]
            acc_s += float(sl.sum(dtype=torch.float32).item())
            nv = float(torch.linalg.vector_norm(sl, dtype=torch.float32).item())
            acc_sq += nv * nv
        return acc_s, acc_sq
    s = float(t.sum(dtype=torch.float32).item())
    nv = float(torch.linalg.vector_norm(t, dtype=torch.float32).item())
    return s, nv * nv


def _try_alloc_tune_workspace(device: torch.device) -> torch.Tensor | None:
    for nbytes in (_MAX_WORKSPACE_BYTES, _MID_WORKSPACE_BYTES, _MIN_WORKSPACE_BYTES):
        try:
            return torch.empty((nbytes,), dtype=torch.uint8, device=device)
        except RuntimeError:
            continue
    return None


class CachedTunableGemmBackend:
    """Drop-in cached cuBLASLt 2D backend with persistent plan store and fast-fail grouped delegation."""

    def __init__(
        self,
        c_ext: Any,
        cache_dir: Path,
        *,
        grouped_loader: Callable[[], Any] | None = None,
    ) -> None:
        self._c = c_ext
        self._store = TunablePlanStore(cache_dir)
        self._grouped_loader = grouped_loader
        self._grouped_ext: Any = None
        self._grouped_tried = False
        self._zero_scalars: dict[tuple[int, torch.dtype], torch.Tensor] = {}
        self._max_ws_by_dev: dict[int, int] = {}
        self._ws_by_stream: dict[tuple[int, int], torch.Tensor] = {}
        self._loaded_plan_devs: set[int] = set()
        self._lt_ver = int(c_ext.cublaslt_version())

    @property
    def cache_dir(self) -> Path:
        return self._store.cache_dir

    def _plan_stem(self, dev: int) -> str:
        return f"plans_2d_{_device_slug(dev)}_lt{self._lt_ver}"

    def _get_grouped(self) -> Any:
        if not self._grouped_tried:
            self._grouped_tried = True
            if self._grouped_loader is not None:
                self._grouped_ext = self._grouped_loader()
        return self._grouped_ext

    def _ensure_plans_loaded(self, dev: int) -> int:
        if dev in self._loaded_plan_devs or not torch.cuda.is_available():
            return 0
        self._loaded_plan_devs.add(dev)
        blob = self._store.load_bytes(self._plan_stem(dev))
        if not blob:
            return 0
        loaded, max_ws = self._c.import_2d_plans(int(dev), blob)
        if int(max_ws) > self._max_ws_by_dev.get(dev, 0):
            self._max_ws_by_dev[dev] = int(max_ws)
        return int(loaded)

    def save_plans(self, dev: int | None = None) -> int:
        """Atomically persist any newly tuned 2D plans beside the cached ``.so``."""
        if not torch.cuda.is_available() or not self._c.has_dirty_2d_plans():
            return 0
        devs = [dev] if dev is not None else sorted(self._loaded_plan_devs or {torch.cuda.current_device()})
        saved = 0
        for d in devs:

            def _merge(existing: bytes, dev_id: int = d) -> bytes:
                if existing:
                    self._c.import_2d_plans(int(dev_id), existing)
                return bytes(self._c.export_2d_plans(int(dev_id)))

            if self._store.save_bytes(self._plan_stem(d), _merge):
                saved += 1
        if saved > 0:
            self._c.mark_2d_plans_clean()
        return saved

    def warm_device(self, dev: int) -> None:
        d = int(dev)
        self._c.warm_device(d)
        device = torch.device("cuda", d)
        for dt in (torch.bfloat16, torch.float32):
            key = (d, dt)
            if key not in self._zero_scalars:
                self._zero_scalars[key] = torch.zeros((1, 1), dtype=dt, device=device)
        self._ensure_plans_loaded(d)
        ws_hint = self._max_ws_by_dev.get(d, 0)
        if ws_hint > 0 and not torch.cuda.is_current_stream_capturing():
            stream_ptr = int(torch.cuda.current_stream(d).cuda_stream)
            cur = self._ws_by_stream.get((d, stream_ptr))
            if cur is None or cur.numel() < ws_hint:
                self._ws_by_stream[(d, stream_ptr)] = torch.empty((ws_hint,), dtype=torch.uint8, device=device)

    def _get_workspace(self, dev: int, stream_ptr: int, device: torch.device, ws_hint: int) -> tuple[int, int]:
        if ws_hint <= 0:
            return 0, 0
        skey = (dev, stream_ptr)
        buf = self._ws_by_stream.get(skey)
        if buf is not None and buf.numel() >= ws_hint:
            return int(buf.data_ptr()), int(buf.numel())
        if torch.cuda.is_current_stream_capturing():
            return 0, 0
        buf = torch.empty((ws_hint,), dtype=torch.uint8, device=device)
        self._ws_by_stream[skey] = buf
        return int(buf.data_ptr()), int(buf.numel())

    def run_gemm_2d_into(
        self,
        lt_a: torch.Tensor,
        lt_b: torch.Tensor,
        out: torch.Tensor,
        bgrad_opt: torch.Tensor | None,
        dtype_id: int,
        m: int,
        k: int,
        n: int,
        lda: int,
        ldb: int,
        op_a: int,
        op_b: int,
        epilogue: int,
        bias_opt: torch.Tensor | None,
        alpha: float,
        beta: float,
        bucket_mode: int,
    ) -> None:
        dev = lt_a.device.index if lt_a.device.index is not None else torch.cuda.current_device()
        if dev not in self._loaded_plan_devs:
            self._ensure_plans_loaded(dev)
        ldc = out.stride(0)
        if beta != 0.0 and epilogue != 0:
            _run_torch_2d(
                lt_a, lt_b, op_a, op_b, epilogue, bias_opt, out, out, bgrad_opt, alpha, beta, self._zero_scalars
            )
            return

        bias_ptr = 0
        if epilogue == 1 and bias_opt is not None:
            bias_ptr = bias_opt.data_ptr()
        elif epilogue in (2, 3) and bgrad_opt is not None:
            bias_ptr = bgrad_opt.data_ptr()

        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        a_ptr = lt_a.data_ptr()
        b_ptr = lt_b.data_ptr()
        out_ptr = out.data_ptr()

        ws_hint = self._max_ws_by_dev.get(dev, 0)
        ws_ptr, ws_cap = self._get_workspace(dev, stream_ptr, lt_a.device, ws_hint)

        rc = self._c.dispatch_2d(
            dev,
            dtype_id,
            m,
            k,
            n,
            lda,
            ldb,
            ldc,
            op_a,
            op_b,
            epilogue,
            float(alpha),
            float(beta),
            bucket_mode,
            a_ptr,
            b_ptr,
            out_ptr,
            out_ptr,
            bias_ptr,
            ws_ptr,
            ws_cap,
            stream_ptr,
        )

        if rc == 1:
            return
        if rc == 2:
            if bgrad_opt is not None:
                torch.sum(lt_b if epilogue == 2 else lt_a, dim=0, out=bgrad_opt)
            return
        if rc == 0:
            _run_torch_2d(
                lt_a, lt_b, op_a, op_b, epilogue, bias_opt, out, out, bgrad_opt, alpha, beta, self._zero_scalars
            )
            return

        if rc == -1:
            d_out_t = (
                torch.empty_strided(out.size(), out.stride(), dtype=out.dtype, device=out.device)
                if beta != 0.0
                else out
            )
            ws_tune = _try_alloc_tune_workspace(lt_a.device)
            ws_tune_ptr = ws_tune.data_ptr() if ws_tune is not None else 0
            ws_tune_cap = ws_tune.numel() if ws_tune is not None else 0

            def _torch_cb() -> None:
                _run_torch_2d(
                    lt_a,
                    lt_b,
                    op_a,
                    op_b,
                    epilogue,
                    bias_opt,
                    out,
                    d_out_t,
                    bgrad_opt,
                    alpha,
                    beta,
                    self._zero_scalars,
                )

            def _out_sum_cb() -> tuple[float, float]:
                return _summary_stats_zero_spike(d_out_t)

            bgrad_sum_cb = (
                (lambda: _summary_stats_zero_spike(bgrad_opt))
                if (bgrad_opt is not None and epilogue in (2, 3))
                else None
            )
            extra_sum_cb = (
                (lambda: torch.sum(lt_b if epilogue == 2 else lt_a, dim=0, out=bgrad_opt))
                if (bgrad_opt is not None and epilogue in (2, 3))
                else None
            )

            tuned_ws = int(
                self._c.tune_2d(
                    dev,
                    dtype_id,
                    m,
                    k,
                    n,
                    lda,
                    ldb,
                    ldc,
                    d_out_t.numel(),
                    bgrad_opt.numel() if bgrad_opt is not None else 0,
                    op_a,
                    op_b,
                    epilogue,
                    float(alpha),
                    float(beta),
                    bucket_mode,
                    a_ptr,
                    b_ptr,
                    out_ptr,
                    d_out_t.data_ptr(),
                    bias_ptr,
                    ws_tune_ptr,
                    ws_tune_cap,
                    stream_ptr,
                    _torch_cb,
                    _out_sum_cb,
                    bgrad_sum_cb,
                    extra_sum_cb,
                )
            )
            if tuned_ws > self._max_ws_by_dev.get(dev, 0):
                self._max_ws_by_dev[dev] = tuned_ws
            # Persist newly tuned plan immediately (outside capture) so short runs and warm launches hit 100%.
            self.save_plans(dev)

            rc = self._c.dispatch_2d(
                dev,
                dtype_id,
                m,
                k,
                n,
                lda,
                ldb,
                ldc,
                op_a,
                op_b,
                epilogue,
                float(alpha),
                float(beta),
                bucket_mode,
                a_ptr,
                b_ptr,
                out_ptr,
                out_ptr,
                bias_ptr,
                ws_tune_ptr,
                ws_tune_cap,
                stream_ptr,
            )
            if rc == 1:
                return
            if rc == 2:
                if bgrad_opt is not None:
                    torch.sum(lt_b if epilogue == 2 else lt_a, dim=0, out=bgrad_opt)
                return
            _run_torch_2d(
                lt_a, lt_b, op_a, op_b, epilogue, bias_opt, out, out, bgrad_opt, alpha, beta, self._zero_scalars
            )
            return

        if rc > 2:
            req_ws = int(rc)
            if req_ws > self._max_ws_by_dev.get(dev, 0) and not torch.cuda.is_current_stream_capturing():
                self._max_ws_by_dev[dev] = req_ws
            ws_buf2 = torch.empty((req_ws,), dtype=torch.uint8, device=lt_a.device)
            if not torch.cuda.is_current_stream_capturing():
                self._ws_by_stream[(dev, stream_ptr)] = ws_buf2
            rc2 = self._c.dispatch_2d(
                dev,
                dtype_id,
                m,
                k,
                n,
                lda,
                ldb,
                ldc,
                op_a,
                op_b,
                epilogue,
                float(alpha),
                float(beta),
                bucket_mode,
                a_ptr,
                b_ptr,
                out_ptr,
                out_ptr,
                bias_ptr,
                ws_buf2.data_ptr(),
                req_ws,
                stream_ptr,
            )
            if rc2 == 1:
                return
            if rc2 == 2:
                if bgrad_opt is not None:
                    torch.sum(lt_b if epilogue == 2 else lt_a, dim=0, out=bgrad_opt)
                return
        _run_torch_2d(lt_a, lt_b, op_a, op_b, epilogue, bias_opt, out, out, bgrad_opt, alpha, beta, self._zero_scalars)

    def run_gemm_2d(
        self,
        lt_a: torch.Tensor,
        lt_b: torch.Tensor,
        dtype_id: int,
        m: int,
        k: int,
        n: int,
        lda: int,
        ldb: int,
        op_a: int,
        op_b: int,
        epilogue: int,
        bias_opt: torch.Tensor | None,
        alpha: float,
        bucket_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty((m, n), dtype=lt_a.dtype, device=lt_a.device)
        bgrad_opt: torch.Tensor | None = None
        if epilogue == 2:
            bgrad_opt = torch.empty((lt_b.shape[1],), dtype=lt_a.dtype, device=lt_a.device)
        elif epilogue == 3:
            bgrad_opt = torch.empty((lt_a.shape[1],), dtype=lt_a.dtype, device=lt_a.device)
        self.run_gemm_2d_into(
            lt_a,
            lt_b,
            out,
            bgrad_opt,
            dtype_id,
            m,
            k,
            n,
            lda,
            ldb,
            op_a,
            op_b,
            epilogue,
            bias_opt,
            alpha,
            0.0,
            bucket_mode,
        )
        return out, (bgrad_opt if bgrad_opt is not None else torch.empty((0,), dtype=lt_a.dtype, device=lt_a.device))

    def cache_stats(self) -> tuple[int, int, int]:
        t2, l2, _ = self._c.cache_stats()
        lg = 0
        if self._grouped_ext is not None:
            _, _, lg = self._grouped_ext.cache_stats()
        return int(t2), int(l2), int(lg)

    def cache_entries_2d(self) -> list[tuple]:
        return list(self._c.cache_entries_2d())

    def reload_plans_from_disk(self, dev: int | None = None) -> int:
        """Reload persisted 2D plans from disk for ``dev`` (for warm-load tests)."""
        if not torch.cuda.is_available():
            return 0
        d = int(torch.cuda.current_device() if dev is None else dev)
        self._loaded_plan_devs.discard(d)
        return self._ensure_plans_loaded(d)

    def clear_caches(self) -> None:
        self._c.clear_caches()
        self._max_ws_by_dev.clear()
        self._ws_by_stream.clear()
        if self._grouped_ext is not None:
            self._grouped_ext.clear_caches()

    def tune_grouped_cublaslt(self, *args: Any, **kwargs: Any) -> Any:
        grp = self._get_grouped()
        return grp.tune_grouped_cublaslt(*args, **kwargs) if grp is not None else (False, 0.0)

    def tune_grouped_cublaslt_slice(self, *args: Any, **kwargs: Any) -> Any:
        grp = self._get_grouped()
        return grp.tune_grouped_cublaslt_slice(*args, **kwargs) if grp is not None else (False, 0.0)

    def run_grouped_cublaslt(self, *args: Any, **kwargs: Any) -> Any:
        grp = self._get_grouped()
        return grp.run_grouped_cublaslt(*args, **kwargs) if grp is not None else (False, torch.empty(0))

    def run_grouped_cublaslt_into(self, *args: Any, **kwargs: Any) -> bool:
        grp = self._get_grouped()
        return bool(grp.run_grouped_cublaslt_into(*args, **kwargs)) if grp is not None else False


_build_pool = TunableBuildPool()
_active_backends_lock = threading.Lock()
_active_backends: list[CachedTunableGemmBackend] = []
_plan_atexit_registered = False


def save_all_tunable_gemm_plans() -> int:
    """Persist dirty tuned plans for all active cached backends (registered atexit)."""
    with _active_backends_lock:
        backends = list(_active_backends)
    return sum(b.save_plans() for b in backends)


def _register_backend_for_atexit(backend: CachedTunableGemmBackend) -> None:
    global _plan_atexit_registered
    with _active_backends_lock:
        _active_backends.append(backend)
        if not _plan_atexit_registered:
            _plan_atexit_registered = True
            atexit.register(save_all_tunable_gemm_plans)


def get_tunable_build_pool() -> TunableBuildPool:
    """Return the process-wide shared build pool for GEMM tuners (Qwen3, Mini, GptOss, Nemotron)."""
    return _build_pool


def start_fast2d_prebuild_async() -> bool:
    """Launch pure-C++ 2D cuBLASLt compilation/loading on the shared daemon pool beside model loading."""

    def _build() -> tuple[tuple[Any, Path] | None, float, bool]:
        mod, cdir, dt, warm = build_or_load_fast2d_c_ext()
        return ((mod, cdir) if mod is not None else None), dt, warm

    return _build_pool.start_async("tunable_gemm_2d", _build)


def load_cached_fast2d_backend(
    *,
    grouped_loader: Callable[[], Any] | None = None,
) -> tuple[CachedTunableGemmBackend | None, float, float, bool]:
    """Join any in-flight 2D prebuild (or build/load now) and return ``(backend, wait_s, build_s, warm_hit)``."""

    def _build() -> tuple[tuple[Any, Path] | None, float, bool]:
        mod, cdir, dt, warm = build_or_load_fast2d_c_ext()
        return ((mod, cdir) if mod is not None else None), dt, warm

    res, wait_s, build_s, warm_hit = _build_pool.get_or_build("tunable_gemm_2d", _build)
    if res is None:
        return None, wait_s, build_s, warm_hit
    c_ext, cache_dir = res
    backend = CachedTunableGemmBackend(c_ext, cache_dir, grouped_loader=grouped_loader)
    _register_backend_for_atexit(backend)
    return backend, wait_s, build_s, warm_hit


def reset_tunable_gemm_cache_state() -> None:
    """Join background builds and clear process-local pool/probe/backend state (for tests)."""
    _build_pool.reset()
    with _header_probe_lock:
        _header_probe_cache.clear()
    with _active_backends_lock:
        _active_backends.clear()


__all__ = [
    "CachedTunableGemmBackend",
    "HeaderProbeResult",
    "TunableBuildPool",
    "TunablePlanStore",
    "build_or_load_cached_torch_extension",
    "build_or_load_fast2d_c_ext",
    "detect_cuda_cache_version",
    "get_tunable_build_pool",
    "load_cached_fast2d_backend",
    "probe_cuda_header_symbols",
    "reset_tunable_gemm_cache_state",
    "resolve_cuda_ops_dir",
    "resolve_cuda_ops_root",
    "resolve_cuda_toolchain_paths",
    "save_all_tunable_gemm_plans",
    "start_fast2d_prebuild_async",
]
