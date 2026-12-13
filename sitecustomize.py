"""Early opt-in startup hooks behind ``HALO_PARALLEL_PYCACHE`` and ``HALO_LAZY_IMPORTS`` (both off by default)."""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Sequence

# Preserve Debian/Ubuntu system sitecustomize behavior when present.
try:
    import apport_python_hook
except ImportError:
    pass
else:
    apport_python_hook.install()

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_SKIP_SCRIPT_NAMES = frozenset({"compare.py", "pytest", "ruff", "pip", "uv"})
_SKIP_MODULES = frozenset({"pytest", "pip", "ruff", "uv", "unittest"})
_LAZY_SKIP_TOOLS = frozenset({"ruff", "pip", "uv"})
_TORCHRUN_MODULES = frozenset({"torch.distributed.run", "torch.distributed.launch"})
_PYTHON_FLAGS_WITH_ARG = frozenset({"-W", "-X", "--check-hash-based-pycs"})


def _read_proc_cmdline() -> list[str]:
    """Read raw process argv from ``/proc/self/cmdline`` so ``python -m <mod>`` is visible before ``runpy`` runs."""
    try:
        with open("/proc/self/cmdline", "rb") as fh:
            raw = fh.read()
    except OSError:
        return []
    if not raw:
        return []
    parts = raw.split(b"\x00")
    if parts and parts[-1] == b"":
        parts.pop()
    return [part.decode("utf-8", errors="surrogateescape") for part in parts]


def _extract_dash_m_module(cmdline: Sequence[str]) -> tuple[str | None, list[str]]:
    """Return ``(module_name, trailing_args)`` for ``python ... -m <mod> ...``, or ``(None, [])``."""
    idx = 1
    n = len(cmdline)
    while idx < n:
        arg = cmdline[idx]
        if arg == "-m":
            if idx + 1 < n:
                return cmdline[idx + 1], list(cmdline[idx + 2 :])
            return None, []
        if arg.startswith("-m") and len(arg) > 2:
            return arg[2:], list(cmdline[idx + 1 :])
        if arg in ("-c", "-", "--"):
            return None, []
        if arg in _PYTHON_FLAGS_WITH_ARG:
            idx += 2
            continue
        if arg.startswith("-"):
            idx += 1
            continue
        return None, []
    return None, []


def _torchrun_targets_skipped_tool(args: Sequence[str]) -> bool:
    """Whether a ``torchrun`` invocation launches ``pytest`` or ``compare.py`` rather than training."""
    for idx, arg in enumerate(args):
        base = os.path.basename(arg)
        if base in _SKIP_SCRIPT_NAMES or base.startswith("pytest"):
            return True
        if arg == "-m" and idx + 1 < len(args) and args[idx + 1] in _SKIP_MODULES:
            return True
    return False


def _detect_invocation_mode(argv: Sequence[str], cmdline: Sequence[str] | None = None) -> str:
    """Classify the current Python process as ``'skip'``, ``'launcher_parent'``, or ``'worker'``."""
    if cmdline is None:
        cmdline = _read_proc_cmdline()
    mod, trailing = _extract_dash_m_module(cmdline)
    if mod is not None:
        if mod in _TORCHRUN_MODULES:
            return "skip" if _torchrun_targets_skipped_tool(trailing) else "launcher_parent"
        if mod in _SKIP_MODULES:
            return "skip"
    if not argv:
        return "worker"
    prog = os.path.basename(argv[0])
    if prog == "torchrun" or "torch/distributed/run.py" in argv[0]:
        return "skip" if _torchrun_targets_skipped_tool(argv[1:]) else "launcher_parent"
    if prog in _SKIP_SCRIPT_NAMES or prog.startswith("pytest"):
        return "skip"
    if len(argv) >= 2 and argv[0] == "-c":
        cmd = argv[1]
        if "multiprocessing." in cmd or "resource_tracker" in cmd:
            return "skip"
    if len(argv) >= 2 and argv[0] == "-m":
        if argv[1] in _TORCHRUN_MODULES:
            return "skip" if _torchrun_targets_skipped_tool(argv[2:]) else "launcher_parent"
        if argv[1] in _SKIP_MODULES:
            return "skip"
    return "worker"


def _is_lazy_skipped_invocation(argv: Sequence[str]) -> bool:
    if not argv:
        return False
    prog = os.path.basename(argv[0])
    if prog in _LAZY_SKIP_TOOLS:
        return True
    if len(argv) >= 2 and argv[0] == "-c":
        cmd = argv[1]
        if "multiprocessing." in cmd or "resource_tracker" in cmd:
            return True
    return len(argv) >= 2 and argv[0] == "-m" and argv[1] in _LAZY_SKIP_TOOLS


def _env_is_true(name: str) -> bool:
    raw = os.environ.get(name)
    return bool(raw and raw.strip().lower() in _TRUE_VALUES)


def _load_lazy_imports_module(repo_root: str):
    if _is_lazy_skipped_invocation(sys.argv):
        return None
    mod_path = os.path.join(repo_root, "halo", "entrypoints", "lazy_imports.py")
    if not os.path.isfile(mod_path):
        return None
    spec = importlib.util.spec_from_file_location("_halo_lazy_imports_bootstrap", mod_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    # Stash under an internal key so ``halo/__init__.py`` still runs on first ``import halo`` and adopts this instance.
    sys.modules["_halo_lazy_imports_bootstrap"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop("_halo_lazy_imports_bootstrap", None)
        raise
    return module


def _bootstrap_parallel_pycache(
    repo_root: str,
    *,
    lazy_imports: bool = False,
    launch_fast: bool = False,
    cmdline: Sequence[str] | None = None,
) -> None:
    if not _env_is_true("HALO_PARALLEL_PYCACHE"):
        return
    if os.environ.get("_HALO_SKIP_NESTED_PYCACHE") == "1":
        return
    mode = _detect_invocation_mode(sys.argv, cmdline)
    if mode == "skip":
        return
    mod_path = os.path.join(repo_root, "halo", "entrypoints", "bytecode_cache.py")
    if not os.path.isfile(mod_path):
        return
    spec = importlib.util.spec_from_file_location("_halo_early_bytecode_cache", mod_path)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if launch_fast:
        module.activate_parallel_pycache(
            repo_root=repo_root,
            launcher_parent=(mode == "launcher_parent"),
            lazy_imports=lazy_imports,
            launch_fast=True,
            cmdline=cmdline,
        )
    else:
        module.activate_parallel_pycache(repo_root=repo_root, launcher_parent=(mode == "launcher_parent"))


def _bootstrap_lazy_imports(repo_root: str) -> None:
    if not _env_is_true("HALO_LAZY_IMPORTS"):
        return
    module = _load_lazy_imports_module(repo_root)
    if module is not None:
        module.install_lazy_imports()


def _bootstrap_nemotron_launch_fast(repo_root: str, *, lazy_module=None) -> None:
    cmdline = _read_proc_cmdline() or list(sys.argv)
    mode = _detect_invocation_mode(sys.argv, cmdline)
    if mode == "skip":
        return
    mod_path = os.path.join(repo_root, "halo", "entrypoints", "nemotron_launch_fast.py")
    if not os.path.isfile(mod_path):
        return
    spec = importlib.util.spec_from_file_location("_halo_nemotron_launch_fast_bootstrap", mod_path)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules["_halo_nemotron_launch_fast_bootstrap"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop("_halo_nemotron_launch_fast_bootstrap", None)
        raise
    module.activate_nemotron_launch_fast(
        repo_root=repo_root,
        mode=mode,
        cmdline=cmdline,
        fast_path=_env_is_true("HALO_NEMOTRON_FAST_PATH"),
        cold_step1_opt=_env_is_true("HALO_NEMOTRON_COLD_STEP1_OPT"),
        use_multi_tensor=_env_is_true("HALO_ADAMW_BF16_MULTI_TENSOR"),
        async_precompile=_env_is_true("HALO_NEMOTRON_ASYNC_PRECOMPILE"),
        lazy_module=lazy_module,
    )


def _bootstrap() -> None:
    repo_root = os.path.dirname(os.path.abspath(__file__))
    if not _env_is_true("HALO_NEMOTRON_LAUNCH_FAST"):
        _bootstrap_parallel_pycache(repo_root)
        _bootstrap_lazy_imports(repo_root)
        return
    # Under HALO_NEMOTRON_LAUNCH_FAST: load lazy_imports before parallel_pycache hooks SourceLoader.get_code so
    # loading halo/entrypoints/lazy_imports.py never triggers a synchronous Wave-1 join inside sitecustomize, and
    # launch the pre-torch early precompile / shard prefetch helper before parallel_pycache forks.
    lazy_on = _env_is_true("HALO_LAZY_IMPORTS")
    cmdline = _read_proc_cmdline() or list(sys.argv)
    lazy_module = _load_lazy_imports_module(repo_root) if lazy_on else None
    _bootstrap_nemotron_launch_fast(repo_root, lazy_module=lazy_module)
    _bootstrap_parallel_pycache(repo_root, lazy_imports=lazy_on, launch_fast=True, cmdline=cmdline)
    if lazy_module is not None:
        lazy_module.install_lazy_imports(launch_fast=True)


_bootstrap()
