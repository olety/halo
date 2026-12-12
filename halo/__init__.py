"""Process-wide defaults that must be set before torch and transformers import."""

import importlib
import os
import sys

from halo.env import env_flag, env_positive_int, lazy_imports_enabled, parallel_pycache_enabled
from halo.log import configure_root_logging

# Tokenizer parallelism deadlocks against dataset multiprocessing; setdefault so a user export wins.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Opt-in Nemotron EP overlap needs multiple CUDA hardware work queues before cuInit; the image bakes =1.
if env_flag("HALO_NEMOTRON_EP_OVERLAP", False) and os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") == "1":
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"
configure_root_logging()

_LAZY_IMPORTS = lazy_imports_enabled()
if _LAZY_IMPORTS:
    import halo.entrypoints  # noqa: E402  package stub only; adopt early sitecustomize module if present

    _early_lazy = sys.modules.get("_halo_lazy_imports_bootstrap")
    if _early_lazy is not None:
        _early_lazy.__name__ = "halo.entrypoints.lazy_imports"
        _early_lazy.__package__ = "halo.entrypoints"
        sys.modules["halo.entrypoints.lazy_imports"] = _early_lazy
        halo.entrypoints.lazy_imports = _early_lazy

    from halo.entrypoints.lazy_imports import install_lazy_imports, register_post_import_hook  # noqa: E402

    install_lazy_imports()

if parallel_pycache_enabled():
    from halo.entrypoints.bytecode_cache import activate_parallel_pycache  # noqa: E402

    activate_parallel_pycache(lazy_imports=_LAZY_IMPORTS)

import torch  # noqa: E402  after the logging setup above

# One CPU thread per rank: ranks share a host and compute runs on the GPU, so extra threads contend.
torch.set_num_threads(env_positive_int("HALO_TORCH_NUM_THREADS", 1))

if _LAZY_IMPORTS:

    def _configure_transformers_logging(transformers_mod) -> None:
        transformers_mod.logging.set_verbosity_info()
        transformers_mod.logging.enable_default_handler()
        transformers_mod.logging.enable_explicit_format()

    def _install_hub_kernel_dispatch(_hub_kernels_mod) -> None:
        importlib.import_module("halo.kernels.hub_kernel_dispatch").ensure_device_aware_kernel_dispatch()

    register_post_import_hook("transformers", _configure_transformers_logging)
    register_post_import_hook("transformers.integrations.hub_kernels", _install_hub_kernel_dispatch)
else:
    import transformers  # noqa: E402

    transformers.logging.set_verbosity_info()
    transformers.logging.enable_default_handler()
    transformers.logging.enable_explicit_format()

    # Must precede any transformers modeling import, which binds the hub-kernel fallback factory at import time.
    import halo.kernels.hub_kernel_dispatch  # noqa: E402, F401
