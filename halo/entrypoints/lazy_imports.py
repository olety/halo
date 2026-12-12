"""Demand-loaded lazy imports and fast cached metadata discovery behind ``HALO_LAZY_IMPORTS``.

Stdlib-only so ``sitecustomize.py`` and ``halo/__init__.py`` can activate it before torch or transformers import.
"""

from __future__ import annotations

import collections
import contextlib
import csv
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata as importlib_metadata
import importlib.util
import inspect
import os
import sys
import threading
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

# Attributes probed by typing, inspect, pytest and importlib that must not materialize a proxy.
_SAFE_INTROSPECTION_ATTRS = frozenset(
    {
        "__path__",
        "__initializing__",
        "__wrapped__",
        "__pytest_wrapped__",
        "_pytestfixturefunction",
        "__parameters__",
        "__origin__",
        "__args__",
        "__typing_subst__",
        "_is_protocol",
        "__annotations__",
        "__bases__",
        "__test__",
        "__sphinx_mock__",
    }
)

# Non-LLM losses imported unconditionally by ``transformers.loss.loss_utils``.
_TRANSFORMERS_NON_LLM_LOSSES: dict[str, tuple[str, ...]] = {
    "transformers.loss.loss_ctc": ("ForCTCLoss",),
    "transformers.loss.loss_d_fine": ("DFineForObjectDetectionLoss",),
    "transformers.loss.loss_deformable_detr": (
        "DeformableDetrForObjectDetectionLoss",
        "DeformableDetrForSegmentationLoss",
    ),
    "transformers.loss.loss_deimv2": ("Deimv2ForObjectDetectionLoss",),
    "transformers.loss.loss_for_object_detection": ("ForObjectDetectionLoss", "ForSegmentationLoss"),
    "transformers.loss.loss_grounding_dino": ("GroundingDinoForObjectDetectionLoss",),
    "transformers.loss.loss_lsd": ("PocketTTSForConditionalGenerationLoss",),
    "transformers.loss.loss_lw_detr": ("LwDetrForObjectDetectionLoss",),
    "transformers.loss.loss_rf_detr": ("RfDetrForSegmentationLoss",),
    "transformers.loss.loss_rnnt": ("ParakeetForRNNTLoss",),
    "transformers.loss.loss_rt_detr": ("RTDetrForObjectDetectionLoss",),
    "transformers.loss.loss_tdt": ("ParakeetForTDTLoss",),
}

# Quantizer classes imported unconditionally by ``transformers.quantizers.auto``.
_TRANSFORMERS_QUANTIZERS: dict[str, tuple[str, ...]] = {
    "transformers.quantizers.quantizer_aqlm": ("AqlmHfQuantizer",),
    "transformers.quantizers.quantizer_auto_round": ("AutoRoundQuantizer",),
    "transformers.quantizers.quantizer_awq": ("AwqQuantizer",),
    "transformers.quantizers.quantizer_bitnet": ("BitNetHfQuantizer",),
    "transformers.quantizers.quantizer_bnb_4bit": ("Bnb4BitHfQuantizer",),
    "transformers.quantizers.quantizer_bnb_8bit": ("Bnb8BitHfQuantizer",),
    "transformers.quantizers.quantizer_compressed_tensors": ("CompressedTensorsHfQuantizer",),
    "transformers.quantizers.quantizer_eetq": ("EetqHfQuantizer",),
    "transformers.quantizers.quantizer_fbgemm_fp8": ("FbgemmFp8HfQuantizer",),
    "transformers.quantizers.quantizer_finegrained_fp8": ("FineGrainedFP8HfQuantizer",),
    "transformers.quantizers.quantizer_fouroversix": ("FourOverSixHfQuantizer",),
    "transformers.quantizers.quantizer_fp_quant": ("FPQuantHfQuantizer",),
    "transformers.quantizers.quantizer_gemma": ("GemmaQuantizer",),
    "transformers.quantizers.quantizer_gguf": ("GgufHfQuantizer",),
    "transformers.quantizers.quantizer_gptq": ("GptqHfQuantizer",),
    "transformers.quantizers.quantizer_higgs": ("HiggsHfQuantizer",),
    "transformers.quantizers.quantizer_hqq": ("HqqHfQuantizer",),
    "transformers.quantizers.quantizer_metal": ("MetalHfQuantizer",),
    "transformers.quantizers.quantizer_mxfp4": ("Mxfp4HfQuantizer",),
    "transformers.quantizers.quantizer_nvfp4": ("NVFP4HfQuantizer",),
    "transformers.quantizers.quantizer_quanto": ("QuantoHfQuantizer",),
    "transformers.quantizers.quantizer_quark": ("QuarkHfQuantizer",),
    "transformers.quantizers.quantizer_sinq": ("SinqHfQuantizer",),
    "transformers.quantizers.quantizer_spqr": ("SpQRHfQuantizer",),
    "transformers.quantizers.quantizer_torchao": ("TorchAoHfQuantizer",),
    "transformers.quantizers.quantizer_vptq": ("VptqHfQuantizer",),
}

# Liger model forward modules imported unconditionally by ``liger_kernel.transformers.monkey_patch``.
_LIGER_MODEL_FORWARDS = (
    "liger_kernel.transformers.model.falcon_h1",
    "liger_kernel.transformers.model.gemma",
    "liger_kernel.transformers.model.gemma2",
    "liger_kernel.transformers.model.gpt_oss",
    "liger_kernel.transformers.model.llama",
    "liger_kernel.transformers.model.llava",
    "liger_kernel.transformers.model.ministral",
    "liger_kernel.transformers.model.mistral",
    "liger_kernel.transformers.model.mixtral",
    "liger_kernel.transformers.model.nemotron",
    "liger_kernel.transformers.model.phi3",
    "liger_kernel.transformers.model.qwen2",
    "liger_kernel.transformers.model.smollm3",
)

# Non-LoRA PEFT tuner subpackages that stay lazy even when LoRA runs.
_PEFT_NON_LORA_TUNERS = frozenset(
    {
        "peft.tuners.adalora",
        "peft.tuners.adamss",
        "peft.tuners.adaption_prompt",
        "peft.tuners.beft",
        "peft.tuners.boft",
        "peft.tuners.bone",
        "peft.tuners.c3a",
        "peft.tuners.cartridge",
        "peft.tuners.cpt",
        "peft.tuners.deft",
        "peft.tuners.delora",
        "peft.tuners.fourierft",
        "peft.tuners.frod",
        "peft.tuners.glora",
        "peft.tuners.gralora",
        "peft.tuners.hira",
        "peft.tuners.hra",
        "peft.tuners.ia3",
        "peft.tuners.lily",
        "peft.tuners.ln_tuning",
        "peft.tuners.loha",
        "peft.tuners.lokr",
        "peft.tuners.miss",
        "peft.tuners.mixed",
        "peft.tuners.multitask_prompt_tuning",
        "peft.tuners.oft",
        "peft.tuners.osf",
        "peft.tuners.p_tuning",
        "peft.tuners.paca",
        "peft.tuners.peanut",
        "peft.tuners.poly",
        "peft.tuners.prefix_tuning",
        "peft.tuners.prompt_tuning",
        "peft.tuners.psoft",
        "peft.tuners.randlora",
        "peft.tuners.road",
        "peft.tuners.shira",
        "peft.tuners.tinylora",
        "peft.tuners.trainable_tokens",
        "peft.tuners.unilora",
        "peft.tuners.vblora",
        "peft.tuners.vera",
        "peft.tuners.waveft",
        "peft.tuners.xlora",
    }
)

# PEFT internals deferred only while ``peft`` itself is unmaterialized; materialized once LoRA loads.
_PEFT_DEFERRED_WHILE_UNLOADED = frozenset(
    {
        "peft.tuners",
        "peft.tuners.lora",
        "peft.tuners.lora.layer",
        "peft.tuners.tuners_utils",
        "peft.utils",
        "peft.utils.constants",
        "peft.utils.other",
        "peft.utils.transformers_weight_conversion",
    }
)


@dataclass(frozen=True)
class _ModuleSpec:
    classes: frozenset[str] = frozenset()
    callables: frozenset[str] = frozenset()
    constants: Mapping[str, Any] = field(default_factory=dict)
    predicates: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    # When True, any PascalCase attribute returns a lazy class without an explicit roster.
    dynamic_classes: bool = False
    # If set, this module is deferred only while ``defer_while_unloaded`` is not materialized or materializing.
    defer_while_unloaded: str | None = None
    # Distribution name whose installed version answers ``module.__version__`` without materializing the module.
    version_dist: str | None = None


_lock = threading.RLock()
_installed = False
_finder: _LazyImportFinder | None = None
_orig_packages_distributions: Callable[[], dict[str, list[str]]] | None = None
_pkg_dist_cache_key: tuple[str, ...] | None = None
_pkg_dist_cache_value: dict[str, list[str]] | None = None
_materialized: set[str] = set()
_materializing: set[str] = set()
_proxy_modules: dict[str, _LazyProxyModule] = {}
_lazy_class_cache: dict[tuple[str, str], _LazyClassMeta] = {}
_lazy_callable_cache: dict[tuple[str, str], _LazyCallable] = {}
_post_import_hooks: dict[str, list[Callable[[types.ModuleType], None]]] = {}
_fired_hooks: set[tuple[str, int]] = set()


def _is_materialized(module_name: str) -> bool:
    return module_name in _materialized


def _peft_is_active() -> bool:
    return "peft" in _materialized or "peft" in _materializing


def _materialize_module(module_name: str) -> types.ModuleType:
    """Load ``module_name`` eagerly in place (preserving object identity for existing references) and return it."""
    with _lock:
        if module_name in _materialized:
            return sys.modules[module_name]
        if module_name in _materializing:
            return sys.modules[module_name]

        # If a child package triggers materialization while its parent is still a proxy, load the parent first.
        if "." in module_name:
            parent_name = module_name.rpartition(".")[0]
            if (
                parent_name in _proxy_modules
                and parent_name not in _materialized
                and parent_name not in _materializing
            ):
                _materialize_module(parent_name)
                if module_name in _materialized or _module_is_loaded(module_name):
                    _materialized.add(module_name)
                    return sys.modules[module_name]

        _materializing.add(module_name)
        proxy = _proxy_modules.get(module_name)
        try:
            # When ``peft`` materializes, drop any pending proxy entries for core PEFT internals first.
            if module_name == "peft":
                for sub in list(_PEFT_DEFERRED_WHILE_UNLOADED):
                    if sub in _proxy_modules and sub not in _materialized:
                        _proxy_modules.pop(sub, None)
                        if isinstance(sys.modules.get(sub), _LazyProxyModule):
                            sys.modules.pop(sub, None)

            spec = _find_real_spec(module_name)
            if spec is None or spec.loader is None:
                raise ModuleNotFoundError(f"No module named {module_name!r}", name=module_name)

            if proxy is not None and sys.modules.get(module_name) is proxy:
                custom = spec.loader.create_module(spec)
                if custom is None:
                    # Restore plain ModuleType in place so existing bindings point to the real module with no overhead.
                    object.__setattr__(proxy, "__class__", types.ModuleType)
                    proxy.__dict__.pop("_lazy_spec", None)
                    proxy.__spec__ = spec
                    proxy.__loader__ = spec.loader
                    proxy.__file__ = spec.origin
                    proxy.__package__ = spec.parent
                    proxy.__cached__ = spec.cached
                    if spec.submodule_search_locations is not None:
                        proxy.__path__ = spec.submodule_search_locations
                    spec.loader.exec_module(proxy)
                    _materialized.add(module_name)
                    _proxy_modules.pop(module_name, None)
                    _run_post_import_hooks(module_name, proxy)
                    return proxy
                # Custom module object (e.g. C extension): load via spec and mirror into proxy dict.
                sys.modules[module_name] = custom
                custom.__spec__ = spec
                custom.__loader__ = spec.loader
                custom.__file__ = spec.origin
                custom.__package__ = spec.parent
                spec.loader.exec_module(custom)
                object.__setattr__(proxy, "__class__", types.ModuleType)
                proxy.__dict__.clear()
                proxy.__dict__.update(custom.__dict__)
                _materialized.add(module_name)
                _proxy_modules.pop(module_name, None)
                _run_post_import_hooks(module_name, custom)
                return custom

            module = importlib.import_module(module_name)
            _materialized.add(module_name)
            _proxy_modules.pop(module_name, None)
            _run_post_import_hooks(module_name, module)
            return module
        except BaseException:
            if proxy is not None and sys.modules.get(module_name) is proxy:
                sys.modules.pop(module_name, None)
                _proxy_modules.pop(module_name, None)
            raise
        finally:
            _materializing.discard(module_name)


def _find_real_spec(fullname: str, path: Any = None) -> importlib.machinery.ModuleSpec | None:
    """Resolve ``fullname`` through ``sys.meta_path`` skipping our own finder."""
    if path is None and "." in fullname:
        parent_name = fullname.rpartition(".")[0]
        parent = sys.modules.get(parent_name)
        if parent is not None:
            path = getattr(parent, "__path__", None)
    for meta_finder in list(sys.meta_path):
        if meta_finder is _finder:
            continue
        find_spec = getattr(meta_finder, "find_spec", None)
        if find_spec is None:
            continue
        spec = find_spec(fullname, path, None)
        if spec is not None:
            return spec
    return None


def _run_post_import_hooks(module_name: str, module: types.ModuleType) -> None:
    hooks = _post_import_hooks.get(module_name)
    if not hooks:
        return
    for hook in list(hooks):
        key = (module_name, id(hook))
        if key not in _fired_hooks:
            _fired_hooks.add(key)
            hook(module)


class _LazyClassMeta(type):
    """Metaclass for a deferred class symbol: O(1) sound ``isinstance``/``issubclass`` before load,
    transparent materialization on instantiation, subclassing, or attribute access."""

    _lazy_module_name: str
    _lazy_attr_name: str
    _lazy_resolved: Any

    def __new__(
        mcls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        **kwargs: Any,
    ) -> Any:
        if any(isinstance(base, _LazyClassMeta) for base in bases):
            resolved_bases = tuple(base._resolve() if isinstance(base, _LazyClassMeta) else base for base in bases)
            real_meta: type = type
            for base in resolved_bases:
                base_meta = type(base)
                if issubclass(base_meta, real_meta):
                    real_meta = base_meta
            return real_meta(name, resolved_bases, namespace, **kwargs)
        return super().__new__(mcls, name, bases, namespace)

    def _resolve(cls) -> Any:
        resolved = type.__getattribute__(cls, "_lazy_resolved")
        if resolved is None:
            mod = _materialize_module(type.__getattribute__(cls, "_lazy_module_name"))
            resolved = getattr(mod, type.__getattribute__(cls, "_lazy_attr_name"))
            type.__setattr__(cls, "_lazy_resolved", resolved)
        return resolved

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        return cls._resolve()(*args, **kwargs)

    def __instancecheck__(cls, instance: Any) -> bool:
        mod_name = type.__getattribute__(cls, "_lazy_module_name")
        if not _is_materialized(mod_name):
            return False
        return isinstance(instance, cls._resolve())

    def __subclasscheck__(cls, subclass: type) -> bool:
        if subclass is cls:
            return True
        mod_name = type.__getattribute__(cls, "_lazy_module_name")
        if not _is_materialized(mod_name):
            return False
        if isinstance(subclass, _LazyClassMeta):
            if not _is_materialized(type.__getattribute__(subclass, "_lazy_module_name")):
                return False
            subclass = subclass._resolve()
        return issubclass(subclass, cls._resolve())

    def __mro_entries__(cls, bases: tuple[Any, ...]) -> tuple[Any, ...]:
        return (cls._resolve(),)

    def __iter__(cls) -> Any:
        return iter(cls._resolve())

    def __getattr__(cls, attr: str) -> Any:
        if attr in _SAFE_INTROSPECTION_ATTRS:
            raise AttributeError(attr)
        return getattr(cls._resolve(), attr)

    def __repr__(cls) -> str:
        mod_name = type.__getattribute__(cls, "_lazy_module_name")
        attr_name = type.__getattribute__(cls, "_lazy_attr_name")
        return f"<lazy class '{mod_name}.{attr_name}'>"


def _get_lazy_class(module_name: str, attr_name: str) -> _LazyClassMeta:
    key = (module_name, attr_name)
    cls = _lazy_class_cache.get(key)
    if cls is None:
        cls = _LazyClassMeta(
            attr_name,
            (),
            {
                "__module__": module_name,
                "_lazy_module_name": module_name,
                "_lazy_attr_name": attr_name,
                "_lazy_resolved": None,
            },
        )
        _lazy_class_cache[key] = cls
    return cls


class _LazyCallable:
    """Deferred function/callable proxy: materializes its defining module on first call or attribute lookup."""

    def __init__(self, module_name: str, attr_name: str) -> None:
        self._module_name = module_name
        self._attr_name = attr_name
        self._resolved: Any = None
        self._unwrapped_types: set[int] = set()
        self.__name__ = attr_name
        self.__qualname__ = attr_name
        self.__module__ = module_name

    def _resolve(self) -> Any:
        if self._resolved is None:
            mod = _materialize_module(self._module_name)
            self._resolved = getattr(mod, self._attr_name)
        return self._resolved

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._resolve()(*args, **kwargs)

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is None:
            return self
        resolved = self._resolve()
        if objtype is not None and id(objtype) not in self._unwrapped_types:
            self._unwrapped_types.add(id(objtype))
            for cls in objtype.__mro__:
                for slot, val in cls.__dict__.items():
                    if val is self:
                        with contextlib.suppress(AttributeError, TypeError):
                            setattr(cls, slot, resolved)
                        break
        return resolved.__get__(obj, objtype)

    def __getattr__(self, attr: str) -> Any:
        if attr in _SAFE_INTROSPECTION_ATTRS:
            raise AttributeError(attr)
        return getattr(self._resolve(), attr)

    def __repr__(self) -> str:
        return f"<lazy callable '{self._module_name}.{self._attr_name}'>"


def _get_lazy_callable(module_name: str, attr_name: str) -> _LazyCallable:
    key = (module_name, attr_name)
    fn = _lazy_callable_cache.get(key)
    if fn is None:
        fn = _LazyCallable(module_name, attr_name)
        _lazy_callable_cache[key] = fn
    return fn


class _LazyMapping(Mapping[Any, Any]):
    """Deferred read-only mapping proxy: materializes its defining module on first lookup or iteration."""

    def __init__(self, module_name: str, attr_name: str) -> None:
        self._module_name = module_name
        self._attr_name = attr_name
        self._resolved: Mapping[Any, Any] | None = None

    def _resolve(self) -> Mapping[Any, Any]:
        if self._resolved is None:
            mod = _materialize_module(self._module_name)
            self._resolved = getattr(mod, self._attr_name)
        return self._resolved

    def __getitem__(self, key: Any) -> Any:
        return self._resolve()[key]

    def __iter__(self) -> Any:
        return iter(self._resolve())

    def __len__(self) -> int:
        return len(self._resolve())

    def __contains__(self, key: object) -> bool:
        return key in self._resolve()

    def __repr__(self) -> str:
        return f"<lazy mapping '{self._module_name}.{self._attr_name}'>"


class _LazyProxyModule(types.ModuleType):
    """Module placeholder serving allowlisted deferred symbols without executing the real module."""

    def __init__(self, name: str, spec: _ModuleSpec) -> None:
        super().__init__(name)
        object.__setattr__(self, "_lazy_spec", spec)

    def __getattr__(self, attr: str) -> Any:
        if attr in _SAFE_INTROSPECTION_ATTRS:
            raise AttributeError(attr)
        name = object.__getattribute__(self, "__name__")
        spec: _ModuleSpec = object.__getattribute__(self, "_lazy_spec")
        if attr in spec.constants:
            return spec.constants[attr]
        if attr == "__version__" and spec.version_dist is not None:
            try:
                return importlib_metadata.version(spec.version_dist)
            except importlib_metadata.PackageNotFoundError:
                pass
        if attr in spec.predicates:
            return spec.predicates[attr]
        if attr in spec.classes:
            return _get_lazy_class(name, attr)
        if attr in spec.callables:
            return _get_lazy_callable(name, attr)
        if spec.dynamic_classes and attr[:1].isupper():
            return _get_lazy_class(name, attr)
        mod = _materialize_module(name)
        return getattr(mod, attr)

    def __setattr__(self, attr: str, value: Any) -> None:
        if attr in (
            "__class__",
            "__spec__",
            "__loader__",
            "__file__",
            "__package__",
            "__path__",
            "__cached__",
            "_lazy_spec",
        ):
            object.__setattr__(self, attr, value)
            return
        name = object.__getattribute__(self, "__name__")
        if name in _materializing:
            object.__setattr__(self, attr, value)
            return
        # CPython attaches newly imported submodules onto their parent package via setattr; keep the parent deferred.
        if isinstance(value, types.ModuleType) and getattr(value, "__name__", "") == f"{name}.{attr}":
            object.__setattr__(self, attr, value)
            return
        mod = _materialize_module(name)
        setattr(mod, attr, value)


# --- Sound pre-load predicates (avoid materializing when the answer is provably trivial) ---


def _lazy_find_ulysses_model(model: Any) -> Any:
    if not _is_materialized("halo.distributed.context_parallel.ulysses_model"):
        return None
    return sys.modules["halo.distributed.context_parallel.ulysses_model"].find_ulysses_model(model)


def _lazy_has_adapter_layers(model: Any) -> bool:
    if not _peft_is_active() and not _is_materialized("halo.models.peft_adapters"):
        return False
    return _materialize_module("halo.models.peft_adapters").has_adapter_layers(model)


def _lazy_tuner_adapter_param_ids(model: Any) -> set[int]:
    if not _peft_is_active() and not _is_materialized("halo.models.peft_adapters"):
        return set()
    return _materialize_module("halo.models.peft_adapters").tuner_adapter_param_ids(model)


def _lazy_lora_fold_targets(model: Any) -> dict[int, list[Any]]:
    if not _peft_is_active() and not _is_materialized("halo.models.peft_adapters"):
        return {}
    return _materialize_module("halo.models.peft_adapters").lora_fold_targets(model)


def _lazy_lora_adapted_tied_embeddings(model: Any) -> dict[str, str]:
    if not _peft_is_active() and not _is_materialized("halo.models.peft_adapters"):
        return {}
    return _materialize_module("halo.models.peft_adapters").lora_adapted_tied_embeddings(model)


def _lazy_adapted_tied_embeddings(model: Any) -> dict[str, str]:
    if not _peft_is_active() and not _is_materialized("halo.models.peft_adapters"):
        return {}
    return _materialize_module("halo.models.peft_adapters").adapted_tied_embeddings(model)


def _config_has_model_type(config: Any, needle: str) -> bool:
    if config is None:
        return False
    model_type = getattr(config, "model_type", None) or ""
    if needle in str(model_type):
        return True
    get_text = getattr(config, "get_text_config", None)
    if callable(get_text):
        text_cfg = get_text()
        if text_cfg is not None and needle in str(getattr(text_cfg, "model_type", None) or ""):
            return True
    text_cfg = getattr(config, "text_config", None)
    return text_cfg is not None and needle in str(getattr(text_cfg, "model_type", None) or "")


def _lazy_verify_qwen4_exp_patched(model: Any) -> None:
    if not _is_materialized("halo.models.families.qwen4_exp.forwards") and not _config_has_model_type(
        getattr(model, "config", None), "qwen4_exp"
    ):
        return
    _materialize_module("halo.models.families.qwen4_exp.forwards").verify_qwen4_exp_patched(model)


def _lazy_warm_inkling2_relative_flex_kernels(model: Any, *, dtype: Any, device: Any = None) -> None:
    if not _is_materialized("halo.models.attention.inkling2_relative_flex"):
        uses_flex = any(
            getattr(getattr(module, "config", None), "_attn_implementation", None) == "inkling2_relative_flex"
            for module in model.modules()
        )
        if not uses_flex:
            return
    _materialize_module("halo.models.attention.inkling2_relative_flex").warm_inkling2_relative_flex_kernels(
        model, dtype=dtype, device=device
    )


def _module_is_loaded(module_name: str) -> bool:
    mod = sys.modules.get(module_name)
    return mod is not None and not isinstance(mod, _LazyProxyModule)


def _lazy_dispatch_bnb_8bit(target: Any, adapter_name: str, **kwargs: Any) -> Any:
    if not _module_is_loaded("bitsandbytes"):
        return None
    return _materialize_module("peft.tuners.lora.bnb").dispatch_bnb_8bit(target, adapter_name, **kwargs)


def _lazy_dispatch_bnb_4bit(target: Any, adapter_name: str, **kwargs: Any) -> Any:
    if not _module_is_loaded("bitsandbytes"):
        return None
    return _materialize_module("peft.tuners.lora.bnb").dispatch_bnb_4bit(target, adapter_name, **kwargs)


def _lazy_dispatch_torchao(target: Any, adapter_name: str, **kwargs: Any) -> Any:
    if not _module_is_loaded("torchao"):
        return None
    return _materialize_module("peft.tuners.lora.torchao").dispatch_torchao(target, adapter_name, **kwargs)


def _lazy_flex_sliding_enabled() -> bool:
    if _is_materialized("halo.models.attention.sdpa_flex_sliding"):
        return sys.modules["halo.models.attention.sdpa_flex_sliding"].flex_sliding_enabled()
    return importlib.import_module("halo.env").env_flag("HALO_FLEX_SLIDING", True)


def _lazy_resolve_flex_sliding_attn_implementation(model_config: Any, attn_implementation: str) -> str:
    if not _is_materialized("halo.models.attention.sdpa_flex_sliding") and (
        attn_implementation != "sdpa"
        or not _lazy_flex_sliding_enabled()
        or _config_has_model_type(model_config, "inkling2")
    ):
        return attn_implementation
    return _materialize_module("halo.models.attention.sdpa_flex_sliding").resolve_flex_sliding_attn_implementation(
        model_config, attn_implementation
    )


def _lazy_warm_flex_sliding_kernels(model: Any, *, dtype: Any, device: Any = None) -> None:
    if (
        not _is_materialized("halo.models.attention.sdpa_flex_sliding")
        and getattr(getattr(model, "config", None), "_attn_implementation", None) != "sdpa_flex_sliding"
    ):
        return
    _materialize_module("halo.models.attention.sdpa_flex_sliding").warm_flex_sliding_kernels(
        model, dtype=dtype, device=device
    )


def _lazy_reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    if not _is_materialized("halo.models.attention.sdpa_flex_sliding"):
        return
    sys.modules["halo.models.attention.sdpa_flex_sliding"].reject_full_determinism_after_warmup(full_determinism)


def _on_fla_import(_mod: types.ModuleType) -> None:
    _materialize_module("halo.kernels.fla_launch").apply_fla_launch_options()


def _lazy_apply_fla_launch_options() -> None:
    if _is_materialized("halo.kernels.fla_launch") or _module_is_loaded("fla"):
        _materialize_module("halo.kernels.fla_launch").apply_fla_launch_options()
        return
    if importlib.import_module("halo.env").env_flag("HALO_FLA_L2NORM_FIXED_NB", False):
        _materialize_module("halo.kernels.fla_launch").apply_fla_launch_options()
        return
    register_post_import_hook("fla", _on_fla_import)


def _lazy_warm_fla_l2norm(model: Any) -> None:
    if not _is_materialized("halo.kernels.fla_launch") and not importlib.import_module("halo.env").env_flag(
        "HALO_FLA_L2NORM_FIXED_NB", False
    ):
        return
    _materialize_module("halo.kernels.fla_launch").warm_fla_l2norm(model)


def _lazy_apply_hyper_connection_patches(model_config: Any) -> None:
    if (
        not _is_materialized("halo.models.hyper_connections")
        and not _config_has_model_type(model_config, "glm5_next")
        and not _config_has_model_type(model_config, "deepseek_v4")
    ):
        return
    _materialize_module("halo.models.hyper_connections").apply_hyper_connection_patches(model_config)


def _lazy_warm_masked_matmul_kernels(model: Any, *, dtype: Any, device: Any = None) -> None:
    if not _is_materialized("halo.models.attention.masked_matmul"):
        return
    sys.modules["halo.models.attention.masked_matmul"].warm_masked_matmul_kernels(model, dtype=dtype, device=device)


_pending_dynamo_allow_in_graph: list[Any] = []


def _replay_dynamo_registrations(dynamo_mod: types.ModuleType) -> None:
    if not _pending_dynamo_allow_in_graph:
        return
    pending = list(_pending_dynamo_allow_in_graph)
    _pending_dynamo_allow_in_graph.clear()
    for fn in pending:
        dynamo_mod.allow_in_graph(fn)


def _lazy_dynamo_allow_in_graph(fn: Any) -> Any:
    if _is_materialized("torch._dynamo"):
        return sys.modules["torch._dynamo"].allow_in_graph(fn)
    if isinstance(fn, (list, tuple)):
        return [_lazy_dynamo_allow_in_graph(x) for x in fn]
    if not callable(fn):
        raise AssertionError("allow_in_graph expects a callable")
    _pending_dynamo_allow_in_graph.append(fn)
    register_post_import_hook("torch._dynamo", _replay_dynamo_registrations)
    return fn


def _lazy_dynamo_assume_constant_result(fn: Any) -> Any:
    if _is_materialized("torch._dynamo"):
        return sys.modules["torch._dynamo"].assume_constant_result(fn)
    fn._dynamo_marked_constant = True
    return fn


def _lazy_dynamo_is_compiling() -> bool:
    if not _is_materialized("torch._dynamo"):
        return False
    return bool(sys.modules["torch._dynamo"].is_compiling())


def _lazy_fused_loss_applied(model_config: Any) -> bool:
    return bool((getattr(model_config, "_halo_liger_applied_config", None) or {}).get("fused_linear_cross_entropy"))


def _lazy_warm_fused_dequant_kernels(banks: Any) -> None:
    if _is_materialized("halo.kernels.lowp.frozen_bank"):
        sys.modules["halo.kernels.lowp.frozen_bank"].warm_fused_dequant_kernels(banks)
        return
    bank_list = list(banks)
    if not bank_list:
        return
    _materialize_module("halo.kernels.lowp.frozen_bank").warm_fused_dequant_kernels(bank_list)


def _lazy_gptoss_fast_path_enabled() -> bool:
    if _is_materialized("halo.models.families.gpt_oss"):
        return sys.modules["halo.models.families.gpt_oss"].gptoss_fast_path_enabled()
    return importlib.import_module("halo.env").env_flag("HALO_GPTOSS_FAST_PATH", False)


def _lazy_gptoss_fused_aux_loss_enabled() -> bool:
    if _is_materialized("halo.models.families.gpt_oss"):
        return sys.modules["halo.models.families.gpt_oss"].gptoss_fused_aux_loss_enabled()
    return importlib.import_module("halo.env").env_flag("HALO_GPTOSS_FUSED_AUX_LOSS", False)


def _lazy_install_gptoss_fused_aux_loss() -> bool:
    if not _is_materialized("halo.models.families.gpt_oss") and not _lazy_gptoss_fused_aux_loss_enabled():
        return False
    return _materialize_module("halo.models.families.gpt_oss").install_gptoss_fused_aux_loss()


def _lazy_apply_gptoss_patches() -> bool:
    if (
        not _is_materialized("halo.models.families.gpt_oss")
        and not _lazy_gptoss_fast_path_enabled()
        and not _lazy_gptoss_fused_aux_loss_enabled()
    ):
        return False
    return _materialize_module("halo.models.families.gpt_oss").apply_gptoss_patches()


def _lazy_consume_fast_moe_counts(base: Any, output: Any) -> Any:
    if not _is_materialized("halo.models.families.gpt_oss"):
        return getattr(base, "_halo_fast_moe_counts", None)
    return sys.modules["halo.models.families.gpt_oss"].consume_fast_moe_counts(base, output)


def _build_lazy_specs() -> dict[str, _ModuleSpec]:
    specs: dict[str, _ModuleSpec] = {
        # Unused logging / dataframe frameworks
        "clearml": _ModuleSpec(classes=frozenset({"Task"})),
        "wandb": _ModuleSpec(constants={"run": None}),
        "pandas": _ModuleSpec(classes=frozenset({"DataFrame", "Series", "Index"}), version_dist="pandas"),
        "rich": _ModuleSpec(),
        "rich.console": _ModuleSpec(classes=frozenset({"Console"})),
        "rich.panel": _ModuleSpec(classes=frozenset({"Panel"})),
        "rich.table": _ModuleSpec(classes=frozenset({"Table"})),
        "rich.text": _ModuleSpec(classes=frozenset({"Text"})),
        # Unused CLI / cloud / quantization / continuous-batching / dynamo / Liger-model third-party chains
        "accelerate.commands.config": _ModuleSpec(
            callables=frozenset(
                {"config_command_parser", "default_command_parser", "update_command_parser", "load_config_from_file"}
            )
        ),
        "accelerate.commands.config.default": _ModuleSpec(callables=frozenset({"write_basic_config"})),
        "accelerate.commands.config.sagemaker": _ModuleSpec(
            callables=frozenset({"get_sagemaker_input", "_create_iam_role_for_sagemaker", "_get_iam_role_arn"})
        ),
        "httpx._main": _ModuleSpec(callables=frozenset({"main"})),
        "liger_kernel.transformers.auto_model": _ModuleSpec(
            constants={
                "MODEL_TYPE_TO_APPLY_LIGER_FN": _LazyMapping(
                    "liger_kernel.transformers.auto_model", "MODEL_TYPE_TO_APPLY_LIGER_FN"
                )
            },
            dynamic_classes=True,
        ),
        "transformers.integrations.bitsandbytes": _ModuleSpec(
            classes=frozenset({"Bnb4bitDeserialize", "Bnb4bitQuantize", "Bnb8bitDeserialize", "Bnb8bitQuantize"}),
            callables=frozenset(
                {
                    "replace_with_bnb_linear",
                    "get_keys_to_not_convert",
                    "set_module_quantized_tensor_to_device",
                    "validate_bnb_backend_availability",
                }
            ),
        ),
        "pyarrow.dataset": _ModuleSpec(classes=frozenset({"Expression", "ParquetFragmentScanOptions"})),
        "transformers.generation.continuous_batching.cache": _ModuleSpec(
            classes=frozenset({"PagedAttentionCache"}),
            callables=frozenset({"group_layers_by_attn_type"}),
            constants={
                "ATTN_TYPE_TO_ALLOCATOR": _LazyMapping(
                    "transformers.generation.continuous_batching.cache", "ATTN_TYPE_TO_ALLOCATOR"
                )
            },
        ),
        "transformers.generation.continuous_batching.initialization": _ModuleSpec(
            callables=frozenset({"resolve_continuous_batching_config", "update_cb_config_after_cache_creation"}),
        ),
        "transformers.generation.continuous_batching.model_runner": _ModuleSpec(
            classes=frozenset({"ModelRunner"}),
        ),
        "transformers.integrations.flex_attention": _ModuleSpec(
            classes=frozenset({"WrappedFlexAttention"}),
            callables=frozenset({"flex_attention", "flex_attention_forward", "make_flex_block_causal_mask"}),
        ),
        "transformers.integrations.deepgemm": _ModuleSpec(
            callables=frozenset({"deepgemm_bf16_experts_forward", "deepgemm_fp8_experts_forward"}),
        ),
        "transformers.integrations.sonicmoe": _ModuleSpec(
            callables=frozenset({"sonicmoe_experts_forward"}),
        ),
        "torch.nn.attention.flex_attention": _ModuleSpec(
            classes=frozenset({"BlockMask"}),
            callables=frozenset({"create_block_mask"}),
        ),
        "transformers.integrations.finegrained_fp8": _ModuleSpec(
            constants={
                "ALL_FP8_EXPERTS_FUNCTIONS": _LazyMapping(
                    "transformers.integrations.finegrained_fp8", "ALL_FP8_EXPERTS_FUNCTIONS"
                )
            },
            classes=frozenset({"FP8Experts", "FP8Linear", "Fp8Quantize", "Fp8Dequantize"}),
            callables=frozenset({"replace_with_fp8_embedding", "replace_with_fp8_linear"}),
        ),
        "torch._dynamo": _ModuleSpec(
            predicates={
                "allow_in_graph": _lazy_dynamo_allow_in_graph,
                "assume_constant_result": _lazy_dynamo_assume_constant_result,
                "is_compiling": _lazy_dynamo_is_compiling,
            }
        ),
        "torch._dynamo.utils": _ModuleSpec(callables=frozenset({"is_compile_supported"})),
        "torch._dynamo._trace_wrapped_higher_order_op": _ModuleSpec(classes=frozenset({"TransformGetItemToIndex"})),
        # PEFT: completely deferred on full fine-tuning; auto + non-LoRA tuners + quantized LoRA stay deferred on LoRA
        "peft": _ModuleSpec(
            classes=frozenset(
                {
                    "PeftModel",
                    "PeftMixedModel",
                    "PeftConfig",
                    "LoraConfig",
                    "PeftType",
                    "TaskType",
                    "PromptLearningConfig",
                    "AutoPeftModel",
                    "AutoPeftModelForCausalLM",
                    "PeftModelForCausalLM",
                }
            ),
            callables=frozenset(
                {
                    "get_peft_model",
                    "get_peft_config",
                    "prepare_model_for_kbit_training",
                    "inject_adapter_in_model",
                }
            ),
        ),
        "peft.auto": _ModuleSpec(
            constants={
                "MODEL_TYPE_TO_PEFT_MODEL_MAPPING": _LazyMapping("peft.auto", "MODEL_TYPE_TO_PEFT_MODEL_MAPPING")
            },
            dynamic_classes=True,
        ),
        "peft.tuners.cartridge.utils": _ModuleSpec(
            callables=frozenset(
                {
                    "compose_cartridge_adapters",
                    "initialize_kv_prefix_from_past_key_values",
                    "initialize_kv_prefix_from_text",
                    "prompt_embeddings_from_past_key_values",
                }
            )
        ),
        "peft.tuners": _ModuleSpec(defer_while_unloaded="peft"),
        "peft.tuners.lora": _ModuleSpec(defer_while_unloaded="peft"),
        "peft.tuners.lora.layer": _ModuleSpec(
            classes=frozenset({"Linear", "LoraLayer"}),
            defer_while_unloaded="peft",
        ),
        "peft.tuners.lora.bnb": _ModuleSpec(
            classes=frozenset({"Linear8bitLt", "Linear4bit"}),
            predicates={
                "dispatch_bnb_8bit": _lazy_dispatch_bnb_8bit,
                "dispatch_bnb_4bit": _lazy_dispatch_bnb_4bit,
            },
        ),
        "peft.tuners.lora.torchao": _ModuleSpec(predicates={"dispatch_torchao": _lazy_dispatch_torchao}),
        "peft.tuners.tuners_utils": _ModuleSpec(
            classes=frozenset({"BaseTunerLayer", "BaseTuner"}),
            callables=frozenset(
                {"set_requires_grad", "_maybe_include_all_linear_layers", "check_target_module_exists"}
            ),
            defer_while_unloaded="peft",
        ),
        "peft.utils": _ModuleSpec(
            classes=frozenset({"ModulesToSaveWrapper", "AuxiliaryTrainingWrapper", "PeftType", "TaskType"}),
            callables=frozenset({"get_peft_model_state_dict", "set_peft_model_state_dict"}),
            defer_while_unloaded="peft",
        ),
        "peft.utils.constants": _ModuleSpec(
            constants={"INCLUDE_LINEAR_LAYERS_SHORTHAND": "all-linear"},
            defer_while_unloaded="peft",
        ),
        "peft.utils.other": _ModuleSpec(
            classes=frozenset({"AuxiliaryTrainingWrapper", "ModulesToSaveWrapper"}),
            defer_while_unloaded="peft",
        ),
        "peft.utils.transformers_weight_conversion": _ModuleSpec(
            callables=frozenset({"convert_peft_config_for_transformers"}),
            defer_while_unloaded="peft",
        ),
        # Shared Halo modules that drag unused parallelism / family / S3 / weight-sync stacks into every SFT launch
        "halo.distributed.context_parallel.families": _ModuleSpec(
            constants={
                "ULYSSES_ATTENTION_MAP": _LazyMapping(
                    "halo.distributed.context_parallel.families", "ULYSSES_ATTENTION_MAP"
                ),
                "ULYSSES_GATED_DELTA_MAP": _LazyMapping(
                    "halo.distributed.context_parallel.families", "ULYSSES_GATED_DELTA_MAP"
                ),
            }
        ),
        "halo.distributed.context_parallel.ulysses_model": _ModuleSpec(
            classes=frozenset({"UlyssesModel"}),
            predicates={"find_ulysses_model": _lazy_find_ulysses_model},
        ),
        "halo.distributed.pipeline_parallel.runner": _ModuleSpec(
            classes=frozenset({"PipelineRunner"}),
            callables=frozenset({"resolve_batch_pad_values", "resolve_microbatch_count"}),
            constants={
                "PP_BATCH_PAD_VALUES": _LazyMapping("halo.distributed.pipeline_parallel.runner", "PP_BATCH_PAD_VALUES")
            },
        ),
        "halo.distributed.pipeline_parallel.stage": _ModuleSpec(
            classes=frozenset({"PipelineStageModule", "StageLayout"}),
            callables=frozenset(
                {
                    "build_pipeline_stage",
                    "reject_reentrant_checkpointing",
                    "slice_backbone_to_stage",
                    "rebase_layer_index",
                }
            ),
            constants={"PP_STAGE_PARTITION_ATTR": "_pp_stage_partition"},
        ),
        "halo.kernels.fla_launch": _ModuleSpec(
            callables=frozenset({"patch_fla_l2norm_nb", "triton_autotuner", "uses_fla_l2norm_fixed_nb"}),
            predicates={
                "apply_fla_launch_options": _lazy_apply_fla_launch_options,
                "warm_fla_l2norm": _lazy_warm_fla_l2norm,
            },
        ),
        "halo.kernels.gated_delta_backward": _ModuleSpec(
            callables=frozenset(
                {"uses_torch_gated_backward", "register_torch_gated_backward", "chunk_bwd_dqkwg_torch"}
            )
        ),
        "halo.kernels.lowp.deepgemm": _ModuleSpec(
            callables=frozenset(
                {
                    "deepgemm_available",
                    "deepgemm_grouped_gemm",
                    "warm_fp8_wgrad",
                    "verify_deepgemm",
                    "verify_finite_mxfp4_weights",
                }
            )
        ),
        "halo.kernels.lowp.frozen_bank": _ModuleSpec(
            classes=frozenset({"FrozenExpertBank"}),
            callables=frozenset({"build_frozen_banks", "frozen_bank_grouped_mm"}),
            predicates={"warm_fused_dequant_kernels": _lazy_warm_fused_dequant_kernels},
        ),
        "halo.kernels.lowp.linear": _ModuleSpec(
            classes=frozenset({"LowPrecisionLinear"}),
            callables=frozenset({"lowp_linear"}),
            constants={"DENSE_CONTRACTION_AXIS": -1},
        ),
        "halo.kernels.lowp.quantization": _ModuleSpec(
            classes=frozenset({"BlockScaledTensor", "WeightVersionCache"}),
            callables=frozenset(
                {
                    "cached_fake_quant",
                    "fake_quant",
                    "dequantize",
                    "quantize",
                    "quantize_mxfp4",
                    "quantize_mxfp8",
                    "quantize_nvfp4",
                }
            ),
            constants={
                "E4M3_MAX": 448.0,
                "E2M1_MAX": 6.0,
                "E8M0_BIAS": 127,
                "E8M0_NAN": 255,
                "FORMAT_BLOCK_SIZE": _LazyMapping("halo.kernels.lowp.quantization", "FORMAT_BLOCK_SIZE"),
                "QUANTIZERS": _LazyMapping("halo.kernels.lowp.quantization", "QUANTIZERS"),
            },
        ),
        "halo.model_loading.liger.cross_entropy": _ModuleSpec(
            classes=frozenset({"FusedHeadLossUnavailable"}),
            callables=frozenset(
                {
                    "head_token_ce_sum",
                    "patch_loss_utils_cross_entropy",
                    "build_lce_forward",
                    "fused_head_loss",
                    "install_supervised_rows_loss",
                    "precomputed_supervised_rows",
                }
            ),
        ),
        "halo.model_loading.liger.dispatch": _ModuleSpec(
            constants={
                "LIGER_APPLIED_CONFIG_ATTR": "_halo_liger_applied_config",
                "LIGER_CP_FUSED_LOSS_ATTR": "_halo_liger_cp_fused_loss",
            },
            callables=frozenset(
                {
                    "apply_liger_kernel",
                    "finalize_liger_after_direct_load",
                    "sanitize_liger_config",
                    "trl_reapplication_config",
                    "warn_if_flce_unreachable",
                }
            ),
            predicates={"fused_loss_applied": _lazy_fused_loss_applied},
        ),
        "halo.models.attention.inkling2_relative_flex": _ModuleSpec(
            constants={"INKLING2_RELATIVE_FLEX": "inkling2_relative_flex"},
            callables=frozenset(
                {
                    "register_inkling2_relative_flex",
                    "inkling2_relative_flex_attention",
                    "inkling2_relative_flex_mask",
                }
            ),
            predicates={"warm_inkling2_relative_flex_kernels": _lazy_warm_inkling2_relative_flex_kernels},
        ),
        "halo.models.attention.sdpa_flex_sliding": _ModuleSpec(
            constants={"SDPA_FLEX_SLIDING": "sdpa_flex_sliding"},
            callables=frozenset({"register_flex_sliding_attention", "flex_attention_calls"}),
            predicates={
                "flex_sliding_enabled": _lazy_flex_sliding_enabled,
                "resolve_flex_sliding_attn_implementation": _lazy_resolve_flex_sliding_attn_implementation,
                "warm_flex_sliding_kernels": _lazy_warm_flex_sliding_kernels,
                "reject_full_determinism_after_warmup": _lazy_reject_full_determinism_after_warmup,
            },
        ),
        "halo.models.attention.tree": _ModuleSpec(
            callables=frozenset(
                {
                    "install_tree_attention",
                    "reject_unsupported_tree_attention",
                    "resolve_tree_full_form",
                    "resolve_tree_plan_options",
                    "warm_tree_kernels",
                }
            )
        ),
        "halo.weight_sync.registry": _ModuleSpec(
            callables=frozenset({"resolve_weight_sync_client", "rollout_backends", "register_weight_sync_client"})
        ),
        "halo.checkpoint.model_card": _ModuleSpec(
            constants={"HUB_TAGS": ("halo",)},
            callables=frozenset({"with_halo_tags", "tag_model_card", "tag_exported_model_card"}),
        ),
        "halo.optimizers.muon": _ModuleSpec(callables=frozenset({"muon_optimizer_from_args"})),
        "halo.optimizers.flash_adamw": _ModuleSpec(callables=frozenset({"flash_adamw_optimizer_from_args"})),
        "halo.optimizers.adamw_bf16": _ModuleSpec(
            classes=frozenset({"AdamWBF16"}),
            callables=frozenset({"adamw_bf16_optimizer_from_args", "get_adamw_bf16_triton_kernels"}),
        ),
        "halo.optimizers.adamw_bf16_multi_tensor": _ModuleSpec(
            classes=frozenset({"MultiTensorStepCache"}),
            callables=frozenset({"install_deferred_clip_grad_norm", "get_adamw_bf16_multi_tensor_triton_kernels"}),
            constants={
                "MULTI_TENSOR_TABLE_SIZE": 1024,
                "LEGACY_MULTI_TENSOR_TABLE_SIZE": 512,
            },
        ),
        "halo.callbacks.gpt_oss_ep_placement": _ModuleSpec(classes=frozenset({"GptOssEPPlacementCallback"})),
        "halo.entrypoints.gpt_oss_step_fast": _ModuleSpec(callables=frozenset({"install_gptoss_step_fast"})),
        "halo.entrypoints.gpt_oss_precompile": _ModuleSpec(
            callables=frozenset({"start_gptoss_async_precompile_from_config", "wait_gptoss_async_precompile"})
        ),
        "halo.entrypoints.smpo_fast_path": _ModuleSpec(
            constants={"SMPO_FAST_PATH_ENV": "HALO_SMPO_FAST_PATH"},
            callables=frozenset({"install_smpo_fast_path", "resolve_smpo_attn_default", "smpo_fast_path_enabled"}),
        ),
        "halo.models.families.gpt_oss": _ModuleSpec(
            constants={
                "GPTOSS_FAST_PATH_ENV": "HALO_GPTOSS_FAST_PATH",
                "FAST_MOE_COUNTS_ATTR": "_halo_fast_moe_counts",
                "GPTOSS_EXPERT_PERM_ATTR": "_halo_gptoss_expert_perm",
                "GPTOSS_COACT_COLLECTOR_ATTR": "_halo_gptoss_coact_collector",
            },
            callables=frozenset({"gptoss_step_all_attended_mask"}),
            predicates={
                "gptoss_fast_path_enabled": _lazy_gptoss_fast_path_enabled,
                "gptoss_fused_aux_loss_enabled": _lazy_gptoss_fused_aux_loss_enabled,
                "install_gptoss_fused_aux_loss": _lazy_install_gptoss_fused_aux_loss,
                "apply_gptoss_patches": _lazy_apply_gptoss_patches,
                "consume_fast_moe_counts": _lazy_consume_fast_moe_counts,
            },
        ),
        "halo.models.peft_adapters": _ModuleSpec(
            constants={"LoraFolds": dict[int, list[Any]]},
            callables=frozenset(
                {"adapter_base_module", "adapter_tensors_replaced", "is_conv_lora_layer", "lora_folded"}
            ),
            predicates={
                "has_adapter_layers": _lazy_has_adapter_layers,
                "tuner_adapter_param_ids": _lazy_tuner_adapter_param_ids,
                "lora_fold_targets": _lazy_lora_fold_targets,
                "lora_adapted_tied_embeddings": _lazy_lora_adapted_tied_embeddings,
                "adapted_tied_embeddings": _lazy_adapted_tied_embeddings,
            },
            defer_while_unloaded="peft",
        ),
        "halo.models.peft_targets": _ModuleSpec(
            callables=frozenset({"lora_target_paths", "reject_lora_targets_hidden_by_cp"}),
            defer_while_unloaded="peft",
        ),
        "halo.data.sources.s3_dataset_store": _ModuleSpec(
            callables=frozenset(
                {
                    "read_json_from_s3",
                    "read_control_json_with_cache",
                    "share_control_files",
                    "download_dataset_tree",
                    "push_dataset",
                    "load_s3_dataset",
                    "load_dataset_from_s3_uri",
                    "push_dataset_to_s3_uri",
                }
            )
        ),
        "halo.data.sources.s3_client": _ModuleSpec(
            classes=frozenset({"S3Client"}),
            callables=frozenset({"default_bucket", "parallel_s3_transfer"}),
        ),
        "halo.models.families.qwen4_exp.forwards": _ModuleSpec(
            callables=frozenset({"apply_qwen4_exp_patches", "document_forwards_installed", "document_padding_mask"}),
            predicates={"verify_qwen4_exp_patched": _lazy_verify_qwen4_exp_patched},
        ),
        "halo.models.families.inkling2": _ModuleSpec(callables=frozenset({"apply_inkling2_patches"})),
        "halo.models.families.nemotron_h": _ModuleSpec(
            callables=frozenset({"apply_nemotron_h_patches", "set_composite_head_accessors"})
        ),
        "halo.models.families.muse_spark": _ModuleSpec(callables=frozenset({"apply_muse_spark_patches"})),
        "halo.models.families.zaya": _ModuleSpec(callables=frozenset({"apply_zaya_patches"})),
        "halo.models.hyper_connections": _ModuleSpec(
            predicates={"apply_hyper_connection_patches": _lazy_apply_hyper_connection_patches}
        ),
        "halo.models.upstream.seq_cls_heads": _ModuleSpec(
            callables=frozenset({"multimodal_sequence_classification_model_types"}),
            dynamic_classes=True,
        ),
        "halo.models.attention.dsa_indexer": _ModuleSpec(callables=frozenset({"patch_glm5_next_indexer"})),
        "halo.models.attention.masked_matmul": _ModuleSpec(
            callables=frozenset({"dsa_matmul_enabled", "install_glm5_next_masked_matmul"}),
            predicates={"warm_masked_matmul_kernels": _lazy_warm_masked_matmul_kernels},
        ),
    }
    for mod_name, fn_names in _TRANSFORMERS_NON_LLM_LOSSES.items():
        specs[mod_name] = _ModuleSpec(callables=frozenset(fn_names))
    for mod_name, cls_names in _TRANSFORMERS_QUANTIZERS.items():
        specs[mod_name] = _ModuleSpec(classes=frozenset(cls_names))
    for mod_name in _LIGER_MODEL_FORWARDS:
        specs[mod_name] = _ModuleSpec(callables=frozenset({"lce_forward"}))
    for mod_name in _PEFT_NON_LORA_TUNERS:
        specs[mod_name] = _ModuleSpec(dynamic_classes=True)
    return specs


_LAZY_SPECS: dict[str, _ModuleSpec] = _build_lazy_specs()


class _LazyProxyLoader(importlib.abc.Loader):
    def __init__(self, spec: _ModuleSpec, real_spec: importlib.machinery.ModuleSpec) -> None:
        self._lazy_spec = spec
        self._real_spec = real_spec

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        module = _LazyProxyModule(spec.name, self._lazy_spec)
        module.__file__ = self._real_spec.origin
        module.__package__ = self._real_spec.parent
        if self._real_spec.submodule_search_locations is not None:
            module.__path__ = self._real_spec.submodule_search_locations
        _proxy_modules[spec.name] = module
        return module

    def exec_module(self, module: types.ModuleType) -> None:
        return None


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, real_loader: importlib.abc.Loader, module_name: str) -> None:
        self._real_loader = real_loader
        self._module_name = module_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        create = getattr(self._real_loader, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module: types.ModuleType) -> None:
        self._real_loader.exec_module(module)
        _run_post_import_hooks(self._module_name, module)


class _AlreadyLoadedLoader(importlib.abc.Loader):
    def __init__(self, module: types.ModuleType) -> None:
        self._module = module
        self._orig_spec = getattr(module, "__spec__", None)
        self._orig_loader = getattr(module, "__loader__", None)

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        return self._module

    def exec_module(self, module: types.ModuleType) -> None:
        if self._orig_spec is not None:
            module.__spec__ = self._orig_spec
        if self._orig_loader is not None:
            module.__loader__ = self._orig_loader


class _LazyImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        lazy_spec = _LAZY_SPECS.get(fullname)
        if (
            lazy_spec is not None
            and fullname not in _materialized
            and fullname not in _materializing
            and (
                lazy_spec.defer_while_unloaded is None
                or (
                    lazy_spec.defer_while_unloaded not in _materialized
                    and lazy_spec.defer_while_unloaded not in _materializing
                )
            )
        ):
            real_spec = _find_real_spec(fullname, path)
            if real_spec is None:
                return None
            is_pkg = real_spec.submodule_search_locations is not None
            proxy_spec = importlib.machinery.ModuleSpec(
                fullname,
                _LazyProxyLoader(lazy_spec, real_spec),
                origin=real_spec.origin,
                is_package=is_pkg,
            )
            if is_pkg:
                proxy_spec.submodule_search_locations = real_spec.submodule_search_locations
            return proxy_spec

        # If a non-lazy submodule of an unmaterialized proxy package is imported, materialize its parent first.
        if "." in fullname:
            parent_name = fullname.rpartition(".")[0]
            if (
                parent_name in _proxy_modules
                and parent_name not in _materialized
                and parent_name not in _materializing
            ):
                _materialize_module(parent_name)
                existing = sys.modules.get(fullname)
                if existing is not None:
                    is_pkg = hasattr(existing, "__path__")
                    loaded_spec = importlib.machinery.ModuleSpec(
                        fullname,
                        _AlreadyLoadedLoader(existing),
                        origin=getattr(existing, "__file__", None),
                        is_package=is_pkg,
                    )
                    if is_pkg:
                        loaded_spec.submodule_search_locations = list(existing.__path__)
                    # CPython's _find_spec replaces our returned spec with sys.modules[fullname].__spec__ when
                    # fullname is already present; temporarily expose loaded_spec so exec_module stays a no-op
                    # and restores existing.__spec__ immediately.
                    existing.__spec__ = loaded_spec
                    return loaded_spec

        if fullname in _post_import_hooks and fullname not in _materializing:
            real_spec = _find_real_spec(fullname, path)
            if real_spec is None or real_spec.loader is None:
                return None
            real_spec.loader = _PostImportLoader(real_spec.loader, fullname)
            return real_spec

        return None


# --- Exact fast cached importlib.metadata.packages_distributions() ---


def _read_dist_name_fast(dist: importlib_metadata.Distribution) -> str:
    dist_path = getattr(dist, "_path", None)
    if dist_path is not None:
        for meta_file in ("METADATA", "PKG-INFO"):
            meta_path = os.path.join(dist_path, meta_file)
            if os.path.isfile(meta_path):
                with open(meta_path, encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        if line.startswith(("Name:", "name:")):
                            return line.split(":", 1)[1].strip()
                        if line in ("\n", "\r\n"):
                            break
    return dist.metadata["Name"]


def _top_level_fast(dist: importlib_metadata.Distribution) -> list[str]:
    dist_path = getattr(dist, "_path", None)
    if dist_path is None:
        return list(importlib_metadata._top_level_declared(dist) or importlib_metadata._top_level_inferred(dist))
    dist_path_str = os.fspath(dist_path)
    top_level_path = os.path.join(dist_path_str, "top_level.txt")
    if os.path.isfile(top_level_path):
        with open(top_level_path, encoding="utf-8", errors="replace") as handle:
            declared = handle.read().split()
        if declared:
            return declared

    record_path = os.path.join(dist_path_str, "RECORD")
    if not os.path.isfile(record_path):
        return list(importlib_metadata._top_level_inferred(dist))

    root = os.path.dirname(dist_path_str)
    found: set[str] = set()
    checked_dirs: dict[str, bool] = {}
    with open(record_path, encoding="utf-8", errors="replace", newline="") as handle:
        for raw_line in handle:
            if not raw_line or raw_line[0] == "\n":
                continue
            relpath = next(csv.reader([raw_line]))[0] if raw_line[0] == '"' else raw_line.partition(",")[0]
            if not relpath:
                continue
            first, sep, _ = relpath.partition("/")
            if sep:
                if "." in first or first in found:
                    continue
                exists = checked_dirs.get(first)
                if exists is None:
                    exists = os.path.exists(os.path.join(root, first))
                    checked_dirs[first] = exists
                if exists and os.path.exists(os.path.join(root, relpath)):
                    found.add(first)
            else:
                mod = inspect.getmodulename(relpath)
                if mod and "." not in mod and mod not in found and os.path.exists(os.path.join(root, relpath)):
                    found.add(mod)
    return list(found)


def fast_packages_distributions() -> dict[str, list[str]]:
    """Exact cached replacement for ``importlib.metadata.packages_distributions()`` avoiding per-file RECORD stats."""
    global _pkg_dist_cache_key, _pkg_dist_cache_value
    path_key = tuple(sys.path)
    if _pkg_dist_cache_key == path_key and _pkg_dist_cache_value is not None:
        return {pkg: list(dists) for pkg, dists in _pkg_dist_cache_value.items()}

    pkg_to_dist: dict[str, list[str]] = collections.defaultdict(list)
    for dist in importlib_metadata.distributions():
        name = _read_dist_name_fast(dist)
        for pkg in _top_level_fast(dist):
            pkg_to_dist[pkg].append(name)

    result = dict(pkg_to_dist)
    _pkg_dist_cache_key = path_key
    _pkg_dist_cache_value = result
    return {pkg: list(dists) for pkg, dists in result.items()}


def register_post_import_hook(module_name: str, hook: Callable[[types.ModuleType], None]) -> None:
    """Run ``hook(module)`` immediately if ``module_name`` is already imported, else once right after it loads."""
    with _lock:
        hooks = _post_import_hooks.setdefault(module_name, [])
        if hook not in hooks:
            hooks.append(hook)
        existing = sys.modules.get(module_name)
        if existing is not None and not isinstance(existing, _LazyProxyModule):
            _run_post_import_hooks(module_name, existing)


def _patch_peft_import_utils(peft_import_utils: types.ModuleType) -> None:
    """Keep ``peft.import_utils.is_bnb_4bit_available()`` from eagerly importing ``bitsandbytes`` on non-QLoRA runs."""
    orig = getattr(peft_import_utils, "is_bnb_4bit_available", None)
    if orig is None:
        return

    def _fast_is_bnb_4bit_available() -> bool:
        if _module_is_loaded("bitsandbytes"):
            return bool(orig())
        if not peft_import_utils.is_bnb_available():
            return False
        try:
            ver = importlib_metadata.version("bitsandbytes")
        except importlib_metadata.PackageNotFoundError:
            return False
        parts = ver.split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return (int(parts[0]), int(parts[1])) >= (0, 39)
        return bool(orig())

    peft_import_utils.is_bnb_4bit_available = _fast_is_bnb_4bit_available


def _patch_seq_cls_mapping(modeling_auto: types.ModuleType) -> None:
    """Materialize ``seq_cls_heads`` on first query of ``MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING``."""
    mapping = getattr(modeling_auto, "MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING", None)
    if mapping is None:
        return
    orig_cls = type(mapping)
    if getattr(orig_cls, "_halo_seq_cls_lazy_wrapper", False):
        return

    def _ensure_registered(self: Any) -> None:
        object.__setattr__(self, "__class__", orig_cls)
        if "halo.models.upstream.seq_cls_heads" in _proxy_modules and not _is_materialized(
            "halo.models.upstream.seq_cls_heads"
        ):
            _materialize_module("halo.models.upstream.seq_cls_heads")

    class _LazySeqClsMapping(orig_cls):  # type: ignore[misc, valid-type]
        _halo_seq_cls_lazy_wrapper = True

        def __contains__(self, key: Any) -> bool:
            _ensure_registered(self)
            return orig_cls.__contains__(self, key)

        def __getitem__(self, key: Any) -> Any:
            _ensure_registered(self)
            return orig_cls.__getitem__(self, key)

        def __iter__(self) -> Any:
            _ensure_registered(self)
            return orig_cls.__iter__(self)

        def get(self, key: Any, default: Any = None) -> Any:
            _ensure_registered(self)
            return orig_cls.get(self, key, default)

        def keys(self) -> Any:
            _ensure_registered(self)
            return orig_cls.keys(self)

        def items(self) -> Any:
            _ensure_registered(self)
            return orig_cls.items(self)

        def values(self) -> Any:
            _ensure_registered(self)
            return orig_cls.values(self)

    object.__setattr__(mapping, "__class__", _LazySeqClsMapping)


def _patch_liger_supervised_rows_installer(ce_mod: types.ModuleType) -> None:
    """Keep ``install_supervised_rows_loss()`` from materializing unused lazy Liger model modules."""
    orig_lce_loss = getattr(ce_mod, "LigerForCausalLMLoss", None)
    upstream_loss = getattr(ce_mod, "_upstream_supervised_rows_loss", None)
    if orig_lce_loss is None or upstream_loss is None:
        return

    def _patch_one_liger_model(module: types.ModuleType) -> None:
        if getattr(module, "LigerForCausalLMLoss", None) in (orig_lce_loss, upstream_loss):
            module.LigerForCausalLMLoss = upstream_loss

    def _lazy_safe_install_supervised_rows_loss() -> None:
        for name, module in list(sys.modules.items()):
            if not name.startswith("liger_kernel.transformers.model."):
                continue
            if isinstance(module, _LazyProxyModule):
                register_post_import_hook(name, _patch_one_liger_model)
                continue
            _patch_one_liger_model(module)

    ce_mod.install_supervised_rows_loss = _lazy_safe_install_supervised_rows_loss


def _patch_liger_upstream_outputs(upstream_mod: types.ModuleType) -> None:
    """Keep ``_rebind_in_fused_forwards()`` from materializing lazy Liger model proxies; once ``output_classes`` is
    updated first, any proxy that materializes later imports the replacement directly."""
    output_classes = getattr(upstream_mod, "output_classes", None)
    if output_classes is None:
        return
    prefix = f"{output_classes.__package__}."

    def _lazy_safe_rebind(name: str, defined: type, replacement: type) -> None:
        for module_name, module in list(sys.modules.items()):
            if (
                module_name.startswith(prefix)
                and not isinstance(module, _LazyProxyModule)
                and getattr(module, name, None) is defined
            ):
                setattr(module, name, replacement)

    upstream_mod._rebind_in_fused_forwards = _lazy_safe_rebind


def _rebind_peft_lora_linear(_peft_mod: types.ModuleType) -> None:
    """Rebind ``head_projection.LoraLinear`` to the real PEFT class when PEFT loads so exact ``type() is`` holds."""
    hp = sys.modules.get("halo.trainers.head_projection")
    if hp is not None and isinstance(getattr(hp, "LoraLinear", None), _LazyClassMeta):
        hp.LoraLinear = importlib.import_module("peft.tuners.lora.layer").Linear


def install_lazy_imports() -> bool:
    """Install the lazy-import finder and fast ``packages_distributions`` once. Returns True on first install."""
    global _installed, _finder, _orig_packages_distributions
    with _lock:
        if _installed:
            return False
        _finder = _LazyImportFinder()
        sys.meta_path.insert(0, _finder)
        _orig_packages_distributions = importlib_metadata.packages_distributions
        importlib_metadata.packages_distributions = fast_packages_distributions
        _installed = True
        register_post_import_hook("peft", _rebind_peft_lora_linear)
        register_post_import_hook("peft.import_utils", _patch_peft_import_utils)
        register_post_import_hook("transformers.models.auto.modeling_auto", _patch_seq_cls_mapping)
        register_post_import_hook("halo.model_loading.liger.cross_entropy", _patch_liger_supervised_rows_installer)
        register_post_import_hook("halo.model_loading.liger.upstream_outputs", _patch_liger_upstream_outputs)
        return True
