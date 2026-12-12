"""Parallel multi-TU pure-CUDA and minimal-header C++ builder for Nemotron-H's ``nemotron_tunable_gemm`` and
``blockwise_fp8_sm90`` extensions behind ``HALO_NEMOTRON_ASYNC_PRECOMPILE`` (default off). Splits each monolithic
source into pure-CUDA ``.cu`` files (zero PyTorch headers) and host ``.cpp`` files compiled concurrently via ninja,
with content-hashed shared disk caching, flock synchronization, async background building beside model load, and
direct warm ``.so`` loading."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib
import importlib.util
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any

import torch

from halo.env import data_path, nemotron_cold_step1_opt_enabled

logger = logging.getLogger(__name__)

_BUILD_SCHEMA_VERSION = "nemotron_mtu_v1"

# Lock-protected mutable build state (lowercase per module-state convention).
_build_lock = threading.Lock()
_ext_cache: dict[tuple[str, str], Any] = {}
_pending_builds: dict[tuple[str, str], _PendingCudaBuild] = {}


@dataclass
class _PendingCudaBuild:
    kind: str
    arch_tag: str
    thread: threading.Thread
    module: Any = None
    error: BaseException | None = None
    build_s: float = 0.0
    warm_hit: bool = False


def _slice_between(src: str, start_marker: str, end_marker: str | None, *, label: str) -> str:
    idx0 = src.find(start_marker)
    if idx0 < 0:
        raise ValueError(f"{label}: missing start marker {start_marker!r}")
    if end_marker is None:
        return src[idx0:]
    idx1 = src.find(end_marker, idx0 + len(start_marker))
    if idx1 < 0:
        raise ValueError(f"{label}: missing end marker {end_marker!r}")
    return src[idx0:idx1]


def _replace_once(src: str, old: str, new: str, *, label: str) -> str:
    if old not in src:
        raise ValueError(f"{label}: missing replacement target {old[:80]!r}")
    return src.replace(old, new, 1)


def _strip_global_kernel_def(src: str, marker: str, *, label: str) -> tuple[str, str]:
    """Extract a ``__global__`` (optionally templated) function definition starting at ``marker`` via brace depth."""
    idx0 = src.find(marker)
    if idx0 < 0:
        raise ValueError(f"{label}: missing kernel marker {marker!r}")
    brace_open = src.find("{", idx0)
    if brace_open < 0:
        raise ValueError(f"{label}: missing opening brace after {marker!r}")
    depth = 0
    pos = brace_open
    n = len(src)
    while pos < n:
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = pos + 1
                if end < n and src[end] == "\n":
                    end += 1
                return src[idx0:end], src[:idx0] + src[end:]
        pos += 1
    raise ValueError(f"{label}: unbalanced braces for {marker!r}")


# ---------------------------------------------------------------------------
# 1. Multi-TU source generator for nemotron_tunable_gemm
# ---------------------------------------------------------------------------


_TG_CPYTHON_BINDINGS_CPP = r"""#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>
#include "nemotron_tg_api.h"

namespace {

inline bool unpack_tensor(PyObject* obj, at::Tensor& out) {
    if (!THPVariable_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "expected a torch.Tensor");
        return false;
    }
    out = THPVariable_Unpack(obj);
    return true;
}

inline bool unpack_opt_tensor(PyObject* obj, std::optional<at::Tensor>& out) {
    if (obj == Py_None) {
        out = std::nullopt;
        return true;
    }
    at::Tensor t;
    if (!unpack_tensor(obj, t)) return false;
    out = std::move(t);
    return true;
}

#define TG_TRY try {
#define TG_CATCH } catch (const std::exception& e) { PyErr_SetString(PyExc_RuntimeError, e.what()); return nullptr; }

static PyObject* w_gemm_2d(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 10) { PyErr_SetString(PyExc_TypeError, "gemm_2d expects 10 args"); return nullptr; }
    at::Tensor a, b;
    std::optional<at::Tensor> c_opt;
    if (!unpack_tensor(args[0], a) || !unpack_tensor(args[1], b) || !unpack_opt_tensor(args[8], c_opt)) return nullptr;
    int64_t m = PyLong_AsLongLong(args[2]);
    int64_t k = PyLong_AsLongLong(args[3]);
    int64_t n = PyLong_AsLongLong(args[4]);
    int op_a = static_cast<int>(PyLong_AsLong(args[5]));
    int op_b = static_cast<int>(PyLong_AsLong(args[6]));
    float beta = static_cast<float>(PyFloat_AsDouble(args[7]));
    bool in_place_c = PyObject_IsTrue(args[9]) != 0;
    if (PyErr_Occurred()) return nullptr;
    TG_TRY
    return THPVariable_Wrap(py_gemm_2d(a, b, m, k, n, op_a, op_b, beta, c_opt, in_place_c));
    TG_CATCH
}

static PyObject* w_grouped_mm(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 8) { PyErr_SetString(PyExc_TypeError, "grouped_mm expects 8 args"); return nullptr; }
    int op_kind = static_cast<int>(PyLong_AsLong(args[0]));
    at::Tensor a, b, offs;
    std::optional<at::Tensor> h_opt;
    if (!unpack_tensor(args[1], a) || !unpack_tensor(args[2], b) || !unpack_tensor(args[3], offs) ||
        !unpack_opt_tensor(args[4], h_opt)) return nullptr;
    int64_t T = PyLong_AsLongLong(args[5]);
    int64_t K = PyLong_AsLongLong(args[6]);
    int64_t N = PyLong_AsLongLong(args[7]);
    if (PyErr_Occurred()) return nullptr;
    TG_TRY
    return THPVariable_Wrap(py_grouped_mm(op_kind, a, b, offs, h_opt, T, K, N));
    TG_CATCH
}

static PyObject* w_route_hist_scan(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "route_hist_scan expects 3 args"); return nullptr; }
    at::Tensor experts;
    if (!unpack_tensor(args[0], experts)) return nullptr;
    int n_local = static_cast<int>(PyLong_AsLong(args[1]));
    int64_t n_valid = PyLong_AsLongLong(args[2]);
    if (PyErr_Occurred()) return nullptr;
    TG_TRY
    auto [o0, o1, o2] = py_route_hist_scan(experts, n_local, n_valid);
    PyObject* tup = PyTuple_New(3);
    PyTuple_SET_ITEM(tup, 0, THPVariable_Wrap(o0));
    PyTuple_SET_ITEM(tup, 1, THPVariable_Wrap(o1));
    PyTuple_SET_ITEM(tup, 2, THPVariable_Wrap(o2));
    return tup;
    TG_CATCH
}

static PyObject* w_route_place_i32(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 5) { PyErr_SetString(PyExc_TypeError, "route_place_i32 expects 5 args"); return nullptr; }
    at::Tensor e, w, bb;
    if (!unpack_tensor(args[0], e) || !unpack_tensor(args[1], w) || !unpack_tensor(args[2], bb)) return nullptr;
    int n_local = static_cast<int>(PyLong_AsLong(args[3]));
    int64_t n_valid = PyLong_AsLongLong(args[4]);
    if (PyErr_Occurred()) return nullptr;
    TG_TRY
    auto [o0, o1, o2, o3] = py_route_place_i32(e, w, bb, n_local, n_valid);
    PyObject* tup = PyTuple_New(4);
    PyTuple_SET_ITEM(tup, 0, THPVariable_Wrap(o0));
    PyTuple_SET_ITEM(tup, 1, THPVariable_Wrap(o1));
    PyTuple_SET_ITEM(tup, 2, THPVariable_Wrap(o2));
    PyTuple_SET_ITEM(tup, 3, THPVariable_Wrap(o3));
    return tup;
    TG_CATCH
}

static PyObject* w_route_unscatter_grad_w(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "route_unscatter_grad_w expects 3 args"); return nullptr; }
    at::Tensor gs, dest;
    if (!unpack_tensor(args[0], gs) || !unpack_tensor(args[1], dest)) return nullptr;
    int64_t n_valid = PyLong_AsLongLong(args[2]);
    if (PyErr_Occurred()) return nullptr;
    TG_TRY
    return THPVariable_Wrap(py_route_unscatter_grad_w(gs, dest, n_valid));
    TG_CATCH
}

static PyObject* w_gather_bf16_i32(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "gather_bf16_i32 expects 2 args"); return nullptr; }
    at::Tensor src, idx;
    if (!unpack_tensor(args[0], src) || !unpack_tensor(args[1], idx)) return nullptr;
    TG_TRY
    return THPVariable_Wrap(py_gather_bf16_i32(src, idx));
    TG_CATCH
}

static PyObject* w_gather_reduce_bf16_i32(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "gather_reduce_bf16_i32 expects 3 args"); return nullptr; }
    at::Tensor src, inv;
    std::optional<at::Tensor> w_opt;
    if (!unpack_tensor(args[0], src) || !unpack_tensor(args[1], inv) || !unpack_opt_tensor(args[2], w_opt)) return nullptr;
    TG_TRY
    return THPVariable_Wrap(py_gather_reduce_bf16_i32(src, inv, w_opt));
    TG_CATCH
}

static PyObject* w_relu2_fwd_bf16(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "relu2_fwd_bf16 expects 2 args"); return nullptr; }
    at::Tensor h;
    if (!unpack_tensor(args[0], h)) return nullptr;
    bool write_r = PyObject_IsTrue(args[1]) != 0;
    if (PyErr_Occurred()) return nullptr;
    TG_TRY
    return THPVariable_Wrap(py_relu2_fwd_bf16(h, write_r));
    TG_CATCH
}

static PyObject* w_relu2_adjoint_bwd_bf16(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 7) { PyErr_SetString(PyExc_TypeError, "relu2_adjoint_bwd_bf16 expects 7 args"); return nullptr; }
    at::Tensor r, u, w;
    if (!unpack_tensor(args[0], r) || !unpack_tensor(args[1], u) || !unpack_tensor(args[2], w)) return nullptr;
    bool ndh = PyObject_IsTrue(args[3]) != 0;
    bool nwa = PyObject_IsTrue(args[4]) != 0;
    bool ndw = PyObject_IsTrue(args[5]) != 0;
    bool ar = PyObject_IsTrue(args[6]) != 0;
    if (PyErr_Occurred()) return nullptr;
    TG_TRY
    auto [o0, o1, o2] = py_relu2_adjoint_bwd_bf16(r, u, w, ndh, nwa, ndw, ar);
    PyObject* tup = PyTuple_New(3);
    PyTuple_SET_ITEM(tup, 0, THPVariable_Wrap(o0));
    PyTuple_SET_ITEM(tup, 1, THPVariable_Wrap(o1));
    PyTuple_SET_ITEM(tup, 2, THPVariable_Wrap(o2));
    return tup;
    TG_CATCH
}

static PyObject* w_relu2_mlp_bwd_bf16(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) { PyErr_SetString(PyExc_TypeError, "relu2_mlp_bwd_bf16 expects 4 args"); return nullptr; }
    at::Tensor r, da;
    if (!unpack_tensor(args[0], r) || !unpack_tensor(args[1], da)) return nullptr;
    bool need_a = PyObject_IsTrue(args[2]) != 0;
    bool ar = PyObject_IsTrue(args[3]) != 0;
    if (PyErr_Occurred()) return nullptr;
    TG_TRY
    return THPVariable_Wrap(py_relu2_mlp_bwd_bf16(r, da, need_a, ar));
    TG_CATCH
}

static PyObject* w_pack_qkv_bf16(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "pack_qkv_bf16 expects 3 args"); return nullptr; }
    at::Tensor dq, dk, dv;
    if (!unpack_tensor(args[0], dq) || !unpack_tensor(args[1], dk) || !unpack_tensor(args[2], dv)) return nullptr;
    TG_TRY
    return THPVariable_Wrap(py_pack_qkv_bf16(dq, dk, dv));
    TG_CATCH
}

static PyObject* w_stats(PyObject*, PyObject*) {
    TG_TRY
    auto [a, b, c, d, e, f] = py_stats();
    return Py_BuildValue("(iiiiid)", a, b, c, d, e, f);
    TG_CATCH
}

static PyObject* w_report(PyObject*, PyObject*) {
    TG_TRY
    auto vec = py_report();
    PyObject* lst = PyList_New(static_cast<Py_ssize_t>(vec.size()));
    for (size_t i = 0; i < vec.size(); ++i) {
        PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i),
                        PyUnicode_FromStringAndSize(vec[i].data(), static_cast<Py_ssize_t>(vec[i].size())));
    }
    return lst;
    TG_CATCH
}

static PyObject* w_reset_caches(PyObject*, PyObject*) {
    TG_TRY
    py_reset_caches();
    Py_RETURN_NONE;
    TG_CATCH
}

static PyMethodDef kMethods[] = {
    {"gemm_2d", reinterpret_cast<PyCFunction>(w_gemm_2d), METH_FASTCALL, nullptr},
    {"grouped_mm", reinterpret_cast<PyCFunction>(w_grouped_mm), METH_FASTCALL, nullptr},
    {"route_hist_scan", reinterpret_cast<PyCFunction>(w_route_hist_scan), METH_FASTCALL, nullptr},
    {"route_place_i32", reinterpret_cast<PyCFunction>(w_route_place_i32), METH_FASTCALL, nullptr},
    {"route_unscatter_grad_w", reinterpret_cast<PyCFunction>(w_route_unscatter_grad_w), METH_FASTCALL, nullptr},
    {"gather_bf16_i32", reinterpret_cast<PyCFunction>(w_gather_bf16_i32), METH_FASTCALL, nullptr},
    {"gather_reduce_bf16_i32", reinterpret_cast<PyCFunction>(w_gather_reduce_bf16_i32), METH_FASTCALL, nullptr},
    {"relu2_fwd_bf16", reinterpret_cast<PyCFunction>(w_relu2_fwd_bf16), METH_FASTCALL, nullptr},
    {"relu2_adjoint_bwd_bf16", reinterpret_cast<PyCFunction>(w_relu2_adjoint_bwd_bf16), METH_FASTCALL, nullptr},
    {"relu2_mlp_bwd_bf16", reinterpret_cast<PyCFunction>(w_relu2_mlp_bwd_bf16), METH_FASTCALL, nullptr},
    {"pack_qkv_bf16", reinterpret_cast<PyCFunction>(w_pack_qkv_bf16), METH_FASTCALL, nullptr},
    {"stats", w_stats, METH_NOARGS, nullptr},
    {"report", w_report, METH_NOARGS, nullptr},
    {"reset_caches", w_reset_caches, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

#define TG_STR_IMPL(x) #x
#define TG_STR(x) TG_STR_IMPL(x)
#define TG_INIT_NAME_IMPL(x) PyInit_##x
#define TG_INIT_NAME(x) TG_INIT_NAME_IMPL(x)

static struct PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    TG_STR(TORCH_EXTENSION_NAME),
    nullptr,
    -1,
    kMethods,
};

}  // namespace

extern "C" PyMODINIT_FUNC TG_INIT_NAME(TORCH_EXTENSION_NAME)(void) {
    return PyModule_Create(&kModuleDef);
}
"""

_FP8_CPYTHON_BINDINGS_CPP = r"""#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>
#include "fp8_api.h"

namespace {

inline bool unpack_tensor(PyObject* obj, at::Tensor& out) {
    if (!THPVariable_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "expected a torch.Tensor");
        return false;
    }
    out = THPVariable_Unpack(obj);
    return true;
}

inline bool unpack_opt_tensor(PyObject* obj, std::optional<at::Tensor>& out) {
    if (obj == Py_None) {
        out = std::nullopt;
        return true;
    }
    at::Tensor t;
    if (!unpack_tensor(obj, t)) return false;
    out = std::move(t);
    return true;
}

inline PyObject* wrap_pair(const std::tuple<at::Tensor, at::Tensor>& pair) {
    PyObject* tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, THPVariable_Wrap(std::get<0>(pair)));
    PyTuple_SET_ITEM(tup, 1, THPVariable_Wrap(std::get<1>(pair)));
    return tup;
}

#define FP8_TRY try {
#define FP8_CATCH } catch (const std::exception& e) { PyErr_SetString(PyExc_RuntimeError, e.what()); return nullptr; }

static PyObject* w_probe_sm90_caps(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) { PyErr_SetString(PyExc_TypeError, "probe_sm90_caps expects 1 arg"); return nullptr; }
    int64_t dev = PyLong_AsLongLong(args[0]);
    if (PyErr_Occurred()) return nullptr;
    FP8_TRY
    auto vec = probe_sm90_caps_py(dev);
    PyObject* lst = PyList_New(static_cast<Py_ssize_t>(vec.size()));
    for (size_t i = 0; i < vec.size(); ++i) {
        PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), PyLong_FromLongLong(vec[i]));
    }
    return lst;
    FP8_CATCH
}

static PyObject* w_quantize_1x128_2d(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) { PyErr_SetString(PyExc_TypeError, "quantize_1x128_2d expects 1 arg"); return nullptr; }
    at::Tensor x;
    if (!unpack_tensor(args[0], x)) return nullptr;
    FP8_TRY
    return wrap_pair(quantize_1x128_2d_py(x));
    FP8_CATCH
}

static PyObject* w_quantize_1x128_t_2d(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) { PyErr_SetString(PyExc_TypeError, "quantize_1x128_t_2d expects 1 arg"); return nullptr; }
    at::Tensor x;
    if (!unpack_tensor(args[0], x)) return nullptr;
    FP8_TRY
    return wrap_pair(quantize_1x128_t_2d_py(x));
    FP8_CATCH
}

static PyObject* w_quantize_128x128_2d(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "quantize_128x128_2d expects 2 args"); return nullptr; }
    at::Tensor w;
    if (!unpack_tensor(args[0], w)) return nullptr;
    bool tr = PyObject_IsTrue(args[1]) != 0;
    if (PyErr_Occurred()) return nullptr;
    FP8_TRY
    return wrap_pair(quantize_128x128_2d_py(w, tr));
    FP8_CATCH
}

static PyObject* w_quantize_128x128_3d(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "quantize_128x128_3d expects 2 args"); return nullptr; }
    at::Tensor w;
    if (!unpack_tensor(args[0], w)) return nullptr;
    bool fd = PyObject_IsTrue(args[1]) != 0;
    if (PyErr_Occurred()) return nullptr;
    FP8_TRY
    return wrap_pair(quantize_128x128_3d_py(w, fd));
    FP8_CATCH
}

static PyObject* w_fp8_mm_fwd(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "fp8_mm_fwd expects 3 args"); return nullptr; }
    at::Tensor x, w;
    if (!unpack_tensor(args[0], x) || !unpack_tensor(args[1], w)) return nullptr;
    int64_t mode = PyLong_AsLongLong(args[2]);
    if (PyErr_Occurred()) return nullptr;
    FP8_TRY
    return THPVariable_Wrap(fp8_mm_fwd_py(x, w, mode));
    FP8_CATCH
}

static PyObject* w_fp8_mm_dgrad(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "fp8_mm_dgrad expects 3 args"); return nullptr; }
    at::Tensor dy, w;
    if (!unpack_tensor(args[0], dy) || !unpack_tensor(args[1], w)) return nullptr;
    int64_t mode = PyLong_AsLongLong(args[2]);
    if (PyErr_Occurred()) return nullptr;
    FP8_TRY
    return THPVariable_Wrap(fp8_mm_dgrad_py(dy, w, mode));
    FP8_CATCH
}

static PyObject* w_fp8_mm_dgrad_prequant_w(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) { PyErr_SetString(PyExc_TypeError, "fp8_mm_dgrad_prequant_w expects 4 args"); return nullptr; }
    at::Tensor dy, wq, ws;
    if (!unpack_tensor(args[0], dy) || !unpack_tensor(args[1], wq) || !unpack_tensor(args[2], ws)) return nullptr;
    int64_t mode = PyLong_AsLongLong(args[3]);
    if (PyErr_Occurred()) return nullptr;
    FP8_TRY
    return THPVariable_Wrap(fp8_mm_dgrad_prequant_w_py(dy, wq, ws, mode));
    FP8_CATCH
}

static PyObject* w_fp8_mm_wgrad(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) { PyErr_SetString(PyExc_TypeError, "fp8_mm_wgrad expects 4 args"); return nullptr; }
    at::Tensor dy, x;
    if (!unpack_tensor(args[0], dy) || !unpack_tensor(args[1], x)) return nullptr;
    int64_t mode = PyLong_AsLongLong(args[2]);
    bool fp32_out = PyObject_IsTrue(args[3]) != 0;
    if (PyErr_Occurred()) return nullptr;
    FP8_TRY
    return THPVariable_Wrap(fp8_mm_wgrad_py(dy, x, mode, fp32_out));
    FP8_CATCH
}

static PyObject* w_fp8_grouped_mm_fwd(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 6) { PyErr_SetString(PyExc_TypeError, "fp8_grouped_mm_fwd expects 6 args"); return nullptr; }
    at::Tensor a, w, offs;
    std::optional<at::Tensor> offs_cpu;
    if (!unpack_tensor(args[0], a) || !unpack_tensor(args[1], w) || !unpack_tensor(args[2], offs) ||
        !unpack_opt_tensor(args[3], offs_cpu)) return nullptr;
    int64_t mode = PyLong_AsLongLong(args[4]);
    bool use_bf16 = PyObject_IsTrue(args[5]) != 0;
    if (PyErr_Occurred()) return nullptr;
    FP8_TRY
    return THPVariable_Wrap(fp8_grouped_mm_fwd_py(a, w, offs, offs_cpu, mode, use_bf16));
    FP8_CATCH
}

static PyObject* w_fp8_grouped_mm_dgrad(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 6) { PyErr_SetString(PyExc_TypeError, "fp8_grouped_mm_dgrad expects 6 args"); return nullptr; }
    at::Tensor dy, w, offs;
    std::optional<at::Tensor> offs_cpu;
    if (!unpack_tensor(args[0], dy) || !unpack_tensor(args[1], w) || !unpack_tensor(args[2], offs) ||
        !unpack_opt_tensor(args[3], offs_cpu)) return nullptr;
    int64_t mode = PyLong_AsLongLong(args[4]);
    bool use_bf16 = PyObject_IsTrue(args[5]) != 0;
    if (PyErr_Occurred()) return nullptr;
    FP8_TRY
    return THPVariable_Wrap(fp8_grouped_mm_dgrad_py(dy, w, offs, offs_cpu, mode, use_bf16));
    FP8_CATCH
}

static PyObject* w_fp8_grouped_mm_wgrad(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 7) { PyErr_SetString(PyExc_TypeError, "fp8_grouped_mm_wgrad expects 7 args"); return nullptr; }
    at::Tensor a, b, offs;
    std::optional<at::Tensor> offs_cpu;
    if (!unpack_tensor(args[0], a) || !unpack_tensor(args[1], b) || !unpack_tensor(args[2], offs) ||
        !unpack_opt_tensor(args[3], offs_cpu)) return nullptr;
    int64_t E = PyLong_AsLongLong(args[4]);
    int64_t mode = PyLong_AsLongLong(args[5]);
    bool use_bf16 = PyObject_IsTrue(args[6]) != 0;
    if (PyErr_Occurred()) return nullptr;
    FP8_TRY
    return THPVariable_Wrap(fp8_grouped_mm_wgrad_py(a, b, offs, offs_cpu, E, mode, use_bf16));
    FP8_CATCH
}

static PyMethodDef kMethods[] = {
    {"probe_sm90_caps", reinterpret_cast<PyCFunction>(w_probe_sm90_caps), METH_FASTCALL, nullptr},
    {"quantize_1x128_2d", reinterpret_cast<PyCFunction>(w_quantize_1x128_2d), METH_FASTCALL, nullptr},
    {"quantize_1x128_t_2d", reinterpret_cast<PyCFunction>(w_quantize_1x128_t_2d), METH_FASTCALL, nullptr},
    {"quantize_128x128_2d", reinterpret_cast<PyCFunction>(w_quantize_128x128_2d), METH_FASTCALL, nullptr},
    {"quantize_128x128_3d", reinterpret_cast<PyCFunction>(w_quantize_128x128_3d), METH_FASTCALL, nullptr},
    {"fp8_mm_fwd", reinterpret_cast<PyCFunction>(w_fp8_mm_fwd), METH_FASTCALL, nullptr},
    {"fp8_mm_dgrad", reinterpret_cast<PyCFunction>(w_fp8_mm_dgrad), METH_FASTCALL, nullptr},
    {"fp8_mm_dgrad_prequant_w", reinterpret_cast<PyCFunction>(w_fp8_mm_dgrad_prequant_w), METH_FASTCALL, nullptr},
    {"fp8_mm_wgrad", reinterpret_cast<PyCFunction>(w_fp8_mm_wgrad), METH_FASTCALL, nullptr},
    {"fp8_grouped_mm_fwd", reinterpret_cast<PyCFunction>(w_fp8_grouped_mm_fwd), METH_FASTCALL, nullptr},
    {"fp8_grouped_mm_dgrad", reinterpret_cast<PyCFunction>(w_fp8_grouped_mm_dgrad), METH_FASTCALL, nullptr},
    {"fp8_grouped_mm_wgrad", reinterpret_cast<PyCFunction>(w_fp8_grouped_mm_wgrad), METH_FASTCALL, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

#define FP8_STR_IMPL(x) #x
#define FP8_STR(x) FP8_STR_IMPL(x)
#define FP8_INIT_NAME_IMPL(x) PyInit_##x
#define FP8_INIT_NAME(x) FP8_INIT_NAME_IMPL(x)

static struct PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    FP8_STR(TORCH_EXTENSION_NAME),
    nullptr,
    -1,
    kMethods,
};

}  // namespace

extern "C" PyMODINIT_FUNC FP8_INIT_NAME(TORCH_EXTENSION_NAME)(void) {
    return PyModule_Create(&kModuleDef);
}
"""


def generate_nemotron_tg_multi_tu_sources(cuda_src: str, *, minimal_headers: bool = False) -> dict[str, str]:
    """Split ``NEMOTRON_TUNABLE_GEMM_CUDA_SRC`` into 2 pure-CUDA ``.cu`` TUs and 3 host ``.cpp`` TUs."""
    # Exact kernel regions sliced directly from the single source of truth.
    route_gather_kernels = _slice_between(
        cuda_src,
        "// 1. Int32 MoE Route Sort",
        "template <bool WRITE_R>\n__global__ void relu2_fwd_bf16_vec8_kernel(",
        label="nemotron_tg:route_gather",
    )
    # Replace c10::BFloat16 with uint16_t in pure-CUDA kernels (bitwise-identical 2-byte copy/zero).
    route_gather_kernels = route_gather_kernels.replace("c10::BFloat16", "uint16_t")

    relu_meta_kernels = _slice_between(
        cuda_src,
        "template <bool WRITE_R>\n__global__ void relu2_fwd_bf16_vec8_kernel(",
        "inline void tg_init_2d_descs(",
        label="nemotron_tg:relu_meta",
    )

    host_cublaslt_head = _slice_between(
        cuda_src,
        "constexpr int64_t kMinTunableDim",
        "// ============================================================================\n// 1. Int32 MoE Route Sort",
        label="nemotron_tg:host_defs",
    )
    host_cublaslt_body = _slice_between(
        cuda_src,
        "inline void tg_init_2d_descs(",
        "std::tuple<at::Tensor, at::Tensor, at::Tensor> py_route_hist_scan(",
        label="nemotron_tg:host_cublaslt",
    )
    host_stats_body = _slice_between(
        cuda_src,
        "std::tuple<int, int, int, int, int, double> py_stats()",
        "}  // namespace",
        label="nemotron_tg:host_stats",
    )
    bindings_body = _slice_between(
        cuda_src,
        "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)",
        None,
        label="nemotron_tg:bindings",
    )

    # Replace the one <<<...>>> launch inside host_cublaslt_body with a plain C++ call into cu_tg_relu_meta.cu.
    old_meta_launch = """    int threads = 64;
    int blocks = (E + threads - 1) / threads;
    tg_build_grouped_meta_kernel<<<blocks, threads, 0, stream>>>(
        offs.data_ptr<int32_t>(), E, op_kind, K, N,
        static_cast<const uint8_t*>(a_base),
        static_cast<const uint8_t*>(b_base),
        static_cast<uint8_t*>(d_base),
        a_ptrs, b_ptrs, d_ptrs,
        ra, ca, lda, rb, cb, ldb, rd, cd, ldd
    );"""
    new_meta_launch = """    halo_tg::launch_tg_build_grouped_meta(
        offs.data_ptr<int32_t>(), E, op_kind, K, N,
        static_cast<const uint8_t*>(a_base),
        static_cast<const uint8_t*>(b_base),
        static_cast<uint8_t*>(d_base),
        a_ptrs, b_ptrs, d_ptrs,
        ra, ca, lda, rb, cb, ldb, rd, cd, ldd,
        stream
    );"""
    host_cublaslt_body = _replace_once(
        host_cublaslt_body, old_meta_launch, new_meta_launch, label="nemotron_tg:meta_launch"
    )

    tg_kernels_h = """#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace halo_tg {

constexpr int kRouteBlockRows = 128;
constexpr int kMaxRouteTopK = 32;
constexpr int kMaxRouteExperts = 256;

void launch_route_hist(
    const void* experts, bool is_i64, int32_t* hist,
    int64_t n_rows, int n_local, int top_k, int n_blocks, cudaStream_t stream
);
void launch_route_scan(
    const int32_t* hist, int32_t* offs, int32_t* block_base, int32_t* ok_out,
    int n_blocks, int n_local, int32_t n_valid, int scan_threads, cudaStream_t stream
);
void launch_route_place_i32(
    const void* experts, bool e_i64, const void* weights, bool w_bf16,
    const int32_t* block_base, int32_t* dest_out, int32_t* sorted_token_idx,
    void* sorted_weights, int32_t* inv_map,
    int64_t n_rows, int n_local, int32_t n_valid, int top_k, int n_blocks, cudaStream_t stream
);
void launch_route_unscatter_grad_w(
    const void* grad_sorted, bool w_bf16, const int32_t* dest, void* grad_out,
    int64_t n_slots, int32_t n_valid, cudaStream_t stream
);
void launch_gather_bf16_i32(
    const void* src, const int32_t* idx, void* out,
    int64_t n_out, int64_t hidden, bool use_vec8, cudaStream_t stream
);
void launch_gather_reduce_bf16_i32(
    const void* src, const void* weights, const int32_t* inv_map, void* out,
    int64_t n_out, int32_t n_src, int64_t hidden, int top_k,
    bool has_w, bool w_bf16, bool use_vec8, cudaStream_t stream
);
void launch_relu2_fwd_bf16(void* h, void* a, int64_t n_vec, bool write_r, cudaStream_t stream);
void launch_relu2_adjoint_bwd_bf16(
    const void* r, void* u, const float* w, void* wa, float* dw,
    int64_t n_rows, int64_t vec_w, int need_dh, int need_wa, int need_dw, bool apply_relu, cudaStream_t stream
);
void launch_relu2_mlp_bwd_bf16(
    const void* r, void* da, void* a, int64_t n_vec, int need_a, bool apply_relu, cudaStream_t stream
);
void launch_pack_qkv_bf16(
    const void* dq, const void* dk, const void* dv, void* out,
    int64_t n_tokens, int64_t vq, int64_t vk, int64_t vv, cudaStream_t stream
);
void launch_tg_build_grouped_meta(
    const int32_t* offs, int E, int op_kind, int32_t K, int32_t N,
    const uint8_t* a_base, const uint8_t* b_base, uint8_t* d_base,
    const void** a_ptrs, const void** b_ptrs, void** d_ptrs,
    int32_t* ra, int32_t* ca, int32_t* lda,
    int32_t* rb, int32_t* cb, int32_t* ldb,
    int32_t* rd, int32_t* cd, int32_t* ldd,
    cudaStream_t stream
);

}  // namespace halo_tg
"""

    tg_api_h = """#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

at::Tensor py_gemm_2d(
    at::Tensor lt_a, at::Tensor lt_b, int64_t m, int64_t k, int64_t n,
    int op_a, int op_b, float beta, std::optional<at::Tensor> c_opt, bool in_place_c
);
at::Tensor py_grouped_mm(
    int op_kind, at::Tensor a_base, at::Tensor b_base, at::Tensor offs,
    std::optional<at::Tensor> host_offs_opt, int64_t T, int64_t K, int64_t N
);
std::tuple<at::Tensor, at::Tensor, at::Tensor> py_route_hist_scan(
    at::Tensor experts, int n_local, int64_t n_valid
);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> py_route_place_i32(
    at::Tensor experts, at::Tensor weights, at::Tensor block_base, int n_local, int64_t n_valid
);
at::Tensor py_route_unscatter_grad_w(at::Tensor grad_sorted, at::Tensor dest, int64_t n_valid);
at::Tensor py_gather_bf16_i32(at::Tensor src, at::Tensor idx);
at::Tensor py_gather_reduce_bf16_i32(
    at::Tensor src, at::Tensor inv_map, std::optional<at::Tensor> weights_opt
);
at::Tensor py_relu2_fwd_bf16(at::Tensor h, bool write_r);
std::tuple<at::Tensor, at::Tensor, at::Tensor> py_relu2_adjoint_bwd_bf16(
    at::Tensor r, at::Tensor u, at::Tensor w, bool need_dh, bool need_wa, bool need_dw, bool apply_relu
);
at::Tensor py_relu2_mlp_bwd_bf16(at::Tensor r, at::Tensor da, bool need_a, bool apply_relu);
at::Tensor py_pack_qkv_bf16(at::Tensor dq, at::Tensor dk, at::Tensor dv);
std::tuple<int, int, int, int, int, double> py_stats();
std::vector<std::string> py_report();
void py_reset_caches();
"""

    cu_route_gather = f"""#include "nemotron_tg_kernels.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace halo_tg {{

{route_gather_kernels}

void launch_route_hist(
    const void* experts, bool is_i64, int32_t* hist,
    int64_t n_rows, int n_local, int top_k, int n_blocks, cudaStream_t stream
) {{
    if (is_i64) {{
        route_hist_kernel<int64_t><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            static_cast<const int64_t*>(experts), hist, n_rows, n_local, top_k
        );
    }} else {{
        route_hist_kernel<int32_t><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            static_cast<const int32_t*>(experts), hist, n_rows, n_local, top_k
        );
    }}
}}

void launch_route_scan(
    const int32_t* hist, int32_t* offs, int32_t* block_base, int32_t* ok_out,
    int n_blocks, int n_local, int32_t n_valid, int scan_threads, cudaStream_t stream
) {{
    route_scan_kernel<<<1, scan_threads, 0, stream>>>(
        hist, offs, block_base, ok_out, n_blocks, n_local, n_valid
    );
}}

void launch_route_place_i32(
    const void* experts, bool e_i64, const void* weights, bool w_bf16,
    const int32_t* block_base, int32_t* dest_out, int32_t* sorted_token_idx,
    void* sorted_weights, int32_t* inv_map,
    int64_t n_rows, int n_local, int32_t n_valid, int top_k, int n_blocks, cudaStream_t stream
) {{
    if (e_i64 && !w_bf16) {{
        route_place_i32_kernel<int64_t, float><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            static_cast<const int64_t*>(experts), static_cast<const float*>(weights), block_base,
            dest_out, sorted_token_idx, static_cast<float*>(sorted_weights), inv_map,
            n_rows, n_local, n_valid, top_k
        );
    }} else if (e_i64 && w_bf16) {{
        route_place_i32_kernel<int64_t, uint16_t><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            static_cast<const int64_t*>(experts), static_cast<const uint16_t*>(weights), block_base,
            dest_out, sorted_token_idx, static_cast<uint16_t*>(sorted_weights), inv_map,
            n_rows, n_local, n_valid, top_k
        );
    }} else if (!e_i64 && !w_bf16) {{
        route_place_i32_kernel<int32_t, float><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            static_cast<const int32_t*>(experts), static_cast<const float*>(weights), block_base,
            dest_out, sorted_token_idx, static_cast<float*>(sorted_weights), inv_map,
            n_rows, n_local, n_valid, top_k
        );
    }} else {{
        route_place_i32_kernel<int32_t, uint16_t><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            static_cast<const int32_t*>(experts), static_cast<const uint16_t*>(weights), block_base,
            dest_out, sorted_token_idx, static_cast<uint16_t*>(sorted_weights), inv_map,
            n_rows, n_local, n_valid, top_k
        );
    }}
}}

void launch_route_unscatter_grad_w(
    const void* grad_sorted, bool w_bf16, const int32_t* dest, void* grad_out,
    int64_t n_slots, int32_t n_valid, cudaStream_t stream
) {{
    const int threads = 256;
    const int blocks = static_cast<int>((n_slots + threads - 1) / threads);
    if (w_bf16) {{
        route_unscatter_grad_w_kernel<uint16_t><<<blocks, threads, 0, stream>>>(
            static_cast<const uint16_t*>(grad_sorted), dest, static_cast<uint16_t*>(grad_out), n_slots, n_valid
        );
    }} else {{
        route_unscatter_grad_w_kernel<float><<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(grad_sorted), dest, static_cast<float*>(grad_out), n_slots, n_valid
        );
    }}
}}

void launch_gather_bf16_i32(
    const void* src, const int32_t* idx, void* out,
    int64_t n_out, int64_t hidden, bool use_vec8, cudaStream_t stream
) {{
    if (use_vec8) {{
        gather_bf16_i32_vec8_kernel<<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
            static_cast<const uint4*>(src), idx, static_cast<uint4*>(out), n_out, hidden >> 3
        );
    }} else {{
        gather_bf16_i32_scalar_kernel<<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
            static_cast<const uint16_t*>(src), idx, static_cast<uint16_t*>(out), n_out, hidden
        );
    }}
}}

void launch_gather_reduce_bf16_i32(
    const void* src, const void* weights, const int32_t* inv_map, void* out,
    int64_t n_out, int32_t n_src, int64_t hidden, int top_k,
    bool has_w, bool w_bf16, bool use_vec8, cudaStream_t stream
) {{
    if (use_vec8) {{
        const int64_t vec_h = hidden >> 3;
        if (!has_w) {{
            gather_reduce_bf16_i32_vec8_kernel<false, false><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                static_cast<const uint4*>(src), nullptr, inv_map, static_cast<uint4*>(out), n_out, n_src, vec_h, top_k
            );
        }} else if (w_bf16) {{
            gather_reduce_bf16_i32_vec8_kernel<true, true><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                static_cast<const uint4*>(src), weights, inv_map, static_cast<uint4*>(out), n_out, n_src, vec_h, top_k
            );
        }} else {{
            gather_reduce_bf16_i32_vec8_kernel<true, false><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                static_cast<const uint4*>(src), weights, inv_map, static_cast<uint4*>(out), n_out, n_src, vec_h, top_k
            );
        }}
    }} else {{
        if (!has_w) {{
            gather_reduce_bf16_i32_scalar_kernel<false, false><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src), nullptr, inv_map,
                static_cast<__nv_bfloat16*>(out), n_out, n_src, hidden, top_k
            );
        }} else if (w_bf16) {{
            gather_reduce_bf16_i32_scalar_kernel<true, true><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src), weights, inv_map,
                static_cast<__nv_bfloat16*>(out), n_out, n_src, hidden, top_k
            );
        }} else {{
            gather_reduce_bf16_i32_scalar_kernel<true, false><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src), weights, inv_map,
                static_cast<__nv_bfloat16*>(out), n_out, n_src, hidden, top_k
            );
        }}
    }}
}}

}}  // namespace halo_tg
"""

    cu_relu_meta = f"""#include "nemotron_tg_kernels.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace halo_tg {{

{relu_meta_kernels}

void launch_relu2_fwd_bf16(void* h, void* a, int64_t n_vec, bool write_r, cudaStream_t stream) {{
    const int threads = 256;
    const int blocks = static_cast<int>((n_vec + threads - 1) / threads);
    if (write_r) {{
        relu2_fwd_bf16_vec8_kernel<true><<<blocks, threads, 0, stream>>>(
            static_cast<uint4*>(h), static_cast<uint4*>(a), n_vec
        );
    }} else {{
        relu2_fwd_bf16_vec8_kernel<false><<<blocks, threads, 0, stream>>>(
            static_cast<uint4*>(h), static_cast<uint4*>(a), n_vec
        );
    }}
}}

void launch_relu2_adjoint_bwd_bf16(
    const void* r, void* u, const float* w, void* wa, float* dw,
    int64_t n_rows, int64_t vec_w, int need_dh, int need_wa, int need_dw, bool apply_relu, cudaStream_t stream
) {{
    if (apply_relu) {{
        relu2_adjoint_bwd_bf16_vec8_kernel<true><<<static_cast<unsigned int>(n_rows), 256, 0, stream>>>(
            static_cast<const uint4*>(r), static_cast<uint4*>(u), w, static_cast<uint4*>(wa), dw,
            n_rows, vec_w, need_dh, need_wa, need_dw
        );
    }} else {{
        relu2_adjoint_bwd_bf16_vec8_kernel<false><<<static_cast<unsigned int>(n_rows), 256, 0, stream>>>(
            static_cast<const uint4*>(r), static_cast<uint4*>(u), w, static_cast<uint4*>(wa), dw,
            n_rows, vec_w, need_dh, need_wa, need_dw
        );
    }}
}}

void launch_relu2_mlp_bwd_bf16(
    const void* r, void* da, void* a, int64_t n_vec, int need_a, bool apply_relu, cudaStream_t stream
) {{
    const int threads = 256;
    const int blocks = static_cast<int>((n_vec + threads - 1) / threads);
    if (apply_relu) {{
        relu2_mlp_bwd_bf16_vec8_kernel<true><<<blocks, threads, 0, stream>>>(
            static_cast<const uint4*>(r), static_cast<uint4*>(da), static_cast<uint4*>(a), n_vec, need_a
        );
    }} else {{
        relu2_mlp_bwd_bf16_vec8_kernel<false><<<blocks, threads, 0, stream>>>(
            static_cast<const uint4*>(r), static_cast<uint4*>(da), static_cast<uint4*>(a), n_vec, need_a
        );
    }}
}}

void launch_pack_qkv_bf16(
    const void* dq, const void* dk, const void* dv, void* out,
    int64_t n_tokens, int64_t vq, int64_t vk, int64_t vv, cudaStream_t stream
) {{
    pack_qkv_bf16_vec8_kernel<<<static_cast<unsigned int>(n_tokens), 256, 0, stream>>>(
        static_cast<const uint4*>(dq), static_cast<const uint4*>(dk), static_cast<const uint4*>(dv),
        static_cast<uint4*>(out), n_tokens, vq, vk, vv
    );
}}

void launch_tg_build_grouped_meta(
    const int32_t* offs, int E, int op_kind, int32_t K, int32_t N,
    const uint8_t* a_base, const uint8_t* b_base, uint8_t* d_base,
    const void** a_ptrs, const void** b_ptrs, void** d_ptrs,
    int32_t* ra, int32_t* ca, int32_t* lda,
    int32_t* rb, int32_t* cb, int32_t* ldb,
    int32_t* rd, int32_t* cd, int32_t* ldd,
    cudaStream_t stream
) {{
    int threads = 64;
    int blocks = (E + threads - 1) / threads;
    tg_build_grouped_meta_kernel<<<blocks, threads, 0, stream>>>(
        offs, E, op_kind, K, N, a_base, b_base, d_base,
        a_ptrs, b_ptrs, d_ptrs, ra, ca, lda, rb, cb, ldb, rd, cd, ldd
    );
}}

}}  // namespace halo_tg
"""

    # Place py_gemm_2d / py_grouped_mm / py_stats / py_report / py_reset_caches at global scope.
    py_entry_split = "at::Tensor py_gemm_2d("
    idx_py = host_cublaslt_body.find(py_entry_split)
    if idx_py < 0:
        raise ValueError("nemotron_tg: missing py_gemm_2d entry point")
    cublaslt_internal = host_cublaslt_body[:idx_py]
    cublaslt_exports = host_cublaslt_body[idx_py:]
    host_cublaslt = f"""#include "nemotron_tg_api.h"
#include "nemotron_tg_kernels.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {{
{host_cublaslt_head}
{cublaslt_internal}
}}  // namespace

{cublaslt_exports}
{host_stats_body}
"""

    host_launchers = """#include "nemotron_tg_api.h"
#include "nemotron_tg_kernels.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_route_hist_scan(
    at::Tensor experts, int n_local, int64_t n_valid
) {
    int dev = experts.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    const int64_t n_rows = experts.size(0);
    const int top_k = static_cast<int>(experts.size(1));
    const int n_blocks = static_cast<int>((n_rows + halo_tg::kRouteBlockRows - 1) / halo_tg::kRouteBlockRows);

    auto i32_opts = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, dev);
    at::Tensor offs = at::zeros({n_local}, i32_opts);
    at::Tensor ok = at::ones({1}, i32_opts);
    if (n_rows == 0) {
        if (n_valid != 0) ok.zero_();
        return {offs, at::empty({0, n_local}, i32_opts), ok};
    }

    at::Tensor hist = at::empty({n_blocks, n_local}, i32_opts);
    at::Tensor block_base = at::empty({n_blocks, n_local}, i32_opts);

    halo_tg::launch_route_hist(
        experts.data_ptr(), experts.scalar_type() == at::kLong, hist.data_ptr<int32_t>(),
        n_rows, n_local, top_k, n_blocks, stream
    );
    int scan_threads = std::min(halo_tg::kMaxRouteExperts, std::max(32, n_local));
    halo_tg::launch_route_scan(
        hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), block_base.data_ptr<int32_t>(),
        ok.data_ptr<int32_t>(), n_blocks, n_local, static_cast<int32_t>(n_valid), scan_threads, stream
    );
    return {offs, block_base, ok};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> py_route_place_i32(
    at::Tensor experts, at::Tensor weights, at::Tensor block_base, int n_local, int64_t n_valid
) {
    int dev = experts.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    const int64_t n_rows = experts.size(0);
    const int top_k = static_cast<int>(experts.size(1));
    auto i32_opts = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, dev);

    at::Tensor dest = at::empty({n_rows * top_k}, i32_opts);
    at::Tensor sorted_token_idx = at::empty({n_valid}, i32_opts);
    at::Tensor sorted_weights = at::empty({n_valid}, weights.options());
    at::Tensor inv_map = at::empty({n_rows, top_k}, i32_opts);
    if (n_rows == 0) {
        return {dest, sorted_token_idx, sorted_weights, inv_map};
    }

    const int n_blocks = static_cast<int>((n_rows + halo_tg::kRouteBlockRows - 1) / halo_tg::kRouteBlockRows);
    halo_tg::launch_route_place_i32(
        experts.data_ptr(), experts.scalar_type() == at::kLong,
        weights.data_ptr(), weights.scalar_type() == at::kBFloat16,
        block_base.data_ptr<int32_t>(), dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int32_t>(),
        sorted_weights.data_ptr(), inv_map.data_ptr<int32_t>(),
        n_rows, n_local, static_cast<int32_t>(n_valid), top_k, n_blocks, stream
    );
    return {dest, sorted_token_idx, sorted_weights, inv_map};
}

at::Tensor py_route_unscatter_grad_w(at::Tensor grad_sorted, at::Tensor dest, int64_t n_valid) {
    int dev = dest.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int64_t n_slots = dest.numel();
    at::Tensor out = at::empty({n_slots}, grad_sorted.options());
    if (n_slots == 0) return out;
    halo_tg::launch_route_unscatter_grad_w(
        grad_sorted.data_ptr(), grad_sorted.scalar_type() == at::kBFloat16,
        dest.data_ptr<int32_t>(), out.data_ptr(), n_slots, static_cast<int32_t>(n_valid), stream
    );
    return out;
}

at::Tensor py_gather_bf16_i32(at::Tensor src, at::Tensor idx) {
    int dev = src.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int64_t n_out = idx.size(0);
    const int64_t hidden = src.size(1);
    at::Tensor out = at::empty({n_out, hidden}, src.options());
    if (n_out == 0 || hidden == 0) return out;
    bool use_vec8 = ((hidden & 7) == 0) && ((reinterpret_cast<uintptr_t>(src.data_ptr()) & 15u) == 0u);
    halo_tg::launch_gather_bf16_i32(src.data_ptr(), idx.data_ptr<int32_t>(), out.data_ptr(), n_out, hidden, use_vec8, stream);
    return out;
}

at::Tensor py_gather_reduce_bf16_i32(
    at::Tensor src, at::Tensor inv_map, std::optional<at::Tensor> weights_opt
) {
    int dev = src.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int64_t n_out = inv_map.size(0);
    const int top_k = static_cast<int>(inv_map.size(1));
    const int32_t n_src = static_cast<int32_t>(src.size(0));
    const int64_t hidden = src.size(1);
    at::Tensor out = at::empty({n_out, hidden}, src.options());
    if (n_out == 0 || hidden == 0) return out;

    const bool has_w = weights_opt.has_value() && weights_opt->defined();
    const bool w_bf16 = has_w && (weights_opt->scalar_type() == at::kBFloat16);
    const void* w_ptr = has_w ? weights_opt->data_ptr() : nullptr;
    const bool use_vec8 =
        ((hidden & 7) == 0) && (top_k <= halo_tg::kMaxRouteTopK) &&
        ((reinterpret_cast<uintptr_t>(src.data_ptr()) & 15u) == 0u);
    halo_tg::launch_gather_reduce_bf16_i32(
        src.data_ptr(), w_ptr, inv_map.data_ptr<int32_t>(), out.data_ptr(),
        n_out, n_src, hidden, top_k, has_w, w_bf16, use_vec8, stream
    );
    return out;
}

at::Tensor py_relu2_fwd_bf16(at::Tensor h, bool write_r) {
    int dev = h.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    at::Tensor a = at::empty_like(h);
    const int64_t numel = h.numel();
    if (numel == 0) return a;
    halo_tg::launch_relu2_fwd_bf16(h.data_ptr(), a.data_ptr(), numel >> 3, write_r, stream);
    return a;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_relu2_adjoint_bwd_bf16(
    at::Tensor r, at::Tensor u, at::Tensor w, bool need_dh, bool need_wa, bool need_dw, bool apply_relu
) {
    int dev = r.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int64_t n_rows = r.size(0);
    const int64_t width = r.size(1);
    at::Tensor wa = need_wa ? at::empty_like(r) : u;
    at::Tensor dw = need_dw ? at::empty({n_rows}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev)) : w;
    if (n_rows > 0 && width > 0) {
        halo_tg::launch_relu2_adjoint_bwd_bf16(
            r.data_ptr(), u.data_ptr(), w.data_ptr<float>(), wa.data_ptr(), dw.data_ptr<float>(),
            n_rows, width >> 3, int(need_dh), int(need_wa), int(need_dw), apply_relu, stream
        );
    }
    return {u, wa, dw};
}

at::Tensor py_relu2_mlp_bwd_bf16(at::Tensor r, at::Tensor da, bool need_a, bool apply_relu) {
    int dev = r.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    at::Tensor a = need_a ? at::empty_like(r) : da;
    const int64_t numel = r.numel();
    if (numel > 0) {
        halo_tg::launch_relu2_mlp_bwd_bf16(
            r.data_ptr(), da.data_ptr(), a.data_ptr(), numel >> 3, int(need_a), apply_relu, stream
        );
    }
    return a;
}

at::Tensor py_pack_qkv_bf16(at::Tensor dq, at::Tensor dk, at::Tensor dv) {
    int dev = dq.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int64_t n_tok = dq.size(0);
    const int64_t nq = dq.size(1);
    const int64_t nk = dk.size(1);
    const int64_t nv = dv.size(1);
    at::Tensor out = at::empty({n_tok, nq + nk + nv}, dq.options());
    if (n_tok == 0) return out;
    halo_tg::launch_pack_qkv_bf16(
        dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), out.data_ptr(),
        n_tok, nq >> 3, nk >> 3, nv >> 3, stream
    );
    return out;
}
"""

    bindings_cpp = f"""#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include "nemotron_tg_api.h"
namespace py = pybind11;

{bindings_body}
"""

    if minimal_headers:
        tg_api_h = tg_api_h.replace("#include <ATen/ATen.h>", "#include <ATen/core/Tensor.h>", 1)
        host_cublaslt = host_cublaslt.replace(
            "#include <ATen/ATen.h>",
            "#include <ATen/core/Tensor.h>\n"
            "#include <ATen/TensorOperators.h>\n"
            "#include <ATen/ops/empty.h>\n"
            "#include <ATen/ops/empty_like.h>\n"
            "#include <ATen/ops/zeros.h>\n"
            "#include <ATen/ops/mm.h>\n"
            "#include <ATen/ops/addmm.h>\n"
            "#include <ATen/ops/_grouped_mm.h>",
            1,
        )
        host_launchers = host_launchers.replace(
            "#include <ATen/ATen.h>",
            "#include <ATen/core/Tensor.h>\n"
            "#include <ATen/TensorOperators.h>\n"
            "#include <ATen/ops/empty.h>\n"
            "#include <ATen/ops/empty_like.h>\n"
            "#include <ATen/ops/zeros.h>\n"
            "#include <ATen/ops/ones.h>",
            1,
        )
        bindings_cpp = _TG_CPYTHON_BINDINGS_CPP

    return {
        "nemotron_tg_kernels.h": tg_kernels_h,
        "nemotron_tg_api.h": tg_api_h,
        "cu_tg_route_gather.cu": cu_route_gather,
        "cu_tg_relu_meta.cu": cu_relu_meta,
        "host_tg_cublaslt.cpp": host_cublaslt,
        "host_tg_launchers.cpp": host_launchers,
        "bindings.cpp": bindings_cpp,
    }


# ---------------------------------------------------------------------------
# 2. Multi-TU source generator for blockwise_fp8_sm90
# ---------------------------------------------------------------------------


def generate_blockwise_fp8_multi_tu_sources(
    cuda_src: str, bindings_src: str, *, minimal_headers: bool = False
) -> dict[str, str]:
    """Split ``SM90_BLOCKWISE_FP8_CUDA_SRC`` + bindings into 2 pure-CUDA ``.cu`` TUs and 2 host ``.cpp`` TUs."""
    # Extract device helpers & constants verbatim.
    dev_helpers = _slice_between(
        cuda_src,
        "__device__ __forceinline__ float bf16_to_f32(",
        "// ----------------------------------------------------------------------------\n// 1. 2D Activation",
        label="fp8:dev_helpers",
    )
    meta_structs = _slice_between(
        cuda_src,
        "struct GroupedFwdMeta {",
        "__device__ __forceinline__ int find_expert_for_cta(",
        label="fp8:meta_structs",
    )
    find_cta_helper = _slice_between(
        cuda_src,
        "__device__ __forceinline__ int find_expert_for_cta(",
        "__global__ void quantize_grouped_1x128_fwd_kernel(",
        label="fp8:find_cta",
    )

    # Strip all 8 __global__ kernel definitions out of a copy of cuda_src to form pure-C++ host_fp8.cpp.
    host_src = cuda_src
    k_q1x128, host_src = _strip_global_kernel_def(
        host_src, "__global__ void quantize_1x128_2d_bf16_kernel(", label="fp8:q1x128"
    )
    k_q1x128t, host_src = _strip_global_kernel_def(
        host_src, "__global__ void quantize_1x128_t_2d_bf16_kernel(", label="fp8:q1x128t"
    )
    k_q128x128, host_src = _strip_global_kernel_def(
        host_src,
        "template <bool TRANSPOSE_OUT>\n__global__ void quantize_128x128_3d_bf16_kernel(",
        label="fp8:q128x128",
    )
    k_deq1x128, host_src = _strip_global_kernel_def(
        host_src, "__global__ void dequant_1x128_f32_kernel(", label="fp8:deq1x128"
    )
    k_deq128x128, host_src = _strip_global_kernel_def(
        host_src, "__global__ void dequant_128x128_f32_kernel(", label="fp8:deq128x128"
    )
    k_qgrp_fwd, host_src = _strip_global_kernel_def(
        host_src, "__global__ void quantize_grouped_1x128_fwd_kernel(", label="fp8:qgrp_fwd"
    )
    k_unpad_grp, host_src = _strip_global_kernel_def(
        host_src, "__global__ void unpad_grouped_rows_bf16_kernel(", label="fp8:unpad_grp"
    )
    k_qgrp_t, host_src = _strip_global_kernel_def(
        host_src, "__global__ void quantize_grouped_1x128_t_kernel(", label="fp8:qgrp_t"
    )

    # Remove device-only helpers and meta structs from host_src (they live in headers / .cu TUs).
    host_src = _replace_once(host_src, dev_helpers, "", label="fp8:strip_dev_helpers")
    host_src = _replace_once(host_src, meta_structs, "", label="fp8:strip_meta_structs")
    host_src = _replace_once(host_src, find_cta_helper, "", label="fp8:strip_find_cta")
    # Remove duplicate constexpr definitions that move to fp8_kernels.h.
    host_src = _replace_once(
        host_src,
        "constexpr int kMaxGroupedExperts = 64;\n",
        "",
        label="fp8:strip_max_grouped_experts",
    )

    # Replace the 14 <<<...>>> kernel launch sites in host_src with calls into fp8_kernels.h.
    launch_rewrites = [
        (
            "quantize_1x128_2d_bf16_kernel<<<grid, 128, 0, stream>>>(\n"
            "            reinterpret_cast<const __nv_bfloat16*>(x2d.data_ptr()),\n"
            "            reinterpret_cast<__nv_fp8_storage_t*>(q.data_ptr()),\n"
            "            scale_t.data_ptr<float>(),\n"
            "            M, m_pad, K, x2d.stride(0));",
            "launch_quantize_1x128_2d(x2d.data_ptr(), q.data_ptr(), scale_t.data_ptr<float>(),\n"
            "            M, m_pad, K, x2d.stride(0), kb, stream);",
        ),
        (
            "quantize_1x128_t_2d_bf16_kernel<<<grid, block, 0, stream>>>(\n"
            "            reinterpret_cast<const __nv_bfloat16*>(x2d.data_ptr()),\n"
            "            reinterpret_cast<__nv_fp8_storage_t*>(q_cm.data_ptr()),\n"
            "            scale_raw.data_ptr<float>(),\n"
            "            T, t_pad, C, x2d.stride(0));",
            "launch_quantize_1x128_t_2d(x2d.data_ptr(), q_cm.data_ptr(), scale_raw.data_ptr<float>(),\n"
            "            T, t_pad, C, x2d.stride(0), tb, stream);",
        ),
        (
            "quantize_128x128_3d_bf16_kernel<false><<<grid, block, 0, stream>>>(\n"
            "                reinterpret_cast<const __nv_bfloat16*>(w2d.data_ptr()),\n"
            "                reinterpret_cast<__nv_fp8_storage_t*>(q.data_ptr()),\n"
            "                s_raw.data_ptr<float>(),\n"
            "                N, K, 0, w2d.stride(0), w2d.stride(1), nb, kb, nb4, kb4);",
            "launch_quantize_128x128_3d(false, w2d.data_ptr(), q.data_ptr(), s_raw.data_ptr<float>(),\n"
            "                N, K, 0, w2d.stride(0), w2d.stride(1), nb, kb, nb4, kb4, kb, nb, 1, stream);",
        ),
        (
            "quantize_128x128_3d_bf16_kernel<true><<<grid, block, 0, stream>>>(\n"
            "                reinterpret_cast<const __nv_bfloat16*>(w2d.data_ptr()),\n"
            "                reinterpret_cast<__nv_fp8_storage_t*>(q.data_ptr()),\n"
            "                s_raw.data_ptr<float>(),\n"
            "                N, K, 0, w2d.stride(0), w2d.stride(1), nb, kb, nb4, kb4);",
            "launch_quantize_128x128_3d(true, w2d.data_ptr(), q.data_ptr(), s_raw.data_ptr<float>(),\n"
            "                N, K, 0, w2d.stride(0), w2d.stride(1), nb, kb, nb4, kb4, kb, nb, 1, stream);",
        ),
        (
            "quantize_128x128_3d_bf16_kernel<false><<<grid, dim3(32, 8), 0, stream>>>(\n"
            "                    reinterpret_cast<const __nv_bfloat16*>(w3.data_ptr()),\n"
            "                    reinterpret_cast<__nv_fp8_storage_t*>(q_enk.data_ptr()),\n"
            "                    s_fwd.data_ptr<float>(),\n"
            "                    N, K, w3.stride(0), w3.stride(2), w3.stride(1), nb, kb, nb4, kb4);",
            "launch_quantize_128x128_3d(false, w3.data_ptr(), q_enk.data_ptr(), s_fwd.data_ptr<float>(),\n"
            "                    N, K, w3.stride(0), w3.stride(2), w3.stride(1), nb, kb, nb4, kb4, kb, nb, E, stream);",
        ),
        (
            "quantize_128x128_3d_bf16_kernel<true><<<grid, dim3(32, 8), 0, stream>>>(\n"
            "                    reinterpret_cast<const __nv_bfloat16*>(w3.data_ptr()),\n"
            "                    reinterpret_cast<__nv_fp8_storage_t*>(q_enk.data_ptr()),\n"
            "                    s_fwd.data_ptr<float>(),\n"
            "                    K, N, w3.stride(0), w3.stride(1), w3.stride(2), kb, nb, kb4, nb4);",
            "launch_quantize_128x128_3d(true, w3.data_ptr(), q_enk.data_ptr(), s_fwd.data_ptr<float>(),\n"
            "                    K, N, w3.stride(0), w3.stride(1), w3.stride(2), kb, nb, kb4, nb4, nb, kb, E, stream);",
        ),
        (
            "quantize_128x128_3d_bf16_kernel<true><<<grid, dim3(32, 8), 0, stream>>>(\n"
            "                    reinterpret_cast<const __nv_bfloat16*>(w3.data_ptr()),\n"
            "                    reinterpret_cast<__nv_fp8_storage_t*>(q_ekn.data_ptr()),\n"
            "                    s_bwd.data_ptr<float>(),\n"
            "                    N, K, w3.stride(0), w3.stride(2), w3.stride(1), nb, kb, nb4, kb4);",
            "launch_quantize_128x128_3d(true, w3.data_ptr(), q_ekn.data_ptr(), s_bwd.data_ptr<float>(),\n"
            "                    N, K, w3.stride(0), w3.stride(2), w3.stride(1), nb, kb, nb4, kb4, kb, nb, E, stream);",
        ),
        (
            "quantize_128x128_3d_bf16_kernel<false><<<grid, dim3(32, 8), 0, stream>>>(\n"
            "                    reinterpret_cast<const __nv_bfloat16*>(w3.data_ptr()),\n"
            "                    reinterpret_cast<__nv_fp8_storage_t*>(q_ekn.data_ptr()),\n"
            "                    s_bwd.data_ptr<float>(),\n"
            "                    K, N, w3.stride(0), w3.stride(1), w3.stride(2), kb, nb, kb4, nb4);",
            "launch_quantize_128x128_3d(false, w3.data_ptr(), q_ekn.data_ptr(), s_bwd.data_ptr<float>(),\n"
            "                    K, N, w3.stride(0), w3.stride(1), w3.stride(2), kb, nb, kb4, nb4, nb, kb, E, stream);",
        ),
        (
            "dequant_1x128_f32_kernel<<<static_cast<unsigned>(ceil_div(total, 256)), 256, 0, stream>>>(\n"
            "            reinterpret_cast<const __nv_fp8_storage_t*>(q.data_ptr()),\n"
            "            scale_t.data_ptr<float>(),\n"
            "            out.data_ptr<float>(),\n"
            "            rows, m_pad, K);",
            "launch_dequant_1x128_f32(q.data_ptr(), scale_t.data_ptr<float>(), out.data_ptr<float>(),\n"
            "            rows, m_pad, K, stream);",
        ),
        (
            "dequant_128x128_f32_kernel<<<static_cast<unsigned>(ceil_div(total, 256)), 256, 0, stream>>>(\n"
            "            reinterpret_cast<const __nv_fp8_storage_t*>(q.data_ptr()),\n"
            "            s_raw.data_ptr<float>(),\n"
            "            out.data_ptr<float>(),\n"
            "            R, C, s_raw.size(1));",
            "launch_dequant_128x128_f32(q.data_ptr(), s_raw.data_ptr<float>(), out.data_ptr<float>(),\n"
            "            R, C, s_raw.size(1), stream);",
        ),
        (
            "quantize_grouped_1x128_fwd_kernel<<<q_grid, 128, 0, main_stream>>>(\n"
            "        reinterpret_cast<const __nv_bfloat16*>(A_bf16.data_ptr()),\n"
            "        reinterpret_cast<__nv_fp8_storage_t*>(aq_buf.data_ptr()),\n"
            "        as_buf.data_ptr<float>(),\n"
            "        K_in, A_bf16.stride(0), meta);",
            "launch_quantize_grouped_1x128_fwd(A_bf16.data_ptr(), aq_buf.data_ptr(), as_buf.data_ptr<float>(),\n"
            "        K_in, A_bf16.stride(0), meta, kb, total_ctas_y, main_stream);",
        ),
        (
            "unpad_grouped_rows_bf16_kernel<<<u_grid, 256, 0, main_stream>>>(\n"
            "            reinterpret_cast<const __nv_bfloat16*>(out_target.data_ptr()),\n"
            "            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),\n"
            "            N_out, meta);",
            "launch_unpad_grouped_rows_bf16(out_target.data_ptr(), out.data_ptr(), N_out, meta,\n"
            "            total_ctas_y, main_stream);",
        ),
        (
            "quantize_grouped_1x128_t_kernel<<<dim3(static_cast<unsigned>(ceil_div(K, 32)), static_cast<unsigned>(total_tb)), dim3(32, 8), 0, main_stream>>>(\n"
            "        reinterpret_cast<const __nv_bfloat16*>(A_bf16.data_ptr()),\n"
            "        reinterpret_cast<__nv_fp8_storage_t*>(qa_buf.data_ptr()),\n"
            "        sa_buf.data_ptr<float>(),\n"
            "        K, A_bf16.stride(0), meta_a);",
            "launch_quantize_grouped_1x128_t(A_bf16.data_ptr(), qa_buf.data_ptr(), sa_buf.data_ptr<float>(),\n"
            "        K, A_bf16.stride(0), meta_a, total_tb, main_stream);",
        ),
        (
            "quantize_grouped_1x128_t_kernel<<<dim3(static_cast<unsigned>(ceil_div(N, 32)), static_cast<unsigned>(total_tb)), dim3(32, 8), 0, main_stream>>>(\n"
            "        reinterpret_cast<const __nv_bfloat16*>(B_bf16.data_ptr()),\n"
            "        reinterpret_cast<__nv_fp8_storage_t*>(qb_buf.data_ptr()),\n"
            "        sb_buf.data_ptr<float>(),\n"
            "        N, B_bf16.stride(0), meta_b);",
            "launch_quantize_grouped_1x128_t(B_bf16.data_ptr(), qb_buf.data_ptr(), sb_buf.data_ptr<float>(),\n"
            "        N, B_bf16.stride(0), meta_b, total_tb, main_stream);",
        ),
    ]
    for i, (old, new) in enumerate(launch_rewrites):
        host_src = _replace_once(host_src, old, new, label=f"fp8:launch_{i}")
    # Also drop unused local dim3 grid/block variables if needed? g++ compiles dim3 fine since <cuda_runtime.h> is included.
    if "<<<" in host_src:
        raise ValueError("fp8: remaining CUDA launch syntax in host_fp8.cpp")

    # Separate standalone C++ wrappers from PYBIND11_MODULE (dropping closing anonymous namespace brace).
    py_funcs = _slice_between(
        bindings_src,
        "std::tuple<at::Tensor, at::Tensor> quantize_1x128_2d_py(",
        "}  // namespace",
        label="fp8:py_funcs",
    )
    pybind_block = _slice_between(
        bindings_src,
        "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)",
        None,
        label="fp8:pybind",
    )

    fp8_kernels_h = f"""#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace halo_sm90_fp8 {{

constexpr int kMaxGroupedExperts = 64;

{meta_structs}

void launch_quantize_1x128_2d(
    const void* x, void* q, float* scale_t,
    int64_t M, int64_t m_pad, int64_t K, int64_t stride_m, int64_t kb, cudaStream_t stream
);
void launch_quantize_1x128_t_2d(
    const void* x, void* q_cm, float* scale_raw,
    int64_t T, int64_t t_pad, int64_t C, int64_t stride_t, int64_t tb, cudaStream_t stream
);
void launch_quantize_128x128_3d(
    bool transpose_out, const void* w, void* q, float* scale_raw,
    int64_t R, int64_t C, int64_t s_e, int64_t s_r, int64_t s_c,
    int64_t rb, int64_t cb, int64_t rb4, int64_t cb4,
    int64_t gx, int64_t gy, int64_t gz, cudaStream_t stream
);
void launch_dequant_1x128_f32(
    const void* q, const float* scale_t, float* out,
    int64_t M, int64_t m_pad, int64_t K, cudaStream_t stream
);
void launch_dequant_128x128_f32(
    const void* q, const float* scale_raw, float* out,
    int64_t R, int64_t C, int64_t cb4, cudaStream_t stream
);
void launch_quantize_grouped_1x128_fwd(
    const void* x, void* q, float* scale_buf,
    int64_t K, int64_t stride_m, GroupedFwdMeta meta,
    int64_t kb, int32_t total_ctas_y, cudaStream_t stream
);
void launch_unpad_grouped_rows_bf16(
    const void* src_pad, void* dst_unpad, int64_t N, GroupedFwdMeta meta,
    int32_t total_ctas_y, cudaStream_t stream
);
void launch_quantize_grouped_1x128_t(
    const void* x, void* q_buf, float* s_buf,
    int64_t C, int64_t stride_t, GroupedWgradMeta meta,
    int32_t total_tb, cudaStream_t stream
);

}}  // namespace halo_sm90_fp8
"""

    fp8_api_h = """#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

std::tuple<at::Tensor, at::Tensor> quantize_1x128_2d_py(const at::Tensor& x);
std::tuple<at::Tensor, at::Tensor> quantize_1x128_t_2d_py(const at::Tensor& x);
std::tuple<at::Tensor, at::Tensor> quantize_128x128_2d_py(const at::Tensor& w, bool transpose_out);
std::tuple<at::Tensor, at::Tensor> quantize_128x128_3d_py(const at::Tensor& w, bool for_dgrad);
at::Tensor fp8_mm_fwd_py(const at::Tensor& x, const at::Tensor& w, int64_t fp8_mode);
at::Tensor fp8_mm_dgrad_py(const at::Tensor& dy, const at::Tensor& w, int64_t fp8_mode);
at::Tensor fp8_mm_dgrad_prequant_w_py(
    const at::Tensor& dy, const at::Tensor& wq_dgrad, const at::Tensor& ws_dgrad, int64_t fp8_mode
);
at::Tensor fp8_mm_wgrad_py(const at::Tensor& dy, const at::Tensor& x, int64_t fp8_mode, bool fp32_out);
at::Tensor fp8_grouped_mm_fwd_py(
    const at::Tensor& a, const at::Tensor& w_ekn, const at::Tensor& offs,
    const std::optional<at::Tensor>& offs_cpu, int64_t fp8_mode, bool use_grouped_mm_bf16
);
at::Tensor fp8_grouped_mm_dgrad_py(
    const at::Tensor& dy, const at::Tensor& w_ekn, const at::Tensor& offs,
    const std::optional<at::Tensor>& offs_cpu, int64_t fp8_mode, bool use_grouped_mm_bf16
);
at::Tensor fp8_grouped_mm_wgrad_py(
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& offs,
    const std::optional<at::Tensor>& offs_cpu, int64_t E, int64_t fp8_mode, bool use_grouped_mm_bf16
);
std::vector<int64_t> probe_sm90_caps_py(int64_t device_index);
"""

    cu_fp8_2d = f"""#include "fp8_kernels.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace halo_sm90_fp8 {{

constexpr float kFp8Max = 448.0f;
constexpr float kMinAmax = 1e-30f;

{dev_helpers}

{k_q1x128}

{k_q1x128t}

{k_q128x128}

{k_deq1x128}

{k_deq128x128}

void launch_quantize_1x128_2d(
    const void* x, void* q, float* scale_t,
    int64_t M, int64_t m_pad, int64_t K, int64_t stride_m, int64_t kb, cudaStream_t stream
) {{
    dim3 grid(static_cast<unsigned>(kb), static_cast<unsigned>(m_pad / 4));
    quantize_1x128_2d_bf16_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_fp8_storage_t*>(q), scale_t, M, m_pad, K, stride_m
    );
}}

void launch_quantize_1x128_t_2d(
    const void* x, void* q_cm, float* scale_raw,
    int64_t T, int64_t t_pad, int64_t C, int64_t stride_t, int64_t tb, cudaStream_t stream
) {{
    dim3 grid(static_cast<unsigned>((C + 31) / 32), static_cast<unsigned>(tb));
    dim3 block(32, 8);
    quantize_1x128_t_2d_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_fp8_storage_t*>(q_cm), scale_raw, T, t_pad, C, stride_t
    );
}}

void launch_quantize_128x128_3d(
    bool transpose_out, const void* w, void* q, float* scale_raw,
    int64_t R, int64_t C, int64_t s_e, int64_t s_r, int64_t s_c,
    int64_t rb, int64_t cb, int64_t rb4, int64_t cb4,
    int64_t gx, int64_t gy, int64_t gz, cudaStream_t stream
) {{
    dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(gz));
    dim3 block(32, 8);
    if (transpose_out) {{
        quantize_128x128_3d_bf16_kernel<true><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(w), static_cast<__nv_fp8_storage_t*>(q), scale_raw,
            R, C, s_e, s_r, s_c, rb, cb, rb4, cb4
        );
    }} else {{
        quantize_128x128_3d_bf16_kernel<false><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(w), static_cast<__nv_fp8_storage_t*>(q), scale_raw,
            R, C, s_e, s_r, s_c, rb, cb, rb4, cb4
        );
    }}
}}

void launch_dequant_1x128_f32(
    const void* q, const float* scale_t, float* out,
    int64_t M, int64_t m_pad, int64_t K, cudaStream_t stream
) {{
    const int64_t total = M * K;
    dequant_1x128_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_fp8_storage_t*>(q), scale_t, out, M, m_pad, K
    );
}}

void launch_dequant_128x128_f32(
    const void* q, const float* scale_raw, float* out,
    int64_t R, int64_t C, int64_t cb4, cudaStream_t stream
) {{
    const int64_t total = R * C;
    dequant_128x128_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_fp8_storage_t*>(q), scale_raw, out, R, C, cb4
    );
}}

}}  // namespace halo_sm90_fp8
"""

    cu_fp8_grouped = f"""#include "fp8_kernels.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace halo_sm90_fp8 {{

constexpr float kFp8Max = 448.0f;
constexpr float kMinAmax = 1e-30f;

{dev_helpers}

{find_cta_helper}

{k_qgrp_fwd}

{k_unpad_grp}

{k_qgrp_t}

void launch_quantize_grouped_1x128_fwd(
    const void* x, void* q, float* scale_buf,
    int64_t K, int64_t stride_m, GroupedFwdMeta meta,
    int64_t kb, int32_t total_ctas_y, cudaStream_t stream
) {{
    dim3 q_grid(static_cast<unsigned>(kb), static_cast<unsigned>(total_ctas_y));
    quantize_grouped_1x128_fwd_kernel<<<q_grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_fp8_storage_t*>(q), scale_buf, K, stride_m, meta
    );
}}

void launch_unpad_grouped_rows_bf16(
    const void* src_pad, void* dst_unpad, int64_t N, GroupedFwdMeta meta,
    int32_t total_ctas_y, cudaStream_t stream
) {{
    dim3 u_grid(1u, static_cast<unsigned>(total_ctas_y));
    unpad_grouped_rows_bf16_kernel<<<u_grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_pad), static_cast<__nv_bfloat16*>(dst_unpad), N, meta
    );
}}

void launch_quantize_grouped_1x128_t(
    const void* x, void* q_buf, float* s_buf,
    int64_t C, int64_t stride_t, GroupedWgradMeta meta,
    int32_t total_tb, cudaStream_t stream
) {{
    dim3 grid(static_cast<unsigned>((C + 31) / 32), static_cast<unsigned>(total_tb));
    quantize_grouped_1x128_t_kernel<<<grid, dim3(32, 8), 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_fp8_storage_t*>(q_buf), s_buf, C, stride_t, meta
    );
}}

}}  // namespace halo_sm90_fp8
"""

    host_fp8_cpp = f"""#include "fp8_kernels.h"
#include "fp8_api.h"
#include <ATen/core/grad_mode.h>
{host_src}

{py_funcs}
"""

    bindings_cpp = f"""#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include "fp8_api.h"
namespace py = pybind11;

{pybind_block}
"""

    if minimal_headers:
        fp8_api_h = fp8_api_h.replace("#include <ATen/ATen.h>", "#include <ATen/core/Tensor.h>", 1)
        host_fp8_cpp = host_fp8_cpp.replace(
            "#include <ATen/ATen.h>",
            "#include <ATen/core/Tensor.h>\n"
            "#include <ATen/TensorOperators.h>\n"
            "#include <ATen/ops/empty.h>\n"
            "#include <ATen/ops/zeros.h>\n"
            "#include <ATen/ops/arange.h>\n"
            "#include <ATen/ops/mm.h>\n"
            "#include <ATen/ops/allclose.h>\n"
            "#include <ATen/ops/isfinite.h>",
            1,
        )
        bindings_cpp = _FP8_CPYTHON_BINDINGS_CPP

    return {
        "fp8_kernels.h": fp8_kernels_h,
        "fp8_api.h": fp8_api_h,
        "cu_fp8_2d.cu": cu_fp8_2d,
        "cu_fp8_grouped.cu": cu_fp8_grouped,
        "host_fp8.cpp": host_fp8_cpp,
        "bindings.cpp": bindings_cpp,
    }


# ---------------------------------------------------------------------------
# 3. Shared Content-Hashed Parallel Ninja Builder & Async Thread Manager
# ---------------------------------------------------------------------------


def _writable_jit_dir(tag: str) -> str:
    candidates = [
        os.path.join(data_path("cuda_ops"), tag),
        os.path.join(tempfile.gettempdir(), f"halo_cuda_ops_{os.getuid()}", tag),
    ]
    probe_name = f".write_probe.{os.getpid()}.{threading.get_ident()}"
    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            probe = os.path.join(path, probe_name)
            with open(probe, "w", encoding="utf-8"):
                pass
            with contextlib.suppress(FileNotFoundError):
                os.unlink(probe)
            return path
        except OSError:
            continue
    return tempfile.mkdtemp(prefix=f"halo_{tag}_")


def _resolve_arch_tag(arch_tag: str | None) -> str:
    if arch_tag is not None:
        return arch_tag
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return f"sm{major}{minor}"
    return "cpu"


def _compute_build_tag(kind: str, files: dict[str, str], arch_tag: str) -> str:
    h = hashlib.sha256()
    h.update(_BUILD_SCHEMA_VERSION.encode("utf-8"))
    h.update(kind.encode("utf-8"))
    for fname in sorted(files):
        h.update(fname.encode("utf-8"))
        h.update(b"\0")
        h.update(files[fname].encode("utf-8"))
        h.update(b"\0")
    src_hash = h.hexdigest()[:12]
    cuda_ver = (torch.version.cuda or "none").replace(".", "_")
    torch_ver = torch.__version__.split("+")[0].replace(".", "_")
    return f"{kind}_mtu_{src_hash}_pt{torch_ver}_cu{cuda_ver}_{arch_tag}"


def _load_existing_so(ext_name: str, so_path: str):
    spec = importlib.util.spec_from_file_location(ext_name, so_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _atomic_write_text(path: str, content: str) -> None:
    tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(content)
    os.replace(tmp_path, path)


def _write_if_changed(path: str, content: str) -> None:
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as fh:
                if fh.read() == content:
                    return
        except OSError:
            pass
    _atomic_write_text(path, content)


def _is_ready_so(so_path: str, ready_path: str) -> bool:
    return os.path.isfile(ready_path) and os.path.isfile(so_path) and os.path.getsize(so_path) > 0


def _build_or_load_parallel(
    kind: str,
    files: dict[str, str],
    arch_tag: str,
    *,
    extra_cuda_cflags: list[str],
    extra_cflags: list[str],
    extra_ldflags: list[str],
) -> tuple[Any, float, bool]:
    """Compile (once, flock-guarded, parallel multi-TU via ninja) or direct-load the cached ``.so``."""
    t0 = time.perf_counter()
    tag = _compute_build_tag(kind, files, arch_tag)
    ext_name = f"_halo_{tag}"
    build_dir = _writable_jit_dir(tag)
    so_path = os.path.join(build_dir, f"{ext_name}.so")
    ready_path = os.path.join(build_dir, ".build.ready")
    lock_path = os.path.join(build_dir, ".build.lock")

    # Fast path: warm shared library marked ready and non-empty.
    if _is_ready_so(so_path, ready_path):
        with open(lock_path, "a", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_SH)
            try:
                if _is_ready_so(so_path, ready_path):
                    mod = _load_existing_so(ext_name, so_path)
                    if mod is not None:
                        return mod, time.perf_counter() - t0, True
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    cpp_ext = importlib.import_module("torch.utils.cpp_extension")
    with open(lock_path, "a", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if _is_ready_so(so_path, ready_path):
                mod = _load_existing_so(ext_name, so_path)
                if mod is not None:
                    return mod, time.perf_counter() - t0, True

            # Discard any half-written artifact left by an interrupted build before invoking ninja.
            with contextlib.suppress(FileNotFoundError):
                os.unlink(ready_path)
            with contextlib.suppress(FileNotFoundError):
                os.unlink(so_path)

            compile_sources: list[str] = []
            for fname, content in sorted(files.items()):
                fpath = os.path.join(build_dir, fname)
                _write_if_changed(fpath, content)
                if fname.endswith((".cu", ".cpp")):
                    compile_sources.append(fpath)

            # Pass explicit -gencode in extra_cuda_cflags so cpp_ext never mutates or races on os.environ.
            cuda_cflags = list(extra_cuda_cflags)
            if re.fullmatch(r"sm\d{2,3}", arch_tag) and not any("arch" in flag for flag in cuda_cflags):
                digits = arch_tag[2:]
                cuda_cflags.append(f"-gencode=arch=compute_{digits},code=sm_{digits}")

            mod = cpp_ext.load(
                name=ext_name,
                sources=compile_sources,
                build_directory=build_dir,
                extra_cuda_cflags=cuda_cflags,
                extra_cflags=extra_cflags,
                extra_include_paths=[build_dir, "/usr/local/cuda/include"],
                extra_ldflags=extra_ldflags,
                with_cuda=True,
                verbose=False,
            )
            if os.path.isfile(so_path) and os.path.getsize(so_path) > 0:
                _atomic_write_text(ready_path, f"{ext_name}\n")
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    return mod, time.perf_counter() - t0, False


def _start_cuda_build_async(
    kind: str,
    files: dict[str, str],
    arch_tag: str | None,
    *,
    extra_cuda_cflags: list[str],
    extra_cflags: list[str],
    extra_ldflags: list[str],
) -> bool:
    arch = _resolve_arch_tag(arch_tag)
    cache_key = (kind, arch)
    with _build_lock:
        if cache_key in _ext_cache or cache_key in _pending_builds:
            return False

        def _worker(pending: _PendingCudaBuild) -> None:
            try:
                mod, dt, warm = _build_or_load_parallel(
                    kind,
                    files,
                    arch,
                    extra_cuda_cflags=extra_cuda_cflags,
                    extra_cflags=extra_cflags,
                    extra_ldflags=extra_ldflags,
                )
                pending.module = mod
                pending.build_s = dt
                pending.warm_hit = warm
            except BaseException as err:  # noqa: BLE001
                pending.error = err

        placeholder = threading.Thread(name=f"halo-{kind}-{arch}", daemon=True)
        pending = _PendingCudaBuild(kind=kind, arch_tag=arch, thread=placeholder)
        worker = threading.Thread(target=_worker, args=(pending,), name=f"halo-{kind}-{arch}", daemon=True)
        pending.thread = worker
        _pending_builds[cache_key] = pending
        worker.start()
        return True


def _wait_cuda_build(kind: str, arch_tag: str | None) -> tuple[Any | None, float, float, bool]:
    arch = _resolve_arch_tag(arch_tag)
    cache_key = (kind, arch)
    with _build_lock:
        if cache_key in _ext_cache:
            return _ext_cache[cache_key], 0.0, 0.0, True
        pending = _pending_builds.get(cache_key)
    if pending is None:
        return None, 0.0, 0.0, False
    t0 = time.perf_counter()
    pending.thread.join()
    wait_s = time.perf_counter() - t0
    with _build_lock:
        _pending_builds.pop(cache_key, None)
        if pending.error is None and pending.module is not None:
            _ext_cache[cache_key] = pending.module
    if pending.error is not None:
        raise pending.error
    return pending.module, wait_s, pending.build_s, pending.warm_hit


def _load_cuda_ops_parallel(
    kind: str,
    files: dict[str, str],
    arch_tag: str | None,
    *,
    extra_cuda_cflags: list[str],
    extra_cflags: list[str],
    extra_ldflags: list[str],
):
    arch = _resolve_arch_tag(arch_tag)
    cache_key = (kind, arch)
    with _build_lock:
        cached = _ext_cache.get(cache_key)
        if cached is not None:
            return cached
        has_pending = cache_key in _pending_builds
    if has_pending:
        mod, _wait_s, _build_s, _warm = _wait_cuda_build(kind, arch)
        if mod is not None:
            return mod
    mod, _build_s, _warm = _build_or_load_parallel(
        kind,
        files,
        arch,
        extra_cuda_cflags=extra_cuda_cflags,
        extra_cflags=extra_cflags,
        extra_ldflags=extra_ldflags,
    )
    with _build_lock:
        _ext_cache[cache_key] = mod
    return mod


def start_nemotron_tg_cuda_build_async(cuda_src: str, arch_tag: str | None = None) -> bool:
    """Launch multi-TU build of ``nemotron_tunable_gemm`` on a daemon thread. Returns ``True`` if launched."""
    fast = nemotron_cold_step1_opt_enabled()
    files = generate_nemotron_tg_multi_tu_sources(cuda_src, minimal_headers=fast)
    return _start_cuda_build_async(
        "nemotron_tg",
        files,
        arch_tag,
        extra_cuda_cflags=["-O3"],
        extra_cflags=["-O1"] if fast else ["-O2"],
        extra_ldflags=["-L/usr/local/cuda/lib64", "-lcublasLt", "-lcudart"],
    )


def wait_nemotron_tg_cuda_build(arch_tag: str | None = None) -> tuple[Any | None, float, float, bool]:
    """Join an active ``nemotron_tunable_gemm`` background build and return ``(mod, wait_s, build_s, warm_hit)``."""
    return _wait_cuda_build("nemotron_tg", arch_tag)


def load_nemotron_tg_cuda_ops_parallel(cuda_src: str, arch_tag: str | None = None):
    """Return the multi-TU ``nemotron_tunable_gemm`` module, joining any background build or building directly."""
    fast = nemotron_cold_step1_opt_enabled()
    files = generate_nemotron_tg_multi_tu_sources(cuda_src, minimal_headers=fast)
    return _load_cuda_ops_parallel(
        "nemotron_tg",
        files,
        arch_tag,
        extra_cuda_cflags=["-O3"],
        extra_cflags=["-O1"] if fast else ["-O2"],
        extra_ldflags=["-L/usr/local/cuda/lib64", "-lcublasLt", "-lcudart"],
    )


def start_blockwise_fp8_cuda_build_async(cuda_src: str, bindings_src: str, arch_tag: str | None = None) -> bool:
    """Launch multi-TU build of ``blockwise_fp8_sm90`` on a daemon thread. Returns ``True`` if launched."""
    fast = nemotron_cold_step1_opt_enabled()
    files = generate_blockwise_fp8_multi_tu_sources(cuda_src, bindings_src, minimal_headers=fast)
    return _start_cuda_build_async(
        "sm90_blk_fp8",
        files,
        arch_tag,
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        extra_cflags=["-O1"] if fast else ["-O2"],
        extra_ldflags=[],
    )


def wait_blockwise_fp8_cuda_build(arch_tag: str | None = None) -> tuple[Any | None, float, float, bool]:
    """Join an active ``blockwise_fp8_sm90`` background build and return ``(mod, wait_s, build_s, warm_hit)``."""
    return _wait_cuda_build("sm90_blk_fp8", arch_tag)


def load_blockwise_fp8_cuda_ops_parallel(cuda_src: str, bindings_src: str, arch_tag: str | None = None):
    """Return the multi-TU ``blockwise_fp8_sm90`` module, joining any background build or building directly."""
    fast = nemotron_cold_step1_opt_enabled()
    files = generate_blockwise_fp8_multi_tu_sources(cuda_src, bindings_src, minimal_headers=fast)
    return _load_cuda_ops_parallel(
        "sm90_blk_fp8",
        files,
        arch_tag,
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        extra_cflags=["-O1"] if fast else ["-O2"],
        extra_ldflags=[],
    )


def reset_nemotron_cuda_build_state() -> None:
    """Join any in-flight background Nemotron CUDA builds and clear process-local extension caches."""
    with _build_lock:
        keys = list(_pending_builds)
    for kind, arch in keys:
        with contextlib.suppress(Exception):
            _wait_cuda_build(kind, arch)
    with _build_lock:
        _pending_builds.clear()
        _ext_cache.clear()


__all__ = [
    "generate_blockwise_fp8_multi_tu_sources",
    "generate_nemotron_tg_multi_tu_sources",
    "load_blockwise_fp8_cuda_ops_parallel",
    "load_nemotron_tg_cuda_ops_parallel",
    "reset_nemotron_cuda_build_state",
    "start_blockwise_fp8_cuda_build_async",
    "start_nemotron_tg_cuda_build_async",
    "wait_blockwise_fp8_cuda_build",
    "wait_nemotron_tg_cuda_build",
]
