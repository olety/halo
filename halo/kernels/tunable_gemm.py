"""Runtime cuBLASLt/Triton GEMM autotuner for 2D bf16/fp32 projections and SM90+ grouped MoE GEMMs.

Gated behind ``HALO_TUNABLE_GEMM=1`` (off by default); zero shipped tuning tables, zero host-device sync on the hot
path, CUDA Graph capture safe, and per-shape zero-regression guarded against PyTorch's default kernels."""

from __future__ import annotations

import atexit
import importlib
import logging
import os
import shutil
import statistics
import tempfile
from typing import Any

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import (
    env_flag,
    qwen3_async_precompile_enabled,
    tunable_gemm_cache_enabled,
    tunable_gemm_fixed_shapes_only_enabled,
)
from halo.kernels.tunable_gemm_build import load_tunable_gemm_extension_parallel
from halo.kernels.tunable_gemm_cache import (
    build_or_load_cached_torch_extension,
    load_cached_fast2d_backend,
    start_fast2d_prebuild_async,
)

logger = logging.getLogger(__name__)

# Switchable backend ids for grouped_mm runtime selection.
_GRP_TORCH = 0
_GRP_CUBLASLT = 1
_GRP_TRITON = 2

# Minimum inner/outer dimension for nn.Linear patching (skips tiny MoE routers, keeping routing bit-identical).
MIN_TUNABLE_LINEAR_DIM = 128
# Minimum MAC volume (M * K * N) for raw 2D GEMM tuning (skips microsecond warmup-only shapes).
_MIN_TUNABLE_MM_MACS = 8_000_000
_MIN_TUNABLE_MM_DIM = 32

# Plain tensor classes (excluding DTensor and custom subclasses); checked without importing torch.distributed.
_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)

# Module-level runtime state (lowercase per Halo convention).
# Read once at import via Halo's env helper (zero per-call env overhead on hot GEMM paths).
_tunable_gemm_enabled = env_flag("HALO_TUNABLE_GEMM", False)
_tunable_gemm_fixed_shapes_only = tunable_gemm_fixed_shapes_only_enabled()
_ext_module: Any = None
_ext_load_attempted = False
_ext_build_dir: str | None = None
_grouped_backend_cache: dict[tuple[int, int, int, int, int, int], int] = {}
_triton_grouped_api: tuple[Any, Any] | None = None
_triton_grouped_probed = False


def tunable_gemm_enabled() -> bool:
    """Whether runtime cuBLASLt/Triton GEMM tuning is enabled (``HALO_TUNABLE_GEMM``, off by default)."""
    return _tunable_gemm_enabled


def tunable_gemm_fixed_shapes_only() -> bool:
    """Whether variable-row 2D GEMMs bypass runtime tuning (``HALO_TUNABLE_GEMM_FIXED_SHAPES_ONLY``, default off)."""
    return _tunable_gemm_fixed_shapes_only


def bucket_dynamic_dim(size: int) -> int:
    """Quantize a dynamic row/token count into coarse buckets so routed MoE variance never re-tunes mid-step."""
    for bound in (32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576):
        if size <= bound:
            return bound
    return 32768


def bucket_coarse_dim(size: int) -> int:
    """Coarse row-count bucket for variable chunked-head tails so supervised-count jitter never re-tunes mid-window."""
    for bound in (1024, 2048, 4096):
        if size <= bound:
            return bound
    return bucket_dynamic_dim(size)


def is_plain_tensor(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is a plain Tensor or Parameter (not a DTensor or tensor subclass)."""
    return type(tensor) in _PLAIN_TENSOR_TYPES and not hasattr(tensor, "_local_tensor")


def _is_plain_bf16_cuda(tensor: torch.Tensor) -> bool:
    return is_plain_tensor(tensor) and tensor.is_cuda and tensor.dtype == torch.bfloat16


def _is_plain_tunable_2d_cuda(tensor: torch.Tensor) -> bool:
    return is_plain_tensor(tensor) and tensor.is_cuda and tensor.dtype in (torch.bfloat16, torch.float32)


def _dtype_id_for_tensor(tensor: torch.Tensor) -> int:
    if tensor.dtype == torch.bfloat16:
        return 0
    return 2 if torch.backends.cuda.matmul.allow_tf32 else 1


def _unwrap_2d_operand(tensor: torch.Tensor) -> tuple[torch.Tensor, int, int] | None:
    """Return ``(base_2d, trans_flag, col_major_ld)`` for a 2D tensor without copying; ``None`` if non-unit-strided."""
    if tensor.ndim != 2:
        return None
    rows, cols = tensor.shape
    s0, s1 = tensor.stride()
    if s1 == 1 and s0 >= cols:
        return tensor, 0, s0
    if s0 == 1 and s1 >= rows:
        return tensor.t(), 1, s1
    return None


def _bucket_mode(dynamic_m: bool, coarse_m: bool) -> int:
    if coarse_m:
        return 2
    return 1 if dynamic_m else 0


def _cleanup_build_dir() -> None:
    if _ext_build_dir is not None:
        shutil.rmtree(_ext_build_dir, ignore_errors=True)


_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__global__ void build_grouped_meta_kernel(
    const int32_t* __restrict__ offs,
    int32_t e_start,
    int32_t e_count,
    int op_kind,
    int32_t K,
    int32_t N,
    const uint8_t* a_base,
    const uint8_t* b_base,
    uint8_t* d_base,
    const void** a_ptrs,
    const void** b_ptrs,
    void** d_ptrs,
    int32_t* ra, int32_t* ca, int32_t* lda,
    int32_t* rb, int32_t* cb, int32_t* ldb,
    int32_t* rd, int32_t* cd, int32_t* ldd
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= e_count) return;
    int32_t ge = e_start + e;
    int32_t start = (ge == 0) ? 0 : offs[ge - 1];
    int32_t end = offs[ge];
    int32_t len = end - start;
    if (len < 0) len = 0;

    int64_t start64 = static_cast<int64_t>(start);
    int64_t e64 = static_cast<int64_t>(e);
    int64_t K64 = static_cast<int64_t>(K);
    int64_t N64 = static_cast<int64_t>(N);

    if (op_kind == 0) {
        // fwd: out[T, N] = X[T, K] @ W[e_count, K, N] -> col-major: D[N, len] = W[N, K] @ X[K, len]
        a_ptrs[e] = a_base + (e64 * K64 * N64) * 2LL;
        b_ptrs[e] = (len > 0) ? (b_base + (start64 * K64) * 2LL) : b_base;
        d_ptrs[e] = (len > 0) ? (d_base + (start64 * N64) * 2LL) : d_base;
        ra[e] = N; ca[e] = K;   lda[e] = N;
        rb[e] = K; cb[e] = len; ldb[e] = K;
        rd[e] = N; cd[e] = len; ldd[e] = N;
    } else if (op_kind == 1) {
        // dgrad: dX[T, K] = dY[T, N] @ W[e_count, K, N]^T -> col-major: D[K, len] = W[N, K]^T @ dY[N, len]
        a_ptrs[e] = a_base + (e64 * K64 * N64) * 2LL;
        b_ptrs[e] = (len > 0) ? (b_base + (start64 * N64) * 2LL) : b_base;
        d_ptrs[e] = (len > 0) ? (d_base + (start64 * K64) * 2LL) : d_base;
        ra[e] = N; ca[e] = K;   lda[e] = N;
        rb[e] = N; cb[e] = len; ldb[e] = N;
        rd[e] = K; cd[e] = len; ldd[e] = K;
    } else if (op_kind == 2) {
        // wgrad: dW[e_count, K, N] = X[T, K]^T @ dY[T, N] -> col-major: D[N, K] = dY[N, len] @ X[K, len]^T
        a_ptrs[e] = (len > 0) ? (a_base + (start64 * N64) * 2LL) : a_base;
        b_ptrs[e] = (len > 0) ? (b_base + (start64 * K64) * 2LL) : b_base;
        d_ptrs[e] = d_base + (e64 * K64 * N64) * 2LL;
        ra[e] = N; ca[e] = len; lda[e] = N;
        rb[e] = K; cb[e] = len; ldb[e] = K;
        rd[e] = N; cd[e] = K;   ldd[e] = N;
    } else if (op_kind == 3) {
        // packed fwd (W row-major [e_count, N, K]): Y[T, N] = X[T, K] @ W^T -> col-major: D[N, len] = W_cm[K, N]^T @ X_cm[K, len]
        a_ptrs[e] = a_base + (e64 * N64 * K64) * 2LL;
        b_ptrs[e] = (len > 0) ? (b_base + (start64 * K64) * 2LL) : b_base;
        d_ptrs[e] = (len > 0) ? (d_base + (start64 * N64) * 2LL) : d_base;
        ra[e] = K; ca[e] = N;   lda[e] = K;
        rb[e] = K; cb[e] = len; ldb[e] = K;
        rd[e] = N; cd[e] = len; ldd[e] = N;
    } else {
        // op_kind == 4: packed dgrad (W row-major [e_count, N, K]): dX[T, K] = dY[T, N] @ W -> col-major: D[K, len] = W_cm[K, N] @ dY_cm[N, len]
        a_ptrs[e] = a_base + (e64 * N64 * K64) * 2LL;
        b_ptrs[e] = (len > 0) ? (b_base + (start64 * N64) * 2LL) : b_base;
        d_ptrs[e] = (len > 0) ? (d_base + (start64 * K64) * 2LL) : d_base;
        ra[e] = K; ca[e] = N;   lda[e] = K;
        rb[e] = N; cb[e] = len; ldb[e] = N;
        rd[e] = K; cd[e] = len; ldd[e] = K;
    }
}

} // namespace

void launch_build_grouped_meta(
    const int32_t* offs,
    int32_t e_start,
    int32_t e_count,
    int op_kind,
    int32_t K,
    int32_t N,
    const void* a_base,
    const void* b_base,
    void* d_base,
    const void** a_ptrs,
    const void** b_ptrs,
    void** d_ptrs,
    int32_t* ra, int32_t* ca, int32_t* lda,
    int32_t* rb, int32_t* cb, int32_t* ldb,
    int32_t* rd, int32_t* cd, int32_t* ldd,
    cudaStream_t stream
) {
    int threads = 64;
    int blocks = (e_count + threads - 1) / threads;
    build_grouped_meta_kernel<<<blocks, threads, 0, stream>>>(
        offs, e_start, e_count, op_kind, K, N,
        static_cast<const uint8_t*>(a_base),
        static_cast<const uint8_t*>(b_base),
        static_cast<uint8_t*>(d_base),
        a_ptrs, b_ptrs, d_ptrs,
        ra, ca, lda, rb, cb, ldb, rd, cd, ldd
    );
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

void launch_build_grouped_meta(
    const int32_t* offs,
    int32_t e_start,
    int32_t e_count,
    int op_kind,
    int32_t K,
    int32_t N,
    const void* a_base,
    const void* b_base,
    void* d_base,
    const void** a_ptrs,
    const void** b_ptrs,
    void** d_ptrs,
    int32_t* ra, int32_t* ca, int32_t* lda,
    int32_t* rb, int32_t* cb, int32_t* ldb,
    int32_t* rd, int32_t* cd, int32_t* ldd,
    cudaStream_t stream
);

namespace {

constexpr size_t kMaxWorkspaceBytes = static_cast<size_t>(32) * 1024 * 1024;
constexpr size_t kMidWorkspaceBytes = static_cast<size_t>(8) * 1024 * 1024;
constexpr size_t kMinWorkspaceBytes = static_cast<size_t>(4) * 1024 * 1024;
constexpr float kMinGainRatio = 0.995f;

constexpr int kModeTorchDefault = 0;
constexpr int kModeCublasLtExact = 1;
constexpr int kModeCublasLtUnfusedBgrad = 2;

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

int get_cc_major(int dev) {
    static std::unordered_map<int, int> cc_map;
    auto it = cc_map.find(dev);
    if (it != cc_map.end()) return it->second;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cc_map.emplace(dev, major);
    return major;
}

bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

torch::Tensor alloc_workspace(int dev, size_t bytes) {
    if (bytes == 0) return torch::Tensor();
    return torch::empty(
        {static_cast<int64_t>(bytes)},
        torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA, dev)
    );
}

torch::Tensor try_alloc_tune_workspace(int dev, size_t& actual_bytes) {
    for (size_t try_bytes : {kMaxWorkspaceBytes, kMidWorkspaceBytes, kMinWorkspaceBytes}) {
        try {
            auto t = alloc_workspace(dev, try_bytes);
            actual_bytes = try_bytes;
            return t;
        } catch (...) {
            continue;
        }
    }
    actual_bytes = 0;
    return torch::Tensor();
}

cudaDataType_t lt_data_type(int dtype_id) {
    return (dtype_id == 0) ? CUDA_R_16BF : CUDA_R_32F;
}

cublasComputeType_t lt_compute_type(int dtype_id) {
    if (dtype_id == 0) return CUBLAS_COMPUTE_32F;
    if (dtype_id == 1) return CUBLAS_COMPUTE_32F_PEDANTIC;
    return CUBLAS_COMPUTE_32F_FAST_TF32;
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
};

struct GroupedKey {
    int device;
    int op_kind;
    int e_count;
    int64_t K, N;
    int64_t avg_m_bucket;

    bool operator==(const GroupedKey& o) const {
        return device == o.device && op_kind == o.op_kind && e_count == o.e_count &&
               K == o.K && N == o.N && avg_m_bucket == o.avg_m_bucket;
    }
};

struct GroupedKeyHash {
    size_t operator()(const GroupedKey& x) const {
        size_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(x.device));
        mix(static_cast<uint64_t>(x.op_kind));
        mix(static_cast<uint64_t>(x.e_count));
        mix(static_cast<uint64_t>(x.K));
        mix(static_cast<uint64_t>(x.N));
        mix(static_cast<uint64_t>(x.avg_m_bucket));
        return h;
    }
};

struct GroupedPlan {
    bool valid = false;
    cublasLtMatmulAlgo_t algo{};
    size_t workspace_size = 0;
    float best_ms = 0.0f;
};

static std::mutex g_mutex;
static std::unordered_map<Gemm2DKey, Plan2D, Gemm2DKeyHash> g_plan2d_cache;
static std::unordered_map<GroupedKey, GroupedPlan, GroupedKeyHash> g_grouped_cache;
static std::unordered_map<uint64_t, torch::Tensor> g_zero_scalars;

torch::Tensor get_zero_scalar(int dev, c10::ScalarType st, cudaStream_t stream) {
    uint64_t key = (static_cast<uint64_t>(dev) << 8) | static_cast<uint64_t>(static_cast<int>(st));
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_zero_scalars.find(key);
        if (it != g_zero_scalars.end()) return it->second;
    }
    auto t = torch::zeros({1, 1}, torch::TensorOptions().dtype(st).device(torch::kCUDA, dev));
    if (!stream_is_capturing(stream)) {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_zero_scalars.emplace(key, t);
    }
    return t;
}

void warm_device(int dev) {
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    (void)get_zero_scalar(dev, torch::kBFloat16, stream);
    (void)get_zero_scalar(dev, torch::kFloat32, stream);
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

void run_torch_2d(
    int dev,
    cudaStream_t stream,
    const torch::Tensor& lt_a,
    const torch::Tensor& lt_b,
    int op_a, int op_b, int epilogue,
    const c10::optional<torch::Tensor>& bias_opt,
    const torch::Tensor& c_in,
    torch::Tensor& out,
    torch::Tensor& bgrad_out,
    float alpha,
    float beta
) {
    auto left = op_b ? lt_b.t() : lt_b;
    auto right = op_a ? lt_a.t() : lt_a;
    if (epilogue == 1 && bias_opt.has_value()) {
        at::addmm_out(out, bias_opt.value(), left, right, 1.0, static_cast<double>(alpha));
    } else if (beta != 0.0f) {
        at::addmm_out(out, c_in, left, right, static_cast<double>(beta), static_cast<double>(alpha));
    } else if (alpha != 1.0f) {
        auto zero_c = get_zero_scalar(dev, out.scalar_type(), stream);
        at::addmm_out(out, zero_c, left, right, 0.0, static_cast<double>(alpha));
    } else {
        at::mm_out(out, left, right);
    }
    if (epilogue == 2) {
        at::sum_out(bgrad_out, lt_b, at::IntArrayRef{0}, false);
    } else if (epilogue == 3) {
        at::sum_out(bgrad_out, lt_a, at::IntArrayRef{0}, false);
    }
}

void compute_summary_stats(const torch::Tensor& t, double& sum_v, double& norm_v) {
    auto tf = (t.scalar_type() == torch::kFloat32) ? t : t.to(torch::kFloat32);
    sum_v = tf.sum().item<double>();
    norm_v = tf.square().sum().item<double>();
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

float time_torch_2d_ms(
    int dev,
    const torch::Tensor& lt_a,
    const torch::Tensor& lt_b,
    int op_a, int op_b, int epilogue,
    const c10::optional<torch::Tensor>& bias_opt,
    const torch::Tensor& c_in,
    torch::Tensor& out,
    torch::Tensor& bgrad_out,
    float alpha,
    float beta,
    cudaStream_t stream,
    int warmup,
    int iters
) {
    for (int i = 0; i < warmup; ++i) {
        run_torch_2d(dev, stream, lt_a, lt_b, op_a, op_b, epilogue, bias_opt, c_in, out, bgrad_out, alpha, beta);
    }
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
        run_torch_2d(dev, stream, lt_a, lt_b, op_a, op_b, epilogue, bias_opt, c_in, out, bgrad_out, alpha, beta);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return ms / iters;
}

float time_lt_2d_ms(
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
    const torch::Tensor* extra_sum_src = nullptr,
    torch::Tensor* extra_sum_dst = nullptr
) {
    for (int i = 0; i < warmup; ++i) {
        auto st = cublasLtMatmul(handle, desc, &alpha, a_ptr, la, b_ptr, lb, &beta,
                                 c_in_ptr, lc, d_out_ptr, lc, &algo, ws_ptr, ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return -1.0f;
        if (extra_sum_src != nullptr) {
            at::sum_out(*extra_sum_dst, *extra_sum_src, at::IntArrayRef{0}, false);
        }
    }
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
        auto st = cublasLtMatmul(handle, desc, &alpha, a_ptr, la, b_ptr, lb, &beta,
                                 c_in_ptr, lc, d_out_ptr, lc, &algo, ws_ptr, ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return -1.0f;
        }
        if (extra_sum_src != nullptr) {
            at::sum_out(*extra_sum_dst, *extra_sum_src, at::IntArrayRef{0}, false);
        }
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return ms / iters;
}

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

bool algo_eq(const cublasLtMatmulAlgo_t& a, const cublasLtMatmulAlgo_t& b) {
    return std::memcmp(a.data, b.data, sizeof(a.data)) == 0;
}

std::pair<bool, AlgoCand> search_best_lt_algo(
    cublasLtHandle_t handle,
    int cc_major,
    int dtype_id,
    int64_t m, int64_t k, int64_t n,
    int epilogue,
    bool is_grouped,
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
    const torch::Tensor* extra_sum_src,
    torch::Tensor* extra_sum_dst,
    float& out_best_ms
) {
    int coarse_w = 1, coarse_it = 2, fine_w = 2, fine_it = 5;
    size_t max_pass1 = 96;
    double budget_ms = 90.0;
    if (rough_ms >= 2.0f) {
        coarse_w = 0; coarse_it = 1; fine_w = 1; fine_it = 3;
        max_pass1 = 64; budget_ms = 350.0;
    } else if (rough_ms >= 0.35f) {
        coarse_w = 1; coarse_it = 2; fine_w = 2; fine_it = 6;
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

    // 1. Heuristic candidates first.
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

    // 2. Enumerate valid algo IDs round-robin across tiles so early algo IDs never starve later ones.
    cudaDataType_t dt = lt_data_type(dtype_id);
    cublasComputeType_t ctype = lt_compute_type(dtype_id);
    int algo_ids[64];
    int n_ids = 0;
    std::vector<AlgoCapInfo> infos;
    if (!is_grouped &&
        cublasLtMatmulAlgoGetIds(handle, ctype, CUDA_R_32F, dt, dt, dt, dt, 64, algo_ids, &n_ids) == CUBLAS_STATUS_SUCCESS) {
        size_t max_tiles = 0;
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
            max_tiles = std::max(max_tiles, info.tiles.size());
            infos.push_back(std::move(info));
        }

        // Round-robin default-stage tiles across every algo_id first.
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
        // Fill remaining Pass-1 slots with stage variants round-robin.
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

    // 3. Pass 1: coarse timing.
    std::vector<std::pair<float, size_t>> pass1;
    pass1.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (i >= 16 && elapsed_ms() > budget_ms * 0.60) break;
        float ms = time_lt_2d_ms(
            handle, desc, a_ptr, la, b_ptr, lb, c_in_ptr, lc, d_out_ptr, alpha, beta,
            candidates[i].algo, ws_ptr, candidates[i].ws, stream,
            coarse_w, coarse_it, extra_sum_src, extra_sum_dst
        );
        if (ms > 0.0f && std::isfinite(ms)) {
            pass1.push_back({ms, i});
        }
    }
    if (pass1.empty()) return {false, AlgoCand{}};
    std::sort(pass1.begin(), pass1.end());

    // 4. Pass 2: refine top winners with stage / split-K / swizzle / custom / SM90 cluster mutations.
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
        if (is_grouped) continue;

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
            handle, desc, a_ptr, la, b_ptr, lb, c_in_ptr, lc, d_out_ptr, alpha, beta,
            refined[i].algo, ws_ptr, refined[i].ws, stream,
            fine_w, fine_it, extra_sum_src, extra_sum_dst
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

Plan2D tune_2d(
    int dev,
    int dtype_id,
    const torch::Tensor& lt_a,
    const torch::Tensor& lt_b,
    int64_t m, int64_t k, int64_t n, int64_t lda, int64_t ldb, int64_t ldc,
    int op_a, int op_b, int epilogue,
    const c10::optional<torch::Tensor>& bias_opt,
    torch::Tensor& out,
    torch::Tensor& bgrad_out,
    float alpha,
    float beta,
    cudaStream_t stream
) {
    Plan2D plan;
    plan.mode = kModeTorchDefault;
    plan.tuned_m = m;
    plan.tuned_k = k;

    // When beta != 0, out holds live accumulator values: read from untouched out and write to a scratch buffer
    // with the exact same strides so repeated timed iterations never mutate out, overflow, or overrun strided slices.
    torch::Tensor scratch_out =
        (beta != 0.0f) ? torch::empty_strided(out.sizes(), out.strides(), out.options()) : torch::Tensor();
    const torch::Tensor& c_in_t = out;
    torch::Tensor& d_out_t = (beta != 0.0f) ? scratch_out : out;
    const void* c_in_ptr = c_in_t.data_ptr();
    void* d_out_ptr = d_out_t.data_ptr();

    float rough_ms = time_torch_2d_ms(
        dev, lt_a, lt_b, op_a, op_b, epilogue, bias_opt, c_in_t, d_out_t, bgrad_out, alpha, beta, stream, 1, 2
    );
    int fine_w = (rough_ms >= 2.0f) ? 1 : 2;
    int fine_it = (rough_ms >= 2.0f) ? 3 : 5;
    float base_ms = time_torch_2d_ms(
        dev, lt_a, lt_b, op_a, op_b, epilogue, bias_opt, c_in_t, d_out_t, bgrad_out, alpha, beta, stream, fine_w, fine_it
    );
    plan.base_ms = base_ms;
    plan.best_ms = base_ms;

    double ref_sum = 0.0, ref_norm = 0.0;
    double ref_bg_sum = 0.0, ref_bg_norm = 0.0;
    compute_summary_stats(d_out_t, ref_sum, ref_norm);
    if (epilogue == 2 || epilogue == 3) {
        compute_summary_stats(bgrad_out, ref_bg_sum, ref_bg_norm);
    }

    size_t max_ws = 0;
    torch::Tensor ws_buf = try_alloc_tune_workspace(dev, max_ws);
    void* ws_ptr = (max_ws > 0) ? ws_buf.data_ptr() : nullptr;

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    int cc_major = get_cc_major(dev);

    const void* bias_ptr = nullptr;
    if (epilogue == 1 && bias_opt.has_value()) {
        bias_ptr = bias_opt.value().data_ptr();
    } else if (epilogue == 2 || epilogue == 3) {
        bias_ptr = bgrad_out.data_ptr();
    }

    cublasLtMatmulPreferenceOpaque_t pref_buf;
    cublasLtMatmulPreferenceInit(&pref_buf);
    cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, lc_buf;
    init_2d_descs(
        dtype_id, m, k, n, lda, ldb, ldc, op_a, op_b, epilogue, bias_ptr, desc_buf, la_buf, lb_buf, lc_buf
    );

    float exact_ms = 1e30f;
    auto [exact_ok, exact_cand] = search_best_lt_algo(
        handle, cc_major, dtype_id, m, k, n, epilogue, false,
        &desc_buf, &la_buf, &lb_buf, &lc_buf, &pref_buf,
        lt_a.data_ptr(), lt_b.data_ptr(), c_in_ptr, d_out_ptr, alpha, beta,
        ws_ptr, max_ws, stream, rough_ms, nullptr, nullptr, exact_ms
    );

    if (exact_ok && exact_ms < base_ms * 1.01f) {
        // Interleaved A/B confirmation defeats GPU boost/thermal clock drift during tuning.
        float b1 = time_torch_2d_ms(
            dev, lt_a, lt_b, op_a, op_b, epilogue, bias_opt, c_in_t, d_out_t, bgrad_out, alpha, beta, stream, 1, fine_it
        );
        float c1 = time_lt_2d_ms(
            handle, &desc_buf, lt_a.data_ptr(), &la_buf, lt_b.data_ptr(), &lb_buf, c_in_ptr, &lc_buf, d_out_ptr,
            alpha, beta, exact_cand.algo, ws_ptr, exact_cand.ws, stream, 1, fine_it
        );
        float b2 = time_torch_2d_ms(
            dev, lt_a, lt_b, op_a, op_b, epilogue, bias_opt, c_in_t, d_out_t, bgrad_out, alpha, beta, stream, 0, fine_it
        );
        float c2 = time_lt_2d_ms(
            handle, &desc_buf, lt_a.data_ptr(), &la_buf, lt_b.data_ptr(), &lb_buf, c_in_ptr, &lc_buf, d_out_ptr,
            alpha, beta, exact_cand.algo, ws_ptr, exact_cand.ws, stream, 0, fine_it
        );
        float ab_base = 0.5f * (b1 + b2);
        float ab_cand = 0.5f * (c1 + c2);
        if (c1 > 0.0f && c2 > 0.0f && ab_cand < ab_base * kMinGainRatio) {
            auto st = cublasLtMatmul(handle, &desc_buf, &alpha, lt_a.data_ptr(), &la_buf, lt_b.data_ptr(), &lb_buf,
                                     &beta, c_in_ptr, &lc_buf, d_out_ptr, &lc_buf,
                                     &exact_cand.algo, ws_ptr, exact_cand.ws, stream);
            if (st == CUBLAS_STATUS_SUCCESS) {
                double cs = 0.0, cn = 0.0;
                compute_summary_stats(d_out_t, cs, cn);
                bool ok = parity_ok(cs, cn, ref_sum, ref_norm, d_out_t.numel(), dtype_id);
                if (ok && (epilogue == 2 || epilogue == 3)) {
                    double bgs = 0.0, bgn = 0.0;
                    compute_summary_stats(bgrad_out, bgs, bgn);
                    ok = parity_ok(bgs, bgn, ref_bg_sum, ref_bg_norm, bgrad_out.numel(), dtype_id);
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
            dtype_id, m, k, n, lda, ldb, ldc, op_a, op_b, 0, nullptr, d2_buf, la2_buf, lb2_buf, lc2_buf
        );
        const torch::Tensor* sum_src = (epilogue == 2) ? &lt_b : &lt_a;
        float unfused_ms = 1e30f;
        auto [uf_ok, uf_cand] = search_best_lt_algo(
            handle, cc_major, dtype_id, m, k, n, 0, false,
            &d2_buf, &la2_buf, &lb2_buf, &lc2_buf, &pref_buf,
            lt_a.data_ptr(), lt_b.data_ptr(), c_in_ptr, d_out_ptr, alpha, beta,
            ws_ptr, max_ws, stream, rough_ms, sum_src, &bgrad_out, unfused_ms
        );
        float thresh = (plan.mode == kModeCublasLtExact) ? plan.best_ms : (plan.base_ms * kMinGainRatio);
        if (uf_ok && unfused_ms < thresh) {
            auto st = cublasLtMatmul(handle, &d2_buf, &alpha, lt_a.data_ptr(), &la2_buf, lt_b.data_ptr(), &lb2_buf,
                                     &beta, c_in_ptr, &lc2_buf, d_out_ptr, &lc2_buf,
                                     &uf_cand.algo, ws_ptr, uf_cand.ws, stream);
            if (st == CUBLAS_STATUS_SUCCESS) {
                at::sum_out(bgrad_out, *sum_src, at::IntArrayRef{0}, false);
                double cs = 0.0, cn = 0.0;
                compute_summary_stats(d_out_t, cs, cn);
                if (parity_ok(cs, cn, ref_sum, ref_norm, d_out_t.numel(), dtype_id)) {
                    plan.mode = kModeCublasLtUnfusedBgrad;
                    plan.algo = uf_cand.algo;
                    plan.workspace_size = uf_cand.ws;
                    plan.best_ms = unfused_ms;
                }
            }
        }
    }

    return plan;
}

void run_gemm_2d_into(
    torch::Tensor lt_a,
    torch::Tensor lt_b,
    torch::Tensor out,
    c10::optional<torch::Tensor> bgrad_opt,
    int dtype_id,
    int64_t m, int64_t k, int64_t n,
    int64_t lda, int64_t ldb,
    int op_a, int op_b, int epilogue,
    c10::optional<torch::Tensor> bias_opt,
    float alpha,
    float beta,
    int bucket_mode
) {
    int dev = lt_a.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    int64_t ldc = out.stride(0);
    torch::Tensor bgrad_out = bgrad_opt.has_value() ? bgrad_opt.value() : torch::Tensor();
    if (beta != 0.0f && epilogue != 0) {
        run_torch_2d(dev, stream, lt_a, lt_b, op_a, op_b, epilogue, bias_opt, out, out, bgrad_out, alpha, beta);
        return;
    }

    const void* bias_ptr = nullptr;
    if (epilogue == 1) {
        bias_ptr = bias_opt.value().data_ptr();
    } else if (epilogue == 2 || epilogue == 3) {
        bias_ptr = bgrad_out.data_ptr();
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

    if (!hit) {
        if (stream_is_capturing(stream)) {
            run_torch_2d(dev, stream, lt_a, lt_b, op_a, op_b, epilogue, bias_opt, out, out, bgrad_out, alpha, beta);
            return;
        }
        plan = tune_2d(
            dev, dtype_id, lt_a, lt_b, m, k, n, eff_lda, eff_ldb, ldc, op_a, op_b, epilogue,
            bias_opt, out, bgrad_out, alpha, beta, stream
        );
        {
            std::lock_guard<std::mutex> lock(g_mutex);
            g_plan2d_cache[key] = plan;
        }
    }

    if (plan.mode == kModeTorchDefault) {
        run_torch_2d(dev, stream, lt_a, lt_b, op_a, op_b, epilogue, bias_opt, out, out, bgrad_out, alpha, beta);
        return;
    }

    int run_epi = (plan.mode == kModeCublasLtExact) ? epilogue : 0;
    const void* run_bptr = (plan.mode == kModeCublasLtExact) ? bias_ptr : nullptr;
    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, lc_buf;
    init_2d_descs(
        dtype_id, m, k, n, eff_lda, eff_ldb, ldc, op_a, op_b, run_epi, run_bptr, desc_buf, la_buf, lb_buf, lc_buf
    );

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    size_t ws_size = plan.workspace_size;
    bool valid_run = true;
    if (bucket_mode > 0 && (m != plan.tuned_m || k != plan.tuned_k)) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(handle, &desc_buf, &la_buf, &lb_buf, &lc_buf, &lc_buf, &plan.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= kMaxWorkspaceBytes) {
            ws_size = chk.workspaceSize;
        } else {
            valid_run = false;
        }
    }

    if (valid_run) {
        torch::Tensor ws_buf = alloc_workspace(dev, ws_size);
        void* ws_ptr = (ws_size > 0) ? ws_buf.data_ptr() : nullptr;
        auto st = cublasLtMatmul(handle, &desc_buf, &alpha, lt_a.data_ptr(), &la_buf, lt_b.data_ptr(), &lb_buf,
                                 &beta, out.data_ptr(), &lc_buf, out.data_ptr(), &lc_buf,
                                 &plan.algo, ws_ptr, ws_size, stream);
        if (st == CUBLAS_STATUS_SUCCESS) {
            if (plan.mode == kModeCublasLtUnfusedBgrad) {
                const torch::Tensor& sum_src = (epilogue == 2) ? lt_b : lt_a;
                at::sum_out(bgrad_out, sum_src, at::IntArrayRef{0}, false);
            }
            return;
        }
    }

    run_torch_2d(dev, stream, lt_a, lt_b, op_a, op_b, epilogue, bias_opt, out, out, bgrad_out, alpha, beta);
}

std::tuple<torch::Tensor, torch::Tensor> run_gemm_2d(
    torch::Tensor lt_a,
    torch::Tensor lt_b,
    int dtype_id,
    int64_t m, int64_t k, int64_t n,
    int64_t lda, int64_t ldb,
    int op_a, int op_b, int epilogue,
    c10::optional<torch::Tensor> bias_opt,
    float alpha,
    int bucket_mode
) {
    torch::Tensor out = torch::empty({m, n}, lt_a.options());
    c10::optional<torch::Tensor> bgrad_opt = c10::nullopt;
    if (epilogue == 2) {
        bgrad_opt = torch::empty({m}, lt_a.options());
    } else if (epilogue == 3) {
        bgrad_opt = torch::empty({n}, lt_a.options());
    }
    run_gemm_2d_into(
        lt_a, lt_b, out, bgrad_opt, dtype_id, m, k, n, lda, ldb, op_a, op_b, epilogue,
        bias_opt, alpha, 0.0f, bucket_mode
    );
    return {out, bgrad_opt.has_value() ? bgrad_opt.value() : torch::Tensor()};
}

struct GroupedMetaBufs {
    torch::Tensor ptrs;
    torch::Tensor dims;
    const void** a_ptrs = nullptr;
    const void** b_ptrs = nullptr;
    void** d_ptrs = nullptr;
    int32_t *ra = nullptr, *ca = nullptr, *lda = nullptr;
    int32_t *rb = nullptr, *cb = nullptr, *ldb = nullptr;
    int32_t *rd = nullptr, *cd = nullptr, *ldd = nullptr;
};

GroupedMetaBufs prepare_grouped_meta(
    int dev,
    const torch::Tensor& offs,
    int32_t e_start, int32_t e_count,
    int op_kind, int32_t K, int32_t N,
    const void* a_base, const void* b_base, void* d_base,
    cudaStream_t stream
) {
    GroupedMetaBufs mb;
    int64_t cap = std::max<int64_t>(e_count, 1);
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, dev);
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, dev);
    mb.ptrs = torch::empty({3 * cap}, opts_i64);
    mb.dims = torch::empty({9 * cap}, opts_i32);

    int64_t* p = mb.ptrs.data_ptr<int64_t>();
    mb.a_ptrs = reinterpret_cast<const void**>(p);
    mb.b_ptrs = reinterpret_cast<const void**>(p + cap);
    mb.d_ptrs = reinterpret_cast<void**>(p + 2 * cap);

    int32_t* d = mb.dims.data_ptr<int32_t>();
    mb.ra = d;           mb.ca = d + cap;     mb.lda = d + 2 * cap;
    mb.rb = d + 3 * cap; mb.cb = d + 4 * cap; mb.ldb = d + 5 * cap;
    mb.rd = d + 6 * cap; mb.cd = d + 7 * cap; mb.ldd = d + 8 * cap;

    launch_build_grouped_meta(
        offs.data_ptr<int32_t>(), e_start, e_count, op_kind, K, N,
        a_base, b_base, d_base,
        mb.a_ptrs, mb.b_ptrs, mb.d_ptrs,
        mb.ra, mb.ca, mb.lda, mb.rb, mb.cb, mb.ldb, mb.rd, mb.cd, mb.ldd,
        stream
    );
    return mb;
}

bool init_grouped_descs(
    int e_count, int op_kind,
    const GroupedMetaBufs& mb,
    cublasLtMatmulDescOpaque_t& desc_buf,
    cublasLtMatrixLayoutOpaque_t& la_buf,
    cublasLtMatrixLayoutOpaque_t& lb_buf,
    cublasLtMatrixLayoutOpaque_t& ld_buf
) {
    cublasLtMatmulDescInit(&desc_buf, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t ta = (op_kind == 1 || op_kind == 3) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = (op_kind == 2) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(&desc_buf, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(&desc_buf, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));

    if (cublasLtGroupedMatrixLayoutInit(&la_buf, CUDA_R_16BF, e_count, mb.ra, mb.ca, mb.lda) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtGroupedMatrixLayoutInit(&lb_buf, CUDA_R_16BF, e_count, mb.rb, mb.cb, mb.ldb) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtGroupedMatrixLayoutInit(&ld_buf, CUDA_R_16BF, e_count, mb.rd, mb.cd, mb.ldd) != CUBLAS_STATUS_SUCCESS) return false;
    return true;
}

std::pair<bool, float> tune_grouped_cublaslt_slice(
    torch::Tensor a_base_t,
    torch::Tensor b_base_t,
    torch::Tensor offs,
    int32_t e_start, int32_t e_count,
    int op_kind,
    int64_t T, int64_t K, int64_t N,
    float base_ms,
    double ref_sum,
    double ref_norm,
    bool verify_parity
) {
    int dev = a_base_t.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    if (stream_is_capturing(stream)) return {false, 0.0f};

    int total_e = static_cast<int>(offs.numel());
    int64_t avg_m = std::max<int64_t>(1, T / std::max(1, total_e));
    int64_t avg_bucket = bucket_dim(avg_m);
    GroupedKey key{dev, op_kind, e_count, K, N, avg_bucket};

    torch::Tensor out =
        (op_kind == 0 || op_kind == 3) ? torch::empty({T, N}, a_base_t.options()) :
        (op_kind == 1 || op_kind == 4) ? torch::empty({T, K}, a_base_t.options()) :
                                         torch::zeros({e_count, K, N}, a_base_t.options());

    GroupedMetaBufs mb = prepare_grouped_meta(
        dev, offs, e_start, e_count, op_kind, static_cast<int32_t>(K), static_cast<int32_t>(N),
        a_base_t.data_ptr(), b_base_t.data_ptr(), out.data_ptr(), stream
    );

    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, ld_buf;
    if (!init_grouped_descs(e_count, op_kind, mb, desc_buf, la_buf, lb_buf, ld_buf)) {
        return {false, 0.0f};
    }

    size_t max_ws = 0;
    torch::Tensor ws_buf = try_alloc_tune_workspace(dev, max_ws);
    void* ws_ptr = (max_ws > 0) ? ws_buf.data_ptr() : nullptr;

    cublasLtMatmulPreferenceOpaque_t pref_buf;
    cublasLtMatmulPreferenceInit(&pref_buf);
    cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    int cc_major = get_cc_major(dev);
    float best_ms = 1e30f;
    auto [ok, best_cand] = search_best_lt_algo(
        handle, cc_major, 0, avg_m, K, N, 0, true,
        &desc_buf, &la_buf, &lb_buf, &ld_buf, &pref_buf,
        mb.a_ptrs, mb.b_ptrs, mb.d_ptrs, mb.d_ptrs, 1.0f, 0.0f,
        ws_ptr, max_ws, stream, base_ms, nullptr, nullptr, best_ms
    );

    if (!ok) return {false, 0.0f};

    if (verify_parity) {
        if (op_kind == 2) out.zero_();
        float alpha = 1.0f, beta = 0.0f;
        auto st = cublasLtMatmul(handle, &desc_buf, &alpha, mb.a_ptrs, &la_buf, mb.b_ptrs, &lb_buf,
                                 &beta, mb.d_ptrs, &ld_buf, mb.d_ptrs, &ld_buf,
                                 &best_cand.algo, ws_ptr, best_cand.ws, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return {false, 0.0f};
        double cs = 0.0, cn = 0.0;
        compute_summary_stats(out, cs, cn);
        if (!parity_ok(cs, cn, ref_sum, ref_norm, out.numel(), 0)) return {false, 0.0f};
    }

    GroupedPlan plan;
    plan.valid = true;
    plan.algo = best_cand.algo;
    plan.workspace_size = best_cand.ws;
    plan.best_ms = best_ms;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_grouped_cache[key] = plan;
    }
    return {true, best_ms};
}

bool run_grouped_cublaslt_into(
    torch::Tensor a_base_t,
    torch::Tensor b_base_t,
    torch::Tensor offs,
    torch::Tensor out,
    int32_t e_start, int32_t e_count,
    int op_kind,
    int64_t T, int64_t K, int64_t N
) {
    int dev = a_base_t.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    int total_e = static_cast<int>(offs.numel());
    int64_t avg_m = std::max<int64_t>(1, T / std::max(1, total_e));
    int64_t avg_bucket = bucket_dim(avg_m);
    GroupedKey key{dev, op_kind, e_count, K, N, avg_bucket};

    GroupedPlan plan;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_grouped_cache.find(key);
        if (it == g_grouped_cache.end() || !it->second.valid) {
            return false;
        }
        plan = it->second;
    }

    GroupedMetaBufs mb = prepare_grouped_meta(
        dev, offs, e_start, e_count, op_kind, static_cast<int32_t>(K), static_cast<int32_t>(N),
        a_base_t.data_ptr(), b_base_t.data_ptr(), out.data_ptr(), stream
    );

    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, ld_buf;
    if (!init_grouped_descs(e_count, op_kind, mb, desc_buf, la_buf, lb_buf, ld_buf)) {
        return false;
    }

    size_t run_ws = (plan.workspace_size > 0)
        ? std::min(kMaxWorkspaceBytes, std::max(plan.workspace_size, kMidWorkspaceBytes))
        : static_cast<size_t>(0);
    torch::Tensor ws_buf = alloc_workspace(dev, run_ws);
    void* ws_ptr = (run_ws > 0) ? ws_buf.data_ptr() : nullptr;
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    float alpha = 1.0f, beta = 0.0f;
    auto st = cublasLtMatmul(handle, &desc_buf, &alpha, mb.a_ptrs, &la_buf, mb.b_ptrs, &lb_buf,
                             &beta, mb.d_ptrs, &ld_buf, mb.d_ptrs, &ld_buf,
                             &plan.algo, ws_ptr, run_ws, stream);
    return st == CUBLAS_STATUS_SUCCESS;
}

std::pair<bool, float> tune_grouped_cublaslt(
    torch::Tensor a_base_t,
    torch::Tensor b_base_t,
    torch::Tensor offs,
    int op_kind,
    int64_t T, int64_t K, int64_t N,
    float base_ms,
    double ref_sum,
    double ref_norm
) {
    return tune_grouped_cublaslt_slice(
        a_base_t, b_base_t, offs, 0, static_cast<int32_t>(offs.numel()),
        op_kind, T, K, N, base_ms, ref_sum, ref_norm, true
    );
}

std::pair<bool, torch::Tensor> run_grouped_cublaslt(
    torch::Tensor a_base_t,
    torch::Tensor b_base_t,
    torch::Tensor offs,
    int op_kind,
    int64_t T, int64_t K, int64_t N
) {
    int32_t e_count = static_cast<int32_t>(offs.numel());
    torch::Tensor out =
        (op_kind == 0 || op_kind == 3) ? torch::empty({T, N}, a_base_t.options()) :
        (op_kind == 1 || op_kind == 4) ? torch::empty({T, K}, a_base_t.options()) :
                                         torch::zeros({e_count, K, N}, a_base_t.options());
    bool ok = run_grouped_cublaslt_into(a_base_t, b_base_t, offs, out, 0, e_count, op_kind, T, K, N);
    return {ok, ok ? out : torch::Tensor()};
}

std::tuple<int, int, int> cache_stats() {
    std::lock_guard<std::mutex> lock(g_mutex);
    int lt_2d = 0;
    for (const auto& kv : g_plan2d_cache) {
        if (kv.second.mode != kModeTorchDefault) ++lt_2d;
    }
    return {static_cast<int>(g_plan2d_cache.size()), lt_2d, static_cast<int>(g_grouped_cache.size())};
}

std::vector<std::tuple<int64_t, int64_t, int64_t, int, int, int, int, float, float>> cache_entries_2d() {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::vector<std::tuple<int64_t, int64_t, int64_t, int, int, int, int, float, float>> out;
    out.reserve(g_plan2d_cache.size());
    for (const auto& kv : g_plan2d_cache) {
        out.emplace_back(
            kv.first.m_key,
            kv.first.k_key,
            kv.first.n,
            kv.first.op_a,
            kv.first.op_b,
            kv.first.beta_nonzero,
            kv.second.mode,
            kv.second.base_ms,
            kv.second.best_ms
        );
    }
    return out;
}

void clear_caches() {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_plan2d_cache.clear();
    g_grouped_cache.clear();
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("warm_device", &warm_device, "Pre-allocate per-device zero scalars outside capture");
    m.def("run_gemm_2d", &run_gemm_2d, "Run runtime-tuned cuBLASLt 2D bf16/fp32 GEMM");
    m.def("run_gemm_2d_into", &run_gemm_2d_into, "Run runtime-tuned cuBLASLt 2D bf16/fp32 GEMM into preallocated outputs");
    m.def("tune_grouped_cublaslt", &tune_grouped_cublaslt, "Tune cuBLASLt grouped bf16 GEMM");
    m.def("tune_grouped_cublaslt_slice", &tune_grouped_cublaslt_slice, "Tune cuBLASLt grouped bf16 GEMM slice");
    m.def("run_grouped_cublaslt", &run_grouped_cublaslt, "Run tuned cuBLASLt grouped bf16 GEMM");
    m.def("run_grouped_cublaslt_into", &run_grouped_cublaslt_into, "Run tuned cuBLASLt grouped bf16 GEMM slice into output");
    m.def("cache_stats", &cache_stats, "Return (total_2d, tuned_2d, tuned_grouped) cache sizes");
    m.def("cache_entries_2d", &cache_entries_2d, "Return per-shape 2D GEMM tuning timings");
    m.def("clear_caches", &clear_caches, "Clear in-memory tuning caches");
}
"""


def get_tunable_gemm_sources() -> tuple[str, str]:
    """Return ``(cpp_src, cuda_src)`` for parallel multi-TU precompilation."""
    return _CPP_SRC, _CUDA_SRC


def _load_grouped_cached_extension() -> Any:
    if not torch.cuda.is_available():
        return None
    try:
        mod, _cache_dir, _dt, _warm = build_or_load_cached_torch_extension(
            "halo_tunable_gemm_grouped",
            [_CPP_SRC],
            [_CUDA_SRC],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            extra_ldflags=["-lcublasLt"],
            required_header_symbols={"cublasLt.h": ("cublasLtGroupedMatrixLayoutInit",)},
        )
        if mod is not None:
            mod.warm_device(torch.cuda.current_device())
        return mod
    except Exception as exc:
        logger.warning("HALO_TUNABLE_GEMM: cached grouped cuBLASLt build failed (%s); keeping PyTorch default.", exc)
        return None


def start_tunable_gemm_prebuild_async() -> bool:
    """Launch background cached ``tunable_gemm`` build on the shared pool beside model loading."""
    if not tunable_gemm_enabled() or not tunable_gemm_cache_enabled() or not torch.cuda.is_available():
        return False
    return start_fast2d_prebuild_async()


def wait_tunable_gemm_prebuild() -> bool:
    """Join any in-flight cached ``tunable_gemm`` prebuild and warm device state."""
    if not tunable_gemm_enabled() or not tunable_gemm_cache_enabled() or not torch.cuda.is_available():
        return False
    return _load_extension() is not None


def _load_extension() -> Any:
    global _ext_module, _ext_load_attempted, _ext_build_dir
    if _ext_load_attempted:
        return _ext_module
    _ext_load_attempted = True
    if not torch.cuda.is_available():
        return None
    if tunable_gemm_cache_enabled():
        try:
            backend, _wait_s, _build_s, _warm_hit = load_cached_fast2d_backend(
                grouped_loader=_load_grouped_cached_extension
            )
            if backend is not None:
                backend.warm_device(torch.cuda.current_device())
                _ext_module = backend
            else:
                _ext_module = None
        except Exception as exc:
            logger.warning(
                "HALO_TUNABLE_GEMM_CACHE: failed to build/load cached extension (%s); keeping default.", exc
            )
            _ext_module = None
        return _ext_module
    if qwen3_async_precompile_enabled():
        try:
            _ext_module = load_tunable_gemm_extension_parallel(_CPP_SRC, _CUDA_SRC)
        except Exception as exc:
            logger.warning(
                "HALO_TUNABLE_GEMM: parallel multi-TU extension build failed (%s); keeping PyTorch default.", exc
            )
            _ext_module = None
        return _ext_module
    try:
        from torch.utils.cpp_extension import load_inline  # noqa: PLC0415

        _ext_build_dir = tempfile.mkdtemp(prefix=f"halo_tunable_gemm_{os.getpid()}_")
        atexit.register(_cleanup_build_dir)
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        if not prev_arch:
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        try:
            _ext_module = load_inline(
                name="halo_tunable_gemm_ext",
                cpp_sources=[_CPP_SRC],
                cuda_sources=[_CUDA_SRC],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3"],
                extra_ldflags=["-lcublasLt"],
                with_cuda=True,
                build_directory=_ext_build_dir,
                verbose=False,
            )
            _ext_module.warm_device(torch.cuda.current_device())
        finally:
            if not prev_arch:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    except Exception as exc:
        logger.warning("HALO_TUNABLE_GEMM: failed to build cuBLASLt extension (%s); keeping PyTorch default.", exc)
        _ext_module = None
    return _ext_module


def warm_tunable_gemm() -> bool:
    """Compile and load the cuBLASLt tuning extension eagerly at model load when ``HALO_TUNABLE_GEMM=1``."""
    if not tunable_gemm_enabled() or not torch.cuda.is_available():
        return False
    return _load_extension() is not None


def tunable_gemm_stats() -> dict[str, int]:
    """Return runtime cache counts for diagnostics and tests."""
    if _ext_module is None:
        return {"total_2d": 0, "tuned_2d": 0, "tuned_grouped": len(_grouped_backend_cache)}
    total_2d, tuned_2d, tuned_lt_grp = _ext_module.cache_stats()
    return {
        "total_2d": int(total_2d),
        "tuned_2d": int(tuned_2d),
        "tuned_grouped": int(len(_grouped_backend_cache)),
        "tuned_grouped_cublaslt": int(tuned_lt_grp),
    }


def tunable_gemm_entries_2d() -> list[tuple[int, int, int, int, int, int, int, float, float]]:
    """Return per-shape 2D tuning entries ``(m, k, n, op_a, op_b, beta_nz, mode, base_ms, best_ms)``."""
    if _ext_module is None:
        return []
    return list(_ext_module.cache_entries_2d())


def reset_tunable_gemm_caches() -> None:
    """Clear in-memory runtime tuning caches (for tests)."""
    _grouped_backend_cache.clear()
    if _ext_module is not None:
        _ext_module.clear_caches()


def tunable_mm_raw(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    dynamic_m: bool = False,
    coarse_m: bool = False,
) -> torch.Tensor:
    """Runtime-tuned 2D ``a @ b`` without wrapping in an autograd node (for custom ``Function`` internals)."""
    if (
        not tunable_gemm_enabled()
        or ((coarse_m or dynamic_m) and tunable_gemm_fixed_shapes_only())
        or a.ndim != 2
        or b.ndim != 2
        or a.dtype != b.dtype
        or not (_is_plain_tunable_2d_cuda(a) and _is_plain_tunable_2d_cuda(b))
    ):
        return torch.mm(a, b)
    m, k = a.shape
    n = b.shape[1]
    if min(m, k, n) < _MIN_TUNABLE_MM_DIM or m * k * n < _MIN_TUNABLE_MM_MACS:
        return torch.mm(a, b)
    ext = _load_extension()
    if ext is None:
        return torch.mm(a, b)
    u_a = _unwrap_2d_operand(a)
    u_b = _unwrap_2d_operand(b)
    if u_a is None or u_b is None:
        return torch.mm(a, b)
    lt_b, op_b, ldb = u_a
    lt_a, op_a, lda = u_b
    out, _ = ext.run_gemm_2d(
        lt_a,
        lt_b,
        _dtype_id_for_tensor(a),
        m,
        k,
        n,
        lda,
        ldb,
        op_a,
        op_b,
        0,
        None,
        1.0,
        _bucket_mode(dynamic_m, coarse_m),
    )
    return out


def tunable_addmm_raw(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    alpha: float = 1.0,
    dynamic_m: bool = False,
    coarse_m: bool = False,
) -> torch.Tensor:
    """Runtime-tuned 2D ``alpha * (a @ b)`` (``beta=0``) supporting strided column-slice operands with zero copy."""
    if alpha == 1.0:
        return tunable_mm_raw(a, b, dynamic_m=dynamic_m, coarse_m=coarse_m)
    if (
        not tunable_gemm_enabled()
        or ((coarse_m or dynamic_m) and tunable_gemm_fixed_shapes_only())
        or a.ndim != 2
        or b.ndim != 2
        or a.dtype != b.dtype
        or not (_is_plain_tunable_2d_cuda(a) and _is_plain_tunable_2d_cuda(b))
    ):
        return torch.addmm(a.new_zeros((1, 1)), a, b, beta=0.0, alpha=alpha)
    m, k = a.shape
    n = b.shape[1]
    if min(m, k, n) < _MIN_TUNABLE_MM_DIM or m * k * n < _MIN_TUNABLE_MM_MACS:
        return torch.addmm(a.new_zeros((1, 1)), a, b, beta=0.0, alpha=alpha)
    ext = _load_extension()
    if ext is None:
        return torch.addmm(a.new_zeros((1, 1)), a, b, beta=0.0, alpha=alpha)
    u_a = _unwrap_2d_operand(a)
    u_b = _unwrap_2d_operand(b)
    if u_a is None or u_b is None:
        return torch.addmm(a.new_zeros((1, 1)), a, b, beta=0.0, alpha=alpha)
    lt_b, op_b, ldb = u_a
    lt_a, op_a, lda = u_b
    out, _ = ext.run_gemm_2d(
        lt_a,
        lt_b,
        _dtype_id_for_tensor(a),
        m,
        k,
        n,
        lda,
        ldb,
        op_a,
        op_b,
        0,
        None,
        float(alpha),
        _bucket_mode(dynamic_m, coarse_m),
    )
    return out


def tunable_mm_out(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    dynamic_m: bool = False,
    coarse_m: bool = False,
) -> torch.Tensor:
    """Runtime-tuned 2D ``torch.mm(a, b, out=out)`` supporting contiguous or column-sliced ``out``."""
    if (
        not tunable_gemm_enabled()
        or ((coarse_m or dynamic_m) and tunable_gemm_fixed_shapes_only())
        or a.ndim != 2
        or b.ndim != 2
        or out.ndim != 2
        or a.dtype != b.dtype
        or out.dtype != a.dtype
        or out.stride(1) != 1
        or out.stride(0) < b.shape[1]
        or not (_is_plain_tunable_2d_cuda(a) and _is_plain_tunable_2d_cuda(b) and _is_plain_tunable_2d_cuda(out))
    ):
        return torch.mm(a, b, out=out)
    m, k = a.shape
    n = b.shape[1]
    if out.shape != (m, n) or min(m, k, n) < _MIN_TUNABLE_MM_DIM or m * k * n < _MIN_TUNABLE_MM_MACS:
        return torch.mm(a, b, out=out)
    ext = _load_extension()
    if ext is None:
        return torch.mm(a, b, out=out)
    u_a = _unwrap_2d_operand(a)
    u_b = _unwrap_2d_operand(b)
    if u_a is None or u_b is None:
        return torch.mm(a, b, out=out)
    lt_b, op_b, ldb = u_a
    lt_a, op_a, lda = u_b
    ext.run_gemm_2d_into(
        lt_a,
        lt_b,
        out,
        None,
        _dtype_id_for_tensor(a),
        m,
        k,
        n,
        lda,
        ldb,
        op_a,
        op_b,
        0,
        None,
        1.0,
        0.0,
        _bucket_mode(dynamic_m, coarse_m),
    )
    return out


def tunable_addmm_(
    c: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    dynamic_m: bool = False,
) -> torch.Tensor:
    """In-place runtime-tuned 2D ``c.addmm_(a, b, beta=beta, alpha=alpha)`` with overflow-safe scratch tuning."""
    if (
        not tunable_gemm_enabled()
        or (dynamic_m and tunable_gemm_fixed_shapes_only())
        or a.ndim != 2
        or b.ndim != 2
        or c.ndim != 2
        or a.dtype != b.dtype
        or c.dtype != a.dtype
        or c.stride(1) != 1
        or c.stride(0) < b.shape[1]
        or not (_is_plain_tunable_2d_cuda(a) and _is_plain_tunable_2d_cuda(b) and _is_plain_tunable_2d_cuda(c))
    ):
        return c.addmm_(a, b, beta=beta, alpha=alpha)
    m, k = a.shape
    n = b.shape[1]
    if c.shape != (m, n) or min(m, k, n) < _MIN_TUNABLE_MM_DIM or m * k * n < _MIN_TUNABLE_MM_MACS:
        return c.addmm_(a, b, beta=beta, alpha=alpha)
    ext = _load_extension()
    if ext is None:
        return c.addmm_(a, b, beta=beta, alpha=alpha)
    u_a = _unwrap_2d_operand(a)
    u_b = _unwrap_2d_operand(b)
    if u_a is None or u_b is None:
        return c.addmm_(a, b, beta=beta, alpha=alpha)
    lt_b, op_b, ldb = u_a
    lt_a, op_a, lda = u_b
    ext.run_gemm_2d_into(
        lt_a,
        lt_b,
        c,
        None,
        _dtype_id_for_tensor(a),
        m,
        k,
        n,
        lda,
        ldb,
        op_a,
        op_b,
        0,
        None,
        float(alpha),
        float(beta),
        1 if dynamic_m else 0,
    )
    return c


class _TunableLinearFunction(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        w_c = weight.contiguous()
        b_c = bias.contiguous() if bias is not None else None
        m, k = x_2d.shape
        n = w_c.shape[0]
        ext = _load_extension()
        dtype_id = _dtype_id_for_tensor(x_2d)
        if ext is not None and m > 0:
            epilogue = 1 if b_c is not None else 0
            out_2d, _ = ext.run_gemm_2d(w_c, x_2d, dtype_id, m, k, n, 0, 0, 1, 0, epilogue, b_c, 1.0, 0)
        else:
            out_2d = F.linear(x_2d, w_c, b_c)
        ctx.save_for_backward(x_2d, w_c)
        ctx.has_bias = b_c is not None
        ctx.orig_shape = orig_shape
        return out_2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_c = ctx.saved_tensors
        need_x, need_w, need_b = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2] and ctx.has_bias,
        )
        grad_x = grad_w = grad_b = None
        if not (need_x or need_w or need_b):
            return None, None, None
        n, k = w_c.shape
        g_2d = grad_output.contiguous().view(-1, n)
        m = g_2d.shape[0]
        ext = _load_extension()
        dtype_id = _dtype_id_for_tensor(g_2d)
        if ext is not None and m > 0:
            if need_x:
                epi_x = 2 if (need_b and not need_w) else 0
                grad_x_2d, bg = ext.run_gemm_2d(w_c, g_2d, dtype_id, m, n, k, 0, 0, 0, 0, epi_x, None, 1.0, 0)
                grad_x = grad_x_2d.view(ctx.orig_shape)
                if epi_x == 2:
                    grad_b = bg
            if need_w:
                epi_w = 3 if (need_b and grad_b is None) else 0
                grad_w, bg = ext.run_gemm_2d(g_2d, x_2d, dtype_id, k, m, n, 0, 0, 0, 1, epi_w, None, 1.0, 0)
                grad_w = grad_w.t()
                if epi_w == 3:
                    grad_b = bg
            if need_b and grad_b is None:
                grad_b = g_2d.sum(dim=0)
        else:
            if need_x:
                grad_x = torch.mm(g_2d, w_c).view(ctx.orig_shape)
            if need_w:
                grad_w = torch.mm(g_2d.t(), x_2d)
            if need_b:
                grad_b = g_2d.sum(dim=0)
        return grad_x, grad_w, grad_b


class _TunableMMFunction(Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        b: torch.Tensor,
        bias: torch.Tensor | None,
        dynamic_m: bool,
    ) -> torch.Tensor:
        a_c = a.contiguous()
        b_c = b.contiguous()
        bias_c = bias.contiguous() if bias is not None else None
        m, k = a_c.shape
        n = b_c.shape[1]
        ext = _load_extension()
        dtype_id = _dtype_id_for_tensor(a_c)
        bmode = 1 if dynamic_m else 0
        if ext is not None and m > 0:
            epilogue = 1 if bias_c is not None else 0
            out, _ = ext.run_gemm_2d(b_c, a_c, dtype_id, m, k, n, 0, 0, 0, 0, epilogue, bias_c, 1.0, bmode)
        else:
            out = torch.addmm(bias_c, a_c, b_c) if bias_c is not None else torch.mm(a_c, b_c)
        ctx.save_for_backward(a_c, b_c)
        ctx.has_bias = bias_c is not None
        ctx.dynamic_m = dynamic_m
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a_c, b_c = ctx.saved_tensors
        need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_bias = ctx.needs_input_grad[2] and ctx.has_bias
        grad_a = grad_b = grad_bias = None
        if not (need_a or need_b or need_bias):
            return None, None, None, None
        g_c = grad_output.contiguous()
        m, n = g_c.shape
        k = a_c.shape[1]
        ext = _load_extension()
        dtype_id = _dtype_id_for_tensor(g_c)
        bmode = 1 if ctx.dynamic_m else 0
        if ext is not None and m > 0:
            if need_a:
                epi_a = 2 if (need_bias and not need_b) else 0
                grad_a, bg = ext.run_gemm_2d(b_c, g_c, dtype_id, m, n, k, 0, 0, 1, 0, epi_a, None, 1.0, bmode)
                if epi_a == 2:
                    grad_bias = bg
            if need_b:
                epi_b = 3 if (need_bias and grad_bias is None) else 0
                grad_b, bg = ext.run_gemm_2d(g_c, a_c, dtype_id, k, m, n, 0, 0, 0, 1, epi_b, None, 1.0, bmode)
                if epi_b == 3:
                    grad_bias = bg
            if need_bias and grad_bias is None:
                grad_bias = g_c.sum(dim=0)
        else:
            if need_a:
                grad_a = torch.mm(g_c, b_c.t())
            if need_b:
                grad_b = torch.mm(a_c.t(), g_c)
            if need_bias:
                grad_bias = g_c.sum(dim=0)
        return grad_a, grad_b, grad_bias, None


def _autocast_operands(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if torch.is_autocast_enabled("cuda"):
        target = torch.get_autocast_dtype("cuda")
        x = x.to(target) if x.dtype != target else x
        weight = weight.to(target) if weight.dtype != target else weight
        if bias is not None and bias.dtype != target:
            bias = bias.to(target)
    return x, weight, bias


def tunable_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Drop-in ``F.linear`` backed by runtime cuBLASLt tuning for plain CUDA bf16/fp32 tensors."""
    if not tunable_gemm_enabled() or not x.is_cuda:
        return F.linear(x, weight, bias)
    x_c, w_c, b_c = _autocast_operands(x, weight, bias)
    if (
        x_c.dtype != w_c.dtype
        or not (_is_plain_tunable_2d_cuda(x_c) and _is_plain_tunable_2d_cuda(w_c))
        or (b_c is not None and (not _is_plain_tunable_2d_cuda(b_c) or b_c.dtype != x_c.dtype))
    ):
        return F.linear(x, weight, bias)
    return _TunableLinearFunction.apply(x_c, w_c, b_c)


def tunable_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    dynamic_m: bool = False,
) -> torch.Tensor:
    """Runtime-tuned 2D matmul ``a @ b (+ bias)`` for plain CUDA bf16/fp32 tensors."""
    if not tunable_gemm_enabled() or (dynamic_m and tunable_gemm_fixed_shapes_only()) or not a.is_cuda:
        return torch.addmm(bias, a, b) if bias is not None else torch.mm(a, b)
    a_c, b_c, bias_c = _autocast_operands(a, b, bias)
    if (
        a_c.ndim != 2
        or b_c.ndim != 2
        or a_c.dtype != b_c.dtype
        or not (_is_plain_tunable_2d_cuda(a_c) and _is_plain_tunable_2d_cuda(b_c))
        or (bias_c is not None and (not _is_plain_tunable_2d_cuda(bias_c) or bias_c.dtype != a_c.dtype))
    ):
        return torch.addmm(bias, a, b) if bias is not None else torch.mm(a, b)
    return _TunableMMFunction.apply(a_c, b_c, bias_c, dynamic_m)


class _SplitTunableMMFunction(Function):
    """Zero-copy per-expert tuned 2D GEMMs for sorted MoE tokens (SM89 path with fused bias/bgrad)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        counts: tuple[int, ...],
    ) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous() if bias is not None else None
        total_tokens, k_dim = x_c.shape
        n_dim = w_c.shape[2]
        out = torch.empty((total_tokens, n_dim), dtype=x_c.dtype, device=x_c.device)
        ext = _load_extension() if x_c.is_cuda else None
        start = 0
        for e_idx, count in enumerate(counts):
            if count == 0:
                continue
            end = start + count
            x_e = x_c[start:end]
            w_e = w_c[e_idx]
            out_e = out[start:end]
            b_e = b_c[e_idx] if b_c is not None else None
            if ext is not None:
                epi = 1 if b_e is not None else 0
                ext.run_gemm_2d_into(w_e, x_e, out_e, None, 0, count, k_dim, n_dim, 0, 0, 0, 0, epi, b_e, 1.0, 0.0, 1)
            elif b_e is not None:
                torch.addmm(b_e, x_e, w_e, out=out_e)
            else:
                torch.mm(x_e, w_e, out=out_e)
            start = end
        ctx.save_for_backward(x_c, w_c)
        ctx.has_bias = b_c is not None
        ctx.counts = counts
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        counts = ctx.counts
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_b = ctx.needs_input_grad[2] and ctx.has_bias
        grad_x = torch.empty_like(x_c) if need_x else None
        grad_w = torch.zeros_like(w_c) if need_w else None
        grad_b = torch.zeros((w_c.shape[0], w_c.shape[2]), dtype=w_c.dtype, device=w_c.device) if need_b else None
        if not (need_x or need_w or need_b):
            return None, None, None, None
        g_c = grad_output.contiguous()
        k_dim, n_dim = w_c.shape[1], w_c.shape[2]
        ext = _load_extension() if g_c.is_cuda else None
        start = 0
        for e_idx, count in enumerate(counts):
            if count == 0:
                continue
            end = start + count
            x_e = x_c[start:end]
            w_e = w_c[e_idx]
            g_e = g_c[start:end]
            if ext is not None:
                if need_x:
                    epi_x = 2 if (need_b and not need_w) else 0
                    bg_slot = grad_b[e_idx] if epi_x == 2 else None
                    ext.run_gemm_2d_into(
                        w_e,
                        g_e,
                        grad_x[start:end],
                        bg_slot,
                        0,
                        count,
                        n_dim,
                        k_dim,
                        0,
                        0,
                        1,
                        0,
                        epi_x,
                        None,
                        1.0,
                        0.0,
                        1,
                    )
                if need_w:
                    epi_w = 3 if (need_b and not (need_x and not need_w)) else 0
                    bg_slot = grad_b[e_idx] if epi_w == 3 else None
                    ext.run_gemm_2d_into(
                        g_e,
                        x_e,
                        grad_w[e_idx],
                        bg_slot,
                        0,
                        k_dim,
                        count,
                        n_dim,
                        0,
                        0,
                        0,
                        1,
                        epi_w,
                        None,
                        1.0,
                        0.0,
                        1,
                    )
                elif need_b and not need_x:
                    torch.sum(g_e, dim=0, out=grad_b[e_idx])
            else:
                if need_x:
                    torch.mm(g_e, w_e.t(), out=grad_x[start:end])
                if need_w:
                    torch.mm(x_e.t(), g_e, out=grad_w[e_idx])
                if need_b:
                    torch.sum(g_e, dim=0, out=grad_b[e_idx])
            start = end
        return grad_x, grad_w, grad_b, None


def tunable_split_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    counts: tuple[int, ...],
) -> torch.Tensor:
    """Zero-copy per-expert tuned 2D GEMMs with fused bias/bgrad epilogues for pre-sorted MoE tokens."""
    return _SplitTunableMMFunction.apply(x, weight, bias, counts)


def _get_triton_grouped_api() -> tuple[Any, Any] | None:
    global _triton_grouped_api, _triton_grouped_probed
    if _triton_grouped_probed:
        return _triton_grouped_api
    _triton_grouped_probed = True
    try:
        tk_mm = importlib.import_module("triton_kernels.matmul")
        tk_rt = importlib.import_module("triton_kernels.routing")
        if hasattr(tk_mm, "matmul") and hasattr(tk_rt, "RaggedTensorMetadata"):
            _triton_grouped_api = (tk_mm.matmul, tk_rt.RaggedTensorMetadata)
    except Exception:
        _triton_grouped_api = None
    return _triton_grouped_api


def _run_triton_grouped(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    api = _get_triton_grouped_api()
    assert api is not None
    tk_matmul, ragged_meta_cls = api
    starts = torch.empty_like(offs)
    starts[0] = 0
    if offs.numel() > 1:
        starts[1:] = offs[:-1]
    sizes = offs - starts
    meta = ragged_meta_cls.from_slice_sizes(sizes, offs.numel())
    return tk_matmul(x, w, None, gather_indx=None, scatter_indx=None, ragged_metadata=meta)


def _time_cuda_ms(fn, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    return statistics.median(times)


def _parity_ok_py(cand: torch.Tensor, ref_sum: float, ref_norm: float) -> bool:
    cf = cand.float()
    cs = cf.sum().item()
    cn = cf.square().sum().item()
    if not (torch.isfinite(torch.tensor(cs)).item() and torch.isfinite(torch.tensor(cn)).item()):
        return False
    scale_norm = max(1e-6, abs(ref_norm))
    if abs(cn - ref_norm) > 2e-2 * scale_norm:
        return False
    scale_sum = max(1e-3, (max(0.0, ref_norm) * cand.numel()) ** 0.5)
    return abs(cs - ref_sum) <= 2e-2 * scale_sum


def _select_grouped_backend(
    op_kind: int,
    a_base: torch.Tensor,
    b_base: torch.Tensor,
    offs: torch.Tensor,
    total_tokens: int,
    k_dim: int,
    n_dim: int,
    torch_fn,
) -> int:
    dev = a_base.device.index
    num_experts = offs.numel()
    avg_bucket = bucket_dynamic_dim(max(1, total_tokens // max(1, num_experts)))
    key = (dev, op_kind, num_experts, k_dim, n_dim, avg_bucket)

    ref_out = torch_fn()
    rf = ref_out.float()
    ref_sum = rf.sum().item()
    ref_norm = rf.square().sum().item()
    del rf, ref_out
    base_ms = _time_cuda_ms(torch_fn, warmup=2, iters=5)

    best_backend = _GRP_TORCH
    best_ms = base_ms

    ext = _load_extension()
    if ext is not None:
        lt_ok, lt_ms = ext.tune_grouped_cublaslt(
            a_base, b_base, offs, op_kind, total_tokens, k_dim, n_dim, base_ms, ref_sum, ref_norm
        )
        if lt_ok and lt_ms > 0.0 and lt_ms < best_ms * 0.995:
            best_backend = _GRP_CUBLASLT
            best_ms = lt_ms

    if op_kind in (0, 1) and torch.cuda.get_device_capability(dev)[0] >= 9 and _get_triton_grouped_api() is not None:
        try:
            tk_x = b_base
            tk_w = a_base if op_kind == 0 else a_base.transpose(-2, -1)
            tk_out = _run_triton_grouped(tk_x, tk_w, offs)
            ok_tk = _parity_ok_py(tk_out, ref_sum, ref_norm)
            del tk_out
            if ok_tk:
                tk_ms = _time_cuda_ms(lambda: _run_triton_grouped(tk_x, tk_w, offs), warmup=2, iters=5)
                if tk_ms < best_ms * 0.995:
                    best_backend = _GRP_TRITON
                    best_ms = tk_ms
        except Exception:
            pass

    _grouped_backend_cache[key] = best_backend
    return best_backend


def _dispatch_grouped(
    op_kind: int,
    a_base: torch.Tensor,
    b_base: torch.Tensor,
    offs: torch.Tensor | None,
    total_tokens: int,
    k_dim: int,
    n_dim: int,
    torch_fn,
) -> torch.Tensor:
    if (
        offs is None
        or total_tokens == 0
        or offs.numel() == 0
        or not _is_plain_bf16_cuda(a_base)
        or not _is_plain_bf16_cuda(b_base)
        or not (is_plain_tensor(offs) and offs.is_cuda and offs.dtype == torch.int32)
        or not a_base.is_contiguous()
        or not b_base.is_contiguous()
    ):
        return torch_fn()

    dev = a_base.device.index
    num_experts = offs.numel()
    avg_bucket = bucket_dynamic_dim(max(1, total_tokens // max(1, num_experts)))
    key = (dev, op_kind, num_experts, k_dim, n_dim, avg_bucket)

    backend = _grouped_backend_cache.get(key)
    if backend is None:
        if torch.cuda.is_current_stream_capturing():
            return torch_fn()
        backend = _select_grouped_backend(op_kind, a_base, b_base, offs, total_tokens, k_dim, n_dim, torch_fn)

    if backend == _GRP_CUBLASLT and _ext_module is not None:
        ok, out = _ext_module.run_grouped_cublaslt(a_base, b_base, offs, op_kind, total_tokens, k_dim, n_dim)
        if ok:
            return out
        return torch_fn()

    if backend == _GRP_TRITON:
        tk_w = a_base if op_kind == 0 else a_base.transpose(-2, -1)
        return _run_triton_grouped(b_base, tk_w, offs)

    return torch_fn()


def tune_grouped_cublaslt_chunk(
    w_chunk: torch.Tensor,
    x_all: torch.Tensor,
    offs: torch.Tensor,
    e_start: int,
    e_count: int,
    *,
    dgrad: bool,
    base_ms: float,
) -> tuple[bool, float]:
    """Tune cuBLASLt grouped GEMM for a row-major ``w_chunk`` ``[e_count, N, K]`` slice (zero host-device sync)."""
    ext = _load_extension()
    if ext is None or torch.cuda.is_current_stream_capturing():
        return False, 0.0
    op_kind = 4 if dgrad else 3
    total_tokens = x_all.shape[0]
    n_dim, k_dim = w_chunk.shape[1], w_chunk.shape[2]
    return ext.tune_grouped_cublaslt_slice(
        w_chunk, x_all, offs, e_start, e_count, op_kind, total_tokens, k_dim, n_dim, float(base_ms), 0.0, 0.0, False
    )


def run_grouped_cublaslt_chunk_into(
    w_chunk: torch.Tensor,
    x_all: torch.Tensor,
    offs: torch.Tensor,
    out: torch.Tensor,
    e_start: int,
    e_count: int,
    *,
    dgrad: bool,
) -> bool:
    """Execute a tuned cuBLASLt grouped GEMM for row-major ``w_chunk`` ``[e_count, N, K]`` into ``out``."""
    ext = _load_extension()
    if ext is None:
        return False
    op_kind = 4 if dgrad else 3
    total_tokens = x_all.shape[0]
    n_dim, k_dim = w_chunk.shape[1], w_chunk.shape[2]
    return bool(
        ext.run_grouped_cublaslt_into(w_chunk, x_all, offs, out, e_start, e_count, op_kind, total_tokens, k_dim, n_dim)
    )


def tunable_grouped_mm_fwd(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    """Runtime-tuned ``F.grouped_mm(mat_a, mat_b, offs=offs)`` for 2D ``[T, K]`` x 3D ``[E, K, N]``."""
    if offs is None or mat_a.ndim != 2 or mat_b.ndim != 3:
        return F.grouped_mm(mat_a, mat_b, offs=offs)
    total_tokens, k_dim = mat_a.shape
    n_dim = mat_b.shape[2]
    return _dispatch_grouped(
        0,
        mat_b,
        mat_a,
        offs,
        total_tokens,
        k_dim,
        n_dim,
        lambda: F.grouped_mm(mat_a, mat_b, offs=offs),
    )


def tunable_grouped_mm_dgrad(
    grad_output: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None
) -> torch.Tensor:
    """Runtime-tuned ``F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs)``."""
    if offs is None or grad_output.ndim != 2 or mat_b.ndim != 3:
        return F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs)
    total_tokens = grad_output.shape[0]
    k_dim, n_dim = mat_b.shape[1], mat_b.shape[2]
    return _dispatch_grouped(
        1,
        mat_b,
        grad_output,
        offs,
        total_tokens,
        k_dim,
        n_dim,
        lambda: F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs),
    )


def tunable_grouped_mm_wgrad(
    mat_a: torch.Tensor, grad_output: torch.Tensor, offs: torch.Tensor | None
) -> torch.Tensor:
    """Runtime-tuned ``F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs)``."""
    if offs is None or mat_a.ndim != 2 or grad_output.ndim != 2:
        return F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs)
    total_tokens, k_dim = mat_a.shape
    n_dim = grad_output.shape[1]
    return _dispatch_grouped(
        2,
        grad_output,
        mat_a,
        offs,
        total_tokens,
        k_dim,
        n_dim,
        lambda: F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs),
    )
