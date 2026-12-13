"""Parallel 4-TU minimal-header C++/CUDA builder and runtime plan cache for ``tunable_gemm`` behind
``HALO_QWEN3_ASYNC_PRECOMPILE`` (default off). Eliminates monolithic ``<torch/extension.h>`` parsing,
compiles pure CUDA and lean ATen TUs concurrently via ninja into a persistent cache dir, and overlaps
the build with model loading on a daemon thread."""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import hashlib
import importlib.util
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils import cpp_extension

from halo.env import data_path
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_BUILD_SCHEMA_VERSION = "tg_mtu_v1"
_PLAN_CACHE_VERSION = 1

_EXTRA_SUMMARY_CUDA = r"""
#include <cuda_bf16.h>

namespace {

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <typename T>
__global__ void summary_stats_reduce_kernel(const T* __restrict__ data, int64_t n, double* __restrict__ out) {
    double s = 0.0;
    double sq = 0.0;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        double v = static_cast<double>(__bfloat162float(data[i]));
        s += v;
        sq += v * v;
    }
    s = warp_reduce_sum_f64(s);
    sq = warp_reduce_sum_f64(sq);
    __shared__ double smem_s[8];
    __shared__ double smem_sq[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem_s[warp] = s;
        smem_sq[warp] = sq;
    }
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        double bs = (lane < n_warps) ? smem_s[lane] : 0.0;
        double bsq = (lane < n_warps) ? smem_sq[lane] : 0.0;
        bs = warp_reduce_sum_f64(bs);
        bsq = warp_reduce_sum_f64(bsq);
        if (lane == 0) {
            atomicAdd(&out[0], bs);
            atomicAdd(&out[1], bsq);
        }
    }
}

template <>
__global__ void summary_stats_reduce_kernel<float>(
    const float* __restrict__ data, int64_t n, double* __restrict__ out
) {
    double s = 0.0;
    double sq = 0.0;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        double v = static_cast<double>(data[i]);
        s += v;
        sq += v * v;
    }
    s = warp_reduce_sum_f64(s);
    sq = warp_reduce_sum_f64(sq);
    __shared__ double smem_s[8];
    __shared__ double smem_sq[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem_s[warp] = s;
        smem_sq[warp] = sq;
    }
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        double bs = (lane < n_warps) ? smem_s[lane] : 0.0;
        double bsq = (lane < n_warps) ? smem_sq[lane] : 0.0;
        bs = warp_reduce_sum_f64(bs);
        bsq = warp_reduce_sum_f64(bsq);
        if (lane == 0) {
            atomicAdd(&out[0], bs);
            atomicAdd(&out[1], bsq);
        }
    }
}

} // namespace

void launch_summary_stats(
    const void* data,
    int64_t numel,
    bool is_bf16,
    double* out_dev,
    cudaStream_t stream
) {
    cudaMemsetAsync(out_dev, 0, 2 * sizeof(double), stream);
    if (numel <= 0) return;
    constexpr int threads = 256;
    int64_t blocks64 = (numel + threads - 1) / threads;
    int blocks = static_cast<int>(blocks64 > 256 ? 256 : blocks64);
    if (is_bf16) {
        summary_stats_reduce_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(data), numel, out_dev
        );
    } else {
        summary_stats_reduce_kernel<float><<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(data), numel, out_dev
        );
    }
}
"""

_COMMON_HEADER_PROLOGUE = r"""#pragma once
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/addmm.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/mm.h>
#include <ATen/ops/sum.h>
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Optional.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace torch {
using at::Tensor;
using at::TensorOptions;
using at::empty;
using at::empty_strided;
using at::zeros;
constexpr auto kBFloat16 = at::kBFloat16;
constexpr auto kByte = at::kByte;
constexpr auto kCUDA = at::kCUDA;
constexpr auto kFloat32 = at::kFloat;
constexpr auto kFloat64 = at::kDouble;
constexpr auto kInt32 = at::kInt;
constexpr auto kInt64 = at::kLong;
} // namespace torch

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

void launch_summary_stats(
    const void* data,
    int64_t numel,
    bool is_bf16,
    double* out_dev,
    cudaStream_t stream
);

constexpr size_t kMaxWorkspaceBytes = static_cast<size_t>(32) * 1024 * 1024;
constexpr size_t kMidWorkspaceBytes = static_cast<size_t>(8) * 1024 * 1024;
constexpr size_t kMinWorkspaceBytes = static_cast<size_t>(4) * 1024 * 1024;
constexpr float kMinGainRatio = 0.995f;

constexpr int kModeTorchDefault = 0;
constexpr int kModeCublasLtExact = 1;
constexpr int kModeCublasLtUnfusedBgrad = 2;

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

extern std::mutex g_mutex;
extern std::unordered_map<Gemm2DKey, Plan2D, Gemm2DKeyHash> g_plan2d_cache;
extern std::unordered_map<GroupedKey, GroupedPlan, GroupedKeyHash> g_grouped_cache;
extern bool g_plan2d_dirty;

int64_t bucket_dim(int64_t v);
int64_t bucket_coarse(int64_t v);
int64_t apply_bucket(int64_t v, int bucket_mode);
int get_cc_major(int dev);
bool stream_is_capturing(cudaStream_t stream);
torch::Tensor alloc_workspace(int dev, size_t bytes);
torch::Tensor try_alloc_tune_workspace(int dev, size_t& actual_bytes);
cudaDataType_t lt_data_type(int dtype_id);
cublasComputeType_t lt_compute_type(int dtype_id);
void compute_summary_stats(const torch::Tensor& t, double& sum_v, double& norm_v);
bool parity_ok(double cand_sum, double cand_norm, double ref_sum, double ref_norm, int64_t numel, int dtype_id);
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
);
"""

_BINDINGS_API_H = r"""#pragma once
#include <ATen/core/Tensor.h>
#include <c10/util/Optional.h>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

void warm_device(int dev);
std::tuple<at::Tensor, at::Tensor> run_gemm_2d(
    at::Tensor lt_a,
    at::Tensor lt_b,
    int dtype_id,
    int64_t m, int64_t k, int64_t n,
    int64_t lda, int64_t ldb,
    int op_a, int op_b, int epilogue,
    c10::optional<at::Tensor> bias_opt,
    float alpha,
    int bucket_mode
);
void run_gemm_2d_into(
    at::Tensor lt_a,
    at::Tensor lt_b,
    at::Tensor out,
    c10::optional<at::Tensor> bgrad_opt,
    int dtype_id,
    int64_t m, int64_t k, int64_t n,
    int64_t lda, int64_t ldb,
    int op_a, int op_b, int epilogue,
    c10::optional<at::Tensor> bias_opt,
    float alpha,
    float beta,
    int bucket_mode
);
std::pair<bool, float> tune_grouped_cublaslt(
    at::Tensor a_base_t,
    at::Tensor b_base_t,
    at::Tensor offs,
    int op_kind,
    int64_t T, int64_t K, int64_t N,
    float base_ms,
    double ref_sum,
    double ref_norm
);
std::pair<bool, float> tune_grouped_cublaslt_slice(
    at::Tensor a_base_t,
    at::Tensor b_base_t,
    at::Tensor offs,
    int32_t e_start, int32_t e_count,
    int op_kind,
    int64_t T, int64_t K, int64_t N,
    float base_ms,
    double ref_sum,
    double ref_norm,
    bool check_parity
);
std::pair<bool, at::Tensor> run_grouped_cublaslt(
    at::Tensor a_base_t,
    at::Tensor b_base_t,
    at::Tensor offs,
    int op_kind,
    int64_t T, int64_t K, int64_t N
);
bool run_grouped_cublaslt_into(
    at::Tensor a_base_t,
    at::Tensor b_base_t,
    at::Tensor offs,
    at::Tensor out,
    int32_t e_start, int32_t e_count,
    int op_kind,
    int64_t T, int64_t K, int64_t N
);
std::tuple<int, int, int> cache_stats();
std::vector<std::tuple<int64_t, int64_t, int64_t, int, int, int, int, float, float>> cache_entries_2d();
void clear_caches();
std::string export_2d_plans_bytes(int dev);
int import_2d_plans_bytes(int dev, const std::string& blob);
bool has_dirty_2d_plans();
void mark_2d_plans_clean();
"""

_HOST_2D_EXTRA_HELPERS = r"""
std::mutex g_mutex;
std::unordered_map<Gemm2DKey, Plan2D, Gemm2DKeyHash> g_plan2d_cache;
static std::unordered_map<uint64_t, torch::Tensor> g_zero_scalars;
static std::unordered_map<int, torch::Tensor> g_summary_scratch;
static std::unordered_map<int, std::pair<cudaEvent_t, cudaEvent_t>> g_timing_events;
static std::unordered_map<uint64_t, std::vector<AlgoCapInfo>> g_algo_caps_cache;
bool g_plan2d_dirty = false;

static std::pair<cudaEvent_t, cudaEvent_t> get_timing_events(int dev) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_timing_events.find(dev);
        if (it != g_timing_events.end()) return it->second;
    }
    c10::cuda::CUDAGuard device_guard(dev);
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

static double* get_summary_scratch_ptr(int dev) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_summary_scratch.find(dev);
        if (it != g_summary_scratch.end()) return it->second.data_ptr<double>();
    }
    auto buf = torch::zeros({2}, torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA, dev));
    std::lock_guard<std::mutex> lock(g_mutex);
    auto [it, _] = g_summary_scratch.emplace(dev, buf);
    return it->second.data_ptr<double>();
}

static const std::vector<AlgoCapInfo>& get_algo_cap_infos(cublasLtHandle_t handle, int dev, int dtype_id) {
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

void compute_summary_stats(const torch::Tensor& t, double& sum_v, double& norm_v) {
    int64_t n = t.numel();
    if (n == 0) {
        sum_v = 0.0;
        norm_v = 0.0;
        return;
    }
    if (t.is_cuda() && t.is_contiguous() &&
        (t.scalar_type() == torch::kBFloat16 || t.scalar_type() == torch::kFloat32)) {
        int dev = t.get_device();
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
        double* out_dev = get_summary_scratch_ptr(dev);
        launch_summary_stats(t.data_ptr(), n, t.scalar_type() == torch::kBFloat16, out_dev, stream);
        double host_out[2] = {0.0, 0.0};
        cudaMemcpyAsync(host_out, out_dev, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        sum_v = host_out[0];
        norm_v = host_out[1];
        return;
    }
    // Chunked fallback for strided/non-contiguous tensors keeps peak transient VRAM bounded (~64 MB).
    constexpr int64_t kMaxChunkElems = 16LL * 1024 * 1024;
    if (t.dim() == 2 && n > kMaxChunkElems) {
        int64_t rows = t.size(0);
        int64_t cols = std::max<int64_t>(1, t.size(1));
        int64_t step_rows = std::max<int64_t>(1, kMaxChunkElems / cols);
        double acc_s = 0.0;
        double acc_sq = 0.0;
        for (int64_t r0 = 0; r0 < rows; r0 += step_rows) {
            int64_t r1 = std::min(rows, r0 + step_rows);
            auto sl = t.slice(0, r0, r1);
            auto slf = (sl.scalar_type() == torch::kFloat32) ? sl : sl.to(torch::kFloat32);
            acc_s += slf.sum().item<double>();
            acc_sq += slf.square().sum().item<double>();
        }
        sum_v = acc_s;
        norm_v = acc_sq;
        return;
    }
    auto tf = (t.scalar_type() == torch::kFloat32) ? t : t.to(torch::kFloat32);
    sum_v = tf.sum().item<double>();
    norm_v = tf.square().sum().item<double>();
}
"""

_PLAN_SERIALIZATION_CPP = r"""
namespace {

struct PlanCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t cublas_lt_ver;
    int32_t cc_major;
    int32_t cc_minor;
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
constexpr uint32_t kPlanCacheMagic = 0x48544750u; // 'HTGP'

void get_device_cc(int dev, int32_t& major, int32_t& minor) {
    major = 0;
    minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
}

} // namespace

std::string export_2d_plans_bytes(int dev) {
    int32_t major = 0, minor = 0;
    get_device_cc(dev, major, minor);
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
    hdr.version = __PLAN_CACHE_VERSION__;
    hdr.cublas_lt_ver = static_cast<uint32_t>(cublasLtGetVersion());
    hdr.cc_major = major;
    hdr.cc_minor = minor;
    hdr.count = static_cast<uint32_t>(recs.size());

    std::string out;
    out.resize(sizeof(hdr) + recs.size() * sizeof(SerializedPlan2D));
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    if (!recs.empty()) {
        std::memcpy(out.data() + sizeof(hdr), recs.data(), recs.size() * sizeof(SerializedPlan2D));
    }
    return out;
}

int import_2d_plans_bytes(int dev, const std::string& blob) {
    if (blob.size() < sizeof(PlanCacheHeader)) return 0;
    PlanCacheHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    int32_t major = 0, minor = 0;
    get_device_cc(dev, major, minor);
    if (hdr.magic != kPlanCacheMagic || hdr.version != __PLAN_CACHE_VERSION__ ||
        hdr.cublas_lt_ver != static_cast<uint32_t>(cublasLtGetVersion()) ||
        hdr.cc_major != major || hdr.cc_minor != minor) {
        return 0;
    }
    size_t expected = sizeof(PlanCacheHeader) + static_cast<size_t>(hdr.count) * sizeof(SerializedPlan2D);
    if (blob.size() != expected) return 0;
    int loaded = 0;
    std::lock_guard<std::mutex> lock(g_mutex);
    for (uint32_t i = 0; i < hdr.count; ++i) {
        SerializedPlan2D r{};
        std::memcpy(&r, blob.data() + sizeof(PlanCacheHeader) + i * sizeof(SerializedPlan2D), sizeof(r));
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
        g_plan2d_cache.emplace(key, plan);
        ++loaded;
    }
    return loaded;
}

bool has_dirty_2d_plans() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_plan2d_dirty;
}

void mark_2d_plans_clean() {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_plan2d_dirty = false;
}
"""


@dataclass
class _PendingBuild:
    arch_tag: str
    thread: threading.Thread
    module: Any = None
    build_dir: str | None = None
    build_s: float = 0.0
    warm_hit: bool = False
    error: BaseException | None = None


_build_lock = threading.Lock()
_cached_ext: dict[str, tuple[Any, str]] = {}
_pending_builds: dict[str, _PendingBuild] = {}
_plan_cache_atexit_registered = False


def _require_slice(src: str, start_anchor: str, end_anchor: str) -> str:
    i0 = src.find(start_anchor)
    if i0 < 0:
        raise ValueError(f"tunable_gemm_build: missing anchor {start_anchor!r}")
    i1 = src.find(end_anchor, i0)
    if i1 < 0:
        raise ValueError(f"tunable_gemm_build: missing end anchor {end_anchor!r}")
    return src[i0:i1]


def build_tunable_gemm_multi_tu_sources(cpp_src: str, cuda_src: str) -> dict[str, str]:
    """Split ``tunable_gemm`` sources into 4 parallel minimal-header TUs (zero ``<torch/extension.h>``)."""
    # Extract the original helper block from bucket_dim through lt_compute_type.
    helpers_2d = _require_slice(cpp_src, "int64_t bucket_dim(", "struct Gemm2DKey {")
    # Extract get_zero_scalar through run_torch_2d (we replace compute_summary_stats with zero-alloc CUDA version).
    zero_to_torch2d = _require_slice(cpp_src, "torch::Tensor get_zero_scalar(", "void compute_summary_stats(")
    # Extract parity_ok through time_lt_2d_ms.
    parity_to_timer = _require_slice(cpp_src, "bool parity_ok(", "struct AlgoCand {")
    # Extract algo_eq + search_best_lt_algo + tune_2d + run_gemm_2d_into + run_gemm_2d.
    search_to_end2d = _require_slice(cpp_src, "bool algo_eq(", "struct GroupedMetaBufs {")
    # Extract grouped GEMM section + stats + clear_caches (strip trailing '} // namespace').
    grouped_section = _require_slice(cpp_src, "struct GroupedMetaBufs {", "PYBIND11_MODULE(")
    ns_end = grouped_section.rfind("} // namespace")
    if ns_end != -1:
        grouped_section = grouped_section[:ns_end]

    # Swap per-call cudaEventCreate/Destroy in time_torch_2d_ms and time_lt_2d_ms for cached per-device events.
    parity_to_timer = parity_to_timer.replace(
        "    cudaEvent_t ev0, ev1;\n    cudaEventCreate(&ev0);\n    cudaEventCreate(&ev1);\n",
        "    auto [ev0, ev1] = get_timing_events(dev);\n",
        1,
    )
    parity_to_timer = parity_to_timer.replace(
        "    cudaEventDestroy(ev0);\n    cudaEventDestroy(ev1);\n",
        "",
        1,
    )
    parity_to_timer = parity_to_timer.replace(
        "    cudaEvent_t ev0, ev1;\n    cudaEventCreate(&ev0);\n    cudaEventCreate(&ev1);\n",
        "    int cur_dev = 0;\n    cudaGetDevice(&cur_dev);\n    auto [ev0, ev1] = get_timing_events(cur_dev);\n",
        1,
    )
    parity_to_timer = parity_to_timer.replace(
        "            cudaEventDestroy(ev0);\n            cudaEventDestroy(ev1);\n",
        "",
    )
    parity_to_timer = parity_to_timer.replace(
        "    cudaEventDestroy(ev0);\n    cudaEventDestroy(ev1);\n",
        "",
    )

    # Replace repeated AlgoCapInfo queries inside search_best_lt_algo with cached per-(dev, dtype_id) lookup.
    cap_old = _require_slice(
        search_to_end2d,
        "    // 2. Enumerate valid algo IDs round-robin across tiles so early algo IDs never starve later ones.",
        "        // Round-robin default-stage tiles across every algo_id first.",
    )
    cap_new = (
        "    // 2. Enumerate valid algo IDs round-robin across tiles using cached per-(dev, dtype_id) caps.\n"
        "    int cap_dev = 0;\n"
        "    cudaGetDevice(&cap_dev);\n"
        "    const std::vector<AlgoCapInfo>& infos = (!is_grouped)\n"
        "        ? get_algo_cap_infos(handle, cap_dev, dtype_id)\n"
        "        : *[]() { static const std::vector<AlgoCapInfo> empty; return &empty; }();\n"
        "    if (!infos.empty()) {\n"
        "        size_t max_tiles = 0;\n"
        "        for (const auto& info : infos) max_tiles = std::max(max_tiles, info.tiles.size());\n"
    )
    search_to_end2d = search_to_end2d.replace(cap_old, cap_new, 1)

    # Mark g_plan2d_dirty when tune_2d stores a newly measured plan, and validate disk-loaded plans once.
    store_old = (
        "        {\n"
        "            std::lock_guard<std::mutex> lock(g_mutex);\n"
        "            g_plan2d_cache[key] = plan;\n"
        "        }"
    )
    store_new = (
        "        {\n"
        "            std::lock_guard<std::mutex> lock(g_mutex);\n"
        "            g_plan2d_cache[key] = plan;\n"
        "            g_plan2d_dirty = true;\n"
        "        }"
    )
    if store_old not in search_to_end2d:
        raise ValueError("tunable_gemm_build: missing g_plan2d_cache store anchor")
    search_to_end2d = search_to_end2d.replace(store_old, store_new, 1)

    check_old = "    if (bucket_mode > 0 && (m != plan.tuned_m || k != plan.tuned_k)) {"
    check_new = "    if (plan.needs_check || (bucket_mode > 0 && (m != plan.tuned_m || k != plan.tuned_k))) {"
    if check_old not in search_to_end2d:
        raise ValueError("tunable_gemm_build: missing bucket_mode check anchor")
    search_to_end2d = search_to_end2d.replace(check_old, check_new, 1)

    ws_assign_old = "            ws_size = chk.workspaceSize;"
    ws_assign_new = (
        "            ws_size = chk.workspaceSize;\n"
        "            if (plan.needs_check && m == plan.tuned_m && k == plan.tuned_k) {\n"
        "                std::lock_guard<std::mutex> lock(g_mutex);\n"
        "                auto it = g_plan2d_cache.find(key);\n"
        "                if (it != g_plan2d_cache.end()) {\n"
        "                    it->second.needs_check = false;\n"
        "                    it->second.workspace_size = chk.workspaceSize;\n"
        "                }\n"
        "            }"
    )
    if ws_assign_old not in search_to_end2d:
        raise ValueError("tunable_gemm_build: missing chk.workspaceSize anchor")
    search_to_end2d = search_to_end2d.replace(ws_assign_old, ws_assign_new, 1)

    # Also reset g_plan2d_dirty in clear_caches().
    grouped_section = grouped_section.replace(
        "    g_grouped_cache.clear();",
        "    g_grouped_cache.clear();\n    g_plan2d_dirty = false;",
        1,
    )

    host_2d_cpp = "\n".join(
        [
            '#include "tunable_gemm_common.h"',
            "",
            helpers_2d,
            _HOST_2D_EXTRA_HELPERS,
            zero_to_torch2d,
            parity_to_timer,
            search_to_end2d,
            _PLAN_SERIALIZATION_CPP.replace("__PLAN_CACHE_VERSION__", str(_PLAN_CACHE_VERSION)),
            "",
        ]
    )

    host_grouped_cpp = "\n".join(
        [
            '#include "tunable_gemm_common.h"',
            "",
            "std::unordered_map<GroupedKey, GroupedPlan, GroupedKeyHash> g_grouped_cache;",
            "",
            grouped_section,
            "",
        ]
    )

    bindings_cpp = "\n".join(
        [
            "#include <torch/csrc/utils/pybind.h>",
            '#include "tunable_gemm_api.h"',
            "",
            "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {",
            '    m.def("warm_device", &warm_device, "Pre-allocate per-device zero scalars");',
            '    m.def("run_gemm_2d", &run_gemm_2d, "Run runtime-tuned cuBLASLt 2D GEMM");',
            '    m.def("run_gemm_2d_into", &run_gemm_2d_into, "Run runtime-tuned cuBLASLt 2D GEMM into outputs");',
            '    m.def("tune_grouped_cublaslt", &tune_grouped_cublaslt, "Tune cuBLASLt grouped GEMM");',
            '    m.def("tune_grouped_cublaslt_slice", &tune_grouped_cublaslt_slice, "Tune grouped GEMM slice");',
            '    m.def("run_grouped_cublaslt", &run_grouped_cublaslt, "Run tuned cuBLASLt grouped GEMM");',
            '    m.def("run_grouped_cublaslt_into", &run_grouped_cublaslt_into, "Run grouped GEMM into output");',
            '    m.def("cache_stats", &cache_stats, "Return (total_2d, tuned_2d, tuned_grouped) cache sizes");',
            '    m.def("cache_entries_2d", &cache_entries_2d, "Return per-shape 2D GEMM tuning timings");',
            '    m.def("clear_caches", &clear_caches, "Clear in-memory tuning caches");',
            '    m.def("export_2d_plans_bytes", [](int dev) { return pybind11::bytes(export_2d_plans_bytes(dev)); });',
            '    m.def("import_2d_plans_bytes", &import_2d_plans_bytes);',
            '    m.def("has_dirty_2d_plans", &has_dirty_2d_plans);',
            '    m.def("mark_2d_plans_clean", &mark_2d_plans_clean);',
            "}",
            "",
        ]
    )

    cu_src = cuda_src.rstrip() + "\n" + _EXTRA_SUMMARY_CUDA
    return {
        "tunable_gemm_common.h": _COMMON_HEADER_PROLOGUE,
        "tunable_gemm_api.h": _BINDINGS_API_H,
        "cu_grouped_meta.cu": cu_src,
        "host_tunable_2d.cpp": host_2d_cpp,
        "host_tunable_grouped.cpp": host_grouped_cpp,
        "bindings.cpp": bindings_cpp,
    }


def _resolve_arch_tag(arch_tag: str | None) -> str:
    if arch_tag is not None:
        return arch_tag
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return f"sm{major}{minor}"
    return "cpu"


def compute_tunable_gemm_build_tag(cpp_src: str, cuda_src: str, arch_tag: str) -> str:
    """Content-hashed cache directory tag keyed on sources, schema version, PyTorch, CUDA, and GPU arch."""
    h = hashlib.sha256()
    h.update(_BUILD_SCHEMA_VERSION.encode("utf-8"))
    h.update(cpp_src.encode("utf-8"))
    h.update(cuda_src.encode("utf-8"))
    src_hash = h.hexdigest()[:12]
    cuda_ver = (torch.version.cuda or "none").replace(".", "_")
    torch_ver = torch.__version__.split("+")[0].replace(".", "_")
    return f"halo_tg_mtu_{src_hash}_pt{torch_ver}_cu{cuda_ver}_{arch_tag}"


def resolve_tunable_gemm_cache_dir(tag: str) -> str:
    """Persistent cache dir: honors ``TORCH_EXTENSIONS_DIR`` first (for cold-cache isolation), else ``data_path``."""
    candidates: list[str] = []
    ext_root = os.environ.get("TORCH_EXTENSIONS_DIR", "").strip()
    if ext_root:
        candidates.append(os.path.join(ext_root, tag))
    else:
        candidates.append(data_path("jit", tag))
        candidates.append(os.path.join(tempfile.gettempdir(), "halo_jit", tag))
    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            probe = os.path.join(path, ".write_probe")
            with open(probe, "w"):
                pass
            os.unlink(probe)
            return path
        except OSError:
            continue
    return tempfile.mkdtemp(prefix=f"halo_{tag}_")


def has_warm_tunable_gemm_so(cpp_src: str, cuda_src: str, arch_tag: str | None = None) -> bool:
    """Whether the compiled 4-TU ``.so`` already exists on disk for the active cache dir and arch."""
    key = _resolve_arch_tag(arch_tag)
    tag = compute_tunable_gemm_build_tag(cpp_src, cuda_src, key)
    ext_root = os.environ.get("TORCH_EXTENSIONS_DIR", "").strip()
    base = os.path.join(ext_root, tag) if ext_root else data_path("jit", tag)
    so_path = os.path.join(base, f"_{tag}.so")
    return os.path.isfile(so_path)


def _load_existing_so(ext_name: str, so_path: str) -> Any | None:
    spec = importlib.util.spec_from_file_location(ext_name, so_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_if_changed(path: str, content: str) -> None:
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as fh:
                if fh.read() == content:
                    return
        except OSError:
            pass
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)


def _plan_cache_path(build_dir: str, arch_tag: str) -> str:
    return os.path.join(build_dir, f"plans_{arch_tag}_v{_PLAN_CACHE_VERSION}.bin")


def _load_runtime_plans_from_disk(mod: Any, build_dir: str, arch_tag: str) -> int:
    if not torch.cuda.is_available():
        return 0
    path = _plan_cache_path(build_dir, arch_tag)
    if not os.path.isfile(path):
        return 0
    try:
        with open(path, "rb") as fh:
            blob = fh.read()
        if not blob:
            return 0
        dev = torch.cuda.current_device()
        return int(mod.import_2d_plans_bytes(dev, blob))
    except Exception:
        return 0


def save_tunable_gemm_plan_cache() -> int:
    """Atomically persist runtime-tuned 2D GEMM plans to the extension cache dir (never writes shipped tables)."""
    if not torch.cuda.is_available():
        return 0
    saved = 0
    with _build_lock:
        items = list(_cached_ext.items())
    dev = torch.cuda.current_device()
    for arch_tag, (mod, build_dir) in items:
        try:
            if not mod.has_dirty_2d_plans():
                continue
            path = _plan_cache_path(build_dir, arch_tag)
            lock_path = path + ".lock"
            os.makedirs(build_dir, exist_ok=True)
            with open(lock_path, "w") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    # Merge any plans written by another launch before persisting.
                    if os.path.isfile(path):
                        with open(path, "rb") as existing_fh:
                            existing = existing_fh.read()
                        if existing:
                            mod.import_2d_plans_bytes(dev, existing)
                    blob = mod.export_2d_plans_bytes(dev)
                    tmp_path = f"{path}.{os.getpid()}.tmp"
                    with open(tmp_path, "wb") as out_fh:
                        out_fh.write(blob)
                    os.replace(tmp_path, path)
                    mod.mark_2d_plans_clean()
                    saved += 1
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            continue
    return saved


def _register_plan_atexit() -> None:
    global _plan_cache_atexit_registered
    if not _plan_cache_atexit_registered:
        _plan_cache_atexit_registered = True
        atexit.register(save_tunable_gemm_plan_cache)


def _build_or_load_parallel(
    cpp_src: str,
    cuda_src: str,
    arch_tag: str,
    *,
    max_jobs: int | None = None,
) -> tuple[Any, str, float, bool]:
    """Compile the 4 lean TUs in parallel (flock-guarded) or directly load the cached ``.so``."""
    t0 = time.perf_counter()
    tag = compute_tunable_gemm_build_tag(cpp_src, cuda_src, arch_tag)
    ext_name = f"_{tag}"
    build_dir = resolve_tunable_gemm_cache_dir(tag)
    so_path = os.path.join(build_dir, f"{ext_name}.so")
    lock_path = os.path.join(build_dir, ".build.lock")

    with open(lock_path, "w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if os.path.isfile(so_path):
                mod = _load_existing_so(ext_name, so_path)
                if mod is not None:
                    return mod, build_dir, time.perf_counter() - t0, True

            tu_files = build_tunable_gemm_multi_tu_sources(cpp_src, cuda_src)
            compile_sources: list[str] = []
            for fname, content in sorted(tu_files.items()):
                fpath = os.path.join(build_dir, fname)
                _write_if_changed(fpath, content)
                if fname.endswith((".cu", ".cpp")):
                    compile_sources.append(fpath)

            prev_max_jobs = os.environ.get("MAX_JOBS")
            prev_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
            if prev_max_jobs is None:
                jobs = max_jobs if max_jobs is not None else min(len(compile_sources), available_cpu_count())
                os.environ["MAX_JOBS"] = str(max(1, jobs))
            pinned_arch = False
            if arch_tag.startswith("sm") and arch_tag[2:].isdigit():
                digits = arch_tag[2:]
                os.environ["TORCH_CUDA_ARCH_LIST"] = f"{digits[:-1]}.{digits[-1]}"
                pinned_arch = True
            try:
                mod = cpp_extension.load(
                    name=ext_name,
                    sources=compile_sources,
                    build_directory=build_dir,
                    extra_cflags=["-O2"],
                    extra_cuda_cflags=["-O3"],
                    extra_include_paths=[build_dir],
                    extra_ldflags=["-lcublasLt"],
                    with_cuda=True,
                    verbose=False,
                )
            finally:
                if prev_max_jobs is None:
                    os.environ.pop("MAX_JOBS", None)
                if pinned_arch:
                    if prev_arch_list is None:
                        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                    else:
                        os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch_list
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    return mod, build_dir, time.perf_counter() - t0, False


def _finalize_loaded_module(mod: Any, build_dir: str, arch_tag: str) -> Any:
    if torch.cuda.is_available():
        mod.warm_device(torch.cuda.current_device())
        _load_runtime_plans_from_disk(mod, build_dir, arch_tag)
        _register_plan_atexit()
    return mod


def start_tunable_gemm_build_async(
    cpp_src: str,
    cuda_src: str,
    arch_tag: str | None = None,
    *,
    max_jobs: int | None = None,
) -> bool:
    """Launch the parallel 4-TU ``tunable_gemm`` build on a daemon thread. Returns ``True`` if started."""
    key = _resolve_arch_tag(arch_tag)
    with _build_lock:
        if key in _cached_ext or key in _pending_builds:
            return False

        def _worker(pending: _PendingBuild) -> None:
            try:
                mod, build_dir, dt, warm = _build_or_load_parallel(cpp_src, cuda_src, key, max_jobs=max_jobs)
                pending.module = mod
                pending.build_dir = build_dir
                pending.build_s = dt
                pending.warm_hit = warm
            except BaseException as err:  # noqa: BLE001
                pending.error = err

        placeholder = threading.Thread(name=f"halo-tg-cuda-{key}", daemon=True)
        pending = _PendingBuild(arch_tag=key, thread=placeholder)
        worker = threading.Thread(target=_worker, args=(pending,), name=f"halo-tg-cuda-{key}", daemon=True)
        pending.thread = worker
        _pending_builds[key] = pending
        worker.start()
        return True


def wait_tunable_gemm_build(arch_tag: str | None = None) -> tuple[Any | None, float, float, bool]:
    """Join any active background ``tunable_gemm`` build and return ``(mod, wait_s, build_s, warm_hit)``."""
    key = _resolve_arch_tag(arch_tag)
    with _build_lock:
        if key in _cached_ext:
            return _cached_ext[key][0], 0.0, 0.0, True
        pending = _pending_builds.get(key)
    if pending is None:
        return None, 0.0, 0.0, False
    t0 = time.perf_counter()
    pending.thread.join()
    wait_s = time.perf_counter() - t0
    with _build_lock:
        _pending_builds.pop(key, None)
        if pending.error is None and pending.module is not None and pending.build_dir is not None:
            _cached_ext[key] = (pending.module, pending.build_dir)
    if pending.error is not None:
        raise pending.error
    assert pending.build_dir is not None
    _finalize_loaded_module(pending.module, pending.build_dir, key)
    return pending.module, wait_s, pending.build_s, pending.warm_hit


def load_tunable_gemm_extension_parallel(cpp_src: str, cuda_src: str, arch_tag: str | None = None) -> Any:
    """Return the parallel 4-TU ``tunable_gemm`` extension, joining any in-flight build or building/loading now."""
    key = _resolve_arch_tag(arch_tag)
    with _build_lock:
        cached = _cached_ext.get(key)
        if cached is not None:
            return cached[0]
        has_pending = key in _pending_builds
    if has_pending:
        mod, _wait_s, _build_s, _warm = wait_tunable_gemm_build(key)
        if mod is not None:
            return mod
    mod, build_dir, _dt, _warm = _build_or_load_parallel(cpp_src, cuda_src, key)
    with _build_lock:
        _cached_ext[key] = (mod, build_dir)
    return _finalize_loaded_module(mod, build_dir, key)


def reset_tunable_gemm_build_state() -> None:
    """Join any in-flight background builds and clear process-local extension caches (for tests)."""
    with _build_lock:
        keys = list(_pending_builds)
    for key in keys:
        with contextlib.suppress(Exception):
            wait_tunable_gemm_build(key)
    with _build_lock:
        _pending_builds.clear()
        _cached_ext.clear()
