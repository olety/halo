"""SM90/SM89 runtime cuBLASLt 2D+grouped BF16 GEMM autotuner, fused QKV, and int32 MoE glue for Nemotron-H.

Gated behind ``HALO_NEMOTRON_TUNABLE_GEMM`` (default off = exact base behavior); zero shipped tuning tables,
zero host-device sync on the hot path, and exact fallbacks on CPU and non-SM90 hardware."""

from __future__ import annotations

import atexit
import importlib
import logging
import os
import shutil
import tempfile
from typing import Any

import torch
import torch.nn.functional as F

from halo.env import env_flag, nemotron_async_precompile_enabled
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.moe_route_sort import (
    NONLOCAL_EXPERT_ID_MESSAGE,
    RECEIVE_COUNTS_DISAGREE,
    sort_routing_by_expert,
)
from halo.kernels.nemotron_cuda_build import load_nemotron_tg_cuda_ops_parallel

logger = logging.getLogger(__name__)

NEMOTRON_TUNABLE_GEMM_ENV = "HALO_NEMOTRON_TUNABLE_GEMM"

# Minimum static K/N width eligible for runtime 2D cuBLASLt tuning (skips tiny routers).
MIN_TUNABLE_GEMM_DIM = 128

# Nemotron-centered 3 * 2^k geometric-midpoint buckets so all 11 EP8 points (avg_m = 384..18432) sit at bucket
# centers with +/-41% routing-skew headroom and zero mid-run re-tuning.
NEMOTRON_DYNAMIC_DIM_BUCKETS: tuple[int, ...] = (
    24,
    48,
    96,
    192,
    272,
    543,
    1086,
    2172,
    4344,
    8689,
    17378,
    34756,
)

_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)
_MAX_CUDA_ROUTE_TOPK = 32
_MAX_CUDA_ROUTE_EXPERTS = 256

# Lowercase mutable module state (conventions: UPPER_SNAKE is immutable only).
_ext_module: Any = None
_ext_load_attempted = False
_ext_build_dir: str | None = None


def nemotron_tunable_gemm_enabled() -> bool:
    """Whether ``HALO_NEMOTRON_TUNABLE_GEMM`` is active (default off = byte-identical head)."""
    return env_flag(NEMOTRON_TUNABLE_GEMM_ENV, False)


def bucket_nemotron_dynamic_dim(size: int) -> int:
    """Quantize a dynamic routed token count into Nemotron-centered geometric-midpoint buckets."""
    for bound in NEMOTRON_DYNAMIC_DIM_BUCKETS:
        if size <= bound:
            return bound
    return 65536


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    return type(tensor) in _PLAIN_TENSOR_TYPES and not hasattr(tensor, "_local_tensor")


def _is_plain_bf16_cuda(tensor: torch.Tensor) -> bool:
    return _is_plain_tensor(tensor) and tensor.is_cuda and tensor.dtype == torch.bfloat16


def _cleanup_build_dir() -> None:
    if _ext_build_dir is not None:
        shutil.rmtree(_ext_build_dir, ignore_errors=True)


NEMOTRON_TUNABLE_GEMM_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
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

namespace {

constexpr int64_t kMinTunableDim = 128;
constexpr size_t kMaxTuneWorkspaceBytes = static_cast<size_t>(32) * 1024 * 1024;
constexpr size_t kMidTuneWorkspaceBytes = static_cast<size_t>(8) * 1024 * 1024;
constexpr size_t kMinTuneWorkspaceBytes = static_cast<size_t>(4) * 1024 * 1024;
constexpr float kMinGainRatio = 0.995f;
constexpr int kMaxLoop2DExperts = 32;

constexpr int kGemmModeTorchDefault = 0;
constexpr int kGemmModeCublasLt = 1;

constexpr int kGrpModeTorchDefault = 0;
constexpr int kGrpModeCublasLtGrouped = 1;
constexpr int kGrpModeCublasLtLoop2D = 2;

constexpr int kRouteBlockRows = 128;
constexpr int kMaxRouteTopK = 32;
constexpr int kMaxRouteExperts = 256;

inline int64_t tg_bucket_dim(int64_t v) {
    static constexpr int64_t kBounds[] = {
        24, 48, 96, 192, 272, 543, 1086, 2172, 4344, 8689, 17378, 34756
    };
    for (int64_t b : kBounds) {
        if (v <= b) return b;
    }
    return 65536;
}

inline int tg_get_cc_major(int dev) {
    static std::mutex cc_mutex;
    static std::unordered_map<int, int> cc_map;
    std::lock_guard<std::mutex> lock(cc_mutex);
    auto it = cc_map.find(dev);
    if (it != cc_map.end()) return it->second;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cc_map.emplace(dev, major);
    return major;
}

inline bool tg_cold_step1_opt_enabled() {
    const char* v = std::getenv("HALO_NEMOTRON_COLD_STEP1_OPT");
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "YES") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "ON") == 0;
}

inline at::Tensor tg_alloc_bytes(int dev, size_t bytes) {
    if (bytes == 0) return at::Tensor();
    return at::empty(
        {static_cast<int64_t>(bytes)},
        at::TensorOptions().dtype(at::kByte).device(at::kCUDA, dev)
    );
}

inline at::Tensor tg_try_alloc_tune_ws(int dev, size_t& actual_bytes) {
    for (size_t try_bytes : {kMaxTuneWorkspaceBytes, kMidTuneWorkspaceBytes, kMinTuneWorkspaceBytes}) {
        try {
            auto t = tg_alloc_bytes(dev, try_bytes);
            actual_bytes = try_bytes;
            return t;
        } catch (...) {
            continue;
        }
    }
    actual_bytes = 0;
    return at::Tensor();
}

struct WorkspaceKey {
    int dev;
    uintptr_t stream_id;
    bool operator==(const WorkspaceKey& o) const { return dev == o.dev && stream_id == o.stream_id; }
};

struct WorkspaceKeyHash {
    size_t operator()(const WorkspaceKey& k) const {
        return std::hash<int>()(k.dev) ^ (std::hash<uintptr_t>()(k.stream_id) << 1);
    }
};

struct Gemm2DKey {
    int device;
    int64_t m_key, k_key, n;
    int op_a, op_b;
    int beta_flag;
    int dynamic_m;

    bool operator==(const Gemm2DKey& o) const {
        return device == o.device && m_key == o.m_key && k_key == o.k_key && n == o.n &&
               op_a == o.op_a && op_b == o.op_b && beta_flag == o.beta_flag &&
               dynamic_m == o.dynamic_m;
    }
};

struct Gemm2DKeyHash {
    size_t operator()(const Gemm2DKey& x) const {
        size_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(x.device));
        mix(static_cast<uint64_t>(x.m_key));
        mix(static_cast<uint64_t>(x.k_key));
        mix(static_cast<uint64_t>(x.n));
        mix(static_cast<uint64_t>(x.op_a));
        mix(static_cast<uint64_t>(x.op_b));
        mix(static_cast<uint64_t>(x.beta_flag));
        mix(static_cast<uint64_t>(x.dynamic_m));
        return h;
    }
};

struct Plan2D {
    int mode = kGemmModeTorchDefault;
    cublasLtMatmulAlgo_t algo{};
    size_t workspace_size = 0;
    int64_t tuned_m = 0;
    int64_t tuned_k = 0;
    float base_ms = 0.0f;
    float best_ms = 0.0f;
    double tune_wall_ms = 0.0;
};

struct GroupedKey {
    int device;
    int op_kind;
    int E;
    int64_t K, N;
    int64_t avg_m_bucket;
    int has_host_offs;

    bool operator==(const GroupedKey& o) const {
        return device == o.device && op_kind == o.op_kind && E == o.E &&
               K == o.K && N == o.N && avg_m_bucket == o.avg_m_bucket &&
               has_host_offs == o.has_host_offs;
    }
};

struct GroupedKeyHash {
    size_t operator()(const GroupedKey& x) const {
        size_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(x.device));
        mix(static_cast<uint64_t>(x.op_kind));
        mix(static_cast<uint64_t>(x.E));
        mix(static_cast<uint64_t>(x.K));
        mix(static_cast<uint64_t>(x.N));
        mix(static_cast<uint64_t>(x.avg_m_bucket));
        mix(static_cast<uint64_t>(x.has_host_offs));
        return h;
    }
};

struct GroupedPlan {
    int mode = kGrpModeTorchDefault;
    cublasLtMatmulAlgo_t algo{};
    size_t workspace_size = 0;
    float base_ms = 0.0f;
    float best_ms = 0.0f;
    double tune_wall_ms = 0.0;
};

struct GroupedScratchRing {
    static constexpr int kSlots = 4;
    int cap = 0;
    int slot = 0;
    at::Tensor ptrs[kSlots];
    at::Tensor dims[kSlots];

    void ensure(int dev, int E) {
        if (E <= cap) return;
        cap = std::max(E, 32);
        auto opts_i64 = at::TensorOptions().dtype(at::kLong).device(at::kCUDA, dev);
        auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, dev);
        for (int i = 0; i < kSlots; ++i) {
            ptrs[i] = at::empty({3 * cap}, opts_i64);
            dims[i] = at::empty({9 * cap}, opts_i32);
        }
    }
};

static std::mutex g_tg_mutex;
static std::unordered_map<WorkspaceKey, at::Tensor, WorkspaceKeyHash> g_tg_workspaces;
static std::unordered_map<Gemm2DKey, Plan2D, Gemm2DKeyHash> g_tg_plan2d_cache;
static std::unordered_map<GroupedKey, GroupedPlan, GroupedKeyHash> g_tg_grouped_cache;
static std::unordered_map<int, GroupedScratchRing> g_tg_grouped_scratch;

inline void* tg_get_persistent_workspace(int dev, cudaStream_t stream, size_t req_bytes) {
    if (req_bytes == 0) return nullptr;
    WorkspaceKey wk{dev, reinterpret_cast<uintptr_t>(stream)};
    auto it = g_tg_workspaces.find(wk);
    if (it != g_tg_workspaces.end() && static_cast<size_t>(it->second.numel()) >= req_bytes) {
        return it->second.data_ptr();
    }
    size_t alloc_sz = std::min(kMaxTuneWorkspaceBytes, std::max(req_bytes, static_cast<size_t>(1) * 1024 * 1024));
    at::Tensor buf = tg_alloc_bytes(dev, alloc_sz);
    void* ptr = buf.data_ptr();
    g_tg_workspaces[wk] = std::move(buf);
    return ptr;
}

// ============================================================================
// 1. Int32 MoE Route Sort (3-kernel warp-scan counting sort, zero bitonic sort)
// ============================================================================

template <typename IdxT>
__global__ void route_hist_kernel(
    const IdxT* __restrict__ experts,
    int32_t* __restrict__ hist,
    int64_t n_rows,
    int n_local,
    int top_k
) {
    __shared__ int32_t smem_hist[kMaxRouteExperts];
    const int tid = threadIdx.x;
    for (int e = tid; e < n_local; e += blockDim.x) {
        smem_hist[e] = 0;
    }
    __syncthreads();

    const int64_t row = static_cast<int64_t>(blockIdx.x) * kRouteBlockRows + tid;
    if (row < n_rows) {
        const int64_t base = row * top_k;
        for (int k = 0; k < top_k; ++k) {
            int64_t e = static_cast<int64_t>(experts[base + k]);
            if (e >= 0 && e < n_local) {
                atomicAdd(&smem_hist[static_cast<int>(e)], 1);
            }
        }
    }
    __syncthreads();

    int32_t* out_row = hist + static_cast<int64_t>(blockIdx.x) * n_local;
    for (int e = tid; e < n_local; e += blockDim.x) {
        out_row[e] = smem_hist[e];
    }
}

__global__ void route_scan_kernel(
    const int32_t* __restrict__ hist,
    int32_t* __restrict__ offs,
    int32_t* __restrict__ block_base,
    int32_t* __restrict__ ok_out,
    int n_blocks,
    int n_local,
    int32_t n_valid
) {
    __shared__ int32_t smem_tot[kMaxRouteExperts];
    __shared__ int32_t smem_start[kMaxRouteExperts];
    const int e = threadIdx.x;

    if (e < n_local) {
        int32_t sum = 0;
        for (int b = 0; b < n_blocks; ++b) {
            sum += hist[static_cast<int64_t>(b) * n_local + e];
        }
        smem_tot[e] = sum;
    }
    __syncthreads();

    if (e == 0) {
        int32_t running = 0;
        for (int i = 0; i < n_local; ++i) {
            smem_start[i] = running;
            running += smem_tot[i];
            offs[i] = running;
        }
        ok_out[0] = (running == n_valid) ? 1 : 0;
    }
    __syncthreads();

    if (e < n_local) {
        int32_t cur = smem_start[e];
        for (int b = 0; b < n_blocks; ++b) {
            const int64_t idx = static_cast<int64_t>(b) * n_local + e;
            block_base[idx] = cur;
            cur += hist[idx];
        }
    }
}

template <typename IdxT, typename WeightT>
__global__ void route_place_i32_kernel(
    const IdxT* __restrict__ experts,
    const WeightT* __restrict__ weights,
    const int32_t* __restrict__ block_base,
    int32_t* __restrict__ dest_out,
    int32_t* __restrict__ sorted_token_idx,
    WeightT* __restrict__ sorted_weights,
    int32_t* __restrict__ inv_map,
    int64_t n_rows,
    int n_local,
    int32_t n_valid,
    int top_k
) {
    __shared__ int32_t smem_base[kMaxRouteExperts];
    __shared__ int32_t smem_warp[4];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    const int32_t* bbase = block_base + static_cast<int64_t>(blockIdx.x) * n_local;
    for (int e = tid; e < n_local; e += kRouteBlockRows) {
        smem_base[e] = bbase[e];
    }
    __syncthreads();

    const int64_t row = static_cast<int64_t>(blockIdx.x) * kRouteBlockRows + tid;
    const bool valid_row = row < n_rows;

    int32_t my_e[kMaxRouteTopK];
    WeightT my_w[kMaxRouteTopK];
    int32_t my_dest[kMaxRouteTopK];

    if (valid_row) {
        const int64_t slot_base = row * top_k;
        for (int k = 0; k < top_k; ++k) {
            int64_t e64 = static_cast<int64_t>(experts[slot_base + k]);
            my_e[k] = (e64 >= 0 && e64 < n_local) ? static_cast<int32_t>(e64) : -1;
            my_w[k] = weights[slot_base + k];
            my_dest[k] = n_valid;
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
            my_e[k] = -1;
            my_dest[k] = n_valid;
        }
    }

    for (int e = 0; e < n_local; ++e) {
        int32_t cnt = 0;
        if (valid_row) {
            for (int k = 0; k < top_k; ++k) {
                if (my_e[k] == e) ++cnt;
            }
        }
        int32_t val = cnt;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            int32_t up = __shfl_up_sync(0xffffffffu, val, offset);
            if (lane >= offset) val += up;
        }
        if (lane == 31) smem_warp[warp_id] = val;
        __syncthreads();

        int32_t warp_off = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp_id) warp_off += smem_warp[w];
        }
        if (cnt > 0) {
            int32_t rank = smem_base[e] + warp_off + (val - cnt);
            for (int k = 0; k < top_k; ++k) {
                if (my_e[k] == e) {
                    my_dest[k] = rank++;
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        const int64_t slot_base = row * top_k;
        for (int k = 0; k < top_k; ++k) {
            const int32_t d = my_dest[k];
            dest_out[slot_base + k] = d;
            if (d < n_valid) {
                sorted_token_idx[d] = static_cast<int32_t>(row);
                sorted_weights[d] = my_w[k];
            }
        }
        // Sort this row's top_k destinations ascending in registers (non-local sentinel n_valid sinks right).
        for (int i = 1; i < top_k; ++i) {
            int32_t key = my_dest[i];
            int j = i - 1;
            while (j >= 0 && my_dest[j] > key) {
                my_dest[j + 1] = my_dest[j];
                --j;
            }
            my_dest[j + 1] = key;
        }
        for (int k = 0; k < top_k; ++k) {
            inv_map[slot_base + k] = my_dest[k];
        }
    }
}

template <typename WeightT>
__global__ void route_unscatter_grad_w_kernel(
    const WeightT* __restrict__ grad_sorted,
    const int32_t* __restrict__ dest,
    WeightT* __restrict__ grad_out,
    int64_t n_slots,
    int32_t n_valid
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_slots) return;
    const int32_t d = dest[idx];
    grad_out[idx] = (d < n_valid) ? grad_sorted[d] : static_cast<WeightT>(0);
}

// ============================================================================
// 2. Vectorized 128-bit Int32 MoE Gather, Gather-Reduce, ReLU^2, and QKV Pack
// ============================================================================

__global__ void gather_bf16_i32_vec8_kernel(
    const uint4* __restrict__ src,
    const int32_t* __restrict__ idx,
    uint4* __restrict__ out,
    int64_t n_out,
    int64_t vec_h
) {
    const int64_t out_row = blockIdx.x;
    if (out_row >= n_out) return;
    const int64_t src_row = static_cast<int64_t>(idx[out_row]);
    const uint4* s_ptr = src + src_row * vec_h;
    uint4* d_ptr = out + out_row * vec_h;
    for (int64_t c = threadIdx.x; c < vec_h; c += blockDim.x) {
        d_ptr[c] = s_ptr[c];
    }
}

__global__ void gather_bf16_i32_scalar_kernel(
    const c10::BFloat16* __restrict__ src,
    const int32_t* __restrict__ idx,
    c10::BFloat16* __restrict__ out,
    int64_t n_out,
    int64_t hidden
) {
    const int64_t out_row = blockIdx.x;
    if (out_row >= n_out) return;
    const int64_t src_row = static_cast<int64_t>(idx[out_row]);
    const c10::BFloat16* s_ptr = src + src_row * hidden;
    c10::BFloat16* d_ptr = out + out_row * hidden;
    for (int64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        d_ptr[c] = s_ptr[c];
    }
}

template <bool HAS_WEIGHT, bool WEIGHT_BF16>
__global__ void gather_reduce_bf16_i32_vec8_kernel(
    const uint4* __restrict__ src,
    const void* __restrict__ weights,
    const int32_t* __restrict__ inv_map,
    uint4* __restrict__ out,
    int64_t n_out,
    int32_t n_src,
    int64_t vec_h,
    int top_k
) {
    __shared__ int32_t s_idx[kMaxRouteTopK];
    __shared__ float s_w[kMaxRouteTopK];

    const int64_t row = blockIdx.x;
    if (row >= n_out) return;
    const int tid = threadIdx.x;

    if (tid < top_k) {
        int32_t r = inv_map[row * top_k + tid];
        s_idx[tid] = r;
        if constexpr (HAS_WEIGHT) {
            if (r < n_src) {
                if constexpr (WEIGHT_BF16) {
                    s_w[tid] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(weights)[r]);
                } else {
                    s_w[tid] = reinterpret_cast<const float*>(weights)[r];
                }
            } else {
                s_w[tid] = 0.0f;
            }
        }
    }
    __syncthreads();

    uint4* d_ptr = out + row * vec_h;
    for (int64_t c = tid; c < vec_h; c += blockDim.x) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int32_t r = s_idx[k];
            if (r < n_src) {
                const uint4 v = src[static_cast<int64_t>(r) * vec_h + c];
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                float2 f0 = __bfloat1622float2(p2[0]);
                float2 f1 = __bfloat1622float2(p2[1]);
                float2 f2 = __bfloat1622float2(p2[2]);
                float2 f3 = __bfloat1622float2(p2[3]);
                if constexpr (HAS_WEIGHT) {
                    const float w = s_w[k];
                    acc0 += f0.x * w; acc1 += f0.y * w;
                    acc2 += f1.x * w; acc3 += f1.y * w;
                    acc4 += f2.x * w; acc5 += f2.y * w;
                    acc6 += f3.x * w; acc7 += f3.y * w;
                } else {
                    acc0 += f0.x; acc1 += f0.y;
                    acc2 += f1.x; acc3 += f1.y;
                    acc4 += f2.x; acc5 += f2.y;
                    acc6 += f3.x; acc7 += f3.y;
                }
            }
        }
        uint4 res;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&res);
        o2[0] = __float22bfloat162_rn(make_float2(acc0, acc1));
        o2[1] = __float22bfloat162_rn(make_float2(acc2, acc3));
        o2[2] = __float22bfloat162_rn(make_float2(acc4, acc5));
        o2[3] = __float22bfloat162_rn(make_float2(acc6, acc7));
        d_ptr[c] = res;
    }
}

template <bool HAS_WEIGHT, bool WEIGHT_BF16>
__global__ void gather_reduce_bf16_i32_scalar_kernel(
    const __nv_bfloat16* __restrict__ src,
    const void* __restrict__ weights,
    const int32_t* __restrict__ inv_map,
    __nv_bfloat16* __restrict__ out,
    int64_t n_out,
    int32_t n_src,
    int64_t hidden,
    int top_k
) {
    const int64_t row = blockIdx.x;
    if (row >= n_out) return;
    for (int64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int32_t r = inv_map[row * top_k + k];
            if (r < n_src) {
                float val = __bfloat162float(src[static_cast<int64_t>(r) * hidden + c]);
                if constexpr (HAS_WEIGHT) {
                    float w = WEIGHT_BF16
                        ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(weights)[r])
                        : reinterpret_cast<const float*>(weights)[r];
                    val *= w;
                }
                acc += val;
            }
        }
        out[row * hidden + c] = __float2bfloat16_rn(acc);
    }
}

template <bool WRITE_R>
__global__ void relu2_fwd_bf16_vec8_kernel(
    uint4* __restrict__ h_ptr,
    uint4* __restrict__ a_ptr,
    int64_t n_vec
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec) return;
    uint4 h_v = h_ptr[i];
    __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&h_v);
    uint4 r_v, a_v;
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r_v);
    __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&a_v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(h2[j]);
        float rx = fmaxf(f.x, 0.0f);
        float ry = fmaxf(f.y, 0.0f);
        __nv_bfloat162 rb = __float22bfloat162_rn(make_float2(rx, ry));
        float2 rf = __bfloat1622float2(rb);
        r2[j] = rb;
        a2[j] = __float22bfloat162_rn(make_float2(rf.x * rf.x, rf.y * rf.y));
    }
    if constexpr (WRITE_R) {
        h_ptr[i] = r_v;
    }
    a_ptr[i] = a_v;
}

template <bool APPLY_RELU>
__global__ void relu2_adjoint_bwd_bf16_vec8_kernel(
    const uint4* __restrict__ r_ptr,
    uint4* __restrict__ u_dh_ptr,
    const float* __restrict__ w_ptr,
    uint4* __restrict__ wa_ptr,
    float* __restrict__ dw_ptr,
    int64_t n_rows,
    int64_t vec_w,
    int need_dh,
    int need_wa,
    int need_dw
) {
    __shared__ float smem_red[8];
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;

    const float w = w_ptr[row];
    const float two_w = 2.0f * w;
    const uint4* r_row = r_ptr + row * vec_w;
    uint4* u_row = u_dh_ptr + row * vec_w;
    uint4* wa_row = wa_ptr + row * vec_w;

    float dot = 0.0f;
    for (int64_t c = threadIdx.x; c < vec_w; c += blockDim.x) {
        const uint4 rv = r_row[c];
        const uint4 uv = u_row[c];
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        uint4 dh_v, wa_v;
        __nv_bfloat162* dh2 = reinterpret_cast<__nv_bfloat162*>(&dh_v);
        __nv_bfloat162* wa2 = reinterpret_cast<__nv_bfloat162*>(&wa_v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 rf = __bfloat1622float2(r2[j]);
            if constexpr (APPLY_RELU) {
                rf.x = fmaxf(rf.x, 0.0f);
                rf.y = fmaxf(rf.y, 0.0f);
            }
            float2 uf = __bfloat1622float2(u2[j]);
            __nv_bfloat162 ab = __float22bfloat162_rn(make_float2(rf.x * rf.x, rf.y * rf.y));
            float2 af = __bfloat1622float2(ab);
            if (need_dw) {
                dot += uf.x * af.x + uf.y * af.y;
            }
            if (need_dh) {
                dh2[j] = __float22bfloat162_rn(make_float2(two_w * rf.x * uf.x, two_w * rf.y * uf.y));
            }
            if (need_wa) {
                wa2[j] = __float22bfloat162_rn(make_float2(w * af.x, w * af.y));
            }
        }
        if (need_dh) u_row[c] = dh_v;
        if (need_wa) wa_row[c] = wa_v;
    }

    if (need_dw) {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, offset);
        }
        if (lane == 0) smem_red[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float total = (lane < (blockDim.x >> 5)) ? smem_red[lane] : 0.0f;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffffu, total, offset);
            }
            if (lane == 0) dw_ptr[row] = total;
        }
    }
}

template <bool APPLY_RELU>
__global__ void relu2_mlp_bwd_bf16_vec8_kernel(
    const uint4* __restrict__ r_ptr,
    uint4* __restrict__ da_dh_ptr,
    uint4* __restrict__ a_ptr,
    int64_t n_vec,
    int need_a
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec) return;
    const uint4 rv = r_ptr[i];
    const uint4 dav = da_dh_ptr[i];
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* da2 = reinterpret_cast<const __nv_bfloat162*>(&dav);
    uint4 dh_v, a_v;
    __nv_bfloat162* dh2 = reinterpret_cast<__nv_bfloat162*>(&dh_v);
    __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&a_v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 rf = __bfloat1622float2(r2[j]);
        if constexpr (APPLY_RELU) {
            rf.x = fmaxf(rf.x, 0.0f);
            rf.y = fmaxf(rf.y, 0.0f);
        }
        float2 daf = __bfloat1622float2(da2[j]);
        dh2[j] = __float22bfloat162_rn(make_float2(2.0f * rf.x * daf.x, 2.0f * rf.y * daf.y));
        if (need_a) {
            a2[j] = __float22bfloat162_rn(make_float2(rf.x * rf.x, rf.y * rf.y));
        }
    }
    da_dh_ptr[i] = dh_v;
    if (need_a) a_ptr[i] = a_v;
}

__global__ void pack_qkv_bf16_vec8_kernel(
    const uint4* __restrict__ dq,
    const uint4* __restrict__ dk,
    const uint4* __restrict__ dv,
    uint4* __restrict__ out,
    int64_t n_tokens,
    int64_t vq,
    int64_t vk,
    int64_t vv
) {
    const int64_t row = blockIdx.x;
    if (row >= n_tokens) return;
    const int64_t vtot = vq + vk + vv;
    uint4* o_row = out + row * vtot;
    const uint4* q_row = dq + row * vq;
    const uint4* k_row = dk + row * vk;
    const uint4* v_row = dv + row * vv;
    for (int64_t c = threadIdx.x; c < vtot; c += blockDim.x) {
        if (c < vq) {
            o_row[c] = q_row[c];
        } else if (c < vq + vk) {
            o_row[c] = k_row[c - vq];
        } else {
            o_row[c] = v_row[c - vq - vk];
        }
    }
}

// ============================================================================
// 3. cuBLASLt 2D + Grouped BF16 Runtime Autotuner (SM89 + SM90)
// ============================================================================

__global__ void tg_build_grouped_meta_kernel(
    const int32_t* __restrict__ offs,
    int E,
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
    if (e >= E) return;
    int32_t start = (e == 0) ? 0 : offs[e - 1];
    int32_t end = offs[e];
    int32_t len = end - start;
    if (len < 0) len = 0;

    int64_t start64 = static_cast<int64_t>(start);
    int64_t e64 = static_cast<int64_t>(e);
    int64_t K64 = static_cast<int64_t>(K);
    int64_t N64 = static_cast<int64_t>(N);

    if (op_kind == 0) {
        // fwd: out[T, N] = X[T, K] @ W[E, K, N] -> col-major: D[N, len] = W[N, K] @ X[K, len]
        a_ptrs[e] = a_base + (e64 * K64 * N64) * 2LL;
        b_ptrs[e] = (len > 0) ? (b_base + (start64 * K64) * 2LL) : b_base;
        d_ptrs[e] = (len > 0) ? (d_base + (start64 * N64) * 2LL) : d_base;
        ra[e] = N; ca[e] = K;   lda[e] = N;
        rb[e] = K; cb[e] = len; ldb[e] = K;
        rd[e] = N; cd[e] = len; ldd[e] = N;
    } else if (op_kind == 1) {
        // dgrad: dX[T, K] = dY[T, N] @ W[E, K, N]^T -> col-major: D[K, len] = W[N, K]^T @ dY[N, len]
        a_ptrs[e] = a_base + (e64 * K64 * N64) * 2LL;
        b_ptrs[e] = (len > 0) ? (b_base + (start64 * N64) * 2LL) : b_base;
        d_ptrs[e] = (len > 0) ? (d_base + (start64 * K64) * 2LL) : d_base;
        ra[e] = N; ca[e] = K;   lda[e] = N;
        rb[e] = N; cb[e] = len; ldb[e] = N;
        rd[e] = K; cd[e] = len; ldd[e] = K;
    } else {
        // wgrad: dW[E, K, N] = X[T, K]^T @ dY[T, N] -> col-major: D[N, K] = dY[N, len] @ X[K, len]^T
        a_ptrs[e] = (len > 0) ? (a_base + (start64 * N64) * 2LL) : a_base;
        b_ptrs[e] = (len > 0) ? (b_base + (start64 * K64) * 2LL) : b_base;
        d_ptrs[e] = d_base + (e64 * K64 * N64) * 2LL;
        ra[e] = N; ca[e] = len; lda[e] = N;
        rb[e] = K; cb[e] = len; ldb[e] = K;
        rd[e] = N; cd[e] = K;   ldd[e] = N;
    }
}

inline void tg_init_2d_descs(
    int64_t m, int64_t k, int64_t n,
    int op_a, int op_b,
    cublasLtMatmulDescOpaque_t& desc_buf,
    cublasLtMatrixLayoutOpaque_t& la_buf,
    cublasLtMatrixLayoutOpaque_t& lb_buf,
    cublasLtMatrixLayoutOpaque_t& lc_buf
) {
    cublasLtMatmulDesc_t desc = &desc_buf;
    cublasLtMatmulDescInit(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t ta = op_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = op_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));

    uint64_t a_rows = static_cast<uint64_t>(op_a ? k : n);
    uint64_t a_cols = static_cast<uint64_t>(op_a ? n : k);
    uint64_t b_rows = static_cast<uint64_t>(op_b ? m : k);
    uint64_t b_cols = static_cast<uint64_t>(op_b ? k : m);
    cublasLtMatrixLayoutInit(&la_buf, CUDA_R_16BF, a_rows, a_cols, static_cast<int64_t>(a_rows));
    cublasLtMatrixLayoutInit(&lb_buf, CUDA_R_16BF, b_rows, b_cols, static_cast<int64_t>(b_rows));
    cublasLtMatrixLayoutInit(&lc_buf, CUDA_R_16BF, static_cast<uint64_t>(n), static_cast<uint64_t>(m), n);
}

inline void tg_run_torch_2d(
    const at::Tensor& lt_a,
    const at::Tensor& lt_b,
    int op_a, int op_b, float beta,
    const at::Tensor& c_in,
    at::Tensor& out
) {
    at::Tensor left = op_b ? lt_b.t() : lt_b;
    at::Tensor right = op_a ? lt_a.t() : lt_a;
    if (beta != 0.0f) {
        at::addmm_out(out, c_in, left, right, beta, 1.0f);
    } else {
        at::mm_out(out, left, right);
    }
}

inline void tg_compute_stats(const at::Tensor& t, double& sum_v, double& norm_v) {
    at::Tensor tf = t.to(at::kFloat);
    sum_v = tf.sum().item<double>();
    norm_v = tf.square().sum().item<double>();
}

inline bool tg_parity_ok(double cand_sum, double cand_norm, double ref_sum, double ref_norm, int64_t numel) {
    if (!std::isfinite(cand_sum) || !std::isfinite(cand_norm)) return false;
    double scale_norm = std::max(1.0, std::abs(ref_norm));
    if (std::abs(cand_norm - ref_norm) > 2e-2 * scale_norm + 1e-2) return false;
    double sum_tol = 2e-2 * std::sqrt(scale_norm * std::max<double>(1.0, static_cast<double>(numel))) + 1e-1;
    return std::abs(cand_sum - ref_sum) <= sum_tol;
}

inline float tg_median3(float a, float b, float c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

inline float tg_time_torch_2d_ms(
    const at::Tensor& lt_a, const at::Tensor& lt_b,
    int op_a, int op_b, float beta,
    const at::Tensor& c_in, at::Tensor& out,
    cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1,
    int warmup, int iters
) {
    for (int i = 0; i < warmup; ++i) {
        tg_run_torch_2d(lt_a, lt_b, op_a, op_b, beta, c_in, out);
    }
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
        tg_run_torch_2d(lt_a, lt_b, op_a, op_b, beta, c_in, out);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    return ms / iters;
}

inline float tg_time_lt_ms(
    cublasLtHandle_t handle,
    cublasLtMatmulDesc_t desc,
    const void* a_ptr, cublasLtMatrixLayout_t la,
    const void* b_ptr, cublasLtMatrixLayout_t lb,
    const void* c_ptr, cublasLtMatrixLayout_t lc,
    void* d_ptr, cublasLtMatrixLayout_t ld,
    float beta,
    const cublasLtMatmulAlgo_t& algo,
    void* ws_ptr, size_t ws_size,
    cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1,
    int warmup, int iters
) {
    float alpha = 1.0f;
    for (int i = 0; i < warmup; ++i) {
        auto st = cublasLtMatmul(handle, desc, &alpha, a_ptr, la, b_ptr, lb, &beta,
                                 c_ptr, lc, d_ptr, ld, &algo, ws_ptr, ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return -1.0f;
    }
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
        auto st = cublasLtMatmul(handle, desc, &alpha, a_ptr, la, b_ptr, lb, &beta,
                                 c_ptr, lc, d_ptr, ld, &algo, ws_ptr, ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return -1.0f;
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    return ms / iters;
}

struct TgAlgoCand {
    cublasLtMatmulAlgo_t algo;
    size_t ws;
    int algo_id;
};

struct TgAlgoCapInfo {
    int algo_id = 0;
    cublasLtMatmulAlgo_t base{};
    std::vector<uint32_t> tiles;
    std::vector<uint32_t> stages;
    int32_t splitk_sup = 0;
    uint32_t swizzle_sup = 0;
    int32_t custom_max = 0;
};

inline bool tg_algo_eq(const cublasLtMatmulAlgo_t& a, const cublasLtMatmulAlgo_t& b) {
    return std::memcmp(a.data, b.data, sizeof(a.data)) == 0;
}

std::pair<bool, TgAlgoCand> tg_search_best_lt_algo(
    cublasLtHandle_t handle,
    int cc_major,
    int64_t m, int64_t k, int64_t n,
    float beta,
    bool is_grouped,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t la,
    cublasLtMatrixLayout_t lb,
    cublasLtMatrixLayout_t lc,
    cublasLtMatmulPreference_t pref,
    const void* a_ptr,
    const void* b_ptr,
    const void* c_ptr,
    void* d_ptr,
    void* ws_ptr,
    size_t max_ws,
    cudaStream_t stream,
    cudaEvent_t ev0, cudaEvent_t ev1,
    float rough_ms,
    float& out_best_ms
) {
    const bool fast_cold = tg_cold_step1_opt_enabled();
    int coarse_w = 1, coarse_it = 3, fine_w = 2, fine_it = 8;
    size_t max_pass1 = 200;
    double budget_ms = 450.0;
    if (fast_cold) {
        coarse_w = 0; coarse_it = 1; fine_w = 1; fine_it = 2;
        max_pass1 = 16;
        budget_ms = (rough_ms >= 5.0f) ? 60.0 : (rough_ms >= 1.0f ? 32.0 : 18.0);
    } else if (rough_ms >= 5.0f) {
        coarse_w = 0; coarse_it = 1; fine_w = 1; fine_it = 3;
        max_pass1 = 90; budget_ms = 1200.0;
    } else if (rough_ms >= 1.0f) {
        coarse_w = 1; coarse_it = 2; fine_w = 2; fine_it = 5;
        max_pass1 = 140; budget_ms = 750.0;
    }

    auto t_start = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    };

    std::vector<TgAlgoCand> candidates;
    candidates.reserve(fast_cold ? 32 : 400);
    auto add_cand = [&](const cublasLtMatmulAlgo_t& algo, size_t ws, int aid) -> bool {
        if (ws > max_ws) return false;
        for (const auto& c : candidates) {
            if (tg_algo_eq(c.algo, algo)) return false;
        }
        candidates.push_back(TgAlgoCand{algo, ws, aid});
        return true;
    };

    // 1. Heuristic candidates first.
    constexpr int kMaxHeur = 64;
    const int req_heur = fast_cold ? 16 : kMaxHeur;
    cublasLtMatmulHeuristicResult_t hres[kMaxHeur];
    int n_heur = 0;
    if (cublasLtMatmulAlgoGetHeuristic(handle, desc, la, lb, lc, lc, pref, req_heur, hres, &n_heur) == CUBLAS_STATUS_SUCCESS) {
        for (int i = 0; i < n_heur; ++i) {
            if (hres[i].state == CUBLAS_STATUS_SUCCESS) {
                int32_t aid = 0;
                size_t sw = 0;
                cublasLtMatmulAlgoConfigGetAttribute(&hres[i].algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &sw);
                add_cand(hres[i].algo, hres[i].workspaceSize, aid);
            }
        }
    }

    // 2. Collect capabilities across all valid algo IDs (skipped in fast_cold when heuristics provide >= 4 algos).
    int algo_ids[64];
    int n_ids = 0;
    std::vector<TgAlgoCapInfo> infos;
    std::unordered_map<int, size_t> info_by_id;

    if (!fast_cold || candidates.size() < 4) {
        if (cublasLtMatmulAlgoGetIds(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                     CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                     64, algo_ids, &n_ids) == CUBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < n_ids; ++i) {
                TgAlgoCapInfo info;
                info.algo_id = algo_ids[i];
                if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                           CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                           info.algo_id, &info.base) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                size_t tmp_sz = 0;
                if (is_grouped) {
#if defined(CUBLASLT_ALGO_CAP_POINTER_ARRAY_GROUPED_SUPPORT)
                    int32_t grp_sup = 0;
                    if (cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_POINTER_ARRAY_GROUPED_SUPPORT,
                                                          &grp_sup, sizeof(grp_sup), &tmp_sz) != CUBLAS_STATUS_SUCCESS ||
                        grp_sup == 0) {
                        continue;
                    }
#else
                    continue;
#endif
                }

                size_t tile_bytes = 0;
                cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_TILE_IDS, nullptr, 0, &tile_bytes);
                if (tile_bytes >= sizeof(uint32_t)) {
                    info.tiles.resize(tile_bytes / sizeof(uint32_t));
                    cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_TILE_IDS, info.tiles.data(), tile_bytes, &tile_bytes);
                } else {
                    info.tiles.push_back(CUBLASLT_MATMUL_TILE_UNDEFINED);
                }

                size_t stage_bytes = 0;
                cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_STAGES_IDS, nullptr, 0, &stage_bytes);
                if (stage_bytes >= sizeof(uint32_t)) {
                    info.stages.resize(stage_bytes / sizeof(uint32_t));
                    cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_STAGES_IDS, info.stages.data(), stage_bytes, &stage_bytes);
                } else {
                    info.stages.push_back(CUBLASLT_MATMUL_STAGES_UNDEFINED);
                }

                cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &info.splitk_sup, sizeof(info.splitk_sup), &tmp_sz);
                cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &info.swizzle_sup, sizeof(info.swizzle_sup), &tmp_sz);
                cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, &info.custom_max, sizeof(info.custom_max), &tmp_sz);

                info_by_id[info.algo_id] = infos.size();
                infos.push_back(std::move(info));
            }
        }

        // 3. Breadth-first Pass 1: round-robin over tileId x splitK.
        bool allow_splitk_p1 = (!is_grouped) && (k >= 1024) && ((m * n <= 16777216LL) || (k >= 2 * std::min(m, n)));
        bool allow_splitk8_p1 = (!is_grouped) && (k >= 2048) && (m * n <= 8388608LL);
        size_t max_tiles = 0;
        for (const auto& info : infos) max_tiles = std::max(max_tiles, info.tiles.size());

        for (size_t ti = 0; ti < max_tiles && candidates.size() < max_pass1; ++ti) {
            for (const auto& info : infos) {
                if (ti >= info.tiles.size() || candidates.size() >= max_pass1) continue;
                uint32_t tile = info.tiles[ti];
                std::vector<int32_t> sks = {1};
                if (allow_splitk_p1 && info.splitk_sup) {
                    sks.push_back(2);
                    sks.push_back(4);
                    if (allow_splitk8_p1) sks.push_back(8);
                }
                for (int32_t sk : sks) {
                    if (candidates.size() >= max_pass1) break;
                    uint32_t try_stages[2] = {CUBLASLT_MATMUL_STAGES_UNDEFINED, info.stages[0]};
                    int n_try_stg = (info.stages[0] == CUBLASLT_MATMUL_STAGES_UNDEFINED) ? 1 : 2;
                    for (int si = 0; si < n_try_stg; ++si) {
                        cublasLtMatmulAlgo_t algo = info.base;
                        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
                        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &try_stages[si], sizeof(uint32_t));
                        if (sk > 1) {
                            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
                            uint32_t red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
                        }
                        cublasLtMatmulHeuristicResult_t chk{};
                        if (cublasLtMatmulAlgoCheck(handle, desc, la, lb, lc, lc, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                            chk.state == CUBLAS_STATUS_SUCCESS) {
                            add_cand(algo, chk.workspaceSize, info.algo_id);
                            break;
                        }
                    }
                }
            }
        }
    }

    if (candidates.empty()) return {false, TgAlgoCand{}};

    // 4. Coarse screen Pass 1.
    std::vector<std::pair<float, size_t>> scored;
    scored.reserve(candidates.size() + (fast_cold ? 0 : 180));
    const size_t min_screen = fast_cold ? 6 : 13;
    const double p1_limit = fast_cold ? budget_ms : budget_ms * 0.55;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (i >= min_screen && elapsed_ms() > p1_limit) break;
        float ms = tg_time_lt_ms(handle, desc, a_ptr, la, b_ptr, lb, c_ptr, lc, d_ptr, lc, beta,
                                 candidates[i].algo, ws_ptr, candidates[i].ws,
                                 stream, ev0, ev1, coarse_w, coarse_it);
        if (ms > 0.0f) scored.emplace_back(ms, i);
    }
    if (scored.empty()) return {false, TgAlgoCand{}};
    std::sort(scored.begin(), scored.end());

    // 5. Pass 2: coordinate refinement over top-6 winners (skipped in fast_cold).
    if (!fast_cold) {
        size_t p1_count = candidates.size();
        int refine_k = std::min<int>(6, static_cast<int>(scored.size()));
        std::vector<uint16_t> clusters = {static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_AUTO)};
        if (cc_major >= 9) {
            clusters.push_back(static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_1x1x1));
            clusters.push_back(static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x1x1));
            clusters.push_back(static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_1x2x1));
            clusters.push_back(static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x2x1));
            clusters.push_back(static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_4x1x1));
            clusters.push_back(static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_1x4x1));
        }

        for (int r = 0; r < refine_k && candidates.size() < p1_count + 160; ++r) {
            const auto& win = candidates[scored[r].second];
            auto it = info_by_id.find(win.algo_id);
            if (it == info_by_id.end()) continue;
            const auto& info = infos[it->second];

            uint32_t tile = CUBLASLT_MATMUL_TILE_UNDEFINED;
            uint32_t win_stg = CUBLASLT_MATMUL_STAGES_UNDEFINED;
            int32_t win_sk = 1;
            size_t sw = 0;
            cublasLtMatmulAlgoConfigGetAttribute(&win.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sw);
            cublasLtMatmulAlgoConfigGetAttribute(&win.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &win_stg, sizeof(win_stg), &sw);
            cublasLtMatmulAlgoConfigGetAttribute(&win.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &win_sk, sizeof(win_sk), &sw);
            if (win_sk < 1) win_sk = 1;

            size_t added_for_r = 0;
            auto try_add = [&](uint32_t stg, uint16_t cl, uint32_t swz, int32_t sk, int32_t co) {
                if (added_for_r >= 28 || candidates.size() >= p1_count + 160) return;
                cublasLtMatmulAlgo_t algo = info.base;
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stg, sizeof(stg));
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz));
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &co, sizeof(co));
                if (cc_major >= 9) {
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
                }
                if (sk > 1) {
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
                    uint32_t red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
                }
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(handle, desc, la, lb, lc, lc, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS) {
                    if (add_cand(algo, chk.workspaceSize, info.algo_id)) ++added_for_r;
                }
            };

            uint16_t cl_auto = static_cast<uint16_t>(CUBLASLT_CLUSTER_SHAPE_AUTO);
            for (uint32_t stg : info.stages) {
                try_add(stg, cl_auto, 0, win_sk, 0);
            }
            if (cc_major >= 9) {
                for (uint16_t cl : clusters) {
                    try_add(win_stg, cl, 0, win_sk, 0);
                    if (info.swizzle_sup) try_add(win_stg, cl, 1, win_sk, 0);
                }
            }
            int cmax = std::min<int>(info.custom_max, 3);
            for (uint32_t swz = 0; swz <= (info.swizzle_sup ? 1u : 0u); ++swz) {
                for (int32_t co = 0; co <= cmax; ++co) {
                    try_add(win_stg, cl_auto, swz, win_sk, co);
                }
            }
            if (!is_grouped && info.splitk_sup && k >= 1024) {
                for (int32_t sk : {2, 4, 8}) {
                    try_add(win_stg, cl_auto, 0, sk, 0);
                }
            }
        }

        for (size_t i = p1_count; i < candidates.size(); ++i) {
            if (elapsed_ms() > budget_ms) break;
            float ms = tg_time_lt_ms(handle, desc, a_ptr, la, b_ptr, lb, c_ptr, lc, d_ptr, lc, beta,
                                     candidates[i].algo, ws_ptr, candidates[i].ws,
                                     stream, ev0, ev1, coarse_w, coarse_it);
            if (ms > 0.0f) scored.emplace_back(ms, i);
        }
        std::sort(scored.begin(), scored.end());
    }

    // 6. Accurate fine timing on top candidates.
    int final_k = std::min<int>(fast_cold ? 2 : 6, static_cast<int>(scored.size()));
    float best_ms = 1e30f;
    bool found = false;
    TgAlgoCand best_cand{};
    for (int r = 0; r < final_k; ++r) {
        const auto& cand = candidates[scored[r].second];
        float ms = tg_time_lt_ms(handle, desc, a_ptr, la, b_ptr, lb, c_ptr, lc, d_ptr, lc, beta,
                                 cand.algo, ws_ptr, cand.ws,
                                 stream, ev0, ev1, fine_w, fine_it);
        if (ms > 0.0f && ms < best_ms) {
            best_ms = ms;
            best_cand = cand;
            found = true;
        }
    }
    out_best_ms = best_ms;
    return {found, best_cand};
}

Plan2D tg_tune_2d(
    int dev,
    const at::Tensor& lt_a,
    const at::Tensor& lt_b,
    int64_t m, int64_t k, int64_t n,
    int op_a, int op_b, float beta,
    const at::Tensor& c_in,
    const at::Tensor& live_out,
    cudaStream_t stream
) {
    auto t0 = std::chrono::steady_clock::now();
    Plan2D plan;
    plan.mode = kGemmModeTorchDefault;
    plan.tuned_m = m;
    plan.tuned_k = k;

    // Never mutate c_in during tuning when beta != 0 (handles both C != D and in-place C == D safely).
    at::Tensor tune_d;
    if (beta != 0.0f) {
        try {
            tune_d = at::empty_like(live_out);
        } catch (...) {
            return plan;
        }
    } else {
        tune_d = live_out;
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    const bool fast_cold = tg_cold_step1_opt_enabled();
    float rough_ms = tg_time_torch_2d_ms(lt_a, lt_b, op_a, op_b, beta, c_in, tune_d, stream, ev0, ev1, 1, 2);
    int ab_w = fast_cold ? 0 : ((rough_ms >= 5.0f) ? 1 : (rough_ms >= 1.0f ? 2 : 3));
    int ab_it = fast_cold ? ((rough_ms >= 1.0f) ? 2 : 3) : ((rough_ms >= 5.0f) ? 3 : (rough_ms >= 1.0f ? 5 : 8));

    double ref_sum = 0.0, ref_norm = 0.0;
    float init_base_ms = rough_ms;
    if (!fast_cold) {
        tg_run_torch_2d(lt_a, lt_b, op_a, op_b, beta, c_in, tune_d);
        tg_compute_stats(tune_d, ref_sum, ref_norm);
        init_base_ms = tg_time_torch_2d_ms(lt_a, lt_b, op_a, op_b, beta, c_in, tune_d, stream, ev0, ev1, ab_w, ab_it);
    }
    plan.base_ms = init_base_ms;
    plan.best_ms = init_base_ms;

    size_t max_ws = 0;
    at::Tensor ws_buf = tg_try_alloc_tune_ws(dev, max_ws);
    void* ws_ptr = (max_ws > 0) ? ws_buf.data_ptr() : nullptr;

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    int cc_major = tg_get_cc_major(dev);

    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, lc_buf;
    tg_init_2d_descs(m, k, n, op_a, op_b, desc_buf, la_buf, lb_buf, lc_buf);

    cublasLtMatmulPreferenceOpaque_t pref_buf;
    cublasLtMatmulPreferenceInit(&pref_buf);
    cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

    const void* c_ptr = (beta != 0.0f) ? c_in.data_ptr() : tune_d.data_ptr();
    float cand_ms = 1e30f;
    auto [ok, best_cand] = tg_search_best_lt_algo(
        handle, cc_major, m, k, n, beta, false,
        &desc_buf, &la_buf, &lb_buf, &lc_buf, &pref_buf,
        lt_a.data_ptr(), lt_b.data_ptr(), c_ptr, tune_d.data_ptr(),
        ws_ptr, max_ws, stream, ev0, ev1, rough_ms, cand_ms
    );

    const float ab_gate = fast_cold ? kMinGainRatio : 1.02f;
    if (ok && cand_ms < init_base_ms * ab_gate) {
        // Interleaved 3-round A/B zero-regression confirmation.
        float t_runs[3], l_runs[3];
        bool ab_ok = true;
        for (int r = 0; r < 3; ++r) {
            const int round_w = (fast_cold && r > 0) ? 0 : 1;
            if ((r & 1) == 0) {
                t_runs[r] = tg_time_torch_2d_ms(lt_a, lt_b, op_a, op_b, beta, c_in, tune_d, stream, ev0, ev1, round_w, ab_it);
                l_runs[r] = tg_time_lt_ms(handle, &desc_buf, lt_a.data_ptr(), &la_buf, lt_b.data_ptr(), &lb_buf,
                                          c_ptr, &lc_buf, tune_d.data_ptr(), &lc_buf, beta,
                                          best_cand.algo, ws_ptr, best_cand.ws, stream, ev0, ev1, round_w, ab_it);
            } else {
                l_runs[r] = tg_time_lt_ms(handle, &desc_buf, lt_a.data_ptr(), &la_buf, lt_b.data_ptr(), &lb_buf,
                                          c_ptr, &lc_buf, tune_d.data_ptr(), &lc_buf, beta,
                                          best_cand.algo, ws_ptr, best_cand.ws, stream, ev0, ev1, round_w, ab_it);
                t_runs[r] = tg_time_torch_2d_ms(lt_a, lt_b, op_a, op_b, beta, c_in, tune_d, stream, ev0, ev1, round_w, ab_it);
            }
            if (l_runs[r] <= 0.0f) { ab_ok = false; break; }
        }
        if (ab_ok) {
            float t_med = tg_median3(t_runs[0], t_runs[1], t_runs[2]);
            float l_med = tg_median3(l_runs[0], l_runs[1], l_runs[2]);
            if (l_med < t_med * kMinGainRatio) {
                float alpha = 1.0f;
                auto st = cublasLtMatmul(handle, &desc_buf, &alpha, lt_a.data_ptr(), &la_buf, lt_b.data_ptr(), &lb_buf,
                                         &beta, c_ptr, &lc_buf, tune_d.data_ptr(), &lc_buf,
                                         &best_cand.algo, ws_ptr, best_cand.ws, stream);
                if (st == CUBLAS_STATUS_SUCCESS) {
                    double cs = 0.0, cn = 0.0;
                    tg_compute_stats(tune_d, cs, cn);
                    if (fast_cold) {
                        tg_run_torch_2d(lt_a, lt_b, op_a, op_b, beta, c_in, tune_d);
                        tg_compute_stats(tune_d, ref_sum, ref_norm);
                    }
                    if (tg_parity_ok(cs, cn, ref_sum, ref_norm, tune_d.numel())) {
                        plan.mode = kGemmModeCublasLt;
                        plan.algo = best_cand.algo;
                        plan.workspace_size = best_cand.ws;
                        plan.base_ms = t_med;
                        plan.best_ms = l_med;
                    }
                }
            }
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    plan.tune_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return plan;
}

void tg_run_gemm_2d_into(
    const at::Tensor& lt_a,
    const at::Tensor& lt_b,
    const at::Tensor& c_in,
    at::Tensor& out,
    int64_t m, int64_t k, int64_t n,
    int op_a, int op_b, float beta,
    bool dynamic_m
) {
    const bool eligible =
        m > 0 && k > 0 && n > 0
        && lt_a.is_cuda() && lt_b.is_cuda() && out.is_cuda()
        && lt_a.scalar_type() == at::kBFloat16 && lt_b.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16
        && lt_a.is_contiguous() && lt_b.is_contiguous() && out.is_contiguous()
        && (beta == 0.0f || (c_in.defined() && c_in.is_cuda() && c_in.scalar_type() == at::kBFloat16 && c_in.is_contiguous()))
        && ((op_b == 0 && std::min(k, n) >= kMinTunableDim) || (op_b == 1 && std::min(m, n) >= kMinTunableDim));

    if (!eligible) {
        tg_run_torch_2d(lt_a, lt_b, op_a, op_b, beta, c_in, out);
        return;
    }

    int dev = lt_a.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    int64_t m_key = (dynamic_m && op_b == 0) ? tg_bucket_dim(m) : m;
    int64_t k_key = (dynamic_m && op_b == 1) ? tg_bucket_dim(k) : k;
    int beta_flag = (beta != 0.0f) ? 1 : 0;
    Gemm2DKey key{dev, m_key, k_key, n, op_a, op_b, beta_flag, dynamic_m ? 1 : 0};

    Plan2D plan;
    bool hit = false;
    {
        std::lock_guard<std::mutex> lock(g_tg_mutex);
        auto it = g_tg_plan2d_cache.find(key);
        if (it != g_tg_plan2d_cache.end()) {
            plan = it->second;
            hit = true;
        }
    }

    if (!hit) {
        plan = tg_tune_2d(dev, lt_a, lt_b, m, k, n, op_a, op_b, beta, c_in, out, stream);
        {
            std::lock_guard<std::mutex> lock(g_tg_mutex);
            g_tg_plan2d_cache[key] = plan;
        }
    }

    if (plan.mode == kGemmModeTorchDefault) {
        tg_run_torch_2d(lt_a, lt_b, op_a, op_b, beta, c_in, out);
        return;
    }

    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, lc_buf;
    tg_init_2d_descs(m, k, n, op_a, op_b, desc_buf, la_buf, lb_buf, lc_buf);

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    size_t ws_size = plan.workspace_size;
    bool valid_run = true;
    if (dynamic_m && (m != plan.tuned_m || k != plan.tuned_k)) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(handle, &desc_buf, &la_buf, &lb_buf, &lc_buf, &lc_buf, &plan.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= kMaxTuneWorkspaceBytes) {
            ws_size = chk.workspaceSize;
        } else {
            valid_run = false;
        }
    }

    if (valid_run) {
        void* ws_ptr = nullptr;
        if (ws_size > 0) {
            std::lock_guard<std::mutex> lock(g_tg_mutex);
            ws_ptr = tg_get_persistent_workspace(dev, stream, ws_size);
        }
        const void* c_ptr = (beta != 0.0f) ? c_in.data_ptr() : out.data_ptr();
        float alpha = 1.0f;
        auto st = cublasLtMatmul(handle, &desc_buf, &alpha, lt_a.data_ptr(), &la_buf, lt_b.data_ptr(), &lb_buf,
                                 &beta, c_ptr, &lc_buf, out.data_ptr(), &lc_buf,
                                 &plan.algo, ws_ptr, ws_size, stream);
        if (st == CUBLAS_STATUS_SUCCESS) return;
    }

    tg_run_torch_2d(lt_a, lt_b, op_a, op_b, beta, c_in, out);
}

// Grouped GEMM helpers
inline void tg_prepare_grouped_meta(
    int dev,
    const at::Tensor& offs,
    int E, int op_kind, int32_t K, int32_t N,
    const void* a_base, const void* b_base, void* d_base,
    cudaStream_t stream,
    const void**& a_ptrs, const void**& b_ptrs, void**& d_ptrs,
    int32_t*& ra, int32_t*& ca, int32_t*& lda,
    int32_t*& rb, int32_t*& cb, int32_t*& ldb,
    int32_t*& rd, int32_t*& cd, int32_t*& ldd
) {
    auto& ring = g_tg_grouped_scratch[dev];
    ring.ensure(dev, E);
    int s = ring.slot;
    ring.slot = (ring.slot + 1) & (GroupedScratchRing::kSlots - 1);
    int cap = ring.cap;

    int64_t* p = ring.ptrs[s].data_ptr<int64_t>();
    a_ptrs = reinterpret_cast<const void**>(p);
    b_ptrs = reinterpret_cast<const void**>(p + cap);
    d_ptrs = reinterpret_cast<void**>(p + 2 * cap);

    int32_t* d = ring.dims[s].data_ptr<int32_t>();
    ra = d;           ca = d + cap;     lda = d + 2 * cap;
    rb = d + 3 * cap; cb = d + 4 * cap; ldb = d + 5 * cap;
    rd = d + 6 * cap; cd = d + 7 * cap; ldd = d + 8 * cap;

    int threads = 64;
    int blocks = (E + threads - 1) / threads;
    tg_build_grouped_meta_kernel<<<blocks, threads, 0, stream>>>(
        offs.data_ptr<int32_t>(), E, op_kind, K, N,
        static_cast<const uint8_t*>(a_base),
        static_cast<const uint8_t*>(b_base),
        static_cast<uint8_t*>(d_base),
        a_ptrs, b_ptrs, d_ptrs,
        ra, ca, lda, rb, cb, ldb, rd, cd, ldd
    );
}

inline bool tg_init_grouped_descs(
    int E, int op_kind,
    int32_t* ra, int32_t* ca, int32_t* lda,
    int32_t* rb, int32_t* cb, int32_t* ldb,
    int32_t* rd, int32_t* cd, int32_t* ldd,
    cublasLtMatmulDescOpaque_t& desc_buf,
    cublasLtMatrixLayoutOpaque_t& la_buf,
    cublasLtMatrixLayoutOpaque_t& lb_buf,
    cublasLtMatrixLayoutOpaque_t& ld_buf
) {
#if defined(CUBLASLT_ALGO_CAP_POINTER_ARRAY_GROUPED_SUPPORT)
    cublasLtMatmulDescInit(&desc_buf, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t ta = (op_kind == 1) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = (op_kind == 2) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(&desc_buf, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(&desc_buf, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));

    if (cublasLtGroupedMatrixLayoutInit(&la_buf, CUDA_R_16BF, E, ra, ca, lda) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtGroupedMatrixLayoutInit(&lb_buf, CUDA_R_16BF, E, rb, cb, ldb) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtGroupedMatrixLayoutInit(&ld_buf, CUDA_R_16BF, E, rd, cd, ldd) != CUBLAS_STATUS_SUCCESS) return false;
    return true;
#else
    (void)E; (void)op_kind; (void)ra; (void)ca; (void)lda;
    (void)rb; (void)cb; (void)ldb; (void)rd; (void)cd; (void)ldd;
    (void)desc_buf; (void)la_buf; (void)lb_buf; (void)ld_buf;
    return false;
#endif
}

inline at::Tensor tg_run_torch_grouped(
    int op_kind,
    const at::Tensor& a_base,
    const at::Tensor& b_base,
    const at::Tensor& offs
) {
    if (op_kind == 0) {
        return at::_grouped_mm(b_base, a_base, offs, std::nullopt, std::nullopt);
    } else if (op_kind == 1) {
        return at::_grouped_mm(b_base, a_base.transpose(-2, -1), offs, std::nullopt, std::nullopt);
    } else {
        return at::_grouped_mm(b_base.transpose(-2, -1), a_base, offs, std::nullopt, std::nullopt);
    }
}

inline at::Tensor tg_run_loop2d_grouped(
    int op_kind,
    const at::Tensor& a_base,
    const at::Tensor& b_base,
    const at::Tensor& host_offs,
    int E, int64_t T, int64_t K, int64_t N
) {
    const int32_t* h_offs = host_offs.data_ptr<int32_t>();
    at::Tensor out =
        (op_kind == 0) ? at::empty({T, N}, b_base.options()) :
        (op_kind == 1) ? at::empty({T, K}, b_base.options()) :
                         at::zeros({E, K, N}, b_base.options());
    at::Tensor empty_c;
    int32_t prev = 0;
    for (int e = 0; e < E; ++e) {
        int32_t end = h_offs[e];
        int32_t cnt = end - prev;
        if (cnt <= 0) {
            prev = end;
            continue;
        }
        if (op_kind == 0) {
            at::Tensor out_e = out.narrow(0, prev, cnt);
            at::Tensor x_e = b_base.narrow(0, prev, cnt);
            at::Tensor w_e = a_base.select(0, e);
            tg_run_gemm_2d_into(w_e, x_e, empty_c, out_e, cnt, K, N, 0, 0, 0.0f, true);
        } else if (op_kind == 1) {
            at::Tensor out_e = out.narrow(0, prev, cnt);
            at::Tensor dy_e = b_base.narrow(0, prev, cnt);
            at::Tensor w_e = a_base.select(0, e);
            tg_run_gemm_2d_into(w_e, dy_e, empty_c, out_e, cnt, N, K, 1, 0, 0.0f, true);
        } else {
            at::Tensor out_e = out.select(0, e);
            at::Tensor dy_e = a_base.narrow(0, prev, cnt);
            at::Tensor x_e = b_base.narrow(0, prev, cnt);
            tg_run_gemm_2d_into(dy_e, x_e, empty_c, out_e, K, cnt, N, 0, 1, 0.0f, true);
        }
        prev = end;
    }
    return out;
}

GroupedPlan tg_tune_grouped(
    int dev,
    int op_kind,
    const at::Tensor& a_base,
    const at::Tensor& b_base,
    const at::Tensor& offs,
    const std::optional<at::Tensor>& host_offs_opt,
    int E, int64_t T, int64_t K, int64_t N,
    cudaStream_t stream
) {
    auto t0 = std::chrono::steady_clock::now();
    GroupedPlan plan;
    plan.mode = kGrpModeTorchDefault;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    const bool fast_cold = tg_cold_step1_opt_enabled();
    double ref_sum = 0.0, ref_norm = 0.0;
    int64_t ref_numel = 0;
    bool ref_ready = false;
    auto ensure_ref = [&]() {
        if (ref_ready) return;
        at::Tensor ref_out = tg_run_torch_grouped(op_kind, a_base, b_base, offs);
        tg_compute_stats(ref_out, ref_sum, ref_norm);
        ref_numel = ref_out.numel();
        ref_ready = true;
    };
    if (!fast_cold) {
        ensure_ref();
    }

    auto time_torch_grp = [&](int w, int it) -> float {
        for (int i = 0; i < w; ++i) { (void)tg_run_torch_grouped(op_kind, a_base, b_base, offs); }
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < it; ++i) { (void)tg_run_torch_grouped(op_kind, a_base, b_base, offs); }
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        return ms / it;
    };

    float rough_ms = time_torch_grp(1, 2);
    int ab_it = fast_cold ? ((rough_ms >= 1.0f) ? 2 : 3) : ((rough_ms >= 5.0f) ? 3 : (rough_ms >= 1.0f ? 5 : 8));
    float base_ms = fast_cold ? rough_ms : time_torch_grp(2, ab_it);
    plan.base_ms = base_ms;
    plan.best_ms = base_ms;

    // Candidate 1: SM90+ pointer-array cublasLtGroupedMatrixLayout (zero host-device sync).
#if defined(CUBLASLT_ALGO_CAP_POINTER_ARRAY_GROUPED_SUPPORT)
    {
        at::Tensor out =
            (op_kind == 0) ? at::empty({T, N}, b_base.options()) :
            (op_kind == 1) ? at::empty({T, K}, b_base.options()) :
                             at::zeros({E, K, N}, b_base.options());
        const void **a_ptrs = nullptr, **b_ptrs = nullptr;
        void** d_ptrs = nullptr;
        int32_t *ra = nullptr, *ca = nullptr, *lda = nullptr;
        int32_t *rb = nullptr, *cb = nullptr, *ldb = nullptr;
        int32_t *rd = nullptr, *cd = nullptr, *ldd = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_tg_mutex);
            tg_prepare_grouped_meta(dev, offs, E, op_kind, static_cast<int32_t>(K), static_cast<int32_t>(N),
                                    a_base.data_ptr(), b_base.data_ptr(), out.data_ptr(), stream,
                                    a_ptrs, b_ptrs, d_ptrs, ra, ca, lda, rb, cb, ldb, rd, cd, ldd);
        }
        cublasLtMatmulDescOpaque_t desc_buf;
        cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, ld_buf;
        if (tg_init_grouped_descs(E, op_kind, ra, ca, lda, rb, cb, ldb, rd, cd, ldd, desc_buf, la_buf, lb_buf, ld_buf)) {
            size_t max_ws = 0;
            at::Tensor ws_buf = tg_try_alloc_tune_ws(dev, max_ws);
            void* ws_ptr = (max_ws > 0) ? ws_buf.data_ptr() : nullptr;

            int64_t avg_m = std::max<int64_t>(1, T / std::max(1, E));
            cublasLtMatmulPreferenceOpaque_t pref_buf;
            cublasLtMatmulPreferenceInit(&pref_buf);
            cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
            uint32_t avg_red = (op_kind == 0) ? static_cast<uint32_t>(K) : (op_kind == 1) ? static_cast<uint32_t>(N) : static_cast<uint32_t>(avg_m);
            uint32_t avg_d_rows = (op_kind == 1) ? static_cast<uint32_t>(K) : static_cast<uint32_t>(N);
            uint32_t avg_d_cols = (op_kind == 2) ? static_cast<uint32_t>(K) : static_cast<uint32_t>(avg_m);
            cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM, &avg_red, sizeof(avg_red));
            cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS, &avg_d_rows, sizeof(avg_d_rows));
            cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS, &avg_d_cols, sizeof(avg_d_cols));

            cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
            int cc_major = tg_get_cc_major(dev);
            float cand_ms = 1e30f;
            auto [ok, best_cand] = tg_search_best_lt_algo(
                handle, cc_major, avg_m, K, N, 0.0f, true,
                &desc_buf, &la_buf, &lb_buf, &ld_buf, &pref_buf,
                a_ptrs, b_ptrs, d_ptrs, d_ptrs,
                ws_ptr, max_ws, stream, ev0, ev1, rough_ms, cand_ms
            );
            const float ab_gate = fast_cold ? kMinGainRatio : 1.02f;
            if (ok && cand_ms < base_ms * ab_gate) {
                float t_runs[3], l_runs[3];
                bool ab_ok = true;
                for (int r = 0; r < 3; ++r) {
                    const int round_w = (fast_cold && r > 0) ? 0 : 1;
                    if ((r & 1) == 0) {
                        t_runs[r] = time_torch_grp(round_w, ab_it);
                        l_runs[r] = tg_time_lt_ms(handle, &desc_buf, a_ptrs, &la_buf, b_ptrs, &lb_buf,
                                                  d_ptrs, &ld_buf, d_ptrs, &ld_buf, 0.0f,
                                                  best_cand.algo, ws_ptr, best_cand.ws, stream, ev0, ev1, round_w, ab_it);
                    } else {
                        l_runs[r] = tg_time_lt_ms(handle, &desc_buf, a_ptrs, &la_buf, b_ptrs, &lb_buf,
                                                  d_ptrs, &ld_buf, d_ptrs, &ld_buf, 0.0f,
                                                  best_cand.algo, ws_ptr, best_cand.ws, stream, ev0, ev1, round_w, ab_it);
                        t_runs[r] = time_torch_grp(round_w, ab_it);
                    }
                    if (l_runs[r] <= 0.0f) { ab_ok = false; break; }
                }
                if (ab_ok) {
                    float t_med = tg_median3(t_runs[0], t_runs[1], t_runs[2]);
                    float l_med = tg_median3(l_runs[0], l_runs[1], l_runs[2]);
                    if (l_med < t_med * kMinGainRatio) {
                        if (op_kind == 2) out.zero_();
                        float alpha = 1.0f, beta = 0.0f;
                        auto st = cublasLtMatmul(handle, &desc_buf, &alpha, a_ptrs, &la_buf, b_ptrs, &lb_buf,
                                                 &beta, d_ptrs, &ld_buf, d_ptrs, &ld_buf,
                                                 &best_cand.algo, ws_ptr, best_cand.ws, stream);
                        if (st == CUBLAS_STATUS_SUCCESS) {
                            double cs = 0.0, cn = 0.0;
                            tg_compute_stats(out, cs, cn);
                            ensure_ref();
                            if (tg_parity_ok(cs, cn, ref_sum, ref_norm, ref_numel)) {
                                plan.mode = kGrpModeCublasLtGrouped;
                                plan.algo = best_cand.algo;
                                plan.workspace_size = best_cand.ws;
                                plan.base_ms = t_med;
                                plan.best_ms = l_med;
                            }
                        }
                    }
                }
            }
        }
    }
#endif

    // Candidate 2: Zero-sync per-expert 2D cuBLASLt loop when host_offs is already available (EP8 DeepEP counts, E <= 32).
    if (host_offs_opt.has_value() && host_offs_opt->defined() && host_offs_opt->device().is_cpu() && E <= kMaxLoop2DExperts) {
        ensure_ref();
        at::Tensor l2_out = tg_run_loop2d_grouped(op_kind, a_base, b_base, *host_offs_opt, E, T, K, N);
        double cs = 0.0, cn = 0.0;
        tg_compute_stats(l2_out, cs, cn);
        l2_out = at::Tensor();
        if (tg_parity_ok(cs, cn, ref_sum, ref_norm, ref_numel)) {
            auto time_loop2d = [&](int w, int it) -> float {
                for (int i = 0; i < w; ++i) { (void)tg_run_loop2d_grouped(op_kind, a_base, b_base, *host_offs_opt, E, T, K, N); }
                cudaEventRecord(ev0, stream);
                for (int i = 0; i < it; ++i) { (void)tg_run_loop2d_grouped(op_kind, a_base, b_base, *host_offs_opt, E, T, K, N); }
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                return ms / it;
            };
            float t_runs[3], l_runs[3];
            for (int r = 0; r < 3; ++r) {
                const int round_w = (fast_cold && r > 0) ? 0 : 1;
                if ((r & 1) == 0) {
                    t_runs[r] = time_torch_grp(round_w, ab_it);
                    l_runs[r] = time_loop2d(round_w, ab_it);
                } else {
                    l_runs[r] = time_loop2d(round_w, ab_it);
                    t_runs[r] = time_torch_grp(round_w, ab_it);
                }
            }
            float t_med = tg_median3(t_runs[0], t_runs[1], t_runs[2]);
            float l_med = tg_median3(l_runs[0], l_runs[1], l_runs[2]);
            float cur_ratio = (plan.mode == kGrpModeTorchDefault) ? kMinGainRatio : (plan.best_ms / plan.base_ms);
            if ((l_med / t_med) < cur_ratio) {
                plan.mode = kGrpModeCublasLtLoop2D;
                plan.base_ms = t_med;
                plan.best_ms = l_med;
            }
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    plan.tune_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return plan;
}

// ============================================================================
// 4. PyBind11 Entry Points
// ============================================================================

at::Tensor py_gemm_2d(
    at::Tensor lt_a,
    at::Tensor lt_b,
    int64_t m, int64_t k, int64_t n,
    int op_a, int op_b, float beta,
    std::optional<at::Tensor> c_in_opt,
    bool in_place_c
) {
    at::Tensor c_in = (beta != 0.0f && c_in_opt.has_value() && c_in_opt->defined()) ? *c_in_opt : at::Tensor();
    at::Tensor out = (beta != 0.0f && in_place_c && c_in.defined())
        ? c_in
        : at::empty({m, n}, lt_a.options());
    tg_run_gemm_2d_into(lt_a, lt_b, c_in, out, m, k, n, op_a, op_b, beta, false);
    return out;
}

at::Tensor py_grouped_mm(
    int op_kind,
    at::Tensor a_base,
    at::Tensor b_base,
    at::Tensor offs,
    std::optional<at::Tensor> host_offs_opt,
    int64_t T, int64_t K, int64_t N
) {
    if (T <= 0 || offs.numel() <= 0
        || !a_base.is_cuda() || !b_base.is_cuda() || !offs.is_cuda()
        || a_base.scalar_type() != at::kBFloat16 || b_base.scalar_type() != at::kBFloat16
        || offs.scalar_type() != at::kInt
        || !a_base.is_contiguous() || !b_base.is_contiguous()) {
        return tg_run_torch_grouped(op_kind, a_base, b_base, offs);
    }

    int dev = a_base.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    int E = static_cast<int>(offs.numel());
    int64_t avg_m = std::max<int64_t>(1, T / std::max(1, E));
    int64_t avg_bucket = tg_bucket_dim(avg_m);
    int has_host = (host_offs_opt.has_value() && host_offs_opt->defined() && host_offs_opt->device().is_cpu() && E <= kMaxLoop2DExperts) ? 1 : 0;
    GroupedKey key{dev, op_kind, E, K, N, avg_bucket, has_host};

    GroupedPlan plan;
    bool hit = false;
    {
        std::lock_guard<std::mutex> lock(g_tg_mutex);
        auto it = g_tg_grouped_cache.find(key);
        if (it != g_tg_grouped_cache.end()) {
            plan = it->second;
            hit = true;
        }
    }

    if (!hit) {
        plan = tg_tune_grouped(dev, op_kind, a_base, b_base, offs, host_offs_opt, E, T, K, N, stream);
        {
            std::lock_guard<std::mutex> lock(g_tg_mutex);
            g_tg_grouped_cache[key] = plan;
        }
    }

    if (plan.mode == kGrpModeCublasLtLoop2D && has_host) {
        return tg_run_loop2d_grouped(op_kind, a_base, b_base, *host_offs_opt, E, T, K, N);
    }

    if (plan.mode == kGrpModeCublasLtGrouped) {
        at::Tensor out =
            (op_kind == 0) ? at::empty({T, N}, b_base.options()) :
            (op_kind == 1) ? at::empty({T, K}, b_base.options()) :
                             at::zeros({E, K, N}, b_base.options());
        const void **a_ptrs = nullptr, **b_ptrs = nullptr;
        void** d_ptrs = nullptr;
        int32_t *ra = nullptr, *ca = nullptr, *lda = nullptr;
        int32_t *rb = nullptr, *cb = nullptr, *ldb = nullptr;
        int32_t *rd = nullptr, *cd = nullptr, *ldd = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_tg_mutex);
            tg_prepare_grouped_meta(dev, offs, E, op_kind, static_cast<int32_t>(K), static_cast<int32_t>(N),
                                    a_base.data_ptr(), b_base.data_ptr(), out.data_ptr(), stream,
                                    a_ptrs, b_ptrs, d_ptrs, ra, ca, lda, rb, cb, ldb, rd, cd, ldd);
        }
        cublasLtMatmulDescOpaque_t desc_buf;
        cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, ld_buf;
        if (tg_init_grouped_descs(E, op_kind, ra, ca, lda, rb, cb, ldb, rd, cd, ldd, desc_buf, la_buf, lb_buf, ld_buf)) {
            size_t run_ws = (plan.workspace_size > 0)
                ? std::min(kMaxTuneWorkspaceBytes, std::max(plan.workspace_size, kMidTuneWorkspaceBytes))
                : static_cast<size_t>(0);
            void* ws_ptr = nullptr;
            if (run_ws > 0) {
                std::lock_guard<std::mutex> lock(g_tg_mutex);
                ws_ptr = tg_get_persistent_workspace(dev, stream, run_ws);
            }
            cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
            float alpha = 1.0f, beta = 0.0f;
            auto st = cublasLtMatmul(handle, &desc_buf, &alpha, a_ptrs, &la_buf, b_ptrs, &lb_buf,
                                     &beta, d_ptrs, &ld_buf, d_ptrs, &ld_buf,
                                     &plan.algo, ws_ptr, run_ws, stream);
            if (st == CUBLAS_STATUS_SUCCESS) return out;
        }
    }

    return tg_run_torch_grouped(op_kind, a_base, b_base, offs);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_route_hist_scan(
    at::Tensor experts,
    int n_local,
    int64_t n_valid
) {
    int dev = experts.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    const int64_t n_rows = experts.size(0);
    const int top_k = static_cast<int>(experts.size(1));
    const int n_blocks = static_cast<int>((n_rows + kRouteBlockRows - 1) / kRouteBlockRows);

    auto i32_opts = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, dev);
    at::Tensor offs = at::zeros({n_local}, i32_opts);
    at::Tensor ok = at::ones({1}, i32_opts);
    if (n_rows == 0) {
        if (n_valid != 0) ok.zero_();
        return {offs, at::empty({0, n_local}, i32_opts), ok};
    }

    at::Tensor hist = at::empty({n_blocks, n_local}, i32_opts);
    at::Tensor block_base = at::empty({n_blocks, n_local}, i32_opts);

    if (experts.scalar_type() == at::kLong) {
        route_hist_kernel<int64_t><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            experts.data_ptr<int64_t>(), hist.data_ptr<int32_t>(), n_rows, n_local, top_k
        );
    } else {
        route_hist_kernel<int32_t><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            experts.data_ptr<int32_t>(), hist.data_ptr<int32_t>(), n_rows, n_local, top_k
        );
    }

    int scan_threads = std::min(kMaxRouteExperts, std::max(32, n_local));
    route_scan_kernel<<<1, scan_threads, 0, stream>>>(
        hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), block_base.data_ptr<int32_t>(),
        ok.data_ptr<int32_t>(), n_blocks, n_local, static_cast<int32_t>(n_valid)
    );
    return {offs, block_base, ok};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> py_route_place_i32(
    at::Tensor experts,
    at::Tensor weights,
    at::Tensor block_base,
    int n_local,
    int64_t n_valid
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

    const int n_blocks = static_cast<int>((n_rows + kRouteBlockRows - 1) / kRouteBlockRows);
    const bool w_bf16 = (weights.scalar_type() == at::kBFloat16);
    const bool e_i64 = (experts.scalar_type() == at::kLong);

    if (e_i64 && !w_bf16) {
        route_place_i32_kernel<int64_t, float><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            experts.data_ptr<int64_t>(), weights.data_ptr<float>(), block_base.data_ptr<int32_t>(),
            dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int32_t>(),
            sorted_weights.data_ptr<float>(), inv_map.data_ptr<int32_t>(),
            n_rows, n_local, static_cast<int32_t>(n_valid), top_k
        );
    } else if (e_i64 && w_bf16) {
        route_place_i32_kernel<int64_t, c10::BFloat16><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            experts.data_ptr<int64_t>(), weights.data_ptr<c10::BFloat16>(), block_base.data_ptr<int32_t>(),
            dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int32_t>(),
            sorted_weights.data_ptr<c10::BFloat16>(), inv_map.data_ptr<int32_t>(),
            n_rows, n_local, static_cast<int32_t>(n_valid), top_k
        );
    } else if (!e_i64 && !w_bf16) {
        route_place_i32_kernel<int32_t, float><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            experts.data_ptr<int32_t>(), weights.data_ptr<float>(), block_base.data_ptr<int32_t>(),
            dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int32_t>(),
            sorted_weights.data_ptr<float>(), inv_map.data_ptr<int32_t>(),
            n_rows, n_local, static_cast<int32_t>(n_valid), top_k
        );
    } else {
        route_place_i32_kernel<int32_t, c10::BFloat16><<<n_blocks, kRouteBlockRows, 0, stream>>>(
            experts.data_ptr<int32_t>(), weights.data_ptr<c10::BFloat16>(), block_base.data_ptr<int32_t>(),
            dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int32_t>(),
            sorted_weights.data_ptr<c10::BFloat16>(), inv_map.data_ptr<int32_t>(),
            n_rows, n_local, static_cast<int32_t>(n_valid), top_k
        );
    }
    return {dest, sorted_token_idx, sorted_weights, inv_map};
}

at::Tensor py_route_unscatter_grad_w(
    at::Tensor grad_sorted,
    at::Tensor dest,
    int64_t n_valid
) {
    int dev = dest.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int64_t n_slots = dest.numel();
    at::Tensor out = at::empty({n_slots}, grad_sorted.options());
    if (n_slots == 0) return out;
    const int threads = 256;
    const int blocks = static_cast<int>((n_slots + threads - 1) / threads);
    if (grad_sorted.scalar_type() == at::kBFloat16) {
        route_unscatter_grad_w_kernel<c10::BFloat16><<<blocks, threads, 0, stream>>>(
            grad_sorted.data_ptr<c10::BFloat16>(), dest.data_ptr<int32_t>(),
            out.data_ptr<c10::BFloat16>(), n_slots, static_cast<int32_t>(n_valid)
        );
    } else {
        route_unscatter_grad_w_kernel<float><<<blocks, threads, 0, stream>>>(
            grad_sorted.data_ptr<float>(), dest.data_ptr<int32_t>(),
            out.data_ptr<float>(), n_slots, static_cast<int32_t>(n_valid)
        );
    }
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
    if ((hidden & 7) == 0 && (reinterpret_cast<uintptr_t>(src.data_ptr()) & 15u) == 0u) {
        gather_bf16_i32_vec8_kernel<<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(src.data_ptr()),
            idx.data_ptr<int32_t>(),
            reinterpret_cast<uint4*>(out.data_ptr()),
            n_out,
            hidden >> 3
        );
    } else {
        gather_bf16_i32_scalar_kernel<<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
            src.data_ptr<c10::BFloat16>(),
            idx.data_ptr<int32_t>(),
            out.data_ptr<c10::BFloat16>(),
            n_out,
            hidden
        );
    }
    return out;
}

at::Tensor py_gather_reduce_bf16_i32(
    at::Tensor src,
    at::Tensor inv_map,
    std::optional<at::Tensor> weights_opt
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

    if ((hidden & 7) == 0 && top_k <= kMaxRouteTopK && (reinterpret_cast<uintptr_t>(src.data_ptr()) & 15u) == 0u) {
        const int64_t vec_h = hidden >> 3;
        if (!has_w) {
            gather_reduce_bf16_i32_vec8_kernel<false, false><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(src.data_ptr()), nullptr, inv_map.data_ptr<int32_t>(),
                reinterpret_cast<uint4*>(out.data_ptr()), n_out, n_src, vec_h, top_k
            );
        } else if (w_bf16) {
            gather_reduce_bf16_i32_vec8_kernel<true, true><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(src.data_ptr()), w_ptr, inv_map.data_ptr<int32_t>(),
                reinterpret_cast<uint4*>(out.data_ptr()), n_out, n_src, vec_h, top_k
            );
        } else {
            gather_reduce_bf16_i32_vec8_kernel<true, false><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(src.data_ptr()), w_ptr, inv_map.data_ptr<int32_t>(),
                reinterpret_cast<uint4*>(out.data_ptr()), n_out, n_src, vec_h, top_k
            );
        }
    } else {
        if (!has_w) {
            gather_reduce_bf16_i32_scalar_kernel<false, false><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(src.data_ptr()), nullptr, inv_map.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), n_out, n_src, hidden, top_k
            );
        } else if (w_bf16) {
            gather_reduce_bf16_i32_scalar_kernel<true, true><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(src.data_ptr()), w_ptr, inv_map.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), n_out, n_src, hidden, top_k
            );
        } else {
            gather_reduce_bf16_i32_scalar_kernel<true, false><<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(src.data_ptr()), w_ptr, inv_map.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), n_out, n_src, hidden, top_k
            );
        }
    }
    return out;
}

at::Tensor py_relu2_fwd_bf16(at::Tensor h, bool write_r) {
    int dev = h.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    at::Tensor a = at::empty_like(h);
    const int64_t numel = h.numel();
    if (numel == 0) return a;
    const int64_t n_vec = numel >> 3;
    const int threads = 256;
    const int blocks = static_cast<int>((n_vec + threads - 1) / threads);
    if (write_r) {
        relu2_fwd_bf16_vec8_kernel<true><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<uint4*>(h.data_ptr()), reinterpret_cast<uint4*>(a.data_ptr()), n_vec
        );
    } else {
        relu2_fwd_bf16_vec8_kernel<false><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<uint4*>(h.data_ptr()), reinterpret_cast<uint4*>(a.data_ptr()), n_vec
        );
    }
    return a;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> py_relu2_adjoint_bwd_bf16(
    at::Tensor r,
    at::Tensor u,
    at::Tensor w,
    bool need_dh,
    bool need_wa,
    bool need_dw,
    bool apply_relu
) {
    int dev = r.get_device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    const int64_t n_rows = r.size(0);
    const int64_t width = r.size(1);
    at::Tensor wa = need_wa ? at::empty_like(r) : u;
    at::Tensor dw = need_dw ? at::empty({n_rows}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev)) : w;
    if (n_rows > 0 && width > 0) {
        const int64_t vec_w = width >> 3;
        if (apply_relu) {
            relu2_adjoint_bwd_bf16_vec8_kernel<true><<<static_cast<unsigned int>(n_rows), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(r.data_ptr()),
                reinterpret_cast<uint4*>(u.data_ptr()),
                w.data_ptr<float>(),
                reinterpret_cast<uint4*>(wa.data_ptr()),
                dw.data_ptr<float>(),
                n_rows, vec_w, int(need_dh), int(need_wa), int(need_dw)
            );
        } else {
            relu2_adjoint_bwd_bf16_vec8_kernel<false><<<static_cast<unsigned int>(n_rows), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(r.data_ptr()),
                reinterpret_cast<uint4*>(u.data_ptr()),
                w.data_ptr<float>(),
                reinterpret_cast<uint4*>(wa.data_ptr()),
                dw.data_ptr<float>(),
                n_rows, vec_w, int(need_dh), int(need_wa), int(need_dw)
            );
        }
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
        const int64_t n_vec = numel >> 3;
        const int threads = 256;
        const int blocks = static_cast<int>((n_vec + threads - 1) / threads);
        if (apply_relu) {
            relu2_mlp_bwd_bf16_vec8_kernel<true><<<blocks, threads, 0, stream>>>(
                reinterpret_cast<const uint4*>(r.data_ptr()),
                reinterpret_cast<uint4*>(da.data_ptr()),
                reinterpret_cast<uint4*>(a.data_ptr()),
                n_vec, int(need_a)
            );
        } else {
            relu2_mlp_bwd_bf16_vec8_kernel<false><<<blocks, threads, 0, stream>>>(
                reinterpret_cast<const uint4*>(r.data_ptr()),
                reinterpret_cast<uint4*>(da.data_ptr()),
                reinterpret_cast<uint4*>(a.data_ptr()),
                n_vec, int(need_a)
            );
        }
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
    pack_qkv_bf16_vec8_kernel<<<static_cast<unsigned int>(n_tok), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(dq.data_ptr()),
        reinterpret_cast<const uint4*>(dk.data_ptr()),
        reinterpret_cast<const uint4*>(dv.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        n_tok, nq >> 3, nk >> 3, nv >> 3
    );
    return out;
}

std::tuple<int, int, int, int, int, double> py_stats() {
    std::lock_guard<std::mutex> lock(g_tg_mutex);
    int total_2d = static_cast<int>(g_tg_plan2d_cache.size());
    int lt_2d = 0;
    double tune_ms = 0.0;
    for (const auto& kv : g_tg_plan2d_cache) {
        if (kv.second.mode != kGemmModeTorchDefault) ++lt_2d;
        tune_ms += kv.second.tune_wall_ms;
    }
    int total_grp = static_cast<int>(g_tg_grouped_cache.size());
    int lt_grp = 0;
    int loop2d_grp = 0;
    for (const auto& kv : g_tg_grouped_cache) {
        if (kv.second.mode == kGrpModeCublasLtGrouped) ++lt_grp;
        if (kv.second.mode == kGrpModeCublasLtLoop2D) ++loop2d_grp;
        tune_ms += kv.second.tune_wall_ms;
    }
    return {total_2d, lt_2d, total_grp, lt_grp, loop2d_grp, tune_ms};
}

std::vector<std::string> py_report() {
    std::lock_guard<std::mutex> lock(g_tg_mutex);
    std::vector<std::string> lines;
    for (const auto& kv : g_tg_plan2d_cache) {
        const auto& k = kv.first;
        const auto& p = kv.second;
        std::ostringstream oss;
        float sp = (p.best_ms > 0.0f) ? (p.base_ms / p.best_ms) : 1.0f;
        oss << "2D m=" << k.m_key << " k=" << k.k_key << " n=" << k.n
            << " op=" << (k.op_a ? "T" : "N") << (k.op_b ? "T" : "N")
            << " beta=" << k.beta_flag << " dyn=" << k.dynamic_m
            << " mode=" << p.mode << " base=" << p.base_ms << "ms best=" << p.best_ms
            << "ms ratio=" << sp << "x ws=" << (p.workspace_size / 1024) << "KB tune=" << p.tune_wall_ms << "ms";
        lines.push_back(oss.str());
    }
    for (const auto& kv : g_tg_grouped_cache) {
        const auto& k = kv.first;
        const auto& p = kv.second;
        std::ostringstream oss;
        float sp = (p.best_ms > 0.0f) ? (p.base_ms / p.best_ms) : 1.0f;
        oss << "GRP op=" << k.op_kind << " E=" << k.E << " K=" << k.K << " N=" << k.N
            << " avgM=" << k.avg_m_bucket << " host=" << k.has_host_offs
            << " mode=" << p.mode << " base=" << p.base_ms << "ms best=" << p.best_ms
            << "ms ratio=" << sp << "x ws=" << (p.workspace_size / 1024) << "KB tune=" << p.tune_wall_ms << "ms";
        lines.push_back(oss.str());
    }
    std::sort(lines.begin(), lines.end());
    return lines;
}

void py_reset_caches() {
    std::lock_guard<std::mutex> lock(g_tg_mutex);
    g_tg_plan2d_cache.clear();
    g_tg_grouped_cache.clear();
    g_tg_workspaces.clear();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm_2d", &py_gemm_2d, "Runtime-tuned cuBLASLt 2D BF16 GEMM");
    m.def("grouped_mm", &py_grouped_mm, "Runtime-tuned SM90+ grouped / 2D-loop BF16 GEMM");
    m.def("route_hist_scan", &py_route_hist_scan, "Int32 MoE routing histogram + scan");
    m.def("route_place_i32", &py_route_place_i32, "Int32 MoE routing warp-scan placement + inv_map");
    m.def("route_unscatter_grad_w", &py_route_unscatter_grad_w, "Int32 MoE routing grad_weights unscatter");
    m.def("gather_bf16_i32", &py_gather_bf16_i32, "Vectorized 128-bit int32 BF16 gather");
    m.def("gather_reduce_bf16_i32", &py_gather_reduce_bf16_i32, "Vectorized 128-bit int32 BF16 gather-reduce");
    m.def("relu2_fwd_bf16", &py_relu2_fwd_bf16, "Vectorized 128-bit BF16 ReLU^2 forward");
    m.def("relu2_adjoint_bwd_bf16", &py_relu2_adjoint_bwd_bf16, "Vectorized 128-bit BF16 ReLU^2 adjoint backward");
    m.def("relu2_mlp_bwd_bf16", &py_relu2_mlp_bwd_bf16, "Vectorized 128-bit BF16 ReLU^2 MLP backward");
    m.def("pack_qkv_bf16", &py_pack_qkv_bf16, "Vectorized 128-bit BF16 QKV grad packer");
    m.def("stats", &py_stats, "Autotuner cache stats");
    m.def("report", &py_report, "Autotuner per-shape report");
    m.def("reset_caches", &py_reset_caches, "Clear autotuner caches");
}
"""


def get_nemotron_tg_cuda_source() -> str:
    """Return the monolithic CUDA/cuBLASLt source string for offline multi-TU background compilation."""
    return NEMOTRON_TUNABLE_GEMM_CUDA_SRC


def _load_extension() -> Any:
    global _ext_module, _ext_load_attempted, _ext_build_dir
    if _ext_load_attempted:
        return _ext_module
    _ext_load_attempted = True
    if not torch.cuda.is_available():
        return None
    try:
        if nemotron_async_precompile_enabled():
            _ext_module = load_nemotron_tg_cuda_ops_parallel(NEMOTRON_TUNABLE_GEMM_CUDA_SRC)
            return _ext_module
        load_inline = importlib.import_module("torch.utils.cpp_extension").load_inline

        _ext_build_dir = tempfile.mkdtemp(prefix=f"halo_nemotron_tg_{os.getpid()}_")
        atexit.register(_cleanup_build_dir)
        _ext_module = load_inline(
            name=f"halo_nemotron_tunable_gemm_ext_{os.getpid()}",
            cpp_sources=[],
            cuda_sources=[NEMOTRON_TUNABLE_GEMM_CUDA_SRC],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            extra_include_paths=["/usr/local/cuda/include"],
            extra_ldflags=["-L/usr/local/cuda/lib64", "-lcublasLt", "-lcudart"],
            with_cuda=True,
            build_directory=_ext_build_dir,
            verbose=False,
        )
    except Exception as exc:
        logger.warning(
            f"{NEMOTRON_TUNABLE_GEMM_ENV}: failed to build cuBLASLt/CUDA extension ({exc}); using exact fallback."
        )
        _ext_module = None
    return _ext_module


def warm_nemotron_tunable_gemm() -> bool:
    """Compile the cuBLASLt/CUDA extension eagerly at model load before any collective."""
    if not nemotron_tunable_gemm_enabled() or not torch.cuda.is_available():
        return False
    return _load_extension() is not None


def get_nemotron_tunable_gemm_stats() -> dict[str, int | float]:
    """Snapshot of in-memory autotuner cache counts and cumulative tuning wall time (ms)."""
    if _ext_module is None:
        return {"total_2d": 0, "lt_2d": 0, "total_grp": 0, "lt_grp": 0, "loop2d_grp": 0, "tune_ms": 0.0}
    total_2d, lt_2d, total_grp, lt_grp, loop2d_grp, tune_ms = _ext_module.stats()
    return {
        "total_2d": total_2d,
        "lt_2d": lt_2d,
        "total_grp": total_grp,
        "lt_grp": lt_grp,
        "loop2d_grp": loop2d_grp,
        "tune_ms": float(tune_ms),
    }


def get_nemotron_tunable_gemm_report() -> list[str]:
    """Per-shape tuning summary lines (empty when extension is unloaded or unpopulated)."""
    return list(_ext_module.report()) if _ext_module is not None else []


def reset_nemotron_tunable_gemm_caches() -> None:
    """Clear in-memory 2D and grouped GEMM plans (for tests and isolated benchmark runs)."""
    if _ext_module is not None:
        _ext_module.reset_caches()


# ---------------------------------------------------------------------------
# 2D BF16 Autotuned Linear, Linear+Residual, and Fused QKV
# ---------------------------------------------------------------------------


def _tuned_mm_fwd(x_2d: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    ext = _load_extension() if _is_plain_bf16_cuda(x_2d) and _is_plain_bf16_cuda(w) else None
    if ext is not None and min(x_2d.shape[1], w.shape[0]) >= MIN_TUNABLE_GEMM_DIM and x_2d.shape[0] > 0:
        xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        wc = w if w.is_contiguous() else w.contiguous()
        return ext.gemm_2d(wc, xc, xc.shape[0], xc.shape[1], wc.shape[0], 1, 0, 0.0, None, False)
    return F.linear(x_2d, w)


def _tuned_addmm_fwd(
    x_2d: torch.Tensor,
    w: torch.Tensor,
    c_2d: torch.Tensor,
    *,
    in_place_c: bool = False,
) -> torch.Tensor:
    ext = (
        _load_extension()
        if _is_plain_bf16_cuda(x_2d) and _is_plain_bf16_cuda(w) and _is_plain_bf16_cuda(c_2d)
        else None
    )
    if ext is not None and min(x_2d.shape[1], w.shape[0]) >= MIN_TUNABLE_GEMM_DIM and x_2d.shape[0] > 0:
        xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        wc = w if w.is_contiguous() else w.contiguous()
        cc = c_2d if c_2d.is_contiguous() else c_2d.contiguous()
        return ext.gemm_2d(wc, xc, xc.shape[0], xc.shape[1], wc.shape[0], 1, 0, 1.0, cc, in_place_c and cc is c_2d)
    if in_place_c and c_2d.is_contiguous():
        return c_2d.addmm_(x_2d, w.t())
    return torch.addmm(c_2d, x_2d, w.t())


def tuned_dgrad_2d(dy_2d: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Compute ``dy_2d @ w`` through the runtime cuBLASLt 2D autotuner on bf16 CUDA."""
    ext = _load_extension() if _is_plain_bf16_cuda(dy_2d) and _is_plain_bf16_cuda(w) else None
    if ext is not None and min(dy_2d.shape[1], w.shape[1]) >= MIN_TUNABLE_GEMM_DIM and dy_2d.shape[0] > 0:
        dyc = dy_2d if dy_2d.is_contiguous() else dy_2d.contiguous()
        wc = w if w.is_contiguous() else w.contiguous()
        return ext.gemm_2d(wc, dyc, dyc.shape[0], dyc.shape[1], wc.shape[1], 0, 0, 0.0, None, False)
    return torch.mm(dy_2d, w)


def tuned_wgrad_2d(dy_2d: torch.Tensor, x_2d: torch.Tensor) -> torch.Tensor:
    """Compute ``dy_2d.T @ x_2d`` through the runtime cuBLASLt 2D autotuner on bf16 CUDA."""
    ext = _load_extension() if _is_plain_bf16_cuda(dy_2d) and _is_plain_bf16_cuda(x_2d) else None
    if ext is not None and min(dy_2d.shape[1], x_2d.shape[1]) >= MIN_TUNABLE_GEMM_DIM and dy_2d.shape[0] > 0:
        dyc = dy_2d if dy_2d.is_contiguous() else dy_2d.contiguous()
        xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        return ext.gemm_2d(xc, dyc, dyc.shape[1], dyc.shape[0], xc.shape[1], 0, 1, 0.0, None, False)
    return torch.mm(dy_2d.t(), x_2d)


class _TunedLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        w = weight.to(x_2d.dtype) if weight.dtype != x_2d.dtype else weight
        out = _tuned_mm_fwd(x_2d, w)
        ctx.orig_shape = orig_shape
        ctx.weight_dtype = weight.dtype
        ctx.save_for_backward(x_2d, weight)
        return out.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        needs_x, needs_w = ctx.needs_input_grad
        dy_2d = grad_out.reshape(-1, weight.shape[0])
        if dy_2d.dtype != x_2d.dtype:
            dy_2d = dy_2d.to(x_2d.dtype)
        w = weight.to(x_2d.dtype) if weight.dtype != x_2d.dtype else weight
        dx = tuned_dgrad_2d(dy_2d, w).view(ctx.orig_shape) if needs_x else None
        dw = tuned_wgrad_2d(dy_2d, x_2d) if needs_w else None
        if dw is not None and dw.dtype != ctx.weight_dtype:
            dw = dw.to(ctx.weight_dtype)
        return dx, dw


class _TunedLinearAddResidualFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        orig_shape = residual.shape
        x_2d = x.reshape(-1, x.shape[-1])
        w = weight.to(x_2d.dtype) if weight.dtype != x_2d.dtype else weight
        res_2d = residual.reshape(-1, orig_shape[-1])
        if res_2d.dtype != x_2d.dtype:
            res_2d = res_2d.to(x_2d.dtype)
        out = _tuned_addmm_fwd(x_2d, w, res_2d, in_place_c=False)
        ctx.x_shape = x.shape
        ctx.weight_dtype = weight.dtype
        ctx.res_dtype = residual.dtype
        ctx.save_for_backward(x_2d, weight)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        needs_x, needs_w, needs_res = ctx.needs_input_grad
        dy_2d = grad_out.reshape(-1, weight.shape[0])
        if dy_2d.dtype != x_2d.dtype:
            dy_2d = dy_2d.to(x_2d.dtype)
        w = weight.to(x_2d.dtype) if weight.dtype != x_2d.dtype else weight
        dx = tuned_dgrad_2d(dy_2d, w).view(ctx.x_shape) if needs_x else None
        dw = tuned_wgrad_2d(dy_2d, x_2d) if needs_w else None
        if dw is not None and dw.dtype != ctx.weight_dtype:
            dw = dw.to(ctx.weight_dtype)
        dres = (grad_out.to(ctx.res_dtype) if grad_out.dtype != ctx.res_dtype else grad_out) if needs_res else None
        return dx, dw, dres


def _try_recover_packed_dqkv(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    n_tok: int,
    nq: int,
    nk: int,
    nv: int,
) -> torch.Tensor | None:
    """Zero-copy recovery of ``dqkv [T, nq+nk+nv]`` when ``(dq, dk, dv)`` are contiguous packed slices of one buffer."""
    qkv_dim = nq + nk + nv
    elem = dq.element_size()
    if (
        dq.ndim == 4
        and dk.ndim == 4
        and dv.ndim == 4
        and dq.stride(-1) == 1
        and dk.stride(-1) == 1
        and dv.stride(-1) == 1
        and dq.stride(-2) == dq.shape[-1]
        and dk.stride(-2) == dk.shape[-1]
        and dv.stride(-2) == dv.shape[-1]
        and dq.stride(1) == qkv_dim
        and dk.stride(1) == qkv_dim
        and dv.stride(1) == qkv_dim
        and dq.stride(0) == dq.shape[1] * qkv_dim
        and dk.stride(0) == dk.shape[1] * qkv_dim
        and dv.stride(0) == dv.shape[1] * qkv_dim
        and dk.data_ptr() == dq.data_ptr() + nq * elem
        and dv.data_ptr() == dk.data_ptr() + nk * elem
    ):
        base = torch.empty(0, device=dq.device, dtype=dq.dtype)
        base.set_(dq.untyped_storage(), dq.storage_offset(), (n_tok, qkv_dim), (qkv_dim, 1))
        return base
    return None


def _pack_dqkv(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    n_tok: int,
    nq: int,
    nk: int,
    nv: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    recovered = _try_recover_packed_dqkv(dq, dk, dv, n_tok, nq, nk, nv)
    if recovered is not None and recovered.dtype == dtype:
        return recovered
    dq_2d = dq.reshape(n_tok, nq)
    dk_2d = dk.reshape(n_tok, nk)
    dv_2d = dv.reshape(n_tok, nv)
    if dq_2d.dtype != dtype:
        dq_2d = dq_2d.to(dtype)
    if dk_2d.dtype != dtype:
        dk_2d = dk_2d.to(dtype)
    if dv_2d.dtype != dtype:
        dv_2d = dv_2d.to(dtype)
    ext = (
        _load_extension()
        if _is_plain_bf16_cuda(dq_2d) and _is_plain_bf16_cuda(dk_2d) and _is_plain_bf16_cuda(dv_2d)
        else None
    )
    if ext is not None and (nq & 7) == 0 and (nk & 7) == 0 and (nv & 7) == 0:
        return ext.pack_qkv_bf16(dq_2d.contiguous(), dk_2d.contiguous(), dv_2d.contiguous())
    return torch.cat((dq_2d, dk_2d, dv_2d), dim=-1)


class _FusedQKVLinearFn(torch.autograd.Function):
    """Fused ``[q, k, v] = x @ cat(wq, wk, wv).T`` without mutating FSDP2 parameters or saving ``w_qkv``."""

    @staticmethod
    def forward(
        ctx,
        x_norm: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bs, slen, hidden = x_norm.shape
        x_2d = x_norm.reshape(bs * slen, hidden)
        dtype = x_2d.dtype
        wqc = wq.to(dtype) if wq.dtype != dtype else wq
        wkc = wk.to(dtype) if wk.dtype != dtype else wk
        wvc = wv.to(dtype) if wv.dtype != dtype else wv

        w_qkv = torch.cat((wqc, wkc, wvc), dim=0)
        qkv_2d = _tuned_mm_fwd(x_2d, w_qkv)
        del w_qkv

        nq = num_heads * head_dim
        nk = num_kv_heads * head_dim
        qkv_3d = qkv_2d.view(bs, slen, nq + 2 * nk)
        q = qkv_3d[..., :nq].view(bs, slen, num_heads, head_dim)
        k = qkv_3d[..., nq : nq + nk].view(bs, slen, num_kv_heads, head_dim)
        v = qkv_3d[..., nq + nk :].view(bs, slen, num_kv_heads, head_dim)

        ctx.orig_shape = (bs, slen, hidden)
        ctx.dims = (nq, nk, nk)
        ctx.w_dtypes = (wq.dtype, wk.dtype, wv.dtype)
        ctx.save_for_backward(x_2d, wq, wk, wv)
        return q, k, v

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        x_2d, wq, wk, wv = ctx.saved_tensors
        bs, slen, hidden = ctx.orig_shape
        n_tok = bs * slen
        nq, nk, nv = ctx.dims
        dtype = x_2d.dtype
        needs_x, needs_q, needs_k, needs_v = ctx.needs_input_grad[:4]

        dqkv = _pack_dqkv(dq, dk, dv, n_tok, nq, nk, nv, dtype)
        dx = None
        if needs_x:
            wqc = wq.to(dtype) if wq.dtype != dtype else wq
            wkc = wk.to(dtype) if wk.dtype != dtype else wk
            wvc = wv.to(dtype) if wv.dtype != dtype else wv
            w_qkv = torch.cat((wqc, wkc, wvc), dim=0)
            dx = tuned_dgrad_2d(dqkv, w_qkv).view(bs, slen, hidden)
            del w_qkv

        dwq = dwk = dwv = None
        if needs_q or needs_k or needs_v:
            dw_qkv = tuned_wgrad_2d(dqkv, x_2d)
            if needs_q:
                dwq = dw_qkv[:nq].contiguous()
                if dwq.dtype != ctx.w_dtypes[0]:
                    dwq = dwq.to(ctx.w_dtypes[0])
            if needs_k:
                dwk = dw_qkv[nq : nq + nk].contiguous()
                if dwk.dtype != ctx.w_dtypes[1]:
                    dwk = dwk.to(ctx.w_dtypes[1])
            if needs_v:
                dwv = dw_qkv[nq + nk :].contiguous()
                if dwv.dtype != ctx.w_dtypes[2]:
                    dwv = dwv.to(ctx.w_dtypes[2])
        return dx, dwq, dwk, dwv, None, None, None


def tuned_linear_2d(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Autograd biasless linear routed through the cuBLASLt 2D BF16 autotuner."""
    return _TunedLinearFn.apply(x, weight)


def tuned_linear_add_residual(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """Autograd ``residual + x @ weight.T`` routed through cuBLASLt ``beta=1`` (separate ``C != D``)."""
    return _TunedLinearAddResidualFn.apply(x, weight, residual)


def tuned_addmm_bf16(
    x_2d: torch.Tensor, weight: torch.Tensor, c_2d: torch.Tensor, *, in_place_c: bool = False
) -> torch.Tensor:
    """Low-level ``c_2d + x_2d @ weight.T`` (for custom autograd nodes like shared MLP)."""
    return _tuned_addmm_fwd(x_2d, weight, c_2d, in_place_c=in_place_c)


def tuned_mm_bf16(x_2d: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Low-level ``x_2d @ weight.T`` (for custom autograd nodes like shared MLP)."""
    return _tuned_mm_fwd(x_2d, weight)


def fused_qkv_linear(
    x_norm: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV projection returning zero-copy BSHD views ``(q, k, v)`` without mutating FSDP2 weights."""
    return _FusedQKVLinearFn.apply(x_norm, wq, wk, wv, num_heads, num_kv_heads, head_dim)


# ---------------------------------------------------------------------------
# Grouped BF16 Autotuner Dispatchers
# ---------------------------------------------------------------------------


def build_host_offs_from_counts(counts: tuple[int, ...] | None) -> torch.Tensor | None:
    """Zero-sync int32 CPU cumulative offsets from EP host ``counts`` (None when ``counts`` is absent)."""
    if counts is None or not counts:
        return None
    running = 0
    ends: list[int] = []
    for c in counts:
        running += int(c)
        ends.append(running)
    return torch.tensor(ends, dtype=torch.int32)


def nemotron_grouped_mm_fwd(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
    host_offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Runtime-tuned ``F.grouped_mm(mat_a, mat_b, offs=offs)`` for 2D ``[T, K]`` x 3D ``[E, K, N]``."""
    ext = _load_extension() if _is_plain_bf16_cuda(mat_a) and _is_plain_bf16_cuda(mat_b) else None
    if ext is not None and mat_a.ndim == 2 and mat_b.ndim == 3 and offs.dtype == torch.int32:
        a_c = mat_a if mat_a.is_contiguous() else mat_a.contiguous()
        b_c = mat_b if mat_b.is_contiguous() else mat_b.contiguous()
        o_c = offs if offs.is_contiguous() else offs.contiguous()
        return ext.grouped_mm(0, b_c, a_c, o_c, host_offs, a_c.shape[0], a_c.shape[1], b_c.shape[2])
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def nemotron_grouped_mm_dgrad(
    grad_out: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
    host_offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Runtime-tuned ``F.grouped_mm(grad_out, mat_b.transpose(-2, -1), offs=offs)``."""
    ext = _load_extension() if _is_plain_bf16_cuda(grad_out) and _is_plain_bf16_cuda(mat_b) else None
    if ext is not None and grad_out.ndim == 2 and mat_b.ndim == 3 and offs.dtype == torch.int32:
        g_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        b_c = mat_b if mat_b.is_contiguous() else mat_b.contiguous()
        o_c = offs if offs.is_contiguous() else offs.contiguous()
        return ext.grouped_mm(1, b_c, g_c, o_c, host_offs, g_c.shape[0], b_c.shape[1], b_c.shape[2])
    return F.grouped_mm(grad_out, mat_b.transpose(-2, -1), offs=offs)


def nemotron_grouped_mm_wgrad(
    mat_a: torch.Tensor,
    grad_out: torch.Tensor,
    offs: torch.Tensor,
    host_offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Runtime-tuned ``F.grouped_mm(mat_a.transpose(-2, -1), grad_out, offs=offs)``."""
    ext = _load_extension() if _is_plain_bf16_cuda(mat_a) and _is_plain_bf16_cuda(grad_out) else None
    if ext is not None and mat_a.ndim == 2 and grad_out.ndim == 2 and offs.dtype == torch.int32:
        a_c = mat_a if mat_a.is_contiguous() else mat_a.contiguous()
        g_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        o_c = offs if offs.is_contiguous() else offs.contiguous()
        return ext.grouped_mm(2, g_c, a_c, o_c, host_offs, a_c.shape[0], a_c.shape[1], g_c.shape[1])
    return F.grouped_mm(mat_a.transpose(-2, -1), grad_out, offs=offs)


# ---------------------------------------------------------------------------
# Int32 MoE Route Sort, Vectorized Gather / Gather-Reduce, and ReLU^2
# ---------------------------------------------------------------------------


class _NemotronInt32CountingSort(torch.autograd.Function):
    """Warp-scan int32 counting sort (drops unused ``sorted_expert_ids``, zero ``F.pad`` in backward)."""

    @staticmethod
    def forward(
        ctx,
        weights: torch.Tensor,
        experts: torch.Tensor,
        num_local_experts: int,
        counts: tuple[int, ...] | None,
    ):
        ext = _load_extension()
        n_rows, top_k = experts.shape
        n_valid = n_rows * top_k if counts is None else sum(counts)
        experts_c = experts.contiguous()
        if experts_c.dtype not in (torch.int64, torch.int32):
            experts_c = experts_c.to(torch.int32)
        weights_c = weights.contiguous()
        if weights_c.dtype not in (torch.float32, torch.bfloat16):
            weights_c = weights_c.float()

        offs, block_base, ok = ext.route_hist_scan(experts_c, num_local_experts, n_valid)
        torch._assert_async(ok, NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE)
        dest, sorted_token_idx, sorted_weights, inv_map = ext.route_place_i32(
            experts_c, weights_c, block_base, num_local_experts, n_valid
        )
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.weights_dtype = weights.dtype
        ctx.n_valid = n_valid
        ctx.mark_non_differentiable(sorted_token_idx, offs, inv_map)
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights.to(weights.dtype), offs, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _offs_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None, None
        (dest,) = ctx.saved_tensors
        ext = _load_extension()
        g = sorted_weights_grad.contiguous()
        if g.dtype not in (torch.float32, torch.bfloat16):
            g = g.float()
        grad = ext.route_unscatter_grad_w(g, dest, ctx.n_valid).view(ctx.weights_shape)
        if grad.dtype != ctx.weights_dtype:
            grad = grad.to(ctx.weights_dtype)
        return grad, None, None, None


def nemotron_sort_routing_i32(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Int32 expert counting sort returning ``(sorted_token_idx, sorted_weights, offs, inv_map)``."""
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    n_rows, top_k = experts.shape
    ext = _load_extension() if experts.is_cuda else None
    if (
        ext is not None
        and 0 < num_local_experts <= _MAX_CUDA_ROUTE_EXPERTS
        and 0 < top_k <= _MAX_CUDA_ROUTE_TOPK
        and n_rows * top_k < (1 << 31)
    ):
        return _NemotronInt32CountingSort.apply(weights, experts, num_local_experts, counts)
    sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
        experts, weights, num_local_experts, counts
    )
    return sorted_token_idx.to(torch.int32), sorted_weights, offs, inv_map.to(torch.int32)


def gather_bf16_i32(src: torch.Tensor, sorted_token_idx: torch.Tensor) -> torch.Tensor:
    """Vectorized 128-bit CUDA gather using int32 token indices, with exact PyTorch fallback."""
    ext = _load_extension() if _is_plain_bf16_cuda(src) and sorted_token_idx.is_cuda else None
    if ext is not None and sorted_token_idx.dtype == torch.int32:
        src_c = src if src.is_contiguous() else src.contiguous()
        idx_c = sorted_token_idx if sorted_token_idx.is_contiguous() else sorted_token_idx.contiguous()
        return ext.gather_bf16_i32(src_c, idx_c)
    return src.index_select(0, sorted_token_idx.to(torch.long))


def gather_reduce_bf16_i32(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized 128-bit CUDA gather-reduce using int32 ``inv_map``, bit-identical FP32 accumulation."""
    ext = _load_extension() if _is_plain_bf16_cuda(src) and inv_map.is_cuda else None
    if ext is not None and inv_map.dtype == torch.int32:
        src_c = src if src.is_contiguous() else src.contiguous()
        inv_c = inv_map if inv_map.is_contiguous() else inv_map.contiguous()
        w_c = None
        if weights is not None:
            w_c = weights if weights.is_contiguous() else weights.contiguous()
            if w_c.dtype not in (torch.float32, torch.bfloat16):
                w_c = w_c.float()
        return ext.gather_reduce_bf16_i32(src_c, inv_c, w_c)
    return gather_reduce_rows(src, inv_map.to(torch.long), weights)


def cuda_relu2_fwd_bf16(h: torch.Tensor, *, readonly_h: bool = True) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Vectorized 128-bit CUDA ReLU^2 forward; returns ``None`` when ineligible for the fast kernel."""
    ext = _load_extension() if _is_plain_bf16_cuda(h) else None
    if ext is None or (h.numel() & 7) != 0:
        return None
    hc = h if h.is_contiguous() else h.contiguous()
    if (hc.data_ptr() & 15) != 0:
        return None
    a = ext.relu2_fwd_bf16(hc, not readonly_h)
    return hc, a


def cuda_relu2_adjoint_bwd_bf16(
    r: torch.Tensor,
    u: torch.Tensor,
    weights: torch.Tensor,
    *,
    need_dh: bool,
    need_wa: bool,
    need_dw: bool,
    apply_relu: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
    """Vectorized 128-bit CUDA linear-adjoint ReLU^2 backward; returns ``None`` when ineligible."""
    ext = _load_extension() if _is_plain_bf16_cuda(r) and _is_plain_bf16_cuda(u) else None
    if ext is None or r.ndim != 2 or (r.shape[1] & 7) != 0:
        return None
    rc = r if r.is_contiguous() else r.contiguous()
    uc = u if u.is_contiguous() else u.contiguous()
    if (rc.data_ptr() & 15) != 0 or (uc.data_ptr() & 15) != 0:
        return None
    wc = weights.float().contiguous()
    dh_out, wa_out, dw_out = ext.relu2_adjoint_bwd_bf16(rc, uc, wc, need_dh, need_wa, need_dw, apply_relu)
    return (
        dh_out if need_dh else None,
        wa_out if need_wa else None,
        dw_out if need_dw else None,
    )


def cuda_relu2_mlp_bwd_bf16(
    r: torch.Tensor,
    da: torch.Tensor,
    *,
    need_a: bool,
    apply_relu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Vectorized 128-bit CUDA ReLU^2 MLP backward (shared expert); returns ``None`` when ineligible."""
    ext = _load_extension() if _is_plain_bf16_cuda(r) and _is_plain_bf16_cuda(da) else None
    if ext is None or (r.numel() & 7) != 0:
        return None
    rc = r if r.is_contiguous() else r.contiguous()
    dac = da if da.is_contiguous() else da.contiguous()
    if (rc.data_ptr() & 15) != 0 or (dac.data_ptr() & 15) != 0:
        return None
    a_out = ext.relu2_mlp_bwd_bf16(rc, dac, need_a, apply_relu)
    return dac, (a_out if need_a else None)
