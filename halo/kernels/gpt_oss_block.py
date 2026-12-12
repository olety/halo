"""Fused C++/CUDA block kernels and single-node autograd ops for GptOss host-dispatch collapse.
Covers Gemma-mode RMSNorm + residual fusion, zero-transpose BSHD RoPE, direct FA2/FA3 dispatch,
batched local MoE compute (grouped_mm and interleaved layouts), and fused multi-layer router aux loss."""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import os
import tempfile
from typing import Any

import torch

from halo.env import data_path, env_flag, gptoss_async_precompile_enabled, gptoss_fixed_step_fast_enabled
from halo.kernels.gpt_oss_aux_loss import AUX_LOSS_V2_CUDA_SRC
from halo.kernels.gpt_oss_cuda_build import load_gptoss_cuda_ops_parallel
from halo.kernels.gpt_oss_step_kernels import STEP_FAST_CUDA_SRC
from halo.kernels.gpt_oss_tunable_gemm import (
    TUNABLE_GEMM_CUDA_SRC,
    gptoss_tunable_gemm_enabled,
)

GPTOSS_MOE_BW_ENV = "HALO_GPTOSS_MOE_BW"
GPTOSS_FAST_PATH_MEM_ENV = "HALO_GPTOSS_FAST_PATH_MEM"
GPTOSS_FP8_SAVED_ACTS_ENV = "HALO_GPTOSS_FP8_SAVED_ACTS"


def gptoss_moe_bw_enabled() -> bool:
    """Whether I-188 fused/vectorized H200-bandwidth GptOss kernels are active (default off)."""
    return env_flag(GPTOSS_MOE_BW_ENV, False)


def gptoss_fast_path_mem_enabled() -> bool:
    """Whether lossless BF16 activation trimming, I-126 MoE linear adjoint, and compact sort metadata are active."""
    return env_flag(GPTOSS_FAST_PATH_MEM_ENV, False)


def gptoss_fp8_saved_acts_enabled() -> bool:
    """Whether zero-extra-launch 1x128 FP8 E4M3 saved gate/up/sorted_tokens compression is active (default off)."""
    return env_flag(GPTOSS_FP8_SAVED_ACTS_ENV, False)


_CUDA_HEADER = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/ops/_grouped_mm.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/macros/Macros.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cassert>
#include <climits>
#include <cmath>
#include <type_traits>
#include <vector>
"""

_CUDA_COMMON = r"""
namespace {

constexpr int MAX_LAYERS_BATCH = 64;

struct ConstPtrTable {
    const void* ptrs[MAX_LAYERS_BATCH];
};

struct MutPtrTable {
    void* ptrs[MAX_LAYERS_BATCH];
};

__device__ __forceinline__ float bf16_to_f(const __nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f_to_bf16(const float v) {
    return __float2bfloat16_rn(v);
}

template <typename WType>
__device__ __forceinline__ float load_weight(const WType* w, int64_t idx);

template <>
__device__ __forceinline__ float load_weight<float>(const float* w, int64_t idx) {
    return w[idx];
}

template <>
__device__ __forceinline__ float load_weight<__nv_bfloat16>(const __nv_bfloat16* w, int64_t idx) {
    return __bfloat162float(w[idx]);
}

template <typename WType>
__device__ __forceinline__ void store_weight(WType* w, int64_t idx, float val);

template <>
__device__ __forceinline__ void store_weight<float>(float* w, int64_t idx, float val) {
    w[idx] = val;
}

template <>
__device__ __forceinline__ void store_weight<__nv_bfloat16>(__nv_bfloat16* w, int64_t idx, float val) {
    w[idx] = __float2bfloat16_rn(val);
}
"""

_CUDA_BODY = r"""
// Eight bf16 in one 16-byte access (row widths divisible by 8 at 16-byte aligned pointers).
struct alignas(16) Bf16x8 {
    __nv_bfloat16 v[8];
};

__device__ __forceinline__ bool aligned4(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0;
}

__device__ __forceinline__ bool aligned8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0;
}

__device__ __forceinline__ bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

inline bool host_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

constexpr float FP8_E4M3_MAX = 448.0f;
constexpr float FP8_SCALE_EPS = 1e-12f;

__device__ __forceinline__ __nv_fp8_storage_t f_to_fp8_e4m3(const float v) {
    return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float fp8_e4m3_to_f(const __nv_fp8_storage_t v) {
    return __half2float(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3));
}

__device__ __forceinline__ uint32_t f4_to_fp8x4_e4m3(float v0, float v1, float v2, float v3) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void fp8x4_e4m3_to_f4(uint32_t packed, float out[4]) {
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu), __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
}

__device__ __forceinline__ float load_weight_dyn(const void* w, bool is_fp32, int64_t idx) {
    return is_fp32
        ? reinterpret_cast<const float*>(w)[idx]
        : bf16_to_f(reinterpret_cast<const __nv_bfloat16*>(w)[idx]);
}

__device__ __forceinline__ void store_weight_dyn(void* w, bool is_fp32, int64_t idx, float val) {
    if (is_fp32) {
        reinterpret_cast<float*>(w)[idx] = val;
    } else {
        reinterpret_cast<__nv_bfloat16*>(w)[idx] = f_to_bf16(val);
    }
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

inline int choose_fp8_threads(int64_t width) {
    const int64_t n_blk = (width + 127) >> 7;
    const int64_t n_warps = std::min<int64_t>(16, std::max<int64_t>(1, n_blk));
    return static_cast<int>(n_warps * 32);
}

inline int choose_glu_striped_threads(int64_t M) {
    const int64_t n_blk = (M + 127) >> 7;
    const int64_t n_warps = (n_blk <= 16)
        ? std::max<int64_t>(1, n_blk)
        : std::min<int64_t>(16, (n_blk + 1) >> 1);
    return static_cast<int>(n_warps * 32);
}

__device__ __forceinline__ Bf16x8 load_bf16x8(const __nv_bfloat16* p) {
    Bf16x8 r;
    *reinterpret_cast<uint4*>(&r) = __ldg(reinterpret_cast<const uint4*>(p));
    return r;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* p, const Bf16x8& r) {
    *reinterpret_cast<uint4*>(p) = *reinterpret_cast<const uint4*>(&r);
}

template <typename WType>
__device__ __forceinline__ void load_weight8(const WType* w, int64_t j0, float out[8]);

template <>
__device__ __forceinline__ void load_weight8<__nv_bfloat16>(const __nv_bfloat16* w, int64_t j0, float out[8]) {
    if (aligned16(w + j0)) {
        const Bf16x8 v = load_bf16x8(w + j0);
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = bf16_to_f(v.v[k]);
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = bf16_to_f(w[j0 + k]);
    }
}

template <>
__device__ __forceinline__ void load_weight8<float>(const float* w, int64_t j0, float out[8]) {
    if (aligned16(w + j0)) {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(w + j0));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(w + j0 + 4));
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = w[j0 + k];
    }
}

__device__ __forceinline__ void load_weight8_dyn(const void* w, bool is_fp32, int64_t j0, float out[8]) {
    if (is_fp32) {
        load_weight8<float>(reinterpret_cast<const float*>(w), j0, out);
    } else {
        load_weight8<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(w), j0, out);
    }
}

__device__ __forceinline__ void store_f32x8(float* p, const float v[8]) {
    if (aligned16(p)) {
        *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) p[k] = v[k];
    }
}

static bool g_moe_bw_enabled = false;

void set_moe_bw_enabled(bool enabled) {
    g_moe_bw_enabled = enabled;
}

bool get_moe_bw_enabled() {
    return g_moe_bw_enabled;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

// ============================================================================
// 1. Gemma-mode RMSNorm (and fused Residual-Add + RMSNorm)
// ============================================================================

template <typename WType, bool FUSED_ADD>
__global__ void rmsnorm_gemma_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const WType* __restrict__ w,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ normed_out,
    float* __restrict__ rstd_out,
    int64_t T,
    int64_t H,
    float eps
) {
    __shared__ float s_reduce[32];
    const int64_t row = blockIdx.x;
    if (row >= T) return;

    const __nv_bfloat16* x_row = x + row * H;
    const __nv_bfloat16* d_row = FUSED_ADD ? (delta + row * H) : nullptr;
    __nv_bfloat16* r_row = FUSED_ADD ? (res_out + row * H) : nullptr;
    __nv_bfloat16* y_row = normed_out + row * H;

    float sum_sq = 0.0f;
    if ((H & 7) == 0) {
        const int64_t H8 = H >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(x_row);
        const uint4* d8 = FUSED_ADD ? reinterpret_cast<const uint4*>(d_row) : nullptr;
        uint4* r8 = FUSED_ADD ? reinterpret_cast<uint4*>(r_row) : nullptr;
        for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
            uint4 xv = x8[i];
            __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xv);
            if constexpr (FUSED_ADD) {
                uint4 dv = d8[i];
                __nv_bfloat16* db = reinterpret_cast<__nv_bfloat16*>(&dv);
                uint4 rv;
                __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&rv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    __nv_bfloat16 s = f_to_bf16(bf16_to_f(xb[k]) + bf16_to_f(db[k]));
                    rb[k] = s;
                    float sf = bf16_to_f(s);
                    sum_sq += sf * sf;
                }
                r8[i] = rv;
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float xf = bf16_to_f(xb[k]);
                    sum_sq += xf * xf;
                }
            }
        }
    } else {
        for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
            float xf;
            if constexpr (FUSED_ADD) {
                __nv_bfloat16 s = f_to_bf16(bf16_to_f(x_row[j]) + bf16_to_f(d_row[j]));
                r_row[j] = s;
                xf = bf16_to_f(s);
            } else {
                xf = bf16_to_f(x_row[j]);
            }
            sum_sq += xf * xf;
        }
    }

    float total_sq = block_reduce_sum(sum_sq, s_reduce);
    float rstd = rsqrtf(total_sq / static_cast<float>(H) + eps);
    if (threadIdx.x == 0) {
        rstd_out[row] = rstd;
    }

    const __nv_bfloat16* src_row = FUSED_ADD ? r_row : x_row;
    if ((H & 7) == 0) {
        const int64_t H8 = H >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(src_row);
        uint4* y8 = reinterpret_cast<uint4*>(y_row);
        for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
            uint4 sv = s8[i];
            __nv_bfloat16* sb = reinterpret_cast<__nv_bfloat16*>(&sv);
            uint4 yv;
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yv);
            int64_t base = i << 3;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float wf = load_weight(w, base + k);
                yb[k] = f_to_bf16(bf16_to_f(sb[k]) * rstd * wf);
            }
            y8[i] = yv;
        }
    } else {
        for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
            float wf = load_weight(w, j);
            y_row[j] = f_to_bf16(bf16_to_f(src_row[j]) * rstd * wf);
        }
    }
}

template <typename WType, bool HAS_DRES, bool USE_SMEM_DW>
__global__ void rmsnorm_gemma_bwd_stage1_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ d_res,
    const __nv_bfloat16* __restrict__ x,
    const WType* __restrict__ w,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ dx_out,
    float* __restrict__ dw_partial,
    int64_t T,
    int64_t H,
    bool needs_dx,
    bool needs_dw
) {
    extern __shared__ float smem[];
    float* s_reduce = smem;
    float* s_dw = USE_SMEM_DW ? (smem + 32) : nullptr;
    float* g_dw = dw_partial + static_cast<int64_t>(blockIdx.x) * H;

    if (needs_dw) {
        if constexpr (USE_SMEM_DW) {
            for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
                s_dw[j] = 0.0f;
            }
        } else {
            for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
                g_dw[j] = 0.0f;
            }
        }
        __syncthreads();
    }

    const float inv_H = 1.0f / static_cast<float>(H);
    for (int64_t row = blockIdx.x; row < T; row += gridDim.x) {
        const __nv_bfloat16* x_row = x + row * H;
        const __nv_bfloat16* dy_row = dy + row * H;
        const float r = rstd[row];

        float dot = 0.0f;
        if (needs_dx) {
            for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
                float dyf = bf16_to_f(dy_row[j]);
                float xf = bf16_to_f(x_row[j]);
                float wf = load_weight(w, j);
                dot += dyf * wf * xf;
            }
            dot = block_reduce_sum(dot, s_reduce) * inv_H * r * r;
        }

        __nv_bfloat16* dx_row = needs_dx ? (dx_out + row * H) : nullptr;
        const __nv_bfloat16* dres_row = HAS_DRES ? (d_res + row * H) : nullptr;
        for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
            float dyf = bf16_to_f(dy_row[j]);
            float xf = bf16_to_f(x_row[j]);
            if (needs_dw) {
                float dw_term = dyf * xf * r;
                if constexpr (USE_SMEM_DW) {
                    s_dw[j] += dw_term;
                } else {
                    g_dw[j] += dw_term;
                }
            }
            if (needs_dx) {
                float wf = load_weight(w, j);
                float dxf = r * (dyf * wf - xf * dot);
                if constexpr (HAS_DRES) {
                    dxf = bf16_to_f(f_to_bf16(dxf)) + bf16_to_f(dres_row[j]);
                }
                dx_row[j] = f_to_bf16(dxf);
            }
        }
    }

    if (needs_dw && USE_SMEM_DW) {
        __syncthreads();
        for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
            g_dw[j] = s_dw[j];
        }
    }
}

// ============================================================================
// 2. Zero-Transpose In-Place BSHD RoPE
// ============================================================================

template <typename CosType, bool IS_BWD>
__global__ void rope_bshd_inplace_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const CosType* __restrict__ cos_ptr,
    const CosType* __restrict__ sin_ptr,
    int64_t B,
    int64_t S,
    int64_t cos_bs,
    int64_t cos_stride,
    int64_t n_qh,
    int64_t n_kh,
    int64_t hd
) {
    extern __shared__ float s_cs[];
    const int64_t half_hd = hd >> 1;
    float* s_cos = s_cs;
    float* s_sin = s_cs + half_hd;

    const int64_t tok = blockIdx.x;
    if (tok >= B * S) return;
    const int64_t b = tok / S;
    const int64_t s = tok % S;
    const int64_t cs_row = (cos_bs == 1) ? s : (b * S + s);
    const CosType* c_row = cos_ptr + cs_row * cos_stride;
    const CosType* s_row = sin_ptr + cs_row * cos_stride;

    for (int64_t d = threadIdx.x; d < half_hd; d += blockDim.x) {
        s_cos[d] = load_weight(c_row, d);
        s_sin[d] = load_weight(s_row, d);
    }
    __syncthreads();

    __nv_bfloat16* q_tok = q + tok * (n_qh * hd);
    __nv_bfloat16* k_tok = k + tok * (n_kh * hd);
    const int64_t total_q_pairs = n_qh * half_hd;
    const int64_t total_pairs = (n_qh + n_kh) * half_hd;

    for (int64_t idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        int64_t h, d;
        __nv_bfloat16* base;
        if (idx < total_q_pairs) {
            h = idx / half_hd;
            d = idx - h * half_hd;
            base = q_tok + h * hd;
        } else {
            int64_t kidx = idx - total_q_pairs;
            h = kidx / half_hd;
            d = kidx - h * half_hd;
            base = k_tok + h * hd;
        }
        float x1 = bf16_to_f(base[d]);
        float x2 = bf16_to_f(base[d + half_hd]);
        float c = s_cos[d];
        float sn = s_sin[d];
        float y1, y2;
        if constexpr (!IS_BWD) {
            y1 = x1 * c - x2 * sn;
            y2 = x2 * c + x1 * sn;
        } else {
            y1 = x1 * c + x2 * sn;
            y2 = x2 * c - x1 * sn;
        }
        base[d] = f_to_bf16(y1);
        base[d + half_hd] = f_to_bf16(y2);
    }
}

// ============================================================================
// 3. Single-Launch Column-Sum Bias Gradients (1-tensor and 3-tensor)
// ============================================================================

// ============================================================================
// 4. Router Top-K Softmax Backward (fused scatter + add d_logits)
// ============================================================================

template <typename ScalarT>
__global__ void router_topk_softmax_bwd_kernel(
    const ScalarT* __restrict__ d_logits_in,
    const float* __restrict__ d_weights,
    const float* __restrict__ weights,
    const int64_t* __restrict__ experts,
    ScalarT* __restrict__ d_logits_out,
    int64_t T,
    int64_t E,
    int64_t K,
    bool has_d_logits
) {
    const int64_t tok = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tok >= T) return;

    ScalarT* out_row = d_logits_out + tok * E;
    if (has_d_logits) {
        const ScalarT* in_row = d_logits_in + tok * E;
        for (int64_t e = 0; e < E; ++e) {
            out_row[e] = in_row[e];
        }
    } else {
        for (int64_t e = 0; e < E; ++e) {
            store_weight(out_row, e, 0.0f);
        }
    }

    if (d_weights != nullptr) {
        const float* dw_row = d_weights + tok * K;
        const float* w_row = weights + tok * K;
        const int64_t* e_row = experts + tok * K;
        float dot = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            dot += w_row[k] * dw_row[k];
        }
        for (int64_t k = 0; k < K; ++k) {
            int64_t e = e_row[k];
            float dtv = w_row[k] * (dw_row[k] - dot);
            float prev = has_d_logits ? load_weight(out_row, e) : 0.0f;
            store_weight(out_row, e, prev + dtv);
        }
    }
}

// ============================================================================
// 5. Zero-Atomic CUDA Counting Sort + Permute + Fused MoE Bias-SwiGLU + Unpermute
// ============================================================================

__global__ void moe_sort_hist_kernel(
    const int64_t* __restrict__ experts,
    int32_t* __restrict__ hist,
    int64_t n_rows,
    int32_t n_local,
    int32_t top_k,
    int32_t rows_per_block
) {
    extern __shared__ int32_t s_warp_hist[];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int slots_per_block = rows_per_block * top_k;

    for (int i = tid; i < 8 * n_local; i += 256) {
        s_warp_hist[i] = 0;
    }
    __syncthreads();

    bool active = tid < slots_per_block;
    int64_t row = static_cast<int64_t>(blockIdx.x) * rows_per_block + (tid / top_k);
    int32_t k = tid % top_k;
    active = active && (row < n_rows);
    int32_t e_key = -1;
    bool is_local = false;
    if (active) {
        int64_t e = experts[row * top_k + k];
        if (e >= 0 && e < n_local) {
            e_key = static_cast<int32_t>(e);
            is_local = true;
        }
    }

    unsigned same_mask = __match_any_sync(0xffffffffu, e_key);
    unsigned lane_lt = (1u << lane_id) - 1u;
    int rank_in_warp = __popc(same_mask & lane_lt);
    if (is_local && rank_in_warp == 0) {
        s_warp_hist[warp_id * n_local + e_key] = __popc(same_mask);
    }
    __syncthreads();

    for (int ex = tid; ex < n_local; ex += 256) {
        int32_t sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum += s_warp_hist[w * n_local + ex];
        }
        hist[static_cast<int64_t>(blockIdx.x) * n_local + ex] = sum;
    }
}

__global__ void moe_sort_scan_kernel(
    const int32_t* __restrict__ hist,
    int32_t* __restrict__ offs,
    int32_t* __restrict__ block_offsets,
    int32_t* __restrict__ ok_out,
    int64_t n_blocks,
    int32_t n_local,
    int64_t n_valid
) {
    extern __shared__ int32_t s_totals[];
    const int tid = threadIdx.x;
    for (int ex = tid; ex < n_local; ex += blockDim.x) {
        int32_t running = 0;
        for (int64_t b = 0; b < n_blocks; ++b) {
            int32_t h = hist[b * n_local + ex];
            block_offsets[b * n_local + ex] = running;
            running += h;
        }
        s_totals[ex] = running;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t prefix = 0;
        for (int ex = 0; ex < n_local; ++ex) {
            int32_t cnt = s_totals[ex];
            s_totals[ex] = prefix;
            prefix += cnt;
            offs[ex] = prefix;
        }
        *ok_out = (static_cast<int64_t>(prefix) == n_valid) ? 1 : 0;
    }
    __syncthreads();

    for (int ex = tid; ex < n_local; ex += blockDim.x) {
        int32_t base = s_totals[ex];
        for (int64_t b = 0; b < n_blocks; ++b) {
            block_offsets[b * n_local + ex] += base;
        }
    }
}

template <typename TokIdxT, typename EidT, typename MapIdxT>
__global__ void moe_sort_place_kernel(
    const int64_t* __restrict__ experts,
    const float* __restrict__ weights,
    const int32_t* __restrict__ block_offsets,
    int32_t* __restrict__ dest,
    TokIdxT* __restrict__ sorted_token_idx,
    float* __restrict__ sorted_weights,
    EidT* __restrict__ sorted_expert_ids,
    MapIdxT* __restrict__ inv_map,
    int64_t n_rows,
    int32_t n_local,
    int64_t n_valid,
    int32_t top_k,
    int32_t rows_per_block
) {
    extern __shared__ int32_t smem_i[];
    int32_t* s_warp_hist = smem_i;
    int32_t* s_row_dest = smem_i + 8 * n_local;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int slots_per_block = rows_per_block * top_k;

    for (int i = tid; i < 8 * n_local; i += 256) {
        s_warp_hist[i] = 0;
    }
    __syncthreads();

    bool active = tid < slots_per_block;
    int32_t r_local = tid / top_k;
    int32_t k = tid % top_k;
    int64_t row = static_cast<int64_t>(blockIdx.x) * rows_per_block + r_local;
    active = active && (row < n_rows);
    int64_t slot = row * top_k + k;

    int32_t e_key = -1;
    bool is_local = false;
    if (active) {
        int64_t e = experts[slot];
        if (e >= 0 && e < n_local) {
            e_key = static_cast<int32_t>(e);
            is_local = true;
        }
    }

    unsigned same_mask = __match_any_sync(0xffffffffu, e_key);
    unsigned lane_lt = (1u << lane_id) - 1u;
    int rank_in_warp = __popc(same_mask & lane_lt);
    if (is_local && rank_in_warp == 0) {
        s_warp_hist[warp_id * n_local + e_key] = __popc(same_mask);
    }
    __syncthreads();

    for (int ex = tid; ex < n_local; ex += 256) {
        int32_t base = block_offsets[static_cast<int64_t>(blockIdx.x) * n_local + ex];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int32_t cnt = s_warp_hist[w * n_local + ex];
            s_warp_hist[w * n_local + ex] = base;
            base += cnt;
        }
    }
    __syncthreads();

    int32_t s_dest = static_cast<int32_t>(n_valid);
    if (is_local) {
        s_dest = s_warp_hist[warp_id * n_local + e_key] + rank_in_warp;
        sorted_token_idx[s_dest] = static_cast<TokIdxT>(row);
        sorted_weights[s_dest] = weights[slot];
        sorted_expert_ids[s_dest] = static_cast<EidT>(e_key);
    }
    if (active) {
        dest[slot] = s_dest;
        s_row_dest[tid] = s_dest;
    }
    __syncthreads();

    if (tid < rows_per_block) {
        int64_t out_row = static_cast<int64_t>(blockIdx.x) * rows_per_block + tid;
        if (out_row < n_rows) {
            int32_t* rd = s_row_dest + tid * top_k;
            // Small insertion sort (top_k is typically 4)
            for (int i = 1; i < top_k; ++i) {
                int32_t key_val = rd[i];
                int j = i - 1;
                while (j >= 0 && rd[j] > key_val) {
                    rd[j + 1] = rd[j];
                    --j;
                }
                rd[j + 1] = key_val;
            }
            for (int i = 0; i < top_k; ++i) {
                inv_map[out_row * top_k + i] = static_cast<MapIdxT>(rd[i]);
            }
        }
    }
}

template <typename TokIdxT>
__global__ void moe_gather_permute_kernel(
    const __nv_bfloat16* __restrict__ tokens,
    const TokIdxT* __restrict__ sorted_token_idx,
    __nv_bfloat16* __restrict__ out,
    int64_t n_valid,
    int64_t H
) {
    const int64_t row = blockIdx.x;
    if (row >= n_valid) return;
    const int64_t src_row = static_cast<int64_t>(sorted_token_idx[row]);
    if ((H & 7) == 0) {
        const int64_t H8 = H >> 3;
        const uint4* src = reinterpret_cast<const uint4*>(tokens + src_row * H);
        uint4* dst = reinterpret_cast<uint4*>(out + row * H);
        for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        const __nv_bfloat16* src = tokens + src_row * H;
        __nv_bfloat16* dst = out + row * H;
        for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
            dst[j] = src[j];
        }
    }
}

// Fused Bias + GptOss Clamped SwiGLU (both de-interleaved [gate, up] and interleaved [gate_up])
template <typename BType, bool INTERLEAVED, typename EidT>
__global__ void bias_gptoss_glu_fwd_kernel(
    const __nv_bfloat16* __restrict__ gate_or_gu,
    const __nv_bfloat16* __restrict__ up_ptr,
    const BType* __restrict__ bg_or_bgu,
    const BType* __restrict__ bu_ptr,
    const EidT* __restrict__ eids,
    __nv_bfloat16* __restrict__ out,
    int64_t n_rows,
    int64_t M,
    float alpha,
    float limit,
    bool has_bias
) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int64_t eid = static_cast<int64_t>(eids[row]);

    if constexpr (!INTERLEAVED) {
        const __nv_bfloat16* g_row = gate_or_gu + row * M;
        const __nv_bfloat16* u_row = up_ptr + row * M;
        const BType* bg_row = has_bias ? (bg_or_bgu + eid * M) : nullptr;
        const BType* bu_row = has_bias ? (bu_ptr + eid * M) : nullptr;
        __nv_bfloat16* o_row = out + row * M;
        for (int64_t j = threadIdx.x; j < M; j += blockDim.x) {
            float g = bf16_to_f(g_row[j]);
            float u = bf16_to_f(u_row[j]);
            if (has_bias) {
                g = bf16_to_f(f_to_bf16(g + load_weight(bg_row, j)));
                u = bf16_to_f(f_to_bf16(u + load_weight(bu_row, j)));
            }
            float ga = fminf(g, limit);
            float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
            float s = 1.0f / (1.0f + expf(-ga * alpha));
            o_row[j] = f_to_bf16(ga * s * ug);
        }
    } else {
        const __nv_bfloat16* gu_row = gate_or_gu + row * (2 * M);
        const BType* bgu_row = has_bias ? (bg_or_bgu + eid * (2 * M)) : nullptr;
        __nv_bfloat16* o_row = out + row * M;
        for (int64_t j = threadIdx.x; j < M; j += blockDim.x) {
            float g = bf16_to_f(gu_row[2 * j]);
            float u = bf16_to_f(gu_row[2 * j + 1]);
            if (has_bias) {
                g = bf16_to_f(f_to_bf16(g + load_weight(bgu_row, 2 * j)));
                u = bf16_to_f(f_to_bf16(u + load_weight(bgu_row, 2 * j + 1)));
            }
            float ga = fminf(g, limit);
            float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
            float s = 1.0f / (1.0f + expf(-ga * alpha));
            o_row[j] = f_to_bf16(ga * s * ug);
        }
    }
}

template <typename BType, bool INTERLEAVED>
__global__ void bias_gptoss_glu_bwd_kernel(
    const __nv_bfloat16* __restrict__ gate_or_gu,
    const __nv_bfloat16* __restrict__ up_ptr,
    const BType* __restrict__ bg_or_bgu,
    const BType* __restrict__ bu_ptr,
    const int64_t* __restrict__ eids,
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dgate_or_dgu,
    __nv_bfloat16* __restrict__ dup_ptr,
    int64_t n_rows,
    int64_t M,
    float alpha,
    float limit,
    bool has_bias
) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int64_t eid = eids[row];
    const __nv_bfloat16* do_row = dout + row * M;

    if constexpr (!INTERLEAVED) {
        const __nv_bfloat16* g_row = gate_or_gu + row * M;
        const __nv_bfloat16* u_row = up_ptr + row * M;
        const BType* bg_row = has_bias ? (bg_or_bgu + eid * M) : nullptr;
        const BType* bu_row = has_bias ? (bu_ptr + eid * M) : nullptr;
        __nv_bfloat16* dg_row = dgate_or_dgu + row * M;
        __nv_bfloat16* du_row = dup_ptr + row * M;
        for (int64_t j = threadIdx.x; j < M; j += blockDim.x) {
            float g = bf16_to_f(g_row[j]);
            float u = bf16_to_f(u_row[j]);
            if (has_bias) {
                g = bf16_to_f(f_to_bf16(g + load_weight(bg_row, j)));
                u = bf16_to_f(f_to_bf16(u + load_weight(bu_row, j)));
            }
            float d = bf16_to_f(do_row[j]);
            float ga = fminf(g, limit);
            float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
            float s = 1.0f / (1.0f + expf(-ga * alpha));
            float glu = ga * s;
            float dglu = s + ga * alpha * s * (1.0f - s);
            float dg = (g <= limit) ? (d * ug * dglu) : 0.0f;
            float du = (u >= -limit && u <= limit) ? (d * glu) : 0.0f;
            dg_row[j] = f_to_bf16(dg);
            du_row[j] = f_to_bf16(du);
        }
    } else {
        const __nv_bfloat16* gu_row = gate_or_gu + row * (2 * M);
        const BType* bgu_row = has_bias ? (bg_or_bgu + eid * (2 * M)) : nullptr;
        __nv_bfloat16* dgu_row = dgate_or_dgu + row * (2 * M);
        for (int64_t j = threadIdx.x; j < M; j += blockDim.x) {
            float g = bf16_to_f(gu_row[2 * j]);
            float u = bf16_to_f(gu_row[2 * j + 1]);
            if (has_bias) {
                g = bf16_to_f(f_to_bf16(g + load_weight(bgu_row, 2 * j)));
                u = bf16_to_f(f_to_bf16(u + load_weight(bgu_row, 2 * j + 1)));
            }
            float d = bf16_to_f(do_row[j]);
            float ga = fminf(g, limit);
            float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
            float s = 1.0f / (1.0f + expf(-ga * alpha));
            float glu = ga * s;
            float dglu = s + ga * alpha * s * (1.0f - s);
            float dg = (g <= limit) ? (d * ug * dglu) : 0.0f;
            float du = (u >= -limit && u <= limit) ? (d * glu) : 0.0f;
            dgu_row[2 * j] = f_to_bf16(dg);
            dgu_row[2 * j + 1] = f_to_bf16(du);
        }
    }
}

template <typename BType, bool HAS_RESIDUAL, typename EidT, typename MapIdxT>
__global__ void bias_weighted_unpermute_fwd_kernel(
    const __nv_bfloat16* __restrict__ down_raw,
    const BType* __restrict__ down_bias,
    const EidT* __restrict__ eids,
    const float* __restrict__ sorted_weights,
    const MapIdxT* __restrict__ inv_map,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int32_t top_k,
    bool has_bias
) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;

    int64_t src_rows[16];
    int64_t src_eids[16];
    float src_w[16];
    int32_t n_hit = 0;
    for (int32_t k = 0; k < top_k; ++k) {
        int64_t j = static_cast<int64_t>(inv_map[row * top_k + k]);
        if (j < n_valid) {
            src_rows[n_hit] = j;
            src_eids[n_hit] = has_bias ? static_cast<int64_t>(eids[j]) : 0;
            src_w[n_hit] = bf16_to_f(f_to_bf16(sorted_weights[j]));
            ++n_hit;
        }
    }

    __nv_bfloat16* o_row = out + row * H;
    const __nv_bfloat16* res_row = HAS_RESIDUAL ? (residual + row * H) : nullptr;
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        float acc = 0.0f;
        for (int32_t i = 0; i < n_hit; ++i) {
            float v = bf16_to_f(down_raw[src_rows[i] * H + col]);
            if (has_bias) {
                v = bf16_to_f(f_to_bf16(v + load_weight(down_bias, src_eids[i] * H + col)));
            }
            acc += v * src_w[i];
        }
        if constexpr (HAS_RESIDUAL) {
            acc = bf16_to_f(res_row[col]) + bf16_to_f(f_to_bf16(acc));
        }
        o_row[col] = f_to_bf16(acc);
    }
}

template <typename BType>
__global__ void bias_weighted_unpermute_bwd_kernel(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ down_raw,
    const BType* __restrict__ down_bias,
    const int64_t* __restrict__ eids,
    const float* __restrict__ sorted_weights,
    const int64_t* __restrict__ sorted_token_idx,
    __nv_bfloat16* __restrict__ d_down_raw,
    float* __restrict__ d_sorted_weights,
    int64_t n_valid,
    int64_t H,
    int64_t grad_stride,
    bool has_bias,
    bool needs_weight_grad
) {
    __shared__ float s_reduce[32];
    const int64_t row = blockIdx.x;
    if (row >= n_valid) return;

    const int64_t tok = sorted_token_idx[row];
    const float w = bf16_to_f(f_to_bf16(sorted_weights[row]));
    const int64_t eid = has_bias ? eids[row] : 0;

    const __nv_bfloat16* go_row = grad_out + tok * grad_stride;
    const __nv_bfloat16* dr_row = needs_weight_grad ? (down_raw + row * H) : nullptr;
    const BType* db_row = (needs_weight_grad && has_bias) ? (down_bias + eid * H) : nullptr;
    __nv_bfloat16* dd_row = d_down_raw + row * H;

    float dot = 0.0f;
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        float g = bf16_to_f(go_row[col]);
        dd_row[col] = f_to_bf16(g * w);
        if (needs_weight_grad) {
            float y = bf16_to_f(dr_row[col]);
            if (has_bias) {
                y = bf16_to_f(f_to_bf16(y + load_weight(db_row, col)));
            }
            dot += g * y;
        }
    }
    if (needs_weight_grad) {
        float total = block_reduce_sum(dot, s_reduce);
        if (threadIdx.x == 0) {
            d_sorted_weights[row] = total;
        }
    }
}

__global__ void scatter_weight_grad_kernel(
    const float* __restrict__ d_sorted_weights,
    const int32_t* __restrict__ dest,
    float* __restrict__ d_weights_out,
    int64_t n_slots,
    int64_t n_valid
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_slots) return;
    int32_t d = dest[idx];
    d_weights_out[idx] = (d < n_valid) ? d_sorted_weights[d] : 0.0f;
}

// Segment bias grad over contiguous sorted expert segments defined by `offs[E]`
template <typename BType>
__global__ void segment_bias_grad_1_kernel(
    const __nv_bfloat16* __restrict__ grad,
    const int32_t* __restrict__ offs,
    BType* __restrict__ dbias,
    int32_t E,
    int64_t C
) {
    __shared__ float smem[8][32];
    const int32_t e = blockIdx.y;
    const int col_local = threadIdx.x;
    const int row_tid = threadIdx.y;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * 32 + col_local;

    const int32_t start = (e == 0) ? 0 : offs[e - 1];
    const int32_t end = offs[e];
    float acc = 0.0f;
    if (col < C) {
        for (int32_t r = start + row_tid; r < end; r += 8) {
            acc += bf16_to_f(grad[static_cast<int64_t>(r) * C + col]);
        }
    }
    smem[row_tid][col_local] = acc;
    __syncthreads();
    if (row_tid == 0 && col < C) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += smem[i][col_local];
        store_weight(dbias, static_cast<int64_t>(e) * C + col, sum);
    }
}

template <typename BType>
__global__ void segment_bias_grad_2_kernel(
    const __nv_bfloat16* __restrict__ g0,
    const __nv_bfloat16* __restrict__ g1,
    const int32_t* __restrict__ offs,
    BType* __restrict__ db0,
    BType* __restrict__ db1,
    int32_t E,
    int64_t C
) {
    __shared__ float smem0[8][32];
    __shared__ float smem1[8][32];
    const int32_t e = blockIdx.y;
    const int col_local = threadIdx.x;
    const int row_tid = threadIdx.y;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * 32 + col_local;

    const int32_t start = (e == 0) ? 0 : offs[e - 1];
    const int32_t end = offs[e];
    float a0 = 0.0f, a1 = 0.0f;
    if (col < C) {
        for (int32_t r = start + row_tid; r < end; r += 8) {
            int64_t off = static_cast<int64_t>(r) * C + col;
            a0 += bf16_to_f(g0[off]);
            a1 += bf16_to_f(g1[off]);
        }
    }
    smem0[row_tid][col_local] = a0;
    smem1[row_tid][col_local] = a1;
    __syncthreads();
    if (row_tid == 0 && col < C) {
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s0 += smem0[i][col_local];
            s1 += smem1[i][col_local];
        }
        int64_t out_off = static_cast<int64_t>(e) * C + col;
        store_weight(db0, out_off, s0);
        store_weight(db1, out_off, s1);
    }
}

template <bool TWO_SRC, typename MapIdxT>
__global__ void gather_reduce_bwd_kernel(
    const __nv_bfloat16* __restrict__ src0,
    const __nv_bfloat16* __restrict__ src1,
    const MapIdxT* __restrict__ inv_map,
    __nv_bfloat16* __restrict__ out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int32_t top_k
) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    int64_t src_rows[16];
    int32_t n_hit = 0;
    for (int32_t k = 0; k < top_k; ++k) {
        int64_t j = static_cast<int64_t>(inv_map[row * top_k + k]);
        if (j < n_valid) {
            src_rows[n_hit++] = j;
        }
    }
    __nv_bfloat16* o_row = out + row * H;
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        float acc = 0.0f;
        for (int32_t i = 0; i < n_hit; ++i) {
            int64_t off = src_rows[i] * H + col;
            if constexpr (TWO_SRC) {
                // Match bf16 sum of gate_dgrad + up_dgrad per sorted row, then fp32 gather reduce
                acc += bf16_to_f(f_to_bf16(bf16_to_f(src0[off]) + bf16_to_f(src1[off])));
            } else {
                acc += bf16_to_f(src0[off]);
            }
        }
        o_row[col] = f_to_bf16(acc);
    }
}

// ============================================================================
// 6. Fused Multi-Layer Router Aux Loss (1 warp per token, supports E <= 512)
// ============================================================================

template <typename GateT>
__global__ void aux_loss_accum_kernel(
    ConstPtrTable gate_ptrs,
    const float* __restrict__ mask,
    float* __restrict__ masked_layer_counts,
    float* __restrict__ raw_layer_counts,
    float* __restrict__ global_probs,
    float* __restrict__ total_rows_out,
    int32_t L,
    int64_t T,
    int32_t E,
    int32_t K,
    bool has_mask
) {
    // 8 warps per block = 256 threads -> 8 tokens per block iteration
    extern __shared__ float smem[];
    float* s_mcounts = smem;
    float* s_rcounts = smem + E;
    float* s_probs = smem + 2 * E;
    float* s_rows = smem + 3 * E;

    const int32_t layer = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < E; e += blockDim.x) {
        s_mcounts[e] = 0.0f;
        s_rcounts[e] = 0.0f;
        s_probs[e] = 0.0f;
    }
    if (tid == 0) *s_rows = 0.0f;
    __syncthreads();

    const GateT* g_base = reinterpret_cast<const GateT*>(gate_ptrs.ptrs[layer]);
    const int64_t total_warps = static_cast<int64_t>(gridDim.y) * 8;
    const int64_t warp_global = static_cast<int64_t>(blockIdx.y) * 8 + wid;

    float local_rows = 0.0f;
    const int elems_per_lane = (E + 31) >> 5;

    for (int64_t tok = warp_global; tok < T; tok += total_warps) {
        float m = has_mask ? mask[tok] : 1.0f;
        local_rows += m;
        const GateT* row = g_base + tok * E;

        float vals[16];
        float max_v = -1e38f;
        for (int c = 0; c < elems_per_lane; ++c) {
            int e = lane + (c << 5);
            if (e < E) {
                float v = load_weight(row, e);
                vals[c] = v;
                max_v = fmaxf(max_v, v);
            } else {
                vals[c] = -1e38f;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffffu, max_v, off));
        }

        float sum_exp = 0.0f;
        for (int c = 0; c < elems_per_lane; ++c) {
            int e = lane + (c << 5);
            if (e < E) {
                float ex = expf(vals[c] - max_v);
                vals[c] = ex;
                sum_exp += ex;
            } else {
                vals[c] = 0.0f;
            }
        }
        sum_exp = warp_reduce_sum(sum_exp);
        float inv_sum = 1.0f / sum_exp;

        for (int c = 0; c < elems_per_lane; ++c) {
            int e = lane + (c << 5);
            if (e < E) {
                float p = vals[c] * inv_sum;
                if constexpr (std::is_same<GateT, __nv_bfloat16>::value) {
                    p = bf16_to_f(f_to_bf16(p));
                }
                vals[c] = p;
                atomicAdd(&s_probs[e], p * m);
            } else {
                vals[c] = -1.0f;
            }
        }

        // Exact top-K over softmax probs (lowest index wins ties, matching torch.topk)
        for (int k = 0; k < K; ++k) {
            float best_v = -2.0f;
            int best_e = E;
            for (int c = 0; c < elems_per_lane; ++c) {
                int e = lane + (c << 5);
                if (e < E && (vals[c] > best_v || (vals[c] == best_v && e < best_e))) {
                    best_v = vals[c];
                    best_e = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (lane == 0 && best_e < E) {
                atomicAdd(&s_mcounts[best_e], m);
                atomicAdd(&s_rcounts[best_e], 1.0f);
            }
            // Mask out picked element
            if ((best_e & 31) == lane) {
                int c = best_e >> 5;
                if (c < elems_per_lane) vals[c] = -2.0f;
            }
        }
    }

    if (lane == 0) {
        atomicAdd(s_rows, local_rows);
    }
    __syncthreads();

    for (int e = tid; e < E; e += blockDim.x) {
        atomicAdd(&masked_layer_counts[layer * E + e], s_mcounts[e]);
        atomicAdd(&raw_layer_counts[layer * E + e], s_rcounts[e]);
        atomicAdd(&global_probs[e], s_probs[e]);
    }
    if (tid == 0) {
        atomicAdd(total_rows_out, *s_rows);
    }
}

__global__ void aux_loss_finalize_kernel(
    const float* __restrict__ masked_layer_counts,
    const float* __restrict__ global_probs,
    const float* __restrict__ total_rows_ptr,
    float* __restrict__ loss_out,
    float* __restrict__ grad_coeff_out,
    int32_t L,
    int32_t E
) {
    __shared__ float s_partial[32];
    const int tid = threadIdx.x;
    const float total_rows = *total_rows_ptr;
    const float inv_rows = (total_rows > 0.0f) ? (1.0f / total_rows) : 0.0f;

    float term = 0.0f;
    for (int e = tid; e < E; e += blockDim.x) {
        float c_sum = 0.0f;
        for (int l = 0; l < L; ++l) {
            c_sum += masked_layer_counts[l * E + e];
        }
        float tokens_per_e = c_sum * inv_rows;
        float prob_per_e = global_probs[e] * inv_rows;
        term += tokens_per_e * prob_per_e;
        grad_coeff_out[e] = static_cast<float>(E) * tokens_per_e * inv_rows;
    }
    float sum_term = block_reduce_sum(term, s_partial);
    if (tid == 0) {
        *loss_out = sum_term * static_cast<float>(E);
    }
}

template <typename GateT>
__global__ void aux_loss_bwd_kernel(
    ConstPtrTable gate_ptrs,
    MutPtrTable dgate_ptrs,
    const float* __restrict__ grad_coeff,
    const float* __restrict__ grad_out_ptr,
    const float* __restrict__ mask,
    int64_t T,
    int32_t E,
    bool has_mask
) {
    extern __shared__ float s_coeff[];
    const int32_t layer = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float g_out = *grad_out_ptr;
    for (int e = tid; e < E; e += blockDim.x) {
        s_coeff[e] = grad_coeff[e] * g_out;
    }
    __syncthreads();

    const GateT* g_base = reinterpret_cast<const GateT*>(gate_ptrs.ptrs[layer]);
    GateT* dg_base = reinterpret_cast<GateT*>(dgate_ptrs.ptrs[layer]);
    const int64_t tok = static_cast<int64_t>(blockIdx.y) * 8 + wid;
    if (tok >= T) return;

    const float m = has_mask ? mask[tok] : 1.0f;
    const GateT* row = g_base + tok * E;
    GateT* drow = dg_base + tok * E;
    const int elems_per_lane = (E + 31) >> 5;

    if (m == 0.0f) {
        for (int c = 0; c < elems_per_lane; ++c) {
            int e = lane + (c << 5);
            if (e < E) store_weight(drow, e, 0.0f);
        }
        return;
    }

    float vals[16];
    float max_v = -1e38f;
    for (int c = 0; c < elems_per_lane; ++c) {
        int e = lane + (c << 5);
        if (e < E) {
            float v = load_weight(row, e);
            vals[c] = v;
            max_v = fmaxf(max_v, v);
        } else {
            vals[c] = -1e38f;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffffu, max_v, off));
    }

    float sum_exp = 0.0f;
    for (int c = 0; c < elems_per_lane; ++c) {
        int e = lane + (c << 5);
        if (e < E) {
            float ex = expf(vals[c] - max_v);
            vals[c] = ex;
            sum_exp += ex;
        } else {
            vals[c] = 0.0f;
        }
    }
    sum_exp = warp_reduce_sum(sum_exp);
    float inv_sum = 1.0f / sum_exp;

    float dot = 0.0f;
    for (int c = 0; c < elems_per_lane; ++c) {
        int e = lane + (c << 5);
        if (e < E) {
            float p = vals[c] * inv_sum;
            if constexpr (std::is_same<GateT, __nv_bfloat16>::value) {
                p = bf16_to_f(f_to_bf16(p));
            }
            vals[c] = p;
            dot += p * s_coeff[e];
        }
    }
    dot = warp_reduce_sum(dot);

    for (int c = 0; c < elems_per_lane; ++c) {
        int e = lane + (c << 5);
        if (e < E) {
            float dg = m * vals[c] * (s_coeff[e] - dot);
            store_weight(drow, e, dg);
        }
    }
}

// ============================================================================
// 7. I-188 Bandwidth-Limit Fused & Vectorized Kernels (HALO_GPTOSS_MOE_BW=1)
// ============================================================================

inline int vec8_block_threads(int64_t width) {
    if ((width & 7) != 0) return (width <= 2048) ? 256 : 512;
    const int64_t chunks = width >> 3;
    return static_cast<int>(std::min<int64_t>(1024, std::max<int64_t>(64, ((chunks + 31) / 32) * 32)));
}

inline int32_t choose_expert_splits(int64_t n_valid, int32_t E) {
    const int64_t avg_rows = std::max<int64_t>(1, n_valid / std::max<int32_t>(1, E));
    return static_cast<int32_t>(std::min<int64_t>(32, std::max<int64_t>(1, (avg_rows + 255) / 256)));
}

// 7a. Single-pass 16-byte register-resident Gemma RMSNorm forward (H <= 4096, H % 8 == 0, 1 vec8/thread)
template <typename WType, bool FUSED_ADD>
__global__ void rmsnorm_gemma_fwd_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const WType* __restrict__ w,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ normed_out,
    float* __restrict__ rstd_out,
    int64_t T,
    int64_t H,
    float eps
) {
    __shared__ float s_reduce[32];
    const int64_t row = blockIdx.x;
    if (row >= T) return;

    const int64_t H8 = H >> 3;
    const int64_t c = threadIdx.x;
    const bool has = (c < H8);
    const int64_t j0 = c << 3;

    const __nv_bfloat16* x_row = x + row * H;
    const __nv_bfloat16* d_row = FUSED_ADD ? (delta + row * H) : nullptr;
    __nv_bfloat16* r_row = FUSED_ADD ? (res_out + row * H) : nullptr;
    __nv_bfloat16* y_row = normed_out + row * H;

    Bf16x8 s0;
    float sum_sq = 0.0f;
    if (has) {
        const Bf16x8 xv = load_bf16x8(x_row + j0);
        if constexpr (FUSED_ADD) {
            const Bf16x8 dv = load_bf16x8(d_row + j0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                __nv_bfloat16 sv = f_to_bf16(bf16_to_f(xv.v[k]) + bf16_to_f(dv.v[k]));
                s0.v[k] = sv;
                float sf = bf16_to_f(sv);
                sum_sq += sf * sf;
            }
            store_bf16x8(r_row + j0, s0);
        } else {
            s0 = xv;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float xf = bf16_to_f(s0.v[k]);
                sum_sq += xf * xf;
            }
        }
    }

    const float total_sq = block_reduce_sum(sum_sq, s_reduce);
    const float rstd = rsqrtf(total_sq / static_cast<float>(H) + eps);
    if (threadIdx.x == 0) {
        rstd_out[row] = rstd;
    }

    if (has) {
        float wf[8];
        load_weight8(w, j0, wf);
        Bf16x8 yv;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            yv.v[k] = f_to_bf16(bf16_to_f(s0.v[k]) * rstd * wf[k]);
        }
        store_bf16x8(y_row + j0, yv);
    }
}

// 7b. Single-pass 16-byte register-resident Gemma RMSNorm backward (H <= 4096, H % 8 == 0, 1 vec8/thread, 0 spills)
template <typename WType, bool HAS_DRES, bool NEED_DX, bool NEED_DW>
__global__ void rmsnorm_gemma_bwd_vec_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ d_res,
    const __nv_bfloat16* __restrict__ x,
    const WType* __restrict__ w,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ dx_out,
    float* __restrict__ dw_partial,
    int64_t T,
    int64_t H
) {
    __shared__ float s_reduce[32];
    const int64_t H8 = H >> 3;
    const int64_t c = threadIdx.x;
    const bool has = (c < H8);
    const int64_t j0 = c << 3;

    float w0[8];
    if constexpr (NEED_DX) {
        if (has) load_weight8(w, j0, w0);
    }

    float dw0[8];
    if constexpr (NEED_DW) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) dw0[k] = 0.0f;
    }

    const float inv_H = 1.0f / static_cast<float>(H);
    for (int64_t row = blockIdx.x; row < T; row += gridDim.x) {
        const __nv_bfloat16* x_row = x + row * H;
        const __nv_bfloat16* dy_row = dy + row * H;
        const float r = rstd[row];

        Bf16x8 xv0, dv0;
        float dot = 0.0f;
        if (has) {
            xv0 = load_bf16x8(x_row + j0);
            dv0 = load_bf16x8(dy_row + j0);
            if constexpr (NEED_DX) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dot += bf16_to_f(dv0.v[k]) * w0[k] * bf16_to_f(xv0.v[k]);
                }
            }
        }

        if constexpr (NEED_DX) {
            dot = block_reduce_sum(dot, s_reduce) * inv_H * r * r;
        }

        if (has) {
            Bf16x8 drv;
            if constexpr (NEED_DX && HAS_DRES) drv = load_bf16x8(d_res + row * H + j0);
            Bf16x8 dxv;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float xf = bf16_to_f(xv0.v[k]);
                float dyf = bf16_to_f(dv0.v[k]);
                if constexpr (NEED_DW) dw0[k] += dyf * xf * r;
                if constexpr (NEED_DX) {
                    float dxf = r * (dyf * w0[k] - xf * dot);
                    if constexpr (HAS_DRES) {
                        dxf = bf16_to_f(f_to_bf16(dxf)) + bf16_to_f(drv.v[k]);
                    }
                    dxv.v[k] = f_to_bf16(dxf);
                }
            }
            if constexpr (NEED_DX) store_bf16x8(dx_out + row * H + j0, dxv);
        }
    }

    if constexpr (NEED_DW) {
        if (has) store_f32x8(dw_partial + static_cast<int64_t>(blockIdx.x) * H + j0, dw0);
    }
}

template <typename WType>
__global__ void rmsnorm_dw_reduce_kernel(
    const float* __restrict__ dw_partial,
    WType* __restrict__ dw_out,
    int64_t G,
    int64_t H
) {
    __shared__ float smem[8][32];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * 32 + tx;
    float acc = 0.0f;
    if (col < H) {
        for (int64_t g = ty; g < G; g += 8) {
            acc += dw_partial[g * H + col];
        }
    }
    smem[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col < H) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += smem[i][tx];
        store_weight(dw_out, col, sum);
    }
}

// 7c. 16-byte vectorized BSHD RoPE inplace ((hd/2) % 8 == 0, aligned16)
template <typename CosType, bool IS_BWD>
__global__ void rope_bshd_inplace_vec_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const CosType* __restrict__ cos_ptr,
    const CosType* __restrict__ sin_ptr,
    int64_t B,
    int64_t S,
    int64_t cos_bs,
    int64_t cos_stride,
    int64_t n_qh,
    int64_t n_kh,
    int64_t hd
) {
    extern __shared__ float s_cs[];
    const int64_t half_hd = hd >> 1;
    const int64_t chunks_per_head = half_hd >> 3;
    float* s_cos = s_cs;
    float* s_sin = s_cs + half_hd;

    const int64_t tok = blockIdx.x;
    if (tok >= B * S) return;
    const int64_t b = tok / S;
    const int64_t s = tok - b * S;
    const int64_t cs_row = (cos_bs == 1) ? s : (b * S + s);
    const CosType* c_row = cos_ptr + cs_row * cos_stride;
    const CosType* s_row = sin_ptr + cs_row * cos_stride;

    for (int64_t d = threadIdx.x; d < half_hd; d += blockDim.x) {
        s_cos[d] = load_weight(c_row, d);
        s_sin[d] = load_weight(s_row, d);
    }
    __syncthreads();

    __nv_bfloat16* q_tok = q + tok * (n_qh * hd);
    __nv_bfloat16* k_tok = k + tok * (n_kh * hd);
    const int64_t total_q_chunks = n_qh * chunks_per_head;
    const int64_t total_chunks = (n_qh + n_kh) * chunks_per_head;

    for (int64_t idx = threadIdx.x; idx < total_chunks; idx += blockDim.x) {
        int64_t h, c_in_h;
        __nv_bfloat16* base;
        if (idx < total_q_chunks) {
            h = idx / chunks_per_head;
            c_in_h = idx - h * chunks_per_head;
            base = q_tok + h * hd;
        } else {
            int64_t kidx = idx - total_q_chunks;
            h = kidx / chunks_per_head;
            c_in_h = kidx - h * chunks_per_head;
            base = k_tok + h * hd;
        }
        const int64_t d0 = c_in_h << 3;
        const Bf16x8 v1 = load_bf16x8(base + d0);
        const Bf16x8 v2 = load_bf16x8(base + half_hd + d0);
        Bf16x8 o1, o2;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x1 = bf16_to_f(v1.v[i]);
            float x2 = bf16_to_f(v2.v[i]);
            float c = s_cos[d0 + i];
            float sn = s_sin[d0 + i];
            if constexpr (!IS_BWD) {
                o1.v[i] = f_to_bf16(x1 * c - x2 * sn);
                o2.v[i] = f_to_bf16(x2 * c + x1 * sn);
            } else {
                o1.v[i] = f_to_bf16(x1 * c + x2 * sn);
                o2.v[i] = f_to_bf16(x2 * c - x1 * sn);
            }
        }
        store_bf16x8(base + d0, o1);
        store_bf16x8(base + half_hd + d0, o2);
    }
}

// 7d. Token-driven 16-byte scatter permute: reads each token ONCE (eliminates 4x L2-miss DRAM amplification)
__global__ void moe_scatter_permute_kernel(
    const __nv_bfloat16* __restrict__ tokens,
    const int32_t* __restrict__ dest,
    __nv_bfloat16* __restrict__ out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int32_t top_k
) {
    __shared__ int32_t s_dest[16][16];
    __shared__ int32_t s_nhit[16];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 8 + tx;

    if (tid < 16) {
        const int64_t r = static_cast<int64_t>(blockIdx.y) * 16 + tid;
        int32_t nh = 0;
        if (r < n_rows) {
            const int32_t* drow = dest + r * top_k;
            for (int32_t k = 0; k < top_k; ++k) {
                int32_t d = drow[k];
                if (d < static_cast<int32_t>(n_valid)) {
                    s_dest[tid][nh++] = d;
                }
            }
        }
        s_nhit[tid] = nh;
    }
    __syncthreads();

    const int64_t row = static_cast<int64_t>(blockIdx.y) * 16 + ty;
    const int64_t j0 = (static_cast<int64_t>(blockIdx.x) * 8 + tx) << 3;
    if (row >= n_rows || j0 >= H) return;
    const int32_t nh = s_nhit[ty];
    if (nh == 0) return;

    const Bf16x8 xv = load_bf16x8(tokens + row * H + j0);
    if (nh == 4) {
        store_bf16x8(out + static_cast<int64_t>(s_dest[ty][0]) * H + j0, xv);
        store_bf16x8(out + static_cast<int64_t>(s_dest[ty][1]) * H + j0, xv);
        store_bf16x8(out + static_cast<int64_t>(s_dest[ty][2]) * H + j0, xv);
        store_bf16x8(out + static_cast<int64_t>(s_dest[ty][3]) * H + j0, xv);
    } else {
        for (int32_t i = 0; i < nh; ++i) {
            store_bf16x8(out + static_cast<int64_t>(s_dest[ty][i]) * H + j0, xv);
        }
    }
}

// 7e. 1-row-per-block 16-byte vectorized Bias + GptOss Clamped SwiGLU forward (zero smem, zero sync, 100% sequential)
template <typename BType, bool INTERLEAVED, bool HAS_BIAS, typename EidT>
__global__ void bias_gptoss_glu_fwd_vec_kernel(
    const __nv_bfloat16* __restrict__ gate_or_gu,
    const __nv_bfloat16* __restrict__ up_ptr,
    const BType* __restrict__ bg_or_bgu,
    const BType* __restrict__ bu_ptr,
    const EidT* __restrict__ eids,
    __nv_bfloat16* __restrict__ out,
    int64_t n_rows,
    int64_t M,
    float alpha,
    float limit
) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int64_t eid = HAS_BIAS ? static_cast<int64_t>(eids[row]) : 0;
    const int64_t M8 = M >> 3;

    if constexpr (!INTERLEAVED) {
        const __nv_bfloat16* g_row = gate_or_gu + row * M;
        const __nv_bfloat16* u_row = up_ptr + row * M;
        const BType* bg_row = HAS_BIAS ? (bg_or_bgu + eid * M) : nullptr;
        const BType* bu_row = HAS_BIAS ? (bu_ptr + eid * M) : nullptr;
        __nv_bfloat16* o_row = out + row * M;
        for (int64_t c = threadIdx.x; c < M8; c += blockDim.x) {
            const int64_t j0 = c << 3;
            const Bf16x8 gv = load_bf16x8(g_row + j0);
            const Bf16x8 uv = load_bf16x8(u_row + j0);
            float bg_f[8], bu_f[8];
            if constexpr (HAS_BIAS) {
                load_weight8(bg_row, j0, bg_f);
                load_weight8(bu_row, j0, bu_f);
            }
            Bf16x8 ov;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float g = bf16_to_f(gv.v[k]);
                float u = bf16_to_f(uv.v[k]);
                if constexpr (HAS_BIAS) {
                    g = bf16_to_f(f_to_bf16(g + bg_f[k]));
                    u = bf16_to_f(f_to_bf16(u + bu_f[k]));
                }
                float ga = fminf(g, limit);
                float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
                float s = 1.0f / (1.0f + expf(-ga * alpha));
                ov.v[k] = f_to_bf16(ga * s * ug);
            }
            store_bf16x8(o_row + j0, ov);
        }
    } else {
        const __nv_bfloat16* gu_row = gate_or_gu + row * (2 * M);
        const BType* bgu_row = HAS_BIAS ? (bg_or_bgu + eid * (2 * M)) : nullptr;
        __nv_bfloat16* o_row = out + row * M;
        for (int64_t c = threadIdx.x; c < M8; c += blockDim.x) {
            const int64_t j0 = c << 3;
            const Bf16x8 gu0 = load_bf16x8(gu_row + 2 * j0);
            const Bf16x8 gu1 = load_bf16x8(gu_row + 2 * j0 + 8);
            float b0[8], b1[8];
            if constexpr (HAS_BIAS) {
                load_weight8(bgu_row, 2 * j0, b0);
                load_weight8(bgu_row, 2 * j0 + 8, b1);
            }
            Bf16x8 ov;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float g = bf16_to_f(gu0.v[2 * k]);
                float u = bf16_to_f(gu0.v[2 * k + 1]);
                if constexpr (HAS_BIAS) {
                    g = bf16_to_f(f_to_bf16(g + b0[2 * k]));
                    u = bf16_to_f(f_to_bf16(u + b0[2 * k + 1]));
                }
                float ga = fminf(g, limit);
                float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
                float s = 1.0f / (1.0f + expf(-ga * alpha));
                ov.v[k] = f_to_bf16(ga * s * ug);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float g = bf16_to_f(gu1.v[2 * k]);
                float u = bf16_to_f(gu1.v[2 * k + 1]);
                if constexpr (HAS_BIAS) {
                    g = bf16_to_f(f_to_bf16(g + b1[2 * k]));
                    u = bf16_to_f(f_to_bf16(u + b1[2 * k + 1]));
                }
                float ga = fminf(g, limit);
                float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
                float s = 1.0f / (1.0f + expf(-ga * alpha));
                ov.v[4 + k] = f_to_bf16(ga * s * ug);
            }
            store_bf16x8(o_row + j0, ov);
        }
    }
}

// 7f. Expert-striped cache-line-tiled Bias + GptOss SwiGLU backward WITH FUSED bias-grad accumulation (0 spills)
// Eliminates segment_bias_grad_2 / segment_bias_grad_1(d_gu) completely (saves 18.12 GB/step of HBM reads).
template <typename BType, bool INTERLEAVED, bool HAS_BIAS, bool NEED_BGRAD>
__global__ void __launch_bounds__(256, 4) bias_gptoss_glu_bwd_fused_kernel(
    const __nv_bfloat16* __restrict__ gate_or_gu,
    const __nv_bfloat16* __restrict__ up_ptr,
    const BType* __restrict__ bg_or_bgu,
    const BType* __restrict__ bu_ptr,
    const int32_t* __restrict__ offs,
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dgate_or_dgu,
    __nv_bfloat16* __restrict__ dup_ptr,
    float* __restrict__ p0_out,
    float* __restrict__ p1_out,
    BType* __restrict__ db0_out,
    BType* __restrict__ db1_out,
    int64_t M,
    float alpha,
    float limit
) {
    __shared__ float smem_g[8][64];
    __shared__ float smem_u[8][64];
    __shared__ float s_bg[8][8];
    __shared__ float s_bu[8][8];

    const int32_t e = static_cast<int32_t>(blockIdx.z);
    const int32_t split = static_cast<int32_t>(blockIdx.y);
    const int32_t S_splits = static_cast<int32_t>(gridDim.y);
    const int32_t e_start = (e == 0) ? 0 : offs[e - 1];
    const int32_t e_end = offs[e];
    const int32_t e_cnt = e_end - e_start;
    const int32_t per_split = (e_cnt > 0) ? ((e_cnt + S_splits - 1) / S_splits) : 0;
    const int32_t r_start = e_start + split * per_split;
    const int32_t r_end = (r_start + per_split < e_end) ? (r_start + per_split) : e_end;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 8 + tx;
    const int64_t j0 = (static_cast<int64_t>(blockIdx.x) * 8 + tx) << 3;
    const bool active = (j0 < M) && (r_start < r_end);

    if constexpr (HAS_BIAS) {
        if (tid < 64 && r_start < r_end) {
            const int64_t col = static_cast<int64_t>(blockIdx.x) * 64 + tid;
            if (col < M) {
                if constexpr (!INTERLEAVED) {
                    s_bg[tid & 7][tid >> 3] = load_weight(bg_or_bgu + static_cast<int64_t>(e) * M, col);
                    s_bu[tid & 7][tid >> 3] = load_weight(bu_ptr + static_cast<int64_t>(e) * M, col);
                } else {
                    const BType* bgu_e = bg_or_bgu + static_cast<int64_t>(e) * (2 * M);
                    s_bg[tid & 7][tid >> 3] = load_weight(bgu_e, 2 * col);
                    s_bu[tid & 7][tid >> 3] = load_weight(bgu_e, 2 * col + 1);
                }
            }
        }
        __syncthreads();
    }

    float acc_dg[8], acc_du[8];
    if constexpr (NEED_BGRAD) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc_dg[k] = 0.0f;
            acc_du[k] = 0.0f;
        }
    }

    if (active) {
        for (int32_t r = r_start + ty; r < r_end; r += 32) {
            const int64_t row = static_cast<int64_t>(r);
            const Bf16x8 dv = load_bf16x8(dout + row * M + j0);
            if constexpr (!INTERLEAVED) {
                const Bf16x8 gv = load_bf16x8(gate_or_gu + row * M + j0);
                const Bf16x8 uv = load_bf16x8(up_ptr + row * M + j0);
                Bf16x8 dgv, duv;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float g = bf16_to_f(gv.v[k]);
                    float u = bf16_to_f(uv.v[k]);
                    if constexpr (HAS_BIAS) {
                        g = bf16_to_f(f_to_bf16(g + s_bg[k][tx]));
                        u = bf16_to_f(f_to_bf16(u + s_bu[k][tx]));
                    }
                    float d = bf16_to_f(dv.v[k]);
                    float ga = fminf(g, limit);
                    float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
                    float s = 1.0f / (1.0f + expf(-ga * alpha));
                    float glu = ga * s;
                    float dglu = s + ga * alpha * s * (1.0f - s);
                    __nv_bfloat16 dgb = f_to_bf16((g <= limit) ? (d * ug * dglu) : 0.0f);
                    __nv_bfloat16 dub = f_to_bf16((u >= -limit && u <= limit) ? (d * glu) : 0.0f);
                    dgv.v[k] = dgb;
                    duv.v[k] = dub;
                    if constexpr (NEED_BGRAD) {
                        acc_dg[k] += bf16_to_f(dgb);
                        acc_du[k] += bf16_to_f(dub);
                    }
                }
                store_bf16x8(dgate_or_dgu + row * M + j0, dgv);
                store_bf16x8(dup_ptr + row * M + j0, duv);
            } else {
                const __nv_bfloat16* gu_row = gate_or_gu + row * (2 * M) + 2 * j0;
                const Bf16x8 gu0 = load_bf16x8(gu_row);
                const Bf16x8 gu1 = load_bf16x8(gu_row + 8);
                Bf16x8 dgu0, dgu1;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float g = bf16_to_f(gu0.v[2 * k]);
                    float u = bf16_to_f(gu0.v[2 * k + 1]);
                    if constexpr (HAS_BIAS) {
                        g = bf16_to_f(f_to_bf16(g + s_bg[k][tx]));
                        u = bf16_to_f(f_to_bf16(u + s_bu[k][tx]));
                    }
                    float d = bf16_to_f(dv.v[k]);
                    float ga = fminf(g, limit);
                    float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
                    float s = 1.0f / (1.0f + expf(-ga * alpha));
                    float glu = ga * s;
                    float dglu = s + ga * alpha * s * (1.0f - s);
                    __nv_bfloat16 dgb = f_to_bf16((g <= limit) ? (d * ug * dglu) : 0.0f);
                    __nv_bfloat16 dub = f_to_bf16((u >= -limit && u <= limit) ? (d * glu) : 0.0f);
                    dgu0.v[2 * k] = dgb;
                    dgu0.v[2 * k + 1] = dub;
                    if constexpr (NEED_BGRAD) {
                        acc_dg[k] += bf16_to_f(dgb);
                        acc_du[k] += bf16_to_f(dub);
                    }
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float g = bf16_to_f(gu1.v[2 * k]);
                    float u = bf16_to_f(gu1.v[2 * k + 1]);
                    if constexpr (HAS_BIAS) {
                        g = bf16_to_f(f_to_bf16(g + s_bg[4 + k][tx]));
                        u = bf16_to_f(f_to_bf16(u + s_bu[4 + k][tx]));
                    }
                    float d = bf16_to_f(dv.v[4 + k]);
                    float ga = fminf(g, limit);
                    float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
                    float s = 1.0f / (1.0f + expf(-ga * alpha));
                    float glu = ga * s;
                    float dglu = s + ga * alpha * s * (1.0f - s);
                    __nv_bfloat16 dgb = f_to_bf16((g <= limit) ? (d * ug * dglu) : 0.0f);
                    __nv_bfloat16 dub = f_to_bf16((u >= -limit && u <= limit) ? (d * glu) : 0.0f);
                    dgu1.v[2 * k] = dgb;
                    dgu1.v[2 * k + 1] = dub;
                    if constexpr (NEED_BGRAD) {
                        acc_dg[4 + k] += bf16_to_f(dgb);
                        acc_du[4 + k] += bf16_to_f(dub);
                    }
                }
                __nv_bfloat16* dgu_row = dgate_or_dgu + row * (2 * M) + 2 * j0;
                store_bf16x8(dgu_row, dgu0);
                store_bf16x8(dgu_row + 8, dgu1);
            }
        }
    }

    if constexpr (NEED_BGRAD) {
        // Reduce 4 row-lanes within each warp (ty strides by 16 and 8 lanes in linear_tid = ty * 8 + tx).
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc_dg[k] += __shfl_down_sync(0xffffffffu, acc_dg[k], 16);
            acc_dg[k] += __shfl_down_sync(0xffffffffu, acc_dg[k], 8);
            acc_du[k] += __shfl_down_sync(0xffffffffu, acc_du[k], 16);
            acc_du[k] += __shfl_down_sync(0xffffffffu, acc_du[k], 8);
        }
        const int wid = ty >> 2;
        if ((ty & 3) == 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                smem_g[wid][tx * 8 + k] = acc_dg[k];
                smem_u[wid][tx * 8 + k] = acc_du[k];
            }
        }
        __syncthreads();
        if (tid < 64) {
            const int64_t col = static_cast<int64_t>(blockIdx.x) * 64 + tid;
            if (col < M) {
                float sg = 0.0f, su = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    sg += smem_g[w][tid];
                    su += smem_u[w][tid];
                }
                if (S_splits == 1) {
                    if constexpr (!INTERLEAVED) {
                        store_weight(db0_out, static_cast<int64_t>(e) * M + col, sg);
                        store_weight(db1_out, static_cast<int64_t>(e) * M + col, su);
                    } else {
                        const int64_t base = static_cast<int64_t>(e) * (2 * M) + 2 * col;
                        store_weight(db0_out, base, sg);
                        store_weight(db0_out, base + 1, su);
                    }
                } else {
                    const int64_t ps = static_cast<int64_t>(e) * S_splits + split;
                    if constexpr (!INTERLEAVED) {
                        p0_out[ps * M + col] = sg;
                        p1_out[ps * M + col] = su;
                    } else {
                        const int64_t base = ps * (2 * M) + 2 * col;
                        p0_out[base] = sg;
                        p0_out[base + 1] = su;
                    }
                }
            }
        }
    }
}

template <typename BType>
__global__ void reduce_bias_partials_1_kernel(
    const float* __restrict__ partials,
    BType* __restrict__ db,
    int32_t S_splits,
    int64_t C
) {
    const int32_t e = static_cast<int32_t>(blockIdx.y);
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= C) return;
    const float* base = partials + static_cast<int64_t>(e) * S_splits * C + col;
    float acc = 0.0f;
    for (int32_t s = 0; s < S_splits; ++s) {
        acc += base[static_cast<int64_t>(s) * C];
    }
    store_weight(db, static_cast<int64_t>(e) * C + col, acc);
}

template <typename BType>
__global__ void reduce_bias_partials_2_kernel(
    const float* __restrict__ p0,
    const float* __restrict__ p1,
    BType* __restrict__ db0,
    BType* __restrict__ db1,
    int32_t S_splits,
    int64_t C
) {
    const int32_t e = static_cast<int32_t>(blockIdx.y);
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= C) return;
    const int64_t e_off = static_cast<int64_t>(e) * S_splits * C + col;
    float a0 = 0.0f, a1 = 0.0f;
    for (int32_t s = 0; s < S_splits; ++s) {
        const int64_t off = e_off + static_cast<int64_t>(s) * C;
        a0 += p0[off];
        a1 += p1[off];
    }
    const int64_t out_off = static_cast<int64_t>(e) * C + col;
    store_weight(db0, out_off, a0);
    store_weight(db1, out_off, a1);
}

// 7g. Zero-spill 16-byte Bias + Weighted Unpermute forward (shared metadata -> 0B stack frame, concurrent loads)
template <typename BType, bool HAS_RESIDUAL, bool HAS_BIAS, typename EidT, typename MapIdxT>
__global__ void bias_weighted_unpermute_fwd_vec_kernel(
    const __nv_bfloat16* __restrict__ down_raw,
    const BType* __restrict__ down_bias,
    const EidT* __restrict__ eids,
    const float* __restrict__ sorted_weights,
    const MapIdxT* __restrict__ inv_map,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int32_t top_k
) {
    __shared__ int64_t s_rows[16][16];
    __shared__ int64_t s_eids[16][16];
    __shared__ float s_w[16][16];
    __shared__ int32_t s_nhit[16];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 8 + tx;
    if (tid < 16) {
        const int64_t r = static_cast<int64_t>(blockIdx.y) * 16 + tid;
        int32_t nh = 0;
        if (r < n_rows) {
            for (int32_t k = 0; k < top_k; ++k) {
                int64_t j = static_cast<int64_t>(inv_map[r * top_k + k]);
                if (j < n_valid) {
                    s_rows[tid][nh] = j;
                    s_eids[tid][nh] = HAS_BIAS ? static_cast<int64_t>(eids[j]) : 0;
                    s_w[tid][nh] = bf16_to_f(f_to_bf16(sorted_weights[j]));
                    ++nh;
                }
            }
        }
        s_nhit[tid] = nh;
    }
    __syncthreads();

    const int64_t row = static_cast<int64_t>(blockIdx.y) * 16 + ty;
    const int64_t j0 = (static_cast<int64_t>(blockIdx.x) * 8 + tx) << 3;
    if (row >= n_rows || j0 >= H) return;

    const int32_t n_hit = s_nhit[ty];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto accum_one = [&](const Bf16x8& dv, int64_t eid, float w) {
        if constexpr (HAS_BIAS) {
            float bf[8];
            load_weight8(down_bias + eid * H, j0, bf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = bf16_to_f(f_to_bf16(bf16_to_f(dv.v[k]) + bf[k]));
                acc[k] += v * w;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] += bf16_to_f(dv.v[k]) * w;
            }
        }
    };

    if (n_hit == 4) {
        const Bf16x8 d0 = load_bf16x8(down_raw + s_rows[ty][0] * H + j0);
        const Bf16x8 d1 = load_bf16x8(down_raw + s_rows[ty][1] * H + j0);
        const Bf16x8 d2 = load_bf16x8(down_raw + s_rows[ty][2] * H + j0);
        const Bf16x8 d3 = load_bf16x8(down_raw + s_rows[ty][3] * H + j0);
        accum_one(d0, s_eids[ty][0], s_w[ty][0]);
        accum_one(d1, s_eids[ty][1], s_w[ty][1]);
        accum_one(d2, s_eids[ty][2], s_w[ty][2]);
        accum_one(d3, s_eids[ty][3], s_w[ty][3]);
    } else if (n_hit == 2) {
        const Bf16x8 d0 = load_bf16x8(down_raw + s_rows[ty][0] * H + j0);
        const Bf16x8 d1 = load_bf16x8(down_raw + s_rows[ty][1] * H + j0);
        accum_one(d0, s_eids[ty][0], s_w[ty][0]);
        accum_one(d1, s_eids[ty][1], s_w[ty][1]);
    } else if (n_hit == 3) {
        const Bf16x8 d0 = load_bf16x8(down_raw + s_rows[ty][0] * H + j0);
        const Bf16x8 d1 = load_bf16x8(down_raw + s_rows[ty][1] * H + j0);
        const Bf16x8 d2 = load_bf16x8(down_raw + s_rows[ty][2] * H + j0);
        accum_one(d0, s_eids[ty][0], s_w[ty][0]);
        accum_one(d1, s_eids[ty][1], s_w[ty][1]);
        accum_one(d2, s_eids[ty][2], s_w[ty][2]);
    } else {
        for (int32_t i = 0; i < n_hit; ++i) {
            const Bf16x8 dv = load_bf16x8(down_raw + s_rows[ty][i] * H + j0);
            accum_one(dv, s_eids[ty][i], s_w[ty][i]);
        }
    }

    Bf16x8 ov;
    if constexpr (HAS_RESIDUAL) {
        const Bf16x8 rv = load_bf16x8(residual + row * H + j0);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ov.v[k] = f_to_bf16(bf16_to_f(rv.v[k]) + bf16_to_f(f_to_bf16(acc[k])));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ov.v[k] = f_to_bf16(acc[k]);
        }
    }
    store_bf16x8(out + row * H + j0, ov);
}

// 7h. Zero-spill 16-byte Gather-Reduce backward (shared metadata -> 0B stack frame, concurrent loads)
template <bool TWO_SRC, typename MapIdxT>
__global__ void gather_reduce_bwd_vec_kernel(
    const __nv_bfloat16* __restrict__ src0,
    const __nv_bfloat16* __restrict__ src1,
    const MapIdxT* __restrict__ inv_map,
    __nv_bfloat16* __restrict__ out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int32_t top_k
) {
    __shared__ int64_t s_rows[16][16];
    __shared__ int32_t s_nhit[16];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 8 + tx;
    if (tid < 16) {
        const int64_t r = static_cast<int64_t>(blockIdx.y) * 16 + tid;
        int32_t nh = 0;
        if (r < n_rows) {
            for (int32_t k = 0; k < top_k; ++k) {
                int64_t j = static_cast<int64_t>(inv_map[r * top_k + k]);
                if (j < n_valid) {
                    s_rows[tid][nh++] = j;
                }
            }
        }
        s_nhit[tid] = nh;
    }
    __syncthreads();

    const int64_t row = static_cast<int64_t>(blockIdx.y) * 16 + ty;
    const int64_t j0 = (static_cast<int64_t>(blockIdx.x) * 8 + tx) << 3;
    if (row >= n_rows || j0 >= H) return;

    const int32_t n_hit = s_nhit[ty];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int32_t i = 0; i < n_hit; ++i) {
        const int64_t off = s_rows[ty][i] * H + j0;
        const Bf16x8 v0 = load_bf16x8(src0 + off);
        if constexpr (TWO_SRC) {
            const Bf16x8 v1 = load_bf16x8(src1 + off);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] += bf16_to_f(f_to_bf16(bf16_to_f(v0.v[k]) + bf16_to_f(v1.v[k])));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] += bf16_to_f(v0.v[k]);
            }
        }
    }

    Bf16x8 ov;
    #pragma unroll
    for (int k = 0; k < 8; ++k) ov.v[k] = f_to_bf16(acc[k]);
    store_bf16x8(out + row * H + j0, ov);
}

// 7i. Token-driven Bias + Weighted Unpermute backward with FUSED d_down_bias + FUSED d_weights (E <= 4, H <= 3072)
// Reads grad_out[tok] ONCE (-6.8 GB/step), eliminates segment_bias_grad_1 (-9.06 GB/step) and scatter_weight_grad.
template <typename BType, bool HAS_BIAS, bool NEED_WGRAD, bool NEED_BD, bool USE_ATOMIC_BD>
__global__ void __launch_bounds__(384, 2) bias_weighted_unpermute_bwd_fused_tok_kernel(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ down_raw,
    const BType* __restrict__ down_bias,
    const int64_t* __restrict__ eids,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ dest,
    __nv_bfloat16* __restrict__ d_down_raw,
    float* __restrict__ d_weights_out,
    float* __restrict__ bd_out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int64_t grad_stride,
    int32_t E,
    int32_t top_k
) {
    __shared__ int32_t s_dest[8];
    __shared__ int32_t s_eid[8];
    __shared__ float s_w[8];
    __shared__ float s_reduce[8][12];

    const int tx = threadIdx.x;
    const int lane = tx & 31;
    const int wid = tx >> 5;
    const int nwarps = blockDim.x >> 5;
    const int64_t H8 = H >> 3;
    const bool active = (tx < H8);
    const int64_t j0 = static_cast<int64_t>(tx) << 3;

    float acc0[8], acc1[8], acc2[8], acc3[8];
    if constexpr (NEED_BD) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            acc0[c] = 0.0f;
            acc1[c] = 0.0f;
            acc2[c] = 0.0f;
            acc3[c] = 0.0f;
        }
    }

    auto accum_bd = [&](int32_t eid, const Bf16x8& ddv) {
        if constexpr (NEED_BD) {
            if (eid == 0) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc0[c] += bf16_to_f(ddv.v[c]);
            } else if (eid == 1) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc1[c] += bf16_to_f(ddv.v[c]);
            } else if (eid == 2) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc2[c] += bf16_to_f(ddv.v[c]);
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc3[c] += bf16_to_f(ddv.v[c]);
            }
        }
    };

    for (int64_t tok = blockIdx.x; tok < n_rows; tok += gridDim.x) {
        if (tx < top_k) {
            int32_t d = dest[tok * top_k + tx];
            if (d < static_cast<int32_t>(n_valid)) {
                s_dest[tx] = d;
                s_w[tx] = bf16_to_f(f_to_bf16(sorted_weights[d]));
                s_eid[tx] = (HAS_BIAS || NEED_BD) ? static_cast<int32_t>(eids[d]) : 0;
            } else {
                s_dest[tx] = -1;
                s_w[tx] = 0.0f;
                s_eid[tx] = 0;
            }
        }
        __syncthreads();

        Bf16x8 gv;
        if (active) {
            gv = load_bf16x8(grad_out + tok * grad_stride + j0);
        }

        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t d = s_dest[k];
            float dot = 0.0f;
            if (d >= 0 && active) {
                const float w = s_w[k];
                const int32_t eid = s_eid[k];
                Bf16x8 yv;
                if constexpr (NEED_WGRAD) {
                    yv = load_bf16x8(down_raw + static_cast<int64_t>(d) * H + j0);
                }
                Bf16x8 ddv;
                #pragma unroll
                for (int c = 0; c < 8; ++c) ddv.v[c] = f_to_bf16(bf16_to_f(gv.v[c]) * w);
                store_bf16x8(d_down_raw + static_cast<int64_t>(d) * H + j0, ddv);
                accum_bd(eid, ddv);
                if constexpr (NEED_WGRAD) {
                    if constexpr (HAS_BIAS) {
                        float bf[8];
                        load_weight8(down_bias + static_cast<int64_t>(eid) * H, j0, bf);
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            float y = bf16_to_f(f_to_bf16(bf16_to_f(yv.v[c]) + bf[c]));
                            dot += bf16_to_f(gv.v[c]) * y;
                        }
                    } else {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) dot += bf16_to_f(gv.v[c]) * bf16_to_f(yv.v[c]);
                    }
                }
            }
            if constexpr (NEED_WGRAD) {
                if (d >= 0) {
                    dot = warp_reduce_sum(dot);
                    if (lane == 0) s_reduce[k][wid] = dot;
                }
            }
        }

        if constexpr (NEED_WGRAD) {
            __syncthreads();
            if (tx < top_k) {
                float total = 0.0f;
                if (s_dest[tx] >= 0) {
                    for (int w = 0; w < nwarps; ++w) total += s_reduce[tx][w];
                }
                d_weights_out[tok * top_k + tx] = total;
            }
        } else {
            __syncthreads();
        }
    }

    if constexpr (NEED_BD) {
        if (active) {
            auto flush_e = [&](int32_t e, const float acc[8]) {
                if (e >= E) return;
                if constexpr (USE_ATOMIC_BD) {
                    float* dst = bd_out + static_cast<int64_t>(e) * H + j0;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) atomicAdd(dst + c, acc[c]);
                } else {
                    float* dst = bd_out + (static_cast<int64_t>(e) * gridDim.x + blockIdx.x) * H + j0;
                    store_f32x8(dst, acc);
                }
            };
            flush_e(0, acc0);
            flush_e(1, acc1);
            flush_e(2, acc2);
            flush_e(3, acc3);
        }
    }
}

// 7j. Expert-striped Bias + Weighted Unpermute backward with FUSED d_down_bias (general E > 4 or H > 3072, H <= 4096)
template <typename BType, bool HAS_BIAS, bool NEED_WGRAD, bool NEED_BD>
__global__ void __launch_bounds__(256, 4) bias_weighted_unpermute_bwd_striped_kernel(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ down_raw,
    const BType* __restrict__ down_bias,
    const int32_t* __restrict__ offs,
    const float* __restrict__ sorted_weights,
    const int64_t* __restrict__ sorted_token_idx,
    __nv_bfloat16* __restrict__ d_down_raw,
    float* __restrict__ d_sorted_weights,
    float* __restrict__ p_bd,
    BType* __restrict__ db_out,
    int64_t H,
    int64_t grad_stride
) {
    __shared__ float s_reduce[32];
    const int32_t e = static_cast<int32_t>(blockIdx.y);
    const int32_t split = static_cast<int32_t>(blockIdx.x);
    const int32_t S_splits = static_cast<int32_t>(gridDim.x);
    const int32_t e_start = (e == 0) ? 0 : offs[e - 1];
    const int32_t e_end = offs[e];
    const int32_t e_cnt = e_end - e_start;
    const int32_t per_split = (e_cnt > 0) ? ((e_cnt + S_splits - 1) / S_splits) : 0;
    const int32_t r_start = e_start + split * per_split;
    const int32_t r_end = (r_start + per_split < e_end) ? (r_start + per_split) : e_end;

    const int64_t H8 = H >> 3;
    const int64_t c0 = threadIdx.x;
    const int64_t c1 = threadIdx.x + 256;
    const bool has0 = (c0 < H8);
    const bool has1 = (c1 < H8);
    const int64_t j0 = c0 << 3;
    const int64_t j1 = c1 << 3;

    float b0[8], b1[8];
    if constexpr (HAS_BIAS && NEED_WGRAD) {
        if (r_start < r_end) {
            const BType* db_e = down_bias + static_cast<int64_t>(e) * H;
            if (has0) load_weight8(db_e, j0, b0);
            if (has1) load_weight8(db_e, j1, b1);
        }
    }
    float acc0[8], acc1[8];
    if constexpr (NEED_BD) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
    }

    for (int32_t r = r_start; r < r_end; ++r) {
        const int64_t row = static_cast<int64_t>(r);
        const int64_t tok = sorted_token_idx[row];
        const float w = bf16_to_f(f_to_bf16(sorted_weights[row]));
        const __nv_bfloat16* go_row = grad_out + tok * grad_stride;
        const __nv_bfloat16* dr_row = NEED_WGRAD ? (down_raw + row * H) : nullptr;
        __nv_bfloat16* dd_row = d_down_raw + row * H;

        float dot = 0.0f;
        if (has0) {
            const Bf16x8 gv = load_bf16x8(go_row + j0);
            Bf16x8 yv;
            if constexpr (NEED_WGRAD) yv = load_bf16x8(dr_row + j0);
            Bf16x8 ddv;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float g = bf16_to_f(gv.v[k]);
                __nv_bfloat16 db = f_to_bf16(g * w);
                ddv.v[k] = db;
                if constexpr (NEED_BD) acc0[k] += bf16_to_f(db);
                if constexpr (NEED_WGRAD) {
                    float y = bf16_to_f(yv.v[k]);
                    if constexpr (HAS_BIAS) y = bf16_to_f(f_to_bf16(y + b0[k]));
                    dot += g * y;
                }
            }
            store_bf16x8(dd_row + j0, ddv);
        }
        if (has1) {
            const Bf16x8 gv = load_bf16x8(go_row + j1);
            Bf16x8 yv;
            if constexpr (NEED_WGRAD) yv = load_bf16x8(dr_row + j1);
            Bf16x8 ddv;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float g = bf16_to_f(gv.v[k]);
                __nv_bfloat16 db = f_to_bf16(g * w);
                ddv.v[k] = db;
                if constexpr (NEED_BD) acc1[k] += bf16_to_f(db);
                if constexpr (NEED_WGRAD) {
                    float y = bf16_to_f(yv.v[k]);
                    if constexpr (HAS_BIAS) y = bf16_to_f(f_to_bf16(y + b1[k]));
                    dot += g * y;
                }
            }
            store_bf16x8(dd_row + j1, ddv);
        }
        if constexpr (NEED_WGRAD) {
            float total = block_reduce_sum(dot, s_reduce);
            if (threadIdx.x == 0) d_sorted_weights[row] = total;
        }
    }

    if constexpr (NEED_BD) {
        if (S_splits == 1) {
            const int64_t base = static_cast<int64_t>(e) * H;
            if (has0) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) store_weight(db_out, base + j0 + k, acc0[k]);
            }
            if (has1) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) store_weight(db_out, base + j1 + k, acc1[k]);
            }
        } else {
            float* dst = p_bd + (static_cast<int64_t>(e) * S_splits + split) * H;
            if (has0) store_f32x8(dst + j0, acc0);
            if (has1) store_f32x8(dst + j1, acc1);
        }
    }
}

// ============================================================================
// 8. I-279 Memory-Trimming, Adjoint MoE & 1x128 FP8 Saved Activations Kernels
// ============================================================================

// 8a. Bit-exact RMSNorm recomputation from saved (x, w, rstd) -> normed
template <typename WType>
__global__ void rmsnorm_recomp_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const WType* __restrict__ w,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ y,
    int64_t T,
    int64_t H
) {
    const int64_t row = blockIdx.x;
    if (row >= T) return;
    const float r = rstd[row];
    const int64_t H8 = H >> 3;
    const __nv_bfloat16* x_row = x + row * H;
    __nv_bfloat16* y_row = y + row * H;
    for (int64_t c = threadIdx.x; c < H8; c += blockDim.x) {
        const int64_t j0 = c << 3;
        const Bf16x8 xv = load_bf16x8(x_row + j0);
        float wf[8];
        load_weight8(w, j0, wf);
        Bf16x8 yv;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            yv.v[k] = f_to_bf16(bf16_to_f(xv.v[k]) * r * wf[k]);
        }
        store_bf16x8(y_row + j0, yv);
    }
}

template <typename WType>
__global__ void rmsnorm_recomp_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    const WType* __restrict__ w,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ y,
    int64_t T,
    int64_t H
) {
    const int64_t row = blockIdx.x;
    if (row >= T) return;
    const float r = rstd[row];
    const __nv_bfloat16* x_row = x + row * H;
    __nv_bfloat16* y_row = y + row * H;
    for (int64_t j = threadIdx.x; j < H; j += blockDim.x) {
        y_row[j] = f_to_bf16(bf16_to_f(x_row[j]) * r * load_weight(w, j));
    }
}

// 8b. Fused MoE Gather/Scatter Permute + Zero-Extra-Launch 1x128 FP8 E4M3 Quantization
template <typename TokIdxT>
__global__ void moe_gather_permute_fp8_kernel(
    const __nv_bfloat16* __restrict__ tokens,
    const TokIdxT* __restrict__ sorted_token_idx,
    __nv_bfloat16* __restrict__ out_bf16,
    __nv_fp8_storage_t* __restrict__ out_q,
    float* __restrict__ out_scales,
    int64_t n_valid,
    int64_t H
) {
    const int64_t row = blockIdx.x;
    if (row >= n_valid) return;
    const int64_t src_row = static_cast<int64_t>(sorted_token_idx[row]);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int64_t n_blk = (H + 127) >> 7;
    const bool aligned4_h = ((H & 3) == 0) && aligned8(tokens) && aligned8(out_bf16) && aligned4(out_q);

    const __nv_bfloat16* src = tokens + src_row * H;
    __nv_bfloat16* dst_b = out_bf16 + row * H;
    __nv_fp8_storage_t* dst_q = out_q + row * H;
    float* dst_s = out_scales + row * n_blk;

    for (int64_t blk = wid; blk < n_blk; blk += n_warps) {
        const int64_t base = (blk << 7) + (lane << 2);
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        float amax = 0.0f;
        if (aligned4_h && base + 4 <= H) {
            uint2 xv = __ldg(reinterpret_cast<const uint2*>(src + base));
            *reinterpret_cast<uint2*>(dst_b + base) = xv;
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[k] = bf16_to_f(xb[k]);
                amax = fmaxf(amax, fabsf(x[k]));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t col = base + k;
                if (col < H) {
                    __nv_bfloat16 b = src[col];
                    dst_b[col] = b;
                    x[k] = bf16_to_f(b);
                    amax = fmaxf(amax, fabsf(x[k]));
                }
            }
        }
        const float sc = fmaxf(warp_reduce_max(amax) * (1.0f / FP8_E4M3_MAX), FP8_SCALE_EPS);
        const float inv_s = 1.0f / sc;
        if (lane == 0) dst_s[blk] = sc;
        if (aligned4_h && base + 4 <= H) {
            uint32_t q4 = f4_to_fp8x4_e4m3(x[0] * inv_s, x[1] * inv_s, x[2] * inv_s, x[3] * inv_s);
            __stcs(reinterpret_cast<uint32_t*>(dst_q + base), q4);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t col = base + k;
                if (col < H) dst_q[col] = f_to_fp8_e4m3(x[k] * inv_s);
            }
        }
    }
}

// Token-driven scatter permute + 1x128 FP8 quant (reads and quantizes each token ONCE, scatters to top_k slots)
__global__ void moe_scatter_permute_fp8_kernel(
    const __nv_bfloat16* __restrict__ tokens,
    const int32_t* __restrict__ dest,
    __nv_bfloat16* __restrict__ out_bf16,
    __nv_fp8_storage_t* __restrict__ out_q,
    float* __restrict__ out_scales,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int32_t top_k
) {
    __shared__ int32_t s_dest[16];
    __shared__ int32_t s_nh;
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    if (threadIdx.x == 0) {
        int32_t nh = 0;
        const int32_t* drow = dest + row * top_k;
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t d = drow[k];
            if (d < static_cast<int32_t>(n_valid)) s_dest[nh++] = d;
        }
        s_nh = nh;
    }
    __syncthreads();
    const int32_t nh = s_nh;
    if (nh == 0) return;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int64_t n_blk = (H + 127) >> 7;
    const __nv_bfloat16* src = tokens + row * H;

    for (int64_t blk = wid; blk < n_blk; blk += n_warps) {
        const int64_t base = (blk << 7) + (lane << 2);
        const bool in_bounds = (base + 4 <= H);
        uint2 xv = in_bounds ? __ldg(reinterpret_cast<const uint2*>(src + base)) : make_uint2(0, 0);
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        float amax = 0.0f;
        if (in_bounds) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[k] = bf16_to_f(xb[k]);
                amax = fmaxf(amax, fabsf(x[k]));
            }
        }
        const float sc = fmaxf(warp_reduce_max(amax) * (1.0f / FP8_E4M3_MAX), FP8_SCALE_EPS);
        const float inv_s = 1.0f / sc;
        const uint32_t q4 = in_bounds ? f4_to_fp8x4_e4m3(x[0] * inv_s, x[1] * inv_s, x[2] * inv_s, x[3] * inv_s) : 0u;
        for (int32_t i = 0; i < nh; ++i) {
            const int64_t d = static_cast<int64_t>(s_dest[i]);
            if (lane == 0) out_scales[d * n_blk + blk] = sc;
            if (in_bounds) {
                *reinterpret_cast<uint2*>(out_bf16 + d * H + base) = xv;
                __stcs(reinterpret_cast<uint32_t*>(out_q + d * H + base), q4);
            }
        }
    }
}

// 8c. Vectorized 1x128 FP8 E4M3 -> BF16 dequantization (1-layer transient sorted_tokens in backward)
__global__ void dequant_1x128_fp8_to_bf16_kernel(
    const __nv_fp8_storage_t* __restrict__ src_q,
    const float* __restrict__ src_scales,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t n_rows,
    int64_t H
) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int64_t n_blk = (H + 127) >> 7;
    const bool aligned4_h = ((H & 3) == 0) && aligned4(src_q) && aligned8(dst_bf16);

    const __nv_fp8_storage_t* q_row = src_q + row * H;
    const float* s_row = src_scales + row * n_blk;
    __nv_bfloat16* d_row = dst_bf16 + row * H;

    for (int64_t blk = wid; blk < n_blk; blk += n_warps) {
        const float sc = s_row[blk];
        const int64_t base = (blk << 7) + (lane << 2);
        if (aligned4_h && base + 4 <= H) {
            uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(q_row + base));
            float vals[4];
            fp8x4_e4m3_to_f4(q4, vals);
            uint2 bv;
            __nv_bfloat16* bb = reinterpret_cast<__nv_bfloat16*>(&bv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) bb[k] = f_to_bf16(vals[k] * sc);
            *reinterpret_cast<uint2*>(d_row + base) = bv;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t col = base + k;
                if (col < H) d_row[col] = f_to_bf16(fp8_e4m3_to_f(q_row[col]) * sc);
            }
        }
    }
}

// 8d. Zero-extra-launch Bias + Clamped SwiGLU forward WITH 1x128 FP8 E4M3 saved post-bias (gate, up)
// Computes exact BF16 forward output (0% step-1 drift); outlier-caps clamped tails to +/-1.25*limit so
// block scales stay tight and backward recovers exact clamp masks at threshold 1.125*limit.
template <bool INTERLEAVED, typename EidT>
__global__ void bias_gptoss_glu_fwd_fp8_kernel(
    const __nv_bfloat16* __restrict__ gate_or_gu,
    const __nv_bfloat16* __restrict__ up_ptr,
    const void* __restrict__ bg_or_bgu,
    const void* __restrict__ bu_ptr,
    const EidT* __restrict__ eids,
    __nv_bfloat16* __restrict__ out,
    __nv_fp8_storage_t* __restrict__ gate_q,
    __nv_fp8_storage_t* __restrict__ up_q,
    float* __restrict__ gate_scales,
    float* __restrict__ up_scales,
    int64_t n_rows,
    int64_t M,
    float alpha,
    float limit,
    bool has_bias,
    bool b_fp32
) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int64_t eid = has_bias ? static_cast<int64_t>(eids[row]) : 0;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int64_t n_blk = (M + 127) >> 7;
    const bool aligned4_m = ((M & 3) == 0)
        && aligned8(out) && aligned4(gate_q) && aligned4(up_q)
        && (INTERLEAVED ? aligned16(gate_or_gu) : (aligned8(gate_or_gu) && aligned8(up_ptr)));

    __nv_bfloat16* o_row = out + row * M;
    __nv_fp8_storage_t* gq_row = gate_q + row * M;
    __nv_fp8_storage_t* uq_row = up_q + row * M;
    float* gs_row = gate_scales + row * n_blk;
    float* us_row = up_scales + row * n_blk;
    const float cap_hi = limit * 1.25f;

    for (int64_t blk = wid; blk < n_blk; blk += n_warps) {
        const int64_t base = (blk << 7) + (lane << 2);
        float gs_v[4] = {0.f, 0.f, 0.f, 0.f};
        float us_v[4] = {0.f, 0.f, 0.f, 0.f};
        float g_max = 0.0f;
        float u_max = 0.0f;

        if (aligned4_m && base + 4 <= M) {
            float gf[4], uf[4];
            if constexpr (!INTERLEAVED) {
                uint2 gv = __ldg(reinterpret_cast<const uint2*>(gate_or_gu + row * M + base));
                uint2 uv = __ldg(reinterpret_cast<const uint2*>(up_ptr + row * M + base));
                const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gv);
                const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    gf[k] = bf16_to_f(gb[k]);
                    uf[k] = bf16_to_f(ub[k]);
                    if (has_bias) {
                        gf[k] = bf16_to_f(f_to_bf16(gf[k] + load_weight_dyn(bg_or_bgu, b_fp32, eid * M + base + k)));
                        uf[k] = bf16_to_f(f_to_bf16(uf[k] + load_weight_dyn(bu_ptr, b_fp32, eid * M + base + k)));
                    }
                }
            } else {
                const Bf16x8 guv = load_bf16x8(gate_or_gu + row * (2 * M) + 2 * base);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    gf[k] = bf16_to_f(guv.v[2 * k]);
                    uf[k] = bf16_to_f(guv.v[2 * k + 1]);
                    if (has_bias) {
                        const int64_t boff = eid * (2 * M) + 2 * (base + k);
                        gf[k] = bf16_to_f(f_to_bf16(gf[k] + load_weight_dyn(bg_or_bgu, b_fp32, boff)));
                        uf[k] = bf16_to_f(f_to_bf16(uf[k] + load_weight_dyn(bg_or_bgu, b_fp32, boff + 1)));
                    }
                }
            }
            uint2 ov;
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float g = gf[k];
                float u = uf[k];
                float ga = fminf(g, limit);
                float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
                float s = 1.0f / (1.0f + expf(-ga * alpha));
                ob[k] = f_to_bf16(ga * s * ug);
                float g_sv = (limit > 0.0f && g > limit) ? cap_hi : g;
                float u_sv = u;
                if (limit > 0.0f) {
                    if (u > limit) u_sv = cap_hi;
                    else if (u < -limit) u_sv = -cap_hi;
                }
                gs_v[k] = g_sv;
                us_v[k] = u_sv;
                g_max = fmaxf(g_max, fabsf(g_sv));
                u_max = fmaxf(u_max, fabsf(u_sv));
            }
            *reinterpret_cast<uint2*>(o_row + base) = ov;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t col = base + k;
                if (col < M) {
                    float g, u;
                    if constexpr (!INTERLEAVED) {
                        g = bf16_to_f(gate_or_gu[row * M + col]);
                        u = bf16_to_f(up_ptr[row * M + col]);
                        if (has_bias) {
                            g = bf16_to_f(f_to_bf16(g + load_weight_dyn(bg_or_bgu, b_fp32, eid * M + col)));
                            u = bf16_to_f(f_to_bf16(u + load_weight_dyn(bu_ptr, b_fp32, eid * M + col)));
                        }
                    } else {
                        const int64_t off = row * (2 * M) + 2 * col;
                        g = bf16_to_f(gate_or_gu[off]);
                        u = bf16_to_f(gate_or_gu[off + 1]);
                        if (has_bias) {
                            const int64_t boff = eid * (2 * M) + 2 * col;
                            g = bf16_to_f(f_to_bf16(g + load_weight_dyn(bg_or_bgu, b_fp32, boff)));
                            u = bf16_to_f(f_to_bf16(u + load_weight_dyn(bg_or_bgu, b_fp32, boff + 1)));
                        }
                    }
                    float ga = fminf(g, limit);
                    float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
                    float s = 1.0f / (1.0f + expf(-ga * alpha));
                    o_row[col] = f_to_bf16(ga * s * ug);
                    float g_sv = (limit > 0.0f && g > limit) ? cap_hi : g;
                    float u_sv = u;
                    if (limit > 0.0f) {
                        if (u > limit) u_sv = cap_hi;
                        else if (u < -limit) u_sv = -cap_hi;
                    }
                    gs_v[k] = g_sv;
                    us_v[k] = u_sv;
                    g_max = fmaxf(g_max, fabsf(g_sv));
                    u_max = fmaxf(u_max, fabsf(u_sv));
                }
            }
        }

        const float gs = fmaxf(warp_reduce_max(g_max) * (1.0f / FP8_E4M3_MAX), FP8_SCALE_EPS);
        const float us = fmaxf(warp_reduce_max(u_max) * (1.0f / FP8_E4M3_MAX), FP8_SCALE_EPS);
        const float g_inv = 1.0f / gs;
        const float u_inv = 1.0f / us;
        if (lane == 0) {
            gs_row[blk] = gs;
            us_row[blk] = us;
        }
        if (aligned4_m && base + 4 <= M) {
            uint32_t gq4 = f4_to_fp8x4_e4m3(gs_v[0] * g_inv, gs_v[1] * g_inv, gs_v[2] * g_inv, gs_v[3] * g_inv);
            uint32_t uq4 = f4_to_fp8x4_e4m3(us_v[0] * u_inv, us_v[1] * u_inv, us_v[2] * u_inv, us_v[3] * u_inv);
            __stcs(reinterpret_cast<uint32_t*>(gq_row + base), gq4);
            __stcs(reinterpret_cast<uint32_t*>(uq_row + base), uq4);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t col = base + k;
                if (col < M) {
                    gq_row[col] = f_to_fp8_e4m3(gs_v[k] * g_inv);
                    uq_row[col] = f_to_fp8_e4m3(us_v[k] * u_inv);
                }
            }
        }
    }
}

// 8e. MoE Linear Adjoint Unpermute Backward (ZERO down_raw reads!)
// Produces unweighted g_sorted[d] = grad_out[tok], optional d_w_bias[d] = dot(grad_out[tok], b_down[eid]),
// and optional fused d_down_bias[e] = sum_{d in e} bf16(grad_out[tok] * w_bf16[d]).
template <bool NEED_WGRAD, bool NEED_BD, typename EidT>
__global__ void __launch_bounds__(384, 2) unpermute_bwd_adjoint_tok_kernel(
    const __nv_bfloat16* __restrict__ grad_out,
    const void* __restrict__ down_bias,
    const EidT* __restrict__ eids,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ dest,
    __nv_bfloat16* __restrict__ g_sorted,
    float* __restrict__ d_w_bias,
    float* __restrict__ bd_out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int64_t grad_stride,
    int32_t E,
    int32_t top_k,
    bool has_bias,
    bool b_fp32,
    bool use_atomic_bd
) {
    __shared__ int32_t s_dest[8];
    __shared__ int32_t s_eid[8];
    __shared__ float s_w[8];
    __shared__ float s_reduce[8][12];

    const int tx = threadIdx.x;
    const int lane = tx & 31;
    const int wid = tx >> 5;
    const int nwarps = blockDim.x >> 5;
    const int64_t H8 = H >> 3;
    const bool active = (tx < H8);
    const int64_t j0 = static_cast<int64_t>(tx) << 3;
    const bool need_w_bias = NEED_WGRAD && has_bias;

    float acc0[8], acc1[8], acc2[8], acc3[8];
    if constexpr (NEED_BD) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            acc0[c] = 0.0f;
            acc1[c] = 0.0f;
            acc2[c] = 0.0f;
            acc3[c] = 0.0f;
        }
    }

    auto accum_bd = [&](int32_t eid, const Bf16x8& ddv) {
        if constexpr (NEED_BD) {
            if (eid == 0) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc0[c] += bf16_to_f(ddv.v[c]);
            } else if (eid == 1) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc1[c] += bf16_to_f(ddv.v[c]);
            } else if (eid == 2) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc2[c] += bf16_to_f(ddv.v[c]);
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc3[c] += bf16_to_f(ddv.v[c]);
            }
        }
    };

    for (int64_t tok = blockIdx.x; tok < n_rows; tok += gridDim.x) {
        if (tx < top_k) {
            int32_t d = dest[tok * top_k + tx];
            if (d < static_cast<int32_t>(n_valid)) {
                s_dest[tx] = d;
                s_w[tx] = NEED_BD ? bf16_to_f(f_to_bf16(sorted_weights[d])) : 0.0f;
                s_eid[tx] = (need_w_bias || NEED_BD) ? static_cast<int32_t>(eids[d]) : 0;
            } else {
                s_dest[tx] = -1;
                s_w[tx] = 0.0f;
                s_eid[tx] = 0;
            }
        }
        __syncthreads();

        Bf16x8 gv;
        if (active) {
            gv = load_bf16x8(grad_out + tok * grad_stride + j0);
        }

        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t d = s_dest[k];
            float dot = 0.0f;
            if (d >= 0 && active) {
                store_bf16x8(g_sorted + static_cast<int64_t>(d) * H + j0, gv);
                if constexpr (NEED_BD) {
                    const float w = s_w[k];
                    Bf16x8 ddv;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) ddv.v[c] = f_to_bf16(bf16_to_f(gv.v[c]) * w);
                    accum_bd(s_eid[k], ddv);
                }
                if (need_w_bias) {
                    float bf[8];
                    load_weight8_dyn(down_bias, b_fp32, static_cast<int64_t>(s_eid[k]) * H + j0, bf);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) dot = fmaf(bf16_to_f(gv.v[c]), bf[c], dot);
                }
            }
            if (need_w_bias && d >= 0) {
                dot = warp_reduce_sum(dot);
                if (lane == 0) s_reduce[k][wid] = dot;
            }
        }

        if (need_w_bias) {
            __syncthreads();
            if (tx < top_k) {
                const int32_t d = s_dest[tx];
                if (d >= 0) {
                    float total = 0.0f;
                    for (int w = 0; w < nwarps; ++w) total += s_reduce[tx][w];
                    d_w_bias[d] = total;
                }
            }
        } else {
            __syncthreads();
        }
    }

    if constexpr (NEED_BD) {
        if (active) {
            auto flush_e = [&](int32_t e, const float acc[8]) {
                if (e >= E) return;
                if (use_atomic_bd) {
                    float* dst = bd_out + static_cast<int64_t>(e) * H + j0;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) atomicAdd(dst + c, acc[c]);
                } else {
                    float* dst = bd_out + (static_cast<int64_t>(e) * gridDim.x + blockIdx.x) * H + j0;
                    store_f32x8(dst, acc);
                }
            };
            flush_e(0, acc0);
            flush_e(1, acc1);
            flush_e(2, acc2);
            flush_e(3, acc3);
        }
    }
}

template <typename TokIdxT, typename EidT>
__global__ void unpermute_bwd_adjoint_row_kernel(
    const __nv_bfloat16* __restrict__ grad_out,
    const void* __restrict__ down_bias,
    const EidT* __restrict__ eids,
    const TokIdxT* __restrict__ sorted_token_idx,
    __nv_bfloat16* __restrict__ g_sorted,
    float* __restrict__ d_w_bias,
    int64_t n_valid,
    int64_t H,
    int64_t grad_stride,
    bool need_w_bias,
    bool b_fp32
) {
    __shared__ float s_reduce[32];
    const int64_t row = blockIdx.x;
    if (row >= n_valid) return;
    const int64_t tok = static_cast<int64_t>(sorted_token_idx[row]);
    const int64_t eid = need_w_bias ? static_cast<int64_t>(eids[row]) : 0;
    const __nv_bfloat16* go_row = grad_out + tok * grad_stride;
    __nv_bfloat16* gs_row = g_sorted + row * H;

    float dot = 0.0f;
    for (int64_t col = threadIdx.x; col < H; col += blockDim.x) {
        __nv_bfloat16 g = go_row[col];
        gs_row[col] = g;
        if (need_w_bias) {
            dot = fmaf(bf16_to_f(g), load_weight_dyn(down_bias, b_fp32, eid * H + col), dot);
        }
    }
    if (need_w_bias) {
        float total = block_reduce_sum(dot, s_reduce);
        if (threadIdx.x == 0) d_w_bias[row] = total;
    }
}

template <typename BType>
__global__ void segment_weighted_bias_grad_kernel(
    const __nv_bfloat16* __restrict__ g_sorted,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ offs,
    BType* __restrict__ dbias,
    int32_t E,
    int64_t C
) {
    __shared__ float smem[8][32];
    const int32_t e = blockIdx.y;
    const int col_local = threadIdx.x;
    const int row_tid = threadIdx.y;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * 32 + col_local;

    const int32_t start = (e == 0) ? 0 : offs[e - 1];
    const int32_t end = offs[e];
    float acc = 0.0f;
    if (col < C) {
        for (int32_t r = start + row_tid; r < end; r += 8) {
            float w = bf16_to_f(f_to_bf16(sorted_weights[r]));
            float g = bf16_to_f(g_sorted[static_cast<int64_t>(r) * C + col]);
            acc += bf16_to_f(f_to_bf16(g * w));
        }
    }
    smem[row_tid][col_local] = acc;
    __syncthreads();
    if (row_tid == 0 && col < C) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += smem[i][col_local];
        store_weight(dbias, static_cast<int64_t>(e) * C + col, sum);
    }
}

// 8f. Unified Expert-Striped Adjoint + FP8 GLU Backward (M <= 4096, 0 spills, fused d_sw + w_gated + d_bg/d_bu)
// Covers all 4 combinations: (INTERLEAVED={false,true} x FP8={false,true}), both adjoint and non-adjoint.
template <bool INTERLEAVED, bool FP8>
__global__ void __launch_bounds__(512, 2) gptoss_glu_bwd_striped_kernel(
    const void* __restrict__ g_saved,
    const void* __restrict__ u_saved,
    const float* __restrict__ g_scales,
    const float* __restrict__ u_scales,
    const void* __restrict__ bg_or_bgu,
    const void* __restrict__ bu_ptr,
    const int32_t* __restrict__ offs,
    const __nv_bfloat16* __restrict__ d_in,
    const float* __restrict__ sorted_weights,
    const float* __restrict__ d_w_bias,
    __nv_bfloat16* __restrict__ dgate_or_dgu,
    __nv_bfloat16* __restrict__ dup_ptr,
    __nv_bfloat16* __restrict__ w_gated,
    float* __restrict__ d_sw_out,
    float* __restrict__ p0_out,
    float* __restrict__ p1_out,
    void* __restrict__ db0_out,
    void* __restrict__ db1_out,
    int64_t M,
    float alpha,
    float limit,
    bool adjoint,
    bool has_bias,
    bool b_fp32,
    bool need_wgrad,
    bool need_wd,
    bool need_gu,
    bool need_bgrad
) {
    __shared__ float s_reduce[32];

    const int32_t e = static_cast<int32_t>(blockIdx.y);
    const int32_t split = static_cast<int32_t>(blockIdx.x);
    const int32_t S_splits = static_cast<int32_t>(gridDim.x);
    const int32_t e_start = (e == 0) ? 0 : offs[e - 1];
    const int32_t e_end = offs[e];
    const int32_t e_cnt = e_end - e_start;
    const int32_t per_split = (e_cnt > 0) ? ((e_cnt + S_splits - 1) / S_splits) : 0;
    const int32_t r_start = e_start + split * per_split;
    const int32_t r_end = (r_start + per_split < e_end) ? (r_start + per_split) : e_end;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int64_t n_blk = (M + 127) >> 7;
    const int64_t blk0 = wid;
    const int64_t blk1 = wid + n_warps;
    const bool has_blk0 = (blk0 < n_blk);
    const bool has_blk1 = (blk1 < n_blk);
    const int64_t base0 = (blk0 << 7) + (lane << 2);
    const int64_t base1 = (blk1 << 7) + (lane << 2);
    const bool aligned4_m = ((M & 3) == 0)
        && (FP8 ? (aligned4(g_saved) && aligned4(u_saved))
                : (INTERLEAVED ? aligned16(g_saved) : (aligned8(g_saved) && aligned8(u_saved))))
        && (d_in == nullptr || aligned8(d_in))
        && (!(adjoint && need_wd) || aligned8(w_gated))
        && (!need_gu || (INTERLEAVED ? aligned16(dgate_or_dgu) : (aligned8(dgate_or_dgu) && aligned8(dup_ptr))));
    const float clamp_thresh = (limit > 0.0f) ? (limit * 1.125f) : limit;

    float bg_r[8], bu_r[8];
    if constexpr (!FP8) {
        if (has_bias && r_start < r_end) {
            auto load_b4 = [&](int64_t base, int dst_off) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int64_t col = base + k;
                    if (col < M) {
                        if constexpr (!INTERLEAVED) {
                            bg_r[dst_off + k] = load_weight_dyn(bg_or_bgu, b_fp32, static_cast<int64_t>(e) * M + col);
                            bu_r[dst_off + k] = load_weight_dyn(bu_ptr, b_fp32, static_cast<int64_t>(e) * M + col);
                        } else {
                            const int64_t boff = static_cast<int64_t>(e) * (2 * M) + 2 * col;
                            bg_r[dst_off + k] = load_weight_dyn(bg_or_bgu, b_fp32, boff);
                            bu_r[dst_off + k] = load_weight_dyn(bg_or_bgu, b_fp32, boff + 1);
                        }
                    } else {
                        bg_r[dst_off + k] = 0.0f;
                        bu_r[dst_off + k] = 0.0f;
                    }
                }
            };
            if (has_blk0) load_b4(base0, 0);
            if (has_blk1) load_b4(base1, 4);
        }
    }

    float acc_dg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_du[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto process_chunk = [&](int64_t row, int64_t blk, int64_t base, int reg_off, float w, float& dot) {
        float gf[4], uf[4], df[4];
        const bool full4 = aligned4_m && (base + 4 <= M);
        if (full4) {
            if constexpr (FP8) {
                const float gs = g_scales[row * n_blk + blk];
                const float us = u_scales[row * n_blk + blk];
                const auto* gq_p = reinterpret_cast<const __nv_fp8_storage_t*>(g_saved) + row * M + base;
                const auto* uq_p = reinterpret_cast<const __nv_fp8_storage_t*>(u_saved) + row * M + base;
                fp8x4_e4m3_to_f4(__ldg(reinterpret_cast<const uint32_t*>(gq_p)), gf);
                fp8x4_e4m3_to_f4(__ldg(reinterpret_cast<const uint32_t*>(uq_p)), uf);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    gf[k] *= gs;
                    uf[k] *= us;
                }
            } else if constexpr (!INTERLEAVED) {
                const auto* g_p = reinterpret_cast<const __nv_bfloat16*>(g_saved) + row * M + base;
                const auto* u_p = reinterpret_cast<const __nv_bfloat16*>(u_saved) + row * M + base;
                uint2 gv = __ldg(reinterpret_cast<const uint2*>(g_p));
                uint2 uv = __ldg(reinterpret_cast<const uint2*>(u_p));
                const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gv);
                const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    gf[k] = bf16_to_f(gb[k]);
                    uf[k] = bf16_to_f(ub[k]);
                    if (has_bias) {
                        gf[k] = bf16_to_f(f_to_bf16(gf[k] + bg_r[reg_off + k]));
                        uf[k] = bf16_to_f(f_to_bf16(uf[k] + bu_r[reg_off + k]));
                    }
                }
            } else {
                const auto* gu_p = reinterpret_cast<const __nv_bfloat16*>(g_saved) + row * (2 * M) + 2 * base;
                Bf16x8 guv;
                if (aligned16(gu_p)) {
                    guv = load_bf16x8(gu_p);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) guv.v[k] = gu_p[k];
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    gf[k] = bf16_to_f(guv.v[2 * k]);
                    uf[k] = bf16_to_f(guv.v[2 * k + 1]);
                    if (has_bias) {
                        gf[k] = bf16_to_f(f_to_bf16(gf[k] + bg_r[reg_off + k]));
                        uf[k] = bf16_to_f(f_to_bf16(uf[k] + bu_r[reg_off + k]));
                    }
                }
            }

            if (d_in != nullptr) {
                uint2 dv = __ldg(reinterpret_cast<const uint2*>(d_in + row * M + base));
                const __nv_bfloat16* db = reinterpret_cast<const __nv_bfloat16*>(&dv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) df[k] = bf16_to_f(db[k]);
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) df[k] = 0.0f;
            }

            uint2 wgv;
            __nv_bfloat16* wgb = reinterpret_cast<__nv_bfloat16*>(&wgv);
            __nv_bfloat16 dgb_arr[4], dub_arr[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float g = gf[k];
                const float u = uf[k];
                const float ga = fminf(g, limit);
                const float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
                const float s = 1.0f / (1.0f + expf(-ga * alpha));
                const float glu = ga * s;
                if (adjoint && (need_wgrad || need_wd)) {
                    const float act_f = bf16_to_f(f_to_bf16(glu * ug));
                    if (need_wgrad) dot = fmaf(df[k], act_f, dot);
                    if (need_wd) wgb[k] = f_to_bf16(w * act_f);
                }
                if (need_gu) {
                    const float d_act = adjoint ? (w * df[k]) : df[k];
                    const float dglu = s + ga * alpha * s * (1.0f - s);
                    const bool g_in = FP8 ? (g <= clamp_thresh) : (g <= limit);
                    const bool u_in = FP8 ? (fabsf(u) <= clamp_thresh) : (u >= -limit && u <= limit);
                    const __nv_bfloat16 dgb = f_to_bf16(g_in ? (d_act * ug * dglu) : 0.0f);
                    const __nv_bfloat16 dub = f_to_bf16(u_in ? (d_act * glu) : 0.0f);
                    dgb_arr[k] = dgb;
                    dub_arr[k] = dub;
                    if (need_bgrad) {
                        acc_dg[reg_off + k] += bf16_to_f(dgb);
                        acc_du[reg_off + k] += bf16_to_f(dub);
                    }
                }
            }
            if (adjoint && need_wd) {
                *reinterpret_cast<uint2*>(w_gated + row * M + base) = wgv;
            }
            if (need_gu) {
                if constexpr (!INTERLEAVED) {
                    uint2 dgv, duv;
                    __nv_bfloat16* dgp = reinterpret_cast<__nv_bfloat16*>(&dgv);
                    __nv_bfloat16* dup = reinterpret_cast<__nv_bfloat16*>(&duv);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        dgp[k] = dgb_arr[k];
                        dup[k] = dub_arr[k];
                    }
                    *reinterpret_cast<uint2*>(dgate_or_dgu + row * M + base) = dgv;
                    *reinterpret_cast<uint2*>(dup_ptr + row * M + base) = duv;
                } else {
                    Bf16x8 dguv;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        dguv.v[2 * k] = dgb_arr[k];
                        dguv.v[2 * k + 1] = dub_arr[k];
                    }
                    __nv_bfloat16* out_p = dgate_or_dgu + row * (2 * M) + 2 * base;
                    if (aligned16(out_p)) {
                        store_bf16x8(out_p, dguv);
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) out_p[k] = dguv.v[k];
                    }
                }
            }
        } else {
            const float gs = FP8 ? g_scales[row * n_blk + blk] : 1.0f;
            const float us = FP8 ? u_scales[row * n_blk + blk] : 1.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t col = base + k;
                if (col < M) {
                    float g, u;
                    if constexpr (FP8) {
                        g = fp8_e4m3_to_f(reinterpret_cast<const __nv_fp8_storage_t*>(g_saved)[row * M + col]) * gs;
                        u = fp8_e4m3_to_f(reinterpret_cast<const __nv_fp8_storage_t*>(u_saved)[row * M + col]) * us;
                    } else if constexpr (!INTERLEAVED) {
                        g = bf16_to_f(reinterpret_cast<const __nv_bfloat16*>(g_saved)[row * M + col]);
                        u = bf16_to_f(reinterpret_cast<const __nv_bfloat16*>(u_saved)[row * M + col]);
                        if (has_bias) {
                            g = bf16_to_f(f_to_bf16(g + bg_r[reg_off + k]));
                            u = bf16_to_f(f_to_bf16(u + bu_r[reg_off + k]));
                        }
                    } else {
                        const auto* gu_p = reinterpret_cast<const __nv_bfloat16*>(g_saved) + row * (2 * M) + 2 * col;
                        g = bf16_to_f(gu_p[0]);
                        u = bf16_to_f(gu_p[1]);
                        if (has_bias) {
                            g = bf16_to_f(f_to_bf16(g + bg_r[reg_off + k]));
                            u = bf16_to_f(f_to_bf16(u + bu_r[reg_off + k]));
                        }
                    }
                    const float d = (d_in != nullptr) ? bf16_to_f(d_in[row * M + col]) : 0.0f;
                    const float ga = fminf(g, limit);
                    const float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
                    const float s = 1.0f / (1.0f + expf(-ga * alpha));
                    const float glu = ga * s;
                    if (adjoint && (need_wgrad || need_wd)) {
                        const float act_f = bf16_to_f(f_to_bf16(glu * ug));
                        if (need_wgrad) dot = fmaf(d, act_f, dot);
                        if (need_wd) w_gated[row * M + col] = f_to_bf16(w * act_f);
                    }
                    if (need_gu) {
                        const float d_act = adjoint ? (w * d) : d;
                        const float dglu = s + ga * alpha * s * (1.0f - s);
                        const bool g_in = FP8 ? (g <= clamp_thresh) : (g <= limit);
                        const bool u_in = FP8 ? (fabsf(u) <= clamp_thresh) : (u >= -limit && u <= limit);
                        const __nv_bfloat16 dgb = f_to_bf16(g_in ? (d_act * ug * dglu) : 0.0f);
                        const __nv_bfloat16 dub = f_to_bf16(u_in ? (d_act * glu) : 0.0f);
                        if constexpr (!INTERLEAVED) {
                            dgate_or_dgu[row * M + col] = dgb;
                            dup_ptr[row * M + col] = dub;
                        } else {
                            dgate_or_dgu[row * (2 * M) + 2 * col] = dgb;
                            dgate_or_dgu[row * (2 * M) + 2 * col + 1] = dub;
                        }
                        if (need_bgrad) {
                            acc_dg[reg_off + k] += bf16_to_f(dgb);
                            acc_du[reg_off + k] += bf16_to_f(dub);
                        }
                    }
                }
            }
        }
    };

    for (int32_t r = r_start; r < r_end; ++r) {
        const int64_t row = static_cast<int64_t>(r);
        const float w = adjoint ? bf16_to_f(f_to_bf16(sorted_weights[row])) : 1.0f;
        float dot = 0.0f;
        if (has_blk0) process_chunk(row, blk0, base0, 0, w, dot);
        if (has_blk1) process_chunk(row, blk1, base1, 4, w, dot);
        if (adjoint && need_wgrad) {
            float total = block_reduce_sum(dot, s_reduce);
            if (threadIdx.x == 0) {
                d_sw_out[row] = total + (d_w_bias != nullptr ? d_w_bias[row] : 0.0f);
            }
        }
    }

    if (need_bgrad) {
        auto flush_b4 = [&](int64_t base, int reg_off) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t col = base + k;
                if (col < M) {
                    if (S_splits == 1) {
                        if constexpr (!INTERLEAVED) {
                            store_weight_dyn(db0_out, b_fp32, static_cast<int64_t>(e) * M + col, acc_dg[reg_off + k]);
                            store_weight_dyn(db1_out, b_fp32, static_cast<int64_t>(e) * M + col, acc_du[reg_off + k]);
                        } else {
                            const int64_t out_off = static_cast<int64_t>(e) * (2 * M) + 2 * col;
                            store_weight_dyn(db0_out, b_fp32, out_off, acc_dg[reg_off + k]);
                            store_weight_dyn(db0_out, b_fp32, out_off + 1, acc_du[reg_off + k]);
                        }
                    } else {
                        const int64_t ps = static_cast<int64_t>(e) * S_splits + split;
                        if constexpr (!INTERLEAVED) {
                            p0_out[ps * M + col] = acc_dg[reg_off + k];
                            p1_out[ps * M + col] = acc_du[reg_off + k];
                        } else {
                            const int64_t out_off = ps * (2 * M) + 2 * col;
                            p0_out[out_off] = acc_dg[reg_off + k];
                            p0_out[out_off + 1] = acc_du[reg_off + k];
                        }
                    }
                }
            }
        };
        if (has_blk0) flush_b4(base0, 0);
        if (has_blk1) flush_b4(base1, 4);
    }
}

// General fallback for M > 4096 (1 block per sorted row; caller runs segment_bias_grad after if need_bgrad)
template <bool INTERLEAVED, bool FP8, typename EidT>
__global__ void gptoss_glu_bwd_row_fallback_kernel(
    const void* __restrict__ g_saved,
    const void* __restrict__ u_saved,
    const float* __restrict__ g_scales,
    const float* __restrict__ u_scales,
    const void* __restrict__ bg_or_bgu,
    const void* __restrict__ bu_ptr,
    const EidT* __restrict__ eids,
    const __nv_bfloat16* __restrict__ d_in,
    const float* __restrict__ sorted_weights,
    const float* __restrict__ d_w_bias,
    __nv_bfloat16* __restrict__ dgate_or_dgu,
    __nv_bfloat16* __restrict__ dup_ptr,
    __nv_bfloat16* __restrict__ w_gated,
    float* __restrict__ d_sw_out,
    int64_t n_rows,
    int64_t M,
    float alpha,
    float limit,
    bool adjoint,
    bool has_bias,
    bool b_fp32,
    bool need_wgrad,
    bool need_wd,
    bool need_gu
) {
    __shared__ float s_reduce[32];
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int64_t eid = (!FP8 && has_bias) ? static_cast<int64_t>(eids[row]) : 0;
    const float w = adjoint ? bf16_to_f(f_to_bf16(sorted_weights[row])) : 1.0f;
    const int64_t n_blk = (M + 127) >> 7;
    const float clamp_thresh = (limit > 0.0f) ? (limit * 1.125f) : limit;

    float dot = 0.0f;
    for (int64_t col = threadIdx.x; col < M; col += blockDim.x) {
        float g, u;
        if constexpr (FP8) {
            const int64_t blk = col >> 7;
            g = fp8_e4m3_to_f(reinterpret_cast<const __nv_fp8_storage_t*>(g_saved)[row * M + col]) * g_scales[row * n_blk + blk];
            u = fp8_e4m3_to_f(reinterpret_cast<const __nv_fp8_storage_t*>(u_saved)[row * M + col]) * u_scales[row * n_blk + blk];
        } else if constexpr (!INTERLEAVED) {
            g = bf16_to_f(reinterpret_cast<const __nv_bfloat16*>(g_saved)[row * M + col]);
            u = bf16_to_f(reinterpret_cast<const __nv_bfloat16*>(u_saved)[row * M + col]);
            if (has_bias) {
                g = bf16_to_f(f_to_bf16(g + load_weight_dyn(bg_or_bgu, b_fp32, eid * M + col)));
                u = bf16_to_f(f_to_bf16(u + load_weight_dyn(bu_ptr, b_fp32, eid * M + col)));
            }
        } else {
            const auto* gu_p = reinterpret_cast<const __nv_bfloat16*>(g_saved) + row * (2 * M) + 2 * col;
            g = bf16_to_f(gu_p[0]);
            u = bf16_to_f(gu_p[1]);
            if (has_bias) {
                const int64_t boff = eid * (2 * M) + 2 * col;
                g = bf16_to_f(f_to_bf16(g + load_weight_dyn(bg_or_bgu, b_fp32, boff)));
                u = bf16_to_f(f_to_bf16(u + load_weight_dyn(bg_or_bgu, b_fp32, boff + 1)));
            }
        }
        const float d = (d_in != nullptr) ? bf16_to_f(d_in[row * M + col]) : 0.0f;
        const float ga = fminf(g, limit);
        const float ug = fminf(fmaxf(u, -limit), limit) + 1.0f;
        const float s = 1.0f / (1.0f + expf(-ga * alpha));
        const float glu = ga * s;
        if (adjoint && (need_wgrad || need_wd)) {
            const float act_f = bf16_to_f(f_to_bf16(glu * ug));
            if (need_wgrad) dot = fmaf(d, act_f, dot);
            if (need_wd) w_gated[row * M + col] = f_to_bf16(w * act_f);
        }
        if (need_gu) {
            const float d_act = adjoint ? (w * d) : d;
            const float dglu = s + ga * alpha * s * (1.0f - s);
            const bool g_in = FP8 ? (g <= clamp_thresh) : (g <= limit);
            const bool u_in = FP8 ? (fabsf(u) <= clamp_thresh) : (u >= -limit && u <= limit);
            const __nv_bfloat16 dgb = f_to_bf16(g_in ? (d_act * ug * dglu) : 0.0f);
            const __nv_bfloat16 dub = f_to_bf16(u_in ? (d_act * glu) : 0.0f);
            if constexpr (!INTERLEAVED) {
                dgate_or_dgu[row * M + col] = dgb;
                dup_ptr[row * M + col] = dub;
            } else {
                dgate_or_dgu[row * (2 * M) + 2 * col] = dgb;
                dgate_or_dgu[row * (2 * M) + 2 * col + 1] = dub;
            }
        }
    }
    if (adjoint && need_wgrad) {
        float total = block_reduce_sum(dot, s_reduce);
        if (threadIdx.x == 0) {
            d_sw_out[row] = total + (d_w_bias != nullptr ? d_w_bias[row] : 0.0f);
        }
    }
}

// ============================================================================
// C++ Launch Helpers
// ============================================================================

inline int choose_block_threads(int64_t H) {
    if (H <= 512) return 256;
    if (H <= 2048) return 256;
    return 512;
}

inline at::Tensor linear_2d(
    const at::Tensor& x,
    const at::Tensor& w,
    const std::optional<at::Tensor>& b
) {
    return tg_linear_2d(x, w, b);
}

void launch_rmsnorm_fwd(
    const at::Tensor& x,
    const std::optional<at::Tensor>& delta,
    const at::Tensor& w,
    at::Tensor& res_out,
    at::Tensor& normed_out,
    at::Tensor& rstd_out,
    double eps
) {
    const int64_t T = x.size(0);
    const int64_t H = x.size(1);
    const int threads = choose_block_threads(H);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool fused_add = delta.has_value() && delta->defined();
    const bool w_fp32 = (w.scalar_type() == at::kFloat);

    auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto* d_ptr = fused_add ? reinterpret_cast<const __nv_bfloat16*>(delta->data_ptr()) : nullptr;
    auto* r_ptr = fused_add ? reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr()) : nullptr;
    auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(normed_out.data_ptr());
    auto* rstd_ptr = rstd_out.data_ptr<float>();

    const bool use_vec = g_moe_bw_enabled
        && T > 0 && H > 0 && H <= 4096 && (H & 7) == 0
        && host_aligned16(x_ptr) && host_aligned16(y_ptr)
        && (!fused_add || (host_aligned16(d_ptr) && host_aligned16(r_ptr)));
    if (use_vec) {
        const int vthreads = vec8_block_threads(H);
        if (w_fp32) {
            auto* w_ptr = w.data_ptr<float>();
            if (fused_add) {
                rmsnorm_gemma_fwd_vec_kernel<float, true><<<T, vthreads, 0, stream>>>(
                    x_ptr, d_ptr, w_ptr, r_ptr, y_ptr, rstd_ptr, T, H, static_cast<float>(eps));
            } else {
                rmsnorm_gemma_fwd_vec_kernel<float, false><<<T, vthreads, 0, stream>>>(
                    x_ptr, nullptr, w_ptr, nullptr, y_ptr, rstd_ptr, T, H, static_cast<float>(eps));
            }
        } else {
            auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
            if (fused_add) {
                rmsnorm_gemma_fwd_vec_kernel<__nv_bfloat16, true><<<T, vthreads, 0, stream>>>(
                    x_ptr, d_ptr, w_ptr, r_ptr, y_ptr, rstd_ptr, T, H, static_cast<float>(eps));
            } else {
                rmsnorm_gemma_fwd_vec_kernel<__nv_bfloat16, false><<<T, vthreads, 0, stream>>>(
                    x_ptr, nullptr, w_ptr, nullptr, y_ptr, rstd_ptr, T, H, static_cast<float>(eps));
            }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    if (w_fp32) {
        auto* w_ptr = w.data_ptr<float>();
        if (fused_add) {
            rmsnorm_gemma_fwd_kernel<float, true><<<T, threads, 0, stream>>>(
                x_ptr, d_ptr, w_ptr, r_ptr, y_ptr, rstd_ptr, T, H, static_cast<float>(eps));
        } else {
            rmsnorm_gemma_fwd_kernel<float, false><<<T, threads, 0, stream>>>(
                x_ptr, nullptr, w_ptr, nullptr, y_ptr, rstd_ptr, T, H, static_cast<float>(eps));
        }
    } else {
        auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
        if (fused_add) {
            rmsnorm_gemma_fwd_kernel<__nv_bfloat16, true><<<T, threads, 0, stream>>>(
                x_ptr, d_ptr, w_ptr, r_ptr, y_ptr, rstd_ptr, T, H, static_cast<float>(eps));
        } else {
            rmsnorm_gemma_fwd_kernel<__nv_bfloat16, false><<<T, threads, 0, stream>>>(
                x_ptr, nullptr, w_ptr, nullptr, y_ptr, rstd_ptr, T, H, static_cast<float>(eps));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, at::Tensor> launch_rmsnorm_bwd_add(
    const at::Tensor& dy,
    const std::optional<at::Tensor>& d_res,
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& rstd,
    bool needs_dx,
    bool needs_dw
) {
    const int64_t T = x.size(0);
    const int64_t H = x.size(1);
    const int threads = choose_block_threads(H);
    // Rows in flight: each block walks its rows one by one (two passes and a block reduction a row), so 128 blocks left
    // an H200 latency-bound (about 0.2 ms a call at 4096 rows); up to four 512-thread blocks a multiprocessor.
    const int64_t sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int64_t G = std::min<int64_t>(std::max<int64_t>(1, T), std::max<int64_t>(128, 4 * sms));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    at::Tensor dx = needs_dx ? at::empty_like(x) : at::Tensor();
    at::Tensor dw = needs_dw ? at::empty_like(w) : at::Tensor();
    at::Tensor dw_partial = needs_dw
        ? at::empty({G, H}, x.options().dtype(at::kFloat))
        : at::Tensor();

    const bool has_dres = d_res.has_value() && d_res->defined();
    const bool use_smem = (H <= 8192);
    const size_t smem_bytes = (32 + (use_smem && needs_dw ? H : 0)) * sizeof(float);
    const bool w_fp32 = (w.scalar_type() == at::kFloat);

    auto* dy_ptr = reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr());
    auto* dr_ptr = has_dres ? reinterpret_cast<const __nv_bfloat16*>(d_res->data_ptr()) : nullptr;
    auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto* rstd_ptr = rstd.data_ptr<float>();
    auto* dx_ptr = needs_dx ? reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()) : nullptr;
    auto* dwp_ptr = needs_dw ? dw_partial.data_ptr<float>() : nullptr;

    const bool use_vec = g_moe_bw_enabled
        && T > 0 && H > 0 && H <= 4096 && (H & 7) == 0
        && (needs_dx || needs_dw)
        && host_aligned16(dy_ptr) && host_aligned16(x_ptr)
        && (!has_dres || host_aligned16(dr_ptr))
        && (!needs_dx || host_aligned16(dx_ptr));
    if (use_vec) {
        const int vthreads = vec8_block_threads(H);
        #define DISPATCH_RMS_BWD_VEC(WT, HDR, NDX, NDW) \
            rmsnorm_gemma_bwd_vec_kernel<WT, HDR, NDX, NDW><<<G, vthreads, 0, stream>>>( \
                dy_ptr, dr_ptr, x_ptr, reinterpret_cast<const WT*>(w.data_ptr()), \
                rstd_ptr, dx_ptr, dwp_ptr, T, H)
        #define DISPATCH_RMS_BWD_VEC_MASK(WT, HDR) \
            do { \
                if (needs_dx && needs_dw) DISPATCH_RMS_BWD_VEC(WT, HDR, true, true); \
                else if (needs_dx) DISPATCH_RMS_BWD_VEC(WT, HDR, true, false); \
                else DISPATCH_RMS_BWD_VEC(WT, HDR, false, true); \
            } while (0)
        if (w_fp32) {
            if (has_dres) DISPATCH_RMS_BWD_VEC_MASK(float, true);
            else DISPATCH_RMS_BWD_VEC_MASK(float, false);
        } else {
            if (has_dres) DISPATCH_RMS_BWD_VEC_MASK(__nv_bfloat16, true);
            else DISPATCH_RMS_BWD_VEC_MASK(__nv_bfloat16, false);
        }
        #undef DISPATCH_RMS_BWD_VEC_MASK
        #undef DISPATCH_RMS_BWD_VEC

        if (needs_dw) {
            dim3 rgrid((H + 31) / 32);
            dim3 rblock(32, 8);
            if (w_fp32) {
                rmsnorm_dw_reduce_kernel<float><<<rgrid, rblock, 0, stream>>>(
                    dwp_ptr, dw.data_ptr<float>(), G, H);
            } else {
                rmsnorm_dw_reduce_kernel<__nv_bfloat16><<<rgrid, rblock, 0, stream>>>(
                    dwp_ptr, reinterpret_cast<__nv_bfloat16*>(dw.data_ptr()), G, H);
            }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {dx, dw};
    }

    #define DISPATCH_RMS_BWD(WT, HDR, USM) \
        rmsnorm_gemma_bwd_stage1_kernel<WT, HDR, USM><<<G, threads, smem_bytes, stream>>>( \
            dy_ptr, dr_ptr, x_ptr, reinterpret_cast<const WT*>(w.data_ptr()), \
            rstd_ptr, dx_ptr, dwp_ptr, T, H, needs_dx, needs_dw)

    if (w_fp32) {
        if (has_dres) {
            if (use_smem) DISPATCH_RMS_BWD(float, true, true);
            else DISPATCH_RMS_BWD(float, true, false);
        } else {
            if (use_smem) DISPATCH_RMS_BWD(float, false, true);
            else DISPATCH_RMS_BWD(float, false, false);
        }
    } else {
        if (has_dres) {
            if (use_smem) DISPATCH_RMS_BWD(__nv_bfloat16, true, true);
            else DISPATCH_RMS_BWD(__nv_bfloat16, true, false);
        } else {
            if (use_smem) DISPATCH_RMS_BWD(__nv_bfloat16, false, true);
            else DISPATCH_RMS_BWD(__nv_bfloat16, false, false);
        }
    }
    #undef DISPATCH_RMS_BWD

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (needs_dw) {
        // The [G, H] fp32 partials summed over G by ATen's column reduction (a serial loop over G a thread would be
        // latency-bound at this G), then stored in the weight's dtype with round-to-nearest-even as before.
        dw.copy_(dw_partial.sum(0));
    }
    return {dx, dw};
}

void launch_rope_inplace(
    at::Tensor& q,
    at::Tensor& k,
    const at::Tensor& cos,
    const at::Tensor& sin,
    bool is_bwd
) {
    const int64_t B = q.size(0);
    const int64_t S = q.size(1);
    const int64_t n_qh = q.size(2);
    const int64_t n_kh = k.size(2);
    const int64_t hd = q.size(3);
    const int64_t cos_bs = cos.size(0);
    const int64_t cos_stride = cos.stride(-2);
    const size_t smem_bytes = static_cast<size_t>(hd) * sizeof(float);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto* q_ptr = reinterpret_cast<__nv_bfloat16*>(q.data_ptr());
    auto* k_ptr = reinterpret_cast<__nv_bfloat16*>(k.data_ptr());
    const bool cos_fp32 = (cos.scalar_type() == at::kFloat);

    if (g_moe_bw_enabled && hd > 0 && (hd & 15) == 0 && host_aligned16(q_ptr) && host_aligned16(k_ptr)) {
        const int64_t total_chunks = (n_qh + n_kh) * (hd >> 4);
        const int threads = static_cast<int>(
            std::min<int64_t>(512, std::max<int64_t>(64, ((total_chunks + 31) / 32) * 32)));
        if (cos_fp32) {
            if (!is_bwd) {
                rope_bshd_inplace_vec_kernel<float, false><<<B * S, threads, smem_bytes, stream>>>(
                    q_ptr, k_ptr, cos.data_ptr<float>(), sin.data_ptr<float>(),
                    B, S, cos_bs, cos_stride, n_qh, n_kh, hd);
            } else {
                rope_bshd_inplace_vec_kernel<float, true><<<B * S, threads, smem_bytes, stream>>>(
                    q_ptr, k_ptr, cos.data_ptr<float>(), sin.data_ptr<float>(),
                    B, S, cos_bs, cos_stride, n_qh, n_kh, hd);
            }
        } else {
            auto* c_ptr = reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr());
            auto* s_ptr = reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr());
            if (!is_bwd) {
                rope_bshd_inplace_vec_kernel<__nv_bfloat16, false><<<B * S, threads, smem_bytes, stream>>>(
                    q_ptr, k_ptr, c_ptr, s_ptr,
                    B, S, cos_bs, cos_stride, n_qh, n_kh, hd);
            } else {
                rope_bshd_inplace_vec_kernel<__nv_bfloat16, true><<<B * S, threads, smem_bytes, stream>>>(
                    q_ptr, k_ptr, c_ptr, s_ptr,
                    B, S, cos_bs, cos_stride, n_qh, n_kh, hd);
            }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    if (cos_fp32) {
        if (!is_bwd) {
            rope_bshd_inplace_kernel<float, false><<<B * S, 256, smem_bytes, stream>>>(
                q_ptr, k_ptr, cos.data_ptr<float>(), sin.data_ptr<float>(),
                B, S, cos_bs, cos_stride, n_qh, n_kh, hd);
        } else {
            rope_bshd_inplace_kernel<float, true><<<B * S, 256, smem_bytes, stream>>>(
                q_ptr, k_ptr, cos.data_ptr<float>(), sin.data_ptr<float>(),
                B, S, cos_bs, cos_stride, n_qh, n_kh, hd);
        }
    } else {
        auto* c_ptr = reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr());
        auto* s_ptr = reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr());
        if (!is_bwd) {
            rope_bshd_inplace_kernel<__nv_bfloat16, false><<<B * S, 256, smem_bytes, stream>>>(
                q_ptr, k_ptr, c_ptr, s_ptr,
                B, S, cos_bs, cos_stride, n_qh, n_kh, hd);
        } else {
            rope_bshd_inplace_kernel<__nv_bfloat16, true><<<B * S, 256, smem_bytes, stream>>>(
                q_ptr, k_ptr, c_ptr, s_ptr,
                B, S, cos_bs, cos_stride, n_qh, n_kh, hd);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor launch_col_sum_1(const at::Tensor& x, at::ScalarType out_dtype) {
    // ATen's column reduction (fp32 accumulation, T split across blocks): a thread walking T/8 rows one load at a time
    // left the bias gradients latency-bound on an H200 (about 0.14 ms a call at 16384 rows).
    return at::sum(x, {0}, /*keepdim=*/false, out_dtype);
}

// ============================================================================
// Direct FA3 C++ Dispatcher Call
// ============================================================================

bool has_fa3_cpp_op() {
    return c10::Dispatcher::singleton().findSchema({"flash_attn_3::fwd", ""}).has_value()
        && c10::Dispatcher::singleton().findSchema({"flash_attn_3::bwd", ""}).has_value();
}

std::tuple<at::Tensor, at::Tensor> call_fa3_fwd_cpp(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const std::optional<at::Tensor>& cu_seqlens_q,
    const std::optional<at::Tensor>& cu_seqlens_k,
    std::optional<int64_t> max_seqlen_q,
    std::optional<int64_t> max_seqlen_k,
    double softmax_scale,
    bool is_causal,
    int64_t window_left,
    int64_t window_right
) {
    static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow("flash_attn_3::fwd", "");
    torch::jit::Stack stack;
    stack.reserve(34);
    stack.emplace_back(q);
    stack.emplace_back(k);
    stack.emplace_back(v);
    stack.emplace_back(std::nullopt);  // k_new
    stack.emplace_back(std::nullopt);  // v_new
    stack.emplace_back(std::nullopt);  // q_v
    stack.emplace_back(std::nullopt);  // out
    stack.emplace_back(cu_seqlens_q.has_value() && cu_seqlens_q->defined() ? c10::IValue(*cu_seqlens_q) : c10::IValue());
    stack.emplace_back(cu_seqlens_k.has_value() && cu_seqlens_k->defined() ? c10::IValue(*cu_seqlens_k) : c10::IValue());
    stack.emplace_back(std::nullopt);  // cu_seqlens_k_new
    stack.emplace_back(std::nullopt);  // seqused_q
    stack.emplace_back(std::nullopt);  // seqused_k
    stack.emplace_back(max_seqlen_q.has_value() ? c10::IValue(*max_seqlen_q) : c10::IValue());
    stack.emplace_back(max_seqlen_k.has_value() ? c10::IValue(*max_seqlen_k) : c10::IValue());
    stack.emplace_back(std::nullopt);  // page_table
    stack.emplace_back(std::nullopt);  // kv_batch_idx
    stack.emplace_back(std::nullopt);  // leftpad_k
    stack.emplace_back(std::nullopt);  // rotary_cos
    stack.emplace_back(std::nullopt);  // rotary_sin
    stack.emplace_back(std::nullopt);  // seqlens_rotary
    stack.emplace_back(std::nullopt);  // q_descale
    stack.emplace_back(std::nullopt);  // k_descale
    stack.emplace_back(std::nullopt);  // v_descale
    stack.emplace_back(softmax_scale);
    stack.emplace_back(is_causal);
    stack.emplace_back(window_left);
    stack.emplace_back(window_right);
    stack.emplace_back(static_cast<int64_t>(0));   // attention_chunk
    stack.emplace_back(0.0);                       // softcap
    stack.emplace_back(false);                     // is_rotary_interleaved
    stack.emplace_back(std::nullopt);              // scheduler_metadata
    stack.emplace_back(static_cast<int64_t>(1));   // num_splits
    stack.emplace_back(std::nullopt);              // pack_gqa
    stack.emplace_back(static_cast<int64_t>(0));   // sm_margin
    op.callBoxed(&stack);
    at::Tensor out = stack[0].toTensor();
    at::Tensor lse = stack[1].toTensor();
    return {out, lse};
}

void call_fa3_bwd_cpp(
    const at::Tensor& dout,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& out,
    const at::Tensor& softmax_lse,
    at::Tensor& dq,
    at::Tensor& dk,
    at::Tensor& dv,
    const std::optional<at::Tensor>& cu_seqlens_q,
    const std::optional<at::Tensor>& cu_seqlens_k,
    std::optional<int64_t> max_seqlen_q,
    std::optional<int64_t> max_seqlen_k,
    double softmax_scale,
    bool is_causal,
    int64_t window_left,
    int64_t window_right,
    bool deterministic
) {
    static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow("flash_attn_3::bwd", "");
    torch::jit::Stack stack;
    stack.reserve(22);
    stack.emplace_back(dout);
    stack.emplace_back(q);
    stack.emplace_back(k);
    stack.emplace_back(v);
    stack.emplace_back(out);
    stack.emplace_back(softmax_lse);
    stack.emplace_back(dq);
    stack.emplace_back(dk);
    stack.emplace_back(dv);
    stack.emplace_back(cu_seqlens_q.has_value() && cu_seqlens_q->defined() ? c10::IValue(*cu_seqlens_q) : c10::IValue());
    stack.emplace_back(cu_seqlens_k.has_value() && cu_seqlens_k->defined() ? c10::IValue(*cu_seqlens_k) : c10::IValue());
    stack.emplace_back(std::nullopt);  // seqused_q
    stack.emplace_back(std::nullopt);  // seqused_k
    stack.emplace_back(max_seqlen_q.has_value() ? c10::IValue(*max_seqlen_q) : c10::IValue());
    stack.emplace_back(max_seqlen_k.has_value() ? c10::IValue(*max_seqlen_k) : c10::IValue());
    stack.emplace_back(softmax_scale);
    stack.emplace_back(is_causal);
    stack.emplace_back(window_left);
    stack.emplace_back(window_right);
    stack.emplace_back(0.0);  // softcap
    stack.emplace_back(deterministic);
    stack.emplace_back(static_cast<int64_t>(0));  // sm_margin
    op.callBoxed(&stack);
}

// ============================================================================
// Exported Python Functions
// ============================================================================

inline at::Tensor launch_rmsnorm_recomp(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& rstd
) {
    const int64_t T = x.size(0);
    const int64_t H = x.size(1);
    at::Tensor y = at::empty({T, H}, x.options());
    if (T == 0 || H == 0) return y;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool w_fp32 = (w.scalar_type() == at::kFloat);
    auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    auto* r_ptr = rstd.data_ptr<float>();
    const bool use_vec = (H & 7) == 0 && host_aligned16(x_ptr) && host_aligned16(y_ptr);
    if (use_vec) {
        const int threads = vec8_block_threads(H);
        if (w_fp32) {
            rmsnorm_recomp_vec_kernel<float><<<T, threads, 0, stream>>>(
                x_ptr, w.data_ptr<float>(), r_ptr, y_ptr, T, H);
        } else {
            rmsnorm_recomp_vec_kernel<__nv_bfloat16><<<T, threads, 0, stream>>>(
                x_ptr, reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), r_ptr, y_ptr, T, H);
        }
    } else {
        const int threads = choose_block_threads(H);
        if (w_fp32) {
            rmsnorm_recomp_scalar_kernel<float><<<T, threads, 0, stream>>>(
                x_ptr, w.data_ptr<float>(), r_ptr, y_ptr, T, H);
        } else {
            rmsnorm_recomp_scalar_kernel<__nv_bfloat16><<<T, threads, 0, stream>>>(
                x_ptr, reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), r_ptr, y_ptr, T, H);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

at::Tensor rmsnorm_recomp(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& rstd
) {
    c10::cuda::CUDAGuard device_guard(x.device());
    const auto shape = x.sizes();
    const int64_t H = x.size(-1);
    const int64_t T = x.numel() / H;
    at::Tensor x2d = x.contiguous().view({T, H});
    return launch_rmsnorm_recomp(x2d, w, rstd).view(shape);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> attn_pre_fa_fwd(
    const at::Tensor& hidden,
    const at::Tensor& w1,
    double eps1,
    const at::Tensor& wq,
    const std::optional<at::Tensor>& bq,
    const at::Tensor& wk,
    const std::optional<at::Tensor>& bk,
    const at::Tensor& wv,
    const std::optional<at::Tensor>& bv,
    const at::Tensor& cos,
    const at::Tensor& sin,
    int64_t n_qh,
    int64_t n_kh,
    int64_t hd,
    bool save_normed1 = true
) {
    c10::cuda::CUDAGuard device_guard(hidden.device());
    const int64_t B = hidden.size(0);
    const int64_t S = hidden.size(1);
    const int64_t H = hidden.size(2);
    const int64_t T = B * S;
    at::Tensor h2d = hidden.contiguous().view({T, H});
    at::Tensor normed1 = at::empty({T, H}, h2d.options());
    at::Tensor rstd1 = at::empty({T}, h2d.options().dtype(at::kFloat));
    at::Tensor empty_res;
    launch_rmsnorm_fwd(h2d, std::nullopt, w1, empty_res, normed1, rstd1, eps1);

    at::Tensor q = linear_2d(normed1, wq, bq).view({B, S, n_qh, hd});
    at::Tensor k = linear_2d(normed1, wk, bk).view({B, S, n_kh, hd});
    at::Tensor v = linear_2d(normed1, wv, bv).view({B, S, n_kh, hd});
    if (!save_normed1) {
        normed1 = at::empty({0}, h2d.options());
    }
    launch_rope_inplace(q, k, cos, sin, false);
    return {normed1, rstd1, q, k, v};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> attn_post_fa_fwd(
    const at::Tensor& hidden,
    const at::Tensor& attn_out,
    const at::Tensor& wo,
    const std::optional<at::Tensor>& bo,
    const at::Tensor& w2,
    double eps2
) {
    c10::cuda::CUDAGuard device_guard(hidden.device());
    const int64_t B = hidden.size(0);
    const int64_t S = hidden.size(1);
    const int64_t H = hidden.size(2);
    const int64_t T = B * S;
    at::Tensor h2d = hidden.contiguous().view({T, H});
    at::Tensor ao2d = attn_out.contiguous().view({T, wo.size(1)});
    at::Tensor o_out = linear_2d(ao2d, wo, bo);
    at::Tensor res2 = at::empty({T, H}, h2d.options());
    at::Tensor normed2 = at::empty({T, H}, h2d.options());
    at::Tensor rstd2 = at::empty({T}, h2d.options().dtype(at::kFloat));
    launch_rmsnorm_fwd(h2d, o_out, w2, res2, normed2, rstd2, eps2);
    return {res2.view({B, S, H}), normed2.view({B, S, H}), rstd2};
}

std::tuple<
    at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor
> attn_block_fa3_fwd(
    const at::Tensor& hidden,
    const at::Tensor& w1,
    double eps1,
    const at::Tensor& wq,
    const std::optional<at::Tensor>& bq,
    const at::Tensor& wk,
    const std::optional<at::Tensor>& bk,
    const at::Tensor& wv,
    const std::optional<at::Tensor>& bv,
    const at::Tensor& wo,
    const std::optional<at::Tensor>& bo,
    const at::Tensor& w2,
    double eps2,
    const at::Tensor& cos,
    const at::Tensor& sin,
    int64_t n_qh,
    int64_t n_kh,
    int64_t hd,
    double softmax_scale,
    int64_t window_left,
    int64_t window_right,
    const std::optional<at::Tensor>& cu_seqlens_q,
    const std::optional<at::Tensor>& cu_seqlens_k,
    std::optional<int64_t> max_seqlen_q,
    std::optional<int64_t> max_seqlen_k,
    bool save_normed1 = true
) {
    c10::cuda::CUDAGuard device_guard(hidden.device());
    auto [normed1, rstd1, q, k, v] = attn_pre_fa_fwd(
        hidden, w1, eps1, wq, bq, wk, bk, wv, bv, cos, sin, n_qh, n_kh, hd, save_normed1);
    const bool is_varlen = cu_seqlens_q.has_value() && cu_seqlens_q->defined();
    at::Tensor q_in = is_varlen ? q.view({-1, n_qh, hd}) : q;
    at::Tensor k_in = is_varlen ? k.view({-1, n_kh, hd}) : k;
    at::Tensor v_in = is_varlen ? v.view({-1, n_kh, hd}) : v;
    auto [attn_out, lse] = call_fa3_fwd_cpp(
        q_in, k_in, v_in, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        softmax_scale, true, window_left, window_right);
    auto [res2, normed2, rstd2] = attn_post_fa_fwd(hidden, attn_out, wo, bo, w2, eps2);
    return {res2, normed2, rstd2, normed1, rstd1, q, k, v, attn_out, lse};
}

std::tuple<
    std::optional<at::Tensor>, std::optional<at::Tensor>,
    at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>
> attn_post_fa_bwd(
    const std::optional<at::Tensor>& d_res2,
    const at::Tensor& d_normed2,
    const at::Tensor& res2,
    const at::Tensor& w2,
    const at::Tensor& rstd2,
    const at::Tensor& attn_out,
    const at::Tensor& wo,
    bool needs_w2,
    bool needs_wo,
    bool needs_bo
) {
    c10::cuda::CUDAGuard device_guard(res2.device());
    const int64_t T = res2.size(0) * res2.size(1);
    const int64_t H = res2.size(2);
    at::Tensor res2_2d = res2.contiguous().view({T, H});
    at::Tensor dn2_2d = d_normed2.contiguous().view({T, H});
    std::optional<at::Tensor> dr2_2d = std::nullopt;
    if (d_res2.has_value() && d_res2->defined()) {
        dr2_2d = d_res2->contiguous().view({T, H});
    }
    auto [d_o_out, dw2] = launch_rmsnorm_bwd_add(dn2_2d, dr2_2d, res2_2d, w2, rstd2, true, needs_w2);

    at::Tensor ao2d = attn_out.contiguous().view({T, wo.size(1)});
    at::Tensor d_attn_out = tg_dgrad_2d(d_o_out, wo);
    std::optional<at::Tensor> dwo, dbo;
    if (g_tunable_gemm_enabled && needs_wo) {
        auto [w_g, b_g] = tg_wgrad_bgrad_2d(d_o_out, ao2d, needs_wo, needs_bo);
        dwo = std::move(w_g);
        dbo = std::move(b_g);
    } else {
        dwo = needs_wo ? std::optional<at::Tensor>(at::mm(d_o_out.t(), ao2d)) : std::nullopt;
        dbo = needs_bo
            ? std::optional<at::Tensor>(launch_col_sum_1(d_o_out, d_o_out.scalar_type()))
            : std::nullopt;
    }
    return {
        d_o_out,
        needs_w2 ? std::optional<at::Tensor>(dw2) : std::nullopt,
        d_attn_out,
        dwo,
        dbo,
    };
}

std::tuple<
    std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>
> attn_pre_fa_bwd(
    const at::Tensor& d_res1,
    at::Tensor dq,
    at::Tensor dk,
    at::Tensor dv,
    const std::optional<at::Tensor>& normed1,
    const at::Tensor& hidden,
    const at::Tensor& w1,
    const at::Tensor& rstd1,
    const at::Tensor& wq,
    const at::Tensor& wk,
    const at::Tensor& wv,
    const at::Tensor& cos,
    const at::Tensor& sin,
    int64_t n_qh,
    int64_t n_kh,
    int64_t hd,
    int64_t needs_mask
) {
    // needs_mask bits: 0=dx, 1=w1, 2=wq, 3=bq, 4=wk, 5=bk, 6=wv, 7=bv
    c10::cuda::CUDAGuard device_guard(hidden.device());
    const int64_t B = hidden.size(0);
    const int64_t S = hidden.size(1);
    const int64_t H = hidden.size(2);
    const int64_t T = B * S;

    dq = dq.contiguous().view({B, S, n_qh, hd});
    dk = dk.contiguous().view({B, S, n_kh, hd});
    launch_rope_inplace(dq, dk, cos, sin, true);

    at::Tensor dq2d = dq.view({T, n_qh * hd});
    at::Tensor dk2d = dk.view({T, n_kh * hd});
    at::Tensor dv2d = dv.contiguous().view({T, n_kh * hd});

    const bool needs_dx = (needs_mask & (1 << 0)) != 0;
    const bool needs_w1 = (needs_mask & (1 << 1)) != 0;
    const bool needs_wq = (needs_mask & (1 << 2)) != 0;
    const bool needs_bq = (needs_mask & (1 << 3)) != 0;
    const bool needs_wk = (needs_mask & (1 << 4)) != 0;
    const bool needs_bk = (needs_mask & (1 << 5)) != 0;
    const bool needs_wv = (needs_mask & (1 << 6)) != 0;
    const bool needs_bv = (needs_mask & (1 << 7)) != 0;

    at::Tensor d_normed1;
    if (needs_dx || needs_w1) {
        d_normed1 = tg_dgrad_2d(dq2d, wq);
        tg_dgrad_2d_accum(d_normed1, dk2d, wk);
        tg_dgrad_2d_accum(d_normed1, dv2d, wv);
    }
    at::Tensor h2d = (needs_dx || needs_w1 || needs_wq || needs_wk || needs_wv)
        ? hidden.contiguous().view({T, H})
        : at::Tensor();
    at::Tensor n1_live;
    if (needs_wq || needs_wk || needs_wv) {
        if (normed1.has_value() && normed1->defined() && normed1->numel() > 0) {
            n1_live = *normed1;
        } else {
            n1_live = launch_rmsnorm_recomp(h2d, w1, rstd1);
        }
    }
    auto [dwq, dbq] = tg_wgrad_bgrad_2d(dq2d, n1_live, needs_wq, needs_bq);
    auto [dwk, dbk] = tg_wgrad_bgrad_2d(dk2d, n1_live, needs_wk, needs_bk);
    auto [dwv, dbv] = tg_wgrad_bgrad_2d(dv2d, n1_live, needs_wv, needs_bv);
    n1_live = at::Tensor();

    std::optional<at::Tensor> d_hidden, dw1;
    if (needs_dx || needs_w1) {
        auto [dx, dw] = launch_rmsnorm_bwd_add(d_normed1, d_res1, h2d, w1, rstd1, needs_dx, needs_w1);
        if (needs_dx) d_hidden = dx.view({B, S, H});
        if (needs_w1) dw1 = dw;
    }
    return {d_hidden, dw1, dwq, dbq, dwk, dbk, dwv, dbv};
}

std::tuple<
    std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>
> attn_block_fa3_bwd(
    const std::optional<at::Tensor>& d_res2,
    const at::Tensor& d_normed2,
    const at::Tensor& res2,
    const at::Tensor& w2,
    const at::Tensor& rstd2,
    const std::optional<at::Tensor>& normed1,
    const at::Tensor& hidden,
    const at::Tensor& w1,
    const at::Tensor& rstd1,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& attn_out,
    const at::Tensor& lse,
    const at::Tensor& wq,
    const at::Tensor& wk,
    const at::Tensor& wv,
    const at::Tensor& wo,
    const at::Tensor& cos,
    const at::Tensor& sin,
    double softmax_scale,
    int64_t window_left,
    int64_t window_right,
    bool deterministic,
    const std::optional<at::Tensor>& cu_seqlens_q,
    const std::optional<at::Tensor>& cu_seqlens_k,
    std::optional<int64_t> max_seqlen_q,
    std::optional<int64_t> max_seqlen_k,
    int64_t needs_mask
) {
    // needs_mask bits: 0=dx, 1=w1, 2=wq, 3=bq, 4=wk, 5=bk, 6=wv, 7=bv, 8=wo, 9=bo, 10=w2
    c10::cuda::CUDAGuard device_guard(hidden.device());
    const bool needs_wo = (needs_mask & (1 << 8)) != 0;
    const bool needs_bo = (needs_mask & (1 << 9)) != 0;
    const bool needs_w2 = (needs_mask & (1 << 10)) != 0;
    auto [d_o_out, dw2, d_attn_out, dwo, dbo] = attn_post_fa_bwd(
        d_res2, d_normed2, res2, w2, rstd2, attn_out, wo, needs_w2, needs_wo, needs_bo);

    const bool is_varlen = cu_seqlens_q.has_value() && cu_seqlens_q->defined();
    const int64_t n_qh = q.size(2);
    const int64_t n_kh = k.size(2);
    const int64_t hd = q.size(3);
    at::Tensor q_in = is_varlen ? q.view({-1, n_qh, hd}) : q;
    at::Tensor k_in = is_varlen ? k.view({-1, n_kh, hd}) : k;
    at::Tensor v_in = is_varlen ? v.view({-1, n_kh, hd}) : v;
    at::Tensor dout_fa = d_attn_out.view(attn_out.sizes());
    at::Tensor dq = at::empty_like(q_in);
    at::Tensor dk = at::empty_like(k_in);
    at::Tensor dv = at::empty_like(v_in);
    call_fa3_bwd_cpp(
        dout_fa, q_in, k_in, v_in, attn_out, lse, dq, dk, dv,
        cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        softmax_scale, true, window_left, window_right, deterministic);
    dout_fa = at::Tensor();
    d_attn_out = at::Tensor();

    auto [d_hidden, dw1, dwq, dbq, dwk, dbk, dwv, dbv] = attn_pre_fa_bwd(
        *d_o_out, dq, dk, dv, normed1, hidden, w1, rstd1, wq, wk, wv, cos, sin, n_qh, n_kh, hd, needs_mask);
    return {d_hidden, dw1, dwq, dbq, dwk, dbk, dwv, dbv, dwo, dbo, dw2};
}

// ============================================================================
// Router Top-K Softmax Forward & Backward
// ============================================================================

std::tuple<at::Tensor, at::Tensor, at::Tensor> router_topk_fwd(
    const at::Tensor& flat_in,
    const at::Tensor& w_router,
    const std::optional<at::Tensor>& b_router,
    int64_t top_k
) {
    c10::cuda::CUDAGuard device_guard(flat_in.device());
    at::Tensor r_in = (w_router.scalar_type() == at::kFloat && flat_in.scalar_type() != at::kFloat)
        ? flat_in.to(at::kFloat)
        : flat_in;
    at::Tensor logits = linear_2d(r_in, w_router, b_router);
    const int64_t T = logits.size(0);
    const int64_t E = logits.size(1);
    if (g_fixed_step_fast_enabled && T > 0 && E > 0 && E <= 32 && top_k > 0 && top_k <= 8 && top_k <= E
        && (logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kBFloat16)) {
        at::Tensor logits_c = logits.contiguous();
        at::Tensor weights = at::empty({T, top_k}, logits.options().dtype(at::kFloat));
        at::Tensor experts = at::empty({T, top_k}, logits.options().dtype(at::kLong));
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const int64_t blocks = (T + 7) / 8;
        if (logits_c.scalar_type() == at::kFloat) {
            router_topk_softmax_fwd_e32_kernel<float><<<blocks, 256, 0, stream>>>(
                logits_c.data_ptr<float>(),
                weights.data_ptr<float>(),
                experts.data_ptr<int64_t>(),
                T, static_cast<int32_t>(E), static_cast<int32_t>(top_k));
        } else {
            router_topk_softmax_fwd_e32_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(logits_c.data_ptr()),
                weights.data_ptr<float>(),
                experts.data_ptr<int64_t>(),
                T, static_cast<int32_t>(E), static_cast<int32_t>(top_k));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {logits, weights, experts};
    }
    auto topk_res = at::topk(logits, top_k, -1, true, true);
    at::Tensor top_vals = std::get<0>(topk_res);
    at::Tensor experts = std::get<1>(topk_res);
    at::Tensor weights = at::_softmax(top_vals, -1, false).to(at::kFloat);
    return {logits, weights, experts};
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>> router_topk_bwd(
    const std::optional<at::Tensor>& d_logits_in,
    const std::optional<at::Tensor>& d_weights_in,
    const at::Tensor& flat_in,
    const at::Tensor& weights,
    const at::Tensor& experts,
    const at::Tensor& w_router,
    bool needs_dx,
    bool needs_dw,
    bool needs_db
) {
    c10::cuda::CUDAGuard device_guard(flat_in.device());
    const int64_t T = flat_in.size(0);
    const int64_t E = w_router.size(0);
    const int64_t K = experts.size(1);
    const bool r_fp32 = (w_router.scalar_type() == at::kFloat);

    at::Tensor d_logits = at::empty({T, E}, w_router.options());
    const bool has_dl = d_logits_in.has_value() && d_logits_in->defined();
    const bool has_dw = d_weights_in.has_value() && d_weights_in->defined();
    at::Tensor dl_cast;
    if (has_dl) {
        dl_cast = (d_logits_in->scalar_type() == w_router.scalar_type())
            ? d_logits_in->contiguous()
            : d_logits_in->to(w_router.scalar_type()).contiguous();
    }
    at::Tensor dw_f32;
    if (has_dw) {
        dw_f32 = (d_weights_in->scalar_type() == at::kFloat)
            ? d_weights_in->contiguous()
            : d_weights_in->to(at::kFloat).contiguous();
    }
    at::Tensor w_f32 = weights.contiguous();
    at::Tensor exp_c = experts.contiguous();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (g_fixed_step_fast_enabled && T > 0 && E > 0 && E <= 32 && K > 0 && K <= 8) {
        const int64_t blocks = (T + 7) / 8;
        if (r_fp32) {
            router_topk_softmax_bwd_e32_kernel<float><<<blocks, 256, 0, stream>>>(
                has_dl ? dl_cast.data_ptr<float>() : nullptr,
                has_dw ? dw_f32.data_ptr<float>() : nullptr,
                w_f32.data_ptr<float>(),
                exp_c.data_ptr<int64_t>(),
                d_logits.data_ptr<float>(),
                T, static_cast<int32_t>(E), static_cast<int32_t>(K), has_dl);
        } else {
            router_topk_softmax_bwd_e32_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                has_dl ? reinterpret_cast<const __nv_bfloat16*>(dl_cast.data_ptr()) : nullptr,
                has_dw ? dw_f32.data_ptr<float>() : nullptr,
                w_f32.data_ptr<float>(),
                exp_c.data_ptr<int64_t>(),
                reinterpret_cast<__nv_bfloat16*>(d_logits.data_ptr()),
                T, static_cast<int32_t>(E), static_cast<int32_t>(K), has_dl);
        }
    } else {
        const int64_t blocks = (T + 255) / 256;
        if (r_fp32) {
            router_topk_softmax_bwd_kernel<float><<<blocks, 256, 0, stream>>>(
                has_dl ? dl_cast.data_ptr<float>() : nullptr,
                has_dw ? dw_f32.data_ptr<float>() : nullptr,
                w_f32.data_ptr<float>(),
                exp_c.data_ptr<int64_t>(),
                d_logits.data_ptr<float>(),
                T, E, K, has_dl);
        } else {
            router_topk_softmax_bwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                has_dl ? reinterpret_cast<const __nv_bfloat16*>(dl_cast.data_ptr()) : nullptr,
                has_dw ? dw_f32.data_ptr<float>() : nullptr,
                w_f32.data_ptr<float>(),
                exp_c.data_ptr<int64_t>(),
                reinterpret_cast<__nv_bfloat16*>(d_logits.data_ptr()),
                T, E, K, has_dl);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    std::optional<at::Tensor> d_x;
    if (needs_dx) {
        at::Tensor dx_t = at::mm(d_logits, w_router);
        if (dx_t.scalar_type() != flat_in.scalar_type()) {
            dx_t = dx_t.to(flat_in.scalar_type());
        }
        d_x = dx_t;
    }
    std::optional<at::Tensor> d_w;
    if (needs_dw) {
        at::Tensor r_in = (r_fp32 && flat_in.scalar_type() != at::kFloat) ? flat_in.to(at::kFloat) : flat_in;
        d_w = at::mm(d_logits.t(), r_in);
    }
    std::optional<at::Tensor> d_b = needs_db ? std::optional<at::Tensor>(d_logits.sum(0)) : std::nullopt;
    return {d_x, d_w, d_b};
}

// ============================================================================
// Batched Local MoE Forward & Backward (grouped_mm and interleaved layouts)
// ============================================================================

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
launch_moe_sort_and_gather(
    const at::Tensor& tokens,
    const at::Tensor& experts,
    const at::Tensor& weights,
    int64_t n_local,
    int64_t n_valid
) {
    const int64_t n_rows = experts.size(0);
    const int32_t top_k = static_cast<int32_t>(experts.size(1));
    const int64_t H = tokens.size(1);
    const int32_t rows_per_block = std::max<int32_t>(1, 256 / top_k);
    const int64_t n_blocks = (n_rows + rows_per_block - 1) / rows_per_block;

    auto i32_opts = experts.options().dtype(at::kInt);
    auto i64_opts = experts.options().dtype(at::kLong);
    auto f32_opts = experts.options().dtype(at::kFloat);

    at::Tensor offs = at::empty({n_local}, i32_opts);
    at::Tensor dest = at::empty({n_rows * top_k}, i32_opts);
    at::Tensor sorted_token_idx = at::empty({n_valid}, i64_opts);
    at::Tensor sorted_weights = at::empty({n_valid}, f32_opts);
    at::Tensor sorted_expert_ids = at::empty({n_valid}, i64_opts);
    at::Tensor inv_map = at::empty({n_rows, top_k}, i64_opts);
    at::Tensor sorted_tokens = at::empty({n_valid, H}, tokens.options());

    at::Tensor exp_c = experts.contiguous();
    at::Tensor w_f32 = (weights.scalar_type() == at::kFloat) ? weights.contiguous() : weights.to(at::kFloat).contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n_rows > 0) {
        at::Tensor hist = at::empty({n_blocks, n_local}, i32_opts);
        at::Tensor block_offsets = at::empty({n_blocks, n_local}, i32_opts);
        const size_t hist_smem = static_cast<size_t>(8 * n_local) * sizeof(int32_t);
        moe_sort_hist_kernel<<<n_blocks, 256, hist_smem, stream>>>(
            exp_c.data_ptr<int64_t>(), hist.data_ptr<int32_t>(),
            n_rows, static_cast<int32_t>(n_local), top_k, rows_per_block);

        const size_t scan_smem = static_cast<size_t>(n_local) * sizeof(int32_t);
        if (g_fixed_step_fast_enabled) {
            moe_sort_scan_checked_kernel<<<1, 256, scan_smem, stream>>>(
                hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(),
                block_offsets.data_ptr<int32_t>(),
                n_blocks, static_cast<int32_t>(n_local), n_valid);
        } else {
            at::Tensor ok = at::empty({1}, i32_opts);
            moe_sort_scan_kernel<<<1, 256, scan_smem, stream>>>(
                hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(),
                block_offsets.data_ptr<int32_t>(), ok.data_ptr<int32_t>(),
                n_blocks, static_cast<int32_t>(n_local), n_valid);
            at::_assert_async(ok, "DeepEP receive counts disagree with the received expert ids");
        }

        const size_t place_smem = static_cast<size_t>(8 * n_local + rows_per_block * top_k) * sizeof(int32_t);
        moe_sort_place_kernel<int64_t, int64_t, int64_t><<<n_blocks, 256, place_smem, stream>>>(
            exp_c.data_ptr<int64_t>(), w_f32.data_ptr<float>(),
            block_offsets.data_ptr<int32_t>(), dest.data_ptr<int32_t>(),
            sorted_token_idx.data_ptr<int64_t>(), sorted_weights.data_ptr<float>(),
            sorted_expert_ids.data_ptr<int64_t>(), inv_map.data_ptr<int64_t>(),
            n_rows, static_cast<int32_t>(n_local), n_valid, top_k, rows_per_block);

        if (n_valid > 0) {
            at::Tensor tok_c = tokens.contiguous();
            auto* tok_ptr = reinterpret_cast<const __nv_bfloat16*>(tok_c.data_ptr());
            auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(sorted_tokens.data_ptr());
            const int64_t l2_bytes = static_cast<int64_t>(at::cuda::getCurrentDeviceProperties()->l2CacheSize);
            const int64_t tok_bytes = n_rows * H * static_cast<int64_t>(sizeof(__nv_bfloat16));
            // Scatter wins once tokens exceed ~75% of L2 (eliminating top_k x DRAM read amplification);
            // below L2, gather keeps writes strictly sequential with zero idle warps via vec8_block_threads.
            if (g_moe_bw_enabled && H > 0 && (H & 7) == 0 && top_k <= 16
                && tok_bytes * 4 > l2_bytes * 3
                && host_aligned16(tok_ptr) && host_aligned16(out_ptr)) {
                dim3 sgrid((H + 63) / 64, (n_rows + 15) / 16);
                dim3 sblock(8, 16);
                moe_scatter_permute_kernel<<<sgrid, sblock, 0, stream>>>(
                    tok_ptr, dest.data_ptr<int32_t>(), out_ptr, n_rows, n_valid, H, top_k);
            } else {
                const int gthreads = (g_moe_bw_enabled && (H & 7) == 0)
                    ? vec8_block_threads(H)
                    : choose_block_threads(H);
                moe_gather_permute_kernel<int64_t><<<n_valid, gthreads, 0, stream>>>(
                    tok_ptr, sorted_token_idx.data_ptr<int64_t>(), out_ptr, n_valid, H);
            }
        }
    } else {
        offs.zero_();
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest};
}

inline std::tuple<
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor
> launch_moe_sort_and_gather_mem(
    const at::Tensor& tokens,
    const at::Tensor& experts,
    const at::Tensor& weights,
    int64_t n_local,
    int64_t n_valid,
    bool trim_mem,
    bool fp8_saved_acts
) {
    const int64_t n_rows = experts.size(0);
    const int32_t top_k = static_cast<int32_t>(experts.size(1));
    const int64_t H = tokens.size(1);
    const int32_t rows_per_block = std::max<int32_t>(1, 256 / top_k);
    const int64_t n_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    const bool compact_idx = trim_mem && n_rows < INT_MAX && n_valid < INT_MAX && n_local <= 255;

    auto i32_opts = experts.options().dtype(at::kInt);
    auto i64_opts = experts.options().dtype(at::kLong);
    auto u8_opts = experts.options().dtype(at::kByte);
    auto f32_opts = experts.options().dtype(at::kFloat);

    at::Tensor offs = at::empty({n_local}, i32_opts);
    at::Tensor dest = at::empty({n_rows * top_k}, i32_opts);
    at::Tensor sorted_token_idx = at::empty({n_valid}, compact_idx ? i32_opts : i64_opts);
    at::Tensor sorted_weights = at::empty({n_valid}, f32_opts);
    at::Tensor sorted_expert_ids = at::empty({n_valid}, compact_idx ? u8_opts : i64_opts);
    at::Tensor inv_map = at::empty({n_rows, top_k}, compact_idx ? i32_opts : i64_opts);
    at::Tensor sorted_tokens = at::empty({n_valid, H}, tokens.options());
    const int64_t n_blk_h = (H + 127) >> 7;
    at::Tensor sorted_tokens_q = fp8_saved_acts ? at::empty({n_valid, H}, u8_opts) : at::Tensor();
    at::Tensor sorted_tokens_s = fp8_saved_acts ? at::empty({n_valid, n_blk_h}, f32_opts) : at::Tensor();

    at::Tensor exp_c = experts.contiguous();
    at::Tensor w_f32 = (weights.scalar_type() == at::kFloat) ? weights.contiguous() : weights.to(at::kFloat).contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n_rows > 0) {
        at::Tensor hist = at::empty({n_blocks, n_local}, i32_opts);
        at::Tensor block_offsets = at::empty({n_blocks, n_local}, i32_opts);
        const size_t hist_smem = static_cast<size_t>(8 * n_local) * sizeof(int32_t);
        moe_sort_hist_kernel<<<n_blocks, 256, hist_smem, stream>>>(
            exp_c.data_ptr<int64_t>(), hist.data_ptr<int32_t>(),
            n_rows, static_cast<int32_t>(n_local), top_k, rows_per_block);

        const size_t scan_smem = static_cast<size_t>(n_local) * sizeof(int32_t);
        if (g_fixed_step_fast_enabled) {
            moe_sort_scan_checked_kernel<<<1, 256, scan_smem, stream>>>(
                hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(),
                block_offsets.data_ptr<int32_t>(),
                n_blocks, static_cast<int32_t>(n_local), n_valid);
        } else {
            at::Tensor ok = at::empty({1}, i32_opts);
            moe_sort_scan_kernel<<<1, 256, scan_smem, stream>>>(
                hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(),
                block_offsets.data_ptr<int32_t>(), ok.data_ptr<int32_t>(),
                n_blocks, static_cast<int32_t>(n_local), n_valid);
            at::_assert_async(ok, "DeepEP receive counts disagree with the received expert ids");
        }

        const size_t place_smem = static_cast<size_t>(8 * n_local + rows_per_block * top_k) * sizeof(int32_t);
        if (compact_idx) {
            moe_sort_place_kernel<int32_t, uint8_t, int32_t><<<n_blocks, 256, place_smem, stream>>>(
                exp_c.data_ptr<int64_t>(), w_f32.data_ptr<float>(),
                block_offsets.data_ptr<int32_t>(), dest.data_ptr<int32_t>(),
                sorted_token_idx.data_ptr<int32_t>(), sorted_weights.data_ptr<float>(),
                sorted_expert_ids.data_ptr<uint8_t>(), inv_map.data_ptr<int32_t>(),
                n_rows, static_cast<int32_t>(n_local), n_valid, top_k, rows_per_block);
        } else {
            moe_sort_place_kernel<int64_t, int64_t, int64_t><<<n_blocks, 256, place_smem, stream>>>(
                exp_c.data_ptr<int64_t>(), w_f32.data_ptr<float>(),
                block_offsets.data_ptr<int32_t>(), dest.data_ptr<int32_t>(),
                sorted_token_idx.data_ptr<int64_t>(), sorted_weights.data_ptr<float>(),
                sorted_expert_ids.data_ptr<int64_t>(), inv_map.data_ptr<int64_t>(),
                n_rows, static_cast<int32_t>(n_local), n_valid, top_k, rows_per_block);
        }

        if (n_valid > 0) {
            at::Tensor tok_c = tokens.contiguous();
            auto* tok_ptr = reinterpret_cast<const __nv_bfloat16*>(tok_c.data_ptr());
            auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(sorted_tokens.data_ptr());
            const int64_t l2_bytes = static_cast<int64_t>(at::cuda::getCurrentDeviceProperties()->l2CacheSize);
            const int64_t tok_bytes = n_rows * H * static_cast<int64_t>(sizeof(__nv_bfloat16));
            if (fp8_saved_acts) {
                auto* q_ptr = reinterpret_cast<__nv_fp8_storage_t*>(sorted_tokens_q.data_ptr());
                auto* s_ptr = sorted_tokens_s.data_ptr<float>();
                const int fp8_threads = choose_fp8_threads(H);
                if (g_moe_bw_enabled && H > 0 && (H & 3) == 0 && top_k <= 16
                    && tok_bytes * 4 > l2_bytes * 3
                    && host_aligned16(tok_ptr) && host_aligned16(out_ptr) && host_aligned16(q_ptr)) {
                    moe_scatter_permute_fp8_kernel<<<n_rows, fp8_threads, 0, stream>>>(
                        tok_ptr, dest.data_ptr<int32_t>(), out_ptr, q_ptr, s_ptr, n_rows, n_valid, H, top_k);
                } else if (compact_idx) {
                    moe_gather_permute_fp8_kernel<int32_t><<<n_valid, fp8_threads, 0, stream>>>(
                        tok_ptr, sorted_token_idx.data_ptr<int32_t>(), out_ptr, q_ptr, s_ptr, n_valid, H);
                } else {
                    moe_gather_permute_fp8_kernel<int64_t><<<n_valid, fp8_threads, 0, stream>>>(
                        tok_ptr, sorted_token_idx.data_ptr<int64_t>(), out_ptr, q_ptr, s_ptr, n_valid, H);
                }
            } else if (g_moe_bw_enabled && H > 0 && (H & 7) == 0 && top_k <= 16
                && tok_bytes * 4 > l2_bytes * 3
                && host_aligned16(tok_ptr) && host_aligned16(out_ptr)) {
                dim3 sgrid((H + 63) / 64, (n_rows + 15) / 16);
                dim3 sblock(8, 16);
                moe_scatter_permute_kernel<<<sgrid, sblock, 0, stream>>>(
                    tok_ptr, dest.data_ptr<int32_t>(), out_ptr, n_rows, n_valid, H, top_k);
            } else {
                const int gthreads = (g_moe_bw_enabled && (H & 7) == 0)
                    ? vec8_block_threads(H)
                    : choose_block_threads(H);
                if (compact_idx) {
                    moe_gather_permute_kernel<int32_t><<<n_valid, gthreads, 0, stream>>>(
                        tok_ptr, sorted_token_idx.data_ptr<int32_t>(), out_ptr, n_valid, H);
                } else {
                    moe_gather_permute_kernel<int64_t><<<n_valid, gthreads, 0, stream>>>(
                        tok_ptr, sorted_token_idx.data_ptr<int64_t>(), out_ptr, n_valid, H);
                }
            }
        }
    } else {
        offs.zero_();
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {sorted_tokens, sorted_tokens_q, sorted_tokens_s, offs, sorted_token_idx, sorted_weights,
            sorted_expert_ids, inv_map, dest};
}

inline at::Tensor launch_dequant_1x128_fp8_to_bf16(
    const at::Tensor& src_q,
    const at::Tensor& src_scales,
    int64_t n_rows,
    int64_t H,
    cudaStream_t stream
) {
    at::Tensor out = at::empty({n_rows, H}, src_q.options().dtype(at::kBFloat16));
    if (n_rows == 0 || H == 0) return out;
    const int threads = choose_fp8_threads(H);
    dequant_1x128_fp8_to_bf16_kernel<<<n_rows, threads, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_storage_t*>(src_q.data_ptr()),
        src_scales.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        n_rows, H);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

inline void launch_moe_glu_fwd(
    const at::Tensor& gate_or_gu,
    const std::optional<at::Tensor>& up_opt,
    const std::optional<at::Tensor>& bg_or_bgu,
    const std::optional<at::Tensor>& bu_opt,
    const at::Tensor& offs,
    const at::Tensor& sorted_expert_ids,
    at::Tensor& gated,
    int32_t E,
    int64_t M,
    double alpha,
    double limit,
    bool interleaved,
    cudaStream_t stream
) {
    const int64_t n_valid = gate_or_gu.size(0);
    const bool has_bias = interleaved
        ? (bg_or_bgu.has_value() && bg_or_bgu->defined())
        : (bg_or_bgu.has_value() && bg_or_bgu->defined() && bu_opt.has_value() && bu_opt->defined());
    const bool b_fp32 = has_bias && (bg_or_bgu->scalar_type() == at::kFloat);
    auto* g_ptr = reinterpret_cast<const __nv_bfloat16*>(gate_or_gu.data_ptr());
    auto* u_ptr = (!interleaved && up_opt.has_value() && up_opt->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(up_opt->data_ptr())
        : nullptr;
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(gated.data_ptr());

    const bool compact_eids = (sorted_expert_ids.scalar_type() == at::kByte);
    const bool use_vec = g_moe_bw_enabled
        && n_valid > 0 && M > 0 && (M & 7) == 0
        && host_aligned16(g_ptr) && host_aligned16(o_ptr)
        && (interleaved || host_aligned16(u_ptr))
        && (interleaved || !has_bias || bg_or_bgu->scalar_type() == bu_opt->scalar_type());
    if (use_vec) {
        const int vthreads = vec8_block_threads(M);
        #define DISPATCH_GLU_FWD_VEC_E(BT, IL, HB, ET) \
            bias_gptoss_glu_fwd_vec_kernel<BT, IL, HB, ET><<<n_valid, vthreads, 0, stream>>>( \
                g_ptr, u_ptr, \
                HB ? reinterpret_cast<const BT*>(bg_or_bgu->data_ptr()) : nullptr, \
                (HB && !IL) ? reinterpret_cast<const BT*>(bu_opt->data_ptr()) : nullptr, \
                sorted_expert_ids.data_ptr<ET>(), o_ptr, n_valid, M, \
                static_cast<float>(alpha), static_cast<float>(limit))
        #define DISPATCH_GLU_FWD_VEC(BT, IL, HB) \
            do { \
                if (compact_eids) DISPATCH_GLU_FWD_VEC_E(BT, IL, HB, uint8_t); \
                else DISPATCH_GLU_FWD_VEC_E(BT, IL, HB, int64_t); \
            } while (0)
        if (!interleaved) {
            if (!has_bias) DISPATCH_GLU_FWD_VEC(__nv_bfloat16, false, false);
            else if (b_fp32) DISPATCH_GLU_FWD_VEC(float, false, true);
            else DISPATCH_GLU_FWD_VEC(__nv_bfloat16, false, true);
        } else {
            if (!has_bias) DISPATCH_GLU_FWD_VEC(__nv_bfloat16, true, false);
            else if (b_fp32) DISPATCH_GLU_FWD_VEC(float, true, true);
            else DISPATCH_GLU_FWD_VEC(__nv_bfloat16, true, true);
        }
        #undef DISPATCH_GLU_FWD_VEC
        #undef DISPATCH_GLU_FWD_VEC_E
        return;
    }

    const int glu_threads = choose_block_threads(M);
    #define DISPATCH_GLU_FWD_SCALAR_E(BT, IL, HB_VAL, ET) \
        bias_gptoss_glu_fwd_kernel<BT, IL, ET><<<n_valid, glu_threads, 0, stream>>>( \
            g_ptr, u_ptr, \
            (HB_VAL) ? reinterpret_cast<const BT*>(bg_or_bgu->data_ptr()) : nullptr, \
            ((HB_VAL) && !IL) ? reinterpret_cast<const BT*>(bu_opt->data_ptr()) : nullptr, \
            sorted_expert_ids.data_ptr<ET>(), o_ptr, \
            n_valid, M, static_cast<float>(alpha), static_cast<float>(limit), HB_VAL)
    #define DISPATCH_GLU_FWD_SCALAR(BT, IL, HB_VAL) \
        do { \
            if (compact_eids) DISPATCH_GLU_FWD_SCALAR_E(BT, IL, HB_VAL, uint8_t); \
            else DISPATCH_GLU_FWD_SCALAR_E(BT, IL, HB_VAL, int64_t); \
        } while (0)
    if (!interleaved) {
        if (b_fp32) DISPATCH_GLU_FWD_SCALAR(float, false, true);
        else DISPATCH_GLU_FWD_SCALAR(__nv_bfloat16, false, has_bias);
    } else {
        if (b_fp32) DISPATCH_GLU_FWD_SCALAR(float, true, true);
        else DISPATCH_GLU_FWD_SCALAR(__nv_bfloat16, true, has_bias);
    }
    #undef DISPATCH_GLU_FWD_SCALAR
    #undef DISPATCH_GLU_FWD_SCALAR_E
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> launch_moe_glu_fwd_fp8(
    const at::Tensor& gate_or_gu,
    const std::optional<at::Tensor>& up_opt,
    const std::optional<at::Tensor>& bg_or_bgu,
    const std::optional<at::Tensor>& bu_opt,
    const at::Tensor& sorted_expert_ids,
    at::Tensor& gated,
    int64_t M,
    double alpha,
    double limit,
    bool interleaved,
    cudaStream_t stream
) {
    const int64_t n_valid = gate_or_gu.size(0);
    const int64_t n_blk = (M + 127) >> 7;
    auto u8_opts = gate_or_gu.options().dtype(at::kByte);
    auto f32_opts = gate_or_gu.options().dtype(at::kFloat);
    at::Tensor gate_q = at::empty({n_valid, M}, u8_opts);
    at::Tensor up_q = at::empty({n_valid, M}, u8_opts);
    at::Tensor gate_scales = at::empty({n_valid, n_blk}, f32_opts);
    at::Tensor up_scales = at::empty({n_valid, n_blk}, f32_opts);
    if (n_valid == 0) {
        return {gate_q, up_q, gate_scales, up_scales};
    }

    const bool has_bias = interleaved
        ? (bg_or_bgu.has_value() && bg_or_bgu->defined())
        : (bg_or_bgu.has_value() && bg_or_bgu->defined() && bu_opt.has_value() && bu_opt->defined());
    const bool b_fp32 = has_bias && (bg_or_bgu->scalar_type() == at::kFloat);
    const bool compact_eids = (sorted_expert_ids.scalar_type() == at::kByte);
    auto* g_ptr = reinterpret_cast<const __nv_bfloat16*>(gate_or_gu.data_ptr());
    auto* u_ptr = (!interleaved && up_opt.has_value() && up_opt->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(up_opt->data_ptr())
        : nullptr;
    const void* bg_ptr = has_bias ? bg_or_bgu->data_ptr() : nullptr;
    const void* bu_ptr = (has_bias && !interleaved) ? bu_opt->data_ptr() : nullptr;
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(gated.data_ptr());
    auto* gq_ptr = reinterpret_cast<__nv_fp8_storage_t*>(gate_q.data_ptr());
    auto* uq_ptr = reinterpret_cast<__nv_fp8_storage_t*>(up_q.data_ptr());
    const int threads = choose_fp8_threads(M);

    #define DISPATCH_GLU_FP8(IL, ET) \
        bias_gptoss_glu_fwd_fp8_kernel<IL, ET><<<n_valid, threads, 0, stream>>>( \
            g_ptr, u_ptr, bg_ptr, bu_ptr, sorted_expert_ids.data_ptr<ET>(), \
            o_ptr, gq_ptr, uq_ptr, gate_scales.data_ptr<float>(), up_scales.data_ptr<float>(), \
            n_valid, M, static_cast<float>(alpha), static_cast<float>(limit), has_bias, b_fp32)
    if (!interleaved) {
        if (compact_eids) DISPATCH_GLU_FP8(false, uint8_t);
        else DISPATCH_GLU_FP8(false, int64_t);
    } else {
        if (compact_eids) DISPATCH_GLU_FP8(true, uint8_t);
        else DISPATCH_GLU_FP8(true, int64_t);
    }
    #undef DISPATCH_GLU_FP8
    return {gate_q, up_q, gate_scales, up_scales};
}

inline void launch_moe_unpermute_fwd(
    const at::Tensor& down_raw,
    const std::optional<at::Tensor>& b_down,
    const at::Tensor& sorted_expert_ids,
    const at::Tensor& sorted_weights,
    const at::Tensor& inv_map,
    const std::optional<at::Tensor>& residual,
    at::Tensor& out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int32_t top_k,
    cudaStream_t stream
) {
    const bool has_res = residual.has_value() && residual->defined();
    const bool has_d_bias = b_down.has_value() && b_down->defined();
    const bool b_fp32 = has_d_bias && (b_down->scalar_type() == at::kFloat);
    at::Tensor res_c = has_res ? residual->contiguous() : at::Tensor();
    auto* dr_ptr = reinterpret_cast<const __nv_bfloat16*>(down_raw.data_ptr());
    auto* res_ptr = has_res ? reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr()) : nullptr;
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    const bool compact_idx = (inv_map.scalar_type() == at::kInt);
    const bool use_vec = g_moe_bw_enabled
        && n_rows > 0 && H > 0 && (H & 7) == 0 && top_k <= 16
        && host_aligned16(dr_ptr) && host_aligned16(out_ptr)
        && (!has_res || host_aligned16(res_ptr));
    if (use_vec) {
        dim3 grid((H + 63) / 64, (n_rows + 15) / 16);
        dim3 block(8, 16);
        #define DISPATCH_UNP_VEC_I(BT, HR, HB, ET, MT) \
            bias_weighted_unpermute_fwd_vec_kernel<BT, HR, HB, ET, MT><<<grid, block, 0, stream>>>( \
                dr_ptr, HB ? reinterpret_cast<const BT*>(b_down->data_ptr()) : nullptr, \
                sorted_expert_ids.data_ptr<ET>(), sorted_weights.data_ptr<float>(), \
                inv_map.data_ptr<MT>(), res_ptr, out_ptr, n_rows, n_valid, H, top_k)
        #define DISPATCH_UNP_VEC(BT, HR, HB) \
            do { \
                if (compact_idx) DISPATCH_UNP_VEC_I(BT, HR, HB, uint8_t, int32_t); \
                else DISPATCH_UNP_VEC_I(BT, HR, HB, int64_t, int64_t); \
            } while (0)
        if (!has_d_bias) {
            if (has_res) DISPATCH_UNP_VEC(__nv_bfloat16, true, false);
            else DISPATCH_UNP_VEC(__nv_bfloat16, false, false);
        } else if (b_fp32) {
            if (has_res) DISPATCH_UNP_VEC(float, true, true);
            else DISPATCH_UNP_VEC(float, false, true);
        } else {
            if (has_res) DISPATCH_UNP_VEC(__nv_bfloat16, true, true);
            else DISPATCH_UNP_VEC(__nv_bfloat16, false, true);
        }
        #undef DISPATCH_UNP_VEC
        #undef DISPATCH_UNP_VEC_I
        return;
    }

    const int unp_threads = choose_block_threads(H);
    #define LAUNCH_UNP_SCALAR_I(BT, HR, ET, MT) \
        bias_weighted_unpermute_fwd_kernel<BT, HR, ET, MT><<<n_rows, unp_threads, 0, stream>>>( \
            dr_ptr, has_d_bias ? reinterpret_cast<const BT*>(b_down->data_ptr()) : nullptr, \
            sorted_expert_ids.data_ptr<ET>(), sorted_weights.data_ptr<float>(), \
            inv_map.data_ptr<MT>(), res_ptr, out_ptr, n_rows, n_valid, H, top_k, has_d_bias)
    #define LAUNCH_UNP_SCALAR(BT, HR) \
        do { \
            if (compact_idx) LAUNCH_UNP_SCALAR_I(BT, HR, uint8_t, int32_t); \
            else LAUNCH_UNP_SCALAR_I(BT, HR, int64_t, int64_t); \
        } while (0)
    if (b_fp32) {
        if (has_res) LAUNCH_UNP_SCALAR(float, true); else LAUNCH_UNP_SCALAR(float, false);
    } else {
        if (has_res) LAUNCH_UNP_SCALAR(__nv_bfloat16, true); else LAUNCH_UNP_SCALAR(__nv_bfloat16, false);
    }
    #undef LAUNCH_UNP_SCALAR
    #undef LAUNCH_UNP_SCALAR_I
}

inline void launch_moe_unpermute_bwd(
    const at::Tensor& go,
    const at::Tensor& down_raw,
    const std::optional<at::Tensor>& b_down,
    const at::Tensor& offs,
    const at::Tensor& sorted_expert_ids,
    const at::Tensor& sorted_weights,
    const at::Tensor& sorted_token_idx,
    const at::Tensor& dest,
    at::Tensor& d_down_raw,
    std::optional<at::Tensor>& d_weights_out,
    std::optional<at::Tensor>& d_bd_out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int64_t go_stride,
    int32_t E,
    int32_t top_k,
    bool needs_w,
    bool needs_bd,
    cudaStream_t stream
) {
    const bool has_d_bias = b_down.has_value() && b_down->defined();
    const bool b_fp32 = has_d_bias && (b_down->scalar_type() == at::kFloat);
    const bool need_bd = needs_bd && has_d_bias;
    auto* go_ptr = reinterpret_cast<const __nv_bfloat16*>(go.data_ptr());
    auto* dr_ptr = reinterpret_cast<const __nv_bfloat16*>(down_raw.data_ptr());
    auto* dd_ptr = reinterpret_cast<__nv_bfloat16*>(d_down_raw.data_ptr());

    const bool can_vec = g_moe_bw_enabled
        && n_rows > 0 && H > 0 && H <= 4096 && (H & 7) == 0 && (go_stride & 7) == 0
        && host_aligned16(go_ptr) && host_aligned16(dr_ptr) && host_aligned16(dd_ptr);

    if (can_vec && H <= 3072 && top_k <= 8 && (!need_bd || E <= 4)) {
        const bool use_atomic_bd = !at::globalContext().deterministicAlgorithms();
        const int64_t sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int64_t G = std::min<int64_t>(n_rows, std::max<int64_t>(128, (need_bd ? 2 : 4) * sms));
        const int threads = vec8_block_threads(H);
        const auto f32_opts = go.options().dtype(at::kFloat);

        at::Tensor dw_t = needs_w ? at::empty({n_rows, top_k}, f32_opts) : at::Tensor();
        at::Tensor bd_buf;
        if (need_bd) {
            bd_buf = use_atomic_bd
                ? at::zeros({E, H}, f32_opts)
                : at::empty({E, G, H}, f32_opts);
        }

        #define DISPATCH_UNP_TOK(BT, HB, NW, NBD, ATM) \
            bias_weighted_unpermute_bwd_fused_tok_kernel<BT, HB, NW, NBD, ATM><<<G, threads, 0, stream>>>( \
                go_ptr, dr_ptr, HB ? reinterpret_cast<const BT*>(b_down->data_ptr()) : nullptr, \
                sorted_expert_ids.data_ptr<int64_t>(), sorted_weights.data_ptr<float>(), \
                dest.data_ptr<int32_t>(), dd_ptr, \
                NW ? dw_t.data_ptr<float>() : nullptr, \
                NBD ? bd_buf.data_ptr<float>() : nullptr, \
                n_rows, n_valid, H, go_stride, E, top_k)
        #define DISPATCH_UNP_TOK_FLAGS(BT, HB) \
            do { \
                if (needs_w && need_bd) { \
                    if (use_atomic_bd) DISPATCH_UNP_TOK(BT, HB, true, true, true); \
                    else DISPATCH_UNP_TOK(BT, HB, true, true, false); \
                } else if (needs_w) { \
                    DISPATCH_UNP_TOK(BT, HB, true, false, true); \
                } else if (need_bd) { \
                    if (use_atomic_bd) DISPATCH_UNP_TOK(BT, HB, false, true, true); \
                    else DISPATCH_UNP_TOK(BT, HB, false, true, false); \
                } else { \
                    DISPATCH_UNP_TOK(BT, HB, false, false, true); \
                } \
            } while (0)

        if (!has_d_bias) {
            DISPATCH_UNP_TOK_FLAGS(__nv_bfloat16, false);
        } else if (b_fp32) {
            DISPATCH_UNP_TOK_FLAGS(float, true);
        } else {
            DISPATCH_UNP_TOK_FLAGS(__nv_bfloat16, true);
        }
        #undef DISPATCH_UNP_TOK_FLAGS
        #undef DISPATCH_UNP_TOK

        if (needs_w) d_weights_out = dw_t;
        if (need_bd) {
            if (use_atomic_bd) {
                d_bd_out = b_fp32 ? bd_buf : bd_buf.to(b_down->scalar_type());
            } else {
                at::Tensor dbd_t = at::empty_like(*b_down);
                dbd_t.copy_(bd_buf.sum(1));
                d_bd_out = dbd_t;
            }
        }
        return;
    }

    if (can_vec) {
        const int32_t S_splits = choose_expert_splits(n_valid, E);
        const auto f32_opts = go.options().dtype(at::kFloat);
        at::Tensor d_sw = needs_w ? at::empty({n_valid}, f32_opts) : at::Tensor();
        at::Tensor dbd_t = need_bd ? at::empty_like(*b_down) : at::Tensor();
        at::Tensor p_bd = (need_bd && S_splits > 1) ? at::empty({E, S_splits, H}, f32_opts) : at::Tensor();
        dim3 grid(S_splits, E);

        #define DISPATCH_UNP_STRIPED(BT, HB, NW, NBD) \
            bias_weighted_unpermute_bwd_striped_kernel<BT, HB, NW, NBD><<<grid, 256, 0, stream>>>( \
                go_ptr, dr_ptr, HB ? reinterpret_cast<const BT*>(b_down->data_ptr()) : nullptr, \
                offs.data_ptr<int32_t>(), sorted_weights.data_ptr<float>(), \
                sorted_token_idx.data_ptr<int64_t>(), dd_ptr, \
                NW ? d_sw.data_ptr<float>() : nullptr, \
                (NBD && S_splits > 1) ? p_bd.data_ptr<float>() : nullptr, \
                (NBD && S_splits == 1) ? reinterpret_cast<BT*>(dbd_t.data_ptr()) : nullptr, \
                H, go_stride)
        #define DISPATCH_UNP_STRIPED_FLAGS(BT, HB) \
            do { \
                if (needs_w && need_bd) DISPATCH_UNP_STRIPED(BT, HB, true, true); \
                else if (needs_w) DISPATCH_UNP_STRIPED(BT, HB, true, false); \
                else if (need_bd) DISPATCH_UNP_STRIPED(BT, HB, false, true); \
                else DISPATCH_UNP_STRIPED(BT, HB, false, false); \
            } while (0)

        if (!has_d_bias) {
            DISPATCH_UNP_STRIPED_FLAGS(__nv_bfloat16, false);
        } else if (b_fp32) {
            DISPATCH_UNP_STRIPED_FLAGS(float, true);
        } else {
            DISPATCH_UNP_STRIPED_FLAGS(__nv_bfloat16, true);
        }
        #undef DISPATCH_UNP_STRIPED_FLAGS
        #undef DISPATCH_UNP_STRIPED

        if (needs_w) {
            at::Tensor dw_flat = at::empty({n_rows * top_k}, f32_opts);
            const int64_t n_slots = n_rows * top_k;
            scatter_weight_grad_kernel<<<(n_slots + 255) / 256, 256, 0, stream>>>(
                d_sw.data_ptr<float>(), dest.data_ptr<int32_t>(),
                dw_flat.data_ptr<float>(), n_slots, n_valid);
            d_weights_out = dw_flat.view({n_rows, top_k});
        }
        if (need_bd) {
            if (S_splits > 1) {
                dim3 rgrid((H + 255) / 256, E);
                if (b_fp32) {
                    reduce_bias_partials_1_kernel<float><<<rgrid, 256, 0, stream>>>(
                        p_bd.data_ptr<float>(), dbd_t.data_ptr<float>(), S_splits, H);
                } else {
                    reduce_bias_partials_1_kernel<__nv_bfloat16><<<rgrid, 256, 0, stream>>>(
                        p_bd.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dbd_t.data_ptr()), S_splits, H);
                }
            }
            d_bd_out = dbd_t;
        }
        return;
    }

    at::Tensor d_sw = needs_w ? at::empty({n_valid}, go.options().dtype(at::kFloat)) : at::Tensor();
    if (b_fp32) {
        bias_weighted_unpermute_bwd_kernel<float><<<n_valid, choose_block_threads(H), 0, stream>>>(
            go_ptr, dr_ptr, b_down->data_ptr<float>(), sorted_expert_ids.data_ptr<int64_t>(),
            sorted_weights.data_ptr<float>(), sorted_token_idx.data_ptr<int64_t>(),
            dd_ptr, needs_w ? d_sw.data_ptr<float>() : nullptr,
            n_valid, H, go_stride, true, needs_w);
    } else {
        bias_weighted_unpermute_bwd_kernel<__nv_bfloat16><<<n_valid, choose_block_threads(H), 0, stream>>>(
            go_ptr, dr_ptr, has_d_bias ? reinterpret_cast<const __nv_bfloat16*>(b_down->data_ptr()) : nullptr,
            sorted_expert_ids.data_ptr<int64_t>(), sorted_weights.data_ptr<float>(),
            sorted_token_idx.data_ptr<int64_t>(), dd_ptr, needs_w ? d_sw.data_ptr<float>() : nullptr,
            n_valid, H, go_stride, has_d_bias, needs_w);
    }

    if (needs_w) {
        at::Tensor dw_flat = at::empty({n_rows * top_k}, go.options().dtype(at::kFloat));
        const int64_t n_slots = n_rows * top_k;
        scatter_weight_grad_kernel<<<(n_slots + 255) / 256, 256, 0, stream>>>(
            d_sw.data_ptr<float>(), dest.data_ptr<int32_t>(),
            dw_flat.data_ptr<float>(), n_slots, n_valid);
        d_weights_out = dw_flat.view({n_rows, top_k});
    }

    if (need_bd) {
        at::Tensor dbd_t = at::empty_like(*b_down);
        dim3 grid((H + 31) / 32, E);
        dim3 block(32, 8);
        if (b_fp32) {
            segment_bias_grad_1_kernel<float><<<grid, block, 0, stream>>>(
                dd_ptr, offs.data_ptr<int32_t>(), dbd_t.data_ptr<float>(), E, H);
        } else {
            segment_bias_grad_1_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
                dd_ptr, offs.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(dbd_t.data_ptr()), E, H);
        }
        d_bd_out = dbd_t;
    }
}

inline void launch_moe_glu_bwd(
    const at::Tensor& gate_or_gu,
    const std::optional<at::Tensor>& up_opt,
    const std::optional<at::Tensor>& bg_or_bgu,
    const std::optional<at::Tensor>& bu_opt,
    const at::Tensor& offs,
    const at::Tensor& sorted_expert_ids,
    const at::Tensor& d_gated,
    at::Tensor& dgate_or_dgu,
    std::optional<at::Tensor> dup_opt,
    std::optional<at::Tensor>& d_bg_out,
    std::optional<at::Tensor>& d_bu_out,
    int32_t E,
    int64_t M,
    double alpha,
    double limit,
    bool interleaved,
    bool needs_bg,
    bool needs_bu,
    cudaStream_t stream
) {
    const int64_t n_valid = gate_or_gu.size(0);
    const bool has_bias = interleaved
        ? (bg_or_bgu.has_value() && bg_or_bgu->defined())
        : (bg_or_bgu.has_value() && bg_or_bgu->defined() && bu_opt.has_value() && bu_opt->defined());
    const bool b_fp32 = has_bias && (bg_or_bgu->scalar_type() == at::kFloat);
    const bool need_bgrad = (interleaved ? needs_bg : (needs_bg || needs_bu)) && has_bias;

    auto* g_ptr = reinterpret_cast<const __nv_bfloat16*>(gate_or_gu.data_ptr());
    auto* u_ptr = (!interleaved && up_opt.has_value() && up_opt->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(up_opt->data_ptr())
        : nullptr;
    auto* dout_ptr = reinterpret_cast<const __nv_bfloat16*>(d_gated.data_ptr());
    auto* dg_ptr = reinterpret_cast<__nv_bfloat16*>(dgate_or_dgu.data_ptr());
    auto* du_ptr = (!interleaved && dup_opt.has_value() && dup_opt->defined())
        ? reinterpret_cast<__nv_bfloat16*>(dup_opt->data_ptr())
        : nullptr;

    const bool use_vec = g_moe_bw_enabled
        && n_valid > 0 && M > 0 && (M & 7) == 0
        && host_aligned16(g_ptr) && host_aligned16(dout_ptr) && host_aligned16(dg_ptr)
        && (interleaved || (host_aligned16(u_ptr) && host_aligned16(du_ptr)))
        && (interleaved || !has_bias || bg_or_bgu->scalar_type() == bu_opt->scalar_type());
    if (use_vec) {
        const int32_t S_splits = choose_expert_splits(n_valid, E);
        const auto f32_opts = d_gated.options().dtype(at::kFloat);
        at::Tensor dbg_t = need_bgrad ? at::empty_like(*bg_or_bgu) : at::Tensor();
        at::Tensor dbu_t = (need_bgrad && !interleaved) ? at::empty_like(*bu_opt) : at::Tensor();
        at::Tensor p0 = (need_bgrad && S_splits > 1)
            ? at::empty({E, S_splits, interleaved ? (2 * M) : M}, f32_opts)
            : at::Tensor();
        at::Tensor p1 = (need_bgrad && !interleaved && S_splits > 1)
            ? at::empty({E, S_splits, M}, f32_opts)
            : at::Tensor();

        dim3 grid((M + 63) / 64, S_splits, E);
        dim3 block(8, 32);
        #define DISPATCH_GLU_BWD_VEC(BT, IL, HB, NB) \
            bias_gptoss_glu_bwd_fused_kernel<BT, IL, HB, NB><<<grid, block, 0, stream>>>( \
                g_ptr, u_ptr, \
                HB ? reinterpret_cast<const BT*>(bg_or_bgu->data_ptr()) : nullptr, \
                (HB && !IL) ? reinterpret_cast<const BT*>(bu_opt->data_ptr()) : nullptr, \
                offs.data_ptr<int32_t>(), dout_ptr, dg_ptr, du_ptr, \
                (NB && S_splits > 1) ? p0.data_ptr<float>() : nullptr, \
                (NB && !IL && S_splits > 1) ? p1.data_ptr<float>() : nullptr, \
                (NB && S_splits == 1) ? reinterpret_cast<BT*>(dbg_t.data_ptr()) : nullptr, \
                (NB && !IL && S_splits == 1) ? reinterpret_cast<BT*>(dbu_t.data_ptr()) : nullptr, \
                M, static_cast<float>(alpha), static_cast<float>(limit))

        if (!interleaved) {
            if (!has_bias) {
                DISPATCH_GLU_BWD_VEC(__nv_bfloat16, false, false, false);
            } else if (b_fp32) {
                if (need_bgrad) DISPATCH_GLU_BWD_VEC(float, false, true, true);
                else DISPATCH_GLU_BWD_VEC(float, false, true, false);
            } else {
                if (need_bgrad) DISPATCH_GLU_BWD_VEC(__nv_bfloat16, false, true, true);
                else DISPATCH_GLU_BWD_VEC(__nv_bfloat16, false, true, false);
            }
        } else {
            if (!has_bias) {
                DISPATCH_GLU_BWD_VEC(__nv_bfloat16, true, false, false);
            } else if (b_fp32) {
                if (need_bgrad) DISPATCH_GLU_BWD_VEC(float, true, true, true);
                else DISPATCH_GLU_BWD_VEC(float, true, true, false);
            } else {
                if (need_bgrad) DISPATCH_GLU_BWD_VEC(__nv_bfloat16, true, true, true);
                else DISPATCH_GLU_BWD_VEC(__nv_bfloat16, true, true, false);
            }
        }
        #undef DISPATCH_GLU_BWD_VEC

        if (need_bgrad) {
            if (S_splits > 1) {
                if (!interleaved) {
                    dim3 rgrid((M + 255) / 256, E);
                    if (b_fp32) {
                        reduce_bias_partials_2_kernel<float><<<rgrid, 256, 0, stream>>>(
                            p0.data_ptr<float>(), p1.data_ptr<float>(),
                            dbg_t.data_ptr<float>(), dbu_t.data_ptr<float>(), S_splits, M);
                    } else {
                        reduce_bias_partials_2_kernel<__nv_bfloat16><<<rgrid, 256, 0, stream>>>(
                            p0.data_ptr<float>(), p1.data_ptr<float>(),
                            reinterpret_cast<__nv_bfloat16*>(dbg_t.data_ptr()),
                            reinterpret_cast<__nv_bfloat16*>(dbu_t.data_ptr()), S_splits, M);
                    }
                } else {
                    const int64_t M2 = 2 * M;
                    dim3 rgrid((M2 + 255) / 256, E);
                    if (b_fp32) {
                        reduce_bias_partials_1_kernel<float><<<rgrid, 256, 0, stream>>>(
                            p0.data_ptr<float>(), dbg_t.data_ptr<float>(), S_splits, M2);
                    } else {
                        reduce_bias_partials_1_kernel<__nv_bfloat16><<<rgrid, 256, 0, stream>>>(
                            p0.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dbg_t.data_ptr()), S_splits, M2);
                    }
                }
            }
            if (needs_bg) d_bg_out = dbg_t;
            if (!interleaved && needs_bu) d_bu_out = dbu_t;
        }
        return;
    }

    if (!interleaved) {
        if (b_fp32) {
            bias_gptoss_glu_bwd_kernel<float, false><<<n_valid, choose_block_threads(M), 0, stream>>>(
                g_ptr, u_ptr, bg_or_bgu->data_ptr<float>(), bu_opt->data_ptr<float>(),
                sorted_expert_ids.data_ptr<int64_t>(), dout_ptr, dg_ptr, du_ptr,
                n_valid, M, static_cast<float>(alpha), static_cast<float>(limit), true);
        } else {
            bias_gptoss_glu_bwd_kernel<__nv_bfloat16, false><<<n_valid, choose_block_threads(M), 0, stream>>>(
                g_ptr, u_ptr,
                has_bias ? reinterpret_cast<const __nv_bfloat16*>(bg_or_bgu->data_ptr()) : nullptr,
                has_bias ? reinterpret_cast<const __nv_bfloat16*>(bu_opt->data_ptr()) : nullptr,
                sorted_expert_ids.data_ptr<int64_t>(), dout_ptr, dg_ptr, du_ptr,
                n_valid, M, static_cast<float>(alpha), static_cast<float>(limit), has_bias);
        }
        if (need_bgrad) {
            at::Tensor dbg_t = at::empty_like(*bg_or_bgu);
            at::Tensor dbu_t = at::empty_like(*bu_opt);
            dim3 grid((M + 31) / 32, E);
            dim3 block(32, 8);
            if (b_fp32) {
                segment_bias_grad_2_kernel<float><<<grid, block, 0, stream>>>(
                    dg_ptr, du_ptr, offs.data_ptr<int32_t>(), dbg_t.data_ptr<float>(), dbu_t.data_ptr<float>(), E, M);
            } else {
                segment_bias_grad_2_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
                    dg_ptr, du_ptr, offs.data_ptr<int32_t>(),
                    reinterpret_cast<__nv_bfloat16*>(dbg_t.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(dbu_t.data_ptr()), E, M);
            }
            if (needs_bg) d_bg_out = dbg_t;
            if (needs_bu) d_bu_out = dbu_t;
        }
    } else {
        if (b_fp32) {
            bias_gptoss_glu_bwd_kernel<float, true><<<n_valid, choose_block_threads(M), 0, stream>>>(
                g_ptr, nullptr, bg_or_bgu->data_ptr<float>(), nullptr,
                sorted_expert_ids.data_ptr<int64_t>(), dout_ptr, dg_ptr, nullptr,
                n_valid, M, static_cast<float>(alpha), static_cast<float>(limit), true);
        } else {
            bias_gptoss_glu_bwd_kernel<__nv_bfloat16, true><<<n_valid, choose_block_threads(M), 0, stream>>>(
                g_ptr, nullptr,
                has_bias ? reinterpret_cast<const __nv_bfloat16*>(bg_or_bgu->data_ptr()) : nullptr, nullptr,
                sorted_expert_ids.data_ptr<int64_t>(), dout_ptr, dg_ptr, nullptr,
                n_valid, M, static_cast<float>(alpha), static_cast<float>(limit), has_bias);
        }
        if (need_bgrad) {
            const int64_t M2 = 2 * M;
            at::Tensor dbgu_t = at::empty_like(*bg_or_bgu);
            dim3 grid((M2 + 31) / 32, E);
            dim3 block(32, 8);
            if (b_fp32) {
                segment_bias_grad_1_kernel<float><<<grid, block, 0, stream>>>(
                    dg_ptr, offs.data_ptr<int32_t>(), dbgu_t.data_ptr<float>(), E, M2);
            } else {
                segment_bias_grad_1_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
                    dg_ptr, offs.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(dbgu_t.data_ptr()), E, M2);
            }
            d_bg_out = dbgu_t;
        }
    }
}

inline void launch_moe_gather_reduce_bwd(
    const at::Tensor& src0,
    const std::optional<at::Tensor>& src1_opt,
    const at::Tensor& inv_map,
    at::Tensor& out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int32_t top_k,
    bool two_src,
    cudaStream_t stream
) {
    auto* s0_ptr = reinterpret_cast<const __nv_bfloat16*>(src0.data_ptr());
    auto* s1_ptr = (two_src && src1_opt.has_value() && src1_opt->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(src1_opt->data_ptr())
        : nullptr;
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    const bool compact_idx = (inv_map.scalar_type() == at::kInt);
    const bool use_vec = g_moe_bw_enabled
        && n_rows > 0 && H > 0 && (H & 7) == 0 && top_k <= 16
        && host_aligned16(s0_ptr) && host_aligned16(o_ptr)
        && (!two_src || host_aligned16(s1_ptr));
    if (use_vec) {
        dim3 grid((H + 63) / 64, (n_rows + 15) / 16);
        dim3 block(8, 16);
        if (two_src) {
            if (compact_idx) {
                gather_reduce_bwd_vec_kernel<true, int32_t><<<grid, block, 0, stream>>>(
                    s0_ptr, s1_ptr, inv_map.data_ptr<int32_t>(), o_ptr, n_rows, n_valid, H, top_k);
            } else {
                gather_reduce_bwd_vec_kernel<true, int64_t><<<grid, block, 0, stream>>>(
                    s0_ptr, s1_ptr, inv_map.data_ptr<int64_t>(), o_ptr, n_rows, n_valid, H, top_k);
            }
        } else {
            if (compact_idx) {
                gather_reduce_bwd_vec_kernel<false, int32_t><<<grid, block, 0, stream>>>(
                    s0_ptr, nullptr, inv_map.data_ptr<int32_t>(), o_ptr, n_rows, n_valid, H, top_k);
            } else {
                gather_reduce_bwd_vec_kernel<false, int64_t><<<grid, block, 0, stream>>>(
                    s0_ptr, nullptr, inv_map.data_ptr<int64_t>(), o_ptr, n_rows, n_valid, H, top_k);
            }
        }
        return;
    }

    if (two_src) {
        if (compact_idx) {
            gather_reduce_bwd_kernel<true, int32_t><<<n_rows, choose_block_threads(H), 0, stream>>>(
                s0_ptr, s1_ptr, inv_map.data_ptr<int32_t>(), o_ptr, n_rows, n_valid, H, top_k);
        } else {
            gather_reduce_bwd_kernel<true, int64_t><<<n_rows, choose_block_threads(H), 0, stream>>>(
                s0_ptr, s1_ptr, inv_map.data_ptr<int64_t>(), o_ptr, n_rows, n_valid, H, top_k);
        }
    } else {
        if (compact_idx) {
            gather_reduce_bwd_kernel<false, int32_t><<<n_rows, choose_block_threads(H), 0, stream>>>(
                s0_ptr, nullptr, inv_map.data_ptr<int32_t>(), o_ptr, n_rows, n_valid, H, top_k);
        } else {
            gather_reduce_bwd_kernel<false, int64_t><<<n_rows, choose_block_threads(H), 0, stream>>>(
                s0_ptr, nullptr, inv_map.data_ptr<int64_t>(), o_ptr, n_rows, n_valid, H, top_k);
        }
    }
}

inline void launch_moe_unpermute_bwd_adjoint(
    const at::Tensor& go,
    const std::optional<at::Tensor>& b_down,
    const at::Tensor& offs,
    const at::Tensor& sorted_expert_ids,
    const at::Tensor& sorted_weights,
    const at::Tensor& sorted_token_idx,
    const at::Tensor& dest,
    at::Tensor& g_sorted,
    std::optional<at::Tensor>& d_w_bias_out,
    std::optional<at::Tensor>& d_bd_out,
    int64_t n_rows,
    int64_t n_valid,
    int64_t H,
    int64_t go_stride,
    int32_t E,
    int32_t top_k,
    bool needs_w,
    bool needs_bd,
    cudaStream_t stream
) {
    const bool has_d_bias = b_down.has_value() && b_down->defined();
    const bool b_fp32 = has_d_bias && (b_down->scalar_type() == at::kFloat);
    const bool need_bd = needs_bd && has_d_bias;
    const bool need_w_bias = needs_w && has_d_bias;
    const bool compact_idx = (sorted_expert_ids.scalar_type() == at::kByte);
    auto* go_ptr = reinterpret_cast<const __nv_bfloat16*>(go.data_ptr());
    auto* gs_ptr = reinterpret_cast<__nv_bfloat16*>(g_sorted.data_ptr());
    const void* bd_ptr = has_d_bias ? b_down->data_ptr() : nullptr;

    const auto f32_opts = go.options().dtype(at::kFloat);
    at::Tensor dwb_t = need_w_bias ? at::empty({n_valid}, f32_opts) : at::Tensor();

    const bool can_tok = g_moe_bw_enabled
        && n_rows > 0 && H > 0 && H <= 3072 && (H & 7) == 0 && (go_stride & 7) == 0
        && top_k <= 8 && (!need_bd || E <= 4)
        && host_aligned16(go_ptr) && host_aligned16(gs_ptr);
    if (can_tok) {
        const bool use_atomic_bd = !at::globalContext().deterministicAlgorithms();
        const int64_t sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int64_t G = std::min<int64_t>(n_rows, std::max<int64_t>(128, (need_bd ? 2 : 4) * sms));
        const int threads = vec8_block_threads(H);
        at::Tensor bd_buf;
        if (need_bd) {
            bd_buf = use_atomic_bd ? at::zeros({E, H}, f32_opts) : at::empty({E, G, H}, f32_opts);
        }
        #define DISPATCH_ADJ_TOK(NW, NBD, ET) \
            unpermute_bwd_adjoint_tok_kernel<NW, NBD, ET><<<G, threads, 0, stream>>>( \
                go_ptr, bd_ptr, sorted_expert_ids.data_ptr<ET>(), sorted_weights.data_ptr<float>(), \
                dest.data_ptr<int32_t>(), gs_ptr, \
                need_w_bias ? dwb_t.data_ptr<float>() : nullptr, \
                NBD ? bd_buf.data_ptr<float>() : nullptr, \
                n_rows, n_valid, H, go_stride, E, top_k, has_d_bias, b_fp32, use_atomic_bd)
        #define DISPATCH_ADJ_TOK_E(ET) \
            do { \
                if (need_w_bias && need_bd) DISPATCH_ADJ_TOK(true, true, ET); \
                else if (need_w_bias) DISPATCH_ADJ_TOK(true, false, ET); \
                else if (need_bd) DISPATCH_ADJ_TOK(false, true, ET); \
                else DISPATCH_ADJ_TOK(false, false, ET); \
            } while (0)
        if (compact_idx) DISPATCH_ADJ_TOK_E(uint8_t);
        else DISPATCH_ADJ_TOK_E(int64_t);
        #undef DISPATCH_ADJ_TOK_E
        #undef DISPATCH_ADJ_TOK

        if (need_w_bias) d_w_bias_out = dwb_t;
        if (need_bd) {
            if (use_atomic_bd) {
                d_bd_out = b_fp32 ? bd_buf : bd_buf.to(b_down->scalar_type());
            } else {
                at::Tensor dbd_t = at::empty_like(*b_down);
                dbd_t.copy_(bd_buf.sum(1));
                d_bd_out = dbd_t;
            }
        }
        return;
    }

    const int threads = choose_block_threads(H);
    if (compact_idx) {
        unpermute_bwd_adjoint_row_kernel<int32_t, uint8_t><<<n_valid, threads, 0, stream>>>(
            go_ptr, bd_ptr, sorted_expert_ids.data_ptr<uint8_t>(), sorted_token_idx.data_ptr<int32_t>(),
            gs_ptr, need_w_bias ? dwb_t.data_ptr<float>() : nullptr, n_valid, H, go_stride, need_w_bias, b_fp32);
    } else {
        unpermute_bwd_adjoint_row_kernel<int64_t, int64_t><<<n_valid, threads, 0, stream>>>(
            go_ptr, bd_ptr, sorted_expert_ids.data_ptr<int64_t>(), sorted_token_idx.data_ptr<int64_t>(),
            gs_ptr, need_w_bias ? dwb_t.data_ptr<float>() : nullptr, n_valid, H, go_stride, need_w_bias, b_fp32);
    }
    if (need_w_bias) d_w_bias_out = dwb_t;

    if (need_bd) {
        at::Tensor dbd_t = at::empty_like(*b_down);
        dim3 grid((H + 31) / 32, E);
        dim3 block(32, 8);
        if (b_fp32) {
            segment_weighted_bias_grad_kernel<float><<<grid, block, 0, stream>>>(
                gs_ptr, sorted_weights.data_ptr<float>(), offs.data_ptr<int32_t>(),
                dbd_t.data_ptr<float>(), E, H);
        } else {
            segment_weighted_bias_grad_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
                gs_ptr, sorted_weights.data_ptr<float>(), offs.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(dbd_t.data_ptr()), E, H);
        }
        d_bd_out = dbd_t;
    }
}

inline void launch_moe_glu_bwd_mem(
    const at::Tensor& g_saved,
    const std::optional<at::Tensor>& u_saved_opt,
    const std::optional<at::Tensor>& g_scales_opt,
    const std::optional<at::Tensor>& u_scales_opt,
    const std::optional<at::Tensor>& bg_or_bgu,
    const std::optional<at::Tensor>& bu_opt,
    const at::Tensor& offs,
    const at::Tensor& sorted_expert_ids,
    const std::optional<at::Tensor>& d_in_opt,
    const at::Tensor& sorted_weights,
    const std::optional<at::Tensor>& d_w_bias_opt,
    std::optional<at::Tensor>& dgate_or_dgu_out,
    std::optional<at::Tensor>& dup_out,
    std::optional<at::Tensor>& w_gated_out,
    std::optional<at::Tensor>& d_sw_out,
    std::optional<at::Tensor>& d_bg_out,
    std::optional<at::Tensor>& d_bu_out,
    int32_t E,
    int64_t M,
    double alpha,
    double limit,
    bool interleaved,
    bool fp8_saved_acts,
    bool adjoint,
    bool needs_w,
    bool needs_wd,
    bool need_gu,
    bool needs_bg,
    bool needs_bu,
    cudaStream_t stream
) {
    const int64_t n_valid = g_saved.size(0);
    const bool has_bias = interleaved
        ? (bg_or_bgu.has_value() && bg_or_bgu->defined())
        : (bg_or_bgu.has_value() && bg_or_bgu->defined() && bu_opt.has_value() && bu_opt->defined());
    const bool b_fp32 = has_bias && (bg_or_bgu->scalar_type() == at::kFloat);
    const bool need_bgrad = need_gu && (interleaved ? needs_bg : (needs_bg || needs_bu)) && has_bias;
    const auto bf16_opts = sorted_weights.options().dtype(at::kBFloat16);
    const auto f32_opts = sorted_weights.options().dtype(at::kFloat);

    at::Tensor dgate_t = need_gu ? at::empty({n_valid, interleaved ? (2 * M) : M}, bf16_opts) : at::Tensor();
    at::Tensor dup_t = (need_gu && !interleaved) ? at::empty({n_valid, M}, bf16_opts) : at::Tensor();
    at::Tensor wg_t = (adjoint && needs_wd) ? at::empty({n_valid, M}, bf16_opts) : at::Tensor();
    at::Tensor dsw_t = (adjoint && needs_w) ? at::empty({n_valid}, f32_opts) : at::Tensor();

    const void* g_ptr = g_saved.data_ptr();
    const void* u_ptr = (u_saved_opt.has_value() && u_saved_opt->defined()) ? u_saved_opt->data_ptr() : nullptr;
    const float* gs_ptr = (fp8_saved_acts && g_scales_opt.has_value() && g_scales_opt->defined())
        ? g_scales_opt->data_ptr<float>() : nullptr;
    const float* us_ptr = (fp8_saved_acts && u_scales_opt.has_value() && u_scales_opt->defined())
        ? u_scales_opt->data_ptr<float>() : nullptr;
    const void* bg_ptr = has_bias ? bg_or_bgu->data_ptr() : nullptr;
    const void* bu_ptr = (has_bias && !interleaved) ? bu_opt->data_ptr() : nullptr;
    const __nv_bfloat16* din_ptr = (d_in_opt.has_value() && d_in_opt->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(d_in_opt->data_ptr()) : nullptr;
    const float* dwb_ptr = (adjoint && needs_w && d_w_bias_opt.has_value() && d_w_bias_opt->defined())
        ? d_w_bias_opt->data_ptr<float>() : nullptr;

    if (M <= 4096) {
        const int32_t S_splits = choose_expert_splits(n_valid, E);
        at::Tensor dbg_t = need_bgrad ? at::empty_like(*bg_or_bgu) : at::Tensor();
        at::Tensor dbu_t = (need_bgrad && !interleaved) ? at::empty_like(*bu_opt) : at::Tensor();
        at::Tensor p0 = (need_bgrad && S_splits > 1)
            ? at::empty({E, S_splits, interleaved ? (2 * M) : M}, f32_opts) : at::Tensor();
        at::Tensor p1 = (need_bgrad && !interleaved && S_splits > 1)
            ? at::empty({E, S_splits, M}, f32_opts) : at::Tensor();

        dim3 grid(S_splits, E);
        const int threads = choose_glu_striped_threads(M);
        #define DISPATCH_STRIPED(IL, FP) \
            gptoss_glu_bwd_striped_kernel<IL, FP><<<grid, threads, 0, stream>>>( \
                g_ptr, u_ptr, gs_ptr, us_ptr, bg_ptr, bu_ptr, offs.data_ptr<int32_t>(), \
                din_ptr, sorted_weights.data_ptr<float>(), dwb_ptr, \
                need_gu ? reinterpret_cast<__nv_bfloat16*>(dgate_t.data_ptr()) : nullptr, \
                (need_gu && !IL) ? reinterpret_cast<__nv_bfloat16*>(dup_t.data_ptr()) : nullptr, \
                (adjoint && needs_wd) ? reinterpret_cast<__nv_bfloat16*>(wg_t.data_ptr()) : nullptr, \
                (adjoint && needs_w) ? dsw_t.data_ptr<float>() : nullptr, \
                (need_bgrad && S_splits > 1) ? p0.data_ptr<float>() : nullptr, \
                (need_bgrad && !IL && S_splits > 1) ? p1.data_ptr<float>() : nullptr, \
                (need_bgrad && S_splits == 1) ? dbg_t.data_ptr() : nullptr, \
                (need_bgrad && !IL && S_splits == 1) ? dbu_t.data_ptr() : nullptr, \
                M, static_cast<float>(alpha), static_cast<float>(limit), \
                adjoint, has_bias, b_fp32, needs_w, needs_wd, need_gu, need_bgrad)
        if (!interleaved) {
            if (fp8_saved_acts) DISPATCH_STRIPED(false, true);
            else DISPATCH_STRIPED(false, false);
        } else {
            if (fp8_saved_acts) DISPATCH_STRIPED(true, true);
            else DISPATCH_STRIPED(true, false);
        }
        #undef DISPATCH_STRIPED

        if (need_bgrad) {
            if (S_splits > 1) {
                if (!interleaved) {
                    dim3 rgrid((M + 255) / 256, E);
                    if (b_fp32) {
                        reduce_bias_partials_2_kernel<float><<<rgrid, 256, 0, stream>>>(
                            p0.data_ptr<float>(), p1.data_ptr<float>(),
                            dbg_t.data_ptr<float>(), dbu_t.data_ptr<float>(), S_splits, M);
                    } else {
                        reduce_bias_partials_2_kernel<__nv_bfloat16><<<rgrid, 256, 0, stream>>>(
                            p0.data_ptr<float>(), p1.data_ptr<float>(),
                            reinterpret_cast<__nv_bfloat16*>(dbg_t.data_ptr()),
                            reinterpret_cast<__nv_bfloat16*>(dbu_t.data_ptr()), S_splits, M);
                    }
                } else {
                    const int64_t M2 = 2 * M;
                    dim3 rgrid((M2 + 255) / 256, E);
                    if (b_fp32) {
                        reduce_bias_partials_1_kernel<float><<<rgrid, 256, 0, stream>>>(
                            p0.data_ptr<float>(), dbg_t.data_ptr<float>(), S_splits, M2);
                    } else {
                        reduce_bias_partials_1_kernel<__nv_bfloat16><<<rgrid, 256, 0, stream>>>(
                            p0.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dbg_t.data_ptr()), S_splits, M2);
                    }
                }
            }
            if (needs_bg) d_bg_out = dbg_t;
            if (!interleaved && needs_bu) d_bu_out = dbu_t;
        }
    } else {
        const bool compact_eids = (sorted_expert_ids.scalar_type() == at::kByte);
        const int threads = choose_block_threads(M);
        #define DISPATCH_ROW_FB(IL, FP, ET) \
            gptoss_glu_bwd_row_fallback_kernel<IL, FP, ET><<<n_valid, threads, 0, stream>>>( \
                g_ptr, u_ptr, gs_ptr, us_ptr, bg_ptr, bu_ptr, sorted_expert_ids.data_ptr<ET>(), \
                din_ptr, sorted_weights.data_ptr<float>(), dwb_ptr, \
                need_gu ? reinterpret_cast<__nv_bfloat16*>(dgate_t.data_ptr()) : nullptr, \
                (need_gu && !IL) ? reinterpret_cast<__nv_bfloat16*>(dup_t.data_ptr()) : nullptr, \
                (adjoint && needs_wd) ? reinterpret_cast<__nv_bfloat16*>(wg_t.data_ptr()) : nullptr, \
                (adjoint && needs_w) ? dsw_t.data_ptr<float>() : nullptr, \
                n_valid, M, static_cast<float>(alpha), static_cast<float>(limit), \
                adjoint, has_bias, b_fp32, needs_w, needs_wd, need_gu)
        #define DISPATCH_ROW_FB_E(IL, FP) \
            do { \
                if (compact_eids) DISPATCH_ROW_FB(IL, FP, uint8_t); \
                else DISPATCH_ROW_FB(IL, FP, int64_t); \
            } while (0)
        if (!interleaved) {
            if (fp8_saved_acts) DISPATCH_ROW_FB_E(false, true);
            else DISPATCH_ROW_FB_E(false, false);
        } else {
            if (fp8_saved_acts) DISPATCH_ROW_FB_E(true, true);
            else DISPATCH_ROW_FB_E(true, false);
        }
        #undef DISPATCH_ROW_FB_E
        #undef DISPATCH_ROW_FB

        if (need_bgrad) {
            if (!interleaved) {
                at::Tensor dbg_t = at::empty_like(*bg_or_bgu);
                at::Tensor dbu_t = at::empty_like(*bu_opt);
                dim3 rgrid((M + 31) / 32, E);
                dim3 rblock(32, 8);
                if (b_fp32) {
                    segment_bias_grad_2_kernel<float><<<rgrid, rblock, 0, stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(dgate_t.data_ptr()),
                        reinterpret_cast<const __nv_bfloat16*>(dup_t.data_ptr()),
                        offs.data_ptr<int32_t>(), dbg_t.data_ptr<float>(), dbu_t.data_ptr<float>(), E, M);
                } else {
                    segment_bias_grad_2_kernel<__nv_bfloat16><<<rgrid, rblock, 0, stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(dgate_t.data_ptr()),
                        reinterpret_cast<const __nv_bfloat16*>(dup_t.data_ptr()),
                        offs.data_ptr<int32_t>(),
                        reinterpret_cast<__nv_bfloat16*>(dbg_t.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(dbu_t.data_ptr()), E, M);
                }
                if (needs_bg) d_bg_out = dbg_t;
                if (needs_bu) d_bu_out = dbu_t;
            } else {
                const int64_t M2 = 2 * M;
                at::Tensor dbgu_t = at::empty_like(*bg_or_bgu);
                dim3 rgrid((M2 + 31) / 32, E);
                dim3 rblock(32, 8);
                if (b_fp32) {
                    segment_bias_grad_1_kernel<float><<<rgrid, rblock, 0, stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(dgate_t.data_ptr()),
                        offs.data_ptr<int32_t>(), dbgu_t.data_ptr<float>(), E, M2);
                } else {
                    segment_bias_grad_1_kernel<__nv_bfloat16><<<rgrid, rblock, 0, stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(dgate_t.data_ptr()),
                        offs.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(dbgu_t.data_ptr()), E, M2);
                }
                if (needs_bg) d_bg_out = dbgu_t;
            }
        }
    }
    if (need_gu) {
        dgate_or_dgu_out = dgate_t;
        if (!interleaved) dup_out = dup_t;
    }
    if (adjoint && needs_wd) w_gated_out = wg_t;
    if (adjoint && needs_w) d_sw_out = dsw_t;
}

// Grouped-GEMM MoE Forward (H200 / Blackwell SM90+ de-interleaved layout)
std::vector<at::Tensor> moe_grouped_fwd(
    const at::Tensor& tokens,
    const at::Tensor& experts,
    const at::Tensor& weights,
    const at::Tensor& w_gate,
    const std::optional<at::Tensor>& b_gate,
    const at::Tensor& w_up,
    const std::optional<at::Tensor>& b_up,
    const at::Tensor& w_down,
    const std::optional<at::Tensor>& b_down,
    double alpha,
    double limit,
    int64_t n_local,
    int64_t n_valid,
    const std::optional<at::Tensor>& residual,
    const std::optional<at::Tensor>& host_offs_opt
) {
    c10::cuda::CUDAGuard device_guard(tokens.device());
    const int64_t n_rows = tokens.size(0);
    const int64_t H = tokens.size(1);
    const int64_t M = w_gate.size(2);
    const int32_t top_k = static_cast<int32_t>(experts.size(1));
    const bool has_res = residual.has_value() && residual->defined();

    auto [sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest] =
        launch_moe_sort_and_gather(tokens, experts, weights, n_local, n_valid);

    if (n_valid == 0) {
        at::Tensor out = has_res ? residual->clone() : at::zeros_like(tokens);
        at::Tensor empty_m = at::empty({0, M}, tokens.options());
        at::Tensor empty_h = at::empty({0, H}, tokens.options());
        return {out, sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest,
                empty_m, empty_m, empty_m, empty_h};
    }

    at::Tensor wg = (w_gate.scalar_type() == at::kBFloat16) ? w_gate : w_gate.to(at::kBFloat16);
    at::Tensor wu = (w_up.scalar_type() == at::kBFloat16) ? w_up : w_up.to(at::kBFloat16);
    at::Tensor wd = (w_down.scalar_type() == at::kBFloat16) ? w_down : w_down.to(at::kBFloat16);

    at::Tensor gate_raw = tg_grouped_mm(0, wg, sorted_tokens, offs, host_offs_opt, n_valid, H, M);
    at::Tensor up_raw = tg_grouped_mm(0, wu, sorted_tokens, offs, host_offs_opt, n_valid, H, M);
    at::Tensor gated = at::empty({n_valid, M}, tokens.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_moe_glu_fwd(
        gate_raw, up_raw, b_gate, b_up, offs, sorted_expert_ids, gated,
        static_cast<int32_t>(n_local), M, alpha, limit, /*interleaved=*/false, stream);

    at::Tensor down_raw = tg_grouped_mm(0, wd, gated, offs, host_offs_opt, n_valid, M, H);
    at::Tensor out = at::empty({n_rows, H}, tokens.options());
    launch_moe_unpermute_fwd(
        down_raw, b_down, sorted_expert_ids, sorted_weights, inv_map, residual, out,
        n_rows, n_valid, H, top_k, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out, sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest,
            gate_raw, up_raw, gated, down_raw};
}

// Grouped-GEMM MoE Backward
std::vector<std::optional<at::Tensor>> moe_grouped_bwd(
    const at::Tensor& grad_out,
    int64_t n_rows,
    int64_t top_k,
    const at::Tensor& sorted_tokens,
    const at::Tensor& offs,
    const at::Tensor& sorted_token_idx,
    const at::Tensor& sorted_weights,
    const at::Tensor& sorted_expert_ids,
    const at::Tensor& inv_map,
    const at::Tensor& dest,
    const at::Tensor& gate_raw,
    const at::Tensor& up_raw,
    const at::Tensor& gated,
    const at::Tensor& down_raw,
    const at::Tensor& w_gate,
    const std::optional<at::Tensor>& b_gate,
    const at::Tensor& w_up,
    const std::optional<at::Tensor>& b_up,
    const at::Tensor& w_down,
    const std::optional<at::Tensor>& b_down,
    double alpha,
    double limit,
    int64_t needs_mask,
    const std::optional<at::Tensor>& host_offs_opt
) {
    // bits: 0=tokens, 1=weights, 2=wg, 3=bg, 4=wu, 5=bu, 6=wd, 7=bd
    c10::cuda::CUDAGuard device_guard(grad_out.device());
    const int64_t n_valid = sorted_tokens.size(0);
    const int64_t H = w_gate.size(1);
    const int64_t M = w_gate.size(2);
    const int32_t E = static_cast<int32_t>(w_gate.size(0));

    const bool needs_tok = (needs_mask & (1 << 0)) != 0;
    const bool needs_w = (needs_mask & (1 << 1)) != 0;
    const bool needs_wg = (needs_mask & (1 << 2)) != 0;
    const bool needs_bg = (needs_mask & (1 << 3)) != 0;
    const bool needs_wu = (needs_mask & (1 << 4)) != 0;
    const bool needs_bu = (needs_mask & (1 << 5)) != 0;
    const bool needs_wd = (needs_mask & (1 << 6)) != 0;
    const bool needs_bd = (needs_mask & (1 << 7)) != 0;

    if (n_valid == 0) {
        return {
            needs_tok ? std::optional<at::Tensor>(at::zeros({n_rows, H}, grad_out.options())) : std::nullopt,
            needs_w ? std::optional<at::Tensor>(at::zeros({n_rows, top_k}, grad_out.options().dtype(at::kFloat))) : std::nullopt,
            needs_wg ? std::optional<at::Tensor>(at::zeros_like(w_gate)) : std::nullopt,
            (needs_bg && b_gate.has_value() && b_gate->defined()) ? std::optional<at::Tensor>(at::zeros_like(*b_gate)) : std::nullopt,
            needs_wu ? std::optional<at::Tensor>(at::zeros_like(w_up)) : std::nullopt,
            (needs_bu && b_up.has_value() && b_up->defined()) ? std::optional<at::Tensor>(at::zeros_like(*b_up)) : std::nullopt,
            needs_wd ? std::optional<at::Tensor>(at::zeros_like(w_down)) : std::nullopt,
            (needs_bd && b_down.has_value() && b_down->defined()) ? std::optional<at::Tensor>(at::zeros_like(*b_down)) : std::nullopt,
        };
    }

    at::Tensor go = (grad_out.stride(-1) == 1) ? grad_out : grad_out.contiguous();
    const int64_t go_stride = go.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    at::Tensor d_down_raw = at::empty({n_valid, H}, go.options());
    std::optional<at::Tensor> d_weights, d_bd;
    launch_moe_unpermute_bwd(
        go, down_raw, b_down, offs, sorted_expert_ids, sorted_weights, sorted_token_idx, dest,
        d_down_raw, d_weights, d_bd, n_rows, n_valid, H, go_stride, E, static_cast<int32_t>(top_k),
        needs_w, needs_bd, stream);

    at::Tensor wg = (w_gate.scalar_type() == at::kBFloat16) ? w_gate : w_gate.to(at::kBFloat16);
    at::Tensor wu = (w_up.scalar_type() == at::kBFloat16) ? w_up : w_up.to(at::kBFloat16);
    at::Tensor wd = (w_down.scalar_type() == at::kBFloat16) ? w_down : w_down.to(at::kBFloat16);

    std::optional<at::Tensor> d_wd;
    if (needs_wd) {
        at::Tensor dwd_t = tg_grouped_mm(2, d_down_raw, gated, offs, host_offs_opt, n_valid, M, H);
        if (dwd_t.scalar_type() != w_down.scalar_type()) dwd_t = dwd_t.to(w_down.scalar_type());
        d_wd = dwd_t;
    }

    std::optional<at::Tensor> d_tok, d_wg, d_bg, d_wu, d_bu;
    if (needs_tok || needs_wg || needs_bg || needs_wu || needs_bu) {
        at::Tensor d_gated = tg_grouped_mm(1, wd, d_down_raw, offs, host_offs_opt, n_valid, M, H);
        at::Tensor d_gate = at::empty({n_valid, M}, go.options());
        at::Tensor d_up = at::empty({n_valid, M}, go.options());
        launch_moe_glu_bwd(
            gate_raw, up_raw, b_gate, b_up, offs, sorted_expert_ids, d_gated,
            d_gate, d_up, d_bg, d_bu, E, M, alpha, limit, /*interleaved=*/false, needs_bg, needs_bu, stream);

        if (needs_wg) {
            at::Tensor dwg_t = tg_grouped_mm(2, d_gate, sorted_tokens, offs, host_offs_opt, n_valid, H, M);
            if (dwg_t.scalar_type() != w_gate.scalar_type()) dwg_t = dwg_t.to(w_gate.scalar_type());
            d_wg = dwg_t;
        }
        if (needs_wu) {
            at::Tensor dwu_t = tg_grouped_mm(2, d_up, sorted_tokens, offs, host_offs_opt, n_valid, H, M);
            if (dwu_t.scalar_type() != w_up.scalar_type()) dwu_t = dwu_t.to(w_up.scalar_type());
            d_wu = dwu_t;
        }
        if (needs_tok) {
            at::Tensor d_st_g = tg_grouped_mm(1, wg, d_gate, offs, host_offs_opt, n_valid, H, M);
            at::Tensor d_st_u = tg_grouped_mm(1, wu, d_up, offs, host_offs_opt, n_valid, H, M);
            at::Tensor dtok_t = at::empty({n_rows, H}, go.options());
            launch_moe_gather_reduce_bwd(
                d_st_g, d_st_u, inv_map, dtok_t, n_rows, n_valid, H, static_cast<int32_t>(top_k), true, stream);
            d_tok = dtok_t;
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_tok, d_weights, d_wg, d_bg, d_wu, d_bu, d_wd, d_bd};
}

// Interleaved-Layout MoE Forward (SM89 RTX 4090 / non-grouped_mm layout: gate_up_proj [E, H, 2M], down_proj [E, M, H])
std::vector<at::Tensor> moe_interleaved_fwd(
    const at::Tensor& tokens,
    const at::Tensor& experts,
    const at::Tensor& weights,
    const at::Tensor& w_gate_up,
    const std::optional<at::Tensor>& b_gate_up,
    const at::Tensor& w_down,
    const std::optional<at::Tensor>& b_down,
    double alpha,
    double limit,
    int64_t n_local,
    int64_t n_valid,
    const std::optional<at::Tensor>& host_offs_opt,
    const std::optional<at::Tensor>& residual
) {
    c10::cuda::CUDAGuard device_guard(tokens.device());
    const int64_t n_rows = tokens.size(0);
    const int64_t H = tokens.size(1);
    const int64_t M2 = w_gate_up.size(2);
    const int64_t M = M2 >> 1;
    const int32_t top_k = static_cast<int32_t>(experts.size(1));
    const bool has_res = residual.has_value() && residual->defined();

    auto [sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest] =
        launch_moe_sort_and_gather(tokens, experts, weights, n_local, n_valid);

    at::Tensor offs_cpu = (host_offs_opt.has_value() && host_offs_opt->defined())
        ? host_offs_opt->contiguous()
        : offs.to(at::kCPU);

    if (n_valid == 0) {
        at::Tensor out = has_res ? residual->clone() : at::zeros_like(tokens);
        return {out, sorted_tokens, offs, offs_cpu, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest,
                at::empty({0, M2}, tokens.options()), at::empty({0, M}, tokens.options()),
                at::empty({0, H}, tokens.options())};
    }

    at::Tensor wgu = (w_gate_up.scalar_type() == at::kBFloat16) ? w_gate_up : w_gate_up.to(at::kBFloat16);
    at::Tensor wd = (w_down.scalar_type() == at::kBFloat16) ? w_down : w_down.to(at::kBFloat16);
    at::Tensor gu_raw = at::empty({n_valid, M2}, tokens.options());

    const int32_t* h_offs = offs_cpu.data_ptr<int32_t>();
    int32_t prev = 0;
    at::Tensor empty_bg;
    for (int64_t e = 0; e < n_local; ++e) {
        int32_t end = h_offs[e];
        int32_t cnt = end - prev;
        if (cnt > 0) {
            at::Tensor out_slice = gu_raw.narrow(0, prev, cnt);
            if (g_tunable_gemm_enabled) {
                tg_run_gemm_2d_into(
                    wgu.select(0, e), sorted_tokens.narrow(0, prev, cnt), out_slice, empty_bg,
                    cnt, H, M2, 0, 0, 0, 0.0f, std::nullopt, true);
            } else {
                at::mm_out(out_slice, sorted_tokens.narrow(0, prev, cnt), wgu.select(0, e));
            }
        }
        prev = end;
    }

    at::Tensor gated = at::empty({n_valid, M}, tokens.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_moe_glu_fwd(
        gu_raw, std::nullopt, b_gate_up, std::nullopt, offs, sorted_expert_ids, gated,
        static_cast<int32_t>(n_local), M, alpha, limit, /*interleaved=*/true, stream);

    at::Tensor down_raw = at::empty({n_valid, H}, tokens.options());
    prev = 0;
    for (int64_t e = 0; e < n_local; ++e) {
        int32_t end = h_offs[e];
        int32_t cnt = end - prev;
        if (cnt > 0) {
            at::Tensor out_slice = down_raw.narrow(0, prev, cnt);
            if (g_tunable_gemm_enabled) {
                tg_run_gemm_2d_into(
                    wd.select(0, e), gated.narrow(0, prev, cnt), out_slice, empty_bg,
                    cnt, M, H, 0, 0, 0, 0.0f, std::nullopt, true);
            } else {
                at::mm_out(out_slice, gated.narrow(0, prev, cnt), wd.select(0, e));
            }
        }
        prev = end;
    }

    at::Tensor out = at::empty({n_rows, H}, tokens.options());
    launch_moe_unpermute_fwd(
        down_raw, b_down, sorted_expert_ids, sorted_weights, inv_map, residual, out,
        n_rows, n_valid, H, top_k, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out, sorted_tokens, offs, offs_cpu, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest,
            gu_raw, gated, down_raw};
}

// Interleaved-Layout MoE Backward
std::vector<std::optional<at::Tensor>> moe_interleaved_bwd(
    const at::Tensor& grad_out,
    int64_t n_rows,
    int64_t top_k,
    const at::Tensor& sorted_tokens,
    const at::Tensor& offs,
    const at::Tensor& offs_cpu,
    const at::Tensor& sorted_token_idx,
    const at::Tensor& sorted_weights,
    const at::Tensor& sorted_expert_ids,
    const at::Tensor& inv_map,
    const at::Tensor& dest,
    const at::Tensor& gu_raw,
    const at::Tensor& gated,
    const at::Tensor& down_raw,
    const at::Tensor& w_gate_up,
    const std::optional<at::Tensor>& b_gate_up,
    const at::Tensor& w_down,
    const std::optional<at::Tensor>& b_down,
    double alpha,
    double limit,
    int64_t needs_mask
) {
    // bits: 0=tokens, 1=weights, 2=wgu, 3=bgu, 4=wd, 5=bd
    c10::cuda::CUDAGuard device_guard(grad_out.device());
    const int64_t n_valid = sorted_tokens.size(0);
    const int64_t H = w_gate_up.size(1);
    const int64_t M2 = w_gate_up.size(2);
    const int64_t M = M2 >> 1;
    const int32_t E = static_cast<int32_t>(w_gate_up.size(0));

    const bool needs_tok = (needs_mask & (1 << 0)) != 0;
    const bool needs_w = (needs_mask & (1 << 1)) != 0;
    const bool needs_wgu = (needs_mask & (1 << 2)) != 0;
    const bool needs_bgu = (needs_mask & (1 << 3)) != 0;
    const bool needs_wd = (needs_mask & (1 << 4)) != 0;
    const bool needs_bd = (needs_mask & (1 << 5)) != 0;

    if (n_valid == 0) {
        return {
            needs_tok ? std::optional<at::Tensor>(at::zeros({n_rows, H}, grad_out.options())) : std::nullopt,
            needs_w ? std::optional<at::Tensor>(at::zeros({n_rows, top_k}, grad_out.options().dtype(at::kFloat))) : std::nullopt,
            needs_wgu ? std::optional<at::Tensor>(at::zeros_like(w_gate_up)) : std::nullopt,
            (needs_bgu && b_gate_up.has_value() && b_gate_up->defined()) ? std::optional<at::Tensor>(at::zeros_like(*b_gate_up)) : std::nullopt,
            needs_wd ? std::optional<at::Tensor>(at::zeros_like(w_down)) : std::nullopt,
            (needs_bd && b_down.has_value() && b_down->defined()) ? std::optional<at::Tensor>(at::zeros_like(*b_down)) : std::nullopt,
        };
    }

    at::Tensor go = (grad_out.stride(-1) == 1) ? grad_out : grad_out.contiguous();
    const int64_t go_stride = go.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    at::Tensor d_down_raw = at::empty({n_valid, H}, go.options());
    std::optional<at::Tensor> d_weights, d_bd;
    launch_moe_unpermute_bwd(
        go, down_raw, b_down, offs, sorted_expert_ids, sorted_weights, sorted_token_idx, dest,
        d_down_raw, d_weights, d_bd, n_rows, n_valid, H, go_stride, E, static_cast<int32_t>(top_k),
        needs_w, needs_bd, stream);

    at::Tensor wgu = (w_gate_up.scalar_type() == at::kBFloat16) ? w_gate_up : w_gate_up.to(at::kBFloat16);
    at::Tensor wd = (w_down.scalar_type() == at::kBFloat16) ? w_down : w_down.to(at::kBFloat16);
    const int32_t* h_offs = offs_cpu.data_ptr<int32_t>();

    at::Tensor d_wd_t = needs_wd
        ? (g_tunable_gemm_enabled ? at::empty({E, M, H}, go.options()) : at::zeros({E, M, H}, go.options()))
        : at::Tensor();
    at::Tensor d_gated = (needs_tok || needs_wgu || needs_bgu) ? at::empty({n_valid, M}, go.options()) : at::Tensor();
    at::Tensor empty_bg;
    int32_t prev = 0;
    for (int32_t e = 0; e < E; ++e) {
        int32_t end = h_offs[e];
        int32_t cnt = end - prev;
        if (cnt > 0) {
            at::Tensor dd_s = d_down_raw.narrow(0, prev, cnt);
            if (needs_wd) {
                at::Tensor dwd_e = d_wd_t.select(0, e);
                if (g_tunable_gemm_enabled) {
                    tg_run_gemm_2d_into(
                        dd_s, gated.narrow(0, prev, cnt), dwd_e, empty_bg,
                        M, cnt, H, 0, 1, 0, 0.0f, std::nullopt, true);
                } else {
                    at::mm_out(dwd_e, gated.narrow(0, prev, cnt).t(), dd_s);
                }
            }
            if (d_gated.defined()) {
                at::Tensor dg_s = d_gated.narrow(0, prev, cnt);
                if (g_tunable_gemm_enabled) {
                    tg_run_gemm_2d_into(
                        wd.select(0, e), dd_s, dg_s, empty_bg,
                        cnt, H, M, 1, 0, 0, 0.0f, std::nullopt, true);
                } else {
                    at::mm_out(dg_s, dd_s, wd.select(0, e).t());
                }
            }
        } else if (needs_wd && g_tunable_gemm_enabled) {
            d_wd_t.select(0, e).zero_();
        }
        prev = end;
    }
    std::optional<at::Tensor> d_wd;
    if (needs_wd) {
        d_wd = (d_wd_t.scalar_type() != w_down.scalar_type()) ? d_wd_t.to(w_down.scalar_type()) : d_wd_t;
    }

    std::optional<at::Tensor> d_tok, d_wgu, d_bgu, d_unused_bu;
    if (d_gated.defined()) {
        at::Tensor d_gu = at::empty({n_valid, M2}, go.options());
        launch_moe_glu_bwd(
            gu_raw, std::nullopt, b_gate_up, std::nullopt, offs, sorted_expert_ids, d_gated,
            d_gu, std::nullopt, d_bgu, d_unused_bu, E, M, alpha, limit, /*interleaved=*/true, needs_bgu, false, stream);

        at::Tensor d_wgu_t = needs_wgu
            ? (g_tunable_gemm_enabled ? at::empty({E, H, M2}, go.options()) : at::zeros({E, H, M2}, go.options()))
            : at::Tensor();
        at::Tensor d_st = needs_tok ? at::empty({n_valid, H}, go.options()) : at::Tensor();
        prev = 0;
        for (int32_t e = 0; e < E; ++e) {
            int32_t end = h_offs[e];
            int32_t cnt = end - prev;
            if (cnt > 0) {
                at::Tensor dgu_s = d_gu.narrow(0, prev, cnt);
                if (needs_wgu) {
                    at::Tensor dwgu_e = d_wgu_t.select(0, e);
                    if (g_tunable_gemm_enabled) {
                        tg_run_gemm_2d_into(
                            dgu_s, sorted_tokens.narrow(0, prev, cnt), dwgu_e, empty_bg,
                            H, cnt, M2, 0, 1, 0, 0.0f, std::nullopt, true);
                    } else {
                        at::mm_out(dwgu_e, sorted_tokens.narrow(0, prev, cnt).t(), dgu_s);
                    }
                }
                if (needs_tok) {
                    at::Tensor dst_s = d_st.narrow(0, prev, cnt);
                    if (g_tunable_gemm_enabled) {
                        tg_run_gemm_2d_into(
                            wgu.select(0, e), dgu_s, dst_s, empty_bg,
                            cnt, M2, H, 1, 0, 0, 0.0f, std::nullopt, true);
                    } else {
                        at::mm_out(dst_s, dgu_s, wgu.select(0, e).t());
                    }
                }
            } else if (needs_wgu && g_tunable_gemm_enabled) {
                d_wgu_t.select(0, e).zero_();
            }
            prev = end;
        }
        if (needs_wgu) {
            d_wgu = (d_wgu_t.scalar_type() != w_gate_up.scalar_type()) ? d_wgu_t.to(w_gate_up.scalar_type()) : d_wgu_t;
        }
        if (needs_tok) {
            at::Tensor dtok_t = at::empty({n_rows, H}, go.options());
            launch_moe_gather_reduce_bwd(
                d_st, std::nullopt, inv_map, dtok_t, n_rows, n_valid, H, static_cast<int32_t>(top_k), false, stream);
            d_tok = dtok_t;
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_tok, d_weights, d_wgu, d_bgu, d_wd, d_bd};
}

// Memory-Trimmed / Adjoint / 1x128 FP8 Grouped-GEMM MoE Forward & Backward
std::vector<at::Tensor> moe_grouped_fwd_mem(
    const at::Tensor& tokens,
    const at::Tensor& experts,
    const at::Tensor& weights,
    const at::Tensor& w_gate,
    const std::optional<at::Tensor>& b_gate,
    const at::Tensor& w_up,
    const std::optional<at::Tensor>& b_up,
    const at::Tensor& w_down,
    const std::optional<at::Tensor>& b_down,
    double alpha,
    double limit,
    int64_t n_local,
    int64_t n_valid,
    const std::optional<at::Tensor>& residual,
    const std::optional<at::Tensor>& host_offs_opt,
    bool trim_mem,
    bool fp8_saved_acts
) {
    c10::cuda::CUDAGuard device_guard(tokens.device());
    const int64_t n_rows = tokens.size(0);
    const int64_t H = tokens.size(1);
    const int64_t M = w_gate.size(2);
    const int32_t top_k = static_cast<int32_t>(experts.size(1));
    const bool has_res = residual.has_value() && residual->defined();

    auto [sorted_tokens, st_q, st_s, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest] =
        launch_moe_sort_and_gather_mem(tokens, experts, weights, n_local, n_valid, trim_mem, fp8_saved_acts);

    auto empty_bf16 = at::empty({0}, tokens.options());
    auto empty_u8 = at::empty({0}, tokens.options().dtype(at::kByte));
    auto empty_f32 = at::empty({0}, tokens.options().dtype(at::kFloat));

    if (n_valid == 0) {
        at::Tensor out = has_res ? residual->clone() : at::zeros_like(tokens);
        at::Tensor st_saved = fp8_saved_acts ? st_q : sorted_tokens;
        at::Tensor st_scales = fp8_saved_acts ? st_s : empty_f32;
        at::Tensor g_saved = fp8_saved_acts ? at::empty({0, M}, tokens.options().dtype(at::kByte)) : at::empty({0, M}, tokens.options());
        at::Tensor u_saved = fp8_saved_acts ? at::empty({0, M}, tokens.options().dtype(at::kByte)) : at::empty({0, M}, tokens.options());
        return {out, st_saved, st_scales, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest,
                g_saved, u_saved, empty_f32, empty_f32, empty_bf16, empty_bf16};
    }

    at::Tensor wg = (w_gate.scalar_type() == at::kBFloat16) ? w_gate : w_gate.to(at::kBFloat16);
    at::Tensor wu = (w_up.scalar_type() == at::kBFloat16) ? w_up : w_up.to(at::kBFloat16);
    at::Tensor wd = (w_down.scalar_type() == at::kBFloat16) ? w_down : w_down.to(at::kBFloat16);

    at::Tensor gate_raw = tg_grouped_mm(0, wg, sorted_tokens, offs, host_offs_opt, n_valid, H, M);
    at::Tensor up_raw = tg_grouped_mm(0, wu, sorted_tokens, offs, host_offs_opt, n_valid, H, M);
    at::Tensor st_saved = fp8_saved_acts ? st_q : sorted_tokens;
    at::Tensor st_scales = fp8_saved_acts ? st_s : empty_f32;
    if (fp8_saved_acts) {
        sorted_tokens = at::Tensor();
    }

    at::Tensor gated = at::empty({n_valid, M}, tokens.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    at::Tensor g_saved, u_saved, g_scales, u_scales;
    if (fp8_saved_acts) {
        auto [gq, uq, gs, us] = launch_moe_glu_fwd_fp8(
            gate_raw, up_raw, b_gate, b_up, sorted_expert_ids, gated,
            M, alpha, limit, /*interleaved=*/false, stream);
        g_saved = gq;
        u_saved = uq;
        g_scales = gs;
        u_scales = us;
        gate_raw = at::Tensor();
        up_raw = at::Tensor();
    } else {
        launch_moe_glu_fwd(
            gate_raw, up_raw, b_gate, b_up, offs, sorted_expert_ids, gated,
            static_cast<int32_t>(n_local), M, alpha, limit, /*interleaved=*/false, stream);
        g_saved = gate_raw;
        u_saved = up_raw;
        g_scales = empty_f32;
        u_scales = empty_f32;
    }

    at::Tensor down_raw = tg_grouped_mm(0, wd, gated, offs, host_offs_opt, n_valid, M, H);
    if (trim_mem) {
        gated = empty_bf16;
    }
    at::Tensor out = at::empty({n_rows, H}, tokens.options());
    launch_moe_unpermute_fwd(
        down_raw, b_down, sorted_expert_ids, sorted_weights, inv_map, residual, out,
        n_rows, n_valid, H, top_k, stream);
    if (trim_mem) {
        down_raw = empty_bf16;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out, st_saved, st_scales, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest,
            g_saved, u_saved, g_scales, u_scales, gated, down_raw};
}

std::vector<std::optional<at::Tensor>> moe_grouped_bwd_mem(
    const at::Tensor& grad_out,
    int64_t n_rows,
    int64_t top_k,
    const at::Tensor& st_saved,
    const std::optional<at::Tensor>& st_scales,
    const at::Tensor& offs,
    const at::Tensor& sorted_token_idx,
    const at::Tensor& sorted_weights,
    const at::Tensor& sorted_expert_ids,
    const at::Tensor& inv_map,
    const at::Tensor& dest,
    const at::Tensor& g_saved,
    const at::Tensor& u_saved,
    const std::optional<at::Tensor>& g_scales,
    const std::optional<at::Tensor>& u_scales,
    const std::optional<at::Tensor>& gated_opt,
    const std::optional<at::Tensor>& down_raw_opt,
    const at::Tensor& w_gate,
    const std::optional<at::Tensor>& b_gate,
    const at::Tensor& w_up,
    const std::optional<at::Tensor>& b_up,
    const at::Tensor& w_down,
    const std::optional<at::Tensor>& b_down,
    double alpha,
    double limit,
    int64_t needs_mask,
    const std::optional<at::Tensor>& host_offs_opt,
    bool trim_mem,
    bool fp8_saved_acts
) {
    // bits: 0=tokens, 1=weights, 2=wg, 3=bg, 4=wu, 5=bu, 6=wd, 7=bd
    c10::cuda::CUDAGuard device_guard(grad_out.device());
    const int64_t n_valid = st_saved.size(0);
    const int64_t H = w_gate.size(1);
    const int64_t M = w_gate.size(2);
    const int32_t E = static_cast<int32_t>(w_gate.size(0));

    const bool needs_tok = (needs_mask & (1 << 0)) != 0;
    const bool needs_w = (needs_mask & (1 << 1)) != 0;
    const bool needs_wg = (needs_mask & (1 << 2)) != 0;
    const bool needs_bg = (needs_mask & (1 << 3)) != 0;
    const bool needs_wu = (needs_mask & (1 << 4)) != 0;
    const bool needs_bu = (needs_mask & (1 << 5)) != 0;
    const bool needs_wd = (needs_mask & (1 << 6)) != 0;
    const bool needs_bd = (needs_mask & (1 << 7)) != 0;

    if (n_valid == 0) {
        return {
            needs_tok ? std::optional<at::Tensor>(at::zeros({n_rows, H}, grad_out.options())) : std::nullopt,
            needs_w ? std::optional<at::Tensor>(at::zeros({n_rows, top_k}, grad_out.options().dtype(at::kFloat))) : std::nullopt,
            needs_wg ? std::optional<at::Tensor>(at::zeros_like(w_gate)) : std::nullopt,
            (needs_bg && b_gate.has_value() && b_gate->defined()) ? std::optional<at::Tensor>(at::zeros_like(*b_gate)) : std::nullopt,
            needs_wu ? std::optional<at::Tensor>(at::zeros_like(w_up)) : std::nullopt,
            (needs_bu && b_up.has_value() && b_up->defined()) ? std::optional<at::Tensor>(at::zeros_like(*b_up)) : std::nullopt,
            needs_wd ? std::optional<at::Tensor>(at::zeros_like(w_down)) : std::nullopt,
            (needs_bd && b_down.has_value() && b_down->defined()) ? std::optional<at::Tensor>(at::zeros_like(*b_down)) : std::nullopt,
        };
    }

    at::Tensor go = (grad_out.stride(-1) == 1) ? grad_out : grad_out.contiguous();
    const int64_t go_stride = go.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    at::Tensor wg = (w_gate.scalar_type() == at::kBFloat16) ? w_gate : w_gate.to(at::kBFloat16);
    at::Tensor wu = (w_up.scalar_type() == at::kBFloat16) ? w_up : w_up.to(at::kBFloat16);
    at::Tensor wd = (w_down.scalar_type() == at::kBFloat16) ? w_down : w_down.to(at::kBFloat16);

    const bool need_gu = needs_tok || needs_wg || needs_bg || needs_wu || needs_bu;
    std::optional<at::Tensor> d_tok, d_weights, d_wg, d_bg, d_wu, d_bu, d_wd, d_bd;
    std::optional<at::Tensor> d_gate_opt, d_up_opt, w_gated_opt, d_sw_opt;

    if (trim_mem) {
        at::Tensor g_sorted = at::empty({n_valid, H}, go.options());
        std::optional<at::Tensor> d_w_bias;
        launch_moe_unpermute_bwd_adjoint(
            go, b_down, offs, sorted_expert_ids, sorted_weights, sorted_token_idx, dest,
            g_sorted, d_w_bias, d_bd, n_rows, n_valid, H, go_stride, E, static_cast<int32_t>(top_k),
            needs_w, needs_bd, stream);

        std::optional<at::Tensor> d_unw_gated;
        if (needs_w || need_gu) {
            d_unw_gated = tg_grouped_mm(1, wd, g_sorted, offs, host_offs_opt, n_valid, M, H);
        }
        if (needs_w || needs_wd || need_gu) {
            launch_moe_glu_bwd_mem(
                g_saved, u_saved, g_scales, u_scales, b_gate, b_up, offs, sorted_expert_ids,
                d_unw_gated, sorted_weights, d_w_bias,
                d_gate_opt, d_up_opt, w_gated_opt, d_sw_opt, d_bg, d_bu,
                E, M, alpha, limit, /*interleaved=*/false, fp8_saved_acts, /*adjoint=*/true,
                needs_w, needs_wd, need_gu, needs_bg, needs_bu, stream);
            d_unw_gated.reset();
            d_w_bias.reset();
            if (needs_w && d_sw_opt.has_value()) {
                at::Tensor dw_flat = at::empty({n_rows * top_k}, go.options().dtype(at::kFloat));
                const int64_t n_slots = n_rows * top_k;
                scatter_weight_grad_kernel<<<(n_slots + 255) / 256, 256, 0, stream>>>(
                    d_sw_opt->data_ptr<float>(), dest.data_ptr<int32_t>(),
                    dw_flat.data_ptr<float>(), n_slots, n_valid);
                d_weights = dw_flat.view({n_rows, top_k});
                d_sw_opt.reset();
            }
            if (needs_wd && w_gated_opt.has_value()) {
                at::Tensor dwd_t = tg_grouped_mm(2, g_sorted, *w_gated_opt, offs, host_offs_opt, n_valid, M, H);
                if (dwd_t.scalar_type() != w_down.scalar_type()) dwd_t = dwd_t.to(w_down.scalar_type());
                d_wd = dwd_t;
                w_gated_opt.reset();
            }
        }
        g_sorted = at::Tensor();
    } else {
        at::Tensor d_down_raw = at::empty({n_valid, H}, go.options());
        launch_moe_unpermute_bwd(
            go, *down_raw_opt, b_down, offs, sorted_expert_ids, sorted_weights, sorted_token_idx, dest,
            d_down_raw, d_weights, d_bd, n_rows, n_valid, H, go_stride, E, static_cast<int32_t>(top_k),
            needs_w, needs_bd, stream);
        if (needs_wd) {
            at::Tensor dwd_t = tg_grouped_mm(2, d_down_raw, *gated_opt, offs, host_offs_opt, n_valid, M, H);
            if (dwd_t.scalar_type() != w_down.scalar_type()) dwd_t = dwd_t.to(w_down.scalar_type());
            d_wd = dwd_t;
        }
        if (need_gu) {
            std::optional<at::Tensor> d_gated = tg_grouped_mm(1, wd, d_down_raw, offs, host_offs_opt, n_valid, M, H);
            d_down_raw = at::Tensor();
            launch_moe_glu_bwd_mem(
                g_saved, u_saved, g_scales, u_scales, b_gate, b_up, offs, sorted_expert_ids,
                d_gated, sorted_weights, std::nullopt,
                d_gate_opt, d_up_opt, w_gated_opt, d_sw_opt, d_bg, d_bu,
                E, M, alpha, limit, /*interleaved=*/false, fp8_saved_acts, /*adjoint=*/false,
                false, false, true, needs_bg, needs_bu, stream);
        }
    }

    if (need_gu && d_gate_opt.has_value() && d_up_opt.has_value()) {
        if (needs_wg || needs_wu) {
            at::Tensor st_bf16 = fp8_saved_acts
                ? launch_dequant_1x128_fp8_to_bf16(st_saved, *st_scales, n_valid, H, stream)
                : st_saved;
            if (needs_wg) {
                at::Tensor dwg_t = tg_grouped_mm(2, *d_gate_opt, st_bf16, offs, host_offs_opt, n_valid, H, M);
                if (dwg_t.scalar_type() != w_gate.scalar_type()) dwg_t = dwg_t.to(w_gate.scalar_type());
                d_wg = dwg_t;
            }
            if (needs_wu) {
                at::Tensor dwu_t = tg_grouped_mm(2, *d_up_opt, st_bf16, offs, host_offs_opt, n_valid, H, M);
                if (dwu_t.scalar_type() != w_up.scalar_type()) dwu_t = dwu_t.to(w_up.scalar_type());
                d_wu = dwu_t;
            }
            st_bf16 = at::Tensor();
        }
        if (needs_tok) {
            at::Tensor d_st_g = tg_grouped_mm(1, wg, *d_gate_opt, offs, host_offs_opt, n_valid, H, M);
            d_gate_opt.reset();
            at::Tensor d_st_u = tg_grouped_mm(1, wu, *d_up_opt, offs, host_offs_opt, n_valid, H, M);
            d_up_opt.reset();
            at::Tensor dtok_t = at::empty({n_rows, H}, go.options());
            launch_moe_gather_reduce_bwd(
                d_st_g, d_st_u, inv_map, dtok_t, n_rows, n_valid, H, static_cast<int32_t>(top_k), true, stream);
            d_tok = dtok_t;
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_tok, d_weights, d_wg, d_bg, d_wu, d_bu, d_wd, d_bd};
}

// Memory-Trimmed / Adjoint / 1x128 FP8 Interleaved-Layout MoE Forward & Backward (SM89 / non-grouped_mm)
std::vector<at::Tensor> moe_interleaved_fwd_mem(
    const at::Tensor& tokens,
    const at::Tensor& experts,
    const at::Tensor& weights,
    const at::Tensor& w_gate_up,
    const std::optional<at::Tensor>& b_gate_up,
    const at::Tensor& w_down,
    const std::optional<at::Tensor>& b_down,
    double alpha,
    double limit,
    int64_t n_local,
    int64_t n_valid,
    const std::optional<at::Tensor>& host_offs_opt,
    const std::optional<at::Tensor>& residual,
    bool trim_mem,
    bool fp8_saved_acts
) {
    c10::cuda::CUDAGuard device_guard(tokens.device());
    const int64_t n_rows = tokens.size(0);
    const int64_t H = tokens.size(1);
    const int64_t M2 = w_gate_up.size(2);
    const int64_t M = M2 >> 1;
    const int32_t top_k = static_cast<int32_t>(experts.size(1));
    const bool has_res = residual.has_value() && residual->defined();

    auto [sorted_tokens, st_q, st_s, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest] =
        launch_moe_sort_and_gather_mem(tokens, experts, weights, n_local, n_valid, trim_mem, fp8_saved_acts);

    at::Tensor offs_cpu = (host_offs_opt.has_value() && host_offs_opt->defined())
        ? host_offs_opt->contiguous()
        : offs.to(at::kCPU);

    auto empty_bf16 = at::empty({0}, tokens.options());
    auto empty_f32 = at::empty({0}, tokens.options().dtype(at::kFloat));

    if (n_valid == 0) {
        at::Tensor out = has_res ? residual->clone() : at::zeros_like(tokens);
        at::Tensor st_saved = fp8_saved_acts ? st_q : sorted_tokens;
        at::Tensor st_scales = fp8_saved_acts ? st_s : empty_f32;
        at::Tensor g_saved = fp8_saved_acts ? at::empty({0, M}, tokens.options().dtype(at::kByte)) : at::empty({0, M2}, tokens.options());
        at::Tensor u_saved = fp8_saved_acts ? at::empty({0, M}, tokens.options().dtype(at::kByte)) : empty_bf16;
        return {out, st_saved, st_scales, offs, offs_cpu, sorted_token_idx, sorted_weights, sorted_expert_ids,
                inv_map, dest, g_saved, u_saved, empty_f32, empty_f32, empty_bf16, empty_bf16};
    }

    at::Tensor wgu = (w_gate_up.scalar_type() == at::kBFloat16) ? w_gate_up : w_gate_up.to(at::kBFloat16);
    at::Tensor wd = (w_down.scalar_type() == at::kBFloat16) ? w_down : w_down.to(at::kBFloat16);
    at::Tensor gu_raw = at::empty({n_valid, M2}, tokens.options());

    const int32_t* h_offs = offs_cpu.data_ptr<int32_t>();
    int32_t prev = 0;
    at::Tensor empty_bg;
    for (int64_t e = 0; e < n_local; ++e) {
        int32_t end = h_offs[e];
        int32_t cnt = end - prev;
        if (cnt > 0) {
            at::Tensor out_slice = gu_raw.narrow(0, prev, cnt);
            if (g_tunable_gemm_enabled) {
                tg_run_gemm_2d_into(
                    wgu.select(0, e), sorted_tokens.narrow(0, prev, cnt), out_slice, empty_bg,
                    cnt, H, M2, 0, 0, 0, 0.0f, std::nullopt, true);
            } else {
                at::mm_out(out_slice, sorted_tokens.narrow(0, prev, cnt), wgu.select(0, e));
            }
        }
        prev = end;
    }

    at::Tensor st_saved = fp8_saved_acts ? st_q : sorted_tokens;
    at::Tensor st_scales = fp8_saved_acts ? st_s : empty_f32;
    if (fp8_saved_acts) {
        sorted_tokens = at::Tensor();
    }

    at::Tensor gated = at::empty({n_valid, M}, tokens.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    at::Tensor g_saved, u_saved, g_scales, u_scales;
    if (fp8_saved_acts) {
        auto [gq, uq, gs, us] = launch_moe_glu_fwd_fp8(
            gu_raw, std::nullopt, b_gate_up, std::nullopt, sorted_expert_ids, gated,
            M, alpha, limit, /*interleaved=*/true, stream);
        g_saved = gq;
        u_saved = uq;
        g_scales = gs;
        u_scales = us;
        gu_raw = at::Tensor();
    } else {
        launch_moe_glu_fwd(
            gu_raw, std::nullopt, b_gate_up, std::nullopt, offs, sorted_expert_ids, gated,
            static_cast<int32_t>(n_local), M, alpha, limit, /*interleaved=*/true, stream);
        g_saved = gu_raw;
        u_saved = empty_bf16;
        g_scales = empty_f32;
        u_scales = empty_f32;
    }

    at::Tensor down_raw = at::empty({n_valid, H}, tokens.options());
    prev = 0;
    for (int64_t e = 0; e < n_local; ++e) {
        int32_t end = h_offs[e];
        int32_t cnt = end - prev;
        if (cnt > 0) {
            at::Tensor out_slice = down_raw.narrow(0, prev, cnt);
            if (g_tunable_gemm_enabled) {
                tg_run_gemm_2d_into(
                    wd.select(0, e), gated.narrow(0, prev, cnt), out_slice, empty_bg,
                    cnt, M, H, 0, 0, 0, 0.0f, std::nullopt, true);
            } else {
                at::mm_out(out_slice, gated.narrow(0, prev, cnt), wd.select(0, e));
            }
        }
        prev = end;
    }
    if (trim_mem) {
        gated = empty_bf16;
    }

    at::Tensor out = at::empty({n_rows, H}, tokens.options());
    launch_moe_unpermute_fwd(
        down_raw, b_down, sorted_expert_ids, sorted_weights, inv_map, residual, out,
        n_rows, n_valid, H, top_k, stream);
    if (trim_mem) {
        down_raw = empty_bf16;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out, st_saved, st_scales, offs, offs_cpu, sorted_token_idx, sorted_weights, sorted_expert_ids,
            inv_map, dest, g_saved, u_saved, g_scales, u_scales, gated, down_raw};
}

std::vector<std::optional<at::Tensor>> moe_interleaved_bwd_mem(
    const at::Tensor& grad_out,
    int64_t n_rows,
    int64_t top_k,
    const at::Tensor& st_saved,
    const std::optional<at::Tensor>& st_scales,
    const at::Tensor& offs,
    const at::Tensor& offs_cpu,
    const at::Tensor& sorted_token_idx,
    const at::Tensor& sorted_weights,
    const at::Tensor& sorted_expert_ids,
    const at::Tensor& inv_map,
    const at::Tensor& dest,
    const at::Tensor& g_saved,
    const std::optional<at::Tensor>& u_saved,
    const std::optional<at::Tensor>& g_scales,
    const std::optional<at::Tensor>& u_scales,
    const std::optional<at::Tensor>& gated_opt,
    const std::optional<at::Tensor>& down_raw_opt,
    const at::Tensor& w_gate_up,
    const std::optional<at::Tensor>& b_gate_up,
    const at::Tensor& w_down,
    const std::optional<at::Tensor>& b_down,
    double alpha,
    double limit,
    int64_t needs_mask,
    bool trim_mem,
    bool fp8_saved_acts
) {
    // bits: 0=tokens, 1=weights, 2=wgu, 3=bgu, 4=wd, 5=bd
    c10::cuda::CUDAGuard device_guard(grad_out.device());
    const int64_t n_valid = st_saved.size(0);
    const int64_t H = w_gate_up.size(1);
    const int64_t M2 = w_gate_up.size(2);
    const int64_t M = M2 >> 1;
    const int32_t E = static_cast<int32_t>(w_gate_up.size(0));

    const bool needs_tok = (needs_mask & (1 << 0)) != 0;
    const bool needs_w = (needs_mask & (1 << 1)) != 0;
    const bool needs_wgu = (needs_mask & (1 << 2)) != 0;
    const bool needs_bgu = (needs_mask & (1 << 3)) != 0;
    const bool needs_wd = (needs_mask & (1 << 4)) != 0;
    const bool needs_bd = (needs_mask & (1 << 5)) != 0;

    if (n_valid == 0) {
        return {
            needs_tok ? std::optional<at::Tensor>(at::zeros({n_rows, H}, grad_out.options())) : std::nullopt,
            needs_w ? std::optional<at::Tensor>(at::zeros({n_rows, top_k}, grad_out.options().dtype(at::kFloat))) : std::nullopt,
            needs_wgu ? std::optional<at::Tensor>(at::zeros_like(w_gate_up)) : std::nullopt,
            (needs_bgu && b_gate_up.has_value() && b_gate_up->defined()) ? std::optional<at::Tensor>(at::zeros_like(*b_gate_up)) : std::nullopt,
            needs_wd ? std::optional<at::Tensor>(at::zeros_like(w_down)) : std::nullopt,
            (needs_bd && b_down.has_value() && b_down->defined()) ? std::optional<at::Tensor>(at::zeros_like(*b_down)) : std::nullopt,
        };
    }

    at::Tensor go = (grad_out.stride(-1) == 1) ? grad_out : grad_out.contiguous();
    const int64_t go_stride = go.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    at::Tensor wgu = (w_gate_up.scalar_type() == at::kBFloat16) ? w_gate_up : w_gate_up.to(at::kBFloat16);
    at::Tensor wd = (w_down.scalar_type() == at::kBFloat16) ? w_down : w_down.to(at::kBFloat16);
    const int32_t* h_offs = offs_cpu.data_ptr<int32_t>();
    at::Tensor empty_bg;

    const bool need_gu = needs_tok || needs_wgu || needs_bgu;
    std::optional<at::Tensor> d_tok, d_weights, d_wgu, d_bgu, d_wd, d_bd;
    std::optional<at::Tensor> d_gu_opt, unused_dup, w_gated_opt, d_sw_opt, unused_dbu;

    if (trim_mem) {
        at::Tensor g_sorted = at::empty({n_valid, H}, go.options());
        std::optional<at::Tensor> d_w_bias;
        launch_moe_unpermute_bwd_adjoint(
            go, b_down, offs, sorted_expert_ids, sorted_weights, sorted_token_idx, dest,
            g_sorted, d_w_bias, d_bd, n_rows, n_valid, H, go_stride, E, static_cast<int32_t>(top_k),
            needs_w, needs_bd, stream);

        std::optional<at::Tensor> d_unw_gated;
        if (needs_w || need_gu) {
            at::Tensor dug = at::empty({n_valid, M}, go.options());
            int32_t prev = 0;
            for (int32_t e = 0; e < E; ++e) {
                int32_t end = h_offs[e];
                int32_t cnt = end - prev;
                if (cnt > 0) {
                    at::Tensor gs_s = g_sorted.narrow(0, prev, cnt);
                    at::Tensor dg_s = dug.narrow(0, prev, cnt);
                    if (g_tunable_gemm_enabled) {
                        tg_run_gemm_2d_into(
                            wd.select(0, e), gs_s, dg_s, empty_bg,
                            cnt, H, M, 1, 0, 0, 0.0f, std::nullopt, true);
                    } else {
                        at::mm_out(dg_s, gs_s, wd.select(0, e).t());
                    }
                }
                prev = end;
            }
            d_unw_gated = dug;
        }
        if (needs_w || needs_wd || need_gu) {
            launch_moe_glu_bwd_mem(
                g_saved, u_saved, g_scales, u_scales, b_gate_up, std::nullopt, offs, sorted_expert_ids,
                d_unw_gated, sorted_weights, d_w_bias,
                d_gu_opt, unused_dup, w_gated_opt, d_sw_opt, d_bgu, unused_dbu,
                E, M, alpha, limit, /*interleaved=*/true, fp8_saved_acts, /*adjoint=*/true,
                needs_w, needs_wd, need_gu, needs_bgu, false, stream);
            d_unw_gated.reset();
            d_w_bias.reset();
            if (needs_w && d_sw_opt.has_value()) {
                at::Tensor dw_flat = at::empty({n_rows * top_k}, go.options().dtype(at::kFloat));
                const int64_t n_slots = n_rows * top_k;
                scatter_weight_grad_kernel<<<(n_slots + 255) / 256, 256, 0, stream>>>(
                    d_sw_opt->data_ptr<float>(), dest.data_ptr<int32_t>(),
                    dw_flat.data_ptr<float>(), n_slots, n_valid);
                d_weights = dw_flat.view({n_rows, top_k});
                d_sw_opt.reset();
            }
            if (needs_wd && w_gated_opt.has_value()) {
                at::Tensor d_wd_t = g_tunable_gemm_enabled
                    ? at::empty({E, M, H}, go.options())
                    : at::zeros({E, M, H}, go.options());
                int32_t prev = 0;
                for (int32_t e = 0; e < E; ++e) {
                    int32_t end = h_offs[e];
                    int32_t cnt = end - prev;
                    if (cnt > 0) {
                        at::Tensor dwd_e = d_wd_t.select(0, e);
                        at::Tensor gs_s = g_sorted.narrow(0, prev, cnt);
                        at::Tensor wg_s = w_gated_opt->narrow(0, prev, cnt);
                        if (g_tunable_gemm_enabled) {
                            tg_run_gemm_2d_into(
                                gs_s, wg_s, dwd_e, empty_bg,
                                M, cnt, H, 0, 1, 0, 0.0f, std::nullopt, true);
                        } else {
                            at::mm_out(dwd_e, wg_s.t(), gs_s);
                        }
                    } else if (g_tunable_gemm_enabled) {
                        d_wd_t.select(0, e).zero_();
                    }
                    prev = end;
                }
                d_wd = (d_wd_t.scalar_type() != w_down.scalar_type()) ? d_wd_t.to(w_down.scalar_type()) : d_wd_t;
                w_gated_opt.reset();
            }
        }
        g_sorted = at::Tensor();
    } else {
        at::Tensor d_down_raw = at::empty({n_valid, H}, go.options());
        launch_moe_unpermute_bwd(
            go, *down_raw_opt, b_down, offs, sorted_expert_ids, sorted_weights, sorted_token_idx, dest,
            d_down_raw, d_weights, d_bd, n_rows, n_valid, H, go_stride, E, static_cast<int32_t>(top_k),
            needs_w, needs_bd, stream);
        at::Tensor d_wd_t = needs_wd
            ? (g_tunable_gemm_enabled ? at::empty({E, M, H}, go.options()) : at::zeros({E, M, H}, go.options()))
            : at::Tensor();
        at::Tensor d_gated_t = need_gu ? at::empty({n_valid, M}, go.options()) : at::Tensor();
        int32_t prev = 0;
        for (int32_t e = 0; e < E; ++e) {
            int32_t end = h_offs[e];
            int32_t cnt = end - prev;
            if (cnt > 0) {
                at::Tensor dd_s = d_down_raw.narrow(0, prev, cnt);
                if (needs_wd) {
                    at::Tensor dwd_e = d_wd_t.select(0, e);
                    if (g_tunable_gemm_enabled) {
                        tg_run_gemm_2d_into(
                            dd_s, gated_opt->narrow(0, prev, cnt), dwd_e, empty_bg,
                            M, cnt, H, 0, 1, 0, 0.0f, std::nullopt, true);
                    } else {
                        at::mm_out(dwd_e, gated_opt->narrow(0, prev, cnt).t(), dd_s);
                    }
                }
                if (need_gu) {
                    at::Tensor dg_s = d_gated_t.narrow(0, prev, cnt);
                    if (g_tunable_gemm_enabled) {
                        tg_run_gemm_2d_into(
                            wd.select(0, e), dd_s, dg_s, empty_bg,
                            cnt, H, M, 1, 0, 0, 0.0f, std::nullopt, true);
                    } else {
                        at::mm_out(dg_s, dd_s, wd.select(0, e).t());
                    }
                }
            } else if (needs_wd && g_tunable_gemm_enabled) {
                d_wd_t.select(0, e).zero_();
            }
            prev = end;
        }
        d_down_raw = at::Tensor();
        if (needs_wd) {
            d_wd = (d_wd_t.scalar_type() != w_down.scalar_type()) ? d_wd_t.to(w_down.scalar_type()) : d_wd_t;
        }
        if (need_gu) {
            std::optional<at::Tensor> dg_in = d_gated_t;
            d_gated_t = at::Tensor();
            launch_moe_glu_bwd_mem(
                g_saved, u_saved, g_scales, u_scales, b_gate_up, std::nullopt, offs, sorted_expert_ids,
                dg_in, sorted_weights, std::nullopt,
                d_gu_opt, unused_dup, w_gated_opt, d_sw_opt, d_bgu, unused_dbu,
                E, M, alpha, limit, /*interleaved=*/true, fp8_saved_acts, /*adjoint=*/false,
                false, false, true, needs_bgu, false, stream);
        }
    }

    if (need_gu && d_gu_opt.has_value()) {
        at::Tensor st_bf16;
        if (needs_wgu) {
            st_bf16 = fp8_saved_acts
                ? launch_dequant_1x128_fp8_to_bf16(st_saved, *st_scales, n_valid, H, stream)
                : st_saved;
        }
        at::Tensor d_wgu_t = needs_wgu
            ? (g_tunable_gemm_enabled ? at::empty({E, H, M2}, go.options()) : at::zeros({E, H, M2}, go.options()))
            : at::Tensor();
        at::Tensor d_st = needs_tok ? at::empty({n_valid, H}, go.options()) : at::Tensor();
        int32_t prev = 0;
        for (int32_t e = 0; e < E; ++e) {
            int32_t end = h_offs[e];
            int32_t cnt = end - prev;
            if (cnt > 0) {
                at::Tensor dgu_s = d_gu_opt->narrow(0, prev, cnt);
                if (needs_wgu) {
                    at::Tensor dwgu_e = d_wgu_t.select(0, e);
                    if (g_tunable_gemm_enabled) {
                        tg_run_gemm_2d_into(
                            dgu_s, st_bf16.narrow(0, prev, cnt), dwgu_e, empty_bg,
                            H, cnt, M2, 0, 1, 0, 0.0f, std::nullopt, true);
                    } else {
                        at::mm_out(dwgu_e, st_bf16.narrow(0, prev, cnt).t(), dgu_s);
                    }
                }
                if (needs_tok) {
                    at::Tensor dst_s = d_st.narrow(0, prev, cnt);
                    if (g_tunable_gemm_enabled) {
                        tg_run_gemm_2d_into(
                            wgu.select(0, e), dgu_s, dst_s, empty_bg,
                            cnt, M2, H, 1, 0, 0, 0.0f, std::nullopt, true);
                    } else {
                        at::mm_out(dst_s, dgu_s, wgu.select(0, e).t());
                    }
                }
            } else if (needs_wgu && g_tunable_gemm_enabled) {
                d_wgu_t.select(0, e).zero_();
            }
            prev = end;
        }
        st_bf16 = at::Tensor();
        d_gu_opt.reset();
        if (needs_wgu) {
            d_wgu = (d_wgu_t.scalar_type() != w_gate_up.scalar_type()) ? d_wgu_t.to(w_gate_up.scalar_type()) : d_wgu_t;
        }
        if (needs_tok) {
            at::Tensor dtok_t = at::empty({n_rows, H}, go.options());
            launch_moe_gather_reduce_bwd(
                d_st, std::nullopt, inv_map, dtok_t, n_rows, n_valid, H, static_cast<int32_t>(top_k), false, stream);
            d_tok = dtok_t;
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_tok, d_weights, d_wgu, d_bgu, d_wd, d_bd};
}

// ============================================================================
// Fused Multi-Layer Router Aux Loss Forward & Backward
// ============================================================================

std::tuple<at::Tensor, at::Tensor, at::Tensor> aux_loss_fwd(
    const std::vector<at::Tensor>& gate_logits,
    const std::optional<at::Tensor>& attention_mask,
    int64_t num_experts,
    int64_t top_k
) {
    const int32_t L = static_cast<int32_t>(gate_logits.size());
    TORCH_CHECK(L > 0, "aux_loss_fwd requires non-empty gate_logits");
    TORCH_CHECK(num_experts <= 512, "aux_loss_fwd supports num_experts <= 512");
    c10::cuda::CUDAGuard device_guard(gate_logits[0].device());

    const int64_t T = gate_logits[0].size(0);
    const int32_t E = static_cast<int32_t>(num_experts);
    const int32_t K = static_cast<int32_t>(top_k);
    const auto f32_opts = gate_logits[0].options().dtype(at::kFloat);

    at::Tensor masked_counts = at::zeros({L, E}, f32_opts);
    at::Tensor raw_counts = at::zeros({L, E}, f32_opts);
    at::Tensor global_probs = at::zeros({E}, f32_opts);
    at::Tensor total_rows = at::zeros({1}, f32_opts);
    at::Tensor loss = at::empty({}, f32_opts);
    at::Tensor grad_coeff = at::empty({E}, f32_opts);

    const bool has_mask = attention_mask.has_value() && attention_mask->defined();
    at::Tensor mask_f32;
    if (has_mask) {
        mask_f32 = attention_mask->reshape({-1}).to(gate_logits[0].device(), at::kFloat).contiguous();
    }

    const int64_t blocks_y = std::min<int64_t>(32, std::max<int64_t>(1, (T + 255) / 256));
    const size_t smem_bytes = static_cast<size_t>(3 * E + 1) * sizeof(float);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool is_fp32 = (gate_logits[0].scalar_type() == at::kFloat);

    // Chunk across L in groups of MAX_LAYERS_BATCH (64)
    for (int32_t l0 = 0; l0 < L; l0 += MAX_LAYERS_BATCH) {
        int32_t chunk = std::min<int32_t>(MAX_LAYERS_BATCH, L - l0);
        ConstPtrTable table;
        for (int32_t i = 0; i < chunk; ++i) {
            table.ptrs[i] = gate_logits[l0 + i].data_ptr();
        }
        dim3 grid(chunk, blocks_y);
        if (is_fp32) {
            aux_loss_accum_kernel<float><<<grid, 256, smem_bytes, stream>>>(
                table, has_mask ? mask_f32.data_ptr<float>() : nullptr,
                masked_counts.data_ptr<float>() + l0 * E,
                raw_counts.data_ptr<float>() + l0 * E,
                global_probs.data_ptr<float>(), total_rows.data_ptr<float>(),
                chunk, T, E, K, has_mask);
        } else {
            aux_loss_accum_kernel<__nv_bfloat16><<<grid, 256, smem_bytes, stream>>>(
                table, has_mask ? mask_f32.data_ptr<float>() : nullptr,
                masked_counts.data_ptr<float>() + l0 * E,
                raw_counts.data_ptr<float>() + l0 * E,
                global_probs.data_ptr<float>(), total_rows.data_ptr<float>(),
                chunk, T, E, K, has_mask);
        }
    }

    aux_loss_finalize_kernel<<<1, 256, 0, stream>>>(
        masked_counts.data_ptr<float>(), global_probs.data_ptr<float>(),
        total_rows.data_ptr<float>(), loss.data_ptr<float>(), grad_coeff.data_ptr<float>(),
        L, E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {loss, grad_coeff, raw_counts};
}

std::vector<at::Tensor> aux_loss_bwd(
    const at::Tensor& grad_out,
    const std::vector<at::Tensor>& gate_logits,
    const at::Tensor& grad_coeff,
    const std::optional<at::Tensor>& attention_mask
) {
    const int32_t L = static_cast<int32_t>(gate_logits.size());
    c10::cuda::CUDAGuard device_guard(gate_logits[0].device());
    const int64_t T = gate_logits[0].size(0);
    const int32_t E = static_cast<int32_t>(gate_logits[0].size(1));

    at::Tensor go_f32 = (grad_out.scalar_type() == at::kFloat)
        ? grad_out.contiguous()
        : grad_out.to(at::kFloat).contiguous();
    const bool has_mask = attention_mask.has_value() && attention_mask->defined();
    at::Tensor mask_f32;
    if (has_mask) {
        mask_f32 = attention_mask->reshape({-1}).to(gate_logits[0].device(), at::kFloat).contiguous();
    }

    std::vector<at::Tensor> d_gates;
    d_gates.reserve(L);
    for (int32_t l = 0; l < L; ++l) {
        d_gates.emplace_back(at::empty_like(gate_logits[l]));
    }

    const int64_t blocks_y = (T + 7) / 8;
    const size_t smem_bytes = static_cast<size_t>(E) * sizeof(float);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool is_fp32 = (gate_logits[0].scalar_type() == at::kFloat);

    for (int32_t l0 = 0; l0 < L; l0 += MAX_LAYERS_BATCH) {
        int32_t chunk = std::min<int32_t>(MAX_LAYERS_BATCH, L - l0);
        ConstPtrTable g_table;
        MutPtrTable dg_table;
        for (int32_t i = 0; i < chunk; ++i) {
            g_table.ptrs[i] = gate_logits[l0 + i].data_ptr();
            dg_table.ptrs[i] = d_gates[l0 + i].data_ptr();
        }
        dim3 grid(chunk, blocks_y);
        if (is_fp32) {
            aux_loss_bwd_kernel<float><<<grid, 256, smem_bytes, stream>>>(
                g_table, dg_table, grad_coeff.data_ptr<float>(), go_f32.data_ptr<float>(),
                has_mask ? mask_f32.data_ptr<float>() : nullptr, T, E, has_mask);
        } else {
            aux_loss_bwd_kernel<__nv_bfloat16><<<grid, 256, smem_bytes, stream>>>(
                g_table, dg_table, grad_coeff.data_ptr<float>(), go_f32.data_ptr<float>(),
                has_mask ? mask_f32.data_ptr<float>() : nullptr, T, E, has_mask);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return d_gates;
}

std::tuple<at::Tensor, at::Tensor> rmsnorm_fwd(
    const at::Tensor& x,
    const at::Tensor& w,
    double eps
) {
    c10::cuda::CUDAGuard device_guard(x.device());
    const auto shape = x.sizes();
    const int64_t H = x.size(-1);
    const int64_t T = x.numel() / H;
    at::Tensor x2d = x.contiguous().view({T, H});
    at::Tensor out = at::empty({T, H}, x2d.options());
    at::Tensor rstd = at::empty({T}, x2d.options().dtype(at::kFloat));
    at::Tensor empty_res;
    if (T > 0) {
        launch_rmsnorm_fwd(x2d, std::nullopt, w, empty_res, out, rstd, eps);
    }
    return {out.view(shape), rstd};
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> rmsnorm_bwd(
    const at::Tensor& dy,
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& rstd,
    bool needs_dx,
    bool needs_dw
) {
    c10::cuda::CUDAGuard device_guard(x.device());
    const auto shape = x.sizes();
    const int64_t H = x.size(-1);
    const int64_t T = x.numel() / H;
    if (T == 0) {
        return {
            needs_dx ? std::optional<at::Tensor>(at::zeros_like(x)) : std::nullopt,
            needs_dw ? std::optional<at::Tensor>(at::zeros_like(w)) : std::nullopt,
        };
    }
    at::Tensor x2d = x.contiguous().view({T, H});
    at::Tensor dy2d = dy.contiguous().view({T, H});
    auto [dx, dw] = launch_rmsnorm_bwd_add(dy2d, std::nullopt, x2d, w, rstd, needs_dx, needs_dw);
    return {
        needs_dx ? std::optional<at::Tensor>(dx.view(shape)) : std::nullopt,
        needs_dw ? std::optional<at::Tensor>(dw) : std::nullopt,
    };
}

"""

_CUDA_BINDINGS = r"""
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("has_fa3_cpp_op", &has_fa3_cpp_op);
    m.def("set_moe_bw_enabled", &set_moe_bw_enabled);
    m.def("get_moe_bw_enabled", &get_moe_bw_enabled);
    m.def("set_tunable_gemm_enabled", &set_tunable_gemm_enabled);
    m.def("get_tunable_gemm_enabled", &get_tunable_gemm_enabled);
    m.def("set_fixed_step_fast_enabled", &set_fixed_step_fast_enabled);
    m.def("get_fixed_step_fast_enabled", &get_fixed_step_fast_enabled);
    m.def("batched_expert_bincount", &batched_expert_bincount);
    m.def("tunable_gemm_stats", &tunable_gemm_stats);
    m.def("tunable_gemm_report", &tunable_gemm_report);
    m.def("reset_tunable_gemm_caches", &reset_tunable_gemm_caches);
    m.def("rmsnorm_fwd", &rmsnorm_fwd);
    m.def("rmsnorm_bwd", &rmsnorm_bwd);
    m.def("rmsnorm_recomp", &rmsnorm_recomp);
    m.def("attn_pre_fa_fwd", &attn_pre_fa_fwd,
          py::arg("hidden"), py::arg("w1"), py::arg("eps1"),
          py::arg("wq"), py::arg("bq"), py::arg("wk"), py::arg("bk"), py::arg("wv"), py::arg("bv"),
          py::arg("cos"), py::arg("sin"), py::arg("n_qh"), py::arg("n_kh"), py::arg("hd"),
          py::arg("save_normed1") = true);
    m.def("attn_post_fa_fwd", &attn_post_fa_fwd);
    m.def("attn_block_fa3_fwd", &attn_block_fa3_fwd,
          py::arg("hidden"), py::arg("w1"), py::arg("eps1"),
          py::arg("wq"), py::arg("bq"), py::arg("wk"), py::arg("bk"), py::arg("wv"), py::arg("bv"),
          py::arg("wo"), py::arg("bo"), py::arg("w2"), py::arg("eps2"),
          py::arg("cos"), py::arg("sin"), py::arg("n_qh"), py::arg("n_kh"), py::arg("hd"),
          py::arg("softmax_scale"), py::arg("window_left"), py::arg("window_right"),
          py::arg("cu_seqlens_q"), py::arg("cu_seqlens_k"), py::arg("max_seqlen_q"), py::arg("max_seqlen_k"),
          py::arg("save_normed1") = true);
    m.def("attn_post_fa_bwd", &attn_post_fa_bwd);
    m.def("attn_pre_fa_bwd", &attn_pre_fa_bwd);
    m.def("attn_block_fa3_bwd", &attn_block_fa3_bwd);
    m.def("router_topk_fwd", &router_topk_fwd);
    m.def("router_topk_bwd", &router_topk_bwd);
    m.def("moe_grouped_fwd", &moe_grouped_fwd);
    m.def("moe_grouped_bwd", &moe_grouped_bwd);
    m.def("moe_grouped_fwd_mem", &moe_grouped_fwd_mem);
    m.def("moe_grouped_bwd_mem", &moe_grouped_bwd_mem);
    m.def("moe_interleaved_fwd", &moe_interleaved_fwd);
    m.def("moe_interleaved_bwd", &moe_interleaved_bwd);
    m.def("moe_interleaved_fwd_mem", &moe_interleaved_fwd_mem);
    m.def("moe_interleaved_bwd_mem", &moe_interleaved_bwd_mem);
    m.def("aux_loss_fwd", &aux_loss_fwd);
    m.def("aux_loss_bwd", &aux_loss_bwd);
    m.def("aux_loss_v2_fwd", &aux_loss_v2_fwd);
    m.def("aux_loss_v2_bwd", &aux_loss_v2_bwd);
}
"""

_CUDA_SRC = (
    _CUDA_HEADER
    + TUNABLE_GEMM_CUDA_SRC
    + _CUDA_COMMON
    + STEP_FAST_CUDA_SRC
    + _CUDA_BODY
    + AUX_LOSS_V2_CUDA_SRC
    + _CUDA_BINDINGS
)

ATTN_BACKEND_FA2 = 0
ATTN_BACKEND_FA3 = 1
ATTN_BACKEND_SDPA = 2

_ext_cache: dict[str, Any] = {}
_fa2_cuda_mod: Any = None
_fa2_checked: bool = False
_fa2_device_ok: dict[int, bool] = {}
_sdpa_mask_cache: dict[tuple[torch.device, int, int], torch.Tensor] = {}
_backbone_experts_collector: list[torch.Tensor] | None = None


def set_backbone_experts_collector(collector: list[torch.Tensor] | None) -> list[torch.Tensor] | None:
    """Install (or clear) the per-forward detached expert-id collector for ``GptOssBackboneFunction``."""
    global _backbone_experts_collector
    prev = _backbone_experts_collector
    _backbone_experts_collector = collector
    return prev


def _writable_jit_dir(tag: str) -> str:
    """Return a writable cache directory outside the repo tree for the compiled CUDA extension."""
    candidates = [data_path("jit", tag), os.path.join(tempfile.gettempdir(), "halo_jit", tag)]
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


def get_gptoss_cuda_sources() -> dict[str, str]:
    """Return the raw C++/CUDA source sections for parallel multi-TU compilation."""
    return {
        "common": _CUDA_COMMON,
        "body": _CUDA_BODY,
        "tunable_gemm": TUNABLE_GEMM_CUDA_SRC,
        "step_fast": STEP_FAST_CUDA_SRC,
        "aux_loss_v2": AUX_LOSS_V2_CUDA_SRC,
        "bindings": _CUDA_BINDINGS,
        "full_src": _CUDA_SRC,
    }


def load_gptoss_cuda_ops(arch_tag: str | None = None):
    """Compile (once, flock-guarded across ranks) and return the C++/CUDA extension module."""
    if arch_tag is None:
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            arch_tag = f"sm{major}{minor}"
        else:
            arch_tag = "cpu"
    parallel = gptoss_async_precompile_enabled()
    key = f"{arch_tag}:mtu" if parallel else arch_tag
    if key in _ext_cache:
        return _ext_cache[key]

    if parallel:
        mod = load_gptoss_cuda_ops_parallel(get_gptoss_cuda_sources(), arch_tag=arch_tag)
        mod.set_moe_bw_enabled(gptoss_moe_bw_enabled())
        mod.set_tunable_gemm_enabled(gptoss_tunable_gemm_enabled())
        mod.set_fixed_step_fast_enabled(gptoss_fixed_step_fast_enabled())
        _ext_cache[key] = mod
        return mod

    load_inline = importlib.import_module("torch.utils.cpp_extension").load_inline

    src_hash = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    cuda_ver = (torch.version.cuda or "none").replace(".", "_")
    torch_ver = torch.__version__.split("+")[0].replace(".", "_")
    tag = f"gptoss_fast_{src_hash}_pt{torch_ver}_cu{cuda_ver}_{arch_tag}"
    build_dir = _writable_jit_dir(tag)
    lock_path = os.path.join(build_dir, ".build.lock")

    with open(lock_path, "w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            mod = load_inline(
                name=f"_halo_{tag}",
                cpp_sources="",
                cuda_sources=_CUDA_SRC,
                build_directory=build_dir,
                extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
                extra_cflags=["-O3"],
                extra_include_paths=["/usr/local/cuda/include"],
                extra_ldflags=["-L/usr/local/cuda/lib64", "-lcublasLt"],
                with_cuda=True,
                verbose=False,
            )
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    mod.set_moe_bw_enabled(gptoss_moe_bw_enabled())
    mod.set_tunable_gemm_enabled(gptoss_tunable_gemm_enabled())
    mod.set_fixed_step_fast_enabled(gptoss_fixed_step_fast_enabled())
    _ext_cache[key] = mod
    return mod


def gptoss_tunable_gemm_stats() -> dict[str, int | float]:
    """Return in-memory cache counts and tuning time for ``HALO_GPTOSS_TUNABLE_GEMM``."""
    if not _ext_cache:
        return {
            "total_2d": 0,
            "cublaslt_2d": 0,
            "total_grouped": 0,
            "cublaslt_grouped": 0,
            "loop2d_grouped": 0,
            "tune_wall_ms": 0.0,
        }
    mod = next(iter(_ext_cache.values()))
    total_2d, lt_2d, total_grp, lt_grp, loop2d_grp, tune_ms = mod.tunable_gemm_stats()
    return {
        "total_2d": total_2d,
        "cublaslt_2d": lt_2d,
        "total_grouped": total_grp,
        "cublaslt_grouped": lt_grp,
        "loop2d_grouped": loop2d_grp,
        "tune_wall_ms": tune_ms,
    }


def gptoss_tunable_gemm_report() -> list[str]:
    """Return formatted per-shape tuning diagnostics for every cached 2D and grouped plan."""
    if not _ext_cache:
        return []
    return list(next(iter(_ext_cache.values())).tunable_gemm_report())


def _get_fa2_cuda():
    global _fa2_cuda_mod, _fa2_checked
    if not _fa2_checked:
        _fa2_checked = True
        try:
            _fa2_cuda_mod = importlib.import_module("flash_attn_2_cuda")
        except ImportError:
            _fa2_cuda_mod = None
    return _fa2_cuda_mod


def fa2_cuda_runs_on_device() -> bool:
    """Probe once per CUDA device whether the installed ``flash_attn_2_cuda`` binary has a kernel image for it."""
    if not torch.cuda.is_available():
        return False
    dev = torch.cuda.current_device()
    if dev in _fa2_device_ok:
        return _fa2_device_ok[dev]
    fa2 = _get_fa2_cuda()
    if fa2 is None:
        _fa2_device_ok[dev] = False
        return False
    try:
        probe = torch.zeros((1, 1, 1, 16), device=f"cuda:{dev}", dtype=torch.bfloat16)
        fa2.fwd(probe, probe, probe, None, None, 0.0, 0.25, True, -1, -1, 0.0, False, None)
        torch.cuda.synchronize(dev)
        _fa2_device_ok[dev] = True
    except Exception:
        _fa2_device_ok[dev] = False
    return _fa2_device_ok[dev]


def _cached_sdpa_sliding_mask(device: torch.device, seq_len: int, window_left: int) -> torch.Tensor | None:
    if window_left < 0:
        return None
    sliding_window = window_left + 1
    if seq_len <= sliding_window:
        return None
    key = (device, seq_len, sliding_window)
    mask = _sdpa_mask_cache.get(key)
    if mask is None:
        if len(_sdpa_mask_cache) >= 8:
            _sdpa_mask_cache.clear()
        q_idx = torch.arange(seq_len, device=device)[:, None]
        k_idx = torch.arange(seq_len, device=device)[None, :]
        mask = ((q_idx >= k_idx) & ((q_idx - k_idx) < sliding_window)).view(1, 1, seq_len, seq_len)
        _sdpa_mask_cache[key] = mask
    return mask


def _repeat_kv_bhsd(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    b, n_kh, s, hd = x.shape
    return x[:, :, None, :, :].expand(b, n_kh, n_rep, s, hd).reshape(b, n_kh * n_rep, s, hd)


def _sdpa_fwd_direct(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    window_left: int,
    *,
    need_bwd: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Run PyTorch SDPA on BSHD ``q, k, v`` with a single detached leaf graph for zero-recompute backward."""
    mask = _cached_sdpa_sliding_mask(q.device, q.size(1), window_left)
    n_qh = q.size(2)
    n_kh = k.size(2)
    # PyTorch memory-efficient attention rejects enable_gqa=True alongside an explicit attn_mask
    # and falls back to O(S^2) math attention; expand K/V as transformers' sdpa_attention_forward does.
    expand_kv = mask is not None and n_qh != n_kh
    enable_gqa = (n_qh != n_kh) and not expand_kv
    if not need_bwd:
        k_t = _repeat_kv_bhsd(k.transpose(1, 2), n_qh // n_kh) if expand_kv else k.transpose(1, 2)
        v_t = _repeat_kv_bhsd(v.transpose(1, 2), n_qh // n_kh) if expand_kv else v.transpose(1, 2)
        out_bhsd = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2),
            k_t,
            v_t,
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=(mask is None),
            scale=softmax_scale,
            enable_gqa=enable_gqa,
        )
        return out_bhsd.transpose(1, 2).contiguous(), None
    with torch.enable_grad():
        q_l = q.detach().requires_grad_(True)
        k_l = k.detach().requires_grad_(True)
        v_l = v.detach().requires_grad_(True)
        k_t = _repeat_kv_bhsd(k_l.transpose(1, 2), n_qh // n_kh) if expand_kv else k_l.transpose(1, 2)
        v_t = _repeat_kv_bhsd(v_l.transpose(1, 2), n_qh // n_kh) if expand_kv else v_l.transpose(1, 2)
        out_bhsd = torch.nn.functional.scaled_dot_product_attention(
            q_l.transpose(1, 2),
            k_t,
            v_t,
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=(mask is None),
            scale=softmax_scale,
            enable_gqa=enable_gqa,
        )
    return out_bhsd.detach().transpose(1, 2).contiguous(), (out_bhsd, q_l, k_l, v_l)


def _sdpa_bwd_direct(
    d_attn_out: torch.Tensor,
    sdpa_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_bhsd, q_l, k_l, v_l = sdpa_state
    dq, dk, dv = torch.autograd.grad(
        out_bhsd,
        (q_l, k_l, v_l),
        d_attn_out.view(q_l.shape).transpose(1, 2),
    )
    return dq.contiguous(), dk.contiguous(), dv.contiguous()


def _fa2_fwd_direct(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    window_left: int,
    window_right: int,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int | None,
    max_seqlen_k: int | None,
):
    fa2 = _get_fa2_cuda()
    if cu_seqlens_q is not None:
        q_v = q.view(-1, q.size(2), q.size(3))
        k_v = k.view(-1, k.size(2), k.size(3))
        v_v = v.view(-1, v.size(2), v.size(3))
        out, lse, _, rng_state = fa2.varlen_fwd(
            q_v,
            k_v,
            v_v,
            None,
            cu_seqlens_q,
            cu_seqlens_k,
            None,
            None,
            None,
            None,
            max_seqlen_q,
            max_seqlen_k,
            0.0,
            softmax_scale,
            False,
            True,
            window_left,
            window_right,
            0.0,
            False,
            None,
        )
        return out, lse, rng_state
    out, lse, _, rng_state = fa2.fwd(
        q,
        k,
        v,
        None,
        None,
        0.0,
        softmax_scale,
        True,
        window_left,
        window_right,
        0.0,
        False,
        None,
    )
    return out, lse, rng_state


def _fa2_bwd_direct(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    rng_state: torch.Tensor,
    softmax_scale: float,
    window_left: int,
    window_right: int,
    deterministic: bool,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int | None,
    max_seqlen_k: int | None,
):
    fa2 = _get_fa2_cuda()
    if cu_seqlens_q is not None:
        q_v = q.view(-1, q.size(2), q.size(3))
        k_v = k.view(-1, k.size(2), k.size(3))
        v_v = v.view(-1, v.size(2), v.size(3))
        dq = torch.empty_like(q_v)
        dk = torch.empty_like(k_v)
        dv = torch.empty_like(v_v)
        fa2.varlen_bwd(
            dout.view(out.shape),
            q_v,
            k_v,
            v_v,
            out,
            lse,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            cu_seqlens_k,
            None,
            max_seqlen_q,
            max_seqlen_k,
            0.0,
            softmax_scale,
            False,
            True,
            window_left,
            window_right,
            0.0,
            deterministic,
            None,
            rng_state,
        )
        return dq, dk, dv
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    fa2.bwd(
        dout.view(out.shape),
        q,
        k,
        v,
        out,
        lse,
        dq,
        dk,
        dv,
        None,
        0.0,
        softmax_scale,
        True,
        window_left,
        window_right,
        0.0,
        deterministic,
        None,
        rng_state,
    )
    return dq, dk, dv


def _needs_mask(needs: tuple[bool, ...]) -> int:
    mask = 0
    for bit, needed in enumerate(needs):
        if needed:
            mask |= 1 << bit
    return mask


def _forward_ops(ctx, moe_bw=None, tunable_gemm=None, fixed_step_fast=None):
    """Keep per-call overrides local; caller-supplied flags were set by the outer fast path."""
    ext = load_gptoss_cuda_ops()
    ctx.moe_bw = gptoss_moe_bw_enabled() if moe_bw is None else bool(moe_bw)
    ctx.tunable_gemm = gptoss_tunable_gemm_enabled() if tunable_gemm is None else bool(tunable_gemm)
    ctx.fixed_step_fast = gptoss_fixed_step_fast_enabled() if fixed_step_fast is None else bool(fixed_step_fast)
    if moe_bw is None:
        ext.set_moe_bw_enabled(ctx.moe_bw)
    if tunable_gemm is None:
        ext.set_tunable_gemm_enabled(ctx.tunable_gemm)
    if fixed_step_fast is None:
        ext.set_fixed_step_fast_enabled(ctx.fixed_step_fast)
    return ext


def _backward_ops(ctx):
    ext = load_gptoss_cuda_ops()
    ext.set_moe_bw_enabled(ctx.moe_bw)
    ext.set_tunable_gemm_enabled(ctx.tunable_gemm)
    ext.set_fixed_step_fast_enabled(ctx.fixed_step_fast)
    return ext


def _attention_forward(ext, hidden, params, geometry, config, trim_mem, *, need_bwd=None):
    """Run the chosen backend. SDPA keeps a graph separate from the tensor-only FA2 RNG slot."""
    w1, wq, bq, wk, bk, wv, bv, wo, bo, w2 = params
    cos, sin, cu_q, cu_k, max_q, max_k = geometry
    eps1, eps2, n_qh, n_kh, hd, scale, left, right, backend, _ = config
    save_normed1 = not trim_mem
    rng_state = sdpa_state = None
    if backend == ATTN_BACKEND_FA3:
        res2, normed2, rstd2, normed1, rstd1, q, k, v, attn_out, lse = ext.attn_block_fa3_fwd(
            hidden,
            w1,
            eps1,
            wq,
            bq,
            wk,
            bk,
            wv,
            bv,
            wo,
            bo,
            w2,
            eps2,
            cos,
            sin,
            n_qh,
            n_kh,
            hd,
            scale,
            left,
            right,
            cu_q,
            cu_k,
            max_q,
            max_k,
            save_normed1,
        )
    else:
        normed1, rstd1, q, k, v = ext.attn_pre_fa_fwd(
            hidden, w1, eps1, wq, bq, wk, bk, wv, bv, cos, sin, n_qh, n_kh, hd, save_normed1
        )
        if backend == ATTN_BACKEND_SDPA:
            if need_bwd is None:
                need_bwd = hidden.requires_grad or wq.requires_grad or wk.requires_grad or wv.requires_grad
            attn_out, sdpa_state = _sdpa_fwd_direct(q, k, v, scale, left, need_bwd=need_bwd)
            lse = None
        else:
            attn_out, lse, rng_state = _fa2_fwd_direct(q, k, v, scale, left, right, cu_q, cu_k, max_q, max_k)
        res2, normed2, rstd2 = ext.attn_post_fa_fwd(hidden, attn_out, wo, bo, w2, eps2)
    saved = (normed1 if save_normed1 else None, rstd1, q, k, v, attn_out, lse)
    return res2, normed2, rstd2, saved, rng_state, sdpa_state


def _attention_backward(
    ext,
    d_res2,
    d_normed2,
    hidden,
    weights,
    geometry,
    config,
    saved,
    res2,
    rstd2,
    rng_state,
    sdpa_state,
    needs,
    *,
    head_shape=None,
):
    w1, wq, wk, wv, wo, w2 = weights
    cos, sin, cu_q, cu_k, max_q, max_k = geometry
    scale, left, right, backend, deterministic = config
    normed1, rstd1, q, k, v, attn_out, lse = saved
    mask = _needs_mask(needs)
    if backend == ATTN_BACKEND_FA3:
        return ext.attn_block_fa3_bwd(
            d_res2,
            d_normed2,
            res2,
            w2,
            rstd2,
            normed1,
            hidden,
            w1,
            rstd1,
            q,
            k,
            v,
            attn_out,
            lse,
            wq,
            wk,
            wv,
            wo,
            cos,
            sin,
            scale,
            left,
            right,
            deterministic,
            cu_q,
            cu_k,
            max_q,
            max_k,
            mask,
        )
    d_o_out, dw2, d_attn_out, dwo, dbo = ext.attn_post_fa_bwd(
        d_res2, d_normed2, res2, w2, rstd2, attn_out, wo, needs[10], needs[8], needs[9]
    )
    if backend == ATTN_BACKEND_SDPA:
        dq, dk, dv = _sdpa_bwd_direct(d_attn_out, sdpa_state)
    else:
        dq, dk, dv = _fa2_bwd_direct(
            d_attn_out, q, k, v, attn_out, lse, rng_state, scale, left, right, deterministic, cu_q, cu_k, max_q, max_k
        )
    del d_attn_out
    if head_shape is None:
        head_shape = q.size(2), k.size(2), q.size(3)
    pre = ext.attn_pre_fa_bwd(d_o_out, dq, dk, dv, normed1, hidden, w1, rstd1, wq, wk, wv, cos, sin, *head_shape, mask)
    return *pre, dwo, dbo, dw2


class GptOssAttnBlockFunction(torch.autograd.Function):
    """One autograd node for RMSNorm1 -> QKV -> BSHD RoPE -> FA2/FA3 -> O -> Residual + RMSNorm2."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        w1: torch.Tensor,
        wq: torch.Tensor,
        bq: torch.Tensor | None,
        wk: torch.Tensor,
        bk: torch.Tensor | None,
        wv: torch.Tensor,
        bv: torch.Tensor | None,
        wo: torch.Tensor,
        bo: torch.Tensor | None,
        w2: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
        eps1: float,
        eps2: float,
        n_qh: int,
        n_kh: int,
        hd: int,
        softmax_scale: float,
        window_left: int,
        window_right: int,
        attn_backend: int,
        deterministic: bool,
        trim_mem: bool = False,
        rstd2_slot: list[torch.Tensor] | None = None,
        moe_bw: bool | None = None,
        tunable_gemm: bool | None = None,
        fixed_step_fast: bool | None = None,
    ):
        ext = _forward_ops(ctx, moe_bw, tunable_gemm, fixed_step_fast)
        params = (w1, wq, bq, wk, bk, wv, bv, wo, bo, w2)
        geometry = (cos, sin, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
        config = (eps1, eps2, n_qh, n_kh, hd, softmax_scale, window_left, window_right, attn_backend, deterministic)
        res2, normed2, rstd2, saved, rng, ctx.sdpa_state = _attention_forward(
            ext, hidden, params, geometry, config, trim_mem
        )
        if rstd2_slot is not None:
            rstd2_slot.append(rstd2)
        ctx.save_for_backward(
            hidden, w1, wq, wk, wv, wo, w2, cos, sin, *saved, res2, rstd2, cu_seqlens_q, cu_seqlens_k, rng
        )
        ctx.meta = max_seqlen_q, max_seqlen_k, config[5:]
        return res2, normed2

    @staticmethod
    def backward(ctx, d_res2: torch.Tensor | None, d_normed2: torch.Tensor):
        hidden, w1, wq, wk, wv, wo, w2, cos, sin, *saved, res2, rstd2, cu_q, cu_k, rng = ctx.saved_tensors
        max_q, max_k, config = ctx.meta
        sdpa_state = ctx.sdpa_state
        ctx.sdpa_state = None
        grads = _attention_backward(
            _backward_ops(ctx),
            d_res2,
            d_normed2,
            hidden,
            (w1, wq, wk, wv, wo, w2),
            (cos, sin, cu_q, cu_k, max_q, max_k),
            config,
            saved,
            res2,
            rstd2,
            rng,
            sdpa_state,
            ctx.needs_input_grad[:11],
        )
        return (*grads, *((None,) * 21))


class GptOssRouterFunction(torch.autograd.Function):
    """One autograd node for GptOssTopKRouter: linear -> top-k -> softmax over selected logits."""

    @staticmethod
    def forward(
        ctx,
        flat_in: torch.Tensor,
        w_router: torch.Tensor,
        b_router: torch.Tensor | None,
        top_k: int,
        res2_ref: torch.Tensor | None = None,
        rstd2_ref: torch.Tensor | None = None,
        post_norm_mod: Any = None,
        fixed_step_fast: bool | None = None,
        experts_collector: list[torch.Tensor] | None = None,
    ):
        ext = load_gptoss_cuda_ops()
        use_fixed_fast = gptoss_fixed_step_fast_enabled() if fixed_step_fast is None else bool(fixed_step_fast)
        if fixed_step_fast is None:
            ext.set_fixed_step_fast_enabled(use_fixed_fast)
        ctx.fixed_step_fast = use_fixed_fast
        logits, weights, experts = ext.router_topk_fwd(flat_in, w_router, b_router, top_k)
        if experts_collector is not None:
            experts_collector.append(experts.detach())
        recomp_normed2 = res2_ref is not None and rstd2_ref is not None and post_norm_mod is not None
        ctx.recomp_normed2 = recomp_normed2
        ctx.post_norm_mod = post_norm_mod if recomp_normed2 else None
        if recomp_normed2:
            ctx.save_for_backward(res2_ref, rstd2_ref, weights, experts, w_router)
        else:
            ctx.save_for_backward(flat_in, None, weights, experts, w_router)
        ctx.mark_non_differentiable(experts)
        ctx.set_materialize_grads(False)
        return logits, weights, experts

    @staticmethod
    def backward(ctx, d_logits: torch.Tensor | None, d_weights: torch.Tensor | None, _d_experts):
        if d_logits is None and d_weights is None:
            ctx.post_norm_mod = None
            return None, None, None, None, None, None, None, None, None
        t0, rstd2_ref, weights, experts, w_router = ctx.saved_tensors
        ext = load_gptoss_cuda_ops()
        ext.set_fixed_step_fast_enabled(ctx.fixed_step_fast)
        if ctx.recomp_normed2:
            post_norm_mod = ctx.post_norm_mod
            ctx.post_norm_mod = None
            res2_2d = t0.view(-1, t0.size(-1))
            flat_in = (
                ext.rmsnorm_recomp(res2_2d, post_norm_mod.weight, rstd2_ref) if ctx.needs_input_grad[1] else res2_2d
            )
        else:
            flat_in = t0
        d_x, d_w, d_b = ext.router_topk_bwd(
            d_logits,
            d_weights,
            flat_in,
            weights,
            experts,
            w_router,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
        )
        return d_x, d_w, d_b, None, None, None, None, None, None


def _moe_forward(ext, tokens, experts, weights, params, residual, host_offs, config, n_local, n_valid):
    """Normalize the four kernel layouts to one saved-tensor order, preserving optional slots."""
    grouped, alpha, limit, trim, fp8 = config
    args = (tokens, experts, weights, *params, alpha, limit, n_local, n_valid)
    st_scale = gate_scale = up_scale = None
    if grouped:
        if trim or fp8:
            out, st, st_scale, offs, idx, sw, ids, inv, dest, gate, up, gate_scale, up_scale, gated, down = (
                ext.moe_grouped_fwd_mem(*args, residual, host_offs, trim, fp8)
            )
        else:
            out, st, offs, idx, sw, ids, inv, dest, gate, up, gated, down = ext.moe_grouped_fwd(
                *args, residual, host_offs
            )
    elif trim or fp8:
        out, st, st_scale, offs, host_offs, idx, sw, ids, inv, dest, gate, up, gate_scale, up_scale, gated, down = (
            ext.moe_interleaved_fwd_mem(*args, host_offs, residual, trim, fp8)
        )
        if not fp8:
            up = None
    else:
        out, st, offs, host_offs, idx, sw, ids, inv, dest, gate, gated, down = ext.moe_interleaved_fwd(
            *args, host_offs, residual
        )
        up = None
    if not fp8:
        st_scale = gate_scale = up_scale = None
    if trim:
        gated = down = None
    saved = (st, st_scale, offs, idx, sw, ids, inv, dest, gate, up, gate_scale, up_scale, gated, down)
    return out, host_offs, saved


def _moe_backward(ext, grad_out, n_rows, top_k, saved, params, host_offs, config, needs):
    grouped, alpha, limit, trim, fp8 = config
    st, st_scale, offs, idx, sw, ids, inv, dest, gate, up, gate_scale, up_scale, gated, down = saved
    args = (grad_out, n_rows, top_k, st)
    routing = (idx, sw, ids, inv, dest, gate)
    tail = (gated, down, *params, alpha, limit, _needs_mask(needs))
    if grouped:
        if trim or fp8:
            return ext.moe_grouped_bwd_mem(
                *args, st_scale, offs, *routing, up, gate_scale, up_scale, *tail, host_offs, trim, fp8
            )
        return ext.moe_grouped_bwd(*args, offs, *routing, up, *tail, host_offs)
    if trim or fp8:
        return ext.moe_interleaved_bwd_mem(
            *args, st_scale, offs, host_offs, *routing, up, gate_scale, up_scale, *tail, trim, fp8
        )
    return ext.moe_interleaved_bwd(*args, offs, host_offs, *routing, *tail)


def _expert_forward(
    ctx,
    tokens,
    weights,
    params,
    residual,
    experts,
    alpha,
    limit,
    n_local,
    n_valid,
    host_offs,
    trim_mem,
    fp8_saved_acts,
    moe_bw,
    tunable_gemm,
    fixed_step_fast,
    *,
    grouped,
):
    ext = _forward_ops(ctx, moe_bw, tunable_gemm, fixed_step_fast)
    trim = gptoss_fast_path_mem_enabled() if trim_mem is None else bool(trim_mem)
    if fp8_saved_acts is None:
        needs_any = any(t is not None and t.requires_grad for t in (tokens, weights, *params))
        fp8 = gptoss_fp8_saved_acts_enabled() and needs_any
    else:
        fp8 = bool(fp8_saved_acts)
    config = (grouped, alpha, limit, trim, fp8)
    out, ctx.host_offs, saved = _moe_forward(
        ext, tokens, experts, weights, params, residual, host_offs, config, n_local, n_valid
    )
    ctx.save_for_backward(*saved, *params)
    ctx.meta = (tokens.size(0), experts.size(1), residual is not None, config, len(params))
    return out


def _expert_backward(ctx, grad_out):
    n_rows, top_k, has_residual, config, n_params = ctx.meta
    tensors = ctx.saved_tensors
    residual_idx = 2 + n_params
    grads = _moe_backward(
        _backward_ops(ctx),
        grad_out,
        n_rows,
        top_k,
        tensors[:-n_params],
        tensors[-n_params:],
        ctx.host_offs,
        config,
        ctx.needs_input_grad[:residual_idx],
    )
    d_res = grad_out if has_residual and ctx.needs_input_grad[residual_idx] else None
    return (*grads, d_res, *((None,) * 11))


class GptOssMoEGroupedFunction(torch.autograd.Function):
    """One autograd node for local grouped-GEMM MoE compute (sort, permute, 3 grouped_mm, bias+GLU, unpermute)."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        weights: torch.Tensor,
        w_gate: torch.Tensor,
        b_gate: torch.Tensor | None,
        w_up: torch.Tensor,
        b_up: torch.Tensor | None,
        w_down: torch.Tensor,
        b_down: torch.Tensor | None,
        residual: torch.Tensor | None,
        experts: torch.Tensor,
        alpha: float,
        limit: float,
        n_local: int,
        n_valid: int,
        host_offs: torch.Tensor | None = None,
        trim_mem: bool | None = None,
        fp8_saved_acts: bool | None = None,
        moe_bw: bool | None = None,
        tunable_gemm: bool | None = None,
        fixed_step_fast: bool | None = None,
    ):
        return _expert_forward(
            ctx,
            tokens,
            weights,
            (w_gate, b_gate, w_up, b_up, w_down, b_down),
            residual,
            experts,
            alpha,
            limit,
            n_local,
            n_valid,
            host_offs,
            trim_mem,
            fp8_saved_acts,
            moe_bw,
            tunable_gemm,
            fixed_step_fast,
            grouped=True,
        )

    backward = staticmethod(_expert_backward)


class GptOssMoEInterleavedFunction(torch.autograd.Function):
    """One autograd node for interleaved-layout local MoE compute (SM89 / non-grouped_mm)."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        weights: torch.Tensor,
        w_gate_up: torch.Tensor,
        b_gate_up: torch.Tensor | None,
        w_down: torch.Tensor,
        b_down: torch.Tensor | None,
        residual: torch.Tensor | None,
        experts: torch.Tensor,
        alpha: float,
        limit: float,
        n_local: int,
        n_valid: int,
        host_offs: torch.Tensor | None,
        trim_mem: bool | None = None,
        fp8_saved_acts: bool | None = None,
        moe_bw: bool | None = None,
        tunable_gemm: bool | None = None,
        fixed_step_fast: bool | None = None,
    ):
        return _expert_forward(
            ctx,
            tokens,
            weights,
            (w_gate_up, b_gate_up, w_down, b_down),
            residual,
            experts,
            alpha,
            limit,
            n_local,
            n_valid,
            host_offs,
            trim_mem,
            fp8_saved_acts,
            moe_bw,
            tunable_gemm,
            fixed_step_fast,
            grouped=False,
        )

    backward = staticmethod(_expert_backward)


class GptOssAuxLossFunction(torch.autograd.Function):
    """One autograd node for 24-layer GptOss router load-balancing aux loss (plus raw per-layer counts)."""

    @staticmethod
    def forward(ctx, num_experts: int, top_k: int, attention_mask: torch.Tensor | None, *gate_logits: torch.Tensor):
        ext = load_gptoss_cuda_ops()
        contig = [g.contiguous() for g in gate_logits]
        loss, grad_coeff, raw_counts = ext.aux_loss_fwd(contig, attention_mask, num_experts, top_k)
        ctx.save_for_backward(grad_coeff, attention_mask, *contig)
        ctx.mark_non_differentiable(raw_counts)
        return loss, raw_counts

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_counts):
        saved = ctx.saved_tensors
        grad_coeff, attention_mask = saved[0], saved[1]
        gate_logits = list(saved[2:])
        ext = load_gptoss_cuda_ops()
        d_gates = ext.aux_loss_bwd(grad_out, gate_logits, grad_coeff, attention_mask)
        return (None, None, None, *d_gates)


class GptOssAuxLossV2Function(torch.autograd.Function):
    """Register-resident multi-layer GptOss router aux loss with zero-cast mask/grad_out reads and single-buffer
    backward (gated by ``HALO_GPTOSS_FUSED_AUX_LOSS``)."""

    @staticmethod
    def forward(ctx, num_experts: int, top_k: int, attention_mask: torch.Tensor | None, *gate_logits: torch.Tensor):
        ext = load_gptoss_cuda_ops()
        loss, grad_coeff, raw_counts = ext.aux_loss_v2_fwd(list(gate_logits), attention_mask, num_experts, top_k)
        ctx.save_for_backward(grad_coeff, attention_mask, *gate_logits)
        ctx.mark_non_differentiable(raw_counts)
        return loss, raw_counts

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_counts):
        saved = ctx.saved_tensors
        grad_coeff, attention_mask = saved[0], saved[1]
        gate_logits = list(saved[2:])
        ext = load_gptoss_cuda_ops()
        d_gates = ext.aux_loss_v2_bwd(grad_out, gate_logits, grad_coeff, attention_mask)
        return (None, None, None, *d_gates)


def gptoss_expert_params(grouped, params):
    """Select kernel inputs (or gradient flags) from six slots; interleaved experts share gate/up."""
    return params if grouped else (*params[:2], *params[4:])


def _layer_forward(ext, hidden, params, geometry, meta, experts_collector, *, need_bwd=None):
    grouped, top_k, n_local, alpha, limit, trim, fp8, expert_perm, coact_collector = meta[10:]
    batch, seq, width = hidden.shape
    rows = batch * seq
    res2, normed2, rstd2, attn, rng, sdpa = _attention_forward(
        ext, hidden, params[:10], geometry, meta[:10], trim, need_bwd=need_bwd
    )
    tokens = normed2.view(rows, width)
    residual = res2.view(rows, width)
    logits, weights, experts = ext.router_topk_fwd(tokens, params[10], params[11], top_k)
    if experts_collector is not None:
        experts_collector.append(experts.detach())
    if coact_collector is not None:
        coact_collector(experts)
    routed = expert_perm.index_select(0, experts.reshape(-1)).view_as(experts) if expert_perm is not None else experts
    # If top_k equals n_local, each token selects each expert once; no device sync for offsets.
    host_offs = torch.arange(1, n_local + 1, dtype=torch.int32) * rows if grouped and top_k == n_local else None
    out, host_offs, moe = _moe_forward(
        ext,
        tokens,
        routed,
        weights,
        gptoss_expert_params(grouped, params[12:]),
        residual,
        host_offs,
        (grouped, alpha, limit, trim, fp8),
        n_local,
        rows * top_k,
    )
    saved = (*attn, res2, None if trim else normed2, rstd2, weights, experts, *moe)
    return out, logits, saved, host_offs, rng, sdpa


def _layer_backward(
    ext,
    d_out,
    d_logits,
    attn_weights,
    w_router,
    expert_params,
    geometry,
    attn_config,
    moe_config,
    cache,
    needs,
    *,
    head_shape=None,
):
    """Input and gradient order: hidden, ten attention slots, router pair, six expert slots."""
    hidden, saved, host_offs, rng, sdpa = cache
    del cache
    grouped, top_k, alpha, limit, trim, fp8 = moe_config
    batch, seq, width = hidden.shape
    rows = batch * seq
    attn, (res2, normed2, rstd2, weights, experts), moe = saved[:7], saved[7:12], saved[12:]
    del saved
    d_out_2d = d_out.contiguous().view(rows, width)
    needs_attn = any(needs[:11])
    needs_weights = needs_attn or needs[11] or needs[12]
    d_tok, d_weights, *expert_grads = _moe_backward(
        ext,
        d_out_2d,
        rows,
        top_k,
        moe,
        gptoss_expert_params(grouped, expert_params),
        host_offs,
        (grouped, alpha, limit, trim, fp8),
        (needs_attn, needs_weights, *gptoss_expert_params(grouped, needs[13:])),
    )
    del moe
    if not grouped:
        expert_grads[2:2] = [None, None]
    if normed2 is None:
        res2_2d = res2.view(rows, width)
        router_in = ext.rmsnorm_recomp(res2_2d, attn_weights[-1], rstd2) if needs[11] else res2_2d
    else:
        router_in = normed2.view(rows, width)
    d_router, d_wr, d_br = ext.router_topk_bwd(
        d_logits, d_weights, router_in, weights, experts, w_router, needs_attn, needs[11], needs[12]
    )
    del router_in, d_weights
    attn_grads = (None,) * 11
    if needs_attn:
        d_normed2 = (d_tok + d_router).view(batch, seq, width)
        del d_tok, d_router
        attn_grads = _attention_backward(
            ext,
            d_out_2d.view(batch, seq, width),
            d_normed2,
            hidden,
            attn_weights,
            geometry,
            attn_config,
            attn,
            res2,
            rstd2,
            rng,
            sdpa,
            needs[:11],
            head_shape=head_shape,
        )
    return (*attn_grads, d_wr, d_br, *expert_grads)


class GptOssLocalLayerFunction(torch.autograd.Function):
    """One single autograd node for an entire ep_size==1 GptOss decoder layer (Attention + Norms + Router + MoE)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        w1: torch.Tensor,
        wq: torch.Tensor,
        bq: torch.Tensor | None,
        wk: torch.Tensor,
        bk: torch.Tensor | None,
        wv: torch.Tensor,
        bv: torch.Tensor | None,
        wo: torch.Tensor,
        bo: torch.Tensor | None,
        w2: torch.Tensor,
        w_router: torch.Tensor,
        b_router: torch.Tensor | None,
        w_e0: torch.Tensor,
        b_e0: torch.Tensor | None,
        w_e1: torch.Tensor | None,
        b_e1: torch.Tensor | None,
        w_down: torch.Tensor,
        b_down: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
        eps1: float,
        eps2: float,
        n_qh: int,
        n_kh: int,
        hd: int,
        softmax_scale: float,
        window_left: int,
        window_right: int,
        attn_backend: int,
        deterministic: bool,
        use_grouped_mm: bool,
        top_k: int,
        n_local: int,
        alpha: float,
        limit: float,
        trim_mem: bool = False,
        fp8_saved_acts: bool = False,
        expert_perm: torch.Tensor | None = None,
        coact_collector: Any = None,
        moe_bw: bool | None = None,
        tunable_gemm: bool | None = None,
        fixed_step_fast: bool | None = None,
        experts_collector: list[torch.Tensor] | None = None,
    ):
        ext = _forward_ops(ctx, moe_bw, tunable_gemm, fixed_step_fast)
        params = (w1, wq, bq, wk, bk, wv, bv, wo, bo, w2, w_router, b_router, w_e0, b_e0, w_e1, b_e1, w_down, b_down)
        geometry = (cos, sin, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
        meta = (
            eps1,
            eps2,
            n_qh,
            n_kh,
            hd,
            softmax_scale,
            window_left,
            window_right,
            attn_backend,
            deterministic,
            use_grouped_mm,
            top_k,
            n_local,
            alpha,
            limit,
            trim_mem,
            fp8_saved_acts,
            expert_perm,
            coact_collector,
        )
        out, logits, saved, ctx.offs_cpu, rng, ctx.sdpa_state = _layer_forward(
            ext, hidden, params, geometry, meta, experts_collector
        )
        ctx.save_for_backward(
            hidden, w1, wq, wk, wv, wo, w2, w_router, *params[12:], cos, sin, *saved, cu_seqlens_q, cu_seqlens_k, rng
        )
        ctx.meta = (
            max_seqlen_q,
            max_seqlen_k,
            meta[5:10],
            (use_grouped_mm, top_k, alpha, limit, trim_mem, fp8_saved_acts),
        )
        ctx.set_materialize_grads(False)
        return out.view(*hidden.shape), logits

    @staticmethod
    def backward(ctx, d_out: torch.Tensor, d_logits: torch.Tensor | None):
        hidden, w1, wq, wk, wv, wo, w2, w_router, *rest, cu_q, cu_k, rng = ctx.saved_tensors
        expert_params = rest[:6]
        cos, sin = rest[6:8]
        max_q, max_k, attn_config, moe_config = ctx.meta
        sdpa = ctx.sdpa_state
        ctx.sdpa_state = None
        grads = _layer_backward(
            _backward_ops(ctx),
            d_out,
            d_logits,
            (w1, wq, wk, wv, wo, w2),
            w_router,
            expert_params,
            (cos, sin, cu_q, cu_k, max_q, max_k),
            attn_config,
            moe_config,
            (hidden, rest[8:], ctx.offs_cpu, rng, sdpa),
            ctx.needs_input_grad[:19],
        )
        return (*grads, *((None,) * 29))


_LAYER_PARAM_STRIDE = 18


class GptOssBackboneFunction(torch.autograd.Function):
    """One single autograd node for the entire L-layer GptOss backbone + final RMSNorm (non-FSDP ep_size==1)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
        layer_metas: tuple[tuple, ...],
        final_norm_eps: float,
        output_router_logits: bool,
        final_norm_w: torch.Tensor,
        *flat_params: torch.Tensor | None,
    ):
        ext = _forward_ops(ctx)
        geometry = (cos, sin, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
        experts_collector = _backbone_experts_collector
        layer_caches = []
        router_logits = []
        cur = hidden
        backbone_needs_bwd = (
            hidden.requires_grad
            or final_norm_w.requires_grad
            or any(p is not None and p.requires_grad for p in flat_params)
        )
        # Direct calls can omit saved-activation and placement options from the trailing slots.
        defaults = (False, False, None, None)
        layer_metas = tuple((*m, *defaults[len(m) - 15 :]) if len(m) < 19 else m for m in layer_metas)
        for idx, meta in enumerate(layer_metas):
            base = idx * _LAYER_PARAM_STRIDE
            params = flat_params[base : base + _LAYER_PARAM_STRIDE]
            out, logits, saved, host_offs, rng, sdpa = _layer_forward(
                ext, cur, params, geometry, meta, experts_collector, need_bwd=backbone_needs_bwd
            )
            layer_caches.append((cur, saved, host_offs, rng, sdpa))
            if output_router_logits:
                router_logits.append(logits)
            cur = out.view(*hidden.shape)

        final_hidden, final_rstd = ext.rmsnorm_fwd(cur, final_norm_w, final_norm_eps)
        ctx.save_for_backward(cos, sin, cu_seqlens_q, cu_seqlens_k, final_norm_w, *flat_params)
        ctx.layer_caches = layer_caches
        ctx.final_pre_norm = cur
        ctx.final_rstd = final_rstd
        ctx.backbone_meta = (max_seqlen_q, max_seqlen_k, layer_metas, output_router_logits)
        ctx.set_materialize_grads(False)
        return (final_hidden, *router_logits)

    @staticmethod
    def backward(ctx, d_final_hidden: torch.Tensor, *d_router_logits: torch.Tensor | None):
        cos, sin, cu_q, cu_k, final_norm_w, *flat_params = ctx.saved_tensors
        max_q, max_k, layer_metas, output_router_logits = ctx.backbone_meta
        geometry = (cos, sin, cu_q, cu_k, max_q, max_k)
        ext = _backward_ops(ctx)
        needs = ctx.needs_input_grad
        param_grads = [None] * len(flat_params)
        try:
            d_cur, d_final_norm_w = ext.rmsnorm_bwd(
                d_final_hidden, ctx.final_pre_norm, final_norm_w, ctx.final_rstd, True, needs[10]
            )
            ctx.final_pre_norm = None
            ctx.final_rstd = None
            for idx in range(len(layer_metas) - 1, -1, -1):
                base = idx * _LAYER_PARAM_STRIDE
                end = base + _LAYER_PARAM_STRIDE
                params = flat_params[base:end]
                w1, wq, _, wk, _, wv, _, wo, _, w2 = params[:10]
                meta = layer_metas[idx]
                layer_needs = (idx > 0 or needs[0], *needs[11 + base : 11 + end])
                grads = _layer_backward(
                    ext,
                    d_cur,
                    d_router_logits[idx] if output_router_logits else None,
                    (w1, wq, wk, wv, wo, w2),
                    params[10],
                    params[12:],
                    geometry,
                    meta[5:10],
                    (*meta[10:12], *meta[13:17]),
                    ctx.layer_caches.pop(),
                    layer_needs,
                    head_shape=meta[2:5],
                )
                d_cur, param_grads[base:end] = grads[0], grads[1:]
        finally:
            ctx.layer_caches.clear()
            ctx.final_pre_norm = None
            ctx.final_rstd = None
        return (d_cur if needs[0] else None, *((None,) * 9), d_final_norm_w, *param_grads)
