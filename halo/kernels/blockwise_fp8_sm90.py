"""Shared SM90 1x128/128x128 blockwise FP8 E4M3 dense, grouped-MoE, and LM-head GEMMs.

Provides both reusable C++/CUDA source (``SM90_BLOCKWISE_FP8_CUDA_SRC``) for fused C++ blocks
and a standalone Python API (2D linear, 3D grouped MoE, fused BF16-logits/FP8-bwd CE), with
live SM90 startup probes, exact BF16 fallback on non-SM90, and exact quantization emulation."""

from __future__ import annotations

import fcntl
import functools
import hashlib
import importlib
import logging
import os
import tempfile
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import data_path, env_str, nemotron_async_precompile_enabled, parse_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.nemotron_cuda_build import load_blockwise_fp8_cuda_ops_parallel

logger = logging.getLogger(__name__)

BlockwiseFP8Mode = Literal["off", "native", "emulate"]

FP8_DTYPE = torch.float8_e4m3fn
FP8_E4M3_MAX = 448.0
BLOCK_SIZE = 128
# Floor on non-zero block amax so small mean-reduced gradients never underflow to zero.
SCALE_MIN_AMAX = 1e-30

_ext_cache: dict[str, Any] = {}
_warned_invalid_envs: set[str] = set()
_warned_refusals: set[tuple[str, int]] = set()
_liger_ce_cache: list[Any] = []


def parse_blockwise_fp8_mode(env_name: str) -> BlockwiseFP8Mode:
    """Parse a family FP8 env knob via ``halo.env``: ``off`` (default), ``native`` (1/true/native), or ``emulate``."""
    raw = env_str(env_name)
    if raw is None or not raw.strip():
        return "off"
    cleaned = raw.strip().lower()
    if cleaned == "emulate":
        return "emulate"
    if cleaned == "native":
        return "native"
    parsed = parse_flag(cleaned)
    if parsed is True:
        return "native"
    if parsed is False:
        return "off"
    if env_name not in _warned_invalid_envs:
        _warned_invalid_envs.add(env_name)
        logger.warning(
            "Ignoring invalid %s=%r (expected 0/1/true/false/native/emulate); using 'off'.",
            env_name,
            raw,
        )
    return "off"


def _round_up(n: int, multiple: int) -> int:
    return ((n + multiple - 1) // multiple) * multiple


def _ceil_div(n: int, divisor: int) -> int:
    return (n + divisor - 1) // divisor


def _load_liger_ce_and_triton():
    if _liger_ce_cache:
        return _liger_ce_cache[0]
    triton_mod = importlib.import_module("triton")
    liger_flce = importlib.import_module("liger_kernel.ops.fused_linear_cross_entropy")
    pair = (triton_mod, liger_flce)
    _liger_ce_cache.append(pair)
    return pair


# ============================================================================
# Shared C++/CUDA Source (includable by fused C++ blocks AND standalone ext)
# ============================================================================

SM90_BLOCKWISE_FP8_CUDA_SRC = r"""
#include <ATen/ATen.h>
#include <ATen/ops/_scaled_mm_v2.h>
#include <ATen/ops/_grouped_mm.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace halo_sm90_fp8 {

constexpr float kFp8Max = 448.0f;
constexpr float kMinAmax = 1e-30f;
constexpr int64_t kBlock = 128;
constexpr int kMaxGroupedExperts = 64;
constexpr int kNumWorkerStreams = 4;
// PyTorch 2.11 F.ScalingType / F.SwizzleType enum values for aten::_scaled_mm_v2.
constexpr int64_t kScalingBlockWise1x128 = 4;
constexpr int64_t kScalingBlockWise128x128 = 5;
constexpr int64_t kSwizzleNoSwizzle = 0;

inline int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

inline int64_t round_up(int64_t a, int64_t b) {
    return ceil_div(a, b) * b;
}

__device__ __forceinline__ float bf16_to_f32(const __nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_fp8_storage_t f32_to_e4m3(float v) {
    // Clamp finite range before hardware RTNE conversion; preserve NaN if input is NaN.
    v = fminf(fmaxf(v, -kFp8Max), kFp8Max);
    return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float v0, float v1, float v2, float v3) {
    v0 = fminf(fmaxf(v0, -kFp8Max), kFp8Max);
    v1 = fminf(fmaxf(v1, -kFp8Max), kFp8Max);
    v2 = fminf(fmaxf(v2, -kFp8Max), kFp8Max);
    v3 = fminf(fmaxf(v3, -kFp8Max), kFp8Max);
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float e4m3_to_f32(const __nv_fp8_storage_t v) {
    return __half2float(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3));
}

__device__ __forceinline__ float warp_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ void compute_e4m3_scales(float amax, float& decode, float& encode) {
    if (amax == 0.0f) {
        decode = 1.0f;
        encode = 0.0f;
    } else {
        // Explicit IEEE round-to-nearest-even division even when compiled with --use_fast_math.
        float safe = fmaxf(amax, kMinAmax);
        decode = __fdiv_rn(safe, kFp8Max);
        encode = __fdiv_rn(kFp8Max, safe);
    }
}

// ----------------------------------------------------------------------------
// 1. 2D Activation / Grad 1x128 Quantizer: [M, K] -> q [m_pad, K], scale_t [KB, m_pad]
// ----------------------------------------------------------------------------
__global__ void quantize_1x128_2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_storage_t* __restrict__ q,
    float* __restrict__ scale_t,
    int64_t M,
    int64_t m_pad,
    int64_t K,
    int64_t stride_m
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.y) * 4 + wid;
    const int64_t kb = static_cast<int64_t>(blockIdx.x);
    if (row >= m_pad) return;

    const int64_t col0 = kb * 128 + lane * 4;
    const bool aligned_q = ((K & 3) == 0) && ((reinterpret_cast<uintptr_t>(q) & 3) == 0);
    if (row >= M) {
        if (aligned_q && col0 + 4 <= K) {
            *reinterpret_cast<uint32_t*>(q + row * K + col0) = 0u;
        } else {
            for (int i = 0; i < 4; ++i) {
                if (col0 + i < K) q[row * K + col0 + i] = 0;
            }
        }
        if (lane == 0) {
            scale_t[kb * m_pad + row] = 1.0f;
        }
        return;
    }

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    const __nv_bfloat16* x_row = x + row * stride_m;
    const bool aligned_x = ((reinterpret_cast<uintptr_t>(x_row) & 7) == 0);
    if (aligned_x && col0 + 4 <= K) {
        uint64_t packed = *reinterpret_cast<const uint64_t*>(x_row + col0);
        __nv_bfloat162 b01, b23;
        uint32_t lo = static_cast<uint32_t>(packed & 0xffffffffull);
        uint32_t hi = static_cast<uint32_t>(packed >> 32);
        b01 = *reinterpret_cast<__nv_bfloat162*>(&lo);
        b23 = *reinterpret_cast<__nv_bfloat162*>(&hi);
        float2 f01 = __bfloat1622float2(b01);
        float2 f23 = __bfloat1622float2(b23);
        v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
    } else {
        if (col0 + 0 < K) v0 = bf16_to_f32(x_row[col0 + 0]);
        if (col0 + 1 < K) v1 = bf16_to_f32(x_row[col0 + 1]);
        if (col0 + 2 < K) v2 = bf16_to_f32(x_row[col0 + 2]);
        if (col0 + 3 < K) v3 = bf16_to_f32(x_row[col0 + 3]);
    }

    float local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    float amax = warp_max(local_max);
    float decode, encode;
    compute_e4m3_scales(amax, decode, encode);

    if (aligned_q && col0 + 4 <= K) {
        uint32_t q4 = f32x4_to_e4m3x4(
            __fmul_rn(v0, encode), __fmul_rn(v1, encode),
            __fmul_rn(v2, encode), __fmul_rn(v3, encode));
        *reinterpret_cast<uint32_t*>(q + row * K + col0) = q4;
    } else {
        if (col0 + 0 < K) q[row * K + col0 + 0] = f32_to_e4m3(__fmul_rn(v0, encode));
        if (col0 + 1 < K) q[row * K + col0 + 1] = f32_to_e4m3(__fmul_rn(v1, encode));
        if (col0 + 2 < K) q[row * K + col0 + 2] = f32_to_e4m3(__fmul_rn(v2, encode));
        if (col0 + 3 < K) q[row * K + col0 + 3] = f32_to_e4m3(__fmul_rn(v3, encode));
    }
    if (lane == 0) {
        scale_t[kb * m_pad + row] = decode;
    }
}

inline std::pair<at::Tensor, at::Tensor> quantize_1x128_2d(const at::Tensor& x) {
    at::Tensor x2d = x.dim() == 2 ? x : x.reshape({-1, x.size(-1)});
    if (x2d.stride(-1) != 1 || x2d.scalar_type() != at::kBFloat16) {
        x2d = x2d.to(at::kBFloat16).contiguous();
    }
    const int64_t M = x2d.size(0);
    const int64_t K = x2d.size(1);
    const int64_t m_pad = round_up(M, 4);
    const int64_t kb = ceil_div(K, kBlock);
    auto q_opts = x2d.options().dtype(at::kFloat8_e4m3fn);
    auto s_opts = x2d.options().dtype(at::kFloat);
    at::Tensor q = at::empty({m_pad, K}, q_opts);
    at::Tensor scale_t = at::empty({kb, m_pad}, s_opts);
    if (m_pad > 0 && kb > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grid(static_cast<unsigned>(kb), static_cast<unsigned>(m_pad / 4));
        quantize_1x128_2d_bf16_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x2d.data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(q.data_ptr()),
            scale_t.data_ptr<float>(),
            M, m_pad, K, x2d.stride(0));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, scale_t.t()};
}

// ----------------------------------------------------------------------------
// 2. 2D Transposed 1x128 Quantizer (for Wgrad): [T, C] -> q_cm [C, t_pad], scale [C, TB] stride (1, C)
// ----------------------------------------------------------------------------
__global__ void quantize_1x128_t_2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_storage_t* __restrict__ q_cm,
    float* __restrict__ scale_raw,
    int64_t T,
    int64_t t_pad,
    int64_t C,
    int64_t stride_t
) {
    // tile[128][34]: stride 34 halfwords = 17 4-byte banks => gcd(17, 32) == 1 (0 bank conflicts on transpose read).
    __shared__ uint16_t tile[128][34];
    __shared__ float col_max[8][33];

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7
    const int64_t c_base = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t r_base = static_cast<int64_t>(blockIdx.y) * 128;
    const int64_t c_in = c_base + tx;

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r_loc = ty + i * 8;
        const int64_t r_glob = r_base + r_loc;
        uint16_t raw = 0;
        if (c_in < C && r_glob < T) {
            __nv_bfloat16 bv = x[r_glob * stride_t + c_in];
            raw = *reinterpret_cast<const uint16_t*>(&bv);
            amax = fmaxf(amax, fabsf(bf16_to_f32(bv)));
        }
        tile[r_loc][tx] = raw;
    }
    col_max[ty][tx] = amax;
    __syncthreads();

    if (ty == 0) {
        float c_amax = col_max[0][tx];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            c_amax = fmaxf(c_amax, col_max[j][tx]);
        }
        float decode, encode;
        compute_e4m3_scales(c_amax, decode, encode);
        col_max[0][tx] = encode;
        if (c_in < C) {
            scale_raw[static_cast<int64_t>(blockIdx.y) * C + c_in] = decode;
        }
    }
    __syncthreads();

    // Transposed coalesced stores: tx walks r_loc (0..127), ty walks c_loc (0..31).
    #pragma unroll
    for (int jc = 0; jc < 4; ++jc) {
        const int c_loc = ty + jc * 8;
        const int64_t c_glob = c_base + c_loc;
        if (c_glob >= C) continue;
        const float encode = col_max[0][c_loc];
        __nv_fp8_storage_t* dst = q_cm + c_glob * t_pad;
        #pragma unroll
        for (int jr = 0; jr < 4; ++jr) {
            const int r_loc = tx + jr * 32;
            const int64_t r_glob = r_base + r_loc;
            if (r_glob < t_pad) {
                if (r_glob < T) {
                    uint16_t raw = tile[r_loc][c_loc];
                    __nv_bfloat16 bv = *reinterpret_cast<const __nv_bfloat16*>(&raw);
                    dst[r_glob] = f32_to_e4m3(__fmul_rn(bf16_to_f32(bv), encode));
                } else {
                    dst[r_glob] = 0;
                }
            }
        }
    }
}

inline std::pair<at::Tensor, at::Tensor> quantize_1x128_t_2d(const at::Tensor& x) {
    at::Tensor x2d = x.dim() == 2 ? x : x.reshape({-1, x.size(-1)});
    if (x2d.stride(-1) != 1 || x2d.scalar_type() != at::kBFloat16) {
        x2d = x2d.to(at::kBFloat16).contiguous();
    }
    const int64_t T = x2d.size(0);
    const int64_t C = x2d.size(1);
    const int64_t t_pad = round_up(T, 16);
    const int64_t tb = ceil_div(t_pad, kBlock);
    auto q_opts = x2d.options().dtype(at::kFloat8_e4m3fn);
    auto s_opts = x2d.options().dtype(at::kFloat);
    at::Tensor q_cm = at::empty({C, t_pad}, q_opts);
    at::Tensor scale_raw = at::empty({tb, C}, s_opts);
    if (C > 0 && tb > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grid(static_cast<unsigned>(ceil_div(C, 32)), static_cast<unsigned>(tb));
        dim3 block(32, 8);
        quantize_1x128_t_2d_bf16_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x2d.data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(q_cm.data_ptr()),
            scale_raw.data_ptr<float>(),
            T, t_pad, C, x2d.stride(0));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q_cm, scale_raw.t()};
}

// ----------------------------------------------------------------------------
// 3. 2D/3D Weight 128x128 Quantizer: [E, R, C] -> q ([E, R, C] or [E, C, R]) + scales
// ----------------------------------------------------------------------------
template <bool TRANSPOSE_OUT>
__global__ void quantize_128x128_3d_bf16_kernel(
    const __nv_bfloat16* __restrict__ w,
    __nv_fp8_storage_t* __restrict__ q,
    float* __restrict__ scale_raw,
    int64_t R,
    int64_t C,
    int64_t s_e,
    int64_t s_r,
    int64_t s_c,
    int64_t rb,
    int64_t cb,
    int64_t rb4,
    int64_t cb4
) {
    // 128 x 130 uint16 = 33,280 bytes; row stride 130 halfwords = 65 4-byte banks => gcd(65,32)=1.
    __shared__ uint16_t smem[128][130];
    __shared__ float warp_maxes[8];
    __shared__ float s_encode;

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7
    const int64_t cb_i = static_cast<int64_t>(blockIdx.x);
    const int64_t rb_i = static_cast<int64_t>(blockIdx.y);
    const int64_t e = static_cast<int64_t>(blockIdx.z);
    const int64_t r0 = rb_i * 128;
    const int64_t c0 = cb_i * 128;
    const __nv_bfloat16* w_e = w + e * s_e;

    float amax = 0.0f;
    #pragma unroll
    for (int jr = 0; jr < 16; ++jr) {
        const int r_loc = ty + jr * 8;
        const int64_t r_glob = r0 + r_loc;
        const bool r_ok = r_glob < R;
        #pragma unroll
        for (int jc = 0; jc < 4; ++jc) {
            const int c_loc = tx + jc * 32;
            const int64_t c_glob = c0 + c_loc;
            uint16_t raw = 0;
            if (r_ok && c_glob < C) {
                __nv_bfloat16 bv = w_e[r_glob * s_r + c_glob * s_c];
                raw = *reinterpret_cast<const uint16_t*>(&bv);
                amax = fmaxf(amax, fabsf(bf16_to_f32(bv)));
            }
            smem[r_loc][c_loc] = raw;
        }
    }

    float wm = warp_max(amax);
    if (tx == 0) warp_maxes[ty] = wm;
    __syncthreads();

    if (ty == 0 && tx == 0) {
        float bm = warp_maxes[0];
        #pragma unroll
        for (int w_i = 1; w_i < 8; ++w_i) bm = fmaxf(bm, warp_maxes[w_i]);
        float decode, encode;
        compute_e4m3_scales(bm, decode, encode);
        s_encode = encode;
        if constexpr (!TRANSPOSE_OUT) {
            // scale_raw: [E, rb, cb4]
            scale_raw[(e * rb + rb_i) * cb4 + cb_i] = decode;
        } else {
            // scale_raw: [E, cb, rb4]
            scale_raw[(e * cb + cb_i) * rb4 + rb_i] = decode;
        }
    }
    __syncthreads();

    const float encode = s_encode;
    if constexpr (!TRANSPOSE_OUT) {
        __nv_fp8_storage_t* q_e = q + e * (R * C);
        #pragma unroll
        for (int jr = 0; jr < 16; ++jr) {
            const int r_loc = ty + jr * 8;
            const int64_t r_glob = r0 + r_loc;
            if (r_glob >= R) continue;
            #pragma unroll
            for (int jc = 0; jc < 4; ++jc) {
                const int c_loc = tx + jc * 32;
                const int64_t c_glob = c0 + c_loc;
                if (c_glob < C) {
                    uint16_t raw = smem[r_loc][c_loc];
                    __nv_bfloat16 bv = *reinterpret_cast<const __nv_bfloat16*>(&raw);
                    q_e[r_glob * C + c_glob] = f32_to_e4m3(__fmul_rn(bf16_to_f32(bv), encode));
                }
            }
        }
    } else {
        // Transposed coalesced write: q_e is [C, R], tx walks r_loc (0..127), ty walks c_loc (0..127).
        __nv_fp8_storage_t* q_e = q + e * (C * R);
        #pragma unroll
        for (int jc = 0; jc < 16; ++jc) {
            const int c_loc = ty + jc * 8;
            const int64_t c_glob = c0 + c_loc;
            if (c_glob >= C) continue;
            #pragma unroll
            for (int jr = 0; jr < 4; ++jr) {
                const int r_loc = tx + jr * 32;
                const int64_t r_glob = r0 + r_loc;
                if (r_glob < R) {
                    uint16_t raw = smem[r_loc][c_loc];
                    __nv_bfloat16 bv = *reinterpret_cast<const __nv_bfloat16*>(&raw);
                    q_e[c_glob * R + r_glob] = f32_to_e4m3(__fmul_rn(bf16_to_f32(bv), encode));
                }
            }
        }
    }
}

// Quantize 2D weight W [N, K]:
//   transpose_out=false (fwd):   q [N, K] (use q.t()=[K,N] col-major), scale [kb4, nb] stride (1, kb4)
//   transpose_out=true  (dgrad): q [K, N] (use q.t()=[N,K] col-major), scale [nb4, kb] stride (1, nb4)
inline std::pair<at::Tensor, at::Tensor> quantize_128x128_2d(const at::Tensor& w, bool transpose_out) {
    at::Tensor w2d = (w.scalar_type() == at::kBFloat16) ? w : w.to(at::kBFloat16);
    const int64_t N = w2d.size(0);
    const int64_t K = w2d.size(1);
    const int64_t nb = ceil_div(N, kBlock);
    const int64_t kb = ceil_div(K, kBlock);
    const int64_t nb4 = round_up(nb, 4);
    const int64_t kb4 = round_up(kb, 4);
    auto q_opts = w2d.options().dtype(at::kFloat8_e4m3fn);
    auto s_opts = w2d.options().dtype(at::kFloat);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(static_cast<unsigned>(kb), static_cast<unsigned>(nb), 1u);
    dim3 block(32, 8);

    if (!transpose_out) {
        at::Tensor q = at::empty({N, K}, q_opts);
        at::Tensor s_raw = at::zeros({nb, kb4}, s_opts);
        if (N > 0 && K > 0) {
            quantize_128x128_3d_bf16_kernel<false><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(w2d.data_ptr()),
                reinterpret_cast<__nv_fp8_storage_t*>(q.data_ptr()),
                s_raw.data_ptr<float>(),
                N, K, 0, w2d.stride(0), w2d.stride(1), nb, kb, nb4, kb4);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return {q, s_raw.t()};
    } else {
        at::Tensor q = at::empty({K, N}, q_opts);
        at::Tensor s_raw = at::zeros({kb, nb4}, s_opts);
        if (N > 0 && K > 0) {
            quantize_128x128_3d_bf16_kernel<true><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(w2d.data_ptr()),
                reinterpret_cast<__nv_fp8_storage_t*>(q.data_ptr()),
                s_raw.data_ptr<float>(),
                N, K, 0, w2d.stride(0), w2d.stride(1), nb, kb, nb4, kb4);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return {q, s_raw.t()};
    }
}

// Quantize 3D expert weight W_ekn [E, K, N] (any strides):
//   for_dgrad=false (fwd A[M,K] @ W[e][K,N]):
//     q_out [E, N, K] contiguous (use q_out[e].t()=[K,N] col-major), s_raw [E, nb, kb4] (use s_raw[e].t()=[kb4, nb])
//   for_dgrad=true  (dgrad dY[M,N] @ W[e]^T[N,K]):
//     q_out [E, K, N] contiguous (use q_out[e].t()=[N,K] col-major), s_raw [E, kb, nb4] (use s_raw[e].t()=[nb4, kb])
inline std::pair<at::Tensor, at::Tensor> quantize_128x128_3d(const at::Tensor& w_ekn, bool for_dgrad) {
    at::Tensor w3 = (w_ekn.scalar_type() == at::kBFloat16) ? w_ekn : w_ekn.to(at::kBFloat16);
    const int64_t E = w3.size(0);
    const int64_t K = w3.size(1);
    const int64_t N = w3.size(2);
    const int64_t kb = ceil_div(K, kBlock);
    const int64_t nb = ceil_div(N, kBlock);
    const int64_t kb4 = round_up(kb, 4);
    const int64_t nb4 = round_up(nb, 4);
    auto q_opts = w3.options().dtype(at::kFloat8_e4m3fn);
    auto s_opts = w3.options().dtype(at::kFloat);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool k_inner = (w3.stride(1) == 1 && w3.stride(2) != 1);

    if (!for_dgrad) {
        at::Tensor q_enk = at::empty({E, N, K}, q_opts);
        at::Tensor s_fwd = at::zeros({E, nb, kb4}, s_opts);
        if (E > 0 && K > 0 && N > 0) {
            if (k_inner) {
                // Input storage is [E, N, K]: read R=N, C=K coalesced, no transpose needed.
                dim3 grid(static_cast<unsigned>(kb), static_cast<unsigned>(nb), static_cast<unsigned>(E));
                quantize_128x128_3d_bf16_kernel<false><<<grid, dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(w3.data_ptr()),
                    reinterpret_cast<__nv_fp8_storage_t*>(q_enk.data_ptr()),
                    s_fwd.data_ptr<float>(),
                    N, K, w3.stride(0), w3.stride(2), w3.stride(1), nb, kb, nb4, kb4);
            } else {
                // Input storage is [E, K, N]: read R=K, C=N coalesced, transpose in smem -> [E, N, K].
                dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(kb), static_cast<unsigned>(E));
                quantize_128x128_3d_bf16_kernel<true><<<grid, dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(w3.data_ptr()),
                    reinterpret_cast<__nv_fp8_storage_t*>(q_enk.data_ptr()),
                    s_fwd.data_ptr<float>(),
                    K, N, w3.stride(0), w3.stride(1), w3.stride(2), kb, nb, kb4, nb4);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return {q_enk, s_fwd};
    } else {
        at::Tensor q_ekn = at::empty({E, K, N}, q_opts);
        at::Tensor s_bwd = at::zeros({E, kb, nb4}, s_opts);
        if (E > 0 && K > 0 && N > 0) {
            if (k_inner) {
                // Input storage is [E, N, K]: read R=N, C=K coalesced, transpose in smem -> [E, K, N].
                dim3 grid(static_cast<unsigned>(kb), static_cast<unsigned>(nb), static_cast<unsigned>(E));
                quantize_128x128_3d_bf16_kernel<true><<<grid, dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(w3.data_ptr()),
                    reinterpret_cast<__nv_fp8_storage_t*>(q_ekn.data_ptr()),
                    s_bwd.data_ptr<float>(),
                    N, K, w3.stride(0), w3.stride(2), w3.stride(1), nb, kb, nb4, kb4);
            } else {
                // Input storage is [E, K, N]: read R=K, C=N coalesced, no transpose needed.
                dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(kb), static_cast<unsigned>(E));
                quantize_128x128_3d_bf16_kernel<false><<<grid, dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(w3.data_ptr()),
                    reinterpret_cast<__nv_fp8_storage_t*>(q_ekn.data_ptr()),
                    s_bwd.data_ptr<float>(),
                    K, N, w3.stride(0), w3.stride(1), w3.stride(2), kb, nb, kb4, nb4);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return {q_ekn, s_bwd};
    }
}

// ----------------------------------------------------------------------------
// 4. Exact Dequantization Kernels (for mode=2 emulation on SM89/any GPU)
// ----------------------------------------------------------------------------
__global__ void dequant_1x128_f32_kernel(
    const __nv_fp8_storage_t* __restrict__ q,
    const float* __restrict__ scale_t,  // [KB, m_pad] contiguous
    float* __restrict__ out,            // [M, K] contiguous
    int64_t M,
    int64_t m_pad,
    int64_t K
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = M * K;
    if (idx >= total) return;
    const int64_t row = idx / K;
    const int64_t col = idx % K;
    const int64_t kb = col >> 7;
    out[idx] = e4m3_to_f32(q[row * K + col]) * scale_t[kb * m_pad + row];
}

__global__ void dequant_128x128_f32_kernel(
    const __nv_fp8_storage_t* __restrict__ q,   // [R, C] contiguous
    const float* __restrict__ scale_raw,        // [rb, cb4] contiguous
    float* __restrict__ out,                    // [R, C] contiguous
    int64_t R,
    int64_t C,
    int64_t cb4
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = R * C;
    if (idx >= total) return;
    const int64_t r = idx / C;
    const int64_t c = idx % C;
    out[idx] = e4m3_to_f32(q[idx]) * scale_raw[(r >> 7) * cb4 + (c >> 7)];
}

inline at::Tensor dequant_1x128_to_f32(const at::Tensor& q, const at::Tensor& scale, int64_t rows) {
    const int64_t m_pad = q.size(0);
    const int64_t K = q.size(1);
    at::Tensor out = at::empty({rows, K}, q.options().dtype(at::kFloat));
    const int64_t total = rows * K;
    if (total > 0) {
        // scale is [m_pad, kb] with stride (1, m_pad) => scale.t() is [kb, m_pad] contiguous.
        at::Tensor scale_t = scale.t().contiguous();
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dequant_1x128_f32_kernel<<<static_cast<unsigned>(ceil_div(total, 256)), 256, 0, stream>>>(
            reinterpret_cast<const __nv_fp8_storage_t*>(q.data_ptr()),
            scale_t.data_ptr<float>(),
            out.data_ptr<float>(),
            rows, m_pad, K);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

inline at::Tensor dequant_128x128_to_f32(const at::Tensor& q, const at::Tensor& scale_b) {
    // q is [R, C] contiguous; scale_b is [cb4, rb] stride (1, cb4) => scale_b.t() is [rb, cb4] contiguous.
    const int64_t R = q.size(0);
    const int64_t C = q.size(1);
    at::Tensor out = at::empty({R, C}, q.options().dtype(at::kFloat));
    const int64_t total = R * C;
    if (total > 0) {
        at::Tensor s_raw = scale_b.t().contiguous();
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dequant_128x128_f32_kernel<<<static_cast<unsigned>(ceil_div(total, 256)), 256, 0, stream>>>(
            reinterpret_cast<const __nv_fp8_storage_t*>(q.data_ptr()),
            s_raw.data_ptr<float>(),
            out.data_ptr<float>(),
            R, C, s_raw.size(1));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

// ----------------------------------------------------------------------------
// 5. Core SM90 Scaled MM Dispatch (native aten::_scaled_mm_v2 vs exact emulation)
// ----------------------------------------------------------------------------
struct Sm90RuntimeCaps {
    bool b128_slice_kb = true;        // true: scale_b [kb, nb] stride (1, kb4); false: [kb4, nb] stride (1, kb4)
    int wgrad_mode = 1;               // 1: 1x128 x 1x128 b_s.t() [kb, N]; 2: b_s [N, kb]; 0: dequant/BF16 fallback
    bool wgrad_needs_k128 = false;    // true: zero-pad ragged K_pad to multiple of 128 for 1x128 x 1x128
    bool wgrad_supports_fp32 = true;  // true: _scaled_mm_v2 accepts out_dtype=fp32 on 1x128 x 1x128
    bool supports_v2_out = true;      // true: _scaled_mm_v2_out works in-place
};

inline at::Tensor call_scaled_mm_v2_raw(
    const at::Tensor& a_q,
    const at::Tensor& mat_b,
    const at::Tensor& a_s,
    int64_t recipe_a,
    const at::Tensor& b_s,
    int64_t recipe_b,
    at::ScalarType out_dtype,
    at::Tensor* out_opt
) {
    const at::Tensor sa_arr[1] = {a_s};
    const at::Tensor sb_arr[1] = {b_s};
    const int64_t ra_arr[1] = {recipe_a};
    const int64_t rb_arr[1] = {recipe_b};
    const int64_t sw_arr[1] = {kSwizzleNoSwizzle};
    if (out_opt != nullptr) {
        at::_scaled_mm_v2_out(
            *out_opt,
            a_q,
            mat_b,
            at::TensorList(sa_arr, 1),
            at::IntArrayRef(ra_arr, 1),
            at::IntArrayRef(sw_arr, 1),
            at::TensorList(sb_arr, 1),
            at::IntArrayRef(rb_arr, 1),
            at::IntArrayRef(sw_arr, 1),
            std::nullopt,
            out_dtype,
            /*contraction_dim=*/{},
            /*use_fast_accum=*/false);
        return *out_opt;
    }
    return at::_scaled_mm_v2(
        a_q,
        mat_b,
        at::TensorList(sa_arr, 1),
        at::IntArrayRef(ra_arr, 1),
        at::IntArrayRef(sw_arr, 1),
        at::TensorList(sb_arr, 1),
        at::IntArrayRef(rb_arr, 1),
        at::IntArrayRef(sw_arr, 1),
        std::nullopt,
        out_dtype,
        /*contraction_dim=*/{},
        /*use_fast_accum=*/false);
}

inline bool probe_close_f32(const at::Tensor& got, const at::Tensor& ref) {
    at::Tensor gf = got.to(at::kFloat);
    if (!at::isfinite(gf).all().item<bool>()) return false;
    double max_ref = std::max(ref.abs().max().item<double>(), 1e-6);
    return at::allclose(gf, ref, 1.5e-2, 1.5e-2 * max_ref);
}

inline const Sm90RuntimeCaps& get_sm90_runtime_caps(c10::DeviceIndex dev) {
    static std::mutex mu;
    static std::unordered_map<int, Sm90RuntimeCaps> caps_map;
    std::lock_guard<std::mutex> lock(mu);
    auto it = caps_map.find(static_cast<int>(dev));
    if (it != caps_map.end()) return it->second;

    at::NoGradGuard nograd;
    c10::cuda::CUDAGuard guard(dev);
    auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);

    // Deterministic RNG-free probe tensors so probing never perturbs training RNG state.
    at::Tensor x67 = at::arange(67 * 192, f32_opts).sin().to(at::kBFloat16).view({67, 192});
    at::Tensor w256 = (at::arange(256 * 192, f32_opts).cos() * 0.05f).to(at::kBFloat16).view({256, 192});
    at::Tensor dy67 = at::arange(67 * 256, f32_opts).sin().to(at::kBFloat16).view({67, 256});
    at::Tensor x256 = at::arange(256 * 256, f32_opts).sin().to(at::kBFloat16).view({256, 256});
    at::Tensor dy256 = at::arange(256 * 256, f32_opts).cos().to(at::kBFloat16).view({256, 256});

    auto [xq, xs] = quantize_1x128_2d(x67);
    auto [wq, ws] = quantize_128x128_2d(w256, /*transpose_out=*/false);
    at::Tensor ref_fwd = at::mm(dequant_1x128_to_f32(xq, xs, 67), dequant_128x128_to_f32(wq, ws).t());
    at::Tensor w_col = wq.t();
    const int64_t kb192 = ceil_div(192, kBlock);  // 2 (vs kb4 = 4)

    Sm90RuntimeCaps caps{};
    bool fwd_ok = false;
    std::string last_err;
    for (bool slice_kb : {true, false}) {
        try {
            at::Tensor bs_cand = slice_kb ? ws.narrow(0, 0, kb192) : ws;
            at::Tensor out = call_scaled_mm_v2_raw(
                xq, w_col, xs, kScalingBlockWise1x128, bs_cand, kScalingBlockWise128x128, at::kBFloat16, nullptr);
            if (probe_close_f32(out.narrow(0, 0, 67), ref_fwd)) {
                caps.b128_slice_kb = slice_kb;
                fwd_ok = true;
                break;
            }
            last_err = "1x128x128x128 output diverged from decoded fp32 ref";
        } catch (const std::exception& exc) {
            last_err = exc.what();
        }
    }
    if (!fwd_ok) {
        throw std::runtime_error(std::string("SM90 _scaled_mm_v2 1x128x128x128 probe failed: ") + last_err);
    }

    at::Tensor bs_good = caps.b128_slice_kb ? ws.narrow(0, 0, kb192) : ws;
    caps.supports_v2_out = false;
    try {
        at::Tensor out_buf = at::empty({xq.size(0), 256}, x67.options());
        call_scaled_mm_v2_raw(
            xq, w_col, xs, kScalingBlockWise1x128, bs_good, kScalingBlockWise128x128, at::kBFloat16, &out_buf);
        if (probe_close_f32(out_buf.narrow(0, 0, 67), ref_fwd)) {
            caps.supports_v2_out = true;
        }
    } catch (const std::exception&) {
        caps.supports_v2_out = false;
    }

    // Probe 1x128 x 1x128 wgrad with tb=2 > 1 (T=256) and both b_s orientations ([kb, N] preferred).
    auto [dyq256, dys256] = quantize_1x128_t_2d(dy256);
    auto [xq256, xs256] = quantize_1x128_t_2d(x256);
    at::Tensor ref_w256 = at::mm(dequant_1x128_to_f32(dyq256, dys256, 256), dequant_1x128_to_f32(xq256, xs256, 256).t());
    caps.wgrad_mode = 0;
    for (int cand : {1, 2}) {
        try {
            at::Tensor bs_w = (cand == 1) ? xs256.t() : xs256;
            at::Tensor out = call_scaled_mm_v2_raw(
                dyq256, xq256.t(), dys256, kScalingBlockWise1x128, bs_w, kScalingBlockWise1x128, at::kBFloat16, nullptr);
            if (probe_close_f32(out, ref_w256)) {
                caps.wgrad_mode = cand;
                break;
            }
        } catch (const std::exception&) {
            continue;
        }
    }

    caps.wgrad_needs_k128 = false;
    caps.wgrad_supports_fp32 = false;
    if (caps.wgrad_mode != 0) {
        auto [dyq67, dys67] = quantize_1x128_t_2d(dy67);
        auto [xq67, xs67] = quantize_1x128_t_2d(x67);
        at::Tensor ref_w67 = at::mm(dequant_1x128_to_f32(dyq67, dys67, 256), dequant_1x128_to_f32(xq67, xs67, 192).t());
        at::Tensor bs67 = (caps.wgrad_mode == 1) ? xs67.t() : xs67;
        bool k80_ok = false;
        try {
            at::Tensor out = call_scaled_mm_v2_raw(
                dyq67, xq67.t(), dys67, kScalingBlockWise1x128, bs67, kScalingBlockWise1x128, at::kBFloat16, nullptr);
            k80_ok = probe_close_f32(out, ref_w67);
        } catch (const std::exception&) {
            k80_ok = false;
        }
        if (!k80_ok) {
            at::Tensor a_pad = at::zeros({256, 128}, dyq67.options());
            a_pad.narrow(1, 0, dyq67.size(1)).copy_(dyq67);
            at::Tensor b_pad = at::zeros({192, 128}, xq67.options());
            b_pad.narrow(1, 0, xq67.size(1)).copy_(xq67);
            try {
                at::Tensor out = call_scaled_mm_v2_raw(
                    a_pad, b_pad.t(), dys67, kScalingBlockWise1x128, bs67, kScalingBlockWise1x128, at::kBFloat16, nullptr);
                if (probe_close_f32(out, ref_w67)) {
                    caps.wgrad_needs_k128 = true;
                } else {
                    caps.wgrad_mode = 0;
                }
            } catch (const std::exception&) {
                caps.wgrad_mode = 0;
            }
        }
        if (caps.wgrad_mode != 0) {
            try {
                at::Tensor bs_w = (caps.wgrad_mode == 1) ? xs256.t() : xs256;
                at::Tensor out_f32 = call_scaled_mm_v2_raw(
                    dyq256, xq256.t(), dys256, kScalingBlockWise1x128, bs_w, kScalingBlockWise1x128, at::kFloat, nullptr);
                caps.wgrad_supports_fp32 = probe_close_f32(out_f32, ref_w256);
            } catch (const std::exception&) {
                caps.wgrad_supports_fp32 = false;
            }
        }
    }

    auto [inserted, _] = caps_map.emplace(static_cast<int>(dev), caps);
    return inserted->second;
}

inline at::Tensor scaled_mm_1x128_128x128(
    const at::Tensor& a_q,       // [m_pad, K] row-major fp8
    const at::Tensor& a_s,       // [m_pad, kb] stride (1, m_pad) fp32
    const at::Tensor& b_q_rm,    // [N, K] row-major fp8 (mat2 = b_q_rm.t() is [K, N] col-major)
    const at::Tensor& b_s,       // [kb4, nb] stride (1, kb4) fp32
    int64_t m_rows,
    at::ScalarType out_dtype,
    int64_t fp8_mode,
    at::Tensor* out_opt = nullptr
) {
    const int64_t N = b_q_rm.size(0);
    const int64_t K = a_q.size(1);
    const int64_t m_pad = a_q.size(0);
    if (m_rows == 0 || N == 0 || K == 0) {
        if (out_opt != nullptr) {
            out_opt->zero_();
            return *out_opt;
        }
        return at::zeros({m_rows, N}, a_q.options().dtype(out_dtype));
    }

    if (fp8_mode == 1) {
        const auto& caps = get_sm90_runtime_caps(a_q.device().index());
        const int64_t kb = ceil_div(K, kBlock);
        at::Tensor b_s_use = (caps.b128_slice_kb && b_s.size(0) > kb) ? b_s.narrow(0, 0, kb) : b_s;
        at::Tensor mat_b = b_q_rm.t();
        if (out_opt != nullptr && m_pad == m_rows && caps.supports_v2_out) {
            return call_scaled_mm_v2_raw(
                a_q, mat_b, a_s, kScalingBlockWise1x128, b_s_use, kScalingBlockWise128x128, out_dtype, out_opt);
        }
        at::Tensor res = call_scaled_mm_v2_raw(
            a_q, mat_b, a_s, kScalingBlockWise1x128, b_s_use, kScalingBlockWise128x128, out_dtype, nullptr);
        at::Tensor sliced = (m_pad == m_rows) ? res : res.narrow(0, 0, m_rows);
        if (out_opt != nullptr) {
            out_opt->copy_(sliced);
            return *out_opt;
        }
        return sliced;
    }

    // Mode 2: exact dequantized FP32-accumulated reference matching SM90 cuBLASLt CUBLAS_COMPUTE_32F.
    at::Tensor a_f32 = dequant_1x128_to_f32(a_q, a_s, m_rows);
    at::Tensor b_f32 = dequant_128x128_to_f32(b_q_rm, b_s);
    at::Tensor out_f32 = at::mm(a_f32, b_f32.t());
    at::Tensor res = (out_dtype == at::kFloat) ? out_f32 : out_f32.to(out_dtype);
    if (out_opt != nullptr) {
        out_opt->copy_(res);
        return *out_opt;
    }
    return res;
}

inline at::Tensor scaled_mm_1x128_1x128(
    const at::Tensor& a_q,       // [M, K_pad] row-major fp8
    const at::Tensor& a_s,       // [M, kb] stride (1, M) fp32
    const at::Tensor& b_q_rm,    // [N, K_pad] row-major fp8 (mat2 = b_q_rm.t() is [K_pad, N] col-major)
    const at::Tensor& b_s,       // [N, kb] stride (1, N) fp32 (transposed to [kb, N] stride (N, 1) for v2)
    at::ScalarType out_dtype,
    int64_t fp8_mode,
    at::Tensor* out_opt = nullptr
) {
    const int64_t M = a_q.size(0);
    const int64_t K = a_q.size(1);
    const int64_t N = b_q_rm.size(0);
    if (M == 0 || N == 0 || K == 0) {
        if (out_opt != nullptr) {
            out_opt->zero_();
            return *out_opt;
        }
        return at::zeros({M, N}, a_q.options().dtype(out_dtype));
    }

    if (fp8_mode == 1) {
        const auto& caps = get_sm90_runtime_caps(a_q.device().index());
        if (caps.wgrad_mode != 0) {
            at::Tensor a_use = a_q;
            at::Tensor b_use_rm = b_q_rm;
            if (caps.wgrad_needs_k128 && (K % kBlock) != 0) {
                const int64_t k_pad128 = round_up(K, kBlock);
                a_use = at::zeros({M, k_pad128}, a_q.options());
                a_use.narrow(1, 0, K).copy_(a_q);
                b_use_rm = at::zeros({N, k_pad128}, b_q_rm.options());
                b_use_rm.narrow(1, 0, K).copy_(b_q_rm);
            }
            at::Tensor mat_b = b_use_rm.t();
            at::Tensor b_s_use = (caps.wgrad_mode == 1) ? b_s.t() : b_s;
            at::ScalarType call_dtype = (out_dtype == at::kFloat && !caps.wgrad_supports_fp32) ? at::kBFloat16 : out_dtype;
            if (out_opt != nullptr && call_dtype == out_dtype && caps.supports_v2_out) {
                return call_scaled_mm_v2_raw(
                    a_use, mat_b, a_s, kScalingBlockWise1x128, b_s_use, kScalingBlockWise1x128, call_dtype, out_opt);
            }
            at::Tensor res = call_scaled_mm_v2_raw(
                a_use, mat_b, a_s, kScalingBlockWise1x128, b_s_use, kScalingBlockWise1x128, call_dtype, nullptr);
            if (call_dtype != out_dtype) {
                res = res.to(out_dtype);
            }
            if (out_opt != nullptr) {
                out_opt->copy_(res);
                return *out_opt;
            }
            return res;
        }
        // Fallback when 1x128x1x128 is unavailable: use BF16 Tensor Cores (never slow FP32 mm).
        at::Tensor a_bf = dequant_1x128_to_f32(a_q, a_s, M).to(at::kBFloat16);
        at::Tensor b_bf = dequant_1x128_to_f32(b_q_rm, b_s, N).to(at::kBFloat16);
        at::Tensor out_bf = at::mm(a_bf, b_bf.t());
        at::Tensor res = (out_dtype == at::kBFloat16) ? out_bf : out_bf.to(out_dtype);
        if (out_opt != nullptr) {
            out_opt->copy_(res);
            return *out_opt;
        }
        return res;
    }

    // Mode 2: exact dequantized FP32-accumulated wgrad reference.
    at::Tensor a_f32 = dequant_1x128_to_f32(a_q, a_s, M);
    at::Tensor b_f32 = dequant_1x128_to_f32(b_q_rm, b_s, N);
    at::Tensor out_f32 = at::mm(a_f32, b_f32.t());
    at::Tensor res = (out_dtype == at::kFloat) ? out_f32 : out_f32.to(out_dtype);
    if (out_opt != nullptr) {
        out_opt->copy_(res);
        return *out_opt;
    }
    return res;
}

// ----------------------------------------------------------------------------
// 6. High-Level 2D FP8 GEMMs (safe BF16 fallback on mode==0 or unaligned dims)
// ----------------------------------------------------------------------------
inline bool valid_2d_fp8_dims(int64_t K, int64_t N) {
    return (K > 0 && N > 0 && (K % 16 == 0) && (N % 16 == 0));
}

// Forward: x [M, K] @ w [N, K]^T -> [M, N]
inline at::Tensor fp8_mm_fwd_prequant_x(
    const at::Tensor& x_q,
    const at::Tensor& x_s,
    int64_t m_rows,
    const at::Tensor& w,
    at::ScalarType out_dtype,
    int64_t fp8_mode
) {
    auto [w_q, w_s] = quantize_128x128_2d(w, /*transpose_out=*/false);
    return scaled_mm_1x128_128x128(x_q, x_s, w_q, w_s, m_rows, out_dtype, fp8_mode);
}

inline at::Tensor fp8_mm_fwd(const at::Tensor& x, const at::Tensor& w, int64_t fp8_mode) {
    if (fp8_mode == 0 || !valid_2d_fp8_dims(w.size(1), w.size(0))) {
        return at::mm(x, w.t());
    }
    auto [x_q, x_s] = quantize_1x128_2d(x);
    return fp8_mm_fwd_prequant_x(x_q, x_s, x.size(0), w, x.scalar_type(), fp8_mode);
}

// Dgrad: dy [M, N] @ w [N, K] -> [M, K]
inline at::Tensor fp8_mm_dgrad(const at::Tensor& dy, const at::Tensor& w, int64_t fp8_mode) {
    if (fp8_mode == 0 || !valid_2d_fp8_dims(w.size(0), w.size(1))) {
        return at::mm(dy, w);
    }
    auto [dy_q, dy_s] = quantize_1x128_2d(dy);
    auto [w_q, w_s] = quantize_128x128_2d(w, /*transpose_out=*/true);
    return scaled_mm_1x128_128x128(dy_q, dy_s, w_q, w_s, dy.size(0), dy.scalar_type(), fp8_mode);
}

// Dgrad with pre-quantized weight (q_kn [K, N], s_bwd [nb4, kb]) — used by chunked LM-head backward.
inline at::Tensor fp8_mm_dgrad_prequant_w(
    const at::Tensor& dy,
    const at::Tensor& w_q_kn,
    const at::Tensor& w_s_bwd,
    int64_t fp8_mode
) {
    auto [dy_q, dy_s] = quantize_1x128_2d(dy);
    return scaled_mm_1x128_128x128(dy_q, dy_s, w_q_kn, w_s_bwd, dy.size(0), dy.scalar_type(), fp8_mode);
}

// Wgrad: dy [T, N]^T @ x [T, K] -> [N, K]
inline at::Tensor fp8_mm_wgrad_prequant_x(
    const at::Tensor& dy,
    const at::Tensor& x_qt,
    const at::Tensor& x_st,
    at::ScalarType out_dtype,
    int64_t fp8_mode
) {
    auto [dy_qt, dy_st] = quantize_1x128_t_2d(dy);
    return scaled_mm_1x128_1x128(dy_qt, dy_st, x_qt, x_st, out_dtype, fp8_mode);
}

inline at::Tensor fp8_mm_wgrad(
    const at::Tensor& dy,
    const at::Tensor& x,
    int64_t fp8_mode,
    std::optional<at::ScalarType> out_dtype_opt = std::nullopt
) {
    at::ScalarType out_dtype = out_dtype_opt.value_or(dy.scalar_type());
    const bool wgrad_bf16_only =
        (fp8_mode == 1 && get_sm90_runtime_caps(dy.device().index()).wgrad_mode == 0);
    if (fp8_mode == 0 || wgrad_bf16_only || !valid_2d_fp8_dims(dy.size(1), x.size(1))) {
        at::Tensor res = at::mm(dy.t(), x);
        return (res.scalar_type() == out_dtype) ? res : res.to(out_dtype);
    }
    auto [dy_qt, dy_st] = quantize_1x128_t_2d(dy);
    auto [x_qt, x_st] = quantize_1x128_t_2d(x);
    return scaled_mm_1x128_1x128(dy_qt, dy_st, x_qt, x_st, out_dtype, fp8_mode);
}

// ----------------------------------------------------------------------------
// 7. Grouped MoE Single-Launch Quantizers & Multi-Stream SM90 Grouped GEMMs
// ----------------------------------------------------------------------------
struct GroupedFwdMeta {
    int32_t E;
    int32_t unpad_start[kMaxGroupedExperts];
    int32_t count[kMaxGroupedExperts];
    int32_t pad_start[kMaxGroupedExperts];
    int32_t pad_count[kMaxGroupedExperts];
    int64_t scale_start[kMaxGroupedExperts];
    int32_t cta_prefix[kMaxGroupedExperts + 1];
};

struct GroupedWgradMeta {
    int32_t E;
    int32_t unpad_start[kMaxGroupedExperts];
    int32_t count[kMaxGroupedExperts];
    int32_t pad16_count[kMaxGroupedExperts];
    int64_t q_start[kMaxGroupedExperts];
    int64_t s_start[kMaxGroupedExperts];
    int32_t tb_prefix[kMaxGroupedExperts + 1];
};

__device__ __forceinline__ int find_expert_for_cta(const int32_t* prefix, int E, int32_t cta_y) {
    int lo = 0, hi = E;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (cta_y < prefix[mid]) hi = mid; else lo = mid;
    }
    return lo;
}

__global__ void quantize_grouped_1x128_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_storage_t* __restrict__ q,
    float* __restrict__ scale_buf,
    int64_t K,
    int64_t stride_m,
    GroupedFwdMeta meta
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t cta_y = static_cast<int32_t>(blockIdx.y);
    const int e = find_expert_for_cta(meta.cta_prefix, meta.E, cta_y);
    const int32_t local_row = (cta_y - meta.cta_prefix[e]) * 4 + wid;
    const int32_t m_pad = meta.pad_count[e];
    if (local_row >= m_pad) return;

    const int64_t kb = static_cast<int64_t>(blockIdx.x);
    const int64_t col0 = kb * 128 + lane * 4;
    const int64_t q_row = static_cast<int64_t>(meta.pad_start[e]) + local_row;
    const int64_t s_idx = meta.scale_start[e] + kb * m_pad + local_row;
    const bool aligned_q = ((K & 3) == 0) && ((reinterpret_cast<uintptr_t>(q) & 3) == 0);

    if (local_row >= meta.count[e]) {
        if (aligned_q && col0 + 4 <= K) {
            *reinterpret_cast<uint32_t*>(q + q_row * K + col0) = 0u;
        } else {
            for (int i = 0; i < 4; ++i) {
                if (col0 + i < K) q[q_row * K + col0 + i] = 0;
            }
        }
        if (lane == 0) scale_buf[s_idx] = 1.0f;
        return;
    }

    const __nv_bfloat16* x_row = x + (static_cast<int64_t>(meta.unpad_start[e]) + local_row) * stride_m;
    const bool aligned_x = ((reinterpret_cast<uintptr_t>(x_row) & 7) == 0);
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (aligned_x && col0 + 4 <= K) {
        uint64_t packed = *reinterpret_cast<const uint64_t*>(x_row + col0);
        uint32_t lo = static_cast<uint32_t>(packed & 0xffffffffull);
        uint32_t hi = static_cast<uint32_t>(packed >> 32);
        __nv_bfloat162 b01 = *reinterpret_cast<__nv_bfloat162*>(&lo);
        __nv_bfloat162 b23 = *reinterpret_cast<__nv_bfloat162*>(&hi);
        float2 f01 = __bfloat1622float2(b01);
        float2 f23 = __bfloat1622float2(b23);
        v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
    } else {
        if (col0 + 0 < K) v0 = bf16_to_f32(x_row[col0 + 0]);
        if (col0 + 1 < K) v1 = bf16_to_f32(x_row[col0 + 1]);
        if (col0 + 2 < K) v2 = bf16_to_f32(x_row[col0 + 2]);
        if (col0 + 3 < K) v3 = bf16_to_f32(x_row[col0 + 3]);
    }
    float amax = warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    float decode, encode;
    compute_e4m3_scales(amax, decode, encode);

    if (aligned_q && col0 + 4 <= K) {
        *reinterpret_cast<uint32_t*>(q + q_row * K + col0) = f32x4_to_e4m3x4(
            __fmul_rn(v0, encode), __fmul_rn(v1, encode),
            __fmul_rn(v2, encode), __fmul_rn(v3, encode));
    } else {
        if (col0 + 0 < K) q[q_row * K + col0 + 0] = f32_to_e4m3(__fmul_rn(v0, encode));
        if (col0 + 1 < K) q[q_row * K + col0 + 1] = f32_to_e4m3(__fmul_rn(v1, encode));
        if (col0 + 2 < K) q[q_row * K + col0 + 2] = f32_to_e4m3(__fmul_rn(v2, encode));
        if (col0 + 3 < K) q[q_row * K + col0 + 3] = f32_to_e4m3(__fmul_rn(v3, encode));
    }
    if (lane == 0) scale_buf[s_idx] = decode;
}

__global__ void unpad_grouped_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_pad,
    __nv_bfloat16* __restrict__ dst_unpad,
    int64_t N,
    GroupedFwdMeta meta
) {
    const int32_t cta_y = static_cast<int32_t>(blockIdx.y);
    const int e = find_expert_for_cta(meta.cta_prefix, meta.E, cta_y);
    const int32_t row_base = (cta_y - meta.cta_prefix[e]) * 4;
    const int64_t n4 = N >> 2;  // N is a multiple of 16 => N % 4 == 0
    for (int r = 0; r < 4; ++r) {
        const int32_t local_row = row_base + r;
        if (local_row >= meta.count[e]) break;
        const uint64_t* s_ptr = reinterpret_cast<const uint64_t*>(
            src_pad + (static_cast<int64_t>(meta.pad_start[e]) + local_row) * N);
        uint64_t* d_ptr = reinterpret_cast<uint64_t*>(
            dst_unpad + (static_cast<int64_t>(meta.unpad_start[e]) + local_row) * N);
        for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
            d_ptr[i] = s_ptr[i];
        }
    }
}

__global__ void quantize_grouped_1x128_t_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_storage_t* __restrict__ q_buf,
    float* __restrict__ s_buf,
    int64_t C,
    int64_t stride_t,
    GroupedWgradMeta meta
) {
    __shared__ uint16_t tile[128][34];
    __shared__ float col_max[8][33];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int32_t tb_global = static_cast<int32_t>(blockIdx.y);
    const int e = find_expert_for_cta(meta.tb_prefix, meta.E, tb_global);
    const int32_t tb_local = tb_global - meta.tb_prefix[e];
    const int32_t count = meta.count[e];
    const int32_t t_pad = meta.pad16_count[e];
    const int64_t c_base = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t r_base = static_cast<int64_t>(tb_local) * 128;
    const int64_t c_in = c_base + tx;
    const __nv_bfloat16* x_e = x + static_cast<int64_t>(meta.unpad_start[e]) * stride_t;

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r_loc = ty + i * 8;
        const int64_t r_glob = r_base + r_loc;
        uint16_t raw = 0;
        if (c_in < C && r_glob < count) {
            __nv_bfloat16 bv = x_e[r_glob * stride_t + c_in];
            raw = *reinterpret_cast<const uint16_t*>(&bv);
            amax = fmaxf(amax, fabsf(bf16_to_f32(bv)));
        }
        tile[r_loc][tx] = raw;
    }
    col_max[ty][tx] = amax;
    __syncthreads();

    if (ty == 0) {
        float c_amax = col_max[0][tx];
        #pragma unroll
        for (int j = 1; j < 8; ++j) c_amax = fmaxf(c_amax, col_max[j][tx]);
        float decode, encode;
        compute_e4m3_scales(c_amax, decode, encode);
        col_max[0][tx] = encode;
        if (c_in < C) {
            s_buf[meta.s_start[e] + static_cast<int64_t>(tb_local) * C + c_in] = decode;
        }
    }
    __syncthreads();

    __nv_fp8_storage_t* q_e = q_buf + meta.q_start[e];
    #pragma unroll
    for (int jc = 0; jc < 4; ++jc) {
        const int c_loc = ty + jc * 8;
        const int64_t c_glob = c_base + c_loc;
        if (c_glob >= C) continue;
        const float encode = col_max[0][c_loc];
        __nv_fp8_storage_t* dst = q_e + c_glob * t_pad;
        #pragma unroll
        for (int jr = 0; jr < 4; ++jr) {
            const int r_loc = tx + jr * 32;
            const int64_t r_glob = r_base + r_loc;
            if (r_glob < t_pad) {
                if (r_glob < count) {
                    uint16_t raw = tile[r_loc][c_loc];
                    __nv_bfloat16 bv = *reinterpret_cast<const __nv_bfloat16*>(&raw);
                    dst[r_glob] = f32_to_e4m3(__fmul_rn(bf16_to_f32(bv), encode));
                } else {
                    dst[r_glob] = 0;
                }
            }
        }
    }
}

struct WorkerStreamPool {
    std::array<c10::cuda::CUDAStream, kNumWorkerStreams> streams;
    cudaEvent_t start_ev = nullptr;
    std::array<cudaEvent_t, kNumWorkerStreams> end_evs{};

    explicit WorkerStreamPool(c10::DeviceIndex dev)
        : streams{
              c10::cuda::getStreamFromPool(false, dev),
              c10::cuda::getStreamFromPool(false, dev),
              c10::cuda::getStreamFromPool(false, dev),
              c10::cuda::getStreamFromPool(false, dev)} {
        c10::cuda::CUDAGuard guard(dev);
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&start_ev, cudaEventDisableTiming));
        for (int i = 0; i < kNumWorkerStreams; ++i) {
            C10_CUDA_CHECK(cudaEventCreateWithFlags(&end_evs[i], cudaEventDisableTiming));
        }
    }
};

inline WorkerStreamPool& get_worker_pool(c10::DeviceIndex dev) {
    static std::mutex mu;
    static std::unordered_map<int, WorkerStreamPool*> pools;
    std::lock_guard<std::mutex> lock(mu);
    auto it = pools.find(static_cast<int>(dev));
    if (it != pools.end()) return *it->second;
    auto* p = new WorkerStreamPool(dev);
    pools[static_cast<int>(dev)] = p;
    return *p;
}

inline at::Tensor resolve_host_offs(const at::Tensor& offs, const std::optional<at::Tensor>& offs_cpu_opt) {
    if (offs_cpu_opt.has_value() && offs_cpu_opt->defined() && offs_cpu_opt->numel() > 0) {
        return offs_cpu_opt->scalar_type() == at::kInt ? offs_cpu_opt->contiguous() : offs_cpu_opt->to(at::kInt).contiguous();
    }
    return offs.to(at::kCPU, at::kInt).contiguous();
}

// Grouped MoE Forward / Dgrad:
//   for_dgrad=false: A [n_valid, K] @ W_ekn [E, K, N] -> [n_valid, N]
//   for_dgrad=true:  A [n_valid, N] @ W_ekn [E, K, N]^T -> [n_valid, K]
inline at::Tensor fp8_grouped_mm_fwd_or_dgrad(
    const at::Tensor& A,
    const at::Tensor& W_ekn,
    const at::Tensor& offs,
    const std::optional<at::Tensor>& offs_cpu_opt,
    bool for_dgrad,
    int64_t fp8_mode,
    bool use_grouped_mm_bf16
) {
    const int64_t E = W_ekn.size(0);
    const int64_t K_in = for_dgrad ? W_ekn.size(2) : W_ekn.size(1);
    const int64_t N_out = for_dgrad ? W_ekn.size(1) : W_ekn.size(2);

    if (fp8_mode == 0 || !valid_2d_fp8_dims(K_in, N_out)) {
        at::Tensor B_3d = for_dgrad ? W_ekn.transpose(-2, -1) : W_ekn;
        if (use_grouped_mm_bf16) {
            return at::_grouped_mm(A, B_3d, offs, std::nullopt, std::nullopt);
        }
        at::Tensor out = at::empty({A.size(0), N_out}, A.options());
        at::Tensor hc = resolve_host_offs(offs, offs_cpu_opt);
        const int32_t* o = hc.data_ptr<int32_t>();
        int32_t prev = 0;
        for (int64_t e = 0; e < E; ++e) {
            int32_t cur = o[e];
            if (cur > prev) {
                at::Tensor out_e = out.narrow(0, prev, cur - prev);
                at::mm_out(out_e, A.narrow(0, prev, cur - prev), B_3d[e]);
            }
            prev = cur;
        }
        return out;
    }

    if (A.size(0) == 0) {
        return at::empty({0, N_out}, A.options());
    }

    at::Tensor A_bf16 = (A.scalar_type() == at::kBFloat16 && A.stride(-1) == 1) ? A : A.to(at::kBFloat16).contiguous();
    at::Tensor hc = resolve_host_offs(offs, offs_cpu_opt);
    const int32_t* ends = hc.data_ptr<int32_t>();

    // Quantize all E expert weights in one launch.
    auto [wq_3d, ws_3d] = quantize_128x128_3d(W_ekn, for_dgrad);

    // Fallback loop when E > kMaxGroupedExperts.
    if (E > kMaxGroupedExperts) {
        at::Tensor out = at::empty({A.size(0), N_out}, A.options());
        int32_t prev = 0;
        for (int64_t e = 0; e < E; ++e) {
            int32_t cur = ends[e];
            if (cur > prev) {
                auto [aq, as] = quantize_1x128_2d(A_bf16.narrow(0, prev, cur - prev));
                at::Tensor out_e = out.narrow(0, prev, cur - prev);
                scaled_mm_1x128_128x128(aq, as, wq_3d[e], ws_3d[e].t(), cur - prev, A.scalar_type(), fp8_mode, &out_e);
            }
            prev = cur;
        }
        return out;
    }

    const int64_t kb = ceil_div(K_in, kBlock);
    GroupedFwdMeta meta{};
    meta.E = static_cast<int32_t>(E);
    meta.cta_prefix[0] = 0;
    int32_t prev = 0;
    int32_t pad_acc = 0;
    int64_t scale_acc = 0;
    int32_t non_empty = 0;
    bool all_mult4 = true;

    for (int64_t e = 0; e < E; ++e) {
        int32_t cur = ends[e];
        int32_t cnt = cur - prev;
        int32_t pcnt = static_cast<int32_t>(round_up(cnt, 4));
        meta.unpad_start[e] = prev;
        meta.count[e] = cnt;
        meta.pad_start[e] = pad_acc;
        meta.pad_count[e] = pcnt;
        meta.scale_start[e] = scale_acc;
        meta.cta_prefix[e + 1] = meta.cta_prefix[e] + (pcnt / 4);
        if (cnt > 0) {
            non_empty++;
            if ((cnt & 3) != 0) all_mult4 = false;
        }
        prev = cur;
        pad_acc += pcnt;
        scale_acc += static_cast<int64_t>(pcnt) * kb;
    }

    const int32_t total_ctas_y = meta.cta_prefix[E];
    if (total_ctas_y == 0) {
        return at::empty({A.size(0), N_out}, A.options());
    }

    cudaStream_t main_stream = at::cuda::getCurrentCUDAStream();
    at::Tensor aq_buf = at::empty({pad_acc, K_in}, A_bf16.options().dtype(at::kFloat8_e4m3fn));
    at::Tensor as_buf = at::empty({scale_acc}, A_bf16.options().dtype(at::kFloat));
    dim3 q_grid(static_cast<unsigned>(kb), static_cast<unsigned>(total_ctas_y));
    quantize_grouped_1x128_fwd_kernel<<<q_grid, 128, 0, main_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(A_bf16.data_ptr()),
        reinterpret_cast<__nv_fp8_storage_t*>(aq_buf.data_ptr()),
        as_buf.data_ptr<float>(),
        K_in, A_bf16.stride(0), meta);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor out = at::empty({A.size(0), N_out}, A.options());
    at::Tensor out_target = all_mult4 ? out : at::empty({pad_acc, N_out}, A.options());

    // Use 4 concurrent worker streams on SM90 when per-expert M is small (<2048) to fill all 132 SMs.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(main_stream, &cap_status);
    const bool use_multi =
        (fp8_mode == 1) && (non_empty >= 4) && (A.size(0) < 2048 * non_empty) &&
        (cap_status == cudaStreamCaptureStatusNone);

    if (use_multi) {
        auto& pool = get_worker_pool(A.device().index());
        C10_CUDA_CHECK(cudaEventRecord(pool.start_ev, main_stream));
        int used_mask = 0;
        for (int s = 0; s < kNumWorkerStreams; ++s) {
            C10_CUDA_CHECK(cudaStreamWaitEvent(pool.streams[s].stream(), pool.start_ev, 0));
            c10::Stream ws_stream = pool.streams[s].unwrap();
            aq_buf.record_stream(ws_stream);
            as_buf.record_stream(ws_stream);
            wq_3d.record_stream(ws_stream);
            ws_3d.record_stream(ws_stream);
            out_target.record_stream(ws_stream);
        }
        int active_idx = 0;
        for (int64_t e = 0; e < E; ++e) {
            int32_t cnt = meta.count[e];
            if (cnt == 0) continue;
            int sid = active_idx % kNumWorkerStreams;
            active_idx++;
            used_mask |= (1 << sid);
            c10::cuda::CUDAStreamGuard sguard(pool.streams[sid]);
            int32_t pcnt = meta.pad_count[e];
            at::Tensor aq_e = aq_buf.narrow(0, meta.pad_start[e], pcnt);
            at::Tensor as_e = as_buf.narrow(0, meta.scale_start[e], static_cast<int64_t>(pcnt) * kb)
                                    .view({kb, pcnt}).t();
            at::Tensor out_e = out_target.narrow(0, all_mult4 ? meta.unpad_start[e] : meta.pad_start[e], pcnt);
            scaled_mm_1x128_128x128(aq_e, as_e, wq_3d[e], ws_3d[e].t(), pcnt, A.scalar_type(), fp8_mode, &out_e);
        }
        for (int s = 0; s < kNumWorkerStreams; ++s) {
            if (used_mask & (1 << s)) {
                C10_CUDA_CHECK(cudaEventRecord(pool.end_evs[s], pool.streams[s].stream()));
                C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream, pool.end_evs[s], 0));
            }
        }
    } else {
        for (int64_t e = 0; e < E; ++e) {
            int32_t cnt = meta.count[e];
            if (cnt == 0) continue;
            int32_t pcnt = meta.pad_count[e];
            at::Tensor aq_e = aq_buf.narrow(0, meta.pad_start[e], pcnt);
            at::Tensor as_e = as_buf.narrow(0, meta.scale_start[e], static_cast<int64_t>(pcnt) * kb)
                                    .view({kb, pcnt}).t();
            at::Tensor out_e = out_target.narrow(0, all_mult4 ? meta.unpad_start[e] : meta.pad_start[e], pcnt);
            scaled_mm_1x128_128x128(aq_e, as_e, wq_3d[e], ws_3d[e].t(), pcnt, A.scalar_type(), fp8_mode, &out_e);
        }
    }

    if (!all_mult4) {
        dim3 u_grid(1u, static_cast<unsigned>(total_ctas_y));
        unpad_grouped_rows_bf16_kernel<<<u_grid, 256, 0, main_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(out_target.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            N_out, meta);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

// Grouped MoE Weight Gradient: A [n_valid, K]^T @ B [n_valid, N] -> [E, K, N]
inline at::Tensor fp8_grouped_mm_wgrad(
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& offs,
    const std::optional<at::Tensor>& offs_cpu_opt,
    int64_t E,
    int64_t fp8_mode,
    bool use_grouped_mm_bf16
) {
    const int64_t K = A.size(1);
    const int64_t N = B.size(1);
    const bool wgrad_bf16_only =
        (fp8_mode == 1 && get_sm90_runtime_caps(A.device().index()).wgrad_mode == 0);
    if (fp8_mode == 0 || wgrad_bf16_only || !valid_2d_fp8_dims(K, N)) {
        if (use_grouped_mm_bf16) {
            return at::_grouped_mm(A.transpose(-2, -1), B, offs, std::nullopt, std::nullopt);
        }
        at::Tensor out = at::zeros({E, K, N}, A.options());
        at::Tensor hc = resolve_host_offs(offs, offs_cpu_opt);
        const int32_t* o = hc.data_ptr<int32_t>();
        int32_t prev = 0;
        for (int64_t e = 0; e < E; ++e) {
            int32_t cur = o[e];
            if (cur > prev) {
                at::Tensor out_e = out[e];
                at::mm_out(out_e, A.narrow(0, prev, cur - prev).t(), B.narrow(0, prev, cur - prev));
            }
            prev = cur;
        }
        return out;
    }

    at::Tensor out = at::empty({E, K, N}, A.options());
    if (A.size(0) == 0) {
        out.zero_();
        return out;
    }

    at::Tensor A_bf16 = (A.scalar_type() == at::kBFloat16 && A.stride(-1) == 1) ? A : A.to(at::kBFloat16).contiguous();
    at::Tensor B_bf16 = (B.scalar_type() == at::kBFloat16 && B.stride(-1) == 1) ? B : B.to(at::kBFloat16).contiguous();
    at::Tensor hc = resolve_host_offs(offs, offs_cpu_opt);
    const int32_t* ends = hc.data_ptr<int32_t>();

    if (E > kMaxGroupedExperts) {
        int32_t prev = 0;
        for (int64_t e = 0; e < E; ++e) {
            int32_t cur = ends[e];
            if (cur > prev) {
                auto [aq, as] = quantize_1x128_t_2d(A_bf16.narrow(0, prev, cur - prev));
                auto [bq, bs] = quantize_1x128_t_2d(B_bf16.narrow(0, prev, cur - prev));
                at::Tensor out_e = out[e];
                scaled_mm_1x128_1x128(aq, as, bq, bs, A.scalar_type(), fp8_mode, &out_e);
            } else {
                out[e].zero_();
            }
            prev = cur;
        }
        return out;
    }

    GroupedWgradMeta meta_a{}, meta_b{};
    meta_a.E = static_cast<int32_t>(E);
    meta_b.E = static_cast<int32_t>(E);
    meta_a.tb_prefix[0] = 0;
    meta_b.tb_prefix[0] = 0;
    int32_t prev = 0;
    int64_t qa_acc = 0, sa_acc = 0, qb_acc = 0, sb_acc = 0;
    int32_t non_empty = 0;

    for (int64_t e = 0; e < E; ++e) {
        int32_t cur = ends[e];
        int32_t cnt = cur - prev;
        int32_t p16 = static_cast<int32_t>(round_up(cnt, 16));
        int32_t tb = static_cast<int32_t>(ceil_div(p16, kBlock));
        meta_a.unpad_start[e] = meta_b.unpad_start[e] = prev;
        meta_a.count[e] = meta_b.count[e] = cnt;
        meta_a.pad16_count[e] = meta_b.pad16_count[e] = p16;
        meta_a.q_start[e] = qa_acc;
        meta_a.s_start[e] = sa_acc;
        meta_b.q_start[e] = qb_acc;
        meta_b.s_start[e] = sb_acc;
        meta_a.tb_prefix[e + 1] = meta_a.tb_prefix[e] + tb;
        meta_b.tb_prefix[e + 1] = meta_b.tb_prefix[e] + tb;
        if (cnt > 0) non_empty++;
        prev = cur;
        qa_acc += K * p16;
        sa_acc += static_cast<int64_t>(tb) * K;
        qb_acc += N * p16;
        sb_acc += static_cast<int64_t>(tb) * N;
    }

    const int32_t total_tb = meta_a.tb_prefix[E];
    if (total_tb == 0) {
        out.zero_();
        return out;
    }

    cudaStream_t main_stream = at::cuda::getCurrentCUDAStream();
    at::Tensor qa_buf = at::empty({qa_acc}, A_bf16.options().dtype(at::kFloat8_e4m3fn));
    at::Tensor sa_buf = at::empty({sa_acc}, A_bf16.options().dtype(at::kFloat));
    at::Tensor qb_buf = at::empty({qb_acc}, B_bf16.options().dtype(at::kFloat8_e4m3fn));
    at::Tensor sb_buf = at::empty({sb_acc}, B_bf16.options().dtype(at::kFloat));

    quantize_grouped_1x128_t_kernel<<<dim3(static_cast<unsigned>(ceil_div(K, 32)), static_cast<unsigned>(total_tb)), dim3(32, 8), 0, main_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(A_bf16.data_ptr()),
        reinterpret_cast<__nv_fp8_storage_t*>(qa_buf.data_ptr()),
        sa_buf.data_ptr<float>(),
        K, A_bf16.stride(0), meta_a);
    quantize_grouped_1x128_t_kernel<<<dim3(static_cast<unsigned>(ceil_div(N, 32)), static_cast<unsigned>(total_tb)), dim3(32, 8), 0, main_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(B_bf16.data_ptr()),
        reinterpret_cast<__nv_fp8_storage_t*>(qb_buf.data_ptr()),
        sb_buf.data_ptr<float>(),
        N, B_bf16.stride(0), meta_b);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(main_stream, &cap_status);
    const bool use_multi =
        (fp8_mode == 1) && (non_empty >= 4) && (A.size(0) < 2048 * non_empty) &&
        (cap_status == cudaStreamCaptureStatusNone);

    if (use_multi) {
        auto& pool = get_worker_pool(A.device().index());
        C10_CUDA_CHECK(cudaEventRecord(pool.start_ev, main_stream));
        int used_mask = 0;
        for (int s = 0; s < kNumWorkerStreams; ++s) {
            C10_CUDA_CHECK(cudaStreamWaitEvent(pool.streams[s].stream(), pool.start_ev, 0));
            c10::Stream ws_stream = pool.streams[s].unwrap();
            qa_buf.record_stream(ws_stream);
            sa_buf.record_stream(ws_stream);
            qb_buf.record_stream(ws_stream);
            sb_buf.record_stream(ws_stream);
            out.record_stream(ws_stream);
        }
        int active_idx = 0;
        for (int64_t e = 0; e < E; ++e) {
            int32_t cnt = meta_a.count[e];
            if (cnt == 0) {
                out[e].zero_();
                continue;
            }
            int sid = active_idx % kNumWorkerStreams;
            active_idx++;
            used_mask |= (1 << sid);
            c10::cuda::CUDAStreamGuard sguard(pool.streams[sid]);
            int32_t p16 = meta_a.pad16_count[e];
            int32_t tb = meta_a.tb_prefix[e + 1] - meta_a.tb_prefix[e];
            at::Tensor aq_e = qa_buf.narrow(0, meta_a.q_start[e], K * p16).view({K, p16});
            at::Tensor as_e = sa_buf.narrow(0, meta_a.s_start[e], static_cast<int64_t>(tb) * K).view({tb, K}).t();
            at::Tensor bq_e = qb_buf.narrow(0, meta_b.q_start[e], N * p16).view({N, p16});
            at::Tensor bs_e = sb_buf.narrow(0, meta_b.s_start[e], static_cast<int64_t>(tb) * N).view({tb, N}).t();
            at::Tensor out_e = out[e];
            scaled_mm_1x128_1x128(aq_e, as_e, bq_e, bs_e, A.scalar_type(), fp8_mode, &out_e);
        }
        for (int s = 0; s < kNumWorkerStreams; ++s) {
            if (used_mask & (1 << s)) {
                C10_CUDA_CHECK(cudaEventRecord(pool.end_evs[s], pool.streams[s].stream()));
                C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream, pool.end_evs[s], 0));
            }
        }
    } else {
        for (int64_t e = 0; e < E; ++e) {
            int32_t cnt = meta_a.count[e];
            if (cnt == 0) {
                out[e].zero_();
                continue;
            }
            int32_t p16 = meta_a.pad16_count[e];
            int32_t tb = meta_a.tb_prefix[e + 1] - meta_a.tb_prefix[e];
            at::Tensor aq_e = qa_buf.narrow(0, meta_a.q_start[e], K * p16).view({K, p16});
            at::Tensor as_e = sa_buf.narrow(0, meta_a.s_start[e], static_cast<int64_t>(tb) * K).view({tb, K}).t();
            at::Tensor bq_e = qb_buf.narrow(0, meta_b.q_start[e], N * p16).view({N, p16});
            at::Tensor bs_e = sb_buf.narrow(0, meta_b.s_start[e], static_cast<int64_t>(tb) * N).view({tb, N}).t();
            at::Tensor out_e = out[e];
            scaled_mm_1x128_1x128(aq_e, as_e, bq_e, bs_e, A.scalar_type(), fp8_mode, &out_e);
        }
    }
    return out;
}

}  // namespace halo_sm90_fp8
"""

_STANDALONE_BINDINGS_SRC = r"""
#include <torch/extension.h>

namespace {

std::tuple<at::Tensor, at::Tensor> quantize_1x128_2d_py(const at::Tensor& x) {
    c10::cuda::CUDAGuard guard(x.device());
    auto [q, s] = halo_sm90_fp8::quantize_1x128_2d(x);
    return {q, s};
}

std::tuple<at::Tensor, at::Tensor> quantize_1x128_t_2d_py(const at::Tensor& x) {
    c10::cuda::CUDAGuard guard(x.device());
    auto [q, s] = halo_sm90_fp8::quantize_1x128_t_2d(x);
    return {q, s};
}

std::tuple<at::Tensor, at::Tensor> quantize_128x128_2d_py(const at::Tensor& w, bool transpose_out) {
    c10::cuda::CUDAGuard guard(w.device());
    auto [q, s] = halo_sm90_fp8::quantize_128x128_2d(w, transpose_out);
    return {q, s};
}

std::tuple<at::Tensor, at::Tensor> quantize_128x128_3d_py(const at::Tensor& w, bool for_dgrad) {
    c10::cuda::CUDAGuard guard(w.device());
    auto [q, s] = halo_sm90_fp8::quantize_128x128_3d(w, for_dgrad);
    return {q, s};
}

at::Tensor fp8_mm_fwd_py(const at::Tensor& x, const at::Tensor& w, int64_t fp8_mode) {
    c10::cuda::CUDAGuard guard(x.device());
    return halo_sm90_fp8::fp8_mm_fwd(x, w, fp8_mode);
}

at::Tensor fp8_mm_dgrad_py(const at::Tensor& dy, const at::Tensor& w, int64_t fp8_mode) {
    c10::cuda::CUDAGuard guard(dy.device());
    return halo_sm90_fp8::fp8_mm_dgrad(dy, w, fp8_mode);
}

at::Tensor fp8_mm_dgrad_prequant_w_py(
    const at::Tensor& dy, const at::Tensor& w_q_kn, const at::Tensor& w_s_bwd, int64_t fp8_mode
) {
    c10::cuda::CUDAGuard guard(dy.device());
    return halo_sm90_fp8::fp8_mm_dgrad_prequant_w(dy, w_q_kn, w_s_bwd, fp8_mode);
}

at::Tensor fp8_mm_wgrad_py(const at::Tensor& dy, const at::Tensor& x, int64_t fp8_mode, bool fp32_out) {
    c10::cuda::CUDAGuard guard(dy.device());
    return halo_sm90_fp8::fp8_mm_wgrad(
        dy, x, fp8_mode, fp32_out ? std::optional<at::ScalarType>(at::kFloat) : std::nullopt);
}

at::Tensor fp8_grouped_mm_fwd_py(
    const at::Tensor& a,
    const at::Tensor& w_ekn,
    const at::Tensor& offs,
    const std::optional<at::Tensor>& offs_cpu,
    int64_t fp8_mode,
    bool use_grouped_mm_bf16
) {
    c10::cuda::CUDAGuard guard(a.device());
    return halo_sm90_fp8::fp8_grouped_mm_fwd_or_dgrad(a, w_ekn, offs, offs_cpu, false, fp8_mode, use_grouped_mm_bf16);
}

at::Tensor fp8_grouped_mm_dgrad_py(
    const at::Tensor& dy,
    const at::Tensor& w_ekn,
    const at::Tensor& offs,
    const std::optional<at::Tensor>& offs_cpu,
    int64_t fp8_mode,
    bool use_grouped_mm_bf16
) {
    c10::cuda::CUDAGuard guard(dy.device());
    return halo_sm90_fp8::fp8_grouped_mm_fwd_or_dgrad(dy, w_ekn, offs, offs_cpu, true, fp8_mode, use_grouped_mm_bf16);
}

at::Tensor fp8_grouped_mm_wgrad_py(
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& offs,
    const std::optional<at::Tensor>& offs_cpu,
    int64_t E,
    int64_t fp8_mode,
    bool use_grouped_mm_bf16
) {
    c10::cuda::CUDAGuard guard(a.device());
    return halo_sm90_fp8::fp8_grouped_mm_wgrad(a, b, offs, offs_cpu, E, fp8_mode, use_grouped_mm_bf16);
}

std::vector<int64_t> probe_sm90_caps_py(int64_t device_index) {
    const auto& caps = halo_sm90_fp8::get_sm90_runtime_caps(static_cast<c10::DeviceIndex>(device_index));
    return {
        static_cast<int64_t>(caps.b128_slice_kb),
        static_cast<int64_t>(caps.wgrad_mode),
        static_cast<int64_t>(caps.wgrad_needs_k128),
        static_cast<int64_t>(caps.wgrad_supports_fp32),
        static_cast<int64_t>(caps.supports_v2_out),
    };
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("probe_sm90_caps", &probe_sm90_caps_py);
    m.def("quantize_1x128_2d", &quantize_1x128_2d_py);
    m.def("quantize_1x128_t_2d", &quantize_1x128_t_2d_py);
    m.def("quantize_128x128_2d", &quantize_128x128_2d_py);
    m.def("quantize_128x128_3d", &quantize_128x128_3d_py);
    m.def("fp8_mm_fwd", &fp8_mm_fwd_py);
    m.def("fp8_mm_dgrad", &fp8_mm_dgrad_py);
    m.def("fp8_mm_dgrad_prequant_w", &fp8_mm_dgrad_prequant_w_py);
    m.def("fp8_mm_wgrad", &fp8_mm_wgrad_py);
    m.def("fp8_grouped_mm_fwd", &fp8_grouped_mm_fwd_py);
    m.def("fp8_grouped_mm_dgrad", &fp8_grouped_mm_dgrad_py);
    m.def("fp8_grouped_mm_wgrad", &fp8_grouped_mm_wgrad_py);
}
"""


def _writable_jit_dir(tag: str) -> str:
    candidates = [
        os.path.join(data_path("cuda_ops"), tag),
        os.path.join(tempfile.gettempdir(), f"halo_cuda_ops_{os.getuid()}", tag),
    ]
    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            probe = os.path.join(path, ".write_test")
            with open(probe, "w") as fh:
                fh.write("ok")
            os.unlink(probe)
            return path
        except OSError:
            continue
    return tempfile.mkdtemp(prefix=f"halo_{tag}_")


def get_blockwise_fp8_cuda_sources() -> tuple[str, str]:
    """Return ``(SM90_BLOCKWISE_FP8_CUDA_SRC, _STANDALONE_BINDINGS_SRC)`` for multi-TU background compilation."""
    return SM90_BLOCKWISE_FP8_CUDA_SRC, _STANDALONE_BINDINGS_SRC


def load_blockwise_fp8_sm90_ops(arch_tag: str | None = None):
    """Compile (once, flock-guarded across ranks) and return the standalone SM90 blockwise FP8 CUDA extension."""
    if arch_tag is None:
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            arch_tag = f"sm{major}{minor}"
        else:
            arch_tag = "cpu"
    if arch_tag in _ext_cache:
        return _ext_cache[arch_tag]

    if nemotron_async_precompile_enabled():
        mod = load_blockwise_fp8_cuda_ops_parallel(
            SM90_BLOCKWISE_FP8_CUDA_SRC, _STANDALONE_BINDINGS_SRC, arch_tag=arch_tag
        )
        _ext_cache[arch_tag] = mod
        return mod

    src = SM90_BLOCKWISE_FP8_CUDA_SRC + "\n" + _STANDALONE_BINDINGS_SRC
    load_inline = importlib.import_module("torch.utils.cpp_extension").load_inline
    src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()[:12]
    cuda_ver = (torch.version.cuda or "none").replace(".", "_")
    torch_ver = torch.__version__.split("+")[0].replace(".", "_")
    tag = f"sm90_blk_fp8_{src_hash}_pt{torch_ver}_cu{cuda_ver}_{arch_tag}"
    build_dir = _writable_jit_dir(tag)
    lock_path = os.path.join(build_dir, ".build.lock")

    with open(lock_path, "w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            mod = load_inline(
                name=f"_halo_{tag}",
                cpp_sources="",
                cuda_sources=src,
                build_directory=build_dir,
                extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
                extra_cflags=["-O3"],
                with_cuda=True,
                verbose=False,
            )
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    _ext_cache[arch_tag] = mod
    return mod


# ============================================================================
# Eager CPU / Reference 1x128 & 128x128 Quantizers and GEMMs
# ============================================================================


def _encode_e4m3_blocks(blocks: torch.Tensor, amax: torch.Tensor, scale_shape: tuple[int, ...]):
    safe = amax.clamp(min=SCALE_MIN_AMAX)
    decode = torch.where(amax == 0.0, torch.ones_like(amax), safe / FP8_E4M3_MAX)
    encode = torch.where(amax == 0.0, torch.zeros_like(amax), torch.full_like(safe, FP8_E4M3_MAX) / safe)
    codes = (blocks * encode.view(scale_shape)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(FP8_DTYPE)
    return codes, decode


def quantize_1x128_eager(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager 1x128 quantization: ``[M, K]`` -> ``(q [m_pad4, K], scale [m_pad4, kb] stride (1, m_pad4))``."""
    rows = x.reshape(-1, x.shape[-1]).to(torch.float32)
    m, k = rows.shape
    m_pad = _round_up(m, 4)
    kb = _ceil_div(k, BLOCK_SIZE)
    padded = F.pad(rows, (0, kb * BLOCK_SIZE - k)).view(m, kb, BLOCK_SIZE)
    codes, decode = _encode_e4m3_blocks(padded, padded.abs().amax(dim=-1), (m, kb, 1))
    q = torch.zeros((m_pad, k), device=x.device, dtype=FP8_DTYPE)
    scale_t = torch.ones((kb, m_pad), device=x.device, dtype=torch.float32)
    if m > 0:
        q[:m] = codes.view(m, -1)[:, :k]
        scale_t[:, :m] = decode.t()
    return q, scale_t.t()


def dequantize_1x128_eager(q: torch.Tensor, scale: torch.Tensor, rows: int) -> torch.Tensor:
    """Decode ``quantize_1x128`` output back to fp32 ``[rows, K]``."""
    k = q.shape[1]
    kb = _ceil_div(k, BLOCK_SIZE)
    codes = F.pad(q[:rows].to(torch.float32), (0, kb * BLOCK_SIZE - k)).view(rows, kb, BLOCK_SIZE)
    return (codes * scale[:rows, :kb, None]).view(rows, -1)[:, :k]


def quantize_1x128_t_eager(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager transposed 1x128 quant for wgrad: ``[T, C]`` -> ``(q [C, t_pad16], scale [C, tb] stride (1, C))``."""
    rows = x.reshape(-1, x.shape[-1]).to(torch.float32)
    t, c = rows.shape
    t_pad = _round_up(t, 16)
    tb = _ceil_div(t_pad, BLOCK_SIZE)
    padded = F.pad(rows, (0, 0, 0, tb * BLOCK_SIZE - t)).view(tb, BLOCK_SIZE, c)
    codes, decode = _encode_e4m3_blocks(padded, padded.abs().amax(dim=1), (tb, 1, c))
    q_cm = codes.view(tb * BLOCK_SIZE, c)[:t_pad].t().contiguous()
    if t_pad > t:
        q_cm[:, t:].zero_()
    scale_raw = decode.contiguous()  # [tb, C]
    return q_cm, scale_raw.t()


def quantize_128x128_eager(w: torch.Tensor, *, transpose_out: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager 128x128 weight quantization matching ``quantize_128x128_2d``'s SM90 scale layout."""
    n, k = w.shape
    nb, kb = _ceil_div(n, BLOCK_SIZE), _ceil_div(k, BLOCK_SIZE)
    w32 = F.pad(w.detach().to(torch.float32), (0, kb * BLOCK_SIZE - k, 0, nb * BLOCK_SIZE - n))
    blocks = w32.view(nb, BLOCK_SIZE, kb, BLOCK_SIZE)
    codes, decode = _encode_e4m3_blocks(blocks, blocks.abs().amax(dim=(1, 3)), (nb, 1, kb, 1))
    q_nk = codes.view(nb * BLOCK_SIZE, kb * BLOCK_SIZE)[:n, :k].contiguous()
    if not transpose_out:
        s_raw = F.pad(decode, (0, _round_up(kb, 4) - kb))  # [nb, kb4]
        return q_nk, s_raw.t()
    s_raw = F.pad(decode.t().contiguous(), (0, _round_up(nb, 4) - nb))  # [kb, nb4]
    return q_nk.t().contiguous(), s_raw.t()


def dequantize_128x128_eager(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode ``quantize_128x128`` ``(q [R, C], scale [cb4, rb])`` back to fp32 ``[R, C]``."""
    r, c = q.shape
    rb, cb = _ceil_div(r, BLOCK_SIZE), _ceil_div(c, BLOCK_SIZE)
    codes = F.pad(q.to(torch.float32), (0, cb * BLOCK_SIZE - c, 0, rb * BLOCK_SIZE - r))
    s = scale[:cb, :rb].t()
    out = (codes.view(rb, BLOCK_SIZE, cb, BLOCK_SIZE) * s[:, None, :, None]).view(rb * BLOCK_SIZE, cb * BLOCK_SIZE)
    return out[:r, :c].contiguous()


def _fp8_mm_eager(a_f32: torch.Tensor, b_f32: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    with torch.amp.autocast(device_type=a_f32.device.type, enabled=False):
        return torch.mm(a_f32, b_f32).to(dtype)


# ============================================================================
# Startup Capability & Self-Check Probe (SM90 native with exact BF16 fallback)
# ============================================================================


def get_sm90_runtime_caps(device: torch.device) -> dict[str, int | bool] | None:
    """Return probed SM90 ``_scaled_mm_v2`` runtime capabilities for ``device``, or ``None`` off SM90."""
    if device.type != "cuda":
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    major, _minor = torch.cuda.get_device_capability(idx)
    if major != 9:
        return None
    vals = load_blockwise_fp8_sm90_ops().probe_sm90_caps(idx)
    return {
        "b128_slice_kb": bool(vals[0]),
        "wgrad_mode": int(vals[1]),
        "wgrad_needs_k128": bool(vals[2]),
        "wgrad_supports_fp32": bool(vals[3]),
        "supports_v2_out": bool(vals[4]),
    }


def _run_sm90_startup_probe(device: torch.device) -> str | None:
    """Verify SM90 cuBLASLt 2D (fwd/dgrad/wgrad) and 3D grouped (incl. K=704 & empty expert) against fp32 refs."""
    try:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            ext = load_blockwise_fp8_sm90_ops()
            idx = device.index if device.index is not None else torch.cuda.current_device()
            ext.probe_sm90_caps(idx)
            gen = torch.Generator(device=device).manual_seed(0)

            # 1. 2D fwd / dgrad / wgrad including non-128-multiple K=192, non-4-multiple M=67 (tb=1), and T=256 (tb=2)
            x = torch.randn(67, 192, device=device, generator=gen, dtype=torch.bfloat16)
            w = torch.randn(256, 192, device=device, generator=gen, dtype=torch.bfloat16) * 0.05
            dy = torch.randn(67, 256, device=device, generator=gen, dtype=torch.bfloat16)
            x2 = torch.randn(256, 192, device=device, generator=gen, dtype=torch.bfloat16)
            dy2 = torch.randn(256, 256, device=device, generator=gen, dtype=torch.bfloat16)

            for name, fn in (
                ("2D fwd", lambda m: ext.fp8_mm_fwd(x, w, m)),
                ("2D dgrad", lambda m: ext.fp8_mm_dgrad(dy, w, m)),
                ("2D wgrad tb=1 bf16", lambda m: ext.fp8_mm_wgrad(dy, x, m, False)),
                ("2D wgrad tb=1 fp32", lambda m: ext.fp8_mm_wgrad(dy, x, m, True)),
                ("2D wgrad tb=2 bf16", lambda m: ext.fp8_mm_wgrad(dy2, x2, m, False)),
                ("2D wgrad tb=2 fp32", lambda m: ext.fp8_mm_wgrad(dy2, x2, m, True)),
            ):
                native = fn(1).float()
                ref = fn(2).float()
                tol = 1.5e-2 * max(ref.abs().max().item(), 1e-6)
                if not torch.allclose(native, ref, rtol=1.5e-2, atol=tol):
                    max_err = (native - ref).abs().max().item()
                    return f"startup {name} probe diverged from decoded fp32 ref (max_err={max_err:.4e})"

            # 2. 3D grouped MoE fwd/dgrad/wgrad: K=704 (%128==64), ragged counts (tb=1 & tb=2), empty expert
            e_cnt, k_dim, n_dim = 4, 704, 256
            offs = torch.tensor([67, 67, 262, 518], device=device, dtype=torch.int32)
            offs_cpu = offs.cpu()
            a_g = torch.randn(518, k_dim, device=device, generator=gen, dtype=torch.bfloat16)
            w_g = torch.randn(e_cnt, k_dim, n_dim, device=device, generator=gen, dtype=torch.bfloat16) * 0.05
            dy_g = torch.randn(518, n_dim, device=device, generator=gen, dtype=torch.bfloat16)

            for name, fn in (
                ("grouped fwd", lambda m: ext.fp8_grouped_mm_fwd(a_g, w_g, offs, offs_cpu, m, True)),
                ("grouped dgrad", lambda m: ext.fp8_grouped_mm_dgrad(dy_g, w_g, offs, offs_cpu, m, True)),
                ("grouped wgrad", lambda m: ext.fp8_grouped_mm_wgrad(a_g, dy_g, offs, offs_cpu, e_cnt, m, True)),
            ):
                native = fn(1).float()
                ref = fn(2).float()
                tol = 1.5e-2 * max(ref.abs().max().item(), 1e-6)
                if not torch.allclose(native, ref, rtol=1.5e-2, atol=tol):
                    max_err = (native - ref).abs().max().item()
                    return f"startup {name} probe diverged from decoded fp32 ref (max_err={max_err:.4e})"
            return None
    except Exception as exc:
        return f"startup SM90 blockwise FP8 probe failed ({type(exc).__name__}: {str(exc)[:180]})"


@functools.cache
def _probe_sm90_device(device_index: int) -> str | None:
    major, minor = torch.cuda.get_device_capability(device_index)
    if major != 9:
        return f"SM{major}{minor}: SM90 1x128/128x128 blockwise FP8 GEMMs run on Hopper SM90 (H100, H200) only"
    cuda_ver = tuple(int(p) for p in (torch.version.cuda or "0.0").split(".")[:2])
    if cuda_ver < (12, 9):
        return f"CUDA {torch.version.cuda}: SM90 1x128/128x128 blockwise FP8 requires CUDA >= 12.9"
    scaling = getattr(F, "ScalingType", None)
    if not (hasattr(scaling, "BlockWise1x128") and hasattr(scaling, "BlockWise128x128")):
        return f"torch {torch.__version__} lacks F.ScalingType.BlockWise1x128 / BlockWise128x128"
    return _run_sm90_startup_probe(torch.device("cuda", device_index))


def sm90_blockwise_fp8_refusal(device: torch.device, *, mode: BlockwiseFP8Mode = "native") -> str | None:
    """Why SM90 blockwise FP8 cannot run on ``device`` under ``mode``, or ``None`` if supported."""
    if mode == "off":
        return "mode is 'off'"
    if mode == "emulate":
        return None
    if device.type != "cuda":
        return f"device {device.type} is not CUDA: SM90 native blockwise FP8 requires Hopper SM90"
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _probe_sm90_device(idx)


def resolve_effective_fp8_mode(
    device: torch.device, mode: BlockwiseFP8Mode, *, owner: str = "blockwise_fp8_sm90"
) -> int:
    """Map ``BlockwiseFP8Mode`` to C++ mode code: ``0`` (exact BF16), ``1`` (SM90 native), ``2`` (emulate)."""
    if mode == "off":
        return 0
    if mode == "emulate":
        return 2
    refusal = sm90_blockwise_fp8_refusal(device, mode="native")
    if refusal is not None:
        dev_idx = device.index if device.type == "cuda" and device.index is not None else -1
        key = (owner, dev_idx)
        if key not in _warned_refusals:
            _warned_refusals.add(key)
            logger.info("%s: falling back to exact BF16 (%s)", owner, refusal)
        return 0
    return 1


def warm_sm90_blockwise_fp8(device: torch.device, mode: BlockwiseFP8Mode = "native") -> int:
    """Build/probe the shared SM90 blockwise FP8 extension at load time; returns effective mode (0, 1, or 2)."""
    if mode == "off" or device.type != "cuda":
        return 0 if mode != "emulate" else 2
    if nemotron_async_precompile_enabled() and mode == "native":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        if torch.cuda.get_device_capability(idx)[0] != 9:
            return resolve_effective_fp8_mode(device, mode)
    load_blockwise_fp8_sm90_ops()
    return resolve_effective_fp8_mode(device, mode)


# ============================================================================
# Shared Python GEMM & Autograd API (for Gemma 4, gpt-oss, Nemotron)
# ============================================================================


def fp8_mm_fwd(x: torch.Tensor, w: torch.Tensor, *, mode: BlockwiseFP8Mode = "native") -> torch.Tensor:
    """``x @ w.T`` in SM90 1x128/128x128 FP8 (or exact BF16 fallback / emulate)."""
    eff = resolve_effective_fp8_mode(x.device, mode)
    if eff == 0 or w.shape[0] % 16 != 0 or w.shape[1] % 16 != 0:
        return F.linear(x, w)
    orig_shape = x.shape
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.is_cuda:
        out = load_blockwise_fp8_sm90_ops().fp8_mm_fwd(x2d, w, eff)
    else:
        xq, xs = quantize_1x128_eager(x2d)
        wq, ws = quantize_128x128_eager(w, transpose_out=False)
        out = _fp8_mm_eager(
            dequantize_1x128_eager(xq, xs, x2d.shape[0]), dequantize_128x128_eager(wq, ws).t(), x.dtype
        )
    return out.view(*orig_shape[:-1], w.shape[0])


def fp8_mm_dgrad(dy: torch.Tensor, w: torch.Tensor, *, mode: BlockwiseFP8Mode = "native") -> torch.Tensor:
    """``dy @ w`` in SM90 1x128/128x128 FP8 (or exact BF16 fallback / emulate)."""
    eff = resolve_effective_fp8_mode(dy.device, mode)
    if eff == 0 or w.shape[0] % 16 != 0 or w.shape[1] % 16 != 0:
        return torch.matmul(dy, w)
    orig_shape = dy.shape
    dy2d = dy.reshape(-1, dy.shape[-1])
    if dy2d.is_cuda:
        out = load_blockwise_fp8_sm90_ops().fp8_mm_dgrad(dy2d, w, eff)
    else:
        dq, ds = quantize_1x128_eager(dy2d)
        wq, ws = quantize_128x128_eager(w, transpose_out=True)
        out = _fp8_mm_eager(
            dequantize_1x128_eager(dq, ds, dy2d.shape[0]), dequantize_128x128_eager(wq, ws).t(), dy.dtype
        )
    return out.view(*orig_shape[:-1], w.shape[1])


def fp8_mm_wgrad(
    dy: torch.Tensor,
    x: torch.Tensor,
    *,
    mode: BlockwiseFP8Mode = "native",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``dy.T @ x`` in SM90 1x128/1x128 FP8 (or exact BF16 fallback / emulate)."""
    dtype = out_dtype or dy.dtype
    eff = resolve_effective_fp8_mode(dy.device, mode)
    dy2d = dy.reshape(-1, dy.shape[-1])
    x2d = x.reshape(-1, x.shape[-1])
    if eff == 0 or dy2d.shape[1] % 16 != 0 or x2d.shape[1] % 16 != 0:
        return torch.mm(dy2d.t(), x2d).to(dtype)
    if dy2d.is_cuda:
        return load_blockwise_fp8_sm90_ops().fp8_mm_wgrad(dy2d, x2d, eff, dtype == torch.float32)
    dq, ds = quantize_1x128_t_eager(dy2d)
    xq, xs = quantize_1x128_t_eager(x2d)
    a_f32 = dequantize_1x128_eager(dq, ds, dy2d.shape[1])
    b_f32 = dequantize_1x128_eager(xq, xs, x2d.shape[1])
    return _fp8_mm_eager(a_f32, b_f32.t(), dtype)


def fp8_grouped_mm_fwd(
    a: torch.Tensor,
    w_ekn: torch.Tensor,
    offs: torch.Tensor,
    *,
    offs_cpu: torch.Tensor | None = None,
    mode: BlockwiseFP8Mode = "native",
    use_grouped_mm_bf16: bool = True,
) -> torch.Tensor:
    """Grouped ``a_e @ w_ekn[e]`` in SM90 1x128/128x128 FP8 (or exact BF16 fallback / emulate)."""
    eff = resolve_effective_fp8_mode(a.device, mode)
    if a.is_cuda:
        return load_blockwise_fp8_sm90_ops().fp8_grouped_mm_fwd(
            a, w_ekn, offs.to(torch.int32), offs_cpu, eff, use_grouped_mm_bf16
        )
    ends = (offs_cpu if offs_cpu is not None else offs).tolist()
    out = torch.empty((a.shape[0], w_ekn.shape[2]), device=a.device, dtype=a.dtype)
    prev = 0
    for e_idx, cur in enumerate(ends):
        if cur > prev:
            w_nk = w_ekn[e_idx].t().contiguous()
            out[prev:cur] = fp8_mm_fwd(a[prev:cur], w_nk, mode=mode)
        prev = cur
    return out


def fp8_grouped_mm_dgrad(
    dy: torch.Tensor,
    w_ekn: torch.Tensor,
    offs: torch.Tensor,
    *,
    offs_cpu: torch.Tensor | None = None,
    mode: BlockwiseFP8Mode = "native",
    use_grouped_mm_bf16: bool = True,
) -> torch.Tensor:
    """Grouped ``dy_e @ w_ekn[e].T`` in SM90 1x128/128x128 FP8 (or exact BF16 fallback / emulate)."""
    eff = resolve_effective_fp8_mode(dy.device, mode)
    if dy.is_cuda:
        return load_blockwise_fp8_sm90_ops().fp8_grouped_mm_dgrad(
            dy, w_ekn, offs.to(torch.int32), offs_cpu, eff, use_grouped_mm_bf16
        )
    ends = (offs_cpu if offs_cpu is not None else offs).tolist()
    out = torch.empty((dy.shape[0], w_ekn.shape[1]), device=dy.device, dtype=dy.dtype)
    prev = 0
    for e_idx, cur in enumerate(ends):
        if cur > prev:
            w_nk = w_ekn[e_idx].t().contiguous()
            out[prev:cur] = fp8_mm_dgrad(dy[prev:cur], w_nk, mode=mode)
        prev = cur
    return out


def fp8_grouped_mm_wgrad(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    *,
    offs_cpu: torch.Tensor | None = None,
    num_experts: int | None = None,
    mode: BlockwiseFP8Mode = "native",
    use_grouped_mm_bf16: bool = True,
) -> torch.Tensor:
    """Grouped ``a_e.T @ b_e`` -> ``[E, K, N]`` in SM90 1x128/1x128 FP8 (or exact BF16 fallback / emulate)."""
    e_cnt = int(num_experts if num_experts is not None else offs.numel())
    eff = resolve_effective_fp8_mode(a.device, mode)
    if a.is_cuda:
        return load_blockwise_fp8_sm90_ops().fp8_grouped_mm_wgrad(
            a, b, offs.to(torch.int32), offs_cpu, e_cnt, eff, use_grouped_mm_bf16
        )
    ends = (offs_cpu if offs_cpu is not None else offs).tolist()
    out = torch.zeros((e_cnt, a.shape[1], b.shape[1]), device=a.device, dtype=a.dtype)
    prev = 0
    for e_idx, cur in enumerate(ends):
        if cur > prev:
            out[e_idx] = fp8_mm_wgrad(a[prev:cur], b[prev:cur], mode=mode)
        prev = cur
    return out


class _BlockwiseFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, mode: BlockwiseFP8Mode):
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.mode = mode
        out = fp8_mm_fwd(x, weight, mode=mode)
        return out if bias is None else out + bias

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        dx = fp8_mm_dgrad(grad_out, weight, mode=ctx.mode) if ctx.needs_input_grad[0] else None
        dw = fp8_mm_wgrad(grad_out, x, mode=ctx.mode) if ctx.needs_input_grad[1] else None
        db = (
            grad_out.reshape(-1, grad_out.shape[-1]).sum(0).to(weight.dtype)
            if (ctx.has_bias and ctx.needs_input_grad[2])
            else None
        )
        return dx, dw, db, None


def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    mode: BlockwiseFP8Mode = "native",
) -> torch.Tensor:
    """Autograd-enabled 2D linear in SM90 1x128/128x128 FP8 (fwd, dgrad, wgrad) with exact BF16 fallback."""
    if mode == "off" or resolve_effective_fp8_mode(x.device, mode) == 0:
        return F.linear(x, weight, bias)
    return _BlockwiseFP8LinearFn.apply(x, weight, bias, mode)


class _BlockwiseFP8GroupedMMFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        w_ekn: torch.Tensor,
        offs: torch.Tensor,
        offs_cpu: torch.Tensor | None,
        mode: BlockwiseFP8Mode,
        use_grouped_mm_bf16: bool,
    ):
        ctx.save_for_backward(a, w_ekn, offs)
        ctx.offs_cpu = offs_cpu
        ctx.mode = mode
        ctx.use_grouped_mm_bf16 = use_grouped_mm_bf16
        return fp8_grouped_mm_fwd(
            a, w_ekn, offs, offs_cpu=offs_cpu, mode=mode, use_grouped_mm_bf16=use_grouped_mm_bf16
        )

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, w_ekn, offs = ctx.saved_tensors
        da = (
            fp8_grouped_mm_dgrad(
                grad_out,
                w_ekn,
                offs,
                offs_cpu=ctx.offs_cpu,
                mode=ctx.mode,
                use_grouped_mm_bf16=ctx.use_grouped_mm_bf16,
            )
            if ctx.needs_input_grad[0]
            else None
        )
        dw = (
            fp8_grouped_mm_wgrad(
                a,
                grad_out,
                offs,
                offs_cpu=ctx.offs_cpu,
                num_experts=w_ekn.shape[0],
                mode=ctx.mode,
                use_grouped_mm_bf16=ctx.use_grouped_mm_bf16,
            )
            if ctx.needs_input_grad[1]
            else None
        )
        return da, dw, None, None, None, None


def fp8_grouped_mm(
    a: torch.Tensor,
    w_ekn: torch.Tensor,
    offs: torch.Tensor,
    *,
    offs_cpu: torch.Tensor | None = None,
    mode: BlockwiseFP8Mode = "native",
    use_grouped_mm_bf16: bool = True,
) -> torch.Tensor:
    """Autograd-enabled 3D grouped MoE GEMM in SM90 1x128/128x128 FP8 (fwd, dgrad, wgrad)."""
    return _BlockwiseFP8GroupedMMFn.apply(a, w_ekn, offs, offs_cpu, mode, use_grouped_mm_bf16)


# ============================================================================
# Shared LM-Head: Exact BF16 Forward Logits + Liger Softcapped CE + SM90 FP8 dgrad/wgrad
# ============================================================================


class _FP8FusedLinearCEFn(torch.autograd.Function):
    """Exact BF16 forward logits and Liger CE (0% step-1 drift), with SM90 1x128/128x128 FP8 d_input & d_weight."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        ignore_index: int,
        reduction: str,
        softcap: float | None,
        accum_dtype: torch.dtype | None,
        chunk_mem_const: int,
        eff_mode: int,
        compute_grads: bool,
    ):
        device = hidden.device
        bt, h_dim = hidden.shape
        v_dim = weight.shape[0]
        need_x = compute_grads and hidden.requires_grad
        need_w = compute_grads and weight.requires_grad
        need_grads = need_x or need_w

        triton, liger_flce = _load_liger_ce_and_triton()
        inc_factor = triton.cdiv(v_dim, chunk_mem_const * h_dim)
        chunk_size = min(triton.next_power_of_2(triton.cdiv(bt, inc_factor)), bt) if bt > 0 else 1
        num_chunks = triton.cdiv(bt, chunk_size) if bt > 0 else 0

        loss_1d = torch.zeros(bt, dtype=torch.float32, device=device)
        predicted = torch.full((bt,), -1, dtype=torch.int64, device=device)
        grad_input = torch.zeros_like(hidden) if need_x else None
        dw_dtype = weight.dtype if accum_dtype is None else accum_dtype
        grad_weight = torch.zeros(weight.shape, dtype=dw_dtype, device=device) if need_w else None

        total_n_non_ignore = int((target != ignore_index).sum().item()) if bt > 0 else 0
        if total_n_non_ignore == 0:
            loss = loss_1d.sum()
            ctx.save_for_backward(grad_input, grad_weight)
            ctx.mark_non_differentiable(predicted)
            return loss, predicted

        ext = load_blockwise_fp8_sm90_ops()
        # Quantize lm_head.weight ONCE for d_input across all chunks; freed immediately after the loop.
        w_q_kn, w_s_bwd = ext.quantize_128x128_2d(weight, True) if need_x else (None, None)
        logits_buf = torch.empty((chunk_size, v_dim), dtype=hidden.dtype, device=device)
        block_size = min(liger_flce.MAX_FUSED_SIZE, triton.next_power_of_2(v_dim))
        w_t = weight.t()

        for chunk_id in range(num_chunks):
            start_idx = chunk_id * chunk_size
            end_idx = min((chunk_id + 1) * chunk_size, bt)
            n_c = end_idx - start_idx
            h_chunk = hidden[start_idx:end_idx]
            if h_chunk.stride(-1) != 1:
                h_chunk = h_chunk.contiguous()
            t_chunk = target[start_idx:end_idx].contiguous()

            # 1. Exact BF16 forward logits -> 0.00% step-1 loss drift from LM head.
            logits_chunk = logits_buf[:n_c]
            torch.mm(h_chunk, w_t, out=logits_chunk)

            # 2. Liger exact softcapped CE kernel (writes grad_logits in-place into logits_chunk).
            loss_slice = loss_1d[start_idx:end_idx]
            pred_slice = predicted[start_idx:end_idx]
            liger_flce.liger_cross_entropy_kernel[(n_c,)](
                X_ptr=logits_chunk,
                X_stride=logits_chunk.stride(-2),
                Y_ptr=t_chunk,
                Y_stride=t_chunk.stride(-1),
                weight_ptr=None,
                loss_ptr=loss_slice,
                z_loss_ptr=None,
                loss_stride=loss_slice.stride(-1),
                token_accuracy_ptr=None,
                token_accuracy_stride=0,
                predicted_tokens_ptr=pred_slice,
                predicted_tokens_stride=pred_slice.stride(-1),
                n_cols=v_dim,
                n_non_ignore=total_n_non_ignore,
                sum_non_ignore_weight=total_n_non_ignore,
                weight_sum=0.0,
                ignore_index=ignore_index,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction=reduction,
                softcap=softcap,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False,
                RETURN_PREDICTED_TOKENS=True,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=softcap is not None,
                HAS_GRADIENTS=need_grads,
                BLOCK_SIZE=block_size,
                num_warps=32,
            )

            # 3. SM90 1x128/128x128 FP8 d_input and 1x128/1x128 FP8 d_weight.
            if need_x:
                assert grad_input is not None and w_q_kn is not None and w_s_bwd is not None
                grad_input[start_idx:end_idx] = ext.fp8_mm_dgrad_prequant_w(logits_chunk, w_q_kn, w_s_bwd, eff_mode)
            if need_w:
                assert grad_weight is not None
                dw_chunk = ext.fp8_mm_wgrad(logits_chunk, h_chunk, eff_mode, dw_dtype == torch.float32)
                if chunk_id == 0:
                    grad_weight.copy_(dw_chunk)
                else:
                    grad_weight.add_(dw_chunk)
                del dw_chunk

        del logits_buf, w_q_kn, w_s_bwd
        if grad_weight is not None and grad_weight.dtype != weight.dtype:
            grad_weight = grad_weight.to(weight.dtype)

        loss = loss_1d.sum()
        ctx.save_for_backward(grad_input, grad_weight)
        ctx.mark_non_differentiable(predicted)
        return loss, predicted

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_pred):
        grad_input, grad_weight = ctx.saved_tensors
        scale = grad_loss.detach()
        if grad_input is not None:
            grad_input.mul_(scale)
        if grad_weight is not None:
            grad_weight.mul_(scale)
        return grad_input, grad_weight, None, None, None, None, None, None, None, None


def fp8_fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduction: str = "sum",
    softcap: float | None = None,
    accum_dtype: torch.dtype | None = None,
    chunk_mem_const: int = 1,
    mode: BlockwiseFP8Mode = "native",
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Exact-BF16-logits + SM90-FP8-backward chunked CE; returns ``None`` when caller should use BF16 Liger."""
    if mode == "off" or bias is not None or not hidden.is_cuda:
        return None
    if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if reduction not in ("sum", "mean"):
        return None
    if weight.shape[0] % 16 != 0 or weight.shape[1] % 16 != 0 or hidden.shape[0] == 0:
        return None
    eff = resolve_effective_fp8_mode(hidden.device, mode)
    if eff == 0:
        return None
    compute_grads = torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)
    return _FP8FusedLinearCEFn.apply(
        hidden,
        weight,
        target,
        ignore_index,
        reduction,
        softcap,
        accum_dtype,
        chunk_mem_const,
        eff,
        compute_grads,
    )
