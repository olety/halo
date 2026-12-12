"""Opt-in fixed per-step CUDA kernels for GptOss (``HALO_GPTOSS_FIXED_STEP_FAST``): fused E<=32 router
top-k+softmax forward, warp-coalesced router backward, in-kernel checked MoE scan, and batched expert bincount."""

from __future__ import annotations

STEP_FAST_CUDA_SRC = r"""
// ============================================================================
// 9. Fixed Per-Step Launch Reduction Kernels (HALO_GPTOSS_FIXED_STEP_FAST=1)
// ============================================================================

static bool g_fixed_step_fast_enabled = false;

void set_fixed_step_fast_enabled(bool enabled) {
    g_fixed_step_fast_enabled = enabled;
}

bool get_fixed_step_fast_enabled() {
    return g_fixed_step_fast_enabled;
}

struct SlotLenTable {
    int64_t lens[MAX_LAYERS_BATCH];
};

// Warp-resident router top-k + softmax forward for E <= 32, K <= 8.
// Matches at::topk(logits, K, -1, true, true) + at::_softmax(top_vals, -1, false).to(kFloat) bit-for-bit.
template <typename ScalarT>
__global__ void router_topk_softmax_fwd_e32_kernel(
    const ScalarT* __restrict__ logits,
    float* __restrict__ weights_out,
    int64_t* __restrict__ experts_out,
    int64_t T,
    int32_t E,
    int32_t K
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t tok = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    if (tok >= T) return;

    const bool active = (lane < E);
    const ScalarT* row = logits + tok * E;
    const float val = active ? load_weight(row, lane) : -INFINITY;
    bool avail = active;

    float top_v[8];
    int32_t top_e[8];
    for (int32_t k = 0; k < K; ++k) {
        float best_v = avail ? val : -INFINITY;
        int32_t best_e = avail ? lane : E;
        int32_t best_a = avail ? 1 : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const int32_t oa = __shfl_xor_sync(0xffffffffu, best_a, off);
            if (oa && (!best_a || ov > best_v || (ov == best_v && oe < best_e))) {
                best_v = ov;
                best_e = oe;
                best_a = 1;
            }
        }
        top_v[k] = best_v;
        top_e[k] = best_e;
        if (lane == best_e) {
            avail = false;
        }
    }

    if (lane == 0) {
        const float max_v = top_v[0];
        float ex[8];
        float sum_exp = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            ex[k] = expf(top_v[k] - max_v);
            sum_exp += ex[k];
        }
        const float inv_sum = 1.0f / sum_exp;
        float* w_out = weights_out + tok * K;
        int64_t* e_out = experts_out + tok * K;
        for (int32_t k = 0; k < K; ++k) {
            float p = ex[k] * inv_sum;
            if constexpr (std::is_same<ScalarT, __nv_bfloat16>::value) {
                p = bf16_to_f(f_to_bf16(p));
            }
            w_out[k] = p;
            e_out[k] = static_cast<int64_t>(top_e[k]);
        }
    }
}

// Warp-coalesced multi-block router top-k softmax backward for E <= 32, K <= 8 (1 warp per token, 1 lane per expert).
template <typename ScalarT>
__global__ void router_topk_softmax_bwd_e32_kernel(
    const ScalarT* __restrict__ d_logits_in,
    const float* __restrict__ d_weights,
    const float* __restrict__ weights,
    const int64_t* __restrict__ experts,
    ScalarT* __restrict__ d_logits_out,
    int64_t T,
    int32_t E,
    int32_t K,
    bool has_d_logits
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t tok = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    if (tok >= T) return;

    const bool active = (lane < E);
    ScalarT* out_row = d_logits_out + tok * E;
    float val = (active && has_d_logits) ? load_weight(d_logits_in + tok * E, lane) : 0.0f;

    if (d_weights != nullptr) {
        const float* dw_row = d_weights + tok * K;
        const float* w_row = weights + tok * K;
        const int64_t* e_row = experts + tok * K;
        float dot = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            dot += w_row[k] * dw_row[k];
        }
        if (active) {
            for (int32_t k = 0; k < K; ++k) {
                if (e_row[k] == lane) {
                    const float dtv = w_row[k] * (dw_row[k] - dot);
                    if constexpr (std::is_same<ScalarT, __nv_bfloat16>::value) {
                        val = bf16_to_f(f_to_bf16(val + dtv));
                    } else {
                        val = val + dtv;
                    }
                }
            }
        }
    }

    if (active) {
        store_weight(out_row, lane, val);
    }
}

// Multi-block scan with in-kernel device assertion, removing the separate `ok` allocation and at::_assert_async launch.
__global__ void moe_sort_scan_checked_kernel(
    const int32_t* __restrict__ hist,
    int32_t* __restrict__ offs,
    int32_t* __restrict__ block_offsets,
    int64_t n_blocks,
    int32_t n_local,
    int64_t n_valid
) {
    extern __shared__ int32_t s_totals[];
    const int tid = threadIdx.x;
    for (int ex = tid; ex < n_local; ex += blockDim.x) {
        int32_t running = 0;
        for (int64_t b = 0; b < n_blocks; ++b) {
            const int32_t h = hist[b * n_local + ex];
            block_offsets[b * n_local + ex] = running;
            running += h;
        }
        s_totals[ex] = running;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t prefix = 0;
        for (int ex = 0; ex < n_local; ++ex) {
            const int32_t cnt = s_totals[ex];
            s_totals[ex] = prefix;
            prefix += cnt;
            offs[ex] = prefix;
        }
        CUDA_KERNEL_ASSERT(static_cast<int64_t>(prefix) == n_valid);
    }
    __syncthreads();

    for (int ex = tid; ex < n_local; ex += blockDim.x) {
        const int32_t base = s_totals[ex];
        for (int64_t b = 0; b < n_blocks; ++b) {
            block_offsets[b * n_local + ex] += base;
        }
    }
}

// Single-launch batched expert bincount across all L layers (1 block per layer).
__global__ void batched_expert_bincount_kernel(
    ConstPtrTable exp_ptrs,
    SlotLenTable slot_lens,
    float* __restrict__ counts_out,
    int32_t layer_offset,
    int32_t E
) {
    extern __shared__ int32_t s_hist[];
    const int tid = threadIdx.x;
    const int32_t local_l = blockIdx.x;

    for (int e = tid; e < E; e += blockDim.x) {
        s_hist[e] = 0;
    }
    __syncthreads();

    const int64_t* ptr = reinterpret_cast<const int64_t*>(exp_ptrs.ptrs[local_l]);
    const int64_t n_slots = slot_lens.lens[local_l];
    for (int64_t idx = tid; idx < n_slots; idx += blockDim.x) {
        const int64_t e = ptr[idx];
        if (e >= 0 && e < E) {
            atomicAdd(&s_hist[e], 1);
        }
    }
    __syncthreads();

    float* out_row = counts_out + static_cast<int64_t>(layer_offset + local_l) * E;
    for (int e = tid; e < E; e += blockDim.x) {
        out_row[e] = static_cast<float>(s_hist[e]);
    }
}

at::Tensor batched_expert_bincount(
    const std::vector<at::Tensor>& experts_list,
    int64_t num_experts
) {
    TORCH_CHECK(!experts_list.empty(), "batched_expert_bincount requires at least one layer");
    TORCH_CHECK(num_experts > 0 && num_experts <= 512, "num_experts must be in [1, 512]");
    const int64_t L = static_cast<int64_t>(experts_list.size());
    const at::Tensor& first = experts_list[0];
    c10::cuda::CUDAGuard device_guard(first.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    at::Tensor counts = at::empty({L, num_experts}, first.options().dtype(at::kFloat));
    std::vector<at::Tensor> keep_alive;
    keep_alive.reserve(L);

    const size_t smem_bytes = static_cast<size_t>(num_experts) * sizeof(int32_t);
    for (int64_t start = 0; start < L; start += MAX_LAYERS_BATCH) {
        const int32_t chunk = static_cast<int32_t>(std::min<int64_t>(MAX_LAYERS_BATCH, L - start));
        ConstPtrTable ptrs{};
        SlotLenTable lens{};
        for (int32_t i = 0; i < chunk; ++i) {
            at::Tensor t = experts_list[start + i];
            if (!t.is_contiguous() || t.scalar_type() != at::kLong) {
                t = t.to(at::kLong).contiguous();
            }
            ptrs.ptrs[i] = t.data_ptr<int64_t>();
            lens.lens[i] = t.numel();
            keep_alive.push_back(std::move(t));
        }
        batched_expert_bincount_kernel<<<chunk, 256, smem_bytes, stream>>>(
            ptrs, lens, counts.data_ptr<float>(), static_cast<int32_t>(start), static_cast<int32_t>(num_experts));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return counts;
}
"""
