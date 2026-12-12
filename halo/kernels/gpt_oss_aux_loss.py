"""Register-resident multi-layer router auxiliary load-balancing loss CUDA kernels for GptOss.
Gated behind ``HALO_GPTOSS_FUSED_AUX_LOSS`` (default off = exact base behavior)."""

from __future__ import annotations

from halo.env import env_flag

GPTOSS_FUSED_AUX_LOSS_ENV = "HALO_GPTOSS_FUSED_AUX_LOSS"


def gptoss_fused_aux_loss_enabled() -> bool:
    """Whether the fused multi-layer GptOss aux-loss seam (including Liger ``lce_forward`` and batched MoE metrics)
    is active (default off)."""
    return env_flag(GPTOSS_FUSED_AUX_LOSS_ENV, False)


AUX_LOSS_V2_CUDA_SRC = r"""
// ============================================================================
// 8. Register-Resident Multi-Layer Router Aux Loss V2 (HALO_GPTOSS_FUSED_AUX_LOSS=1)
// ============================================================================

enum AuxMaskKind : int32_t {
    AUX_MASK_NONE = 0,
    AUX_MASK_I64 = 1,
    AUX_MASK_I32 = 2,
    AUX_MASK_U8 = 3,
    AUX_MASK_I8 = 4,
    AUX_MASK_F32 = 5,
    AUX_MASK_BF16 = 6,
};

__device__ __forceinline__ float aux_v2_load_mask(const void* ptr, int32_t kind, int64_t tok) {
    switch (kind) {
        case AUX_MASK_I64: return static_cast<float>(reinterpret_cast<const int64_t*>(ptr)[tok]);
        case AUX_MASK_I32: return static_cast<float>(reinterpret_cast<const int32_t*>(ptr)[tok]);
        case AUX_MASK_U8:  return static_cast<float>(reinterpret_cast<const uint8_t*>(ptr)[tok]);
        case AUX_MASK_I8:  return static_cast<float>(reinterpret_cast<const int8_t*>(ptr)[tok]);
        case AUX_MASK_F32: return reinterpret_cast<const float*>(ptr)[tok];
        case AUX_MASK_BF16: return bf16_to_f(reinterpret_cast<const __nv_bfloat16*>(ptr)[tok]);
        default: return 1.0f;
    }
}

// Register-resident E <= 32 forward kernel: 1 lane per expert, 0 shared-memory atomics in token loop.
template <typename GateT, bool HasMask>
__global__ void aux_loss_v2_accum_e32_kernel(
    ConstPtrTable gate_ptrs,
    const void* __restrict__ mask_ptr,
    int32_t mask_kind,
    float* __restrict__ masked_layer_counts,
    float* __restrict__ raw_layer_counts,
    float* __restrict__ global_probs,
    float* __restrict__ total_rows_out,
    int64_t T,
    int32_t E,
    int32_t K
) {
    __shared__ float s_prob[8][32];
    __shared__ float s_mcount[8][32];
    __shared__ float s_rcount[8][32];
    __shared__ float s_rows[8];

    const int32_t layer = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool active = (lane < E);

    const GateT* g_base = reinterpret_cast<const GateT*>(gate_ptrs.ptrs[layer]);
    const int64_t total_warps = static_cast<int64_t>(gridDim.y) * 8;
    const int64_t warp_global = static_cast<int64_t>(blockIdx.y) * 8 + wid;

    float reg_prob = 0.0f;
    float reg_mcount = 0.0f;
    float reg_rcount = 0.0f;
    float local_rows = 0.0f;
    const bool all_selected = (K >= E);

    for (int64_t tok = warp_global; tok < T; tok += total_warps) {
        const float m = HasMask ? aux_v2_load_mask(mask_ptr, mask_kind, tok) : 1.0f;
        local_rows += m;

        const GateT* row = g_base + tok * E;
        const float v = active ? load_weight(row, lane) : -1e38f;

        float max_v = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffffu, max_v, off));
        }

        const float ex = active ? expf(v - max_v) : 0.0f;
        const float sum_exp = warp_reduce_sum(ex);
        float p = active ? (ex * (1.0f / sum_exp)) : 0.0f;
        if constexpr (std::is_same<GateT, __nv_bfloat16>::value) {
            if (active) {
                p = bf16_to_f(f_to_bf16(p));
            }
        }
        if (active) {
            reg_prob += p * m;
        }

        if (all_selected) {
            if (active) {
                reg_mcount += m;
                reg_rcount += 1.0f;
            }
        } else {
            float rem = active ? p : -2.0f;
            for (int k = 0; k < K; ++k) {
                float best_v = rem;
                int best_e = active ? lane : E;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                    const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                    if (ov > best_v || (ov == best_v && oe < best_e)) {
                        best_v = ov;
                        best_e = oe;
                    }
                }
                if (best_v > -1.5f && lane == best_e) {
                    reg_mcount += m;
                    reg_rcount += 1.0f;
                    rem = -2.0f;
                }
            }
        }
    }

    s_prob[wid][lane] = reg_prob;
    s_mcount[wid][lane] = reg_mcount;
    s_rcount[wid][lane] = reg_rcount;
    if (lane == 0) {
        s_rows[wid] = local_rows;
    }
    __syncthreads();

    if (wid == 0) {
        if (active) {
            float sp = 0.0f;
            float sm = 0.0f;
            float sr = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sp += s_prob[w][lane];
                sm += s_mcount[w][lane];
                sr += s_rcount[w][lane];
            }
            if (gridDim.y == 1) {
                raw_layer_counts[layer * E + lane] = sr;
                if constexpr (HasMask) {
                    masked_layer_counts[layer * E + lane] = sm;
                }
            } else {
                atomicAdd(&raw_layer_counts[layer * E + lane], sr);
                if constexpr (HasMask) {
                    atomicAdd(&masked_layer_counts[layer * E + lane], sm);
                }
            }
            atomicAdd(&global_probs[lane], sp);
        }
        if constexpr (HasMask) {
            if (lane == 0) {
                float rsum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    rsum += s_rows[w];
                }
                atomicAdd(total_rows_out, rsum);
            }
        }
    }
}

__global__ void aux_loss_v2_finalize_kernel(
    const float* __restrict__ masked_layer_counts,
    const float* __restrict__ global_probs,
    const float* __restrict__ total_rows_ptr,
    float fixed_total_rows,
    float* __restrict__ loss_out,
    float* __restrict__ grad_coeff_out,
    int32_t L,
    int32_t E
) {
    __shared__ float s_partial[32];
    const int tid = threadIdx.x;
    const float total_rows = (total_rows_ptr != nullptr) ? *total_rows_ptr : fixed_total_rows;
    const float inv_rows = (total_rows > 0.0f) ? (1.0f / total_rows) : 0.0f;

    float term = 0.0f;
    for (int e = tid; e < E; e += blockDim.x) {
        float c_sum = 0.0f;
        for (int l = 0; l < L; ++l) {
            c_sum += masked_layer_counts[l * E + e];
        }
        const float tokens_per_e = c_sum * inv_rows;
        const float prob_per_e = global_probs[e] * inv_rows;
        term += tokens_per_e * prob_per_e;
        grad_coeff_out[e] = static_cast<float>(E) * tokens_per_e * inv_rows;
    }
    const float sum_term = block_reduce_sum(term, s_partial);
    if (tid == 0) {
        *loss_out = sum_term * static_cast<float>(E);
    }
}

// Zero-smem E <= 32 backward kernel: writes into one contiguous [L, T, E] buffer and matches PyTorch
// routing_weights.float() backward bf16 quantization.
template <typename GateT, bool HasMask>
__global__ void aux_loss_v2_bwd_e32_kernel(
    ConstPtrTable gate_ptrs,
    GateT* __restrict__ dg_base,
    const float* __restrict__ grad_coeff,
    const void* __restrict__ grad_out_ptr,
    bool grad_out_bf16,
    const void* __restrict__ mask_ptr,
    int32_t mask_kind,
    int64_t T,
    int32_t E
) {
    const int32_t layer = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool active = (lane < E);

    const float g_out = grad_out_bf16
        ? bf16_to_f(*reinterpret_cast<const __nv_bfloat16*>(grad_out_ptr))
        : *reinterpret_cast<const float*>(grad_out_ptr);
    const float raw_coeff = active ? (grad_coeff[lane] * g_out) : 0.0f;
    float unmasked_coeff = raw_coeff;
    if constexpr (std::is_same<GateT, __nv_bfloat16>::value) {
        if (active) {
            unmasked_coeff = bf16_to_f(f_to_bf16(raw_coeff));
        }
    }

    const GateT* g_base = reinterpret_cast<const GateT*>(gate_ptrs.ptrs[layer]);
    GateT* dg_layer = dg_base + static_cast<int64_t>(layer) * T * E;
    const int64_t total_warps = static_cast<int64_t>(gridDim.y) * 8;
    const int64_t warp_global = static_cast<int64_t>(blockIdx.y) * 8 + wid;

    for (int64_t tok = warp_global; tok < T; tok += total_warps) {
        const float m = HasMask ? aux_v2_load_mask(mask_ptr, mask_kind, tok) : 1.0f;
        GateT* drow = dg_layer + tok * E;
        if constexpr (HasMask) {
            if (m == 0.0f) {
                if (active) {
                    store_weight(drow, lane, 0.0f);
                }
                continue;
            }
        }

        const GateT* row = g_base + tok * E;
        const float v = active ? load_weight(row, lane) : -1e38f;
        float max_v = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffffu, max_v, off));
        }

        const float ex = active ? expf(v - max_v) : 0.0f;
        const float sum_exp = warp_reduce_sum(ex);
        float p = active ? (ex * (1.0f / sum_exp)) : 0.0f;
        if constexpr (std::is_same<GateT, __nv_bfloat16>::value) {
            if (active) {
                p = bf16_to_f(f_to_bf16(p));
            }
        }

        float c_e = 0.0f;
        if (active) {
            if constexpr (std::is_same<GateT, __nv_bfloat16>::value) {
                c_e = HasMask ? bf16_to_f(f_to_bf16(raw_coeff * m)) : unmasked_coeff;
            } else {
                c_e = HasMask ? (raw_coeff * m) : unmasked_coeff;
            }
        }
        const float dot = warp_reduce_sum(p * c_e);
        if (active) {
            store_weight(drow, lane, p * (c_e - dot));
        }
    }
}

inline std::tuple<at::Tensor, const void*, int32_t> resolve_aux_v2_mask(
    const std::optional<at::Tensor>& attention_mask,
    const at::Device& device,
    int64_t T
) {
    if (!attention_mask.has_value() || !attention_mask->defined()) {
        return {at::Tensor(), nullptr, AUX_MASK_NONE};
    }
    at::Tensor m = attention_mask->reshape({-1});
    TORCH_CHECK(m.numel() == T, "aux_loss_v2 attention_mask numel mismatch");
    if (m.device() != device) {
        m = m.to(device);
    }
    int32_t kind = AUX_MASK_F32;
    switch (m.scalar_type()) {
        case at::kLong: kind = AUX_MASK_I64; break;
        case at::kInt: kind = AUX_MASK_I32; break;
        case at::kBool:
        case at::kByte: kind = AUX_MASK_U8; break;
        case at::kChar: kind = AUX_MASK_I8; break;
        case at::kFloat: kind = AUX_MASK_F32; break;
        case at::kBFloat16: kind = AUX_MASK_BF16; break;
        default:
            m = m.to(at::kFloat);
            kind = AUX_MASK_F32;
            break;
    }
    if (!m.is_contiguous()) {
        m = m.contiguous();
    }
    return {m, m.data_ptr(), kind};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> aux_loss_v2_fwd(
    const std::vector<at::Tensor>& gate_logits,
    const std::optional<at::Tensor>& attention_mask,
    int64_t num_experts,
    int64_t top_k
) {
    const int32_t L = static_cast<int32_t>(gate_logits.size());
    TORCH_CHECK(L > 0, "aux_loss_v2_fwd requires non-empty gate_logits");
    TORCH_CHECK(num_experts > 0 && num_experts <= 512, "aux_loss_v2_fwd supports 1 <= num_experts <= 512");
    const auto device = gate_logits[0].device();
    c10::cuda::CUDAGuard device_guard(device);

    const int64_t T = gate_logits[0].size(0);
    const int32_t E = static_cast<int32_t>(num_experts);
    const int32_t K = static_cast<int32_t>(top_k);
    const auto f32_opts = gate_logits[0].options().dtype(at::kFloat);

    if (T == 0) {
        return {at::zeros({}, f32_opts), at::zeros({E}, f32_opts), at::zeros({L, E}, f32_opts)};
    }

    std::vector<at::Tensor> contig;
    contig.reserve(L);
    for (int32_t l = 0; l < L; ++l) {
        contig.push_back(gate_logits[l].is_contiguous() ? gate_logits[l] : gate_logits[l].contiguous());
    }

    if (E > 32) {
        return aux_loss_fwd(contig, attention_mask, num_experts, top_k);
    }

    auto [mask_holder, mask_ptr, mask_kind] = resolve_aux_v2_mask(attention_mask, device, T);
    const bool has_mask = (mask_kind != AUX_MASK_NONE);

    // Single zeroed workspace for counts, global_probs, and (when masked) total_rows.
    const int64_t ws_elems = has_mask ? (2LL * L * E + E + 1) : (static_cast<int64_t>(L) * E + E);
    at::Tensor ws = at::zeros({ws_elems}, f32_opts);
    at::Tensor raw_counts = ws.narrow(0, 0, static_cast<int64_t>(L) * E).view({L, E});
    float* raw_ptr = ws.data_ptr<float>();
    float* masked_ptr = has_mask ? (raw_ptr + static_cast<int64_t>(L) * E) : raw_ptr;
    float* global_probs_ptr = has_mask ? (masked_ptr + static_cast<int64_t>(L) * E) : (raw_ptr + static_cast<int64_t>(L) * E);
    float* total_rows_ptr = has_mask ? (global_probs_ptr + E) : nullptr;

    at::Tensor loss = at::empty({}, f32_opts);
    at::Tensor grad_coeff = at::empty({E}, f32_opts);

    const int64_t target_by = std::max<int64_t>(1, (T + 255) / 256);
    const int64_t cap_by = std::max<int64_t>(1, std::min<int64_t>(32, 384 / std::max<int32_t>(1, L)));
    const int64_t blocks_y = std::min(cap_by, target_by);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool is_fp32 = (contig[0].scalar_type() == at::kFloat);

    for (int32_t l0 = 0; l0 < L; l0 += MAX_LAYERS_BATCH) {
        const int32_t chunk = std::min<int32_t>(MAX_LAYERS_BATCH, L - l0);
        ConstPtrTable table;
        for (int32_t i = 0; i < chunk; ++i) {
            table.ptrs[i] = contig[l0 + i].data_ptr();
        }
        dim3 grid(chunk, blocks_y);
        if (is_fp32) {
            if (has_mask) {
                aux_loss_v2_accum_e32_kernel<float, true><<<grid, 256, 0, stream>>>(
                    table, mask_ptr, mask_kind, masked_ptr + l0 * E, raw_ptr + l0 * E,
                    global_probs_ptr, total_rows_ptr, T, E, K);
            } else {
                aux_loss_v2_accum_e32_kernel<float, false><<<grid, 256, 0, stream>>>(
                    table, nullptr, AUX_MASK_NONE, masked_ptr + l0 * E, raw_ptr + l0 * E,
                    global_probs_ptr, nullptr, T, E, K);
            }
        } else {
            if (has_mask) {
                aux_loss_v2_accum_e32_kernel<__nv_bfloat16, true><<<grid, 256, 0, stream>>>(
                    table, mask_ptr, mask_kind, masked_ptr + l0 * E, raw_ptr + l0 * E,
                    global_probs_ptr, total_rows_ptr, T, E, K);
            } else {
                aux_loss_v2_accum_e32_kernel<__nv_bfloat16, false><<<grid, 256, 0, stream>>>(
                    table, nullptr, AUX_MASK_NONE, masked_ptr + l0 * E, raw_ptr + l0 * E,
                    global_probs_ptr, nullptr, T, E, K);
            }
        }
    }

    const float fixed_total_rows = static_cast<float>(L) * static_cast<float>(T);
    aux_loss_v2_finalize_kernel<<<1, 256, 0, stream>>>(
        masked_ptr, global_probs_ptr, total_rows_ptr, fixed_total_rows,
        loss.data_ptr<float>(), grad_coeff.data_ptr<float>(), L, E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {loss, grad_coeff, raw_counts};
}

std::vector<at::Tensor> aux_loss_v2_bwd(
    const at::Tensor& grad_out,
    const std::vector<at::Tensor>& gate_logits,
    const at::Tensor& grad_coeff,
    const std::optional<at::Tensor>& attention_mask
) {
    const int32_t L = static_cast<int32_t>(gate_logits.size());
    const auto device = gate_logits[0].device();
    c10::cuda::CUDAGuard device_guard(device);
    const int64_t T = gate_logits[0].size(0);
    const int32_t E = static_cast<int32_t>(gate_logits[0].size(1));

    if (T == 0) {
        at::Tensor empty_all = at::empty({L, 0, E}, gate_logits[0].options());
        return empty_all.unbind(0);
    }

    std::vector<at::Tensor> contig;
    contig.reserve(L);
    for (int32_t l = 0; l < L; ++l) {
        contig.push_back(gate_logits[l].is_contiguous() ? gate_logits[l] : gate_logits[l].contiguous());
    }

    if (E > 32) {
        return aux_loss_bwd(grad_out, contig, grad_coeff, attention_mask);
    }

    at::Tensor go_holder = grad_out;
    if (go_holder.device() != device) {
        go_holder = go_holder.to(device);
    }
    bool go_bf16 = false;
    if (go_holder.scalar_type() == at::kBFloat16) {
        go_bf16 = true;
    } else if (go_holder.scalar_type() != at::kFloat) {
        go_holder = go_holder.to(at::kFloat);
    }
    if (!go_holder.is_contiguous()) {
        go_holder = go_holder.contiguous();
    }

    auto [mask_holder, mask_ptr, mask_kind] = resolve_aux_v2_mask(attention_mask, device, T);
    const bool has_mask = (mask_kind != AUX_MASK_NONE);

    // Single contiguous [L, T, E] allocation returned as L zero-copy [T, E] views.
    at::Tensor dg_all = at::empty({L, T, E}, contig[0].options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool is_fp32 = (contig[0].scalar_type() == at::kFloat);

    for (int32_t l0 = 0; l0 < L; l0 += MAX_LAYERS_BATCH) {
        const int32_t chunk = std::min<int32_t>(MAX_LAYERS_BATCH, L - l0);
        ConstPtrTable g_table;
        for (int32_t i = 0; i < chunk; ++i) {
            g_table.ptrs[i] = contig[l0 + i].data_ptr();
        }
        const int64_t target_by = std::max<int64_t>(1, (T + 127) / 128);
        const int64_t cap_by = std::max<int64_t>(1, std::min<int64_t>(64, 512 / std::max<int32_t>(1, chunk)));
        const int64_t blocks_y = std::min(cap_by, target_by);
        dim3 grid(chunk, blocks_y);

        if (is_fp32) {
            float* dg_chunk = dg_all.data_ptr<float>() + static_cast<int64_t>(l0) * T * E;
            if (has_mask) {
                aux_loss_v2_bwd_e32_kernel<float, true><<<grid, 256, 0, stream>>>(
                    g_table, dg_chunk, grad_coeff.data_ptr<float>(), go_holder.data_ptr(), go_bf16,
                    mask_ptr, mask_kind, T, E);
            } else {
                aux_loss_v2_bwd_e32_kernel<float, false><<<grid, 256, 0, stream>>>(
                    g_table, dg_chunk, grad_coeff.data_ptr<float>(), go_holder.data_ptr(), go_bf16,
                    nullptr, AUX_MASK_NONE, T, E);
            }
        } else {
            __nv_bfloat16* dg_chunk = reinterpret_cast<__nv_bfloat16*>(dg_all.data_ptr())
                + static_cast<int64_t>(l0) * T * E;
            if (has_mask) {
                aux_loss_v2_bwd_e32_kernel<__nv_bfloat16, true><<<grid, 256, 0, stream>>>(
                    g_table, dg_chunk, grad_coeff.data_ptr<float>(), go_holder.data_ptr(), go_bf16,
                    mask_ptr, mask_kind, T, E);
            } else {
                aux_loss_v2_bwd_e32_kernel<__nv_bfloat16, false><<<grid, 256, 0, stream>>>(
                    g_table, dg_chunk, grad_coeff.data_ptr<float>(), go_holder.data_ptr(), go_bf16,
                    nullptr, AUX_MASK_NONE, T, E);
            }
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dg_all.unbind(0);
}
"""
