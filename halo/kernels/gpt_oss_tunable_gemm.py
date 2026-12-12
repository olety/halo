"""Runtime cuBLASLt 2D and grouped GEMM autotuner compiled into GptOss's fused C++/CUDA block.

Gated behind ``HALO_GPTOSS_TUNABLE_GEMM`` (off by default); zero shipped tables, zero host-device sync on the hot
path, persistent per-stream workspace reuse, and an interleaved A/B zero-regression guard."""

from __future__ import annotations

from halo.env import env_flag

GPTOSS_TUNABLE_GEMM_ENV = "HALO_GPTOSS_TUNABLE_GEMM"

# Minimum static K/N width eligible for runtime cuBLASLt tuning (skips tiny MoE routers, preserving bit-exact routing).
MIN_TUNABLE_GEMM_DIM = 128

# Geometric-midpoint dynamic-M bucket upper bounds so power-of-2 sequence lengths (64..32768) sit at bucket centers
# and +/-40% expert routing imbalance never triggers a mid-run re-tune.
DYNAMIC_DIM_BUCKETS: tuple[int, ...] = (45, 90, 181, 362, 724, 1448, 2896, 5792, 11585, 23170, 46340)


def gptoss_tunable_gemm_enabled() -> bool:
    """Whether per-shape cuBLASLt GEMM tuning inside ``gpt_oss_block`` is active (default off)."""
    return env_flag(GPTOSS_TUNABLE_GEMM_ENV, False)


def bucket_dynamic_dim(size: int) -> int:
    """Quantize a dynamic routed token count into geometric-midpoint buckets."""
    for bound in DYNAMIC_DIM_BUCKETS:
        if size <= bound:
            return bound
    return 65536


TUNABLE_GEMM_CUDA_SRC = r"""
// ============================================================================
// I-197: Per-Shape Runtime cuBLASLt GEMM Autotuner inside gpt_oss_block
// Gated behind HALO_GPTOSS_TUNABLE_GEMM=1 (default off: zero overhead when off)
// ============================================================================
#include <cublasLt.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace {

static bool g_tunable_gemm_enabled = false;

void set_tunable_gemm_enabled(bool enabled) {
    g_tunable_gemm_enabled = enabled;
}

bool get_tunable_gemm_enabled() {
    return g_tunable_gemm_enabled;
}

constexpr int64_t kMinTunableDim = 128;
constexpr size_t kMaxTuneWorkspaceBytes = static_cast<size_t>(32) * 1024 * 1024;
constexpr size_t kMidTuneWorkspaceBytes = static_cast<size_t>(8) * 1024 * 1024;
constexpr size_t kMinTuneWorkspaceBytes = static_cast<size_t>(4) * 1024 * 1024;
constexpr float kMinGainRatio = 0.995f;

constexpr int kGemmModeTorchDefault = 0;
constexpr int kGemmModeCublasLtExact = 1;
constexpr int kGemmModeCublasLtUnfusedBgrad = 2;

constexpr int kGrpModeTorchDefault = 0;
constexpr int kGrpModeCublasLtGrouped = 1;
constexpr int kGrpModeCublasLtLoop2D = 2;

inline int64_t tg_bucket_dim(int64_t v) {
    static constexpr int64_t kBounds[] = {
        45, 90, 181, 362, 724, 1448, 2896, 5792, 11585, 23170, 46340
    };
    for (int64_t b : kBounds) {
        if (v <= b) return b;
    }
    return 65536;
}

inline int tg_get_cc_major(int dev) {
    static std::unordered_map<int, int> cc_map;
    auto it = cc_map.find(dev);
    if (it != cc_map.end()) return it->second;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cc_map.emplace(dev, major);
    return major;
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

static std::mutex g_tg_mutex;
static std::unordered_map<WorkspaceKey, at::Tensor, WorkspaceKeyHash> g_tg_workspaces;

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

struct Gemm2DKey {
    int device;
    int64_t m_key, k_key, n;
    int op_a, op_b;
    int epilogue;
    int beta_flag;
    int dynamic_m;

    bool operator==(const Gemm2DKey& o) const {
        return device == o.device && m_key == o.m_key && k_key == o.k_key && n == o.n &&
               op_a == o.op_a && op_b == o.op_b && epilogue == o.epilogue &&
               beta_flag == o.beta_flag && dynamic_m == o.dynamic_m;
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
        mix(static_cast<uint64_t>(x.epilogue));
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
        cap = std::max(E, 16);
        auto opts_i64 = at::TensorOptions().dtype(at::kLong).device(at::kCUDA, dev);
        auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, dev);
        for (int i = 0; i < kSlots; ++i) {
            ptrs[i] = at::empty({3 * cap}, opts_i64);
            dims[i] = at::empty({9 * cap}, opts_i32);
        }
    }
};

static std::unordered_map<Gemm2DKey, Plan2D, Gemm2DKeyHash> g_tg_plan2d_cache;
static std::unordered_map<GroupedKey, GroupedPlan, GroupedKeyHash> g_tg_grouped_cache;
static std::unordered_map<int, GroupedScratchRing> g_tg_grouped_scratch;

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
    int op_a, int op_b, int epilogue,
    const void* bias_ptr,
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

    if (epilogue == 1 || epilogue == 2 || epilogue == 3) {
        cublasLtEpilogue_t epi =
            (epilogue == 1) ? CUBLASLT_EPILOGUE_BIAS :
            (epilogue == 2) ? CUBLASLT_EPILOGUE_BGRADB :
                              CUBLASLT_EPILOGUE_BGRADA;
        cudaDataType_t bdt = CUDA_R_16BF;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt));
    }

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
    int op_a, int op_b, int epilogue, float beta,
    const std::optional<at::Tensor>& bias_opt,
    const at::Tensor& c_in,
    at::Tensor& out,
    at::Tensor& bgrad_out
) {
    at::Tensor left = op_b ? lt_b.t() : lt_b;
    at::Tensor right = op_a ? lt_a.t() : lt_a;
    if (epilogue == 1 && bias_opt.has_value() && bias_opt->defined()) {
        at::addmm_out(out, *bias_opt, left, right);
    } else if (beta != 0.0f) {
        at::addmm_out(out, c_in, left, right, beta, 1.0f);
    } else {
        at::mm_out(out, left, right);
        if (epilogue == 2) {
            at::sum_out(bgrad_out, lt_b, at::IntArrayRef{0}, false);
        } else if (epilogue == 3) {
            at::sum_out(bgrad_out, lt_a, at::IntArrayRef{0}, false);
        }
    }
}

struct TgEventPair {
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    TgEventPair() {
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
    }
    ~TgEventPair() {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
    }
    TgEventPair(const TgEventPair&) = delete;
    TgEventPair& operator=(const TgEventPair&) = delete;
};

inline void tg_compute_stats(const at::Tensor& t, double& sum_v, double& norm_v) {
    sum_v = t.sum(at::kFloat).item<double>();
    double l2 = at::linalg_vector_norm(t.reshape({-1}), 2.0, std::nullopt, false, at::kFloat).item<double>();
    norm_v = l2 * l2;
}

inline bool tg_parity_ok(double cand_sum, double cand_norm, double ref_sum, double ref_norm, int64_t numel) {
    if (!std::isfinite(cand_sum) || !std::isfinite(cand_norm)) return false;
    double scale_norm = std::max(1.0, std::abs(ref_norm));
    if (std::abs(cand_norm - ref_norm) > 2e-2 * scale_norm) return false;
    double scale_sum = std::max(1.0, std::sqrt(std::max(0.0, ref_norm) * static_cast<double>(numel)));
    if (std::abs(cand_sum - ref_sum) > 2e-2 * scale_sum) return false;
    return true;
}

inline float tg_time_torch_2d_ms(
    const at::Tensor& lt_a,
    const at::Tensor& lt_b,
    int op_a, int op_b, int epilogue, float beta,
    const std::optional<at::Tensor>& bias_opt,
    const at::Tensor& c_in,
    at::Tensor& out,
    at::Tensor& bgrad_out,
    cudaStream_t stream,
    cudaEvent_t ev0, cudaEvent_t ev1,
    int warmup, int iters
) {
    for (int i = 0; i < warmup; ++i) {
        tg_run_torch_2d(lt_a, lt_b, op_a, op_b, epilogue, beta, bias_opt, c_in, out, bgrad_out);
    }
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
        tg_run_torch_2d(lt_a, lt_b, op_a, op_b, epilogue, beta, bias_opt, c_in, out, bgrad_out);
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
    cudaStream_t stream,
    cudaEvent_t ev0, cudaEvent_t ev1,
    int warmup, int iters,
    const at::Tensor* extra_sum_src = nullptr,
    at::Tensor* extra_sum_dst = nullptr
) {
    float alpha = 1.0f;
    for (int i = 0; i < warmup; ++i) {
        auto st = cublasLtMatmul(handle, desc, &alpha, a_ptr, la, b_ptr, lb, &beta,
                                 c_ptr, lc, d_ptr, ld, &algo, ws_ptr, ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return -1.0f;
        if (extra_sum_src != nullptr) {
            at::sum_out(*extra_sum_dst, *extra_sum_src, at::IntArrayRef{0}, false);
        }
    }
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {
        auto st = cublasLtMatmul(handle, desc, &alpha, a_ptr, la, b_ptr, lb, &beta,
                                 c_ptr, lc, d_ptr, ld, &algo, ws_ptr, ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) return -1.0f;
        if (extra_sum_src != nullptr) {
            at::sum_out(*extra_sum_dst, *extra_sum_src, at::IntArrayRef{0}, false);
        }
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
    int epilogue,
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
    const at::Tensor* extra_sum_src,
    at::Tensor* extra_sum_dst,
    float& out_best_ms
) {
    int coarse_w = 1, coarse_it = 3, fine_w = 2, fine_it = 8;
    size_t max_pass1 = 220;
    double budget_ms = 550.0;
    if (rough_ms >= 5.0f) {
        coarse_w = 0; coarse_it = 1; fine_w = 1; fine_it = 3;
        max_pass1 = 90; budget_ms = 1400.0;
    } else if (rough_ms >= 1.0f) {
        coarse_w = 1; coarse_it = 2; fine_w = 2; fine_it = 5;
        max_pass1 = 150; budget_ms = 850.0;
    }

    auto t_start = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    };

    std::vector<TgAlgoCand> candidates;
    candidates.reserve(420);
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

    // 2. Collect capabilities for all valid algo IDs.
    int algo_ids[64];
    int n_ids = 0;
    std::vector<TgAlgoCapInfo> infos;
    std::unordered_map<int, size_t> info_by_id;
    uint32_t req_epi_bit =
        (epilogue == 1) ? static_cast<uint32_t>(CUBLASLT_EPILOGUE_BIAS) :
        (epilogue == 2) ? static_cast<uint32_t>(CUBLASLT_EPILOGUE_BGRADB) :
        (epilogue == 3) ? static_cast<uint32_t>(CUBLASLT_EPILOGUE_BGRADA) : 0u;

    if (cublasLtMatmulAlgoGetIds(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                 CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                 64, algo_ids, &n_ids) == CUBLAS_STATUS_SUCCESS) {
        for (int i = 0; i < n_ids; ++i) {
            TgAlgoCapInfo info;
            info.algo_id = algo_ids[i];
            if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                       CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                       algo_ids[i], &info.base) != CUBLAS_STATUS_SUCCESS) {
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
            if (req_epi_bit != 0u) {
                uint32_t epi_mask = 0;
                if (cublasLtMatmulAlgoCapGetAttribute(&info.base, CUBLASLT_ALGO_CAP_EPILOGUE_MASK,
                                                      &epi_mask, sizeof(epi_mask), &tmp_sz) == CUBLAS_STATUS_SUCCESS &&
                    (epi_mask & req_epi_bit) == 0u) {
                    continue;
                }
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

    // 3. Breadth-first Pass 1: round-robin across algo IDs over tileId x splitK.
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

    if (candidates.empty()) return {false, TgAlgoCand{}};

    // 4. Coarse screen Pass 1.
    std::vector<std::pair<float, size_t>> scored;
    scored.reserve(candidates.size() + 180);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (i > 12 && elapsed_ms() > budget_ms * 0.55) break;
        float ms = tg_time_lt_ms(handle, desc, a_ptr, la, b_ptr, lb, c_ptr, lc, d_ptr, lc, beta,
                                 candidates[i].algo, ws_ptr, candidates[i].ws,
                                 stream, ev0, ev1, coarse_w, coarse_it, extra_sum_src, extra_sum_dst);
        if (ms > 0.0f) scored.emplace_back(ms, i);
    }
    if (scored.empty()) return {false, TgAlgoCand{}};
    std::sort(scored.begin(), scored.end());

    // 5. Pass 2 (factored coordinate refinement across ALL top-6 Pass-1 winners).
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

    // 5a. Sweep stages per winner, then sweep cluster/swizzle/splitK/customOpt around winner's current config.
    for (int r = 0; r < refine_k && candidates.size() < p1_count + 180; ++r) {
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
            if (added_for_r >= 32 || candidates.size() >= p1_count + 180) return;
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
        // Stages sweep
        for (uint32_t stg : info.stages) {
            try_add(stg, cl_auto, 0, win_sk, 0);
        }
        // Cluster sweep (SM90+)
        if (cc_major >= 9) {
            for (uint16_t cl : clusters) {
                try_add(win_stg, cl, 0, win_sk, 0);
                if (info.swizzle_sup) try_add(win_stg, cl, 1, win_sk, 0);
            }
        }
        // Swizzle + custom option sweep
        int cmax = std::min<int>(info.custom_max, 3);
        for (uint32_t swz = 0; swz <= (info.swizzle_sup ? 1u : 0u); ++swz) {
            for (int32_t co = 0; co <= cmax; ++co) {
                try_add(win_stg, cl_auto, swz, win_sk, co);
            }
        }
        // Split-K sweep
        if (!is_grouped && info.splitk_sup && k >= 512) {
            for (int32_t sk : {1, 2, 4, 8, 16}) {
                if (sk == 16 && k < 4096) continue;
                try_add(win_stg, cl_auto, 0, sk, 0);
                if (info.swizzle_sup) try_add(win_stg, cl_auto, 1, sk, 0);
            }
        }
    }

    for (size_t i = p1_count; i < candidates.size(); ++i) {
        if (elapsed_ms() > budget_ms * 0.85) break;
        float ms = tg_time_lt_ms(handle, desc, a_ptr, la, b_ptr, lb, c_ptr, lc, d_ptr, lc, beta,
                                 candidates[i].algo, ws_ptr, candidates[i].ws,
                                 stream, ev0, ev1, coarse_w, coarse_it, extra_sum_src, extra_sum_dst);
        if (ms > 0.0f) scored.emplace_back(ms, i);
    }
    std::sort(scored.begin(), scored.end());

    // 6. Final accurate timing on top-6 candidates.
    int final_k = std::min<int>(6, static_cast<int>(scored.size()));
    float best_ms = 1e30f;
    bool found = false;
    TgAlgoCand best_cand{};
    for (int r = 0; r < final_k; ++r) {
        const auto& cand = candidates[scored[r].second];
        float ms = tg_time_lt_ms(handle, desc, a_ptr, la, b_ptr, lb, c_ptr, lc, d_ptr, lc, beta,
                                 cand.algo, ws_ptr, cand.ws,
                                 stream, ev0, ev1, fine_w, fine_it, extra_sum_src, extra_sum_dst);
        if (ms > 0.0f && ms < best_ms) {
            best_ms = ms;
            best_cand = cand;
            found = true;
        }
    }
    out_best_ms = best_ms;
    return {found, best_cand};
}

inline float tg_median3(float a, float b, float c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

Plan2D tg_tune_2d(
    int dev,
    const at::Tensor& lt_a,
    const at::Tensor& lt_b,
    int64_t m, int64_t k, int64_t n,
    int op_a, int op_b, int epilogue, float beta,
    const std::optional<at::Tensor>& bias_opt,
    const at::Tensor& live_out,
    at::Tensor& bgrad_out,
    cudaStream_t stream
) {
    auto t0 = std::chrono::steady_clock::now();
    Plan2D plan;
    plan.mode = kGemmModeTorchDefault;
    plan.tuned_m = m;
    plan.tuned_k = k;

    // For beta != 0, never overwrite live_out during tuning: read live_out as C and write to temporary tune_d.
    at::Tensor tune_d;
    if (beta != 0.0f) {
        try {
            tune_d = at::empty_like(live_out);
        } catch (...) {
            cudaGetLastError();
            return plan;
        }
    } else {
        tune_d = live_out;
    }

    TgEventPair ev;
    cudaEvent_t ev0 = ev.ev0;
    cudaEvent_t ev1 = ev.ev1;

    try {
    // 1. Baseline timing + scalar reference stats (zero extra full-tensor VRAM for beta == 0).
    float rough_ms = tg_time_torch_2d_ms(lt_a, lt_b, op_a, op_b, epilogue, beta, bias_opt, live_out, tune_d, bgrad_out,
                                         stream, ev0, ev1, 1, 2);
    int ab_w = (rough_ms >= 5.0f) ? 1 : (rough_ms >= 1.0f ? 2 : 3);
    int ab_it = (rough_ms >= 5.0f) ? 3 : (rough_ms >= 1.0f ? 5 : 8);

    // Compute exact reference once into tune_d / bgrad_out.
    tg_run_torch_2d(lt_a, lt_b, op_a, op_b, epilogue, beta, bias_opt, live_out, tune_d, bgrad_out);
    double ref_sum = 0.0, ref_norm = 0.0;
    double ref_bg_sum = 0.0, ref_bg_norm = 0.0;
    tg_compute_stats(tune_d, ref_sum, ref_norm);
    if (epilogue == 2 || epilogue == 3) {
        tg_compute_stats(bgrad_out, ref_bg_sum, ref_bg_norm);
    }

    float init_base_ms = tg_time_torch_2d_ms(lt_a, lt_b, op_a, op_b, epilogue, beta, bias_opt, live_out, tune_d, bgrad_out,
                                             stream, ev0, ev1, ab_w, ab_it);
    plan.base_ms = init_base_ms;
    plan.best_ms = init_base_ms;

    size_t max_ws = 0;
    at::Tensor ws_buf = tg_try_alloc_tune_ws(dev, max_ws);
    void* ws_ptr = (max_ws > 0) ? ws_buf.data_ptr() : nullptr;

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    int cc_major = tg_get_cc_major(dev);

    const void* bias_ptr = nullptr;
    if (epilogue == 1 && bias_opt.has_value() && bias_opt->defined()) {
        bias_ptr = bias_opt->data_ptr();
    } else if (epilogue == 2 || epilogue == 3) {
        bias_ptr = bgrad_out.data_ptr();
    }

    cublasLtMatmulPreferenceOpaque_t pref_buf;
    cublasLtMatmulPreferenceInit(&pref_buf);
    cublasLtMatmulPreferenceSetAttribute(&pref_buf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

    auto confirm_ab = [&](cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                          cublasLtMatrixLayout_t lc, const TgAlgoCand& cand,
                          const at::Tensor* sum_src, at::Tensor* sum_dst,
                          float& out_torch_med, float& out_lt_med) -> bool {
        float t_runs[3], l_runs[3];
        for (int r = 0; r < 3; ++r) {
            if ((r & 1) == 0) {
                t_runs[r] = tg_time_torch_2d_ms(lt_a, lt_b, op_a, op_b, epilogue, beta, bias_opt, live_out, tune_d, bgrad_out,
                                                stream, ev0, ev1, 1, ab_it);
                l_runs[r] = tg_time_lt_ms(handle, desc, lt_a.data_ptr(), la, lt_b.data_ptr(), lb,
                                          live_out.data_ptr(), lc, tune_d.data_ptr(), lc, beta,
                                          cand.algo, ws_ptr, cand.ws, stream, ev0, ev1, 1, ab_it, sum_src, sum_dst);
            } else {
                l_runs[r] = tg_time_lt_ms(handle, desc, lt_a.data_ptr(), la, lt_b.data_ptr(), lb,
                                          live_out.data_ptr(), lc, tune_d.data_ptr(), lc, beta,
                                          cand.algo, ws_ptr, cand.ws, stream, ev0, ev1, 1, ab_it, sum_src, sum_dst);
                t_runs[r] = tg_time_torch_2d_ms(lt_a, lt_b, op_a, op_b, epilogue, beta, bias_opt, live_out, tune_d, bgrad_out,
                                                stream, ev0, ev1, 1, ab_it);
            }
            if (l_runs[r] <= 0.0f) return false;
        }
        out_torch_med = tg_median3(t_runs[0], t_runs[1], t_runs[2]);
        out_lt_med = tg_median3(l_runs[0], l_runs[1], l_runs[2]);
        return out_lt_med < out_torch_med * kMinGainRatio;
    };

    // 2. Tune exact epilogue in cuBLASLt.
    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, lc_buf;
    tg_init_2d_descs(m, k, n, op_a, op_b, epilogue, bias_ptr, desc_buf, la_buf, lb_buf, lc_buf);

    float exact_ms = 1e30f;
    auto [exact_ok, exact_cand] = tg_search_best_lt_algo(
        handle, cc_major, m, k, n, epilogue, beta, false,
        &desc_buf, &la_buf, &lb_buf, &lc_buf, &pref_buf,
        lt_a.data_ptr(), lt_b.data_ptr(), live_out.data_ptr(), tune_d.data_ptr(),
        ws_ptr, max_ws, stream, ev0, ev1, rough_ms, nullptr, nullptr, exact_ms
    );

    if (exact_ok && exact_ms < init_base_ms * 1.03f) {
        float t_med = 0.0f, l_med = 0.0f;
        if (confirm_ab(&desc_buf, &la_buf, &lb_buf, &lc_buf, exact_cand, nullptr, nullptr, t_med, l_med)) {
            // Verify numerical parity (and in-place C == D safety when beta != 0) without a third full-tensor clone.
            if (beta != 0.0f) {
                tune_d.copy_(live_out);
            } else {
                tune_d.zero_();
            }
            if (epilogue == 2 || epilogue == 3) bgrad_out.zero_();
            float alpha = 1.0f;
            auto st = cublasLtMatmul(handle, &desc_buf, &alpha, lt_a.data_ptr(), &la_buf, lt_b.data_ptr(), &lb_buf,
                                     &beta, tune_d.data_ptr(), &lc_buf, tune_d.data_ptr(), &lc_buf,
                                     &exact_cand.algo, ws_ptr, exact_cand.ws, stream);
            if (st == CUBLAS_STATUS_SUCCESS) {
                double cs = 0.0, cn = 0.0;
                tg_compute_stats(tune_d, cs, cn);
                bool ok = tg_parity_ok(cs, cn, ref_sum, ref_norm, tune_d.numel());
                if (ok && (epilogue == 2 || epilogue == 3)) {
                    double bgs = 0.0, bgn = 0.0;
                    tg_compute_stats(bgrad_out, bgs, bgn);
                    ok = tg_parity_ok(bgs, bgn, ref_bg_sum, ref_bg_norm, bgrad_out.numel());
                }
                if (ok) {
                    plan.mode = kGemmModeCublasLtExact;
                    plan.algo = exact_cand.algo;
                    plan.workspace_size = exact_cand.ws;
                    plan.base_ms = t_med;
                    plan.best_ms = l_med;
                }
            }
        }
    }

    // 3. For BGRADB/BGRADA, also check unfused DEFAULT cuBLASLt + sum_out if fused did not win strongly.
    if ((epilogue == 2 || epilogue == 3) &&
        (plan.mode != kGemmModeCublasLtExact || plan.best_ms > plan.base_ms * 0.96f)) {
        cublasLtMatmulDescOpaque_t d2_buf;
        cublasLtMatrixLayoutOpaque_t la2_buf, lb2_buf, lc2_buf;
        tg_init_2d_descs(m, k, n, op_a, op_b, 0, nullptr, d2_buf, la2_buf, lb2_buf, lc2_buf);
        const at::Tensor* sum_src = (epilogue == 2) ? &lt_b : &lt_a;
        float uf_ms = 1e30f;
        auto [uf_ok, uf_cand] = tg_search_best_lt_algo(
            handle, cc_major, m, k, n, 0, beta, false,
            &d2_buf, &la2_buf, &lb2_buf, &lc2_buf, &pref_buf,
            lt_a.data_ptr(), lt_b.data_ptr(), live_out.data_ptr(), tune_d.data_ptr(),
            ws_ptr, max_ws, stream, ev0, ev1, rough_ms, sum_src, &bgrad_out, uf_ms
        );
        if (uf_ok && uf_ms < init_base_ms * 1.03f) {
            float t_med = 0.0f, l_med = 0.0f;
            if (confirm_ab(&d2_buf, &la2_buf, &lb2_buf, &lc2_buf, uf_cand, sum_src, &bgrad_out, t_med, l_med)) {
                bool beats_prev = (plan.mode != kGemmModeCublasLtExact) ||
                                  ((l_med / t_med) < (plan.best_ms / plan.base_ms));
                if (beats_prev) {
                    if (beta == 0.0f) tune_d.zero_();
                    bgrad_out.zero_();
                    float alpha = 1.0f;
                    auto st = cublasLtMatmul(handle, &d2_buf, &alpha, lt_a.data_ptr(), &la2_buf, lt_b.data_ptr(), &lb2_buf,
                                             &beta, tune_d.data_ptr(), &lc2_buf, tune_d.data_ptr(), &lc2_buf,
                                             &uf_cand.algo, ws_ptr, uf_cand.ws, stream);
                    if (st == CUBLAS_STATUS_SUCCESS) {
                        at::sum_out(bgrad_out, *sum_src, at::IntArrayRef{0}, false);
                        double cs = 0.0, cn = 0.0;
                        tg_compute_stats(tune_d, cs, cn);
                        if (tg_parity_ok(cs, cn, ref_sum, ref_norm, tune_d.numel())) {
                            plan.mode = kGemmModeCublasLtUnfusedBgrad;
                            plan.algo = uf_cand.algo;
                            plan.workspace_size = uf_cand.ws;
                            plan.base_ms = t_med;
                            plan.best_ms = l_med;
                        }
                    }
                }
            }
        }
    }
    } catch (...) {
        cudaGetLastError();
        plan.mode = kGemmModeTorchDefault;
    }

    plan.tune_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return plan;
}

void tg_run_gemm_2d_into(
    const at::Tensor& lt_a,
    const at::Tensor& lt_b,
    at::Tensor& out,
    at::Tensor& bgrad_out,
    int64_t m, int64_t k, int64_t n,
    int op_a, int op_b, int epilogue, float beta,
    const std::optional<at::Tensor>& bias_opt,
    bool dynamic_m
) {
    // Eligibility guard: bf16 CUDA contiguous tensors with static width >= kMinTunableDim.
    const bool eligible = g_tunable_gemm_enabled
        && m > 0 && k > 0 && n > 0
        && lt_a.is_cuda() && lt_b.is_cuda() && out.is_cuda()
        && lt_a.scalar_type() == at::kBFloat16 && lt_b.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16
        && lt_a.is_contiguous() && lt_b.is_contiguous() && out.is_contiguous()
        && ((op_b == 0 && std::min(k, n) >= kMinTunableDim) || (op_b == 1 && std::min(m, n) >= kMinTunableDim))
        && (epilogue != 1 || (bias_opt.has_value() && bias_opt->defined() && bias_opt->is_cuda() &&
                              bias_opt->scalar_type() == at::kBFloat16 && bias_opt->is_contiguous()))
        && ((epilogue != 2 && epilogue != 3) || (bgrad_out.defined() && bgrad_out.is_cuda() &&
                                                 bgrad_out.scalar_type() == at::kBFloat16 && bgrad_out.is_contiguous()));

    if (!eligible) {
        tg_run_torch_2d(lt_a, lt_b, op_a, op_b, epilogue, beta, bias_opt, out, out, bgrad_out);
        return;
    }

    int dev = lt_a.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);

    int64_t m_key = (dynamic_m && op_b == 0) ? tg_bucket_dim(m) : m;
    int64_t k_key = (dynamic_m && op_b == 1) ? tg_bucket_dim(k) : k;
    int beta_flag = (beta != 0.0f) ? 1 : 0;
    Gemm2DKey key{dev, m_key, k_key, n, op_a, op_b, epilogue, beta_flag, dynamic_m ? 1 : 0};

    Plan2D plan;
    bool hit = false;
    {
        std::lock_guard<std::mutex> lock(g_tg_mutex);
        auto it = g_tg_plan2d_cache.find(key);
        if (it != g_tg_plan2d_cache.end()) {
            plan = it->second;
            hit = true;
        } else if (dynamic_m) {
            // Never re-tune mid-run inside DeepEP when EP routing shifts a dynamic dimension across a bucket boundary:
            // reuse the closest already-tuned bucket (validated below by cublasLtMatmulAlgoCheck with safe fallback).
            int64_t best_dist = std::numeric_limits<int64_t>::max();
            const Plan2D* best_plan = nullptr;
            for (const auto& kv : g_tg_plan2d_cache) {
                const auto& ok = kv.first;
                if (ok.device == dev && ok.dynamic_m == 1 && ok.n == n &&
                    ok.op_a == op_a && ok.op_b == op_b && ok.epilogue == epilogue && ok.beta_flag == beta_flag &&
                    ((op_b == 0 && ok.k_key == k_key) || (op_b == 1 && ok.m_key == m_key))) {
                    int64_t dist = (op_b == 0) ? std::abs(ok.m_key - m_key) : std::abs(ok.k_key - k_key);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_plan = &kv.second;
                    }
                }
            }
            if (best_plan != nullptr) {
                plan = *best_plan;
                plan.tune_wall_ms = 0.0;
                g_tg_plan2d_cache[key] = plan;
                hit = true;
            }
        }
    }

    if (!hit) {
        plan = tg_tune_2d(dev, lt_a, lt_b, m, k, n, op_a, op_b, epilogue, beta, bias_opt, out, bgrad_out, stream);
        {
            std::lock_guard<std::mutex> lock(g_tg_mutex);
            g_tg_plan2d_cache[key] = plan;
        }
    }

    if (plan.mode == kGemmModeTorchDefault) {
        tg_run_torch_2d(lt_a, lt_b, op_a, op_b, epilogue, beta, bias_opt, out, out, bgrad_out);
        return;
    }

    int run_epi = (plan.mode == kGemmModeCublasLtExact) ? epilogue : 0;
    const void* run_bptr = nullptr;
    if (run_epi == 1 && bias_opt.has_value() && bias_opt->defined()) {
        run_bptr = bias_opt->data_ptr();
    } else if (run_epi == 2 || run_epi == 3) {
        run_bptr = bgrad_out.data_ptr();
    }

    cublasLtMatmulDescOpaque_t desc_buf;
    cublasLtMatrixLayoutOpaque_t la_buf, lb_buf, lc_buf;
    tg_init_2d_descs(m, k, n, op_a, op_b, run_epi, run_bptr, desc_buf, la_buf, lb_buf, lc_buf);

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
        float alpha = 1.0f;
        auto st = cublasLtMatmul(handle, &desc_buf, &alpha, lt_a.data_ptr(), &la_buf, lt_b.data_ptr(), &lb_buf,
                                 &beta, out.data_ptr(), &lc_buf, out.data_ptr(), &lc_buf,
                                 &plan.algo, ws_ptr, ws_size, stream);
        if (st == CUBLAS_STATUS_SUCCESS) {
            if (plan.mode == kGemmModeCublasLtUnfusedBgrad) {
                const at::Tensor& sum_src = (epilogue == 2) ? lt_b : lt_a;
                at::sum_out(bgrad_out, sum_src, at::IntArrayRef{0}, false);
            }
            return;
        }
    }

    tg_run_torch_2d(lt_a, lt_b, op_a, op_b, epilogue, beta, bias_opt, out, out, bgrad_out);
}

// High-level 2D helpers for gpt_oss_block call sites
inline at::Tensor tg_linear_2d(
    const at::Tensor& x,
    const at::Tensor& w,
    const std::optional<at::Tensor>& b
) {
    if (!g_tunable_gemm_enabled) {
        if (b.has_value() && b->defined()) return at::addmm(*b, x, w.t());
        return at::mm(x, w.t());
    }
    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = w.size(0);
    if (std::min(k, n) < kMinTunableDim || x.scalar_type() != at::kBFloat16 || w.scalar_type() != at::kBFloat16) {
        if (b.has_value() && b->defined()) return at::addmm(*b, x, w.t());
        return at::mm(x, w.t());
    }
    at::Tensor xc = x.is_contiguous() ? x : x.contiguous();
    at::Tensor wc = w.is_contiguous() ? w : w.contiguous();
    std::optional<at::Tensor> bc = (b.has_value() && b->defined())
        ? std::optional<at::Tensor>(b->is_contiguous() ? *b : b->contiguous())
        : std::nullopt;
    at::Tensor out = at::empty({m, n}, xc.options());
    at::Tensor empty_bg;
    int epi = bc.has_value() ? 1 : 0;
    tg_run_gemm_2d_into(wc, xc, out, empty_bg, m, k, n, 1, 0, epi, 0.0f, bc, false);
    return out;
}

inline at::Tensor tg_dgrad_2d(const at::Tensor& dy, const at::Tensor& w) {
    // dy[T, N] @ w[N, K] -> [T, K]
    if (!g_tunable_gemm_enabled) return at::mm(dy, w);
    at::Tensor dyc = dy.is_contiguous() ? dy : dy.contiguous();
    at::Tensor wc = w.is_contiguous() ? w : w.contiguous();
    const int64_t m = dyc.size(0);
    const int64_t k = dyc.size(1);
    const int64_t n = wc.size(1);
    at::Tensor out = at::empty({m, n}, dyc.options());
    at::Tensor empty_bg;
    tg_run_gemm_2d_into(wc, dyc, out, empty_bg, m, k, n, 0, 0, 0, 0.0f, std::nullopt, false);
    return out;
}

inline void tg_dgrad_2d_accum(at::Tensor& out, const at::Tensor& dy, const at::Tensor& w) {
    // out[T, K] += dy[T, N] @ w[N, K]
    if (!g_tunable_gemm_enabled) {
        out.addmm_(dy, w);
        return;
    }
    at::Tensor dyc = dy.is_contiguous() ? dy : dy.contiguous();
    at::Tensor wc = w.is_contiguous() ? w : w.contiguous();
    const int64_t m = dyc.size(0);
    const int64_t k = dyc.size(1);
    const int64_t n = wc.size(1);
    at::Tensor empty_bg;
    tg_run_gemm_2d_into(wc, dyc, out, empty_bg, m, k, n, 0, 0, 0, 1.0f, std::nullopt, false);
}

inline std::pair<std::optional<at::Tensor>, std::optional<at::Tensor>> tg_wgrad_bgrad_2d(
    const at::Tensor& dy,
    const at::Tensor& x,
    bool needs_w,
    bool needs_b
) {
    // dw[N, K] = dy[T, N]^T @ x[T, K], db[N] = sum_t dy[t, :]
    if (!needs_w && !needs_b) return {std::nullopt, std::nullopt};
    if (!needs_w) {
        return {std::nullopt, std::optional<at::Tensor>(dy.sum(0))};
    }
    if (!g_tunable_gemm_enabled) {
        std::optional<at::Tensor> dw = at::mm(dy.t(), x);
        std::optional<at::Tensor> db = needs_b ? std::optional<at::Tensor>(dy.sum(0)) : std::nullopt;
        return {dw, db};
    }
    at::Tensor dyc = dy.is_contiguous() ? dy : dy.contiguous();
    at::Tensor xc = x.is_contiguous() ? x : x.contiguous();
    const int64_t t = dyc.size(0);
    const int64_t n_out = dyc.size(1);
    const int64_t k_in = xc.size(1);
    at::Tensor dw = at::empty({n_out, k_in}, dyc.options());
    at::Tensor db = needs_b ? at::empty({n_out}, dyc.options()) : at::Tensor();
    int epi = needs_b ? 2 : 0;
    tg_run_gemm_2d_into(xc, dyc, dw, db, n_out, t, k_in, 0, 1, epi, 0.0f, std::nullopt, false);
    return {std::optional<at::Tensor>(dw), needs_b ? std::optional<at::Tensor>(db) : std::nullopt};
}

// ============================================================================
// Grouped GEMM Autotuner (SM90+ moe_grouped_fwd / moe_grouped_bwd)
// Competes: (0) at::_grouped_mm, (1) cublasLtGroupedMatrixLayout, (2) tuned 2D loop (when host_offs given & E <= 8)
// ============================================================================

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
        // a_base = W[E, K, N], b_base = X[T, K]
        return at::_grouped_mm(b_base, a_base, offs, std::nullopt, std::nullopt);
    } else if (op_kind == 1) {
        // a_base = W[E, K, N], b_base = dY[T, N]
        return at::_grouped_mm(b_base, a_base.transpose(-2, -1), offs, std::nullopt, std::nullopt);
    } else {
        // a_base = dY[T, N], b_base = X[T, K]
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
                         at::empty({E, K, N}, b_base.options());
    at::Tensor empty_bg;
    int32_t prev = 0;
    for (int e = 0; e < E; ++e) {
        int32_t end = h_offs[e];
        int32_t cnt = end - prev;
        if (cnt <= 0) {
            if (op_kind == 2) out.select(0, e).zero_();
            prev = end;
            continue;
        }
        if (op_kind == 0) {
            at::Tensor out_e = out.narrow(0, prev, cnt);
            at::Tensor x_e = b_base.narrow(0, prev, cnt);
            at::Tensor w_e = a_base.select(0, e);
            tg_run_gemm_2d_into(w_e, x_e, out_e, empty_bg, cnt, K, N, 0, 0, 0, 0.0f, std::nullopt, true);
        } else if (op_kind == 1) {
            at::Tensor out_e = out.narrow(0, prev, cnt);
            at::Tensor dy_e = b_base.narrow(0, prev, cnt);
            at::Tensor w_e = a_base.select(0, e);
            tg_run_gemm_2d_into(w_e, dy_e, out_e, empty_bg, cnt, N, K, 1, 0, 0, 0.0f, std::nullopt, true);
        } else {
            at::Tensor out_e = out.select(0, e);
            at::Tensor dy_e = a_base.narrow(0, prev, cnt);
            at::Tensor x_e = b_base.narrow(0, prev, cnt);
            tg_run_gemm_2d_into(dy_e, x_e, out_e, empty_bg, K, cnt, N, 0, 1, 0, 0.0f, std::nullopt, true);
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

    TgEventPair ev;
    cudaEvent_t ev0 = ev.ev0;
    cudaEvent_t ev1 = ev.ev1;

    try {
    // 1. Reference output & baseline timing (zero-alloc fp32 stats; OOM falls back to at::_grouped_mm).
    at::Tensor ref_out = tg_run_torch_grouped(op_kind, a_base, b_base, offs);
    double ref_sum = 0.0, ref_norm = 0.0;
    tg_compute_stats(ref_out, ref_sum, ref_norm);
    const int64_t ref_numel = ref_out.numel();
    ref_out = at::Tensor();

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
    int ab_it = (rough_ms >= 5.0f) ? 3 : (rough_ms >= 1.0f ? 5 : 8);
    float base_ms = time_torch_grp(2, ab_it);
    plan.base_ms = base_ms;
    plan.best_ms = base_ms;

    // 2. Compete cublasLtGroupedMatrixLayout (zero host-device sync).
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
            float lt_best_ms = 1e30f;
            auto [ok, best_cand] = tg_search_best_lt_algo(
                handle, cc_major, avg_m, K, N, 0, 0.0f, true,
                &desc_buf, &la_buf, &lb_buf, &ld_buf, &pref_buf,
                a_ptrs, b_ptrs, d_ptrs, d_ptrs,
                ws_ptr, max_ws, stream, ev0, ev1, rough_ms, nullptr, nullptr, lt_best_ms
            );
            if (ok && lt_best_ms < base_ms * 1.03f) {
                float t_runs[3], l_runs[3];
                bool ab_ok = true;
                for (int r = 0; r < 3; ++r) {
                    if ((r & 1) == 0) {
                        t_runs[r] = time_torch_grp(1, ab_it);
                        l_runs[r] = tg_time_lt_ms(handle, &desc_buf, a_ptrs, &la_buf, b_ptrs, &lb_buf,
                                                  d_ptrs, &ld_buf, d_ptrs, &ld_buf, 0.0f,
                                                  best_cand.algo, ws_ptr, best_cand.ws, stream, ev0, ev1, 1, ab_it);
                    } else {
                        l_runs[r] = tg_time_lt_ms(handle, &desc_buf, a_ptrs, &la_buf, b_ptrs, &lb_buf,
                                                  d_ptrs, &ld_buf, d_ptrs, &ld_buf, 0.0f,
                                                  best_cand.algo, ws_ptr, best_cand.ws, stream, ev0, ev1, 1, ab_it);
                        t_runs[r] = time_torch_grp(1, ab_it);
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

    // 3. When host_offs is ALREADY available (zero sync, e.g. DeepEP EP8 recv_counts) and E <= 8,
    // also compete per-expert tuned 2D cuBLASLt loop (full 2D Hopper WGMMA kernel zoo + split-K).
    if (host_offs_opt.has_value() && host_offs_opt->defined() && host_offs_opt->device().is_cpu() && E <= 8) {
        // First run tunes/caches the 2D shape(s) inside g_tg_plan2d_cache.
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
                if ((r & 1) == 0) {
                    t_runs[r] = time_torch_grp(1, ab_it);
                    l_runs[r] = time_loop2d(1, ab_it);
                } else {
                    l_runs[r] = time_loop2d(1, ab_it);
                    t_runs[r] = time_torch_grp(1, ab_it);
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
    } catch (...) {
        cudaGetLastError();
        plan.mode = kGrpModeTorchDefault;
    }

    plan.tune_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return plan;
}

at::Tensor tg_grouped_mm(
    int op_kind,
    const at::Tensor& a_base,
    const at::Tensor& b_base,
    const at::Tensor& offs,
    const std::optional<at::Tensor>& host_offs_opt,
    int64_t T, int64_t K, int64_t N
) {
    if (!g_tunable_gemm_enabled
        || T <= 0 || offs.numel() <= 0
        || !a_base.is_cuda() || !b_base.is_cuda() || !offs.is_cuda()
        || a_base.scalar_type() != at::kBFloat16 || b_base.scalar_type() != at::kBFloat16
        || offs.scalar_type() != at::kInt
        || !a_base.is_contiguous() || !b_base.is_contiguous()) {
        return tg_run_torch_grouped(op_kind, a_base, b_base, offs);
    }

    int dev = a_base.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    int E = static_cast<int>(offs.numel());
    int64_t avg_m = std::max<int64_t>(1, T / std::max(1, E));
    int64_t avg_bucket = tg_bucket_dim(avg_m);
    int has_host = (host_offs_opt.has_value() && host_offs_opt->defined() && host_offs_opt->device().is_cpu() && E <= 8) ? 1 : 0;
    GroupedKey key{dev, op_kind, E, K, N, avg_bucket, has_host};

    GroupedPlan plan;
    bool hit = false;
    {
        std::lock_guard<std::mutex> lock(g_tg_mutex);
        auto it = g_tg_grouped_cache.find(key);
        if (it != g_tg_grouped_cache.end()) {
            plan = it->second;
            hit = true;
        } else {
            // Never re-tune mid-run inside DeepEP when EP routing shifts avg_m across a bucket boundary:
            // reuse the closest already-tuned bucket for this (dev, op_kind, E, K, N, has_host).
            int64_t best_dist = std::numeric_limits<int64_t>::max();
            const GroupedPlan* best_plan = nullptr;
            for (const auto& kv : g_tg_grouped_cache) {
                const auto& ok = kv.first;
                if (ok.device == dev && ok.op_kind == op_kind && ok.E == E &&
                    ok.K == K && ok.N == N && ok.has_host_offs == has_host) {
                    int64_t dist = std::abs(ok.avg_m_bucket - avg_bucket);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_plan = &kv.second;
                    }
                }
            }
            if (best_plan != nullptr) {
                plan = *best_plan;
                plan.tune_wall_ms = 0.0;
                g_tg_grouped_cache[key] = plan;
                hit = true;
            }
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

std::tuple<int, int, int, int, int, double> tunable_gemm_stats() {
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

std::vector<std::string> tunable_gemm_report() {
    std::lock_guard<std::mutex> lock(g_tg_mutex);
    std::vector<std::string> lines;
    for (const auto& kv : g_tg_plan2d_cache) {
        const auto& k = kv.first;
        const auto& p = kv.second;
        std::ostringstream oss;
        float sp = (p.best_ms > 0.0f) ? (p.base_ms / p.best_ms) : 1.0f;
        oss << "2D m=" << k.m_key << " k=" << k.k_key << " n=" << k.n
            << " op=" << (k.op_a ? "T" : "N") << (k.op_b ? "T" : "N")
            << " epi=" << k.epilogue << " beta=" << k.beta_flag << " dyn=" << k.dynamic_m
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

void reset_tunable_gemm_caches() {
    std::lock_guard<std::mutex> lock(g_tg_mutex);
    g_tg_plan2d_cache.clear();
    g_tg_grouped_cache.clear();
    g_tg_workspaces.clear();
}

}  // namespace
"""
