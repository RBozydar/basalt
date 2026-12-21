// src/prefill/dense_mxfp8_lt.cu - dense MXFP8 cuBLASLt (VEC32_UE8M0) fast path for FP32 and squared-ReLU products (n == 1).
//
// Unpacks block_mxfp8 weights (4 UE8M0 scales + 128 E4M3 codes = 132 B per 128 elements) into contiguous E4M3 codes
// and 128x4 tiled UE8M0 block scales, swizzles row-major activation scales into the same 128x4 layout (activation
// codes are already [M, K] row-major = [K, M] col-major with zero copy), and runs TN cuBLASLt FP32-accumulated
// matmul on a caller-supplied transient scratch buffer. Falls back to the custom kernel when ineligible or
// unsupported by cuBLASLt.
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "basalt/platform/cublas_library.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>

namespace basalt::prefill::mxfp8 {

void quantize_relu2_strip(const Product& p, const float* strip, int64_t first, int64_t rows, cudaStream_t stream);

namespace {

constexpr int kBlockBytes = 132;                // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kMaxDevices = 64;
constexpr size_t kMaxPlans = 64;
constexpr size_t kLtWorkspaceBytes = 32ull << 20;

size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// Unpacks [N, K/128] block_mxfp8 weights into contiguous E4M3 w_codes [N, K] (col-major [K, N], ld = K) and
// cuBLASLt 128x4 tiled UE8M0 w_scales (tile = (r / 128) * (K / 128) + (s / 4), offset = tile * 512 +
// (r % 32) * 16 + ((r % 128) / 32) * 4 + (s % 4)), sanitizing reserved 0xFF scales to 0x00 and zero-filling
// padding rows r >= N up to round_up(N, 128).
__global__ void unpack_w_mxfp8_lt_kernel(const uint8_t* __restrict__ src, int64_t N, int64_t K,
                                         uint8_t* __restrict__ w_codes, uint8_t* __restrict__ w_scales) {
    __shared__ uint32_t smem_s[128];
    const int64_t tile_n = blockIdx.x;
    const int64_t g = blockIdx.y;
    const int64_t k_blocks = K >> 7;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_block = warp & 3;
    const int half = warp >> 2;

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int r_in_32 = half * 16 + j;
        const int r_in_tile = (sub_block << 5) | r_in_32;
        const int64_t r = tile_n * 128 + r_in_tile;
        if (r < N) {
            const uint8_t* blk = src + ((size_t) r * (size_t) k_blocks + (size_t) g) * kBlockBytes;
            const uint32_t c4 = *reinterpret_cast<const uint32_t*>(blk + 4 + (lane << 2));
            *reinterpret_cast<uint32_t*>(w_codes + (size_t) r * (size_t) K + ((size_t) g << 7) + (size_t) (lane << 2)) = c4;
            if (lane == 0) {
                const uint32_t v = *reinterpret_cast<const uint32_t*>(blk);
                smem_s[(r_in_32 << 2) | sub_block] = v & ~__vcmpeq4(v, 0xffffffffu);
            }
        } else if (lane == 0) {
            smem_s[(r_in_32 << 2) | sub_block] = 0u;
        }
    }
    __syncthreads();
    if (tid < 128) {
        const size_t tile_idx = (size_t) tile_n * (size_t) k_blocks + (size_t) g;
        reinterpret_cast<uint32_t*>(w_scales + tile_idx * 512)[tid] = smem_s[tid];
    }
}

// Transforms row-major scales [rows, K/32] (activations or planar weights) into cuBLASLt 128x4 tiled UE8M0 scales
// padded to round_up(rows, 128) with zero-fill and 0xFF sanitization. Each 128-thread CTA writes one 512-byte tile coalesced.
__global__ void swizzle_scales_lt_kernel(const uint8_t* __restrict__ scales, int64_t rows, int64_t K,
                                         uint8_t* __restrict__ scales_tiled) {
    const int64_t tile = blockIdx.x;
    const int64_t g = blockIdx.y;
    const int64_t k_blocks = K >> 7;
    const int tid = (int) threadIdx.x;
    const int r_in_32 = tid >> 2;
    const int sub_block = tid & 3;
    const int64_t r = tile * 128 + (sub_block << 5) + r_in_32;
    uint32_t s4 = 0u;
    if (r < rows) {
        const uint32_t v = *reinterpret_cast<const uint32_t*>(
            scales + (size_t) r * (size_t) (K >> 5) + ((size_t) g << 2));
        s4 = v & ~__vcmpeq4(v, 0xffffffffu);
    }
    const size_t tile_idx = (size_t) tile * (size_t) k_blocks + (size_t) g;
    reinterpret_cast<uint32_t*>(scales_tiled + tile_idx * 512)[tid] = s4;
}

using PlanKey = std::tuple<int, int64_t, int64_t, int64_t, int64_t, size_t>;   // dev, N, K, M, ld_dst, workspace

struct LtPlan {
    bool tried = false;
    bool ok = false;
    int heuristic = -1;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct UnpackCache {
    const void* scratch = nullptr;
    const uint8_t* w_ptr = nullptr;
    int64_t N = 0;
    int64_t K = 0;
    void* stream = nullptr;
    bool planar = false;
};

struct ShapeKey {
    int dev;
    int64_t N, K;
    bool operator<(const ShapeKey& o) const {
        if (dev != o.dev) return dev < o.dev;
        if (N != o.N) return N < o.N;
        return K < o.K;
    }
};

struct TunedAlgo {
    cublasLtMatmulAlgo_t algo{};
    int heuristic = -1;
};

std::mutex g_lt_mu;
cublasLtHandle_t g_lt_handle[kMaxDevices] = {};
int g_cc_major[kMaxDevices] = {};
UnpackCache g_unpack[kMaxDevices] = {};
std::map<PlanKey, LtPlan> g_plans;
std::map<ShapeKey, TunedAlgo> g_tuned;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    basalt::log::error("basalt", "prefill mxfp8 Lt: %s: %s", what, cudaGetErrorString(e));
    std::exit(1);
}

bool lt_supported(cublasStatus_t status, const char* what, bool checking_algo = false) {
    if (status == CUBLAS_STATUS_SUCCESS) return true;
    ck(cudaPeekAtLastError(), what);
    // AlgoCheck also reports a descriptor mismatch as INVALID_VALUE.
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH ||
        (checking_algo && status == CUBLAS_STATUS_INVALID_VALUE)) return false;
    basalt::log::error("basalt", "prefill mxfp8 Lt: %s: cuBLASLt status %d", what, (int) status);
    std::exit(1);
}

void destroy_plan(LtPlan& p) {
    if (p.op) lt_supported(cublasLtMatmulDescDestroy(p.op), "destroy matmul descriptor");
    if (p.a) lt_supported(cublasLtMatrixLayoutDestroy(p.a), "destroy A layout");
    if (p.b) lt_supported(cublasLtMatrixLayoutDestroy(p.b), "destroy B layout");
    if (p.c) lt_supported(cublasLtMatrixLayoutDestroy(p.c), "destroy C layout");
    p = {};
}

bool device_supports_lt_locked(int dev) {
    if (g_cc_major[dev] == 0)
        ck(cudaDeviceGetAttribute(&g_cc_major[dev], cudaDevAttrComputeCapabilityMajor, dev), "compute capability");
    return g_cc_major[dev] >= 10;
}

bool set_scales(LtPlan& p, const void* a_sp, const void* b_sp) {
    return lt_supported(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sp, sizeof a_sp),
                        "A scale pointer") &&
           lt_supported(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sp, sizeof b_sp),
                        "B scale pointer");
}

struct Matmul {
    cublasLtHandle_t handle;
    const uint8_t *weights, *act;
    float* dst;
    void* ws;
    size_t ws_bytes;
    cudaStream_t stream;

    bool launch(const LtPlan& p, const cublasLtMatmulAlgo_t& algo) const {
        const float alpha = 1.f, beta = 0.f;
        const auto status = cublasLtMatmul(handle, p.op, &alpha, weights, p.a, act, p.b, &beta, dst, p.c, dst, p.c,
                                           &algo, ws, ws_bytes, stream);
        return lt_supported(status, "matmul");
    }

    bool algo_fits(const LtPlan& p, const cublasLtMatmulAlgo_t& algo) const {
        cublasLtMatmulHeuristicResult_t check{};
        const auto status = cublasLtMatmulAlgoCheck(handle, p.op, p.a, p.b, p.c, p.c, &algo, &check);
        return lt_supported(status, "algorithm check", true) &&
               lt_supported(check.state, "algorithm check result", true) && check.workspaceSize <= ws_bytes;
    }
};

// Only the first uncaptured call times candidates. beta=0 lets each trial reuse the real output.
bool select_algo(LtPlan& p, const Matmul& mm, const cublasLtMatmulHeuristicResult_t* rs, int got, bool tune) {
    cudaEvent_t start = nullptr, stop = nullptr;
    if (tune) {
        ck(cudaEventCreate(&start), "create tuning start event");
        ck(cudaEventCreate(&stop), "create tuning stop event");
    }
    float best = 0;
    int probed = 0;
    for (int i = 0; i < got; ++i) {
        if (!lt_supported(rs[i].state, "heuristic result", true) || rs[i].workspaceSize > mm.ws_bytes ||
            !mm.algo_fits(p, rs[i].algo))
            continue;
        // Reject parallel K reductions, including negative split counts used by internal algorithms.
        int32_t splits = 0;
        uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_NONE;
        size_t written = 0;
        if (!lt_supported(cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                               &splits, sizeof splits, &written), "split-K query") ||
            splits < 0 || splits > 1 ||
            !lt_supported(cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                               &reduction, sizeof reduction, &written), "reduction query") ||
            reduction != CUBLASLT_REDUCTION_SCHEME_NONE) continue;
        if (tune) {
            float ms = 0;
            if (!mm.launch(p, rs[i].algo)) continue;
            ck(cudaEventRecord(start, mm.stream), "record tuning start event");
            const bool launched = mm.launch(p, rs[i].algo);
            ck(cudaEventRecord(stop, mm.stream), "record tuning stop event");
            ck(cudaEventSynchronize(stop), "synchronize tuning stop event");
            if (!launched) continue;
            ck(cudaEventElapsedTime(&ms, start, stop), "time tuning events");
            ++probed;
            if (p.heuristic >= 0 && ms >= best) {
                if (probed >= 6) break;
                continue;
            }
            best = ms;
        }
        p.algo = rs[i].algo;
        p.heuristic = i;
        if (!tune || probed >= 6) break;
    }
    if (stop) ck(cudaEventDestroy(stop), "destroy tuning stop event");
    if (start) ck(cudaEventDestroy(start), "destroy tuning start event");
    return p.heuristic >= 0;
}

LtPlan& get_plan_locked(const Matmul& mm, int dev, int64_t N, int64_t K, int64_t M, int64_t ld_dst,
                        const void* a_sp, const void* b_sp) {
    const PlanKey key{dev, N, K, M, ld_dst, mm.ws_bytes};
    auto it = g_plans.find(key);
    if (it == g_plans.end()) {
        if (g_plans.size() >= kMaxPlans) {
            for (auto& entry : g_plans) destroy_plan(entry.second);
            g_plans.clear();
        }
        it = g_plans.try_emplace(key).first;
    }
    LtPlan& plan = it->second;
    if (plan.ok || plan.tried) return plan;

    const cublasOperation_t ta = CUBLAS_OP_T;
    const cublasOperation_t tb = CUBLAS_OP_N;
    const int32_t smode = (int32_t) CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const bool ok =
        lt_supported(cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "matmul descriptor") &&
        lt_supported(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta), "transpose A") &&
        lt_supported(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb), "transpose B") &&
        lt_supported(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof smode),
                     "A scale mode") &&
        lt_supported(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof smode),
                     "B scale mode") &&
        set_scales(plan, a_sp, b_sp) &&
        lt_supported(cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) N, K), "A layout") &&
        lt_supported(cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) M, K), "B layout") &&
        lt_supported(cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_32F, (uint64_t) N, (uint64_t) M, ld_dst), "C layout");
    if (!ok) {
        destroy_plan(plan);
        return plan;
    }

    const ShapeKey shape{dev, N, K};
    const auto tuned = g_tuned.find(shape);
    if (tuned != g_tuned.end() && mm.algo_fits(plan, tuned->second.algo)) {
        plan.algo = tuned->second.algo;
        plan.heuristic = tuned->second.heuristic;
        plan.ok = true;
        return plan;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    const size_t ws_max = mm.ws_bytes;
    const bool have_pref = lt_supported(cublasLtMatmulPreferenceCreate(&pref), "matmul preference") &&
        lt_supported(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_max,
                                                          sizeof ws_max), "workspace preference");

    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    if (have_pref &&
        !lt_supported(cublasLtMatmulAlgoGetHeuristic(mm.handle, plan.op, plan.a, plan.b, plan.c, plan.c, pref, 16, rs, &got),
                      "matmul heuristics")) got = 0;
    if (pref != nullptr) lt_supported(cublasLtMatmulPreferenceDestroy(pref), "destroy matmul preference");

    if (got == 0 || !select_algo(plan, mm, rs, got, M >= 1024)) {
        ck(cudaPeekAtLastError(), "select algorithm");
        destroy_plan(plan);
        plan.tried = have_pref && got == 0;
        return plan;
    }
    if (M >= 1024) g_tuned[shape] = TunedAlgo{plan.algo, plan.heuristic};
    plan.ok = true;
    return plan;
}

}  // namespace

size_t dense_lt_scratch_bytes(int64_t max_w_rows, int64_t max_w_cols, int64_t max_act_rows, bool w_planar) {
    if (max_w_rows <= 0 || max_w_cols <= 0 || max_act_rows <= 0) return 0;
    const size_t n_pad = (size_t) ((max_w_rows + 127) / 128) * 128u;
    const size_t m_pad = (size_t) ((max_act_rows + 127) / 128) * 128u;
    const size_t k_pad = (size_t) ((max_w_cols + 127) / 128) * 128u;
    const size_t w_codes_bytes = w_planar ? 0u : align256((size_t) max_w_rows * (size_t) max_w_cols);
    const size_t w_scales_bytes = align256(n_pad * (k_pad >> 5));
    const size_t a_scales_bytes = align256(m_pad * (k_pad >> 5));
    return w_codes_bytes + w_scales_bytes + a_scales_bytes + kLtWorkspaceBytes;
}

void invalidate_dense_lt_cache(const void* lt_scratch) {
    std::lock_guard<std::mutex> lk(g_lt_mu);
    for (int d = 0; d < kMaxDevices; ++d) {
        if (lt_scratch == nullptr || g_unpack[d].scratch == lt_scratch) g_unpack[d] = {};
    }
}

bool try_run_dense_lt(const Product& p, void* stream, int* heuristic) {
    const bool relu = p.relu2_act != nullptr;
    if (p.n != 1 || p.w_mxfp4 || p.swiglu || p.gelu || p.ids != nullptr || p.dst_ids != nullptr ||
        p.dst_f16 != nullptr)
        return false;
    if (p.base == nullptr || p.blobs != nullptr || p.act == nullptr || p.lt_scratch == nullptr)
        return false;
    if (p.w_rows < 512 || p.w_cols < 128 || p.act_rows < 512 || (p.w_rows % 128) != 0 || (p.w_cols % 128) != 0)
        return false;
    if (relu ? (p.relu2_rows < p.act_rows || !(p.relu2_cap > 0) || p.relu2_act == p.act ||
                (reinterpret_cast<uintptr_t>(p.relu2_act) & 3u) != 0u)
             : (!p.dst || p.ld_dst < p.w_rows || (p.ld_dst % 4) != 0))
        return false;

    const uint8_t* w_ptr = p.base + p.w_off;
    if ((reinterpret_cast<uintptr_t>(w_ptr) & (p.w_planar ? 15u : 3u)) != 0u ||
        (reinterpret_cast<uintptr_t>(p.act) & 15u) != 0u ||
        (!relu && (reinterpret_cast<uintptr_t>(p.dst) & 15u) != 0u) ||
        (reinterpret_cast<uintptr_t>(p.lt_scratch) & 255u) != 0u)
        return false;

    // Capture only the custom kernel. It neither synchronizes nor relies on a host-side unpack cache at replay.
    cudaStream_t cu_st = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture{};
    ck(cudaStreamIsCapturing(cu_st, &capture), "query stream capture");
    if (capture != cudaStreamCaptureStatusNone) return false;

    int dev = 0;
    ck(cudaGetDevice(&dev), "get device");
    if (dev < 0 || dev >= kMaxDevices) return false;

    if (!basalt::platform::cublas_library().loaded)
        return false;

    const int64_t N = p.w_rows;
    const int64_t K = p.w_cols;
    const int64_t M = p.act_rows;
    const size_t n_pad = (size_t) ((N + 127) / 128) * 128u;
    const size_t m_pad = (size_t) ((M + 127) / 128) * 128u;
    const size_t w_codes_bytes = p.w_planar ? 0u : align256((size_t) N * (size_t) K);
    const size_t w_scales_bytes = align256(n_pad * (size_t) (K >> 5));
    const size_t a_scales_bytes = align256(m_pad * (size_t) (K >> 5));

    const size_t fixed = w_codes_bytes + w_scales_bytes + a_scales_bytes;
    size_t ws = kLtWorkspaceBytes;
    int64_t strip = M;
    if (relu) {
        // Whole 128-row scale tiles can be sliced without re-swizzling. Prefer a power-of-two strip.
        const size_t row = sizeof(float) * (size_t) N;
        if (p.lt_scratch_bytes < fixed + ws + 512 * row) ws /= 2;
        if (p.lt_scratch_bytes < fixed + ws + 512 * row) return false;
        const size_t capacity = (p.lt_scratch_bytes - fixed - ws) / row;
        strip = 512;
        while (strip * 2 <= M && (size_t) strip * 2 <= capacity) strip *= 2;
        if ((size_t) M <= capacity) strip = M;
    } else if (p.lt_scratch_bytes < fixed + ws) return false;

    auto* base_scr = static_cast<uint8_t*>(p.lt_scratch);
    const uint8_t* w_codes = p.w_planar ? w_ptr : base_scr;
    uint8_t* w_scales = base_scr + w_codes_bytes;
    uint8_t* a_scales_tiled = w_scales + w_scales_bytes;
    uint8_t* lt_ws = a_scales_tiled + a_scales_bytes;
    float* dst = relu ? reinterpret_cast<float*>(lt_ws + ws) : p.dst;

    std::lock_guard<std::mutex> lk(g_lt_mu);
    if (!device_supports_lt_locked(dev))
        return false;
    if (g_lt_handle[dev] == nullptr && !lt_supported(cublasLtCreate(&g_lt_handle[dev]), "create handle")) {
        g_lt_handle[dev] = nullptr;
        return false;
    }

    cublasLtHandle_t handle = g_lt_handle[dev];
    UnpackCache& uc = g_unpack[dev];
    const bool w_hit = uc.scratch == p.lt_scratch && uc.w_ptr == w_ptr &&
                       uc.N == N && uc.K == K && uc.stream == stream && uc.planar == p.w_planar;
    if (!w_hit) {
        const dim3 wgrid((unsigned) (n_pad >> 7), (unsigned) (K >> 7));
        if (p.w_planar) {
            swizzle_scales_lt_kernel<<<wgrid, 128, 0, cu_st>>>(w_ptr + (size_t) N * (size_t) K, N, K, w_scales);
        } else {
            unpack_w_mxfp8_lt_kernel<<<wgrid, 256, 0, cu_st>>>(w_ptr, N, K, base_scr, w_scales);
        }
        ck(cudaGetLastError(), "unpack weights");
    }

    const auto* a_codes = static_cast<const uint8_t*>(p.act);
    const uint8_t* a_scales = a_codes + scale_off(M, K);
    const dim3 agrid((unsigned) (m_pad >> 7), (unsigned) (K >> 7));
    swizzle_scales_lt_kernel<<<agrid, 128, 0, cu_st>>>(a_scales, M, K, a_scales_tiled);
    ck(cudaGetLastError(), "swizzle scales");

    const void* a_sp = w_scales;
    for (int64_t first = 0; first < M; first += strip) {
        const int64_t rows = std::min(strip, M - first);
        const void* b_sp = a_scales_tiled + first * (K >> 5);
        Matmul mm{handle, w_codes, a_codes + first * K, dst, lt_ws, ws, cu_st};
        LtPlan& plan = get_plan_locked(mm, dev, N, K, rows, relu ? N : p.ld_dst, a_sp, b_sp);
        if (!plan.ok) {
            uc = {};
            return false;
        }
        if (!set_scales(plan, a_sp, b_sp) || !mm.launch(plan, plan.algo)) {
            destroy_plan(plan);
            g_tuned.erase(ShapeKey{dev, N, K});
            uc = {};
            return false;
        }
        if (first == 0 && heuristic) *heuristic = plan.heuristic;
        if (relu) quantize_relu2_strip(p, dst, first, rows, cu_st);
    }

    uc = {p.lt_scratch, w_ptr, N, K, stream, p.w_planar};
    return true;
}

}  // namespace basalt::prefill::mxfp8
