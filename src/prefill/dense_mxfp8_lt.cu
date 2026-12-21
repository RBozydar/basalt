// src/prefill/dense_mxfp8_lt.cu - dense MXFP8 cuBLASLt (VEC32_UE8M0) fast path for FP32 and squared-ReLU products (n == 1).
//
// Unpacks block_mxfp8 weights (4 UE8M0 scales + 128 E4M3 codes = 132 B per 128 elements) into contiguous E4M3 codes
// and 128x4 tiled UE8M0 block scales, swizzles row-major activation scales into the same 128x4 layout (activation
// codes are already [M, K] row-major = [K, M] col-major with zero copy), and runs TN cuBLASLt FP32-accumulated
// matmul on a caller-supplied transient scratch buffer. Falls back cleanly to the custom kernel when ineligible,
// disabled, or unsupported by cuBLASLt.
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

bool quantize_relu2_strip(const Product& p, const float* strip, int64_t first, int64_t rows, cudaStream_t stream);

namespace {

constexpr int kBlockBytes = 132;                // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kMaxDevices = 64;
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

// Transforms row-major activation scales a_scales [M, K/32] into cuBLASLt 128x4 tiled UE8M0 scales padded to
// round_up(M, 128) with zero-fill and 0xFF sanitization. Each 128-thread CTA writes one 512-byte tile coalesced.
__global__ void swizzle_a_scales_lt_kernel(const uint8_t* __restrict__ a_scales, int64_t M, int64_t K,
                                           uint8_t* __restrict__ a_scales_tiled) {
    const int64_t tile_m = blockIdx.x;
    const int64_t g = blockIdx.y;
    const int64_t k_blocks = K >> 7;
    const int tid = (int) threadIdx.x;
    const int r_in_32 = tid >> 2;
    const int sub_block = tid & 3;
    const int64_t r = tile_m * 128 + (sub_block << 5) + r_in_32;
    uint32_t s4 = 0u;
    if (r < M) {
        const uint32_t v = *reinterpret_cast<const uint32_t*>(
            a_scales + (size_t) r * (size_t) (K >> 5) + ((size_t) g << 2));
        s4 = v & ~__vcmpeq4(v, 0xffffffffu);
    }
    const size_t tile_idx = (size_t) tile_m * (size_t) k_blocks + (size_t) g;
    reinterpret_cast<uint32_t*>(a_scales_tiled + tile_idx * 512)[tid] = s4;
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

bool lt_env_disabled() {
    static const bool off = [] {
        const char* v = std::getenv("BASALT_MXFP8_NO_LT");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return off;
}

void destroy_plan(LtPlan& p) {
    if (p.op != nullptr) {
        cublasLtMatmulDescDestroy(p.op);
        p.op = nullptr;
    }
    if (p.a != nullptr) {
        cublasLtMatrixLayoutDestroy(p.a);
        p.a = nullptr;
    }
    if (p.b != nullptr) {
        cublasLtMatrixLayoutDestroy(p.b);
        p.b = nullptr;
    }
    if (p.c != nullptr) {
        cublasLtMatrixLayoutDestroy(p.c);
        p.c = nullptr;
    }
}

bool device_supports_lt_locked(int dev) {
    if (g_cc_major[dev] == 0) {
        int major = -1;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            g_cc_major[dev] = -1;
        } else {
            g_cc_major[dev] = major;
        }
    }
    return g_cc_major[dev] >= 10;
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
        return cublasLtMatmul(handle, p.op, &alpha, weights, p.a, act, p.b, &beta, dst, p.c, dst, p.c,
                              &algo, ws, ws_bytes, stream) == CUBLAS_STATUS_SUCCESS;
    }
};

// Only the first uncaptured call times candidates. beta=0 lets each trial reuse the real output.
bool select_algo(LtPlan& p, const Matmul& mm, const cublasLtMatmulHeuristicResult_t* rs, int got, bool tune) {
    cudaEvent_t start = nullptr, stop = nullptr;
    if (tune && (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&stop) != cudaSuccess)) {
        (void) cudaGetLastError();
        tune = false;
    }
    float best = 0;
    int probed = 0;
    for (int i = 0; i < got; ++i) {
        cublasLtMatmulHeuristicResult_t check{};
        if (rs[i].state != CUBLAS_STATUS_SUCCESS || rs[i].workspaceSize > mm.ws_bytes ||
            cublasLtMatmulAlgoCheck(mm.handle, p.op, p.a, p.b, p.c, p.c, &rs[i].algo, &check) != CUBLAS_STATUS_SUCCESS ||
            check.state != CUBLAS_STATUS_SUCCESS || check.workspaceSize > mm.ws_bytes)
            continue;
        // A parallel K reduction changes rounding before the MXFP8 quantizer.
        int32_t splits = 0;
        size_t written = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                 &splits, sizeof splits, &written) != CUBLAS_STATUS_SUCCESS ||
            splits > 1) continue;
        if (tune) {
            float ms = 0;
            if (!mm.launch(p, rs[i].algo) || cudaEventRecord(start, mm.stream) != cudaSuccess ||
                !mm.launch(p, rs[i].algo) ||
                cudaEventRecord(stop, mm.stream) != cudaSuccess || cudaEventSynchronize(stop) != cudaSuccess ||
                cudaEventElapsedTime(&ms, start, stop) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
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
    if (stop) cudaEventDestroy(stop);
    if (start) cudaEventDestroy(start);
    return p.heuristic >= 0;
}

LtPlan& get_plan_locked(const Matmul& mm, int dev, int64_t N, int64_t K, int64_t M, int64_t ld_dst,
                        const void* a_sp, const void* b_sp) {
    LtPlan& plan = g_plans[PlanKey{dev, N, K, M, ld_dst, mm.ws_bytes}];
    if (plan.tried) return plan;
    plan.tried = true;

    const cublasOperation_t ta = CUBLAS_OP_T;
    const cublasOperation_t tb = CUBLAS_OP_N;
    const int32_t smode = (int32_t) CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    bool ok =
        cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof smode) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof smode) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sp, sizeof a_sp) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sp, sizeof b_sp) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_8F_E4M3, (uint64_t) K, (uint64_t) M, K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_32F, (uint64_t) N, (uint64_t) M, ld_dst) == CUBLAS_STATUS_SUCCESS;

    if (ok) {
        const auto it = g_tuned.find(ShapeKey{dev, N, K});
        if (it != g_tuned.end()) {
            cublasLtMatmulHeuristicResult_t check{};
            if (cublasLtMatmulAlgoCheck(mm.handle, plan.op, plan.a, plan.b, plan.c, plan.c, &it->second.algo, &check) ==
                    CUBLAS_STATUS_SUCCESS &&
                check.state == CUBLAS_STATUS_SUCCESS && check.workspaceSize <= mm.ws_bytes) {
                plan.algo = it->second.algo;
                plan.heuristic = it->second.heuristic;
                plan.ok = true;
                return plan;
            }
        }
    }

    cublasLtMatmulPreference_t pref = nullptr;
    const size_t ws_max = mm.ws_bytes;
    ok = ok && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_max, sizeof ws_max) ==
             CUBLAS_STATUS_SUCCESS;

    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    if (ok) {
        ok = cublasLtMatmulAlgoGetHeuristic(mm.handle, plan.op, plan.a, plan.b, plan.c, plan.c, pref, 16, rs, &got) ==
             CUBLAS_STATUS_SUCCESS;
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);

    if (!ok || !select_algo(plan, mm, rs, got, M >= 1024)) {
        destroy_plan(plan);
        (void) cudaGetLastError();
        plan.ok = false;
        return plan;
    }
    if (M >= 1024) g_tuned[ShapeKey{dev, N, K}] = TunedAlgo{plan.algo, plan.heuristic};
    plan.ok = true;
    return plan;
}

}  // namespace

size_t dense_lt_scratch_bytes(int64_t max_w_rows, int64_t max_w_cols, int64_t max_act_rows) {
    if (max_w_rows <= 0 || max_w_cols <= 0 || max_act_rows <= 0) return 0;
    const size_t n_pad = (size_t) ((max_w_rows + 127) / 128) * 128u;
    const size_t m_pad = (size_t) ((max_act_rows + 127) / 128) * 128u;
    const size_t k_pad = (size_t) ((max_w_cols + 127) / 128) * 128u;
    const size_t w_codes_bytes = align256((size_t) max_w_rows * (size_t) max_w_cols);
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
    if (lt_env_disabled())
        return false;

    const uint8_t* w_ptr = p.base + p.w_off;
    if ((reinterpret_cast<uintptr_t>(w_ptr) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(p.act) & 15u) != 0u ||
        (!relu && (reinterpret_cast<uintptr_t>(p.dst) & 15u) != 0u) ||
        (reinterpret_cast<uintptr_t>(p.lt_scratch) & 255u) != 0u)
        return false;

    // Capture only the custom kernel. It neither synchronizes nor relies on a host-side unpack cache at replay.
    cudaStream_t cu_st = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture{};
    if (cudaStreamIsCapturing(cu_st, &capture) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (capture != cudaStreamCaptureStatusNone) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
        (void) cudaGetLastError();
        return false;
    }

    if (!basalt::platform::cublas_library().loaded)
        return false;

    const int64_t N = p.w_rows;
    const int64_t K = p.w_cols;
    const int64_t M = p.act_rows;
    const size_t n_pad = (size_t) ((N + 127) / 128) * 128u;
    const size_t m_pad = (size_t) ((M + 127) / 128) * 128u;
    const size_t w_codes_bytes = align256((size_t) N * (size_t) K);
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
    uint8_t* w_codes = base_scr;
    uint8_t* w_scales = base_scr + w_codes_bytes;
    uint8_t* a_scales_tiled = w_scales + w_scales_bytes;
    uint8_t* lt_ws = a_scales_tiled + a_scales_bytes;
    float* dst = relu ? reinterpret_cast<float*>(lt_ws + ws) : p.dst;

    std::lock_guard<std::mutex> lk(g_lt_mu);
    if (!device_supports_lt_locked(dev))
        return false;
    if (g_lt_handle[dev] == nullptr) {
        if (cublasLtCreate(&g_lt_handle[dev]) != CUBLAS_STATUS_SUCCESS) {
            g_lt_handle[dev] = nullptr;
            (void) cudaGetLastError();
            return false;
        }
    }

    cublasLtHandle_t handle = g_lt_handle[dev];
    UnpackCache& uc = g_unpack[dev];
    const bool w_hit = uc.scratch == p.lt_scratch && uc.w_ptr == w_ptr &&
                       uc.N == N && uc.K == K && uc.stream == stream;
    if (!w_hit) {
        const dim3 wgrid((unsigned) (n_pad >> 7), (unsigned) (K >> 7));
        unpack_w_mxfp8_lt_kernel<<<wgrid, 256, 0, cu_st>>>(w_ptr, N, K, w_codes, w_scales);
        if (cudaGetLastError() != cudaSuccess) {
            uc = {};
            return false;
        }
    }

    const auto* a_codes = static_cast<const uint8_t*>(p.act);
    const uint8_t* a_scales = a_codes + scale_off(M, K);
    const dim3 agrid((unsigned) (m_pad >> 7), (unsigned) (K >> 7));
    swizzle_a_scales_lt_kernel<<<agrid, 128, 0, cu_st>>>(a_scales, M, K, a_scales_tiled);
    if (cudaGetLastError() != cudaSuccess) {
        uc = {};
        return false;
    }

    const void* a_sp = w_scales;
    for (int64_t first = 0; first < M; first += strip) {
        const int64_t rows = std::min(strip, M - first);
        const void* b_sp = a_scales_tiled + first * (K >> 5);
        Matmul mm{handle, w_codes, a_codes + first * K, dst, lt_ws, ws, cu_st};
        LtPlan& plan = get_plan_locked(mm, dev, N, K, rows, relu ? N : p.ld_dst, a_sp, b_sp);
        if (!plan.ok ||
            cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sp, sizeof a_sp) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sp, sizeof b_sp) !=
                CUBLAS_STATUS_SUCCESS || !mm.launch(plan, plan.algo)) {
            plan.ok = false;
            destroy_plan(plan);
            uc = {};
            (void) cudaGetLastError();
            return false;
        }
        if (first == 0 && heuristic) *heuristic = plan.heuristic;
        if (relu && !quantize_relu2_strip(p, dst, first, rows, cu_st)) {
            uc = {};
            return false;
        }
    }

    uc = {p.lt_scratch, w_ptr, N, K, stream};
    return true;
}

}  // namespace basalt::prefill::mxfp8
