// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (basalt/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's scores and top-k, and the attention over the chosen keys. A row's work is split by its own key count only, so
// its bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "sdsa_attend.cuh"
#include "sdsa_topk.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float pow2_scale(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t float4_to_e4m3x4(float4 v) {
    const uint16_t lo = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.x, v.y), __NV_SATFINITE, __NV_E4M3);
    const uint16_t hi = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.z, v.w), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t) lo | ((uint32_t) hi << 16);
}
__device__ __forceinline__ float from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
}

__device__ float fp8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = to_e4m3(x[i] * inv);
    return s;
}

__device__ float int8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = warp_max(a) / 127.0f;
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = (uint8_t) (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(x[i] * inv)));
    return s;
}

// A warp per (row, group of 128): groups 0, 1 the key's, 2, 3 the value's.
__device__ void kv_store_stage(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                               const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    const KvFmt f = (KvFmt) fmt;
    uint8_t* row = cache + (size_t) pos[r] * cs;
    if (f == KvFmt::Bf16) {
        uint16_t* b = reinterpret_cast<uint16_t*>(row) + g * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = __float_as_uint(x[i]);
            b[lane + 32 * i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return;
    }
    const float s = f == KvFmt::Fp8 ? fp8_group(x, row + g * 128, lane) : int8_group(x, row + g * 128, lane);
    if (lane == 0) reinterpret_cast<float*>(row + 2 * kSdsaHeadDim)[g] = s;
}

__device__ __forceinline__ SdsaSeg find_sdsa_seg(const SdsaSeg* __restrict__ segs, int nseg, int r) {
    if (nseg <= 8) {
        int k = 0;
        while (k + 1 < nseg && r >= segs[k + 1].row0) ++k;
        return segs[k];
    }
    int lo = 0, hi = nseg - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (r >= segs[mid].row0) lo = mid;
        else hi = mid - 1;
    }
    return segs[lo];
}

__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    bk::pdl_wait();
    kv_store_stage(k, v, ld, pos, cache, cs, fmt);
}

__global__ void kv_store_segs_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                     const int32_t* __restrict__ pos, const SdsaSeg* __restrict__ segs, int nseg,
                                     int64_t kv_off, int64_t cs, int fmt) {
    bk::pdl_wait();
    const SdsaSeg sg = find_sdsa_seg(segs, nseg, (int) blockIdx.x);
    kv_store_stage(k, v, ld, pos, sg.kv + kv_off, cs, fmt);
}

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
template <bool OUT_E4M3>
__device__ void idx_prepare_stage(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                  const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                  const int32_t* __restrict__ pos, int heads, float head_scale,
                                  uint8_t* __restrict__ idx, int64_t cs, void* __restrict__ q_out, float* __restrict__ qw) {
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w == 0) {
        const float* x = kw + (size_t) r * ld_kw;
        float v[4], s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            s += v[i];
        }
        const float mean = warp_sum(s) / (float) kIdxDim;
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
        const float inv = 1.0f / sqrtf(warp_sum(var) / (float) kIdxDim + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * inv * kn[lane + 32 * i] + kb[lane + 32 * i];
        uint8_t* row = idx + (size_t) pos[r] * cs;
        const float sc = fp8_group(v, row, lane);
        if (lane == 0) *reinterpret_cast<float*>(row + kIdxDim) = sc;
        return;
    }
    const int h = w - 1;
    if (h >= heads) return;
    const float* x = q + ((size_t) r * heads + h) * kIdxDim;
    float v[4], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = x[lane + 32 * i];
        a = fmaxf(a, fabsf(v[i]));
    }
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    if constexpr (OUT_E4M3) {
        uint8_t* o = static_cast<uint8_t*>(q_out) + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[lane + 32 * i] = to_e4m3(v[i] * inv);
    } else {
        float* o = static_cast<float*>(q_out) + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[lane + 32 * i] = from_e4m3(to_e4m3(v[i] * inv));
    }
    if (lane == 0) qw[(size_t) r * heads + h] = kw[(size_t) r * ld_kw + kIdxDim + h] * s * head_scale;
}

__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale,
                                   uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    bk::pdl_wait();
    idx_prepare_stage<false>(q, kw, ld_kw, kn, kb, eps, pos, heads, head_scale, idx, cs, qf, qw);
}

__global__ void idx_prepare_e4m3_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                        const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                        const int32_t* __restrict__ pos, int heads, float head_scale,
                                        uint8_t* __restrict__ idx, int64_t cs, uint8_t* __restrict__ q8,
                                        float* __restrict__ qw) {
    bk::pdl_wait();
    idx_prepare_stage<true>(q, kw, ld_kw, kn, kb, eps, pos, heads, head_scale, idx, cs, q8, qw);
}

__global__ void idx_prepare_e4m3_segs_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                             const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                             const int32_t* __restrict__ pos, int heads, float head_scale,
                                             const SdsaSeg* __restrict__ segs, int nseg, int64_t idx_off, int64_t cs,
                                             uint8_t* __restrict__ q8, float* __restrict__ qw) {
    bk::pdl_wait();
    const SdsaSeg sg = find_sdsa_seg(segs, nseg, (int) blockIdx.x);
    idx_prepare_stage<true>(q, kw, ld_kw, kn, kb, eps, pos, heads, head_scale, sg.idx + idx_off, cs, q8, qw);
}

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    constexpr unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z),
                   "h"(z));
}

constexpr int kIdxHeads = 4;
constexpr int kScoreKeys = 64, kScoreWarps = 8, kScoreRows = kScoreWarps * 16 / kIdxHeads;
constexpr int kKeyWords = kIdxDim / 4 + 1;
constexpr int kKeyVecs = kIdxDim / 16;   // 8 uint4s (128 bytes) per key
static_assert(kTopChunkKeys == kIdxScoreChunkKeys);
template <int kKeys, int kThreads>
constexpr int kKeyTileLoads = (kKeys * kKeyWords + kThreads - 1) / kThreads;
__device__ void idx_gather_keys_e4m3_stage(const uint8_t* idx, int64_t cs, int n, uint4* codes, float* scales,
                                          int k, int lane) {
    if (k >= n) return;
    const uint8_t* src = idx + (size_t) k * cs;
    if ((((uintptr_t) idx | (uintptr_t) cs) & 15u) == 0) {
        if (lane < kKeyVecs) codes[(size_t) k * kKeyVecs + lane] = reinterpret_cast<const uint4*>(src)[lane];
    } else {
        reinterpret_cast<uint32_t*>(codes)[(size_t) k * (kIdxDim / 4) + lane] =
            reinterpret_cast<const uint32_t*>(src)[lane];
    }
    if (lane == 0) scales[k] = *reinterpret_cast<const float*>(src + kIdxDim);
}
__global__ void idx_gather_keys_e4m3_kernel(const uint8_t* idx, int64_t cs, int k0, int n, uint4* codes, float* scales,
                                            const int32_t* last_pos) {
    bk::pdl_wait();
    if (last_pos) n = min(n, *last_pos - k0 + 1);
    idx_gather_keys_e4m3_stage(idx, cs, n, codes, scales, blockIdx.x * 4 + (threadIdx.x >> 5), threadIdx.x & 31);
}

__device__ __forceinline__ unsigned sdsa_smem_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void sdsa_cp_async16_z(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(sdsa_smem_addr(dst)), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void sdsa_cp_async4_z(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 ::"r"(sdsa_smem_addr(dst)), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void sdsa_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void sdsa_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void sdsa_prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
}
// Swizzle a 128-byte row across 16-byte chunks so 8 consecutive rows hit all 32 shared banks without conflict.
__device__ __forceinline__ int sw128(int row, int byte_off) { return byte_off ^ ((row & 7) << 4); }

// Stage a key tile directly into swizzled shared memory via cp.async (16B .cg when 16B-aligned, 4B .ca otherwise).
// Out-of-range keys pass src_bytes = 0 so hardware zero-fills shared memory without issuing a global load.
template <int kKeys, int kThreads>
__device__ __forceinline__ void key_tile_cpasync(bool aligned16, const uint8_t* __restrict__ idx, int64_t cs,
                                                 int64_t key0, int64_t n, uint8_t (*sb)[kIdxDim], float* sks,
                                                 const float* k_scales = nullptr) {
    const int tid = (int) threadIdx.x;
    if (aligned16) {
        static_assert((kKeys * kKeyVecs) % kThreads == 0 && kKeys <= kThreads);
        const int c4 = tid & (kKeyVecs - 1);
        const int kk0 = tid >> 3;
        constexpr int kKeysPerIter = kThreads / kKeyVecs;
#pragma unroll
        for (int it = 0; it < kKeys * kKeyVecs / kThreads; ++it) {
            const int kk = kk0 + it * kKeysPerIter;
            const int64_t key = key0 + kk;
            const int64_t ckey = key < n ? key : (n - 1);
            sdsa_cp_async16_z(&sb[kk][sw128(kk, c4 * 16)], idx + (size_t) ckey * cs + (size_t) c4 * 16,
                              key < n ? 16 : 0);
        }
        if (tid < kKeys) {
            const int64_t skey = key0 + tid;
            const int64_t ckey = skey < n ? skey : (n - 1);
            const void* src = k_scales ? static_cast<const void*>(k_scales + ckey) : idx + (size_t) ckey * cs + kIdxDim;
            sdsa_cp_async4_z(&sks[tid], src, skey < n ? 4 : 0);
        }
    } else {
#pragma unroll
        for (int it = 0; it < kKeyTileLoads<kKeys, kThreads>; ++it) {
            const int i = tid + it * kThreads;
            if (i < kKeys * kKeyWords) {
                const int kk = i / kKeyWords, c = i % kKeyWords;
                const int64_t key = key0 + kk;
                const int64_t ckey = key < n ? key : (n - 1);
                const int sz = key < n ? 4 : 0;
                if (c < kIdxDim / 4) sdsa_cp_async4_z(&sb[kk][sw128(kk, 4 * c)], idx + (size_t) ckey * cs + 4 * c, sz);
                else sdsa_cp_async4_z(&sks[kk], k_scales ? static_cast<const void*>(k_scales + ckey) : idx + (size_t) ckey * cs + kIdxDim, sz);
            }
        }
    }
}

// Prefetch code lines and the strided scale lines. Planar scales are loaded together by cp.async.
template <int kKeys>
__device__ __forceinline__ void key_tile_prefetch_one(const uint8_t* __restrict__ idx, int64_t cs, int64_t pf_key0,
                                                      int64_t limit, bool planar = false) {
    const int tid = (int) threadIdx.x;
    if (tid < (planar ? kKeys : 2 * kKeys)) {
        const int kk = tid & (kKeys - 1);
        const int byte_off = (tid >= kKeys) ? kIdxDim : 0;
        const int64_t key = pf_key0 + kk;
        if (key < limit) sdsa_prefetch_l2(idx + (size_t) key * cs + byte_off);
    }
}

template <bool Q_E4M3, int kRowsTile, int kThreads>
__device__ __forceinline__ void q_tile_load(const void* __restrict__ q_ptr, int r0, int rows, uint8_t (*sa)[kIdxDim]) {
    if constexpr (Q_E4M3) {
        const uint8_t* __restrict__ q8 = static_cast<const uint8_t*>(q_ptr);
        const bool aligned_q = (((uintptr_t) q8) & 15u) == 0u;
        if (aligned_q) {
            constexpr int kVecs = kRowsTile * kIdxHeads * kKeyVecs;
            for (int i = (int) threadIdx.x; i < kVecs; i += kThreads) {
                const int ar = i >> 3, c4 = i & 7;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r0 + ar / kIdxHeads < rows)
                    v = *reinterpret_cast<const uint4*>(q8 + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + (size_t) c4 * 16);
                *reinterpret_cast<uint4*>(&sa[ar][sw128(ar, c4 * 16)]) = v;
            }
        } else {
            for (int i = (int) threadIdx.x; i < kRowsTile * kIdxHeads * (kIdxDim / 4); i += kThreads) {
                const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
                uint32_t w = 0u;
                if (r0 + ar / kIdxHeads < rows) {
                    const uint8_t* p = q8 + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c;
                    w = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
                }
                *reinterpret_cast<uint32_t*>(&sa[ar][sw128(ar, 4 * c)]) = w;
            }
        }
    } else {
        const float* __restrict__ qf = static_cast<const float*>(q_ptr);
        for (int i = (int) threadIdx.x; i < kRowsTile * kIdxHeads * (kIdxDim / 4); i += kThreads) {
            const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
            uint32_t w = 0u;
            if (r0 + ar / kIdxHeads < rows) {
                const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
                w = float4_to_e4m3x4(v);
            }
            *reinterpret_cast<uint32_t*>(&sa[ar][sw128(ar, 4 * c)]) = w;
        }
    }
}

template <bool Q_E4M3>
__device__ void idx_scores_wide_stage(const void* __restrict__ q_ptr, const float* __restrict__ qw,
                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                      const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld,
                                      int r0, int tpb, int64_t key_begin = 0, int64_t key_end = INT64_MAX,
                                      const float* k_scales = nullptr) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = min(n, key_end);
    }
    __shared__ __align__(16) uint8_t sa[kScoreRows * kIdxHeads][kIdxDim];
    __shared__ __align__(16) uint8_t sb[2][kScoreKeys][kIdxDim];
    __shared__ float sks[2][kScoreKeys];
    __syncthreads();
    const int64_t n_keys = s_n - key_begin, t0 = (int64_t) blockIdx.x * tpb;
    const int64_t total_tiles = (n_keys + kScoreKeys - 1) / kScoreKeys;
    if (t0 >= total_tiles) return;
    const int n_tiles = (int) min((int64_t) tpb, total_tiles - t0);
    const int64_t key_limit = min((t0 + n_tiles) * (int64_t) kScoreKeys, n_keys);
    const bool aligned16 = ((((uintptr_t) idx) | (uintptr_t) cs) & 15u) == 0u;
    key_tile_cpasync<kScoreKeys, kScoreWarps * 32>(aligned16, idx, cs, t0 * kScoreKeys, n_keys, sb[0], sks[0], k_scales);
    sdsa_cp_commit();
    q_tile_load<Q_E4M3, kScoreRows, kScoreWarps * 32>(q_ptr, r0, rows, sa);
    if (n_tiles > 1) key_tile_prefetch_one<kScoreKeys>(idx, cs, (t0 + 1) * kScoreKeys, key_limit, k_scales != nullptr);
    if (n_tiles > 2) key_tile_prefetch_one<kScoreKeys>(idx, cs, (t0 + 2) * kScoreKeys, key_limit, k_scales != nullptr);
    const int g = lane >> 2, t_lane = lane & 3, h = g & 3;
    int r_out[2];
    float w_out[2];
    int64_t n_out[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + warp * (16 / kIdxHeads) + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r] + 1 > top_k;
        r_out[half] = r;
        w_out[half] = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        n_out[half] = live ? min((int64_t) pos[r] + 1, key_end) : 0;
    }
    __syncthreads();
    uint32_t qreg[kIdxDim / 32][4];
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        const int o0 = sw128(g, ks * 32 + 4 * t_lane), o1 = sw128(g, ks * 32 + 16 + 4 * t_lane);
        qreg[ks][0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][o0]);
        qreg[ks][1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][o0]);
        qreg[ks][2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][o1]);
        qreg[ks][3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][o1]);
    }
    for (int ti = 0; ti < n_tiles; ++ti) {
        sdsa_cp_wait<0>();
        __syncthreads();
        if (ti + 1 < n_tiles) {
            key_tile_cpasync<kScoreKeys, kScoreWarps * 32>(aligned16, idx, cs, (t0 + ti + 1) * kScoreKeys, n_keys,
                                                           sb[(ti + 1) & 1], sks[(ti + 1) & 1], k_scales);
            sdsa_cp_commit();
        }
        if (ti + 3 < n_tiles) key_tile_prefetch_one<kScoreKeys>(idx, cs, (t0 + ti + 3) * kScoreKeys, key_limit,
                                                               k_scales != nullptr);
        const int st = ti & 1;
        const int64_t key0 = key_begin + (t0 + ti) * kScoreKeys;
        float acc[kScoreKeys / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < kIdxDim / 32; ++ks) {
            const int o0 = sw128(g, ks * 32 + 4 * t_lane);
            const int o1 = sw128(g, ks * 32 + 16 + 4 * t_lane);
#pragma unroll
            for (int j = 0; j < kScoreKeys / 8; ++j) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[st][j * 8 + g][o0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[st][j * 8 + g][o1]);
                mma_e4m3(acc[j], qreg[ks], b0, b1);
            }
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = r_out[half];
            const float w = w_out[half];
            const int64_t n = n_out[half];
#pragma unroll
            for (int j = 0; j < kScoreKeys / 8; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    const int kk = j * 8 + 2 * t_lane + e;
                    if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + (key0 - key_begin) + kk] = v * sks[st][kk];
                }
        }
    }
}
template <bool Q_E4M3>
__global__ void __launch_bounds__(kScoreWarps * 32, 2) idx_scores_kernel(
    const void* __restrict__ q_ptr, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows, int top_k,
    const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld, int tpb, int64_t key_begin,
    int64_t key_end, const float* k_scales) {
    bk::pdl_wait();
    idx_scores_wide_stage<Q_E4M3>(q_ptr, qw, pos, rows, top_k, idx, cs, scores, ld, (int) blockIdx.y * kScoreRows, tpb,
                                  key_begin, key_end, k_scales);
}

__global__ void __launch_bounds__(kScoreWarps * 32, 2) idx_scores_wide_segs_kernel(
    const uint8_t* __restrict__ q8, const float* __restrict__ qw, const int32_t* __restrict__ pos, int top_k,
    const SdsaSeg* __restrict__ segs, int64_t idx_off, int64_t cs, float* __restrict__ scores, int64_t ld,
    int score_row0, int tpb) {
    bk::pdl_wait();
    const SdsaSeg sg = segs[blockIdx.z];
    const int r0 = (int) blockIdx.y * kScoreRows;
    if (r0 >= sg.rows) return;
    idx_scores_wide_stage<true>(q8 + (size_t) sg.row0 * kIdxHeads * kIdxDim, qw + (size_t) sg.row0 * kIdxHeads,
                                pos + sg.row0, sg.rows, top_k, sg.idx + idx_off, cs,
                                scores + (size_t) (sg.row0 - score_row0) * ld, ld, r0, tpb);
}

// Narrow (decode) stage: 4 rows x 64 keys per tile, 4 warps (16 keys/warp), 2-stage cp.async pipeline, 4 blocks/SM.
constexpr int kDecScoreWarps = 4, kDecScoreRows = 4, kDecScoreKeys = 64, kDecWarpKeys = kDecScoreKeys / kDecScoreWarps;
template <bool Q_E4M3>
__device__ void idx_scores_decode_stage(const void* __restrict__ q_ptr, const float* __restrict__ qw,
                                        const int32_t* __restrict__ pos, int rows, int top_k,
                                        const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores,
                                        int64_t ld, int r0, int tpb) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kDecScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint8_t sa[kDecScoreRows * kIdxHeads][kIdxDim];
    __shared__ __align__(16) uint8_t sb[2][kDecScoreKeys][kIdxDim];
    __shared__ float sks[2][kDecScoreKeys];
    __syncthreads();
    const int64_t n_all = s_n;
    const int64_t t0 = (int64_t) blockIdx.x * tpb;
    const int64_t total_tiles = (n_all + kDecScoreKeys - 1) / kDecScoreKeys;
    if (t0 >= total_tiles) return;
    const int n_tiles = (int) min((int64_t) tpb, total_tiles - t0);
    const int64_t key_limit = min((t0 + n_tiles) * (int64_t) kDecScoreKeys, n_all);
    const bool aligned16 = ((((uintptr_t) idx) | (uintptr_t) cs) & 15u) == 0u;

    key_tile_cpasync<kDecScoreKeys, kDecScoreWarps * 32>(aligned16, idx, cs, t0 * kDecScoreKeys, n_all, sb[0], sks[0]);
    sdsa_cp_commit();
    q_tile_load<Q_E4M3, kDecScoreRows, kDecScoreWarps * 32>(q_ptr, r0, rows, sa);
    if (n_tiles > 1) key_tile_prefetch_one<kDecScoreKeys>(idx, cs, (t0 + 1) * kDecScoreKeys, key_limit);
    if (n_tiles > 2) key_tile_prefetch_one<kDecScoreKeys>(idx, cs, (t0 + 2) * kDecScoreKeys, key_limit);

    const int g = lane >> 2, t_lane = lane & 3, h = g & 3;
    const int wbase = warp * kDecWarpKeys;
    int r_out[2];
    float w_out[2];
    int64_t n_out[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r] + 1 > top_k;
        r_out[half] = r;
        w_out[half] = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        n_out[half] = live ? (int64_t) pos[r] + 1 : 0;
    }

    for (int ti = 0; ti < n_tiles; ++ti) {
        sdsa_cp_wait<0>();
        __syncthreads();
        if (ti + 1 < n_tiles) {
            key_tile_cpasync<kDecScoreKeys, kDecScoreWarps * 32>(aligned16, idx, cs, (t0 + ti + 1) * kDecScoreKeys, n_all,
                                                                 sb[(ti + 1) & 1], sks[(ti + 1) & 1]);
            sdsa_cp_commit();
        }
        if (ti + 3 < n_tiles) key_tile_prefetch_one<kDecScoreKeys>(idx, cs, (t0 + ti + 3) * kDecScoreKeys, key_limit);

        const int st = ti & 1;
        const int64_t key0 = (t0 + ti) * kDecScoreKeys;
        float acc[kDecWarpKeys / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < kIdxDim / 32; ++ks) {
            const int o0 = sw128(g, ks * 32 + 4 * t_lane);
            const int o1 = sw128(g, ks * 32 + 16 + 4 * t_lane);
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sa[g][o0]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][o0]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sa[g][o1]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][o1]);
#pragma unroll
            for (int j = 0; j < kDecWarpKeys / 8; ++j) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[st][wbase + j * 8 + g][o0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[st][wbase + j * 8 + g][o1]);
                mma_e4m3(acc[j], a, b0, b1);
            }
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = r_out[half];
            const float w = w_out[half];
            const int64_t n = n_out[half];
#pragma unroll
            for (int j = 0; j < kDecWarpKeys / 8; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    const int kk = wbase + j * 8 + 2 * t_lane + e;
                    if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[st][kk];
                }
        }
    }
}

template <bool Q_E4M3>
__global__ void __launch_bounds__(kDecScoreWarps * 32, 4) idx_scores_decode_kernel(
    const void* __restrict__ q_ptr, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows, int top_k,
    const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld, int tpb) {
    bk::pdl_wait();
    idx_scores_decode_stage<Q_E4M3>(q_ptr, qw, pos, rows, top_k, idx, cs, scores, ld, (int) blockIdx.y * kDecScoreRows, tpb);
}

__global__ void __launch_bounds__(kDecScoreWarps * 32, 4) idx_scores_decode_segs_kernel(
    const uint8_t* __restrict__ q8, const float* __restrict__ qw, const int32_t* __restrict__ pos, int top_k,
    const SdsaSeg* __restrict__ segs, int64_t idx_off, int64_t cs, float* __restrict__ scores, int64_t ld,
    int score_row0, int tpb) {
    bk::pdl_wait();
    const SdsaSeg sg = segs[blockIdx.z];
    const int r0 = (int) blockIdx.y * kDecScoreRows;
    if (r0 >= sg.rows) return;
    idx_scores_decode_stage<true>(q8 + (size_t) sg.row0 * kIdxHeads * kIdxDim, qw + (size_t) sg.row0 * kIdxHeads,
                                  pos + sg.row0, sg.rows, top_k, sg.idx + idx_off, cs,
                                  scores + (size_t) (sg.row0 - score_row0) * ld, ld, r0, tpb);
}

template <KvFmt F>
__global__ void __launch_bounds__(kAttnThreads, 2) attend_kernel(const float* __restrict__ q, int64_t ld_q,
                                                                 const int32_t* __restrict__ pos,
                                                                 const int32_t* __restrict__ sel, int heads, int top_k,
                                                                 float scale, const uint8_t* __restrict__ cache0,
                                                                 const uint8_t* const* __restrict__ row_cache, int64_t cs,
                                                                 int chunks, Part* __restrict__ parts,
                                                                 float* __restrict__ outs, int r0) {
    bk::pdl_wait();
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r0 + blockIdx.y] : cache0;
    attend_tiles_stage<F, false>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, chunks, parts, outs, nullptr, r0);
}

constexpr int kRowBlocksPerSm = 2;

template <KvFmt F>
__global__ void __launch_bounds__(kAttnThreads, kRowBlocksPerSm) attend_rows_kernel(const float* __restrict__ q, int64_t ld_q,
                                                                      const int32_t* __restrict__ pos,
                                                                      const int32_t* __restrict__ sel, int heads,
                                                                      int top_k, float scale,
                                                                      const uint8_t* __restrict__ cache, int64_t cs,
                                                                      float* __restrict__ out, int r0) {
    attend_tiles_stage<F, true>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, 1, nullptr, nullptr, out, r0);
}

template <bool Q8>
__global__ void __launch_bounds__(kAttnThreads) merge_kernel(const int32_t* __restrict__ pos, int heads, int top_k,
                                                             int chunks, const Part* __restrict__ parts,
                                                             const float* __restrict__ outs, float* __restrict__ out,
                                                             bk::Q81Fm* __restrict__ out_q8, int r0) {
    bk::pdl_wait();
    merge_stage<Q8>(pos, heads, top_k, chunks, parts, outs, out, out_q8, r0);
}

int attn_chunks(int top_k, int64_t max_keys) {
    const int64_t nk = std::min<int64_t>(top_k, max_keys);
    return (int) ((nk + kAttnChunk - 1) / kAttnChunk);
}

int multiprocessors(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    if (dev < 0 || dev >= 64) return 1;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = 1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v;
}

__global__ void __launch_bounds__(256) layernorm_q8_1_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                             const float* __restrict__ b, int n, float eps,
                                                             bk::Q81Fm* __restrict__ out_q8) {
    bk::pdl_wait();
    layernorm_q8_1_stage(x, w, b, n, eps, out_q8, (int) blockIdx.x);
}

int score_tiles_per_block(int64_t n_key_tiles, int64_t row_blocks, bool decode, cudaStream_t st) {
    const int64_t min_wave = (int64_t) (decode ? 4 : 3) * (int64_t) multiprocessors(st);
    const int64_t total_tiles = n_key_tiles * row_blocks;
    int tpb = 1;
    if (total_tiles >= min_wave * 8) tpb = 8;
    else if (total_tiles >= min_wave * 4) tpb = 4;
    else if (total_tiles >= min_wave * 2) tpb = 2;
    return tpb;
}

template <bool Q_E4M3>
void launch_idx_scores(const void* q_ptr, const float* qw, const int32_t* pos, int rows, int heads, int top_k,
                       const SdsaCache& c, int64_t max_keys, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores: the indexer has 4 heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    if (rows <= 8) {
        const int64_t n_key_tiles = (max_keys + kDecScoreKeys - 1) / kDecScoreKeys;
        const int64_t row_blocks = (rows + kDecScoreRows - 1) / kDecScoreRows;
        const int tpb = score_tiles_per_block(n_key_tiles, row_blocks, true, st);
        const dim3 grid((unsigned) ((n_key_tiles + tpb - 1) / tpb), (unsigned) row_blocks);
        bk::launch_pdl(idx_scores_decode_kernel<Q_E4M3>, grid, dim3(kDecScoreWarps * 32), 0, st, q_ptr, qw, pos, rows, top_k,
                       c.idx, cs, scores, ld, tpb);
    } else {
        const int64_t n_key_tiles = (max_keys + kScoreKeys - 1) / kScoreKeys;
        const int64_t row_blocks = (rows + kScoreRows - 1) / kScoreRows;
        const int tpb = score_tiles_per_block(n_key_tiles, row_blocks, false, st);
        const dim3 grid((unsigned) ((n_key_tiles + tpb - 1) / tpb), (unsigned) row_blocks);
        bk::launch_pdl(idx_scores_kernel<Q_E4M3>, grid, dim3(kScoreWarps * 32), 0, st, q_ptr, qw, pos, rows, top_k, c.idx, cs,
                       scores, ld, tpb, (int64_t) 0, max_keys, nullptr);
    }
    check(Q_E4M3 ? "idx_scores_e4m3" : "idx_scores");
}

template <bool Q8>
void launch_sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads,
                        int top_k, float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out,
                        bk::Q81Fm* out_q8, void* stream, const uint8_t* const* row_kv) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend: too many heads");
    const int chunks = attn_chunks(top_k, max_keys);
    const int slice = std::min(rows, kAttnSlice);
    Part* parts = static_cast<Part*>(scratch);
    float* outs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) +
                                           (((size_t) slice * chunks * kSdsaMaxHeads * sizeof(Part) + 255) & ~(size_t) 255));
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int n = std::min(slice, rows - r0);
        const dim3 agrid((unsigned) chunks, (unsigned) n);
        switch (c.fmt) {
            case KvFmt::Fp8:
                bk::launch_pdl(attend_kernel<KvFmt::Fp8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads, top_k,
                               scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
            case KvFmt::Int8:
                bk::launch_pdl(attend_kernel<KvFmt::Int8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads, top_k,
                               scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
            case KvFmt::Bf16:
                bk::launch_pdl(attend_kernel<KvFmt::Bf16>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads, top_k,
                               scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
        }
        const dim3 mgrid((unsigned) heads, (unsigned) n);
        bk::launch_pdl(merge_kernel<Q8>, mgrid, dim3(kAttnThreads), 0, st, pos, heads, top_k, chunks, parts, outs, out,
                       out_q8, r0);
    }
    check(Q8 ? "sdsa_attend_q8_1" : "sdsa_attend");
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(kv_store_kernel, dim3(rows), dim3(128), 0, (cudaStream_t) stream, k, v, ld, pos, c.kv, kv_stride(c),
                   (int) c.fmt);
    check("kv_store");
}

void kv_store_segs(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, KvFmt fmt, int64_t cs,
                   const SdsaSeg* segs, int nseg, int64_t kv_off, void* stream) {
    if (rows <= 0 || nseg <= 0) return;
    const int64_t stride = cs ? cs : (int64_t) kv_row_bytes(fmt);
    bk::launch_pdl(kv_store_segs_kernel, dim3(rows), dim3(128), 0, (cudaStream_t) stream, k, v, ld, pos, segs, nseg, kv_off,
                   stride, (int) fmt);
    check("kv_store_segs");
}

void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    bk::launch_pdl(idx_prepare_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw, k_norm,
                   k_bias, eps, pos, heads, head_scale, c.idx, idx_stride(c), qf, qw);
    check("idx_prepare");
}

void idx_prepare_e4m3(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                      const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, uint8_t* q8, float* qw,
                      void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare_e4m3: too many indexer heads");
    bk::launch_pdl(idx_prepare_e4m3_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw,
                   k_norm, k_bias, eps, pos, heads, head_scale, c.idx, idx_stride(c), q8, qw);
    check("idx_prepare_e4m3");
}

void idx_prepare_e4m3_segs(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias,
                           float eps, const int32_t* pos, int rows, int heads, float head_scale, int64_t cs,
                           const SdsaSeg* segs, int nseg, int64_t idx_off, uint8_t* q8, float* qw, void* stream) {
    if (rows <= 0 || nseg <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare_e4m3_segs: too many indexer heads");
    const int64_t stride = cs ? cs : (int64_t) kIdxRowBytes;
    bk::launch_pdl(idx_prepare_e4m3_segs_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw,
                   k_norm, k_bias, eps, pos, heads, head_scale, segs, nseg, idx_off, stride, q8, qw);
    check("idx_prepare_e4m3_segs");
}

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream) {
    launch_idx_scores<false>(qf, qw, pos, rows, heads, top_k, c, max_keys, scores, ld, stream);
}

void idx_scores_e4m3(const uint8_t* q8, const float* qw, const int32_t* pos, int rows, int heads, int top_k,
                     const SdsaCache& c, int64_t max_keys, float* scores, int64_t ld, void* stream) {
    launch_idx_scores<true>(q8, qw, pos, rows, heads, top_k, c, max_keys, scores, ld, stream);
}

void idx_scores_e4m3_segs(const uint8_t* q8, const float* qw, const int32_t* pos, int heads, int top_k, int64_t cs,
                          const SdsaSeg* segs, int nseg, int max_seg_rows, int64_t idx_off, int64_t max_keys,
                          float* scores, int64_t ld, void* stream, int score_row0) {
    if (nseg <= 0 || max_seg_rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores_e4m3_segs: the indexer has 4 heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t stride = cs ? cs : (int64_t) kIdxRowBytes;
    if (max_seg_rows <= kRows) {
        const int64_t n_key_tiles = (max_keys + kDecScoreKeys - 1) / kDecScoreKeys;
        const int64_t row_blocks = (max_seg_rows + kDecScoreRows - 1) / kDecScoreRows;
        const int tpb = score_tiles_per_block(n_key_tiles, row_blocks * nseg, true, st);
        const dim3 grid((unsigned) ((n_key_tiles + tpb - 1) / tpb), (unsigned) row_blocks, (unsigned) nseg);
        bk::launch_pdl(idx_scores_decode_segs_kernel, grid, dim3(kDecScoreWarps * 32), 0, st, q8, qw, pos, top_k, segs,
                       idx_off, stride, scores, ld, score_row0, tpb);
    } else {
        const int64_t n_key_tiles = (max_keys + kScoreKeys - 1) / kScoreKeys;
        const int64_t row_blocks = (max_seg_rows + kScoreRows - 1) / kScoreRows;
        const int tpb = score_tiles_per_block(n_key_tiles, row_blocks * nseg, false, st);
        const dim3 grid((unsigned) ((n_key_tiles + tpb - 1) / tpb), (unsigned) row_blocks, (unsigned) nseg);
        bk::launch_pdl(idx_scores_wide_segs_kernel, grid, dim3(kScoreWarps * 32), 0, st, q8, qw, pos, top_k, segs, idx_off,
                       stride, scores, ld, score_row0, tpb);
    }
    check("idx_scores_e4m3_segs");
}
size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys) {
    const int chunks = top_chunks(top_k, max_keys);
    if (chunks < 2 || rows <= 0) return 0;
    const int64_t chunk = ((((max_keys + chunks - 1) / chunks) + 1023) / 1024) * 1024;
    if (chunk < top_k) return 0;
    const size_t listed =
        ((size_t) rows * chunks * ((size_t) top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
    const size_t bounds = top_k == 2048 ? (size_t) rows * sizeof(uint64_t) : 0;
    if (chunks <= kTopMergeFan) return listed + bounds + 256;
    const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
    const size_t grouped = (size_t) rows * groups * ((size_t) top_k * sizeof(uint64_t) + sizeof(int));
    return ((listed + grouped + 7) & ~(size_t) 7) + bounds + 256;
}
void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const cudaStream_t st = (cudaStream_t) stream;
    const int chunks = top_chunks(top_k, max_keys);
    const int chunk = chunks >= 2 ? (int) ((((max_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024) : 0;
    if (chunks < 2 || !scratch || chunk < top_k) {
        if (max_keys <= 8192) {
            bk::launch_pdl(idx_topk_reg8k_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        } else {
            bk::launch_pdl(idx_topk_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        }
    } else {
        auto* cand = static_cast<uint64_t*>(scratch);
        auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
        const dim3 cgrid((unsigned) chunks, (unsigned) rows);
        if (chunk <= 8192) {
            bk::launch_pdl(idx_topk_chunk_kernel<true>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        } else {
            bk::launch_pdl(idx_topk_chunk_kernel<false>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        }
        launch_idx_topk_merge(pos, rows, top_k, chunk, chunks, scratch, sel, st);
    }
    check("idx_topk");
}
void idx_gather_keys_e4m3(const void* idx, int64_t stride, int k0, int n_keys, void* dst_codes, float* dst_scales,
                          void* stream, const int32_t* last_pos) {
    if (n_keys <= 0) return;
    const auto* src = static_cast<const uint8_t*>(idx) + (size_t) k0 * stride;
    bk::launch_pdl(idx_gather_keys_e4m3_kernel, dim3((n_keys + 3) / 4), dim3(128), 0, (cudaStream_t) stream, src,
                   stride, k0, n_keys, static_cast<uint4*>(dst_codes), dst_scales, last_pos);
    check("idx_gather_keys_e4m3");
}
void idx_scores_topk_e4m3(const uint8_t* q8, const float* qw, const int32_t* pos, int rows, int heads, int top_k,
                          const SdsaCache& c, int64_t max_keys, float* scores, int64_t score_cap, int32_t* sel,
                          void* scratch, void* stream, IdxPlanarKeys planar) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores_topk_e4m3: the indexer has 4 heads");
    if (score_cap < (int64_t) rows * std::min<int64_t>(max_keys, (int64_t) kTopChunkKeys))
        throw std::runtime_error("mistral5 idx_scores_topk_e4m3: score_cap too small");
    if (max_keys <= kTopChunkKeys) {
        idx_scores_e4m3(q8, qw, pos, rows, heads, top_k, c, max_keys, scores, max_keys, stream);
        idx_topk(scores, max_keys, pos, rows, top_k, max_keys, sel, scratch, stream);
        return;
    }
    if (!scratch || top_k > kTopChunkKeys || max_keys > (int64_t) kTopMaxChunks * kTopChunkKeys)
        throw std::runtime_error("mistral5 idx_scores_topk_e4m3: unsupported top_k, max_keys or scratch");
    constexpr int64_t kL2ScoreBudget = (int64_t) 1 << 24;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    const int chunks = (int) ((max_keys + kTopChunkKeys - 1) / kTopChunkKeys);
    const int planar_begin = (planar.k0 + kTopChunkKeys - 1) / kTopChunkKeys, planar_end = planar.k1 >= max_keys ? chunks : planar.k1 / kTopChunkKeys;
    const bool has_planar = planar.codes && planar.scales && planar_begin < planar_end;
    const int max_g = (int) std::max<int64_t>(1, std::min(score_cap, kL2ScoreBudget) / ((int64_t) rows * kTopChunkKeys));
    auto* cand = static_cast<uint64_t*>(scratch);
    auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
    const size_t bound_bytes = top_k == 2048 ? (size_t) rows * sizeof(uint64_t) : 0;
    auto* bounds = bound_bytes ? reinterpret_cast<unsigned long long*>(static_cast<uint8_t*>(scratch) +
        idx_topk_scratch_bytes(rows, top_k, max_keys) - bound_bytes) : nullptr;
    if (bounds) cudaMemsetAsync(bounds, 0, bound_bytes, st);
    const int64_t row_blocks = (rows + kScoreRows - 1) / kScoreRows;
    for (int ch0 = 0; ch0 < chunks;) {
        const bool use_planar = has_planar && ch0 >= planar_begin && ch0 < planar_end;
        const int limit = use_planar ? planar_end : (has_planar && ch0 < planar_begin ? planar_begin : chunks);
        const int g = std::min(max_g, limit - ch0);
        const int64_t key_begin = (int64_t) ch0 * kTopChunkKeys, key_end = std::min<int64_t>(max_keys, (int64_t) (ch0 + g) * kTopChunkKeys);
        const int64_t offset = key_begin - planar.k0;
        const uint8_t* codes = use_planar ? planar.codes + offset * kIdxDim : c.idx + key_begin * cs;
        const float* scales = use_planar ? planar.scales + offset : nullptr;
        const int64_t slice_ld = (int64_t) g * kTopChunkKeys;
        const int64_t n_key_tiles = (key_end - key_begin + kScoreKeys - 1) / kScoreKeys;
        const int tpb = score_tiles_per_block(n_key_tiles, row_blocks, false, st);
        const dim3 grid((unsigned) ((n_key_tiles + tpb - 1) / tpb), (unsigned) row_blocks);
        bk::launch_pdl(idx_scores_kernel<true>, grid, dim3(kScoreWarps * 32), 0, st, (const void*) q8, qw, pos, rows, top_k,
                       codes, use_planar ? kIdxDim : cs, scores, slice_ld, tpb, key_begin, key_end, scales);
        bk::launch_pdl(idx_topk_chunk_slice_kernel, dim3((unsigned) g, (unsigned) rows), dim3(kTopThreads), 0, st, scores,
                       slice_ld, pos, top_k, ch0, kTopChunkKeys, chunks, cand, count, bounds);
        ch0 += g;
    }
    launch_idx_topk_merge(pos, rows, top_k, kTopChunkKeys, chunks, scratch, sel, st, bounds != nullptr);
    check("idx_scores_topk_e4m3");
}

void layernorm_q8_1(const float* x, const float* w, const float* b, int rows, int width, float eps, void* out_q8,
                    void* stream) {
    if (width <= 0 || (width & 31) != 0 || width > 4 * 8 * 256)
        throw std::runtime_error("mistral5 layernorm_q8_1: unsupported width");
    if (rows <= 0) return;
    bk::launch_pdl(layernorm_q8_1_kernel, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream, x, w, b, width, eps,
                   static_cast<bk::Q81Fm*>(out_q8));
    check("layernorm_q8_1");
}
void idx_topk_segs(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys,
                   int32_t* sel, void* scratch, const SdsaSeg* segs, int nseg, void* stream, int score_row0) {
    (void) segs;
    if (rows <= 0 || nseg <= 0 || max_keys <= top_k) return;
    idx_topk(scores, ld, pos + score_row0, rows, top_k, max_keys, sel + (size_t) score_row0 * top_k, scratch, stream);
}

size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys) {
    (void) heads;
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(top_k, max_keys);
    return slice * chunks * kSdsaMaxHeads * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

int sdsa_pass_rows(int limit, void* stream) {
    // One block per row. A few blocks in a last wave can cost nearly a full wave.
    // Move them into the next pass when they share the last indexer tile with this wave.
    const int wave = kRowBlocksPerSm * multiprocessors((cudaStream_t) stream);
    const int full = limit / wave * wave;
    return full && (full - 1) / kScoreRows == (limit - 1) / kScoreRows ? full : limit;
}
void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend_rows: too many heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    switch (c.fmt) {
        case KvFmt::Fp8:
            attend_rows_kernel<KvFmt::Fp8><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                     c.kv, cs, out, 0);
            break;
        case KvFmt::Int8:
            attend_rows_kernel<KvFmt::Int8><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                      c.kv, cs, out, 0);
            break;
        case KvFmt::Bf16:
            attend_rows_kernel<KvFmt::Bf16><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                      c.kv, cs, out, 0);
            break;
    }
    check("sdsa_attend_rows");
}

void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv) {
    launch_sdsa_attend<false>(q, ld_q, pos, sel, rows, heads, top_k, scale, c, max_keys, scratch, out, nullptr, stream,
                              row_kv);
}

void sdsa_attend_q8_1(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, int64_t max_keys, void* scratch, void* out_q8, void* stream,
                      const uint8_t* const* row_kv) {
    launch_sdsa_attend<true>(q, ld_q, pos, sel, rows, heads, top_k, scale, c, max_keys, scratch, nullptr,
                             static_cast<bk::Q81Fm*>(out_q8), stream, row_kv);
}
}  // namespace basalt::models::mistral5
