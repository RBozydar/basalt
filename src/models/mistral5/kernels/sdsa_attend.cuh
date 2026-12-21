// src/models/mistral5/kernels/sdsa_attend.cuh - pipelined BF16 MMA attention stages (chunked decode and whole-row
// prompt), parallel (head, row) merge, and warp-local cache and indexer preparation for Mistral 5 sparse MQA.
#pragma once

#include "basalt/kernels/fwht256.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/models/mistral5/kernels.hpp"
#include "kernels/cuda/fp4_cvt.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kAttnThreads = 256;
constexpr int kAttnKeys = 32;
constexpr int kAttnChunk = 64;
constexpr int kAttnSlice = 128;           // rows a scratch holds
constexpr int kKvLd = kSdsaHeadDim + 8;   // bf16 a staged row: 528 B, so ldmatrix's 8 rows hit 32 banks
constexpr int kPLd = kAttnKeys + 8;
constexpr int kMaxCachedChunks = 64;

struct Part {
    float m, l;
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint2 e4m3x4_to_bf16x4(uint32_t c4) {
    uint32_t h0, h1;
    ::basalt::kernels::e4m3x4_f16x2(c4, h0, h1);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return make_uint2(pack_bf16(f0.x, f0.y), pack_bf16(f1.x, f1.y));
}

__device__ __forceinline__ uint2 int8x4_to_bf16x4(uint32_t c4) {
    const uint32_t u4 = c4 ^ 0x80808080u;
    const uint32_t h0u = __byte_perm(u4, 0x00006400u, 0x5150u);
    const uint32_t h1u = __byte_perm(u4, 0x00006400u, 0x5352u);
    const __half2 bias = __float2half2_rn(-1152.0f);
    const float2 f0 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h0u), bias));
    const float2 f1 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h1u), bias));
    return make_uint2(pack_bf16(f0.x, f0.y), pack_bf16(f1.x, f1.y));
}

template <KvFmt F>
__device__ __forceinline__ void unpack16_to_smem(uint4 raw, __nv_bfloat16* dst) {
    const uint2 p0 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.x) : int8x4_to_bf16x4(raw.x);
    const uint2 p1 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.y) : int8x4_to_bf16x4(raw.y);
    *reinterpret_cast<uint4*>(dst) = make_uint4(p0.x, p0.y, p1.x, p1.y);
    const uint2 p2 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.z) : int8x4_to_bf16x4(raw.z);
    const uint2 p3 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.w) : int8x4_to_bf16x4(raw.w);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

// Single K/V staging buffer plus separate s/p keeps static block smem within half of 48 KiB (24,256 B <= 24,576 B)
// for 2 blocks/SM while eliminating the CTA barrier that previously guarded union reuse.
struct AttnSmem {
    union {
        __nv_bfloat16 kv[kAttnKeys][kKvLd];
        float rotated[kSdsaMaxHeads * kSdsaHeadDim];  // Q before the tile loop, O after it
    };
    float s[2][kSdsaMaxHeads][kAttnKeys];
    __nv_bfloat16 p[2][kSdsaMaxHeads][kPLd];
    float ks[2][kAttnKeys], vs[2][kAttnKeys];
    float m[kSdsaMaxHeads], l[kSdsaMaxHeads], alpha[kSdsaMaxHeads];
};
static_assert(sizeof(AttnSmem) <= 24576, "AttnSmem must fit 2 blocks per SM in 48 KiB static smem");

// Each warp holds two contiguous groups at each register index. Pack adjacent lanes directly.
__device__ __forceinline__ void store_nvfp4(const float* src, uint8_t* dst, int lane) {
    namespace bk = ::basalt::kernels;
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = src[32 * j + lane];
    bk::fwht256_regs(x, lane, 0.0625f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t sc = bk::kv4_group_scale(bk::kv4_amax16(x[j]));
        const uint32_t lo = bk::kv4_group_code(x[j], bk::kv4_e4m3_value(sc));
        const uint32_t hi = __shfl_xor_sync(0xffffffffu, lo, 1);
        if (!(lane & 1)) dst[16 * j + lane / 2] = (uint8_t) (lo | (hi << 4));
        if (!(lane & 15)) dst[128 + 2 * j + lane / 16] = (uint8_t) sc;
    }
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

// NVFP4 uses one warp per vector. Other formats use two warps per vector, one per group of 128.
__device__ void kv_store_stage(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                               const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt,
                               int r, int tid) {
    const int g = tid >> 5, lane = tid & 31;
    const KvFmt f = (KvFmt) fmt;
    uint8_t* row = cache + (size_t) pos[r] * cs;
    if (f == KvFmt::Nvfp4) {
        if (g < 2) store_nvfp4((g ? v : k) + (size_t) r * ld, row + g * 144, lane);
        return;
    }
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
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

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
template <bool OUT_E4M3>
__device__ void idx_prepare_stage(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                  const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                  const int32_t* __restrict__ pos, int heads, float head_scale,
                                  uint8_t* __restrict__ idx, int64_t cs, void* __restrict__ q_out, float* __restrict__ qw,
                                  int r, int tid) {
    const int w = tid >> 5, lane = tid & 31;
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

__device__ __forceinline__ void unpack_nvfp4(uint2 a, uint8_t sc, __nv_bfloat16* dst) {
    const float scale = ::basalt::kernels::kv4_e4m3_value(sc);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t p[4];
        ::basalt::kernels::e2m1x8_f16x2(i ? a.y : a.x, p);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&p[j]));
            p[j] = pack_bf16(v.x * scale, v.y * scale);
        }
        reinterpret_cast<uint4*>(dst)[i] = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

__device__ __forceinline__ void rotate_heads(const float* src, float* dst, int heads, int warp, int lane) {
    for (int h = warp; h < heads; h += kAttnThreads / 32) {
        float x[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = src[h * 256 + j * 32 + lane];
        ::basalt::kernels::fwht256_regs(x, lane, 0.0625f);
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[h * 256 + j * 32 + lane] = x[j];
    }
}

template <KvFmt F>
struct RawTile {
    uint4 a0, a1;
};
template <>
struct RawTile<KvFmt::Nvfp4> {
    uint2 a0, a1;
    uint8_t s0, s1;
};
template <>
struct RawTile<KvFmt::Bf16> {
    uint4 a0, a0b, a1, a1b;
};

__device__ __forceinline__ uint4 load_u4_checked(const uint8_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const uint4*>(p);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ float4 load_f4_checked(const uint8_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const float4*>(p);
    const float* f = reinterpret_cast<const float*>(p);
    return make_float4(f[0], f[1], f[2], f[3]);
}

template <KvFmt F>
__device__ __forceinline__ RawTile<F> load_raw_part(const uint8_t* __restrict__ cache, size_t rb, bool aligned16,
                                                    int32_t k_idx0, int32_t k_idx1, int part, int e_off) {
    RawTile<F> r{};
    if constexpr (F == KvFmt::Nvfp4) {
        auto load = [&](int key, uint2& a, uint8_t& sc) {
            if (key < 0) return;
            const uint8_t* p = cache + (size_t) key * rb + part * 144;
            const uint32_t* w = reinterpret_cast<const uint32_t*>(p + e_off / 2);
            a = aligned16 ? *reinterpret_cast<const uint2*>(w) : make_uint2(w[0], w[1]);
            sc = p[128 + e_off / 16];
        };
        load(k_idx0, r.a0, r.s0);
        load(k_idx1, r.a1, r.s1);
    } else if constexpr (F == KvFmt::Bf16) {
        const size_t boff = (size_t) (part * kSdsaHeadDim + e_off) * 2;
        if (k_idx0 >= 0) {
            const uint8_t* p = cache + (size_t) k_idx0 * rb + boff;
            r.a0 = load_u4_checked(p, aligned16);
            r.a0b = load_u4_checked(p + 16, aligned16);
        }
        if (k_idx1 >= 0) {
            const uint8_t* p = cache + (size_t) k_idx1 * rb + boff;
            r.a1 = load_u4_checked(p, aligned16);
            r.a1b = load_u4_checked(p + 16, aligned16);
        }
    } else {
        const size_t boff = (size_t) (part * kSdsaHeadDim + e_off);
        if (k_idx0 >= 0) r.a0 = load_u4_checked(cache + (size_t) k_idx0 * rb + boff, aligned16);
        if (k_idx1 >= 0) r.a1 = load_u4_checked(cache + (size_t) k_idx1 * rb + boff, aligned16);
    }
    return r;
}

template <KvFmt F>
__device__ __forceinline__ void store_raw_tile(const RawTile<F>& r, AttnSmem& sm, int kk0, int kk1, int e_off) {
    if constexpr (F == KvFmt::Nvfp4) {
        unpack_nvfp4(r.a0, r.s0, &sm.kv[kk0][e_off]);
        unpack_nvfp4(r.a1, r.s1, &sm.kv[kk1][e_off]);
    } else if constexpr (F == KvFmt::Bf16) {
        *reinterpret_cast<uint4*>(&sm.kv[kk0][e_off]) = r.a0;
        *reinterpret_cast<uint4*>(&sm.kv[kk0][e_off + 8]) = r.a0b;
        *reinterpret_cast<uint4*>(&sm.kv[kk1][e_off]) = r.a1;
        *reinterpret_cast<uint4*>(&sm.kv[kk1][e_off + 8]) = r.a1b;
    } else {
        unpack16_to_smem<F>(r.a0, &sm.kv[kk0][e_off]);
        unpack16_to_smem<F>(r.a1, &sm.kv[kk1][e_off]);
    }
}

// Four consecutive values of a q8_1 block across an aligned 8-lane sub-warp: bit-identical to native_quantize_q8_1.
__device__ __forceinline__ void q8_1_store4_fm(float4 y, ::basalt::kernels::Q81Fm* q, size_t e0) {
    namespace bk = ::basalt::kernels;
    const unsigned m8 = 0xFFu << (threadIdx.x & 24);
    float amax = bk::fm_max(bk::fm_max(bk::fm_abs(y.x), bk::fm_abs(y.y)), bk::fm_max(bk::fm_abs(y.z), bk::fm_abs(y.w)));
    float s0 = y.x, s1 = y.y, s2 = y.z, s3 = y.w;
#pragma unroll
    for (int m = 4; m; m >>= 1) {
        amax = bk::fm_max(amax, __shfl_xor_sync(m8, amax, m));
        s0 = bk::fm_add(s0, __shfl_xor_sync(m8, s0, m));
        s1 = bk::fm_add(s1, __shfl_xor_sync(m8, s1, m));
        s2 = bk::fm_add(s2, __shfl_xor_sync(m8, s2, m));
        s3 = bk::fm_add(s3, __shfl_xor_sync(m8, s3, m));
    }
    const float sum = bk::fm_add(bk::fm_add(s0, s2), bk::fm_add(s1, s3));
    const float d = bk::q8_1_finite(bk::fm_div(amax, 127.0f));
    bk::Q81Fm& b = q[e0 >> 5];
    const size_t k = e0 & 31;
    b.qs[k] = bk::q8_1_code_fm(y.x, d, amax);
    b.qs[k + 1] = bk::q8_1_code_fm(y.y, d, amax);
    b.qs[k + 2] = bk::q8_1_code_fm(y.z, d, amax);
    b.qs[k + 3] = bk::q8_1_code_fm(y.w, d, amax);
    if (k == 0) b.ds = bk::q8_1_ds(d, sum);
}

// LayerNorm of row r (identical reduction order to row_norm.cu) fused with q8_1 quantization.
__device__ void layernorm_q8_1_stage(const float* __restrict__ x, const float* __restrict__ w,
                                     const float* __restrict__ b, int n, float eps,
                                     ::basalt::kernels::Q81Fm* __restrict__ out_q8, int r) {
    constexpr int kLnThreads = 256, kLnMaxVec = 8;
    __shared__ float red[kLnThreads / 32];
    const int tid = (int) threadIdx.x, n4 = n >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) r * n);
    float4 v[kLnMaxVec];
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < kLnMaxVec; ++c) {
        const int i = tid + c * kLnThreads;
        if (i < n4) { v[c] = xr[i]; s += (v[c].x + v[c].y) + (v[c].z + v[c].w); }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < kLnThreads / 32; ++i) tot += red[i];
    __syncthreads();
    const float mean = tot / (float) n;
    float q = 0.f;
#pragma unroll
    for (int c = 0; c < kLnMaxVec; ++c) {
        if (tid + c * kLnThreads < n4) {
            v[c].x -= mean, v[c].y -= mean, v[c].z -= mean, v[c].w -= mean;
            q = fmaf(v[c].x, v[c].x, q); q = fmaf(v[c].y, v[c].y, q);
            q = fmaf(v[c].z, v[c].z, q); q = fmaf(v[c].w, v[c].w, q);
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((tid & 31) == 0) red[tid >> 5] = q;
    __syncthreads();
    float qtot = 0.f;
#pragma unroll
    for (int i = 0; i < kLnThreads / 32; ++i) qtot += red[i];
    const float inv = rsqrtf(qtot / (float) n + eps);
    ::basalt::kernels::Q81Fm* oq = out_q8 + (size_t) r * (size_t) (n >> 5);
#pragma unroll
    for (int c = 0; c < kLnMaxVec; ++c) {
        const int i = tid + c * kLnThreads;
        if (i < n4) {
            const float4 y =
                make_float4(fmaf(v[c].x * inv, w[4 * i], b[4 * i]), fmaf(v[c].y * inv, w[4 * i + 1], b[4 * i + 1]),
                            fmaf(v[c].z * inv, w[4 * i + 2], b[4 * i + 2]), fmaf(v[c].w * inv, w[4 * i + 3], b[4 * i + 3]));
            q8_1_store4_fm(y, oq, (size_t) 4 * i);
        }
    }
}

// Warps 0-3 take dims 0-127 (scale group 0), 4-7 dims 128-255; K and V global gathers overlap with PV and QK^T MMAs.
// WHOLE_ROW == false: chunk c of row r0 + blockIdx.y into parts/outs; WHOLE_ROW == true: all keys of row r0 + blockIdx.x
// normalised directly into out.
template <KvFmt F, bool WHOLE_ROW>
__device__ void attend_tiles_stage(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                   const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                   const uint8_t* __restrict__ cache, size_t rb, int chunks, Part* __restrict__ parts,
                                   float* __restrict__ outs, float* __restrict__ out, int r0) {
    const int rs = WHOLE_ROW ? (int) blockIdx.x : (int) blockIdx.y;
    const int r = r0 + rs;
    const int c = WHOLE_ROW ? 0 : (int) blockIdx.x;
    const int32_t n = pos[r] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    const int32_t k0 = WHOLE_ROW ? 0 : c * kAttnChunk;
    if (k0 >= nk) return;
    const int32_t k1 = WHOLE_ROW ? nk : min(nk, k0 + kAttnChunk);
    const bool aligned16 = ((((uintptr_t) cache) | rb) & 15u) == 0u;
    __shared__ __align__(16) AttnSmem sm;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;
    const int kk0 = tid >> 4, kk1 = kk0 + 16;
    const int e_off = (tid & 15) * 16;
    const bool use_sel = n > top_k;
    const int32_t* sel_r = sel + (size_t) r * top_k;

    auto key_at = [&](int32_t t_base, int kk) -> int32_t {
        return use_sel ? __ldg(sel_r + t_base + kk) : t_base + kk;
    };
    auto load_scales = [&](int32_t t_base, int nt_cur) -> float4 {
        if (tid >= kAttnKeys || tid >= nt_cur) return make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (F == KvFmt::Bf16 || F == KvFmt::Nvfp4) return make_float4(1.f, 1.f, 1.f, 1.f);
        const int32_t key = key_at(t_base, tid);
        return load_f4_checked(cache + (size_t) key * rb + 2 * kSdsaHeadDim, aligned16);
    };

    uint32_t qa[8][4];
    {
        const float* qr = q + (size_t) r * ld_q;
        if constexpr (F == KvFmt::Nvfp4) {
            rotate_heads(qr, sm.rotated, heads, warp, lane);
            __syncthreads();
            qr = sm.rotated;
        }
        auto at = [&](int h, int d) { return h < heads ? qr[(size_t) h * kSdsaHeadDim + d] : 0.f; };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16(at(g, d), at(g, d + 1));
            qa[ks][1] = pack_bf16(at(g + 8, d), at(g + 8, d + 1));
            qa[ks][2] = pack_bf16(at(g, d + 8), at(g, d + 9));
            qa[ks][3] = pack_bf16(at(g + 8, d + 8), at(g + 8, d + 9));
        }
    }
    if constexpr (F == KvFmt::Nvfp4) __syncthreads();
    if (tid < kSdsaMaxHeads) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }

    int nt = min(kAttnKeys, k1 - k0);
    int32_t k_idx0 = kk0 < nt ? key_at(k0, kk0) : -1;
    int32_t k_idx1 = kk1 < nt ? key_at(k0, kk1) : -1;
    RawTile<F> rk = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 0, e_off);
    float4 sc_reg = load_scales(k0, nt);

    float o[4][4] = {};
    for (int32_t t0 = k0; t0 < k1; t0 += kAttnKeys) {
        store_raw_tile<F>(rk, sm, kk0, kk1, e_off);
        if (tid < kAttnKeys) {
            sm.ks[0][tid] = sc_reg.x;
            sm.ks[1][tid] = sc_reg.y;
            sm.vs[0][tid] = sc_reg.z;
            sm.vs[1][tid] = sc_reg.w;
        }
        __syncthreads();

        // Issue V global loads into registers so memory latency overlaps with QK^T MMA.
        const RawTile<F> rv = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 1, e_off);

        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.kv[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                mma_bf16(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
            sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
        }
        __syncthreads();

        {
            const int h = tid >> 4, kp = (tid & 15) * 2;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sv[e] = h < heads && kp + e < nt ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e]) * scale : -INFINITY;
                mx = fmaxf(mx, sv[e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            const float mo = sm.m[h], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float pv = sv[e] == -INFINITY ? 0.f : expf(sv[e] - mn);
                ps += pv;
                sm.p[0][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[0][kp + e]);
                sm.p[1][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[1][kp + e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            __syncwarp();
            if ((tid & 15) == 0) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
            }
        }
        store_raw_tile<F>(rv, sm, kk0, kk1, e_off);
        __syncthreads();

        const int32_t t_next = t0 + kAttnKeys;
        const bool has_next = t_next < k1;
        if (has_next) {
            nt = min(kAttnKeys, k1 - t_next);
            k_idx0 = kk0 < nt ? key_at(t_next, kk0) : -1;
            k_idx1 = kk1 < nt ? key_at(t_next, kk1) : -1;
            rk = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 0, e_off);
            sc_reg = load_scales(t_next, nt);
        }

        {
            const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                ldsm_x4(pa, &sm.p[grp][lane & 15][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.kv[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    mma_bf16(o[j], pa, b0, b1);
                }
            }
        }
        if (has_next) __syncthreads();
    }

    if constexpr (WHOLE_ROW) {
        float* row = out + (size_t) r * heads * kSdsaHeadDim;
        float* dst = row;
        if constexpr (F == KvFmt::Nvfp4) {
            __syncthreads();  // all warps finished reading the last V tile
            dst = sm.rotated;
        }
        const float l0 = sm.l[g], l1 = g + 8 < kSdsaMaxHeads ? sm.l[g + 8] : 1.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
            if (g < heads)
                *reinterpret_cast<float2*>(dst + g * kSdsaHeadDim + d) =
                    make_float2(o[j][0] / l0, o[j][1] / l0);
            if (g + 8 < heads)
                *reinterpret_cast<float2*>(dst + (g + 8) * kSdsaHeadDim + d) =
                    make_float2(o[j][2] / l1, o[j][3] / l1);
        }
        if constexpr (F == KvFmt::Nvfp4) {
            __syncthreads();
            rotate_heads(sm.rotated, row, heads, warp, lane);
        }
    } else {
        const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
            if (g < heads) *reinterpret_cast<float2*>(outs + (pi + g) * kSdsaHeadDim + d) = make_float2(o[j][0], o[j][1]);
            if (g + 8 < heads)
                *reinterpret_cast<float2*>(outs + (pi + g + 8) * kSdsaHeadDim + d) = make_float2(o[j][2], o[j][3]);
        }
        if (tid < heads) parts[pi + tid] = {sm.m[tid], sm.l[tid]};
    }
}

// Block per (head, row), 256 threads (1 per head dim): computes per-head chunk weights once in smem, reduces coalesced,
// and writes fp32 (Q8 == false) or bit-exact Q8_1 blocks (Q8 == true, 1 warp = 32 values = 1 block).
template <bool Q8, bool NVFP4>
__device__ void merge_stage(const int32_t* __restrict__ pos, int heads, int top_k, int chunks,
                            const Part* __restrict__ parts, const float* __restrict__ outs, float* __restrict__ out,
                            ::basalt::kernels::Q81Fm* __restrict__ out_q8, int r0) {
    const int h = (int) blockIdx.x, rs = (int) blockIdx.y, r = r0 + rs;
    const int d = (int) threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int nc = (int) ((nk + kAttnChunk - 1) / kAttnChunk);
    __shared__ float s_a[kMaxCachedChunks];
    __shared__ float s_M, s_L;
    if (d == 0) {
        float M = -INFINITY;
        for (int c = 0; c < nc; ++c) M = fmaxf(M, parts[((size_t) rs * chunks + c) * kSdsaMaxHeads + h].m);
        float L = 0.f;
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            const float a = expf(parts[pi].m - M);
            if (c < kMaxCachedChunks) s_a[c] = a;
            L += parts[pi].l * a;
        }
        s_M = M;
        s_L = L;
    }
    __syncthreads();
    const float M = s_M, L = s_L;
    float O = 0.f;
    if (nc <= kMaxCachedChunks) {
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            O += outs[pi * kSdsaHeadDim + d] * s_a[c];
        }
    } else {
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            O += outs[pi * kSdsaHeadDim + d] * expf(parts[pi].m - M);
        }
    }
    float val = O / L;
    if constexpr (NVFP4) {
        __shared__ float xs[kSdsaHeadDim];
        val = ::basalt::kernels::kv4_hadamard256(val, xs, d);
    }
    if constexpr (Q8) {
        const size_t blk_idx = ((size_t) r * heads + h) * (kSdsaHeadDim / 32) + (size_t) (d >> 5);
        ::basalt::kernels::q8_1_store_fm(val, out_q8, blk_idx, d & 31);
    } else {
        out[((size_t) r * heads + h) * kSdsaHeadDim + d] = val;
    }
}

}  // namespace
}  // namespace basalt::models::mistral5
