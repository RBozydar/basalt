// src/prefill/moe_mxfp8.cu - see include/basalt/prefill/moe_mxfp8.hpp.
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::prefill::mxfp8 {

namespace {

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 128 tokens per CTA
constexpr int kBR = 128;                         // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kBK = 128;                         // 128 K per stage (= 1 block_mxfp8 = 4 x k32 MMA)
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
constexpr int kNS = 2;                           // double-buffered cp.async stages
constexpr int kBlockBytes = 132;                 // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kBRowStride = 144;                 // 16B-aligned staging per weight row (covers pad <= 12 + 132)
constexpr int kACodeBytes = kBT * kBK;           // 16384 B
constexpr int kAScaleBytes = kBT * 4;            // 512 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;
constexpr int kBStage = kBR * kBRowStride;       // 18432 B
constexpr int kSmemBytes = kNS * (kAStage + kBStage);   // 70656 B (< 99 KiB)
// MXFP4 weights (ggml block_mxfp4: a UE8M0 scale, then 16 bytes of E2M1 pairs, value j low nibble of byte j and value
// j + 16 its high nibble): a stage's 4 blocks a row land raw, and the MMA takes them as E2M1 (kind::mxf8f6f4 with B
// in E2M1, a code in bits 5..2 of its byte): the k32 step's b0 (values 4t..4t+3) and b1 (values 16+4t..16+4t+3) are the
// low and high nibbles of the same 4 bytes, each moved into place by a shift and a mask.
constexpr int kB4Block = 17;
constexpr int kB4Row = 4 * kB4Block;                      // 68 B a row a stage
constexpr int kB4RowStride = 80;                         // 16B-aligned staging including up to 12B before a row
constexpr int kB4Stage = kBR * kB4RowStride;
constexpr int kTileTokensW4 = 48;
constexpr int kBlockTilesW4 = 2;
constexpr int kBT4 = kBlockTilesW4 * kTileTokensW4;      // 96 tokens per CTA
static_assert(kBT == kBlockTokens, "non-W4 block tokens must match the header's kBlockTokens");
static_assert(kBT4 == kBlockTokensW4, "W4 block tokens must match the header's kBlockTokensW4");
constexpr int kACodeBytes4 = kBT4 * kBK;                 // 12288 B
constexpr int kAScaleBytes4 = kBT4 * 4;                  // 384 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage4 = kACodeBytes4 + kAScaleBytes4;
constexpr int kNS4 = 2;
constexpr int kSmemBytes4 = kNS4 * (kAStage4 + kB4Stage);   // 45824 B
constexpr int kWideBytes = kNS4 * (2 * kAStage4 + kBR * kB4Row);
static_assert(kWideBytes == 68096);

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }

// B's type: E4M3, or E2M1 (a code in bits 5..2 of each byte, the rest zero).
template <int KS, bool BF4 = false>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
    if constexpr (BF4) {
        // Each lane supplies one scale in its low byte. The K step selects the lane within the group.
        constexpr unsigned short scale_byte = 0, scale_lane = KS;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(scale_byte), "h"(scale_lane));
    } else
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

// ---------------------------------------------------------------------------------------- planning & quantizer

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off,
                                   int block_tokens) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + block_tokens - 1) / block_tokens;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}

// GELU in its tanh form, as the decode path's grouped experts
__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

// One warp's 128 contiguous elements of row r (4 MXFP8 32-element blocks, 4 elements a lane) as E4M3 codes and UE8M0
// block scales: packed uint32_t (4x E4M3) stores and one coalesced uint32_t (4x UE8M0) scale store a warp.
__device__ __forceinline__ void store_mxfp8_4(float4 v, int64_t r, int64_t cols, int g, int lane, uint8_t* __restrict__ codes,
                                              uint8_t* __restrict__ scales) {
    const int col = (g << 7) + (lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    float inv;
    const uint8_t sb = block_scale(amax, inv);

    const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

__device__ __forceinline__ float capped_relu2(float x, float cap, float inv_cap) {
    const float c = fmaxf(cap * fast_tanh(x * inv_cap), 0.0f);
    return c * c;
}

__global__ void relu2_quantize_mxfp8_kernel(const float* x, int64_t cols, int64_t first, float cap,
                                            uint8_t* codes, uint8_t* scales) {
    const int g = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (g >= cols / 128) return;
    const int64_t r = blockIdx.x;
    const float4 v = *reinterpret_cast<const float4*>(x + r * cols + g * 128 + lane * 4);
    const float inv = 1.0f / cap;
    store_mxfp8_4(make_float4(capped_relu2(v.x, cap, inv), capped_relu2(v.y, cap, inv),
                              capped_relu2(v.z, cap, inv), capped_relu2(v.w, cap, inv)), first + r, cols, g, lane,
                  codes, scales);
}

// One warp processes 128 contiguous elements of a row via vectorized float4 / uint2 loads.
// `first` / `end` (device): only rows [*first, *end), block x being row *first + x; null: rows [0, rows).
// `ids` (device, optional): row r reads row ids[r] of x.
template <typename T>
__global__ void quantize_mxfp8_kernel(const T* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                      const int32_t* __restrict__ first, const int32_t* __restrict__ end,
                                      const int32_t* __restrict__ ids) {
    const int gpr = (int) (cols >> 7);   // 128-element groups per row
    const int64_t r = (int64_t) blockIdx.x + (first ? (int64_t) *first : 0);
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= (end ? (int64_t) *end : rows) || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const int64_t src = ids ? (int64_t) ids[r] : r;

    float4 v;
    if constexpr (sizeof(T) == 4) {
        v = *reinterpret_cast<const float4*>(x + src * ld + col);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + src * ld + col);
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    store_mxfp8_4(v, r, cols, g, lane, codes, scales);
}

// The clamped SwiGLU of the prompt path's dense FFN (llama.cpp's MMQ quantizer's clamped_swiglu_val, fast exp), each row's
// n_ff values then quantized as quantize_mxfp8_kernel quantizes a row: gate [rows][2 n_ff] (gate, then up) when up is
// null, else gate and up [rows][n_ff].
__global__ void swiglu_clamped_mxfp8_kernel(const float* __restrict__ gate, const float* __restrict__ up, int64_t rows,
                                            int64_t n_ff, float limit, uint8_t* __restrict__ codes,
                                            uint8_t* __restrict__ scales) {
    const int gpr = (int) (n_ff >> 7);
    const int64_t r = blockIdx.x;
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= rows || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const float4 gv = *reinterpret_cast<const float4*>(gate + r * (up ? n_ff : 2 * n_ff) + col);
    const float4 uv = up ? *reinterpret_cast<const float4*>(up + r * n_ff + col)
                         : *reinterpret_cast<const float4*>(gate + r * 2 * n_ff + n_ff + col);
    const auto h = [limit](float gx, float ux) {
        gx = fminf(gx, limit);
        ux = fminf(fmaxf(ux, -limit), limit);
        return __fdiv_rn(gx, 1.0f + __expf(-gx)) * ux;
    };
    store_mxfp8_4(make_float4(h(gv.x, uv.x), h(gv.y, uv.y), h(gv.z, uv.z), h(gv.w, uv.w)), r, n_ff, g, lane, codes, scales);
}

// ---------------------------------------------------------------------------------------- GEMM

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half, row_tiles;
    float gate_softcap, up_softcap;
    bool gelu;
    uint8_t* mx_codes;   // the plain product's squared-ReLU rows as MXFP8 planes (codes, then scales), in place of dst
    uint8_t* mx_scales;
    float relu2_cap;
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

template <int KS, int R, int Stride>
__device__ __forceinline__ void load_w4_words(const uint32_t* w_base, uint32_t& w0, uint32_t& w1) {
    constexpr int kRowWords = (8 * Stride) / 4;
    constexpr int kByte = KS * kB4Block + 1;
    constexpr int kOff = kByte & 3;
    constexpr int kWord = (kByte - kOff) >> 2;
    const uint32_t* w = w_base + R * kRowWords + kWord;
    w0 = w[0];
    if constexpr (kOff != 0) w1 = w[1];
}

template <int KS, int R, int LiveMT, int Stride>
__device__ __forceinline__ void mma_w4_r(float (*acc)[4][4], const unsigned (&af)[LiveMT][4],
                                         const unsigned (&sfa)[LiveMT], const unsigned (&sfb)[4],
                                         const uint32_t* w_base, uint32_t& cur_w0, uint32_t& cur_w1) {
    uint32_t nxt_w0 = 0, nxt_w1 = 0;
    if constexpr (R + 1 < 4) {
        load_w4_words<KS, R + 1, Stride>(w_base, nxt_w0, nxt_w1);
    } else if constexpr (KS + 1 < 4) {
        load_w4_words<KS + 1, 0, Stride>(w_base, nxt_w0, nxt_w1);
    }
    constexpr int kOff = (KS * kB4Block + 1) & 3;
    const uint32_t x = kOff ? __funnelshift_r(cur_w0, cur_w1, 8 * kOff) : cur_w0;
    const unsigned b0 = (x << 2) & 0x3C3C3C3Cu;
    const unsigned b1 = (x >> 2) & 0x3C3C3C3Cu;
#pragma unroll
    for (int mt = 0; mt < LiveMT; ++mt)
        mma_mxfp8<KS, true>(acc[mt][R], af[mt], b0, b1, sfa[mt], sfb[R]);
    cur_w0 = nxt_w0;
    cur_w1 = nxt_w1;
}

template <bool GATHER, bool SWIGLU, bool W4, bool FULL = false, bool Wide = false>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                           int brow0, int cnt, int first, const uint8_t* a_codes,
                                           const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                           size_t row_bytes, int rb, int half) {
    constexpr int BT = Wide ? 2 * kBT4 : W4 ? kBT4 : kBT;
    constexpr int Tile = BT / 2;
    constexpr int ACodeBytes = BT * kBK;
    constexpr int AStage = ACodeBytes + BT * 4;
    constexpr int NS = W4 ? kNS4 : kNS;
    constexpr int Stride = Wide ? kB4Row : W4 ? kB4RowStride : kBRowStride;
    constexpr int BStage = kBR * Stride;
    uint8_t* as = smem + stage * AStage;
    uint8_t* bs = smem + NS * AStage + stage * BStage;
    const int n_rows = FULL ? BT : (ntiles * Tile);
    const uint8_t* a_codes_k = a_codes + (size_t) kt * kBK;
    const uint8_t* a_scales_k = a_scales + (size_t) kt * 4;
    static_assert(BT * 8 % kThreads == 0);
#pragma unroll
    for (int j = 0; j < BT * 8 / kThreads; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if constexpr (!FULL) {
            if (i >= n_rows * 8) break;
        }
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[Wide ? j : r] : brow0 + (FULL || first + r < cnt ? r : 0);
        cp_async16(as + swa(r, q << 4), a_codes_k + (size_t) src_row * (size_t) w_cols + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[Wide ? 6 : r] : brow0 + (FULL || first + r < cnt ? r : 0);
        cp_async4(as + ACodeBytes + r * 4, a_scales_k + (size_t) src_row * (size_t) (w_cols >> 5));
    }
    // A 68- or 132-byte slice starts 0, 4, 8 or 12 bytes into a 16-byte segment.
    // Both ends of the whole matrix are aligned, so all segments stay inside it.
    constexpr int copies = Stride / 16;
    if constexpr (Wide) {
        // Packed 17-word rows leave room for both activation stages. Copy 16 words then the trailing word.
        const uint8_t* w = w_src + (size_t) (rb * kBR) * row_bytes + (size_t) kt * kB4Row;
#pragma unroll
        for (int i = threadIdx.x; i < kBR * 16; i += kThreads) {
            const int row = i >> 4, off = (i & 15) * 4;
            cp_async4(bs + row * Stride + off, w + row * row_bytes + off);
        }
        const int row = threadIdx.x;
        if (row < kBR) cp_async4(bs + row * Stride + 64, w + row * row_bytes + 64);
    } else if constexpr (W4) {
        const uint8_t* w_tile_k = w_src + (size_t) (rb * kBR) * row_bytes + (size_t) kt * kB4Row;
#pragma unroll
        for (int i = (int) threadIdx.x; i < kBR * copies; i += kThreads) {
            const int row = i / copies, part = i - row * copies;
            const uint8_t* src = w_tile_k + (size_t) row * row_bytes;
            const uint8_t* src_al =
                reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
            cp_async16(bs + row * Stride + part * 16, src_al + part * 16);
        }
    } else {
        for (int i = threadIdx.x; i < kBR * copies; i += kThreads) {
            const int row = i / copies, part = i - row * copies;
            const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes +
                                 (size_t) kt * kBlockBytes;
            const uint8_t* src_al =
                reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
            cp_async16(bs + row * Stride + part * 16, src_al + part * 16);
        }
    }
}

template <bool GATHER, bool SWIGLU, bool W4, bool Wide = false>
__global__ __launch_bounds__(kThreads, (W4 && !Wide) ? 2 : 1) void gemm_kernel(const GemmArgs a) {
    constexpr int BT = Wide ? 2 * kBT4 : W4 ? kBT4 : kBT;
    constexpr int Tile = BT / 2;
    constexpr int BlockTiles = W4 ? kBlockTilesW4 : kBlockTiles;
    constexpr int MT = Tile / 16;
    static_assert(!Wide || (W4 && MT == 6));
    static_assert(!W4 || !SWIGLU, "W4A8 runs plain products only");
    static_assert((8 * kB4Row) % 16 == 0 && (kB4Row % 16) == 4, "W4 row stride alignment invariant");
    constexpr int ACodeBytes = BT * kBK;
    constexpr int AStage = ACodeBytes + BT * 4;
    constexpr int NS = W4 ? kNS4 : kNS;
    constexpr int Stride = Wide ? kB4Row : W4 ? kB4RowStride : kBRowStride;
    constexpr int BStage = kBR * Stride;
    extern __shared__ __align__(1024) uint8_t smem[];
    int32_t* tok_s = nullptr;

    // W4 tasks are one 1D grid in expert-major order, row tile outer and token block inner: each row tile's
    // weight slice stays hot across an expert's token blocks.
    const int rt = a.row_tiles;
    const int key = W4 ? (int) blockIdx.x : (int) blockIdx.y;
    if (key >= (W4 ? a.blk_off[a.n] * rt : a.blk_off[a.n])) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if ((W4 ? a.blk_off[mid] * rt : a.blk_off[mid]) <= key) lo = mid; else hi = mid;
    }
    const int j = lo;
    int tp, rb;
    if constexpr (W4) {
        const int nb = a.blk_off[j + 1] - a.blk_off[j];
        const int local = key - a.blk_off[j] * rt;
        rb = local / nb;
        tp = local - rb * nb;
        if constexpr (Wide) {
            if (tp & 1) return;   // The preceding block owns this pair within the same expert and row tile.
        }
    } else {
        tp = key - a.blk_off[j];
        rb = (int) blockIdx.x;
    }
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * (W4 ? kBT4 : kBT);
    if (first >= cnt) return;
    const bool full_tile = first + BT <= cnt;
    const int ntiles = full_tile ? BlockTiles : min(BlockTiles, (cnt - first + Tile - 1) / Tile);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * (W4 ? kB4Row : kBlockBytes);
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    int32_t gathered[7];
    if constexpr (GATHER && Wide) {
        // Each thread copies six code segments and at most one scale word per K stage.
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            const int r = i == 6 ? (int) threadIdx.x : (int) (threadIdx.x >> 3) + i * 32;
            gathered[i] = a.ids[brow0 + (r < BT && first + r < cnt ? r : 0)];
        }
        tok_s = gathered;
    } else if constexpr (GATHER) {
        __shared__ int32_t ids[BT];
        tok_s = ids;
        if (full_tile) {
            if ((int) threadIdx.x < BT) tok_s[threadIdx.x] = a.ids[brow0 + (int) threadIdx.x];
        } else if ((int) threadIdx.x < ntiles * Tile) {
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        }
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token tiles x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;
    const int a_off_base = (warp_m * Tile + a_row) * kBK;
    const int a_swz0 = a_col ^ ((a_row & 7) << 4);
    const int sfa_base = warp_m * Tile + sfa_row;

    static_assert(NS == 2);
    float acc[MT][4][4] = {};

    if constexpr (W4) {
        bool mt_live[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mt_live[mt] = first + warp_m * Tile + mt * 16 < cnt;

        // Every 8 rows advance by 8 * nkt * 68 B = 0 mod 16, so all four r-slices share one mod-16 offset.
        const int sr0 = warp_n * 32 + group;
        const uint8_t* base_row0 = w_src + (size_t) (rb * kBR + sr0) * row_bytes;
        const unsigned b_base_mod16_w4 = (unsigned) (reinterpret_cast<uintptr_t>(base_row0) & 15u);
        const int bs_base0 = sr0 * Stride;
        const int bs_scale_off0 = bs_base0 + tig * kB4Block;
        const int bs_data_off0 = bs_base0 + 4 * tig;

        auto compute_w4 = [&]<int LiveMT>(int kt) {
            const int st = kt & 1;
            const uint8_t* as = smem + st * AStage;
            const uint8_t* bs = smem + NS * AStage + st * BStage;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + ACodeBytes);

            unsigned sfa[LiveMT];
#pragma unroll
            for (int mt = 0; mt < LiveMT; ++mt) sfa[mt] = asc[sfa_base + mt * 16];

            const int pad = Wide ? 0 : (int) ((b_base_mod16_w4 + (unsigned) (kt << 2)) & 15u);
            const uint8_t* bs_scale = bs + bs_scale_off0 + pad;
            unsigned sfb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned v = bs_scale[r * (8 * Stride)];
                sfb[r] = v == 255u ? 0u : v;
            }

            const uint32_t* w_base = reinterpret_cast<const uint32_t*>(bs + bs_data_off0 + pad);
            const unsigned as_base = smem_addr(as) + (unsigned) a_off_base;

            uint32_t cur_w0 = 0, cur_w1 = 0;
            load_w4_words<0, 0, Stride>(w_base, cur_w0, cur_w1);
            auto step_w4 = [&]<int KS>() {
                unsigned af[LiveMT][4];
                const unsigned as_ks = as_base + (unsigned) (a_swz0 ^ (KS * 32));
#pragma unroll
                for (int mt = 0; mt < LiveMT; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], as_ks + (unsigned) (mt * 16 * kBK));
                mma_w4_r<KS, 0, LiveMT, Stride>(acc, af, sfa, sfb, w_base, cur_w0, cur_w1);
                mma_w4_r<KS, 1, LiveMT, Stride>(acc, af, sfa, sfb, w_base, cur_w0, cur_w1);
                mma_w4_r<KS, 2, LiveMT, Stride>(acc, af, sfa, sfb, w_base, cur_w0, cur_w1);
                mma_w4_r<KS, 3, LiveMT, Stride>(acc, af, sfa, sfb, w_base, cur_w0, cur_w1);
            };
            step_w4.template operator()<0>();
            step_w4.template operator()<1>();
            step_w4.template operator()<2>();
            step_w4.template operator()<3>();
        };

        auto stages = [&]<bool Full>() {
            auto load = [&](int kt) {
                load_stage<GATHER, false, true, Full, Wide>(kt & 1, kt, smem, tok_s, ntiles, brow0, cnt, first,
                                                           a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
                cp_commit();
            };
            if (nkt > 0) load(0);
            for (int kt = 0; kt < nkt; ++kt) {
                cp_wait<0>();
                __syncthreads();
                if (kt + 1 < nkt) load(kt + 1);
                if constexpr (Full) compute_w4.template operator()<MT>(kt);
                else if (live) {
                    if (mt_live[2]) compute_w4.template operator()<MT>(kt);
                    else if (mt_live[1]) compute_w4.template operator()<2>(kt);
                    else compute_w4.template operator()<1>(kt);
                }
            }
        };
        if (full_tile) stages.template operator()<true>();
        else stages.template operator()<false>();

        if (!live) return;

        const int base_m = warp_m * Tile + group;
        const int col0 = rb * kBR + warp_n * 32 + 2 * tig;
        auto epilogue_w4 = [&]<bool FULL>() {
            if (a.mx_codes) {
                const float cap = a.relu2_cap;
                const float inv_cap = 1.0f / cap;
                const int64_t F = (int64_t) a.row_tiles * kBR;
                const int blk = rb * (kBR / 32) + warp_n;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if constexpr (!FULL) {
                        if (!mt_live[mt]) continue;
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int lr = base_m + mt * 16 + h * 8;
                        float v[8];
                        float amax = 0.0f;
#pragma unroll
                        for (int r = 0; r < 4; ++r)
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                v[2 * r + e] = capped_relu2(acc[mt][r][2 * h + e], cap, inv_cap);
                                amax = fmaxf(amax, v[2 * r + e]);
                            }
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        if constexpr (!FULL) {
                            if (first + lr >= cnt) continue;
                        }
                        float inv;
                        const uint8_t sb = block_scale(amax, inv);
                        const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                        uint8_t* row = a.mx_codes + out_row * F + col0;
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                            *reinterpret_cast<uint16_t*>(row + r * 8) = (uint16_t) __nv_cvt_float2_to_fp8x2(
                                make_float2(v[2 * r] * inv, v[2 * r + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                        if (tig == 0) a.mx_scales[out_row * (F >> 5) + blk] = sb;
                    }
                }
            } else {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if constexpr (!FULL) {
                        if (!mt_live[mt]) continue;
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int lr = base_m + mt * 16 + h * 8;
                        if constexpr (!FULL) {
                            if (first + lr >= cnt) continue;
                        }
                        const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                        if (a.dst_f16) {
                            uint16_t* row_dst = a.dst_f16 + out_row * a.ld_dst + col0;
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                                *reinterpret_cast<__half2*>(row_dst + r * 8) = __floats2half2_rn(v0, v1);
                            }
                        } else {
                            float* row_dst = a.dst + out_row * a.ld_dst + col0;
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                                *reinterpret_cast<float2*>(row_dst + r * 8) = make_float2(v0, v1);
                            }
                        }
                    }
                }
            }
        };
        if (full_tile) epilogue_w4.template operator()<true>();
        else           epilogue_w4.template operator()<false>();
    } else {
        unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

#pragma unroll
    for (int s0 = 0; s0 < NS - 1; ++s0) {
        if (s0 < nkt)
            load_stage<GATHER, SWIGLU, false>(s0, s0, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes, a.a_scales,
                                              a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
    }

    for (int kt = 0; kt < nkt; ++kt) {
        // The same barrier covers the copies into this stage and the last reads from the other one.
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < nkt) {
            load_stage<GATHER, SWIGLU, false>((kt + 1) % NS, kt + 1, smem, tok_s, ntiles, brow0, cnt, first,
                                              a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
            cp_commit();
        }

        if (live) {
            const int st = kt % NS;
            const uint8_t* as = smem + st * AStage;
            const uint8_t* bs = smem + NS * AStage + st * BStage;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + ACodeBytes);

            unsigned sfa[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) sfa[mt] = asc[sfa_base + mt * 16];

            unsigned sfb[4];
            const uint8_t* bp[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int pad = (int) ((b_base_mod16[r] + kt * kBlockBytes) & 15u);
                const uint8_t* p = bs + sr * kBRowStride + pad;
                bp[r] = p + 4;
                const unsigned v = *reinterpret_cast<const uint32_t*>(p);
                sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
            }

            const unsigned as_base = smem_addr(as) + (unsigned) a_off_base;
            auto step = [&]<int KS>() {
                unsigned af[MT][4];
                const unsigned as_ks = as_base + (unsigned) (a_swz0 ^ (KS * 32));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], as_ks + (unsigned) (mt * 16 * kBK));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* q = bp[r] + KS * 32;
                    const unsigned b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                    const unsigned b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
                        mma_mxfp8<KS, false>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            step.template operator()<2>();
            step.template operator()<3>();
        }
    }

    if (!live) return;

    const int base_m = warp_m * Tile + group;
    if constexpr (SWIGLU) {
        const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
        const float cg = a.gate_softcap, cu = a.up_softcap;
        const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                    const float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(gelu_tanh(g0), u0);
                        v1 = __fmul_rn(gelu_tanh(g1), u1);
                    } else {
                        const float gc0 = scg ? cg * fast_tanh(g0 * inv_cg) : g0;
                        const float gc1 = scg ? cg * fast_tanh(g1 * inv_cg) : g1;
                        const float uc0 = scu ? cu * fast_tanh(u0 * inv_cu) : u0;
                        const float uc1 = scu ? cu * fast_tanh(u1 * inv_cu) : u1;
                        v0 = __fmul_rn(__fmul_rn(gc0, fast_sigmoid(g0)), uc0);
                        v1 = __fmul_rn(__fmul_rn(gc1, fast_sigmoid(g1)), uc1);
                    }
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else if (a.mx_codes) {
        // A warp's 32 columns of a row are one MXFP8 block, spread over the 4 lanes of its group (8 values each):
        // the block's amax over those lanes, then each lane's codes, and lane 0 of the group the scale (the same
        // codes and scale as relu2 followed by quantize_tokens).
        const float cap = a.relu2_cap;
        const float inv_cap = 1.0f / cap;
        const int64_t F = (int64_t) a.row_tiles * kBR;
        const int blk = rb * (kBR / 32) + warp_n;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                const bool row_live = first + lr < cnt;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        v[2 * r + e] = capped_relu2(acc[mt][r][2 * h + e], cap, inv_cap);
                        amax = fmaxf(amax, v[2 * r + e]);
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if (!row_live) continue;
                float inv;
                const uint8_t sb = block_scale(amax, inv);
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                uint8_t* row = a.mx_codes + out_row * F + rb * kBR + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<uint16_t*>(row + r * 8) = (uint16_t) __nv_cvt_float2_to_fp8x2(
                        make_float2(v[2 * r] * inv, v[2 * r + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                if (tig == 0) a.mx_scales[out_row * (F >> 5) + blk] = sb;
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
    }
}

}  // namespace

bool quantize_relu2_strip(const Product& p, const float* strip, int64_t first, int64_t rows, cudaStream_t stream) {
    auto* out = static_cast<uint8_t*>(p.relu2_act);
    const dim3 grid((unsigned) rows, (unsigned) ((p.w_rows + 1023) / 1024));
    relu2_quantize_mxfp8_kernel<<<grid, 256, 0, stream>>>(strip, p.w_rows, first, p.relu2_cap, out,
                                                         out + scale_off(p.relu2_rows, p.w_rows));
    return cudaGetLastError() == cudaSuccess;
}

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * (size_t) (cols >> 5); }

static void plan_blocks_for(const int32_t* bounds, int n, int32_t* blk_off, void* stream, const char* name,
                            int block_tokens) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: %s n=%d", name, n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, blk_off, block_tokens);
    ck("plan_blocks");
}

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_for(bounds, n, blk_off, stream, "plan_blocks", kBT);
}

void plan_blocks_w4(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_for(bounds, n, blk_off, stream, "plan_blocks_w4", kBT4);
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_tokens");
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_f16 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<uint16_t><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_f16");
}

void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_range cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) max_rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, act_rows, cols, ld, codes, codes + scale_off(act_rows, cols), first, end, nullptr);
    ck("quantize_range");
}

void quantize_rows(const float* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_rows cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, ids);
    ck("quantize_rows");
}

void swiglu_clamped_quantize(const float* gate, const float* up, int64_t rows, int64_t n_ff, float limit, void* act,
                             void* stream) {
    if (rows <= 0) return;
    if (n_ff % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: swiglu_clamped_quantize n_ff %lld", (long long) n_ff);
        std::exit(1);
    }
    const int gpr = (int) (n_ff >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    swiglu_clamped_mxfp8_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, rows, n_ff, limit, codes,
                                                                             codes + scale_off(rows, n_ff));
    ck("swiglu_clamped_quantize");
}

namespace {
__global__ void write_table_kernel(const BlobTable t, unsigned long long* __restrict__ dst) {
    if ((int) threadIdx.x < t.n) dst[threadIdx.x] = (unsigned long long) (uintptr_t) t.blob[threadIdx.x];
}
}  // namespace

void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    if (t.n > kTableMax) {
        basalt::log::error("basalt", "prefill mxfp8: write_table n=%d", t.n);
        std::exit(1);
    }
    write_table_kernel<<<1, kTableMax, 0, (cudaStream_t) stream>>>(t, dst);
    ck("write_table");
}

void run(const Product& p, void* stream) {
    static const bool wide = [] {
        const char* v = std::getenv("BASALT_W4_192");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    run(p, stream, wide && !p.ids);
}

void run(const Product& p, void* stream, bool wide_w4) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (p.w_rows % kBR != 0 || p.w_cols % kBK != 0 || p.n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: bad shape [%lld x %lld] n=%d",
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    if (try_run_dense_lt(p, stream)) return;
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn, int bytes = kSmemBytes) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
                basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(gemm_kernel<true, true, false>);
        opt(gemm_kernel<false, true, false>);
        opt(gemm_kernel<true, false, false>);
        opt(gemm_kernel<false, false, false>);
        opt(gemm_kernel<true, false, true>, kSmemBytes4);
        opt(gemm_kernel<false, false, true>, kSmemBytes4);
        opt(gemm_kernel<true, false, true, true>, kWideBytes);
        opt(gemm_kernel<false, false, true, true>, kWideBytes);
        raised[dev].store(true, std::memory_order_release);
    }
    GemmArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + scale_off(p.act_rows, p.w_cols);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.row_tiles = (int) (p.w_rows / kBR);
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    if (p.relu2_act) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: the squared-ReLU planes take the plain product");
            std::exit(1);
        }
        a.mx_codes = static_cast<uint8_t*>(p.relu2_act);
        a.mx_scales = a.mx_codes + scale_off(p.relu2_rows, p.w_rows);
        a.relu2_cap = p.relu2_cap;
    }
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    cudaStream_t s = (cudaStream_t) stream;
    if (p.w_mxfp4) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: MXFP4 weights take the plain product");
            std::exit(1);
        }
        const dim3 wgrid((unsigned) (p.blocks * a.row_tiles));
        if (wide_w4) {
            if (p.ids) gemm_kernel<true, false, true, true><<<wgrid, kThreads, kWideBytes, s>>>(a);
            else       gemm_kernel<false, false, true, true><<<wgrid, kThreads, kWideBytes, s>>>(a);
        } else if (p.ids) gemm_kernel<true, false, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        else       gemm_kernel<false, false, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
    }
    else if (p.ids && p.swiglu)  gemm_kernel<true, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_kernel<false, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_kernel<true, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else                         gemm_kernel<false, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    ck("run");
}

}  // namespace basalt::prefill::mxfp8
