// src/kernels/cuda/native_mmvq_mx.cu - native_mmvq for MXFP4 (39), MXFP8 (46) and BF16 (30) rows on tensor cores, against
// the Q8_1 activations of every other native_mmvq type (see include/basalt/kernels/native_mmvq.hpp).
//
// The arithmetic of nvfp4_grouped_mma.cuh's MXFP8 experts (mx_tile_mma): a block of 8 or 16 weight rows, its 8 logical
// warps taking the rows' 32-value blocks u = w + 8 j in turn; each block is two k16 MMAs from zero on exact operands
// (E4M3 codes and int8 values as f16, or BF16 weights and int8 values as bf16), then added as (d_x d_w) times that to
// one of four fp32 chains (j mod 4). Each logical warp's chains are added as (c0 + c2) + (c1 + c3), the warps as
// ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7)). A 16-warp block pairs (c0, c2) on warps 0..7 and (c1, c3) on
// warps 8..15; a 32-warp block splits all four chains across four physical warps per logical warp (wp = 8 c + w). All
// variants replay the exact same tree, so every output is bitwise identical across warp counts, row block sizes, load
// widths, and column counts.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes
constexpr int kRowsPerBlock = 16;

template <int TY>
__host__ __device__ constexpr int64_t row_bytes(int n_in) {
    if constexpr (TY == 39) return (int64_t) n_in / 32 * 17;
    return TY == 46 ? (int64_t) n_in / 128 * kMxBlock : (int64_t) n_in * 2;
}

int device_sms(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        // cudaStreamGetDevice is disallowed on a capturing stream (even under Relaxed mode) and invalidates the
        // capture; fall through to cudaGetDevice while capturing.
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
        return 0;
    }
    if (dev < 0 || dev >= 64) return 0;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <bool COHERENT, class T>
__device__ __forceinline__ T mx_input(const T* p) {
    if constexpr (COHERENT) return *p;
    else return __ldg(p);
}

template <int RPB, bool COHERENT_X, int kQ>
__device__ __forceinline__ void mxfp8_mma_ct1(const uint32_t* xg0, const uint32_t* x00, const uint32_t* x10, int u,
                                              int t, uint32_t wa0, uint32_t wa1, uint32_t wb0, uint32_t wb1,
                                              uint32_t sa, uint32_t sb, float (&acc)[kQ]) {
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t q0 = xg0 ? mx_input<COHERENT_X>(xg0 + 9 * u + 1 + t) : 0u;
    const uint32_t q1 = xg0 ? mx_input<COHERENT_X>(xg0 + 9 * u + 5 + t) : 0u;
    const float d0 = x00 ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x00 + 9 * u)))) : 0.0f;
    const float d1 = x10 ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x10 + 9 * u)))) : 0.0f;
    float c[4];
    {
        uint32_t a0[4], b00, b01;
        a0[0] = mxmma::e4m3x2_half2(wa0); a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
        if constexpr (RPB == 16) { a0[1] = mxmma::e4m3x2_half2(wb0); a0[3] = mxmma::e4m3x2_half2(wb0 >> 16); }
        else { a0[1] = 0u; a0[3] = 0u; }
        mxmma::s8x4_half2(q0, b00, b01);
        mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
    }
    {
        uint32_t a1[4], b10, b11;
        a1[0] = mxmma::e4m3x2_half2(wa1); a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
        if constexpr (RPB == 16) { a1[1] = mxmma::e4m3x2_half2(wb1); a1[3] = mxmma::e4m3x2_half2(wb1 >> 16); }
        else { a1[1] = 0u; a1[3] = 0u; }
        mxmma::s8x4_half2(q1, b10, b11);
        mxmma::mma_f16_k16(c, a1, b10, b11, c);
    }
    const float dwa = mxmma::ue8m0_f32(sa);
    acc[0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[0]);
    acc[1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[1]);
    if constexpr (RPB == 16) {
        const float dwb = mxmma::ue8m0_f32(sb);
        acc[2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[2]);
        acc[3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[3]);
    }
}

template <int CT, int RPB, bool COHERENT_X, int kChains, int kQ>
__device__ __forceinline__ void mxfp8_mma_multi(const uint32_t* const* xg, const uint32_t* const* x0,
                                                const uint32_t* const* x1, int col0, int ncols, int u, int t,
                                                int s, uint32_t wa0, uint32_t wa1, uint32_t wb0, uint32_t wb1,
                                                uint32_t sa, uint32_t sb, float (&acc)[CT][kChains][kQ]) {
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0[4], a1[4];
    a0[0] = mxmma::e4m3x2_half2(wa0); a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
    a1[0] = mxmma::e4m3x2_half2(wa1); a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
    const float dwa = mxmma::ue8m0_f32(sa);
    float dwb = 1.0f;
    if constexpr (RPB == 16) {
        a0[1] = mxmma::e4m3x2_half2(wb0); a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
        a1[1] = mxmma::e4m3x2_half2(wb1); a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
        dwb = mxmma::ue8m0_f32(sb);
    } else {
        a0[1] = 0u; a0[3] = 0u; a1[1] = 0u; a1[3] = 0u;
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;
        const uint32_t q0 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 1 + t) : 0u;
        const uint32_t q1 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 5 + t) : 0u;
        const float d0 = x0[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
        const float d1 = x1[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
        float c[4];
        uint32_t b00, b01, b10, b11;
        mxmma::s8x4_half2(q0, b00, b01);
        mxmma::s8x4_half2(q1, b10, b11);
        mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
        mxmma::mma_f16_k16(c, a1, b10, b11, c);
        acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
        acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
        if constexpr (RPB == 16) {
            acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
            acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
        }
    }
}

// Read-only weight load for MXFP8: wide blocks (16 or 32 warps, >= 4 superblocks per step) add a 256B L2 prefetch
// hint on the read-only path (without evict_first, so resident L2 data for adjacent kernels is not displaced); 8-warp
// blocks keep plain __ldg to avoid L2 over-fetching across high concurrent row counts.
template <int WPB>
__device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
    if constexpr (WPB >= 16) {
        uint32_t v;
        asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
        return v;
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
}

#include "native_mmvq_mxfp4.cuh"
#endif

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "q8_1 block");

// One warp quantizes 32 consecutive float values into one Q8_1 block, bitwise identical to native_quantize_q8_1.
__device__ __forceinline__ void q8_1_put_block(float xi, Q81Block* __restrict__ blk, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    blk->qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) blk->ds = q8_1_ds(d, sum);
}

/// Stage: rows [row0, row0 + RPB) of `w_base` times columns [col0, col0 + 8 CT) of `x_base` (column c at
/// `x_base + c * x_col_words`), written to `y_base + (col0 + col) * y_col_stride + row0 + row` (or local SMEM tile
/// `y_base + (8 * ct + col) * y_col_stride + row` when LOCAL_Y is true).
/// WPB is 8 (4 chains/warp), 16 (2 chains/warp), or 32 (1 chain/warp); RPB is 8 or 16 rows/block.
/// BF16_U4 uses 16-byte cache-streaming loads for BF16. GATHER: the block's rows are w_base's rows gather[row0 + i]
/// (written at row0 + i as before), each the bits it has in place.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool GATHER = false, bool COHERENT_X = false,
          bool LOCAL_Y = false, bool PLANAR = false>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ w_base, const uint32_t* x_base,
                                              float* __restrict__ y_base, int n_in, int ncols, int64_t x_col_words,
                                              int64_t y_col_stride, int row0, int col0, int tid, float* s_part,
                                              const int* __restrict__ gather = nullptr,
                                              const uint8_t* __restrict__ sc_base = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WPB == 8 || WPB == 16 || WPB == 32);
    static_assert(RPB == 8 || RPB == 16);
    static_assert(!PLANAR || (TY == 46 && !GATHER));
    constexpr int kThreads = 32 * WPB;
    constexpr int kChains = 32 / WPB;
    constexpr int kQ = RPB == 16 ? 4 : 2;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp_lo = wp & 7, wp_hi = wp >> 3;
    const int nb = n_in / 32;
    const uint8_t *wra = nullptr, *wrb = nullptr;
    if constexpr (!PLANAR) {
        const int64_t rb = row_bytes<TY>(n_in);
        wra = w_base + (int64_t) (GATHER ? gather[row0 + g] : row0 + g) * rb;
        wrb = GATHER ? w_base + (int64_t) gather[row0 + 8 + g] * rb : wra + 8 * rb;
    }
    // the thread's activation columns: B fragment column 8 ct + g, C fragment columns 8 ct + 2 t and the next
    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? x_base + (int64_t) cg * x_col_words : nullptr;
        x0[ct] = c0 < ncols ? x_base + (int64_t) c0 * x_col_words : nullptr;
        x1[ct] = c0 + 1 < ncols ? x_base + (int64_t) (c0 + 1) * x_col_words : nullptr;
    }
    float acc[CT][kChains][kQ] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_iters = (nb + WPB - 1) / WPB;
    if constexpr (TY == 39) {
        static_assert(RPB == 16 && COHERENT_X);
        mx4_tiles<CT, WPB>(wra, wrb, xg, x0, x1, wp, t, nb, col0, ncols, acc);
    } else if constexpr (TY == 46 && PLANAR && CT == 1) {
        // Direct per-lane coalesced 4-byte read-only loads with 1-step register double-buffering (zero .cs eviction,
        // zero warp shuffles, zero 132-byte stride math).
        constexpr int kWStep = WPB * 32;
        const uint8_t* qa = w_base + (int64_t) (row0 + g) * n_in + (int64_t) wp * 32 + 4 * t;
        const uint8_t* sa_p = sc_base + (int64_t) (row0 + g) * nb + wp;
        if (wp < nb) {
            uint32_t wa0 = ld_mx_u32<WPB>(qa), wa1 = ld_mx_u32<WPB>(qa + 16), sa = __ldg(sa_p);
            uint32_t wb0 = 0u, wb1 = 0u, sb = 0u;
            if constexpr (RPB == 16) {
                const uint8_t* qb = qa + (int64_t) 8 * n_in;
                wb0 = ld_mx_u32<WPB>(qb); wb1 = ld_mx_u32<WPB>(qb + 16); sb = __ldg(sa_p + (int64_t) 8 * nb);
            }
#pragma unroll 1
            for (int m0 = 0; m0 < n_iters; m0 += kChains) {
#pragma unroll
                for (int s = 0; s < kChains; ++s) {
                    const int u = wp + WPB * (m0 + s);
                    if (u >= nb) break;   // warp-uniform: the warps past the row's last block
                    uint32_t n_wa0 = 0u, n_wa1 = 0u, n_wb0 = 0u, n_wb1 = 0u, n_sa = 0u, n_sb = 0u;
                    if (u + WPB < nb) {
                        qa += kWStep; sa_p += WPB;
                        n_wa0 = ld_mx_u32<WPB>(qa); n_wa1 = ld_mx_u32<WPB>(qa + 16);
                        n_sa = __ldg(sa_p);
                        if constexpr (RPB == 16) {
                            const uint8_t* qb = qa + (int64_t) 8 * n_in;
                            n_wb0 = ld_mx_u32<WPB>(qb); n_wb1 = ld_mx_u32<WPB>(qb + 16);
                            n_sb = __ldg(sa_p + (int64_t) 8 * nb);
                        }
                    }
                    mxfp8_mma_ct1<RPB, COHERENT_X>(xg[0], x0[0], x1[0], u, t, wa0, wa1, wb0, wb1, sa, sb, acc[0][s]);
                    wa0 = n_wa0; wa1 = n_wa1; sa = n_sa;
                    if constexpr (RPB == 16) { wb0 = n_wb0; wb1 = n_wb1; sb = n_sb; }
                }
            }
        }
    } else if constexpr (TY == 46 && PLANAR) {
        constexpr int kWStep = WPB * 32;
        const uint8_t* qa = w_base + (int64_t) (row0 + g) * n_in + (int64_t) wp * 32 + 4 * t;
        const uint8_t* sa_p = sc_base + (int64_t) (row0 + g) * nb + wp;
#pragma unroll 1
        for (int m0 = 0; m0 < n_iters; m0 += kChains) {
#pragma unroll
            for (int s = 0; s < kChains; ++s) {
                const int u = wp + WPB * (m0 + s);
                if (u >= nb) break;   // warp-uniform: the warps past the row's last block
                const uint32_t wa0 = ld_mx_u32<WPB>(qa), wa1 = ld_mx_u32<WPB>(qa + 16), sa = __ldg(sa_p);
                uint32_t wb0 = 0u, wb1 = 0u, sb = 0u;
                if constexpr (RPB == 16) {
                    const uint8_t* qb = qa + (int64_t) 8 * n_in;
                    wb0 = ld_mx_u32<WPB>(qb); wb1 = ld_mx_u32<WPB>(qb + 16); sb = __ldg(sa_p + (int64_t) 8 * nb);
                }
                qa += kWStep; sa_p += WPB;
                mxfp8_mma_multi<CT, RPB, COHERENT_X>(xg, x0, x1, col0, ncols, u, t, s, wa0, wa1, wb0, wb1, sa, sb, acc);
            }
        }
    } else if constexpr (TY == 46 && CT == 1) {
        // 1-step weight register double-buffering overlaps iteration m+1's weight/scale loads with iteration m's MMA.
        constexpr int kWStep = (WPB / 4) * kMxBlock;
        const int s_off = wp & 3;
        const int q_off = 4 + 32 * s_off + 4 * t;
        const uint8_t* ba = wra + (int64_t) (wp >> 2) * kMxBlock;
        const uint8_t* bb = wrb + (int64_t) (wp >> 2) * kMxBlock;
        if (wp < nb) {
            uint32_t wa0 = ld_mx_u32<WPB>(ba + q_off), wa1 = ld_mx_u32<WPB>(ba + q_off + 16), sa = __ldg(ba + s_off);
            uint32_t wb0 = 0u, wb1 = 0u, sb = 0u;
            if constexpr (RPB == 16) {
                wb0 = ld_mx_u32<WPB>(bb + q_off); wb1 = ld_mx_u32<WPB>(bb + q_off + 16); sb = __ldg(bb + s_off);
            }
#pragma unroll 1
            for (int m0 = 0; m0 < n_iters; m0 += kChains) {
#pragma unroll
                for (int s = 0; s < kChains; ++s) {
                    const int u = wp + WPB * (m0 + s);
                    if (u >= nb) break;   // warp-uniform: the warps past the row's last block
                    uint32_t n_wa0 = 0u, n_wa1 = 0u, n_wb0 = 0u, n_wb1 = 0u, n_sa = 0u, n_sb = 0u;
                    if (u + WPB < nb) {
                        ba += kWStep;
                        n_wa0 = ld_mx_u32<WPB>(ba + q_off); n_wa1 = ld_mx_u32<WPB>(ba + q_off + 16);
                        n_sa = __ldg(ba + s_off);
                        if constexpr (RPB == 16) {
                            bb += kWStep;
                            n_wb0 = ld_mx_u32<WPB>(bb + q_off); n_wb1 = ld_mx_u32<WPB>(bb + q_off + 16);
                            n_sb = __ldg(bb + s_off);
                        }
                    }
                    mxfp8_mma_ct1<RPB, COHERENT_X>(xg[0], x0[0], x1[0], u, t, wa0, wa1, wb0, wb1, sa, sb, acc[0][s]);
                    wa0 = n_wa0; wa1 = n_wa1; sa = n_sa;
                    if constexpr (RPB == 16) { wb0 = n_wb0; wb1 = n_wb1; sb = n_sb; }
                }
            }
        }
    } else if constexpr (TY == 46) {
        // Unroll only across kChains so the chain index stays compile-time constant without inflating CT>=2 registers.
#pragma unroll 1
        for (int m0 = 0; m0 < n_iters; m0 += kChains) {
#pragma unroll
            for (int s = 0; s < kChains; ++s) {
                const int u = wp + WPB * (m0 + s);
                if (u >= nb) break;   // warp-uniform: the warps past the row's last block
                const uint8_t* ba = wra + (u >> 2) * kMxBlock;
                const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
                const uint32_t wa0 = ld_mx_u32<WPB>(qa), wa1 = ld_mx_u32<WPB>(qa + 16), sa = __ldg(ba + (u & 3));
                uint32_t wb0 = 0u, wb1 = 0u, sb = 0u;
                if constexpr (RPB == 16) {
                    const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
                    const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                    wb0 = ld_mx_u32<WPB>(qb); wb1 = ld_mx_u32<WPB>(qb + 16); sb = __ldg(bb + (u & 3));
                }
                mxfp8_mma_multi<CT, RPB, COHERENT_X>(xg, x0, x1, col0, ncols, u, t, s, wa0, wa1, wb0, wb1, sa, sb, acc);
            }
        }
    } else {
        const int src0 = (g << 2) | (t >> 1), src1 = src0 | 2;
#pragma unroll 4
        for (int m = 0; m < n_iters; ++m) {
            const int u = wp + WPB * m;
            if (u >= nb) break;   // warp-uniform: the warps past the row's last block
            const int s = kChains == 1 ? 0 : (m & (kChains - 1));
            uint32_t a0[4], a1[4];
            if constexpr (BF16_U4) {   // four lanes read 64 contiguous bytes via 16-byte streaming loads, then shuffle
                const uint4 qa = ld_cs_u4(wra + 64 * u + 16 * t);
                const uint32_t a0_lo_x = __shfl_sync(0xffffffffu, qa.x, src0);
                const uint32_t a0_lo_y = __shfl_sync(0xffffffffu, qa.y, src0);
                const uint32_t a0_hi_x = __shfl_sync(0xffffffffu, qa.z, src0);
                const uint32_t a0_hi_y = __shfl_sync(0xffffffffu, qa.w, src0);
                const uint32_t a1_lo_x = __shfl_sync(0xffffffffu, qa.x, src1);
                const uint32_t a1_lo_y = __shfl_sync(0xffffffffu, qa.y, src1);
                const uint32_t a1_hi_x = __shfl_sync(0xffffffffu, qa.z, src1);
                const uint32_t a1_hi_y = __shfl_sync(0xffffffffu, qa.w, src1);
                a0[0] = (t & 1) ? a0_hi_x : a0_lo_x; a0[2] = (t & 1) ? a0_hi_y : a0_lo_y;
                a1[0] = (t & 1) ? a1_hi_x : a1_lo_x; a1[2] = (t & 1) ? a1_hi_y : a1_lo_y;
                if constexpr (RPB == 16) {
                    const uint4 qb = ld_cs_u4(wrb + 64 * u + 16 * t);
                    const uint32_t b0_lo_x = __shfl_sync(0xffffffffu, qb.x, src0);
                    const uint32_t b0_lo_y = __shfl_sync(0xffffffffu, qb.y, src0);
                    const uint32_t b0_hi_x = __shfl_sync(0xffffffffu, qb.z, src0);
                    const uint32_t b0_hi_y = __shfl_sync(0xffffffffu, qb.w, src0);
                    const uint32_t b1_lo_x = __shfl_sync(0xffffffffu, qb.x, src1);
                    const uint32_t b1_lo_y = __shfl_sync(0xffffffffu, qb.y, src1);
                    const uint32_t b1_hi_x = __shfl_sync(0xffffffffu, qb.z, src1);
                    const uint32_t b1_hi_y = __shfl_sync(0xffffffffu, qb.w, src1);
                    a0[1] = (t & 1) ? b0_hi_x : b0_lo_x; a0[3] = (t & 1) ? b0_hi_y : b0_lo_y;
                    a1[1] = (t & 1) ? b1_hi_x : b1_lo_x; a1[3] = (t & 1) ? b1_hi_y : b1_lo_y;
                } else {
                    a0[1] = 0u; a0[3] = 0u;
                    a1[1] = 0u; a1[3] = 0u;
                }
            } else {   // values 4 t .. 4 t + 3 and 16 + 4 t .. as bf16 pairs
                const uint2 va0 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 4 * t)));
                const uint2 va1 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 16 + 4 * t)));
                a0[0] = va0.x; a0[2] = va0.y;
                a1[0] = va1.x; a1[2] = va1.y;
                if constexpr (RPB == 16) {
                    const uint2 vb0 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 4 * t)));
                    const uint2 vb1 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 16 + 4 * t)));
                    a0[1] = vb0.x; a0[3] = vb0.y;
                    a1[1] = vb1.x; a1[3] = vb1.y;
                } else {
                    a0[1] = 0u; a0[3] = 0u;
                    a1[1] = 0u; a1[3] = 0u;
                }
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform: the column tiles past the call's columns
                const uint32_t q0 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 1 + t) : 0u;
                const uint32_t q1 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 5 + t) : 0u;
                const float d0 =
                    x0[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                const float d1 =
                    x1[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                float c[4];
                mxmma::mma_bf16_k16(c, a0, mxmma::s8x2_bf16x2(q0), mxmma::s8x2_bf16x2(q0 >> 16), kZero);
                mxmma::mma_bf16_k16(c, a1, mxmma::s8x2_bf16x2(q1), mxmma::s8x2_bf16x2(q1 >> 16), c);
                acc[ct][s][0] = __fmaf_rn(d0, c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(d1, c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(d0, c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(d1, c[3], acc[ct][s][3]);
                }
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            float val;
            if constexpr (WPB == 8) {
                const float u0 = __fadd_rn(acc[ct][0][q], acc[ct][2][q]);
                const float u1 = __fadd_rn(acc[ct][1][q], acc[ct][3][q]);
                val = __fadd_rn(u0, u1);
            } else if constexpr (WPB == 16) {
                val = __fadd_rn(acc[ct][0][q], acc[ct][1][q]);
            } else {
                val = acc[ct][0][q];
            }
            s_part[(col * RPB + row) * (WPB + 1) + wp_hi * 8 + wp_lo] = val;
        }
        __syncthreads();
        for (int idx = tid; idx < 8 * RPB; idx += kThreads) {
            const int row = idx & (RPB - 1), col = idx / RPB;
            if (col0 + 8 * ct + col >= ncols) continue;
            const float* p = s_part + (col * RPB + row) * (WPB + 1);
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr (WPB == 8) {
                    wv[w] = p[w];
                } else if constexpr (WPB == 16) {
                    wv[w] = __fadd_rn(p[w], p[8 + w]);
                } else {
                    const float u0 = __fadd_rn(p[w], p[16 + w]);
                    const float u1 = __fadd_rn(p[8 + w], p[24 + w]);
                    wv[w] = __fadd_rn(u0, u1);
                }
            }
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            const float sum = __fadd_rn(r0, r1);
            if constexpr (LOCAL_Y) {
                y_base[(int64_t) (8 * ct + col) * y_col_stride + row] = sum;
            } else {
                y_base[(int64_t) (col0 + 8 * ct + col) * y_col_stride + row0 + row] = sum;
            }
        }
    }
#else
    (void) w_base; (void) x_base; (void) y_base; (void) n_in; (void) ncols;
    (void) x_col_words; (void) y_col_stride; (void) row0; (void) col0; (void) tid; (void) s_part; (void) gather;
    (void) sc_base;
    __trap();
#endif
}

/// Rows [RPB * blockIdx.x, + RPB) times columns [8 CT blockIdx.y, + 8 CT) of the Q8_1 activations X (column c's blocks at
/// X + 9 c (n_in / 32) words). TY 46: block_mxfp8 (or planar MXFP8 when PLANAR) rows; TY 30: BF16 rows.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, int Width = 0, bool PLANAR = false>
__global__ void __launch_bounds__(32 * WPB, (WPB == 16 && CT == 1) ? 2 : 1) mx_mmvq_kernel(
    const uint8_t* __restrict__ W, const uint32_t* X, float* __restrict__ Y, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    if constexpr (TY == 46 && Width == 1536) {
        // Each of the first RPB warps prefetches one short weight row while the producer finishes the activations.
        static_assert(WPB >= RPB);
        const int wp = (int) threadIdx.x >> 5;
        const int lane = (int) threadIdx.x & 31;
        if (wp < RPB) {
            const int row = (int) blockIdx.x * RPB + wp;
            if constexpr (PLANAR) {
                if (lane < 12)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(W + (int64_t) row * 1536 + lane * 128));
                else if (lane == 12)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(W + (int64_t) n_out * 1536 + (int64_t) row * 48));
            } else {
                constexpr int64_t rb = row_bytes<46>(1536);
                const int off = lane * 128;
                if (off < rb)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(W + (int64_t) row * rb + off));
            }
        }
    }
    pdl_wait();
    if constexpr (Width) n_in = Width;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    const uint8_t* sc_base = PLANAR ? W + (int64_t) n_out * (int64_t) n_in : nullptr;
    mx_mmvq_stage<TY, CT, WPB, BF16_U4, RPB, false, (TY == 46 || TY == 39), false, PLANAR>(
        W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out, (int) blockIdx.x * RPB, (int) blockIdx.y * 8 * CT,
        (int) threadIdx.x, s_part, nullptr, sc_base);
}

/// MX MMVQ fused with squared clamped ReLU -> Q8_1: 1 CTA owns 32 contiguous output rows (1 exact Q8_1 block)
/// computed as two 16-row mx_mmvq_stage passes into SMEM, then 1 warp per column quantizes directly to YQ.
/// Bitwise identical to native_mxfp8_mmvq followed by relu2_q8_1.
template <int CT, int Width = 0, bool PLANAR = false, int TY = 46>
__global__ void __launch_bounds__(512, CT == 1 ? 2 : 1) mx_mmvq_relu2_q8_1_kernel(
    const uint8_t* __restrict__ W, const uint32_t* X, Q81Block* __restrict__ YQ, int n_in, int n_out, int ncols,
    float cap) {
    constexpr int WPB = 16;
    constexpr int RPB = 16;
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    __shared__ float s_h[8 * CT][33];
    const int row0 = (int) blockIdx.x * 32;
    const int col0 = (int) blockIdx.y * 8 * CT;
    const int tid = (int) threadIdx.x;
    const int wp = tid >> 5, lane = tid & 31;
    pdl_wait();
    if constexpr (Width) n_in = Width;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    const uint8_t* sc_base = PLANAR ? W + (int64_t) n_out * (int64_t) n_in : nullptr;
    mx_mmvq_stage<TY, CT, WPB, false, RPB, false, true, true, PLANAR>(
        W, X, &s_h[0][0], n_in, ncols, x_col_words, 33, row0, col0, tid, s_part, nullptr, sc_base);
    __syncthreads();
    pdl_launch_dependents();
    if (TY == 39 && row0 + 16 == n_out) {
        if (tid < 8 * CT * 16) s_h[tid / 16][16 + tid % 16] = 0.0f;
    } else {
        mx_mmvq_stage<TY, CT, WPB, false, RPB, false, true, true, PLANAR>(
            W, X, &s_h[0][0] + 16, n_in, ncols, x_col_words, 33, row0 + 16, col0, tid, s_part, nullptr, sc_base);
    }
    __syncthreads();
#pragma unroll
    for (int cw = wp; cw < 8 * CT; cw += WPB) {
        const int c = col0 + cw;
        if (c < ncols) {
            const float u = s_h[cw][lane];
            const float v = fmaxf(cap * tanhf(u / cap), 0.0f);
            const float r = __fmul_rn(v, v);
            q8_1_put_block(r, YQ + (int64_t) c * (TY == 39 ? (n_out + 31) / 32 : n_out / 32) + blockIdx.x, lane);
        }
    }
}

__global__ void mxfp8_pack_planar_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_codes,
                                         uint8_t* __restrict__ dst_scales, int n_in, int n_out) {
    const int k_blocks = n_in >> 7;
    const int64_t blk = (int64_t) blockIdx.x * 8 + ((int) threadIdx.x >> 5);
    if (blk >= (int64_t) n_out * k_blocks) return;
    const int lane = (int) threadIdx.x & 31;
    const int64_t r = blk / k_blocks, g = blk - r * k_blocks;
    const uint8_t* sb = src + blk * kMxBlock;
    reinterpret_cast<uint32_t*>(dst_codes + r * n_in + (g << 7))[lane] =
        *reinterpret_cast<const uint32_t*>(sb + 4 + (lane << 2));
    if (lane == 0)
        reinterpret_cast<uint32_t*>(dst_scales + r * (n_in >> 5))[g] = *reinterpret_cast<const uint32_t*>(sb);
}

/// Two equal-shape matrices sharing one Q8_1 input: blockIdx.y selects matrix 0 or 1, blockIdx.z the column tile.
template <int TY, int CT, int WPB, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB, (WPB == 16 && CT == 1) ? 2 : 1) mx_mmvq_pair_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const uint32_t* __restrict__ X,
    float* __restrict__ Y0, float* __restrict__ Y1, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const uint8_t* W = blockIdx.y == 0 ? W0 : W1;
    float* Y = blockIdx.y == 0 ? Y0 : Y1;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                           (int) blockIdx.x * RPB, (int) blockIdx.z * 8 * CT, (int) threadIdx.x,
                                           s_part);
}

/// Block-diagonal grouped variant: group blockIdx.y, rows [RPB * blockIdx.x, + RPB), columns [8 CT blockIdx.z, + 8 CT).
template <int TY, int CT, int WPB = 8, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_grouped_kernel(const uint8_t* __restrict__ W,
                                                                   const uint32_t* __restrict__ X,
                                                                   float* __restrict__ Y, int n_in, int n_out,
                                                                   int n_groups, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int grp = (int) blockIdx.y;
    const int64_t rb = row_bytes<TY>(n_in);
    const int64_t group_x_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W + (int64_t) grp * n_out * rb, X + (int64_t) grp * group_x_words,
                                           Y + (int64_t) grp * n_out, n_in, ncols, (int64_t) n_groups * group_x_words,
                                           (int64_t) n_groups * n_out, (int) blockIdx.x * RPB,
                                           (int) blockIdx.z * 8 * CT, (int) threadIdx.x, s_part);
}

/// Listed rows: column blockIdx.y's rows list[c * cap + i] for i < count[c] (16 a block), their logits into
/// y[c * cap + i]. The list is padded with valid rows to a multiple of 16.
__global__ void __launch_bounds__(512) mx_mmvq_rows_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           int n_in, const int* __restrict__ list,
                                                           const int* __restrict__ count, int cap, float* __restrict__ Y) {
    __shared__ float s_part[8 * 16 * (16 + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int c = (int) blockIdx.y, row0 = (int) blockIdx.x * 16;
    if (row0 >= count[c]) return;   // block-uniform
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<46, 1, 16, false, 16, true>(W, X + (int64_t) c * x_col_words, Y + (int64_t) c * cap, n_in, 1,
                                              x_col_words, 0, row0, 0, (int) threadIdx.x, s_part, list + (int64_t) c * cap);
}

template <int CT, bool PLANAR = false>
void launch_mxfp8_ct(const uint8_t* w, const uint32_t* x, float* y, int n_in, int n_out, int ncols, dim3 grid,
                     unsigned y_tiles, bool narrow_32w, bool wide_32w, bool mid_16w, cudaStream_t s) {
    if (narrow_32w) {
        const dim3 grid8((unsigned) (n_out / 8), y_tiles);
        launch_pdl(mx_mmvq_kernel<46, CT, 32, false, 8, 0, PLANAR>, grid8, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
    } else if (wide_32w) {
        launch_pdl(mx_mmvq_kernel<46, CT, 32, false, 16, 0, PLANAR>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
    } else if (mid_16w && n_out == 3072 && n_in == 1536) {
        // Three full iterations for the short output projection.
        launch_pdl(mx_mmvq_kernel<46, CT, 16, false, 16, 1536, PLANAR>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
    } else if (mid_16w && n_out == 3072 && (n_in == 12288 || (n_in == 4096 && ncols <= 4))) {
        // Spread longer rows over more blocks without changing which warps sum a row.
        const dim3 grid8((unsigned) (n_out / 8), y_tiles);
        launch_pdl(mx_mmvq_kernel<46, CT, 16, false, 8, 0, PLANAR>, grid8, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
    } else if (mid_16w && n_in == 3072) {
        // Six full iterations per warp. Keep the same two accumulation chains and reduction.
        launch_pdl(mx_mmvq_kernel<46, CT, 16, false, 16, 3072, PLANAR>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
    } else if (mid_16w) {
        launch_pdl(mx_mmvq_kernel<46, CT, 16, false, 16, 0, PLANAR>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
    } else {
        launch_pdl(mx_mmvq_kernel<46, CT, 8, false, 16, 0, PLANAR>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
    }
}

template <int TY, bool PLANAR = false>
void launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    static_assert(!PLANAR || TY == 46);
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument(TY == 46 ? "native MXFP8 MMVQ requires n_in a positive multiple of 128"
                                             : "native BF16 MMVQ requires n_in a positive multiple of 32");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MMVQ requires ncols > 0");
    const uintptr_t w_mask = PLANAR ? 15u : 7u;
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & w_mask) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ: null or misaligned pointer");
    const int ct = (TY == 46) ? (ncols <= 8 ? 1 : ncols <= 16 ? 2 : 3)
                              : (ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4);
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const dim3 grid((unsigned) row_blocks, (unsigned) y_tiles);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if constexpr (TY == 46) {
        const int sms = device_sms(s);
        const int blocks = row_blocks * y_tiles;
        // Wave-fit warp and row-block selection from SM count and K length; ncols > 16 uses CT=3 (up to 24 cols per
        // weight read) on the 16-warp RPB=8 L2::256B path and tiles wider batches across grid.y.
        const bool narrow_32w = nb >= 128 && sms > 0 && blocks <= sms / 4;
        const bool wide_32w = nb >= 128 && sms > 0 && blocks <= sms;
        const bool mid_16w = sms > 0 && ((row_blocks <= 2 * sms && nb >= 48) || nb >= 96);
        if (ct == 1) {
            launch_mxfp8_ct<1, PLANAR>(w, x, y, n_in, n_out, ncols, grid, (unsigned) y_tiles, narrow_32w, wide_32w,
                                       mid_16w, s);
        } else if (ct == 2) {
            launch_mxfp8_ct<2, PLANAR>(w, x, y, n_in, n_out, ncols, grid, (unsigned) y_tiles, narrow_32w, wide_32w,
                                       mid_16w, s);
        } else {
            const dim3 grid8((unsigned) (n_out / 8), (unsigned) y_tiles);
            if (n_in == 3072) {
                launch_pdl(mx_mmvq_kernel<46, 3, 16, false, 8, 3072, PLANAR>, grid8, dim3(512), 0, s, w, x, y, n_in,
                           n_out, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 3, 16, false, 8, 0, PLANAR>, grid8, dim3(512), 0, s, w, x, y, n_in, n_out,
                           ncols);
            }
        }
    } else {
        const bool aligned16 = (reinterpret_cast<uintptr_t>(weights) & 15) == 0;
        if (ct == 1) {
            if (aligned16 && nb >= 128)
                launch_pdl(mx_mmvq_kernel<30, 1, 32, true>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            else if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 1, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 1, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        } else if (ct == 2) {
            if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 2, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 2, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        } else {
            launch_pdl(mx_mmvq_kernel<30, 4, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 / BF16 MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1, int n_in,
                 int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 paired MMVQ requires ncols > 0");
    if (!weights0 || !weights1 || !x_q8_1 || !y0 || !y1 || (reinterpret_cast<uintptr_t>(weights0) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(weights1) & 7) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(y0) & 3) != 0 || (reinterpret_cast<uintptr_t>(y1) & 3) != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const auto s = static_cast<cudaStream_t>(stream);
    const int sms = device_sms(s);
    const int blocks = 2 * row_blocks * y_tiles;
    const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
    const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
    const dim3 grid((unsigned) row_blocks, 2u, (unsigned) y_tiles);
    const auto* w0 = static_cast<const uint8_t*>(weights0);
    const auto* w1 = static_cast<const uint8_t*>(weights1);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    if (ct == 1) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else if (ct == 2) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else {
        launch_pdl(mx_mmvq_pair_kernel<TY, 4, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("native MXFP8 paired MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups, int ncols,
                    void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_out a multiple of 16");
    if (n_groups <= 0 || n_groups > 65535)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_groups in 1..65535");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 grouped MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const dim3 grid((unsigned) (n_out / kRowsPerBlock), (unsigned) n_groups,
                    (unsigned) ((ncols + 8 * ct - 1) / (8 * ct)));
    const dim3 threads(256);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ct == 1) launch_pdl(mx_mmvq_grouped_kernel<TY, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else if (ct == 2) launch_pdl(mx_mmvq_grouped_kernel<TY, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else launch_pdl(mx_mmvq_grouped_kernel<TY, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 grouped MMVQ launch: ") + cudaGetErrorString(e));
}

template <bool PLANAR>
void launch_relu2_q8_1(const void* weights, const void* x_q8_1, void* y_q8_1, int n_in, int n_out, int ncols, float cap,
                       void* stream) {
    if (n_in <= 0 || n_in % 128 != 0)
        throw std::invalid_argument("native MXFP8 MMVQ relu2_q8_1 requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % 32 != 0)
        throw std::invalid_argument("native MXFP8 MMVQ relu2_q8_1 requires n_out a positive multiple of 32");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 MMVQ relu2_q8_1 requires ncols > 0");
    if (!(cap > 0.0f)) throw std::invalid_argument("native MXFP8 MMVQ relu2_q8_1 requires cap > 0");
    const uintptr_t w_mask = PLANAR ? 15u : 7u;
    if (!weights || !x_q8_1 || !y_q8_1 || x_q8_1 == y_q8_1 || (reinterpret_cast<uintptr_t>(weights) & w_mask) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y_q8_1) & 3) != 0)
        throw std::invalid_argument("native MXFP8 MMVQ relu2_q8_1: null, overlapping, or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 3;
    const dim3 grid((unsigned) (n_out / 32), (unsigned) ((ncols + 8 * ct - 1) / (8 * ct)));
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    auto* yq = static_cast<Q81Block*>(y_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ct == 1) {
        if (n_in == 3072) launch_pdl(mx_mmvq_relu2_q8_1_kernel<1, 3072, PLANAR>, grid, dim3(512), 0, s, w, x, yq, n_in, n_out, ncols, cap);
        else launch_pdl(mx_mmvq_relu2_q8_1_kernel<1, 0, PLANAR>, grid, dim3(512), 0, s, w, x, yq, n_in, n_out, ncols, cap);
    } else if (ct == 2) {
        if (n_in == 3072) launch_pdl(mx_mmvq_relu2_q8_1_kernel<2, 3072, PLANAR>, grid, dim3(512), 0, s, w, x, yq, n_in, n_out, ncols, cap);
        else launch_pdl(mx_mmvq_relu2_q8_1_kernel<2, 0, PLANAR>, grid, dim3(512), 0, s, w, x, yq, n_in, n_out, ncols, cap);
    } else {
        if (n_in == 3072) launch_pdl(mx_mmvq_relu2_q8_1_kernel<3, 3072, PLANAR>, grid, dim3(512), 0, s, w, x, yq, n_in, n_out, ncols, cap);
        else launch_pdl(mx_mmvq_relu2_q8_1_kernel<3, 0, PLANAR>, grid, dim3(512), 0, s, w, x, yq, n_in, n_out, ncols, cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("native MXFP8 MMVQ relu2_q8_1 launch: ") + cudaGetErrorString(e));
}

template <bool Fused>
void launch_mx4(const void* weights, const void* input, void* out, int n_in, int n_out, int ncols, float cap, void* stream) {
    if (n_in <= 0 || n_in % 128 || n_out <= 0 || n_out % 16 || ncols <= 0 || (Fused && !(cap > 0.0f)))
        throw std::invalid_argument("native MXFP4 MMVQ requires positive K % 128 == 0, rows % 16 == 0, columns and cap");
    if (!weights || !input || !out || input == out || ((uintptr_t(weights) | uintptr_t(input) | uintptr_t(out)) & 3))
        throw std::invalid_argument("native MXFP4 MMVQ: null, overlapping, or misaligned pointer");
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(input);
    const auto s = static_cast<cudaStream_t>(stream);
    auto run = [&]<int CT>() {
        const dim3 grid(Fused ? (n_out + 31) / 32 : n_out / 16, (ncols - 1) / (8 * CT) + 1);
        if constexpr (Fused) {
            launch_pdl(mx_mmvq_relu2_q8_1_kernel<CT, 0, false, 39>, grid, dim3(512), 0, s, w, x,
                       static_cast<Q81Block*>(out), n_in, n_out, ncols, cap);
        } else {
            launch_pdl(mx_mmvq_kernel<39, CT, 16, false>, grid, dim3(512), 0, s, w, x,
                       static_cast<float*>(out), n_in, n_out, ncols);
        }
    };
    if (ncols <= 8) run.template operator()<1>();
    else if (ncols <= 16) run.template operator()<2>();
    else run.template operator()<4>();
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP4 MMVQ launch: ") + cudaGetErrorString(e));
}

}  // namespace

void native_mxfp4_mmvq(const void* weights, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch_mx4<false>(weights, x, y, n_in, n_out, ncols, 0.0f, stream);
}

void native_mxfp4_mmvq_relu2_q8_1(const void* weights, const void* x, void* yq, int n_in, int n_out, int ncols,
                                 float cap, void* stream) {
    launch_mx4<true>(weights, x, yq, n_in, n_out, ncols, cap, stream);
}

void native_mxfp8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<46>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_mxfp8_pack_planar(const void* src, void* dst, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native_mxfp8_pack_planar requires n_in % 128 == 0 and n_out % 16 == 0");
    if (!src || !dst || src == dst || (reinterpret_cast<uintptr_t>(src) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(dst) & 15) != 0)
        throw std::invalid_argument("native_mxfp8_pack_planar: null, overlapping, or misaligned pointer");
    const int64_t total_blocks = (int64_t) n_out * (n_in / 128);
    const dim3 grid((unsigned) ((total_blocks + 7) / 8));
    auto* d = static_cast<uint8_t*>(dst);
    mxfp8_pack_planar_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src), d, d + (size_t) n_out * (size_t) n_in, n_in, n_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native_mxfp8_pack_planar: ") + cudaGetErrorString(e));
}

void native_mxfp8_planar_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                              void* stream) {
    launch<46, true>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_relu2_q8_1(const void* weights, const void* x_q8_1, void* y_q8_1, int n_in, int n_out,
                                  int ncols, float cap, void* stream) {
    launch_relu2_q8_1<false>(weights, x_q8_1, y_q8_1, n_in, n_out, ncols, cap, stream);
}

void native_mxfp8_planar_mmvq_relu2_q8_1(const void* weights, const void* x_q8_1, void* y_q8_1, int n_in, int n_out,
                                         int ncols, float cap, void* stream) {
    launch_relu2_q8_1<true>(weights, x_q8_1, y_q8_1, n_in, n_out, ncols, cap, stream);
}

void native_mxfp8_mmvq_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1,
                            int n_in, int n_out, int ncols, void* stream) {
    launch_pair<46>(weights0, weights1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups,
                               int ncols, void* stream) {
    launch_grouped<46>(weights, x_q8_1, y, n_in, n_out, n_groups, ncols, stream);
}

void native_mxfp8_mmvq_rows(const void* weights, const void* x_q8_1, int n_in, const int* list, const int* count, int cap,
                            int ncols, float* y, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || cap <= 0 || cap % 16 != 0 || ncols <= 0)
        throw std::invalid_argument("native_mxfp8_mmvq_rows: n_in a multiple of 128, cap a multiple of 16");
    launch_pdl(mx_mmvq_rows_kernel, dim3((unsigned) (cap / 16), (unsigned) ncols), dim3(512), 0, (cudaStream_t) stream,
               (const uint8_t*) weights, (const uint32_t*) x_q8_1, n_in, list, count, cap, y);
}

void native_bf16_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<30>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

}  // namespace basalt::kernels
