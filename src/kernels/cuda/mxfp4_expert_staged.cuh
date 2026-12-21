// src/kernels/cuda/mxfp4_expert_staged.cuh - the MXFP4 expert kernels of the latent 768, n_ff 4096 shape
// that stage their weight rows and the block's activations in shared memory, with an optional fused gateless
// squared-ReLU -> q8_1 epilogue on gate/up.
//
// The arithmetic is mxfp4_gu_pair24's, row_dot_multi's, and relu2_q8_1_entries_kernel's, in the same order, so every
// output bit matches the unfused kernels it replaces.
#pragma once

#include "mxfp4_cpasync.cuh"
#include "iq_kernels_quant.cuh"

namespace basalt::kernels {
namespace {

constexpr int kStNff = 4096;                     // the down row's inputs
constexpr int kStDnBytes = (kStNff / 32) * 17;   // a down row: 128 blocks of 17 bytes (2,176 B)
constexpr int kStDnRows = 8;                     // down rows per block, one per warp
constexpr int kStDnStageBytes = kStDnRows * kStDnBytes;
constexpr int kStGuHalfBytes = 16 * 408;         // 16 gate/up rows = 6,528 B
constexpr int kStGuStageBytes = 32 * 408;        // 32 gate/up rows = 13,056 B per TMA stage
// 30 experts of 768 x 4096 gateless MXFP4 occupy 30 * 3.1875 MiB = 95.625 MiB (< 96 MiB L2 on sm_120).
// Gate L2::evict_first above 30 groups so M=1..3 stay L2-warm while M>=4 stream cold weights cleanly.
constexpr int kStEvictGroups = 30;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// Empty groups have no weights to stage and do not count toward the CTA's final group.
__device__ __forceinline__ int st_next_group(int g, int ng, const int32_t* grp_start) {
    while (g < ng && grp_start[g] >= grp_start[g + 1]) g += (int) gridDim.y;
    return g;
}
#endif

// mxfp4_gu_pair24 with the activation blocks in shared memory (plain loads: __ldg is for global memory).
__device__ __forceinline__ Mxfp4Q8Half st_load_q8_half(const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(bq8_1->qs) + iqs;
    Mxfp4Q8Half r;
    r.q0 = q8[0];
    r.q1 = q8[1];
    r.q4 = q8[4];
    r.q5 = q8[5];
    r.d = __low2float(bq8_1->ds);
    return r;
}

template<int NC, bool EXACT_N>
__device__ __forceinline__ void st_gu_pair24(const uint8_t* __restrict__ sw, const block_q8_1* __restrict__ xs, int n, int lane,
                                             float* __restrict__ dst, int stride, int row) {
    const int kbx_l = lane >> 1, iqs = (lane & 1) << 1;
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s0[c] = s1[c] = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int kbx = p * 16 + kbx_l;
        if (kbx < 24) {
            const Split<39>::W w0 = mxfp4_load_smem(sw, kbx, iqs);
            const Split<39>::W w1 = mxfp4_load_smem(sw + 408, kbx, iqs);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (EXACT_N || c < n) {
                    const Mxfp4Q8Half xh = st_load_q8_half(xs + c * 24 + kbx, iqs);
                    s0[c] += mxfp4_apply_q8_half(w0, xh);
                    s1[c] += mxfp4_apply_q8_half(w1, xh);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            const float v0 = warp_sum(s0[c]);
            const float v1 = warp_sum(s1[c]);
            if (lane == 0) dst[(size_t) c * stride + row + 0] = v0;
            if (lane == 1) dst[(size_t) c * stride + row + 1] = v1;
        }
    }
}

// Unrolled KC=256 (128 MXFP4 blocks x 2 calls/block) down-row dot from shared memory, bitwise identical to
// row_dot_multi<39, NC, EXACT_N, false, 0> at nb = 128.
template<int NC, bool EXACT_N>
__device__ __forceinline__ void st_down_dot128(const uint8_t* __restrict__ sw, const block_q8_1* __restrict__ xs,
                                               int n, int lane, float (&s)[NC]) {
    const int kbx_l = lane >> 1, iqs = (lane & 1) << 1;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int kbx = p * 16 + kbx_l;
        const Split<39>::W w = mxfp4_load_smem(sw, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = st_load_q8_half(xs + c * 128 + kbx, iqs);
                s[c] += mxfp4_apply_q8_half(w, xh);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) s[c] = warp_sum(s[c]);
    }
}

// The up rows alone as native_gu_mxfp4_pair24_kernel (Lg: a gateless expert's two halves), 32 rows per CTA (4 per
// warp = 1 q8_1 block). When FUSED_RELU2 is true, stages the 32 float outputs per entry into shared memory and
// writes relu(cap * tanh(u / cap))^2 directly to hq via q8_1_store (0-ULP identical to relu2_q8_1_entries_kernel).
template<bool FUSED_RELU2 = false>
__global__ void __launch_bounds__(256, 4) native_gu_staged_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up,
    block_q8_1* __restrict__ hq = nullptr) {
    constexpr int entries = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    pdl_wait();
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    const int R0_blk = 32 * (int) blockIdx.x;
    const int R0 = R0_blk + 4 * warp;   // the warp's first row of the 2 * n_ff
    const bool is_up = R0 >= L.n_ff;
    [[maybe_unused]] const int r0 = is_up ? R0 - (int) L.n_ff : R0;
    [[maybe_unused]] float* dst = is_up ? up : gate;
    __shared__ alignas(16) uint8_t sx[entries * 24 * 36];
    __shared__ alignas(16) float s_h[FUSED_RELU2 ? entries : 1][FUSED_RELU2 ? 32 : 1];

    auto compute_chunk = [&](const uint8_t* sw_cur, int e, int n) {
        const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(sx);
        if constexpr (FUSED_RELU2) {
#pragma unroll
            for (int pi = 0; pi < 2; ++pi) {
                const uint8_t* w = sw_cur + warp * 1632 + pi * 816;
                const int row_s = 4 * warp + 2 * pi;
                if (n == 1) st_gu_pair24<1, true>(w, xs, 1, lane, &s_h[0][0], 32, row_s);
                else if (n == 2) st_gu_pair24<2, true>(w, xs, 2, lane, &s_h[0][0], 32, row_s);
                else st_gu_pair24<entries, false>(w, xs, n, lane, &s_h[0][0], 32, row_s);
            }
            __syncthreads();
            if (warp < n) {
                const float u = s_h[warp][lane];
                const float r = fmaxf(L.relu2_cap * tanhf(u / L.relu2_cap), 0.0f);
                const long long i = (long long) (e + warp) * (2 * L.n_ff) + (long long) blockIdx.x * 32 + lane;
                q8_1_store(__fmul_rn(r, r), hq, i);
            }
        } else {
#pragma unroll
            for (int pi = 0; pi < 2; ++pi) {
                const uint8_t* w = sw_cur + warp * 1632 + pi * 816;
                float* d = dst + (size_t) e * L.n_ff + r0 + 2 * pi;
                if (n == 1) st_gu_pair24<1, true>(w, xs, 1, lane, d, (int) L.n_ff, 0);
                else if (n == 2) st_gu_pair24<2, true>(w, xs, 2, lane, d, (int) L.n_ff, 0);
                else st_gu_pair24<entries, false>(w, xs, n, lane, d, (int) L.n_ff, 0);
            }
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ alignas(128) uint8_t sw[kStGuStageBytes];
    __shared__ alignas(8) uint64_t bar;
    int g = st_next_group((int) blockIdx.y, ng, grp_start);
    if (g >= ng) return;

    const bool is_up0 = R0_blk >= L.n_ff;
    const int r0_0 = is_up0 ? R0_blk - (int) L.n_ff : R0_blk;
    const size_t w_off0 = (is_up0 ? L.up_off : 0) + (size_t) r0_0 * L.gu_row;
    const bool is_up1 = (R0_blk + 16) >= L.n_ff;
    const int r0_1 = is_up1 ? (R0_blk + 16) - (int) L.n_ff : (R0_blk + 16);
    const size_t w_off1 = (is_up1 ? L.up_off : 0) + (size_t) r0_1 * L.gu_row;
    const bool contiguous_halves = (w_off1 == w_off0 + kStGuHalfBytes);

    const bool evict_first = ng > kStEvictGroups;
    if (threadIdx.x == 0) mxfp4_mb_init(&bar);
    for (unsigned phase = 0; g < ng; phase ^= 1u) {
        if (threadIdx.x == 0) {
            const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            const uint64_t pol = evict_first ? mxfp4_evict_first_policy() : 0ull;
            mxfp4_mb_arrive_expect_tx(&bar, kStGuStageBytes);
            if (contiguous_halves) {
                mxfp4_bulk_g2s(sw, blob + w_off0, kStGuStageBytes, &bar, evict_first, pol);
            } else {
                mxfp4_bulk_g2s(sw, blob + w_off0, kStGuHalfBytes, &bar, evict_first, pol);
                mxfp4_bulk_g2s(sw + kStGuHalfBytes, blob + w_off1, kStGuHalfBytes, &bar, evict_first, pol);
            }
        }
        const int next = st_next_group(g + (int) gridDim.y, ng, grp_start);
        if (next >= ng) pdl_launch_dependents();
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += entries) {
            const int n = min(entries, e1 - e);
            if (e != e0) __syncthreads();
            for (int u = threadIdx.x; u < n * 54; u += 256) {
                const int c = u / 54, k = u % 54;
                mxfp4_cp_async_ca_16(sx + c * 864 + k * 16,
                                     reinterpret_cast<const uint8_t*>(xq + (size_t) ent_tok[e + c] * 24) + k * 16);
            }
            mxfp4_cp_async_commit();
            if (e == e0 && threadIdx.x == 0) mxfp4_mb_wait(&bar, phase);
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            compute_chunk(sw, e, n);
        }
        if (next < ng) {
            mxfp4_fence_proxy_async();
            __syncthreads();
        }
        g = next;
    }
#else
    __shared__ alignas(16) uint8_t sw[kStGuStageBytes];
    // A half block covers 16 contiguous rows, even when the up rows start in the middle of a block.
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) (r0 & ~15) * L.gu_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        __syncthreads();
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;   // only the entry loop commits and waits for the weight copies
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        for (int u = threadIdx.x & 127; u < 4 * 102; u += 128)
            mxfp4_cp_async_cg_16(sw + (warp / 4) * kStGuHalfBytes + u * 16, src + u * 16);
        for (int e = e0; e < e1; e += entries) {
            const int n = min(entries, e1 - e);
            if (e != e0) __syncthreads();
            for (int u = threadIdx.x; u < n * 54; u += 256) {
                const int c = u / 54, k = u % 54;
                mxfp4_cp_async_ca_16(sx + c * 864 + k * 16,
                                     reinterpret_cast<const uint8_t*>(xq + (size_t) ent_tok[e + c] * 24) + k * 16);
            }
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            compute_chunk(sw, e, n);
        }
    }
#endif
}

// The down rows alone (n_ff 4096) as native_down_multi_kernel's generic path, eight rows per CTA.
template<bool DEP>
__global__ void __launch_bounds__(256, 3) native_down_staged_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups,
                                                                 const int32_t* __restrict__ ent_dst,
                                                                 const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                 float* __restrict__ out) {
    constexpr int entries = 3;
    constexpr int hb = kStNff / 32;
    constexpr int kEntBytes = hb * 36;
    __shared__ alignas(16) uint8_t shq[entries * kEntBytes];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * kStDnRows + warp;
    const size_t w_off = L.down_off + (size_t) blockIdx.x * kStDnStageBytes;

    auto compute_chunk = [&](const uint8_t* wr, int e, int n) {
        const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(shq);
        if (n == 1) {
            float s1[1];
            st_down_dot128<1, true>(wr, xs, 1, lane, s1);
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
        } else if (n == 2) {
            float s2[2];
            st_down_dot128<2, true>(wr, xs, 2, lane, s2);
            if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = lane == 0 ? s2[0] : s2[1];
        } else {
            float s3[3];
            st_down_dot128<3, true>(wr, xs, 3, lane, s3);
            if (lane < 3)
                out[(size_t) ent_dst[e + lane] * L.n_embd + r] = lane == 0 ? s3[0] : (lane == 1 ? s3[1] : s3[2]);
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ alignas(128) uint8_t buf[kStDnStageBytes];
    __shared__ alignas(8) uint64_t bar;
    if constexpr (!DEP) pdl_wait();
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    int g = st_next_group((int) blockIdx.y, ng, grp_start);
    if (g >= ng) return;

    const bool evict_first = ng > kStEvictGroups;
    auto issue_tma = [&](int g) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        const uint64_t pol = evict_first ? mxfp4_evict_first_policy() : 0ull;
        mxfp4_mb_arrive_expect_tx(&bar, kStDnStageBytes);
        mxfp4_bulk_g2s(buf, src, kStDnStageBytes, &bar, evict_first, pol);
    };

    // The plan is ready before gate/up starts, so only hq depends on the preceding kernel.
    if (threadIdx.x == 0) {
        mxfp4_mb_init(&bar);
        issue_tma(g);
    }
    if constexpr (DEP) pdl_wait();

    const uint8_t* wr = buf + warp * kStDnBytes;
    for (unsigned phase = 0; g < ng; phase ^= 1u) {
        const int next = st_next_group(g + (int) gridDim.y, ng, grp_start);
        if constexpr (DEP) {
            if (next >= ng) pdl_launch_dependents();
        }
        if (threadIdx.x == 0) mxfp4_mb_wait(&bar, phase);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += entries) {
            const int n = min(entries, e1 - e);
            if (e != e0) __syncthreads();
            const uint8_t* hs = reinterpret_cast<const uint8_t*>(hq) + (size_t) e * kEntBytes;
            for (int u = threadIdx.x; u < n * (kEntBytes / 16); u += 256)
                mxfp4_cp_async_ca_16(shq + u * 16, hs + u * 16);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            compute_chunk(wr, e, n);
        }
        if (next < ng) {
            mxfp4_fence_proxy_async();
            __syncthreads();
            if (threadIdx.x == 0) issue_tma(next);
        }
        g = next;
    }
#else
    __shared__ alignas(16) uint8_t buf[kStDnStageBytes];
    const uint8_t* wr = buf + warp * kStDnBytes;
    int ng;
    int e0_first = 0, e1_first = 0;
    if constexpr (DEP) {
        ng = *n_groups;
        if ((int) blockIdx.y >= ng) return;
        e0_first = grp_start[blockIdx.y];
        e1_first = grp_start[blockIdx.y + 1];
        if (e0_first < e1_first) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[blockIdx.y]) + w_off;
            for (int u = threadIdx.x; u < kStDnStageBytes / 16; u += 256) mxfp4_cp_async_cg_16(buf + u * 16, src + u * 16);
            mxfp4_cp_async_commit();
        }
        pdl_wait();
        pdl_launch_dependents();
    } else {
        pdl_wait();
        ng = *n_groups;
    }
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        if (!DEP || g != (int) blockIdx.y) __syncthreads();
        const int e0 = DEP && g == (int) blockIdx.y ? e0_first : grp_start[g];
        const int e1 = DEP && g == (int) blockIdx.y ? e1_first : grp_start[g + 1];
        if (e0 >= e1) continue;   // only the entry loop commits and waits for the weight copies
        if (!DEP || g != (int) blockIdx.y) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
            for (int u = threadIdx.x; u < kStDnStageBytes / 16; u += 256) mxfp4_cp_async_cg_16(buf + u * 16, src + u * 16);
        }
        for (int e = e0; e < e1; e += entries) {
            const int n = min(entries, e1 - e);
            if (e != e0) __syncthreads();   // every warp is done with the entries in shared memory
            const uint8_t* hs = reinterpret_cast<const uint8_t*>(hq) + (size_t) e * kEntBytes;
            for (int u = threadIdx.x; u < n * (kEntBytes / 16); u += 256) mxfp4_cp_async_ca_16(shq + u * 16, hs + u * 16);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            compute_chunk(wr, e, n);
        }
    }
#endif
}

inline bool mxfp4_gu_staged_usable(const NativeExpertLayout& L) {
    return mxfp4_gu_pair24_usable(L) && L.n_ff % 16 == 0;
}

inline bool mxfp4_gu_staged_relu2_usable(const NativeExpertLayout& L) {
    return mxfp4_gu_staged_usable(L) && L.n_ff % 32 == 0 && L.relu2_cap > 0.0f;
}

inline bool mxfp4_down_staged_usable(const NativeExpertLayout& L) {
    return L.d_type == 39 && L.n_ff == kStNff && L.d_row == kStDnBytes && L.n_embd % kStDnRows == 0 &&
           L.down_off % 16 == 0 && L.bytes % 16 == 0;
}

}  // namespace
}  // namespace basalt::kernels
