// src/models/mistral5/kernels/sdsa_topk.cuh - fast 3-pass (11+11+10 bit) radix top-k stages with register caching for
// n <= 8192 and 4-elements/thread coalesced compaction (bit-exact with full 32-bit order_key radix select, lower-index
// tie break, ascending index output).
#pragma once

#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kTopThreads = 1024;
constexpr int kTopHistBins = 2048;       // 11 bits (passes 0 & 1); 1024 bins (10 bits) for pass 2
constexpr uint32_t kTopFastCap = 32u;    // one compacted key per lane, reusing the histogram
constexpr int kTopChunkKeys = 8192;      // 8192 floats = 8 floats/thread (single global read, register-cached)
constexpr int kTopChunkMinKeys = kTopChunkKeys + 1;  // split whenever max_keys > 8192 so Stage-1 stays register-cached
constexpr int kTopMaxChunks = 128;
constexpr int kTopCandRegMax = 16384;    // 16 uint64_t candidates/thread = 16384 per block, register-cached
static_assert(kTopFastCap <= 32u && kTopFastCap <= kTopHistBins);

__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct TopRadixShared {
    uint32_t hist[kTopHistBins];
    uint32_t wsum[32];
    uint32_t wt[32];
    uint32_t thr_bin;
    uint32_t need;
    uint32_t eq_total;
    uint32_t buf_cnt;
};

__device__ __forceinline__ void hist_add_warp(uint32_t* hist, bool valid, uint32_t bin, int lane) {
    const uint32_t k = valid ? bin : 0xffffffffu;
    const uint32_t m = __match_any_sync(0xffffffffu, k);
    if (valid && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], (uint32_t) __popc(m));
}

// Parallel reverse suffix scan over 2048 bins (2 bins/thread across 1024 threads).
__device__ __forceinline__ void find_thr_bin_2048(TopRadixShared& sm, uint32_t want) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int b0 = tid * 2, b1 = b0 + 1;
    const uint32_t c0 = sm.hist[b0], c1 = sm.hist[b1];
    uint32_t pair_above = c0 + c1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, pair_above, o);
        if (lane + o < 32) pair_above += y;
    }
    if (lane == 0) sm.wsum[warp] = pair_above;
    __syncthreads();
    uint32_t wv = sm.wsum[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
        if (lane + o < 32) wv += y;
    }
    const uint32_t hi_val = __shfl_sync(0xffffffffu, wv, warp < 31 ? warp + 1 : 31);
    const uint32_t hi_warps = warp < 31 ? hi_val : 0u;
    const uint32_t above_b0 = pair_above + hi_warps;
    const uint32_t above_b1 = above_b0 - c0;
    const uint32_t strict_b1 = above_b1 - c1;
    if (above_b1 >= want && strict_b1 < want) {
        sm.thr_bin = (uint32_t) b1;
        sm.need = want - strict_b1;
        sm.eq_total = c1;
    } else if (above_b0 >= want && above_b1 < want) {
        sm.thr_bin = (uint32_t) b0;
        sm.need = want - above_b1;
        sm.eq_total = c0;
    }
    if (tid == 0) sm.buf_cnt = 0u;
    __syncthreads();
}

// Parallel reverse suffix scan over 1024 bins (1 bin/thread across 1024 threads).
__device__ __forceinline__ void find_thr_bin_1024(TopRadixShared& sm, uint32_t want) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const uint32_t c0 = sm.hist[tid];
    uint32_t above = c0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += y;
    }
    if (lane == 0) sm.wsum[warp] = above;
    __syncthreads();
    uint32_t wv = sm.wsum[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
        if (lane + o < 32) wv += y;
    }
    const uint32_t hi_val = __shfl_sync(0xffffffffu, wv, warp < 31 ? warp + 1 : 31);
    const uint32_t hi_warps = warp < 31 ? hi_val : 0u;
    const uint32_t at_or_above = above + hi_warps;
    const uint32_t strict_above = at_or_above - c0;
    if (at_or_above >= want && strict_above < want) {
        sm.thr_bin = (uint32_t) tid;
        sm.need = want - strict_above;
        sm.eq_total = c0;
    }
    __syncthreads();
}

// Single-warp descending bitonic select over <= 32 valid uint32_t keys (0..0xFFFFFFFF all supported).
__device__ __forceinline__ void warp_bitonic_select(uint32_t k, uint32_t v, uint32_t want, int lane,
                                                    uint32_t& out_thr, uint32_t& out_need) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc_blk = (lane & size) != 0;
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint32_t pk = __shfl_xor_sync(0xffffffffu, k, stride);
            const uint32_t pv = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool want_max = ((lane & stride) == 0) != asc_blk;
            const bool my_gt = (v != pv) ? (v > pv) : (k > pk);
            if (want_max ? !my_gt : my_gt) {
                k = pk;
                v = pv;
            }
        }
    }
    const uint32_t thr = __shfl_sync(0xffffffffu, k, (int) (want - 1u));
    const uint32_t gt_cnt = (uint32_t) __popc(__ballot_sync(0xffffffffu, v != 0u && k > thr));
    out_thr = thr;
    out_need = want - gt_cnt;
}

__device__ __forceinline__ void compact_4x_warp(uint32_t* buf, uint32_t* cnt, const uint32_t (&ks)[4], uint8_t vmask,
                                                uint32_t mask, uint32_t pre, int lane) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool match = (((vmask >> q) & 1u) != 0u) && ((ks[q] & mask) == pre);
        const uint32_t bm = __ballot_sync(0xffffffffu, match);
        if (bm) {
            const int leader = __ffs(bm) - 1;
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(cnt, (uint32_t) __popc(bm));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (match) buf[base + (uint32_t) __popc(bm & ((1u << lane) - 1u))] = ks[q];
        }
    }
}

// Warp zero selects from the compacted threshold bin. Larger bins stay on the block-wide radix path.
__device__ __forceinline__ void refine_small_warp0(TopRadixShared& sm, uint32_t m, uint32_t want) {
    const int lane = (int) threadIdx.x;
    const uint32_t valid = (uint32_t) lane < m;
    const uint32_t key = valid ? sm.hist[lane] : 0u;
    uint32_t thr, need;
    warp_bitonic_select(key, valid, want, lane, thr, need);
    if (lane == 0) {
        sm.thr_bin = thr;
        sm.need = need;
    }
}

__device__ __forceinline__ uint32_t block_excl_scan_u32(uint32_t* scratch, uint32_t val, uint32_t& total) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    uint32_t inc = val;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31) scratch[warp] = inc;
    __syncthreads();
    uint32_t wv = scratch[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, wv, o);
        if (lane >= o) wv += y;
    }
    total = __shfl_sync(0xffffffffu, wv, 31);
    const uint32_t prev = __shfl_sync(0xffffffffu, wv, warp > 0 ? warp - 1 : 0);
    const uint32_t before = warp > 0 ? prev : 0u;
    return before + (inc - val);
}

// Compact 4 contiguous elements [base_idx .. base_idx + 3] per thread in ascending order using 1 packed scan.
// Callers alternate scratch between sm.wsum and sm.wt across groups, eliminating trailing barriers.
template <class Out>
__device__ __forceinline__ void emit_4x_ordered(uint32_t* scratch, const uint32_t (&ks)[4], uint8_t vmask,
                                                int64_t base_idx, uint32_t thr, uint32_t mask, uint32_t want_ties,
                                                int& ties_taken, int& out_base, Out out) {
    uint8_t above_m = 0, tie_m = 0;
    uint32_t n_gt = 0u, n_tie = 0u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((vmask >> q) & 1u) {
            const uint32_t km = ks[q] & mask;
            if (km > thr) {
                above_m |= (uint8_t) (1u << q);
                ++n_gt;
            } else if (km == thr) {
                tie_m |= (uint8_t) (1u << q);
                ++n_tie;
            }
        }
    }
    uint32_t total_packed = 0u;
    const uint32_t excl = block_excl_scan_u32(scratch, (n_tie << 16) | n_gt, total_packed);
    const int gt_off = (int) (excl & 0xFFFFu), tie_off = (int) (excl >> 16);
    const int all_gt = (int) (total_packed & 0xFFFFu), all_t = (int) (total_packed >> 16);
    const int rem_ties = max(0, (int) want_ties - ties_taken);
    int r_cur = out_base + gt_off + min(tie_off, rem_ties);
    int t_cur = ties_taken + tie_off;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((above_m >> q) & 1u) {
            out(r_cur++, base_idx + q, ks[q]);
        } else if ((tie_m >> q) & 1u) {
            if (t_cur < (int) want_ties) out(r_cur++, base_idx + q, ks[q]);
            ++t_cur;
        }
    }
    ties_taken += all_t;
    out_base += all_gt + min(all_t, rem_ties);
}

// Single-read register-cached 11+11+10 bit top-k for n <= 8192 (8 floats/thread).
template <bool Cull = false, class Out>
__device__ void top_select_f32_reg8k_stage(TopRadixShared& sm, const float* __restrict__ s, int n, uint32_t take,
                                           Out out, uint32_t first = 0, unsigned long long* bound = nullptr,
                                           int* count = nullptr, bool filter = false) {
    if (take == 0u) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    uint32_t rk0[4] = {0u, 0u, 0u, 0u}, rk1[4] = {0u, 0u, 0u, 0u};
    uint8_t vm0 = 0u, vm1 = 0u;
    const bool aligned16 = (((uintptr_t) s) & 15u) == 0u;
    const int base0 = tid << 2;
    const int base1 = (tid + kTopThreads) << 2;
    if (aligned16) {
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
        const int n4 = n >> 2;
        if (tid < n4) {
            const float4 fv = s4[tid];
            rk0[0] = order_key(fv.x); rk0[1] = order_key(fv.y); rk0[2] = order_key(fv.z); rk0[3] = order_key(fv.w);
            vm0 = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (base0 + q < n) { rk0[q] = order_key(s[base0 + q]); vm0 |= (uint8_t) (1u << q); }
        }
        if (tid + kTopThreads < n4) {
            const float4 fv = s4[tid + kTopThreads];
            rk1[0] = order_key(fv.x); rk1[1] = order_key(fv.y); rk1[2] = order_key(fv.z); rk1[3] = order_key(fv.w);
            vm1 = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (base1 + q < n) { rk1[q] = order_key(s[base1 + q]); vm1 |= (uint8_t) (1u << q); }
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (base0 + q < n) { rk0[q] = order_key(s[base0 + q]); vm0 |= (uint8_t) (1u << q); }
            if (base1 + q < n) { rk1[q] = order_key(s[base1 + q]); vm1 |= (uint8_t) (1u << q); }
        }
    }

    if constexpr (Cull) {
        if (filter || n <= take) {
            __shared__ unsigned long long cutoff;
            if (tid == 0) cutoff = filter ? atomicAdd(bound, 0ull) : 0ull;
            __syncthreads();
            uint8_t m0 = 0, m1 = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if ((vm0 & (1u << q)) && (((uint64_t) rk0[q] << 32) | ~(first + base0 + q)) > cutoff) m0 |= 1u << q;
                if ((vm1 & (1u << q)) && (((uint64_t) rk1[q] << 32) | ~(first + base1 + q)) > cutoff) m1 |= 1u << q;
            }
            uint32_t total;
            const uint32_t off = block_excl_scan_u32(sm.wsum, __popc(m0) | (__popc(m1) << 16), total);
            const uint32_t survivors = (total & 0xffffu) + (total >> 16);
            if (survivors <= take) {
                if (tid == 0) *count = survivors;
                int a = off & 0xffffu, b = (total & 0xffffu) + (off >> 16);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (m0 & (1u << q)) out(a++, base0 + q, rk0[q]);
                    if (m1 & (1u << q)) out(b++, base1 + q, rk1[q]);
                }
                return;
            }
            vm0 = m0;
            vm1 = m1;
        }
    }
    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool ok0 = ((vm0 >> q) & 1u) != 0u;
        hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] >> 21) : 0u, lane);
    }
    if (n > 4096) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok1 = ((vm1 >> q) & 1u) != 0u;
            hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] >> 21) : 0u, lane);
        }
    }
    __syncthreads();
    find_thr_bin_2048(sm, take);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        if (sm.eq_total <= kTopFastCap) {
            const uint32_t eq = sm.eq_total;
            compact_4x_warp(sm.hist, &sm.buf_cnt, rk0, vm0, mask, pre, lane);
            if (n > 4096) compact_4x_warp(sm.hist, &sm.buf_cnt, rk1, vm1, mask, pre, lane);
            __syncthreads();
            if (tid < 32) refine_small_warp0(sm, eq, want);
            __syncthreads();
            pre = sm.thr_bin;
            mask = 0xFFFFFFFFu;
            want = sm.need;
        } else {
            sm.hist[tid] = 0u;
            sm.hist[tid + kTopThreads] = 0u;
            __syncthreads();
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
                hist_add_warp(sm.hist, ok0, ok0 ? ((rk0[q] >> 10) & 0x7FFu) : 0u, lane);
            }
            if (n > 4096) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
                    hist_add_warp(sm.hist, ok1, ok1 ? ((rk1[q] >> 10) & 0x7FFu) : 0u, lane);
                }
            }
            __syncthreads();
            find_thr_bin_2048(sm, want);
            pre |= sm.thr_bin << 10;
            mask |= 0x001FFC00u;
            want = sm.need;
            if (want < sm.eq_total) {
                if (sm.eq_total <= kTopFastCap) {
                    const uint32_t eq = sm.eq_total;
                    compact_4x_warp(sm.hist, &sm.buf_cnt, rk0, vm0, mask, pre, lane);
                    if (n > 4096) compact_4x_warp(sm.hist, &sm.buf_cnt, rk1, vm1, mask, pre, lane);
                    __syncthreads();
                    if (tid < 32) refine_small_warp0(sm, eq, want);
                    __syncthreads();
                    pre = sm.thr_bin;
                    mask = 0xFFFFFFFFu;
                    want = sm.need;
                } else {
                    sm.hist[tid] = 0u;
                    __syncthreads();
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
                        hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] & 0x3FFu) : 0u, lane);
                    }
                    if (n > 4096) {
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
                            hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] & 0x3FFu) : 0u, lane);
                        }
                    }
                    __syncthreads();
                    find_thr_bin_1024(sm, want);
                    pre |= sm.thr_bin;
                    mask = 0xFFFFFFFFu;
                    want = sm.need;
                }
            }
        }
    }

    int ties_taken = 0, out_base = 0;
    unsigned long long low = ~0ull;
    auto emit = [&](int slot, int64_t i, uint32_t key) {
        out(slot, i, key);
        if constexpr (Cull) low = min(low, ((unsigned long long) key << 32) | ~(first + (uint32_t) i));
    };
    emit_4x_ordered(sm.wsum, rk0, vm0, base0, pre, mask, want, ties_taken, out_base, emit);
    if (n > 4096) emit_4x_ordered(sm.wt, rk1, vm1, base1, pre, mask, want, ties_taken, out_base, emit);
    if constexpr (Cull) {
        // A full list provides take distinct witnesses for the cutoff.
        __shared__ unsigned long long kth;
        if (tid == 0) { *count = take; kth = ~0ull; }
        __syncthreads();
        const uint32_t key = __reduce_min_sync(0xffffffffu, (uint32_t) (low >> 32));
        const uint32_t tie = __reduce_min_sync(0xffffffffu, (uint32_t) (low >> 32) == key ? (uint32_t) low : ~0u);
        if (lane == 0) atomicMin(&kth, ((unsigned long long) key << 32) | tie);
        __syncthreads();
        if (tid == 0) atomicMax(bound, kth);
    }
}

// General 3-pass (11+11+10 bit) coalesced float4 top-k over arbitrary n scores s[0..n).
template <class Out>
__device__ void top_select_f32_stage(TopRadixShared& sm, const float* __restrict__ s, int64_t n, uint32_t take,
                                     Out out) {
    if (take == 0u) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const bool aligned16 = (((uintptr_t) s) & 15u) == 0u;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
    const int64_t n4 = n >> 2;

    auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
        for (int64_t c0 = 0; c0 < n; c0 += 4 * kTopThreads) {
            const int64_t i4 = (c0 >> 2) + tid;
            const int64_t bidx = i4 << 2;
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            uint8_t vm = 0u;
            if (aligned16 && i4 < n4) {
                const float4 fv = s4[i4];
                ks[0] = order_key(fv.x); ks[1] = order_key(fv.y); ks[2] = order_key(fv.z); ks[3] = order_key(fv.w);
                vm = 0xFu;
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    if (bidx + q < n) { ks[q] = order_key(s[bidx + q]); vm |= (uint8_t) (1u << q); }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & cur_mask) == cur_pre);
                hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
            }
        }
        __syncthreads();
    };

    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
    scan_hist(0u, 0u, 21, 0x7FFu);
    find_thr_bin_2048(sm, take);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 10, 0x7FFu);
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 0, 0x3FFu);
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xFFFFFFFFu;
        want = sm.need;
    }

    int ties_taken = 0, out_base = 0;
    for (int64_t c0 = 0, grp = 0; c0 < n; c0 += 4 * kTopThreads, ++grp) {
        const int64_t i4 = (c0 >> 2) + tid;
        const int64_t bidx = i4 << 2;
        uint32_t ks[4] = {0u, 0u, 0u, 0u};
        uint8_t vm = 0u;
        if (aligned16 && i4 < n4) {
            const float4 fv = s4[i4];
            ks[0] = order_key(fv.x); ks[1] = order_key(fv.y); ks[2] = order_key(fv.z); ks[3] = order_key(fv.w);
            vm = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (bidx + q < n) { ks[q] = order_key(s[bidx + q]); vm |= (uint8_t) (1u << q); }
        }
        emit_4x_ordered((grp & 1) ? sm.wt : sm.wsum, ks, vm, bidx, pre, mask, want, ties_taken, out_base, out);
    }
}

// Radix selection visits packed candidate lists in ascending position order.
template <bool Sparse = false, class Out>
__device__ void top_select_cand_stage(TopRadixShared& sm, const uint64_t* __restrict__ cr, int64_t total_valid,
                                      uint32_t take, Out out, const int* counts = nullptr, int lists = 1, int stride = 0) {
    if (take == 0u) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const ulonglong2* __restrict__ cr2 = reinterpret_cast<const ulonglong2*>(cr);
    const bool aligned16 = (((uintptr_t) cr) & 15u) == 0u;

    auto load4 = [&](int64_t bidx, int64_t end, uint32_t (&ks)[4], uint8_t& vm) {
        if (aligned16 && bidx + 4 <= end) {
            const ulonglong2 a = cr2[bidx / 2];
            const ulonglong2 b = cr2[bidx / 2 + 1];
            ks[0] = (uint32_t) (a.x >> 32);
            ks[1] = (uint32_t) (a.y >> 32);
            ks[2] = (uint32_t) (b.x >> 32);
            ks[3] = (uint32_t) (b.y >> 32);
            vm = 0xFu;
        } else {
            vm = 0u;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (bidx + q < end) {
                    ks[q] = (uint32_t) (cr[bidx + q] >> 32);
                    vm |= (uint8_t) (1u << q);
                } else {
                    ks[q] = 0u;
                }
            }
        }
    };

    auto visit = [&](auto fn) {
        for (int list = 0, grp = 0; list < lists; ++list) {
            const int64_t begin = Sparse ? (int64_t) list * stride : 0;
            const int64_t end = begin + (Sparse ? counts[list] : total_valid);
            for (int64_t base = begin; base < end; base += 4 * kTopThreads, ++grp) {
                const int64_t bidx = base + 4 * tid;
                uint32_t ks[4];
                uint8_t vm = 0;
                load4(bidx, end, ks, vm);
                fn(bidx, grp, ks, vm);
            }
        }
    };
    auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
        visit([&](int64_t, int, const uint32_t (&ks)[4], uint8_t vm) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & cur_mask) == cur_pre);
                hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
            }
        });
        __syncthreads();
    };

    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
    scan_hist(0u, 0u, 21, 0x7FFu);
    find_thr_bin_2048(sm, take);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 10, 0x7FFu);
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 0, 0x3FFu);
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xFFFFFFFFu;
        want = sm.need;
    }

    int ties_taken = 0, out_base = 0;
    visit([&](int64_t bidx, int grp, const uint32_t (&ks)[4], uint8_t vm) {
        emit_4x_ordered((grp & 1) ? sm.wt : sm.wsum, ks, vm, bidx, pre, mask, want, ties_taken, out_base, out);
    });
}

// Compact 4 contiguous register-cached candidates (order_key, orig_pos) per thread in ascending order (1 packed scan).
template <class Out>
__device__ __forceinline__ void emit_4x_ordered_cand(uint32_t* scratch, const uint32_t (&ks)[4], const uint32_t (&ps)[4],
                                                     uint8_t vmask, uint32_t thr, uint32_t mask, uint32_t want_ties,
                                                     int& ties_taken, int& out_base, Out out) {
    uint8_t above_m = 0, tie_m = 0;
    uint32_t n_gt = 0u, n_tie = 0u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((vmask >> q) & 1u) {
            const uint32_t km = ks[q] & mask;
            if (km > thr) {
                above_m |= (uint8_t) (1u << q);
                ++n_gt;
            } else if (km == thr) {
                tie_m |= (uint8_t) (1u << q);
                ++n_tie;
            }
        }
    }
    uint32_t total_packed = 0u;
    const uint32_t excl = block_excl_scan_u32(scratch, (n_tie << 16) | n_gt, total_packed);
    const int gt_off = (int) (excl & 0xFFFFu), tie_off = (int) (excl >> 16);
    const int all_gt = (int) (total_packed & 0xFFFFu), all_t = (int) (total_packed >> 16);
    const int rem_ties = max(0, (int) want_ties - ties_taken);
    int r_cur = out_base + gt_off + min(tie_off, rem_ties);
    int t_cur = ties_taken + tie_off;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((above_m >> q) & 1u) {
            out(r_cur++, ks[q], ps[q]);
        } else if ((tie_m >> q) & 1u) {
            if (t_cur < (int) want_ties) out(r_cur++, ks[q], ps[q]);
            ++t_cur;
        }
    }
    ties_taken += all_t;
    out_base += all_gt + min(all_t, rem_ties);
}

// Single-read register-cached 11+11+10 bit top-k over up to 16384 packed uint64_t candidates (16/thread).
template <class Out>
__device__ void top_select_cand_reg16k_stage(TopRadixShared& sm, const uint64_t* __restrict__ cr, int total_valid,
                                             uint32_t take, Out out) {
    if (take == 0u) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const ulonglong2* __restrict__ cr2 = reinterpret_cast<const ulonglong2*>(cr);
    const bool aligned16 = (((uintptr_t) cr) & 15u) == 0u;
    const int n4 = total_valid >> 2;

    uint32_t rk[4][4] = {};
    uint32_t rp[4][4] = {};
    uint32_t vmask = 0u;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w == 0 || w * 4096 < total_valid) {
            const int i4 = w * kTopThreads + tid;
            const int bidx = i4 << 2;
            if (aligned16 && i4 < n4) {
                const ulonglong2 a = cr2[2 * i4];
                const ulonglong2 b = cr2[2 * i4 + 1];
                rk[w][0] = (uint32_t) (a.x >> 32); rp[w][0] = (uint32_t) a.x;
                rk[w][1] = (uint32_t) (a.y >> 32); rp[w][1] = (uint32_t) a.y;
                rk[w][2] = (uint32_t) (b.x >> 32); rp[w][2] = (uint32_t) b.x;
                rk[w][3] = (uint32_t) (b.y >> 32); rp[w][3] = (uint32_t) b.y;
                vmask |= 0xFu << (w * 4);
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (bidx + q < total_valid) {
                        const uint64_t v = cr[bidx + q];
                        rk[w][q] = (uint32_t) (v >> 32);
                        rp[w][q] = (uint32_t) v;
                        vmask |= 1u << (w * 4 + q);
                    }
                }
            }
        }
    }

    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w == 0 || w * 4096 < total_valid) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool ok = ((vmask >> (w * 4 + q)) & 1u) != 0u;
                hist_add_warp(sm.hist, ok, ok ? (rk[w][q] >> 21) : 0u, lane);
            }
        }
    }
    __syncthreads();
    find_thr_bin_2048(sm, take);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        if (sm.eq_total <= kTopFastCap) {
            const uint32_t eq = sm.eq_total;
#pragma unroll
            for (int w = 0; w < 4; ++w)
                if (w == 0 || w * 4096 < total_valid)
                    compact_4x_warp(sm.hist, &sm.buf_cnt, rk[w], (uint8_t) ((vmask >> (w * 4)) & 0xFu), mask, pre, lane);
            __syncthreads();
            if (tid < 32) refine_small_warp0(sm, eq, want);
            __syncthreads();
            pre = sm.thr_bin;
            mask = 0xFFFFFFFFu;
            want = sm.need;
        } else {
            sm.hist[tid] = 0u;
            sm.hist[tid + kTopThreads] = 0u;
            __syncthreads();
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w == 0 || w * 4096 < total_valid) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const bool ok = (((vmask >> (w * 4 + q)) & 1u) != 0u) && ((rk[w][q] & mask) == pre);
                        hist_add_warp(sm.hist, ok, ok ? ((rk[w][q] >> 10) & 0x7FFu) : 0u, lane);
                    }
                }
            }
            __syncthreads();
            find_thr_bin_2048(sm, want);
            pre |= sm.thr_bin << 10;
            mask |= 0x001FFC00u;
            want = sm.need;
            if (want < sm.eq_total) {
                if (sm.eq_total <= kTopFastCap) {
                    const uint32_t eq = sm.eq_total;
#pragma unroll
                    for (int w = 0; w < 4; ++w)
                        if (w == 0 || w * 4096 < total_valid)
                            compact_4x_warp(sm.hist, &sm.buf_cnt, rk[w], (uint8_t) ((vmask >> (w * 4)) & 0xFu), mask, pre, lane);
                    __syncthreads();
                    if (tid < 32) refine_small_warp0(sm, eq, want);
                    __syncthreads();
                    pre = sm.thr_bin;
                    mask = 0xFFFFFFFFu;
                    want = sm.need;
                } else {
                    sm.hist[tid] = 0u;
                    __syncthreads();
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        if (w == 0 || w * 4096 < total_valid) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const bool ok = (((vmask >> (w * 4 + q)) & 1u) != 0u) && ((rk[w][q] & mask) == pre);
                                hist_add_warp(sm.hist, ok, ok ? (rk[w][q] & 0x3FFu) : 0u, lane);
                            }
                        }
                    }
                    __syncthreads();
                    find_thr_bin_1024(sm, want);
                    pre |= sm.thr_bin;
                    mask = 0xFFFFFFFFu;
                    want = sm.need;
                }
            }
        }
    }

    int ties_taken = 0, out_base = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w == 0 || w * 4096 < total_valid) {
            const uint8_t vw = (uint8_t) ((vmask >> (w * 4)) & 0xFu);
            emit_4x_ordered_cand((w & 1) ? sm.wt : sm.wsum, rk[w], rp[w], vw, pre, mask, want, ties_taken, out_base, out);
        }
    }
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_reg8k_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k,
                                                                     int32_t* __restrict__ sel) {
    ::basalt::kernels::pdl_wait();
    const int r = blockIdx.x;
    const int n = (int) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    top_select_f32_reg8k_stage(sm, s, n, (uint32_t) top_k,
                               [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_kernel(const float* __restrict__ scores, int64_t ld,
                                                               const int32_t* __restrict__ pos, int top_k,
                                                               int32_t* __restrict__ sel) {
    ::basalt::kernels::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    top_select_f32_stage(sm, s, n, (uint32_t) top_k,
                         [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

template <bool REG8K>
__device__ void idx_topk_chunk_stage(const float* __restrict__ s, int r, int c, int64_t n, int top_k, int chunk,
                                     int chunks, uint64_t* __restrict__ cand, int* __restrict__ count) {
    const int64_t c0 = (int64_t) c * chunk;
    if (n <= top_k || c0 >= n) return;
    const int64_t m = min((int64_t) chunk, n - c0);
    const uint32_t take = (uint32_t) min((int64_t) top_k, m);
    if (threadIdx.x == 0) count[(size_t) r * chunks + c] = (int) take;
    uint64_t* o = cand + ((size_t) r * chunks + c) * top_k;
    const uint32_t c0_u = (uint32_t) c0;
    if (m <= (int64_t) take) {
        for (int64_t i = threadIdx.x; i < m; i += kTopThreads)
            o[i] = ((uint64_t) order_key(s[i]) << 32) | (c0_u + (uint32_t) i);
        return;
    }
    __shared__ TopRadixShared sm;
    auto emit = [&](int rank, int64_t i, uint32_t k) { o[rank] = ((uint64_t) k << 32) | (c0_u + (uint32_t) i); };
    if constexpr (REG8K) top_select_f32_reg8k_stage(sm, s, (int) m, take, emit);
    else top_select_f32_stage(sm, s, m, take, emit);
}

template <bool REG8K>
__global__ void __launch_bounds__(kTopThreads) idx_topk_chunk_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, uint64_t* __restrict__ cand,
                                                                     int* __restrict__ count) {
    ::basalt::kernels::pdl_wait();
    const int c = (int) blockIdx.x, r = (int) blockIdx.y;
    const int64_t c0 = (int64_t) c * chunk;
    idx_topk_chunk_stage<REG8K>(scores + (size_t) r * ld + c0, r, c, (int64_t) pos[r] + 1, top_k, chunk, chunks, cand,
                                count);
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_chunk_slice_kernel(const float* __restrict__ scores, int64_t ld,
                                                                           const int32_t* __restrict__ pos, int top_k,
                                                                           int ch0, int chunk, int chunks,
                                                                           uint64_t* __restrict__ cand,
                                                                           int* __restrict__ count, unsigned long long* bounds) {
    ::basalt::kernels::pdl_wait();
    const int local_ch = (int) blockIdx.x;
    const int ch = ch0 + local_ch;
    const int row = (int) blockIdx.y;
    const int64_t score_base = (int64_t) local_ch * chunk;
    const float* src = scores + (size_t) row * ld + score_base;
    const int64_t n = (int64_t) pos[row] + 1, first = (int64_t) ch * chunk;
    if (!bounds) {
        idx_topk_chunk_stage<true>(src, row, ch, n, top_k, chunk, chunks, cand, count);
        return;
    }
    if (n <= top_k || first >= n) return;
    const int size = min((int64_t) chunk, n - first);
    int* cnt = count + (size_t) row * chunks + ch;
    uint64_t* out = cand + ((size_t) row * chunks + ch) * top_k;
    __shared__ TopRadixShared sm;
    top_select_f32_reg8k_stage<true>(sm, src, size, min(size, top_k),
        [&](int slot, int64_t i, uint32_t key) { out[slot] = ((uint64_t) key << 32) | (first + i); },
        (uint32_t) first, bounds + row, cnt, ch0 != 0);
}

template <class Out>
__device__ int merge_sparse(TopRadixShared& sm, const uint64_t* cr, const int* counts, int lists, int top_k, Out out) {
    int total = 0;
    for (int i = 0; i < lists; ++i) total += counts[i];
    if (total <= top_k) {
        for (int i = 0, offset = 0; i < lists; ++i) {
            const int n = counts[i];
            for (int j = threadIdx.x; j < n; j += kTopThreads) out(offset + j, cr[(size_t) i * top_k + j]);
            offset += n;
        }
    } else {
        top_select_cand_stage<true>(sm, cr, total, top_k, [&](int rank, int64_t i, uint32_t) { out(rank, cr[i]); },
                                    counts, lists, top_k);
    }
    return min(total, top_k);
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, const uint64_t* __restrict__ cand,
                                                                     const int* __restrict__ count,
                                                                     int32_t* __restrict__ sel, bool sparse) {
    ::basalt::kernels::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const uint64_t* cr = cand + (size_t) r * chunks * top_k;
    const int* nr = count + (size_t) r * chunks;
    __shared__ TopRadixShared sm;
    if (sparse) {
        merge_sparse(sm, cr, nr, used, top_k, [&](int i, uint64_t c) { sel[(size_t) r * top_k + i] = (uint32_t) c; });
        return;
    }
    const int64_t total_valid = (int64_t) (used - 1) * top_k + (int64_t) nr[used - 1];
    if (total_valid <= (int64_t) top_k) {
        for (int64_t i = threadIdx.x; i < total_valid; i += kTopThreads)
            sel[(size_t) r * top_k + i] = (int32_t) (cr[i] & 0xffffffffu);
        return;
    }
    if (total_valid <= kTopCandRegMax) {
        top_select_cand_reg16k_stage(sm, cr, (int) total_valid, (uint32_t) top_k,
                                     [&](int rank, uint32_t, uint32_t p) { sel[(size_t) r * top_k + rank] = (int32_t) p; });
    } else {
        top_select_cand_stage(sm, cr, total_valid, (uint32_t) top_k,
                              [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
    }
}

constexpr int kTopMergeFan = 8;

__global__ void __launch_bounds__(kTopThreads) idx_topk_group_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                    int chunks, int groups,
                                                                    const uint64_t* __restrict__ cand,
                                                                    const int* __restrict__ count,
                                                                    uint64_t* __restrict__ gcand, int* __restrict__ gcount, bool sparse) {
    ::basalt::kernels::pdl_wait();
    const int g = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const int c0 = g * kTopMergeFan;
    if (c0 >= used) return;
    const int c1 = min(used, c0 + kTopMergeFan);
    const uint64_t* cr = cand + ((size_t) r * chunks + c0) * top_k;
    __shared__ TopRadixShared sm;
    if (sparse) {
        auto* out = gcand + ((size_t) r * groups + g) * top_k;
        const int take = merge_sparse(sm, cr, count + (size_t) r * chunks + c0, c1 - c0, top_k,
                                      [&](int i, uint64_t c) { out[i] = c; });
        if (threadIdx.x == 0) gcount[(size_t) r * groups + g] = take;
        return;
    }
    const int64_t total_valid = (int64_t) (c1 - c0 - 1) * top_k + count[(size_t) r * chunks + c1 - 1];
    const uint32_t take = (uint32_t) min((int64_t) top_k, total_valid);
    uint64_t* o = gcand + ((size_t) r * groups + g) * top_k;
    if (threadIdx.x == 0) gcount[(size_t) r * groups + g] = (int) take;
    if (total_valid <= (int64_t) take) {
        for (int64_t i = threadIdx.x; i < total_valid; i += kTopThreads) o[i] = cr[i];
        return;
    }
    if (total_valid <= kTopCandRegMax) {
        top_select_cand_reg16k_stage(sm, cr, (int) total_valid, take,
                                     [&](int rank, uint32_t k, uint32_t p) { o[rank] = ((uint64_t) k << 32) | p; });
    } else {
        top_select_cand_stage(sm, cr, total_valid, take, [&](int rank, int64_t i, uint32_t) { o[rank] = cr[i]; });
    }
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_groups_kernel(
    const int32_t* __restrict__ pos, int top_k, int chunk, int groups, const uint64_t* __restrict__ gcand,
    const int* __restrict__ gcount, int32_t* __restrict__ sel, bool sparse) {
    ::basalt::kernels::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const int used_groups = (used + kTopMergeFan - 1) / kTopMergeFan;
    const uint64_t* cr = gcand + (size_t) r * groups * top_k;
    __shared__ TopRadixShared sm;
    if (sparse) {
        merge_sparse(sm, cr, gcount + (size_t) r * groups, used_groups, top_k,
                     [&](int i, uint64_t c) { sel[(size_t) r * top_k + i] = (uint32_t) c; });
        return;
    }
    const int64_t total_valid = (int64_t) (used_groups - 1) * top_k + gcount[(size_t) r * groups + used_groups - 1];
    if (total_valid <= (int64_t) top_k) {
        for (int64_t i = threadIdx.x; i < total_valid; i += kTopThreads)
            sel[(size_t) r * top_k + i] = (int32_t) (cr[i] & 0xffffffffu);
        return;
    }
    if (total_valid <= kTopCandRegMax) {
        top_select_cand_reg16k_stage(sm, cr, (int) total_valid, (uint32_t) top_k,
                                     [&](int rank, uint32_t, uint32_t p) { sel[(size_t) r * top_k + rank] = (int32_t) p; });
    } else {
        top_select_cand_stage(sm, cr, total_valid, (uint32_t) top_k,
                              [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
    }
}

int top_chunks(int top_k, int64_t max_keys) {
    if (max_keys < kTopChunkMinKeys) return 1;
    const int64_t min_chunk = std::max<int64_t>(kTopChunkKeys, top_k);
    const int64_t by_keys = (max_keys + min_chunk - 1) / min_chunk;
    return (int) std::max<int64_t>(1, std::min<int64_t>(by_keys, kTopMaxChunks));
}

void launch_idx_topk_merge(const int32_t* pos, int rows, int top_k, int chunk, int chunks, void* scratch, int32_t* sel,
                           cudaStream_t st, bool sparse = false) {
    auto* cand = static_cast<const uint64_t*>(scratch);
    auto* count = reinterpret_cast<const int*>(static_cast<const uint8_t*>(scratch) +
                                               (size_t) rows * chunks * top_k * sizeof(uint64_t));
    if (chunks > kTopMergeFan) {
        const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
        const size_t listed =
            ((size_t) rows * chunks * ((size_t) top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
        auto* gcand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + listed);
        auto* gcount = reinterpret_cast<int*>(gcand + (size_t) rows * groups * top_k);
        ::basalt::kernels::launch_pdl(idx_topk_group_kernel, dim3((unsigned) groups, (unsigned) rows), dim3(kTopThreads),
                                      0, st, pos, top_k, chunk, chunks, groups, cand, count, gcand, gcount, sparse);
        ::basalt::kernels::launch_pdl(idx_topk_merge_groups_kernel, dim3((unsigned) rows), dim3(kTopThreads), 0, st, pos,
                                      top_k, chunk, groups, (const uint64_t*) gcand, (const int*) gcount, sel, sparse);
    } else {
        ::basalt::kernels::launch_pdl(idx_topk_merge_kernel, dim3((unsigned) rows), dim3(kTopThreads), 0, st, pos, top_k,
                                      chunk, chunks, cand, count, sel, sparse);
    }
}

}  // namespace
}  // namespace basalt::models::mistral5
