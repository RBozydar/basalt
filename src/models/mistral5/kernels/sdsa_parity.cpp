// Parity and microbenches for Mistral 5 sparse attention, indexer scores, and radix top-k.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace basalt::models::mistral5 {
void sdsa_store_prepare_e4m3(const float* k, const float* v, int64_t ld, const float* q, const float* kw, int64_t ld_kw,
                             const float* k_norm, const float* k_bias, float eps, const int32_t* pos, int rows, int heads,
                             float head_scale, const SdsaCache& c, uint8_t* q8, float* qw, void* stream);
void sdsa_store_prepare_e4m3_segs(const float* k, const float* v, int64_t ld, const float* q, const float* kw, int64_t ld_kw,
                                  const float* k_norm, const float* k_bias, float eps, const int32_t* pos, int rows, int heads,
                                  float head_scale, KvFmt fmt, int64_t cs, const SdsaSeg* segs, int nseg, int64_t kv_off,
                                  int64_t idx_off, uint8_t* q8, float* qw, void* stream);
}

namespace {
using namespace basalt::models::mistral5;
using kernel_test::bf16;
using kernel_test::e4m3;
using kernel_test::rnd;
int g_fail = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16)), "cudaMalloc");
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return p;
}

template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    const size_t bytes = std::max<size_t>(n * sizeof(T), 16);
    ck(cudaMalloc(&p, bytes), "cudaMalloc zeros");
    ck(cudaMemset(p, 0, bytes), "cudaMemset");
    return p;
}

template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    if (n > 0) ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return h;
}

uint32_t host_order_key(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

std::vector<int32_t> cpu_topk_ref(const float* scores, int64_t n, int top_k) {
    std::vector<std::pair<uint32_t, int32_t>> items((size_t) n);
    for (int64_t i = 0; i < n; ++i) items[(size_t) i] = {host_order_key(scores[i]), (int32_t) i};
    auto cmp = [](const std::pair<uint32_t, int32_t>& a, const std::pair<uint32_t, int32_t>& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    };
    std::nth_element(items.begin(), items.begin() + top_k, items.end(), cmp);
    std::vector<int32_t> out((size_t) top_k);
    for (int i = 0; i < top_k; ++i) out[(size_t) i] = items[(size_t) i].second;
    std::sort(out.begin(), out.end());
    return out;
}

void test_idx_scores_parity(cudaStream_t st) {
    constexpr int kH = 4, kTop = 2048;
    const int64_t n_keys = 4096;
    const int n_wide = 32;
    auto q_raw = rnd((size_t) n_wide * kH * kIdxDim, -2.f, 2.f, 101);
    auto kw_raw = rnd((size_t) n_keys * (kIdxDim + kH), -2.f, 2.f, 102);
    auto kn = rnd(kIdxDim, 0.5f, 1.5f, 103);
    auto kb = rnd(kIdxDim, -0.2f, 0.2f, 104);
    std::vector<int32_t> kpos((size_t) n_keys);
    std::iota(kpos.begin(), kpos.end(), 0);

    const int64_t strided_cs = 720;
    SdsaCache cache{nullptr, zeros<uint8_t>((size_t) n_keys * kIdxRowBytes), KvFmt::Fp8, 0};
    SdsaCache strided{nullptr, zeros<uint8_t>((size_t) n_keys * strided_cs), KvFmt::Fp8, strided_cs};
    float *d_kw = dev(kw_raw), *d_kn = dev(kn), *d_kb = dev(kb), *d_q = dev(q_raw);
    float *d_qf = zeros<float>((size_t) n_wide * kH * kIdxDim), *d_qw = zeros<float>((size_t) n_wide * kH),
          *d_qw8 = zeros<float>((size_t) n_wide * kH);
    uint8_t* d_q8 = zeros<uint8_t>((size_t) n_wide * kH * kIdxDim);
    int32_t* d_kpos = dev(kpos);
    idx_prepare(nullptr, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) n_keys, 0, 0.04419417f, cache, nullptr,
                nullptr, st);
    idx_prepare(nullptr, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) n_keys, 0, 0.04419417f, strided, nullptr,
                nullptr, st);

    std::vector<int32_t> qpos((size_t) n_wide);
    for (int r = 0; r < n_wide; ++r) qpos[(size_t) r] = r == 0 ? 3500 : (r == 2 ? 1500 : 2100 + r * 60);
    int32_t* d_qpos = dev(qpos);
    idx_prepare(d_q, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_qpos, n_wide, kH, 0.04419417f, cache, d_qf, d_qw, st);
    idx_prepare(d_q, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_qpos, n_wide, kH, 0.04419417f, strided, d_qf, d_qw, st);
    idx_prepare_e4m3(d_q, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_qpos, n_wide, kH, 0.04419417f, cache, d_q8, d_qw8, st);

    float* d_sc_wide = zeros<float>((size_t) n_wide * n_keys);
    float* d_sc_dec = zeros<float>((size_t) n_wide * n_keys);
    idx_scores(d_qf, d_qw, d_qpos, n_wide, kH, kTop, cache, n_keys, d_sc_wide, n_keys, st);
    ck(cudaStreamSynchronize(st), "idx_scores wide");
    const auto h_wide = host(d_sc_wide, (size_t) n_wide * n_keys);

    // Check decode rows = 1, 4, 5, 8, 16 on both packed and strided caches are bit-exact against wide,
    // and check pre-packed E4M3 query path matches bit-for-bit across both narrow and wide stages.
    auto scores_eq = [&](const std::vector<float>& got, int nr) {
        for (int r = 0; r < nr; ++r) {
            if (qpos[(size_t) r] + 1 <= kTop) continue;
            for (int64_t k = 0; k <= qpos[(size_t) r]; ++k)
                if (got[(size_t) r * n_keys + k] != h_wide[(size_t) r * n_keys + k]) return false;
        }
        return true;
    };
    for (int sc_mode = 0; sc_mode < 2; ++sc_mode) {
        const SdsaCache& c_use = sc_mode == 0 ? cache : strided;
        for (int nr : {1, 4, 5, 8, 16, 32}) {
            char msg[128];
            ck(cudaMemsetAsync(d_sc_dec, 0, (size_t) n_wide * n_keys * sizeof(float), st), "memset sc_dec");
            idx_scores(d_qf, d_qw, d_qpos, nr, kH, kTop, c_use, n_keys, d_sc_dec, n_keys, st);
            ck(cudaStreamSynchronize(st), "idx_scores dec");
            std::snprintf(msg, sizeof(msg), "idx_scores decode (rows=%d, strided=%d) bit-exact vs wide", nr, sc_mode);
            expect(scores_eq(host(d_sc_dec, (size_t) nr * n_keys), nr), msg);

            ck(cudaMemsetAsync(d_sc_dec, 0, (size_t) n_wide * n_keys * sizeof(float), st), "memset sc_e4m3");
            idx_scores_e4m3(d_q8, d_qw8, d_qpos, nr, kH, kTop, c_use, n_keys, d_sc_dec, n_keys, st);
            ck(cudaStreamSynchronize(st), "idx_scores_e4m3");
            std::snprintf(msg, sizeof(msg), "idx_scores_e4m3 (rows=%d, strided=%d) bit-exact vs wide", nr, sc_mode);
            expect(scores_eq(host(d_sc_dec, (size_t) nr * n_keys), nr), msg);
        }
    }

    // Verify row 0 against FP64 CPU reference.
    const auto h_idx = host(cache.idx, (size_t) n_keys * kIdxRowBytes);
    const auto h_qf = host(d_qf, (size_t) kH * kIdxDim);
    const auto h_qw = host(d_qw, (size_t) kH);
    double max_abs = 0.0, max_rel = 0.0;
    for (int64_t k = 0; k <= qpos[0]; ++k) {
        const uint8_t* row = h_idx.data() + (size_t) k * kIdxRowBytes;
        float ks = 0.f;
        std::memcpy(&ks, row + kIdxDim, 4);
        double acc = 0.0;
        for (int h = 0; h < kH; ++h) {
            double dot = 0.0;
            for (int d = 0; d < kIdxDim; ++d) dot += (double) h_qf[(size_t) h * kIdxDim + d] * (double) e4m3(row[d]);
            acc += (double) h_qw[(size_t) h] * std::max(dot, 0.0);
        }
        const double ref = acc * (double) ks;
        const double err = std::fabs((double) h_wide[(size_t) k] - ref);
        max_abs = std::max(max_abs, err);
        max_rel = std::max(max_rel, err / (std::fabs(ref) + 1e-3));
    }
    std::printf("idx_scores fp64 parity: max_abs=%.3e max_rel=%.3e\n", max_abs, max_rel);
    expect(max_rel < 1e-4, "idx_scores vs fp64 reference");

    for (void* p : {(void*) cache.idx, (void*) strided.idx, (void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_kpos,
                    (void*) d_q, (void*) d_qf, (void*) d_q8, (void*) d_qw, (void*) d_qw8, (void*) d_qpos,
                    (void*) d_sc_wide, (void*) d_sc_dec})
        cudaFree(p);
}

uint64_t fnv64(const float* v, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, v + i, 4);
        for (int b = 0; b < 4; ++b) h = (h ^ ((u >> (8 * b)) & 0xFFu)) * 1099511628211ull;
    }
    return h;
}

template <class Before, class Run>
double median_us(cudaStream_t st, cudaEvent_t ev0, cudaEvent_t ev1, Before before, Run run) {
    std::vector<float> times;
    for (int i = 0; i < 33; ++i) {
        before(i);
        ck(cudaEventRecord(ev0, st), "ev0");
        run();
        ck(cudaEventRecord(ev1, st), "ev1");
        ck(cudaEventSynchronize(ev1), "sync");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        if (i >= 3) times.push_back(ms * 1000.f);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

// Scores over deep caches (up to 500000 positions, packed and pooled-stride rows), 1 to 16 rows: every row's scores are
// hashed so two builds can be compared (the IDXHASH lines), the pooled layout must equal the packed one, a decode-sized
// call must equal the wide call's rows, and sampled keys are checked against an FP64 reference.
void test_idx_scores_depth(cudaStream_t st, bool bench) {
    constexpr int kH = 4, kMaxRows = 16;
    constexpr int64_t kMaxDepth = 500000, kPooled = 720;
    struct Case {
        int64_t depth;
        int top_k;
    };
    const Case cases[] = {{1024, 512}, {2300, 2048}, {150000, 2048}, {300000, 2048}, {500000, 2048}};
    std::mt19937 g(701);
    std::vector<uint8_t> packed((size_t) kMaxDepth * kIdxRowBytes), pooled((size_t) kMaxDepth * kPooled, 0);
    for (int64_t k = 0; k < kMaxDepth; ++k) {
        uint8_t* row = packed.data() + (size_t) k * kIdxRowBytes;
        for (int d = 0; d < kIdxDim; ++d) {
            uint8_t c = (uint8_t) g();
            if ((c & 0x7F) == 0x7F) c ^= 1;  // not the NaN codes
            row[d] = c;
        }
        const float s = std::ldexp(1.0f, (int) (g() % 8) - 4);
        std::memcpy(row + kIdxDim, &s, 4);
        std::memcpy(pooled.data() + (size_t) k * kPooled, row, kIdxRowBytes);
    }
    SdsaCache c_packed{}, c_pooled{};
    c_packed.fmt = c_pooled.fmt = KvFmt::Fp8;
    c_pooled.cs = kPooled;
    c_packed.idx = dev(packed);
    c_pooled.idx = dev(pooled);
    std::vector<float> qf_h((size_t) kMaxRows * kH * kIdxDim);
    for (float& x : qf_h) {
        uint8_t c = (uint8_t) g();
        if ((c & 0x7F) == 0x7F) c ^= 1;
        x = e4m3(c);
    }
    float* d_qf = dev(qf_h);
    float* d_qw = dev(rnd((size_t) kMaxRows * kH, 0.1f, 1.f, 702));
    const auto qw_h = host(d_qw, (size_t) kMaxRows * kH);
    float* d_sc = zeros<float>((size_t) kMaxRows * kMaxDepth);
    constexpr size_t kFlushBytes = size_t(256) << 20;
    void* d_flush = zeros<uint8_t>(kFlushBytes);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    for (const Case& cs_case : cases) {
        const int64_t depth = cs_case.depth;
        std::vector<uint64_t> wide_row_hash;
        for (int rows : {16, 1, 2, 3, 4, 8}) {
            std::vector<int32_t> pos_h((size_t) rows);
            for (int r = 0; r < rows; ++r) pos_h[(size_t) r] = (int32_t) (depth - 1 - 37 * r);
            int32_t* d_pos = dev(pos_h);
            uint64_t total = 0;
            for (int mode = 0; mode < 2; ++mode) {
                const SdsaCache& c = mode == 0 ? c_packed : c_pooled;
                ck(cudaMemsetAsync(d_sc, 0, (size_t) rows * depth * sizeof(float), st), "memset scores");
                idx_scores(d_qf, d_qw, d_pos, rows, kH, cs_case.top_k, c, depth, d_sc, depth, st);
                ck(cudaStreamSynchronize(st), "idx_scores depth");
                const auto h = host(d_sc, (size_t) rows * depth);
                char msg[160];
                if (mode == 0) {
                    std::vector<uint64_t> row_hash;
                    for (int r = 0; r < rows; ++r) row_hash.push_back(fnv64(h.data() + (size_t) r * depth, (size_t) depth));
                    total = fnv64(h.data(), h.size());
                    if (rows == 16) wide_row_hash = row_hash;
                    std::snprintf(msg, sizeof(msg), "idx_scores depth=%lld rows=%d rows equal the 16-row call's", (long long) depth, rows);
                    expect(std::equal(row_hash.begin(), row_hash.end(), wide_row_hash.begin()), msg);
                    if (rows == 16) {  // sampled keys of row 0 against FP64
                        double max_rel = 0.0;
                        const int64_t n0 = pos_h[0] + 1;
                        for (int64_t k = 0; k < n0; k += (k < 300 || k + 300 > n0) ? 1 : 4099) {
                            const uint8_t* row = packed.data() + (size_t) k * kIdxRowBytes;
                            float ks = 0.f;
                            std::memcpy(&ks, row + kIdxDim, 4);
                            double acc = 0.0, mag = 0.0;
                            for (int hh = 0; hh < kH; ++hh) {
                                double dot = 0.0, dmag = 0.0;
                                for (int d = 0; d < kIdxDim; ++d) {
                                    const double t = (double) qf_h[(size_t) hh * kIdxDim + d] * (double) e4m3(row[d]);
                                    dot += t;
                                    dmag += std::fabs(t);
                                }
                                acc += (double) qw_h[(size_t) hh] * std::max(dot, 0.0);
                                mag += (double) qw_h[(size_t) hh] * dmag;
                            }
                            const double ref = acc * (double) ks;
                            // the error is bounded by the rounding of a 128-term sum: relative to the terms' magnitude
                            max_rel = std::max(max_rel, std::fabs((double) h[(size_t) k] - ref) / (mag * (double) ks + 1e-30));
                        }
                        std::snprintf(msg, sizeof(msg), "idx_scores depth=%lld vs fp64 (max_rel=%.2e)", (long long) depth, max_rel);
                        expect(max_rel < 1e-5, msg);
                    }
                } else {
                    std::snprintf(msg, sizeof(msg), "idx_scores depth=%lld rows=%d pooled rows equal packed rows", (long long) depth, rows);
                    expect(fnv64(h.data(), h.size()) == total, msg);
                }
                if (bench && rows != 2 && rows != 3 && rows != 8 && depth >= 150000) {
                    // each call on a cold L2, as in decode where a layer's cache was last read a layer-set ago
                    const double us = median_us(st, ev0, ev1, [&](int i) { ck(cudaMemsetAsync(d_flush, i, kFlushBytes, st), "flush"); },
                                                [&] { idx_scores(d_qf, d_qw, d_pos, rows, kH, cs_case.top_k, c, depth, d_sc, depth, st); });
                    const double bytes = (double) depth * kIdxRowBytes + (double) rows * depth * 4;
                    std::printf("BENCH idx_scores cold depth=%-6lld rows=%-2d %-6s %8.2f us median of 30  (%7.1f GB/s)\n", (long long) depth,
                                rows, mode == 0 ? "packed" : "pooled", us, bytes / (us * 1e3));
                }
            }
            std::printf("IDXHASH depth=%lld top_k=%d rows=%d %016llx\n", (long long) depth, cs_case.top_k, rows,
                        (unsigned long long) total);
            cudaFree(d_pos);
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    for (void* p : {(void*) c_packed.idx, (void*) c_pooled.idx, (void*) d_qf, (void*) d_qw, (void*) d_sc, d_flush}) cudaFree(p);
}

void test_idx_topk_parity(cudaStream_t st) {
    struct Case {
        const char* label;
        int rows;
        int top_k;
        int64_t max_keys;
        int64_t n_keys;
        int mode;   // 0=random, 1=all_zeros, 2=huge_boundary_tie, 3=neg_and_signed_zero
        int align_off;
        bool null_scratch;
    };
    const Case cases[] = {
        {"random_2049", 1, 2048, 4096, 2049, 0, 0, false},
        {"random_4096_r4", 4, 2048, 4096, 4096, 0, 0, false},
        {"random_unaligned1", 1, 2048, 4096, 4093, 0, 1, false},
        {"random_unaligned3", 1, 2048, 4096, 4091, 0, 3, false},
        {"random_65536_r4_2stage", 4, 2048, 65536, 65536, 0, 0, false},
        {"random_65536_null_scratch", 1, 2048, 65536, 65536, 0, 0, true},
        {"random_partial_last_chunk", 1, 2048, 65536, 33268, 0, 0, false},
        {"random_131072_r1_2stage", 1, 2048, 131072, 131072, 0, 0, false},
        {"random_32768_topk10000", 1, 10000, 32768, 32768, 0, 0, false},
        {"all_zeros_fallback_1stage", 1, 2048, 8192, 8192, 1, 0, false},
        {"all_zeros_fallback_2stage", 1, 2048, 65536, 65536, 1, 0, false},
        {"huge_boundary_tie_1stage", 1, 2048, 8192, 8192, 2, 0, false},
        {"huge_boundary_tie_2stage", 1, 2048, 65536, 65536, 2, 0, false},
        {"neg_and_signed_zero", 2, 2048, 8192, 6000, 3, 0, false},
        {"random_150000_r1", 1, 2048, 150000, 150000, 0, 0, false},
        {"random_300000_r4", 4, 2048, 300000, 300000, 0, 0, false},
        {"random_500000_r1", 1, 2048, 500000, 500000, 0, 0, false},
        {"random_500000_r4", 4, 2048, 500000, 500000, 0, 0, false},
        {"boundary_tie_500000_r1", 1, 2048, 500000, 500000, 2, 0, false},
        {"boundary_tie_300000_r4", 4, 2048, 300000, 300000, 2, 0, false},
        {"all_zeros_500000_r1", 1, 2048, 500000, 500000, 1, 0, false},
        {"signed_zero_500000_r1", 1, 2048, 500000, 499001, 3, 0, false},
        {"tail_one_key_65537_r1", 1, 2048, 65537, 65537, 0, 0, false},
        {"tail_one_key_ties_65537_r1", 1, 2048, 65537, 65537, 2, 0, false},
        {"tail_partial_82000_ties_r1", 1, 2048, 82000, 82000, 2, 0, false},
        {"random_200000_r2", 2, 2048, 200000, 200000, 0, 0, false},
        {"random_200000_topk3000_r1", 1, 3000, 200000, 200000, 0, 0, false},
        {"random_16384_r64_prefill", 64, 2048, 16384, 16384, 0, 0, false},
        {"random_131072_r16_verify", 16, 2048, 131072, 131072, 0, 0, false},
        {"random_262144_r64_prefill", 64, 2048, 262144, 262144, 0, 0, false},
        {"boundary_tie_262144_r8", 8, 2048, 262144, 262144, 2, 0, false},
    };
    for (const Case& c : cases) {
        const int64_t ld = c.max_keys + 4;
        std::vector<float> h_sc((size_t) c.rows * ld + 4, 0.f);
        std::mt19937 rng(200 + c.mode * 17 + (unsigned) c.n_keys + (unsigned) c.top_k);
        std::uniform_real_distribution<float> dist(-10.f, 10.f);
        std::vector<int32_t> pos((size_t) c.rows, (int32_t) (c.n_keys - 1));
        for (int r = 0; r < c.rows; ++r) {
            float* row = h_sc.data() + (size_t) r * ld + c.align_off;
            if (c.mode == 0) {
                for (int64_t i = 0; i < c.n_keys; ++i) row[i] = dist(rng);
            } else if (c.mode == 2) {
                std::fill_n(row, c.n_keys, -1.f);
                for (int i = 0; i < 600; ++i) row[(i * 13) % c.n_keys] = 5.f;
                for (int i = 0; i < 4000; ++i) row[(i * 7 + 3) % c.n_keys] = std::max(row[(i * 7 + 3) % c.n_keys], 2.f);
            } else if (c.mode == 3) {
                for (int64_t i = 0; i < c.n_keys; ++i) {
                    const int m = (int) (rng() % 5);
                    row[i] = m == 0 ? -0.0f : m == 1 ? +0.0f : dist(rng);
                }
            }
        }
        float* d_sc = dev(h_sc);
        int32_t* d_pos = dev(pos);
        int32_t* d_sel = zeros<int32_t>((size_t) c.rows * c.top_k);
        const size_t scr_b = std::max<size_t>(idx_topk_scratch_bytes(c.rows, c.top_k, c.max_keys), 256);
        void* d_scr = c.null_scratch ? nullptr : zeros<uint8_t>(scr_b);
        idx_topk(d_sc + c.align_off, ld, d_pos, c.rows, c.top_k, c.max_keys, d_sel, d_scr, st);
        ck(cudaStreamSynchronize(st), "idx_topk");
        const auto got = host(d_sel, (size_t) c.rows * c.top_k);
        bool ok = true;
        for (int r = 0; ok && r < c.rows; ++r) {
            const auto ref = cpu_topk_ref(h_sc.data() + (size_t) r * ld + c.align_off, c.n_keys, c.top_k);
            ok = std::equal(ref.begin(), ref.end(), got.begin() + (size_t) r * c.top_k);
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "idx_topk exact match (%s)", c.label);
        expect(ok, msg);
        std::printf("TOPKHASH %-26s %016llx\n", c.label,
                    (unsigned long long) fnv64(reinterpret_cast<const float*>(got.data()), got.size()));
        for (void* p : {(void*) d_sc, (void*) d_pos, (void*) d_sel, d_scr}) cudaFree(p);
    }
}

// Rows of different depths in one call (each row's chunks used differ), random and with only 40 distinct values (a tie
// at the boundary of the selection hundreds of keys deep), all against the CPU selection.
void test_idx_topk_mixed_depth(cudaStream_t st) {
    constexpr int kRows = 4, kTop = 2048;
    constexpr int64_t kMaxKeys = 500000;
    const int32_t pos_h[kRows] = {499999, 262143, 70000, 9000};
    for (int mode = 0; mode < 2; ++mode) {
        std::mt19937 rng(900 + mode);
        std::uniform_real_distribution<float> dist(-10.f, 10.f);
        std::vector<float> h_sc((size_t) kRows * kMaxKeys, 0.f);
        for (float& x : h_sc) x = mode == 0 ? dist(rng) : (float) (rng() % 40);
        float* d_sc = dev(h_sc);
        int32_t* d_pos = dev(std::vector<int32_t>(pos_h, pos_h + kRows));
        int32_t* d_sel = zeros<int32_t>((size_t) kRows * kTop);
        void* d_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kRows, kTop, kMaxKeys), 256));
        idx_topk(d_sc, kMaxKeys, d_pos, kRows, kTop, kMaxKeys, d_sel, d_scr, st);
        ck(cudaStreamSynchronize(st), "idx_topk mixed");
        const auto got = host(d_sel, (size_t) kRows * kTop);
        bool ok = true;
        for (int r = 0; r < kRows; ++r) {
            const auto ref = cpu_topk_ref(h_sc.data() + (size_t) r * kMaxKeys, (int64_t) pos_h[r] + 1, kTop);
            ok = ok && std::equal(ref.begin(), ref.end(), got.begin() + (size_t) r * kTop);
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "idx_topk exact match (mixed depths, %s)", mode == 0 ? "random" : "40 values");
        expect(ok, msg);
        std::printf("TOPKHASH mixed_depths_%-14s %016llx\n", mode == 0 ? "random" : "ties",
                    (unsigned long long) fnv64(reinterpret_cast<const float*>(got.data()), got.size()));
        for (void* q : {(void*) d_sc, (void*) d_pos, (void*) d_sel, d_scr}) cudaFree(q);
    }
}

// The select over deep score rows (the chunk and merge launches together), scores as a score call leaves them.
void bench_idx_topk_depth(cudaStream_t st) {
    constexpr int kTop = 2048, kMaxRows = 4;
    constexpr int64_t kMaxDepth = 500000;
    float* d_sc = dev(rnd((size_t) kMaxRows * kMaxDepth, -10.f, 10.f, 801));
    int32_t* d_sel = zeros<int32_t>((size_t) kMaxRows * kTop);
    void* d_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kMaxRows, kTop, kMaxDepth), 256));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    for (int64_t depth : {150000, 300000, 500000}) {
        for (int rows : {1, 4}) {
            int32_t* d_pos = dev(std::vector<int32_t>(rows, depth - 1));
            const double us = median_us(st, ev0, ev1, [](int) {},
                                        [&] { idx_topk(d_sc, kMaxDepth, d_pos, rows, kTop, depth, d_sel, d_scr, st); });
            std::printf("BENCH idx_topk depth=%-6lld rows=%d  %8.2f us median of 30\n", (long long) depth, rows, us);
            cudaFree(d_pos);
        }
    }
    cudaEventDestroy(ev0), cudaEventDestroy(ev1);
    for (void* p : {(void*) d_sc, (void*) d_sel, d_scr}) cudaFree(p);
}

void test_attend_and_q8_parity(cudaStream_t st) {
    constexpr int kHeads = 16, kTop = 2048;
    const int64_t n_keys = 4096;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim + 2 * kSdsaHeadDim;
    auto k_in = rnd((size_t) n_keys * kSdsaHeadDim, -3.f, 3.f, 301);
    auto v_in = rnd((size_t) n_keys * kSdsaHeadDim, -3.f, 3.f, 302);
    auto k_in2 = rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 305);
    auto v_in2 = rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 306);
    auto q_in = rnd((size_t) 16 * ld_q, -1.5f, 1.5f, 303);
    std::vector<int32_t> all_pos((size_t) n_keys);
    std::iota(all_pos.begin(), all_pos.end(), 0);
    std::vector<int32_t> sel_h((size_t) 16 * kTop);
    for (int r = 0; r < 16; ++r) {
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 2 + r) % n_keys);
    }
    const std::vector<int32_t> qpos_h = {0, 31, 128, 2500, 127, 2047, 3999, 512, 3500, 64, 2048, 4095, 15, 1999, 3000, 2049};
    float *d_k = dev(k_in), *d_v = dev(v_in), *d_k2 = dev(k_in2), *d_v2 = dev(v_in2), *d_q = dev(q_in);
    float *d_out = zeros<float>((size_t) 16 * kHeads * kSdsaHeadDim),
          *d_out_rows = zeros<float>((size_t) 16 * kHeads * kSdsaHeadDim),
          *d_out1 = zeros<float>((size_t) kHeads * kSdsaHeadDim);
    int32_t *d_all_pos = dev(all_pos), *d_qpos = dev(qpos_h), *d_sel = dev(sel_h);
    const size_t q8_bytes = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 16);
    auto* d_scr = zeros<uint8_t>(attn_scratch_bytes(16, kHeads, kTop, n_keys));
    auto *d_q8_fused = zeros<uint8_t>(q8_bytes), *d_q8_ref = zeros<uint8_t>(q8_bytes);
    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16, KvFmt::Nvfp4}) {
        SdsaCache cache{zeros<uint8_t>(n_keys * kv_row_bytes(fmt)), nullptr, fmt, 0};
        kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, cache, st);
        const bool nv = fmt == KvFmt::Nvfp4;
        const size_t rb = kv_row_bytes(fmt), width = kHeads * kSdsaHeadDim;
        std::vector<float> four;
        for (int rows : {1, 4, 16}) {
            const size_t nb = basalt::kernels::native_q8_1_bytes(width, rows);
            ck(cudaMemsetAsync(d_out, 0, rows * width * sizeof(float), st), "zero out");
            for (auto* q8 : {d_q8_fused, d_q8_ref}) ck(cudaMemsetAsync(q8, 0, nb, st), "zero q8");
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, rows, kHeads, kTop, scale, cache, n_keys, d_scr, d_out, st);
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, rows, kHeads, kTop, scale, cache, n_keys, d_scr, d_q8_fused, st);
            basalt::kernels::native_quantize_q8_1(d_out, d_q8_ref, kHeads * kSdsaHeadDim, rows, st);
            ck(cudaStreamSynchronize(st), "attend q8 parity");
            char msg[128];
            std::snprintf(msg, sizeof(msg), "sdsa_attend_q8_1 bit-exact vs sdsa_attend+quant (fmt=%d, rows=%d)", (int) fmt, rows);
            expect(host(d_q8_fused, nb) == host(d_q8_ref, nb), msg);
            if (nv && rows == 4) four = host(d_out, 4 * width);
        }
        // Row-independence: row 3 (sparse 2048 keys) alone vs inside 16-row call
        sdsa_attend(d_q + 3 * ld_q, ld_q, d_qpos + 3, d_sel + 3 * kTop, 1, kHeads, kTop, scale, cache, n_keys, d_scr, d_out1, st);
        ck(cudaStreamSynchronize(st), "row independence");
        const auto h16 = host(d_out, (size_t) 16 * kHeads * kSdsaHeadDim);
        const auto h1 = host(d_out1, (size_t) kHeads * kSdsaHeadDim);
        expect(std::equal(h1.begin(), h1.end(), h16.begin() + 3 * width), "sdsa_attend rows=1 vs rows=16");
        if (fmt == KvFmt::Int8) {
            // Cross the score buffer boundary with a short tail. Each block must read its own query and choices.
            constexpr int limit = 1024, rows = limit + 1, width = kHeads * kSdsaHeadDim;
            const int pass = sdsa_pass_rows(limit, st);
            expect(pass > 0 && pass <= limit, "sdsa_pass_rows: within the score buffer");
            std::vector<int32_t> sel((size_t) rows * kTop);
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < kTop; ++j) sel[(size_t) r * kTop + j] = 2 * j + ((r + j) & 1);
            auto* ids = dev(sel);
            auto* pos = dev(std::vector<int32_t>(rows, (int32_t) n_keys - 1));
            auto* query = dev(rnd((size_t) rows * ld_q, -1.5f, 1.5f, 311));
            auto* dst = zeros<float>((size_t) rows * width);
            const auto run = [&](int count) {
                ck(cudaMemsetAsync(dst, 0, (size_t) rows * width * sizeof(float), st), "clear prompt rows");
                for (int r = 0; r < rows; r += count)
                    sdsa_attend_rows(query + r * ld_q, ld_q, pos + r, ids + r * kTop, std::min(count, rows - r), kHeads,
                                     kTop, scale, cache, dst + r * width, st);
                ck(cudaStreamSynchronize(st), "split prompt rows");
                return host(dst, (size_t) rows * width);
            };
            const auto ref = run(limit);
            if (pass > 0)
                expect(std::memcmp(run(pass).data(), ref.data(), ref.size() * sizeof(float)) == 0, "prompt row passes: same bits");
            cudaFree(ids), cudaFree(pos), cudaFree(query), cudaFree(dst);
        }
        // Whole-row prompt vs split decode: exact within one 32-key tile, with BF16 tolerance across tiles.
        ck(cudaMemsetAsync(d_out_rows, 0, (size_t) 16 * kHeads * kSdsaHeadDim * sizeof(float), st), "zero out_rows");
        sdsa_attend_rows(d_q, ld_q, d_qpos, d_sel, 16, kHeads, kTop, scale, cache, d_out_rows, st);
        ck(cudaStreamSynchronize(st), "attend_rows parity");
        const auto hrows = host(d_out_rows, (size_t) 16 * kHeads * kSdsaHeadDim);
        bool close = true;
        for (size_t i = 0; i < h16.size(); ++i) {
            const double tolerance = qpos_h[i / width] < 32 ? 0 : 5e-3;
            close &= std::fabs((double) hrows[i] - h16[i]) <= tolerance;
        }
        char rmsg[128];
        std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend_rows single-chunk exact & multi-chunk close (fmt=%d)", (int) fmt);
        expect(close, rmsg);
        // Multi-slot row_kv pointer table with distinct pooled-stride caches (cs != 0) on sdsa_attend_q8_1.
        {
            const int64_t cs = (int64_t) kv_row_bytes(fmt) + 192;
            SdsaCache c_a{zeros<uint8_t>(n_keys * cs), nullptr, fmt, cs};
            SdsaCache c_b{zeros<uint8_t>(n_keys * cs), nullptr, fmt, cs};
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, c_a, st);
            kv_store(d_k2, d_v2, kSdsaHeadDim, d_all_pos, (int) n_keys, c_b, st);
            const uint8_t* h_tab[4] = {c_a.kv, c_b.kv, c_a.kv, c_b.kv};
            const uint8_t** d_tab = nullptr;
            ck(cudaMalloc((void**) &d_tab, sizeof(h_tab)), "malloc tab");
            ck(cudaMemcpyAsync(d_tab, h_tab, sizeof(h_tab), cudaMemcpyHostToDevice, st), "cpy tab");
            SdsaCache none = c_a;
            none.kv = nullptr;
            const size_t nb4 = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 4);
            const size_t row_q8_b = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 1);
            ck(cudaMemsetAsync(d_q8_fused, 0, nb4, st), "zero q8 tab");
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, 4, kHeads, kTop, scale, none, n_keys, d_scr, d_q8_fused, st, d_tab);
            for (int r = 0; r < 4; ++r) {
                const SdsaCache& cr = (r & 1) ? c_b : c_a;
                sdsa_attend(d_q + (size_t) r * ld_q, ld_q, d_qpos + r, d_sel + (size_t) r * kTop, 1, kHeads, kTop, scale, cr,
                            n_keys, d_scr, d_out1, st);
                basalt::kernels::native_quantize_q8_1(d_out1, static_cast<uint8_t*>(d_q8_ref) + (size_t) r * row_q8_b,
                                                      kHeads * kSdsaHeadDim, 1, st);
            }
            ck(cudaStreamSynchronize(st), "row_kv q8 parity");
            std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend_q8_1 row_kv multi-cache strided bit-exact (fmt=%d)", (int) fmt);
            expect(host(d_q8_fused, nb4) == host(d_q8_ref, nb4), rmsg);
            // Also test 4-byte-only stride fallback (not 16-byte aligned).
            const int64_t cs4 = (int64_t) kv_row_bytes(fmt) + 4;
            SdsaCache c_u4{zeros<uint8_t>(n_keys * cs4), nullptr, fmt, cs4};
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, c_u4, st);
            sdsa_attend(d_q + 3 * ld_q, ld_q, d_qpos + 3, d_sel + 3 * kTop, 1, kHeads, kTop, scale, c_u4, n_keys, d_scr,
                        d_out1, st);
            ck(cudaStreamSynchronize(st), "unaligned cs4 parity");
            std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend 4B-strided fallback bit-exact (fmt=%d)", (int) fmt);
            expect(host(d_out1, (size_t) kHeads * kSdsaHeadDim) == h1, rmsg);
            cudaFree(d_tab); cudaFree(c_a.kv); cudaFree(c_b.kv); cudaFree(c_u4.kv);
        }

        // Decode the actual cache and undo H in double precision before the CPU dot products.
        auto reference = [&](const std::vector<uint8_t>& bytes, const float* query, const int32_t* ids, int count,
                             const float* split, const float* whole, bool original, double floor) {
            auto decode = [&](int i, int part, double* x) {
                const int key = ids ? ids[i] : i;
                const uint8_t* p = bytes.data() + key * rb;
                if (original) {
                    std::copy_n((part ? v_in : k_in).data() + key * 256, 256, x);
                } else if (nv) {
                    constexpr double mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
                    p += 144 * part;
                    for (int d = 0; d < 256; ++d) {
                        const int c = (p[d / 2] >> (4 * (d % 2))) & 15;
                        x[d] = (c & 8 ? -1 : 1) * mag[c & 7] * e4m3(p[128 + d / 16]) / 16;
                    }
                    for (int b = 1; b < 256; b *= 2)
                        for (int d = 0; d < 256; ++d) if (!(d & b)) {
                            const double a = x[d], v = x[d + b];
                            x[d] = a + v; x[d + b] = a - v;
                        }
                } else if (fmt == KvFmt::Bf16) {
                    for (int d = 0; d < 256; ++d) x[d] = bf16(reinterpret_cast<const uint16_t*>(p)[part * 256 + d]);
                } else {
                    const float* sc = reinterpret_cast<const float*>(p + 512);
                    for (int d = 0; d < 256; ++d) {
                        const uint8_t c = p[part * 256 + d];
                        x[d] = (fmt == KvFmt::Fp8 ? e4m3(c) : (int8_t) c) * (double) sc[part * 2 + d / 128];
                    }
                }
            };
            double abs = 0, rel = 0, rows_abs = 0;
            std::vector<double> scores(count);
            for (int h = 0; h < kHeads; ++h) {
                double x[256], acc[256] = {}, sum = 0, peak = 0;
                for (int i = 0; i < count; ++i) {
                    decode(i, 0, x);
                    scores[i] = std::inner_product(x, x + 256, query + h * 256, 0.0) * scale;
                }
                const double mx = *std::max_element(scores.begin(), scores.end());
                for (int i = 0; i < count; ++i) {
                    const double w = std::exp(scores[i] - mx);
                    sum += w;
                    decode(i, 1, x);
                    for (int d = 0; d < 256; ++d) acc[d] += w * x[d];
                }
                for (double v : acc) peak = std::max(peak, std::fabs(v / sum));
                for (int d = 0; d < 256; ++d) {
                    const int j = h * 256 + d;
                    const double ref = acc[d] / sum, err = std::fabs(split[j] - ref);
                    if (!std::isfinite(err) || !std::isfinite(whole[j])) return false;
                    abs = std::max(abs, err);
                    rel = std::max(rel, err / (peak + floor));
                    rows_abs = std::max(rows_abs, std::fabs(whole[j] - ref));
                }
            }
            std::printf("sdsa_attend fp64 fmt=%d original=%d nk=%d max_abs=%.3e max_rel=%.3e rows_max_abs=%.3e\n",
                        (int) fmt, original, count, abs, rel, rows_abs);
            if (original) return abs < .2 && rel < .65 && rows_abs < .2;
            return abs < 5e-3 && rel < (ids ? 1e-2 : 2e-2) && rows_abs < 5e-3;
        };
        std::printf("ATTNHASH fmt=%d attend=%016llx rows=%016llx\n", (int) fmt,
                    (unsigned long long) fnv64(h16.data(), h16.size()), (unsigned long long) fnv64(hrows.data(), hrows.size()));
        const auto packed = host(cache.kv, n_keys * rb);
        const float* query = q_in.data() + 3 * ld_q;
        const int32_t* ids = sel_h.data() + 3 * kTop;
        expect(reference(packed, query, ids, kTop, h1.data(), hrows.data() + 3 * width, false, .01), "fp64 stored KV");
        if (nv) {
            expect(std::equal(four.begin(), four.end(), h16.begin()), "nvfp4 rows=4 vs rows=16");
            auto q = rnd(128 * ld_q, -1.5f, 1.5f, 307);
            std::copy_n(query, ld_q, q.end() - ld_q);
            auto* dq = dev(q);
            auto* dp = dev(std::vector<int32_t>(128, n_keys - 1));
            std::vector<int32_t> choices(128 * kTop);
            for (int r = 0; r < 128; ++r) std::copy_n(ids, kTop, choices.data() + r * kTop);
            auto* ds = dev(choices);
            auto* out = zeros<float>(128 * width);
            sdsa_attend_rows(dq, ld_q, dp, ds, 128, kHeads, kTop, scale, cache, out, st);
            ck(cudaStreamSynchronize(st), "nvfp4 prompt");
            const auto last = host(out + 127 * width, width);
            expect(std::equal(last.begin(), last.end(), hrows.begin() + 3 * width), "nvfp4 prompt row independence");
            expect(reference(packed, query, ids, kTop, h1.data(), last.data(), true, .01), "nvfp4 vs original KV");
            cudaFree(dq); cudaFree(dp); cudaFree(ds); cudaFree(out);
        }

        // Verify BF16 MMA rounding parity (1 + 3/1024 rounds to 1 in BF16 but stays exact in FP16) and finite range on
        // extreme Q (> 65504) and tiny V (< 1e-4).
        if (fmt != KvFmt::Bf16 && !nv) {
            {
                std::vector<float> k_bf(2 * kSdsaHeadDim, 0.f), v_bf(2 * kSdsaHeadDim, 0.f);
                std::vector<float> q_bf((size_t) kHeads * kSdsaHeadDim, 0.f);
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    k_bf[d] = d < 128 ? 4.f : -4.f;
                    v_bf[d] = 1.f;
                    v_bf[kSdsaHeadDim + d] = -1.f;
                    q_bf[d] = d < 128 ? (1.f + 3.f / 1024.f) : 1.f;
                }
                SdsaCache c_bf{};
                c_bf.fmt = fmt;
                c_bf.kv = zeros<uint8_t>(2 * kv_row_bytes(fmt));
                float *d_kb = dev(k_bf), *d_vb = dev(v_bf), *d_qb = dev(q_bf), *d_ob = zeros<float>((size_t) kHeads * kSdsaHeadDim);
                int32_t *d_kp = dev(std::vector<int32_t>{0, 1}), *d_qp = dev(std::vector<int32_t>{1});
                kv_store(d_kb, d_vb, kSdsaHeadDim, d_kp, 2, c_bf, st);
                sdsa_attend(d_qb, (int64_t) kHeads * kSdsaHeadDim, d_qp, d_sel, 1, kHeads, kTop, scale, c_bf, 2, d_scr, d_ob, st);
                ck(cudaStreamSynchronize(st), "attend bf16 rounding parity");
                const auto h_ob = host(d_ob, kSdsaHeadDim);
                float max_bf_err = 0.f;
                for (float v : h_ob) max_bf_err = std::max(max_bf_err, std::fabs(v));
                std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend BF16 MMA rounding parity (fmt=%d, max_err=%.2e)", (int) fmt,
                              max_bf_err);
                expect(max_bf_err < 1e-4f, rmsg);
                for (void* p : {(void*) c_bf.kv, (void*) d_kb, (void*) d_vb, (void*) d_qb, (void*) d_kp, (void*) d_qp, (void*) d_ob})
                    cudaFree(p);
            }
            constexpr int64_t kExtKeys = 128;
            auto k_ext = rnd((size_t) kExtKeys * kSdsaHeadDim, -1e-4f, 1e-4f, 351);
            auto v_ext = rnd((size_t) kExtKeys * kSdsaHeadDim, -1e-4f, 1e-4f, 352);
            auto q_ext = rnd((size_t) kHeads * kSdsaHeadDim, -1e5f, 1e5f, 353);
            std::vector<int32_t> ext_pos((size_t) kExtKeys);
            std::iota(ext_pos.begin(), ext_pos.end(), 0);
            SdsaCache c_ext{zeros<uint8_t>((size_t) kExtKeys * kv_row_bytes(fmt)), nullptr, fmt, 0};
            float *d_ke = dev(k_ext), *d_ve = dev(v_ext), *d_qe = dev(q_ext), *d_oe = zeros<float>((size_t) kHeads * kSdsaHeadDim);
            int32_t *d_ep = dev(ext_pos), *d_eqp = dev(std::vector<int32_t>{(int32_t) (kExtKeys - 1)});
            kv_store(d_ke, d_ve, kSdsaHeadDim, d_ep, (int) kExtKeys, c_ext, st);
            sdsa_attend_rows(d_qe, (int64_t) kHeads * kSdsaHeadDim, d_eqp, d_sel, 1, kHeads, kTop, scale, c_ext, d_oe, st);
            ck(cudaStreamSynchronize(st), "attend extreme scale");
            const auto h_oe = host(d_oe, (size_t) kHeads * kSdsaHeadDim);
            const auto h_kve = host(c_ext.kv, (size_t) kExtKeys * kv_row_bytes(fmt));
            expect(reference(h_kve, q_ext.data(), nullptr, kExtKeys, h_oe.data(), h_oe.data(), false, 1e-12),
                   "sdsa_attend extreme Q/V range");
            for (void* p : {(void*) c_ext.kv, (void*) d_ke, (void*) d_ve, (void*) d_qe, (void*) d_ep, (void*) d_eqp,
                            (void*) d_oe})
                cudaFree(p);
        }
        cudaFree(cache.kv);
    }

    for (void* p : {(void*) d_k, (void*) d_v, (void*) d_k2, (void*) d_v2, (void*) d_q, (void*) d_all_pos, (void*) d_qpos,
                    (void*) d_sel, (void*) d_scr, (void*) d_out, (void*) d_out_rows, (void*) d_out1, (void*) d_q8_fused, (void*) d_q8_ref})
        cudaFree(p);
}

template <class Fn>
double bench_ms(cudaStream_t st, int warm, int iters, Fn fn) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    for (int i = 0; i < warm; ++i) fn();
    ck(cudaStreamSynchronize(st), "warm");
    ck(cudaEventRecord(ev0, st), "ev0");
    for (int i = 0; i < iters; ++i) fn();
    ck(cudaEventRecord(ev1, st), "ev1");
    ck(cudaEventSynchronize(ev1), "sync");
    float ms = 0.f;
    ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return (double) ms / iters;
}

void test_store_prepare(cudaStream_t st, bool bench) {
    constexpr int rows = 4, ld = 2 * kSdsaHeadDim + 16, ld_kw = kIdxDim + 16;
    constexpr int cs = 1200, kv_off = 16, idx_off = kv_off + kv_row_bytes(KvFmt::Bf16);
    constexpr int q8_size = rows * kIdxMaxHeads * kIdxDim, qw_size = rows * kIdxMaxHeads * sizeof(float);
    constexpr size_t bytes = rows * cs + q8_size + qw_size;
    constexpr float eps = 1e-6f, scale = 0.04419417f;
    auto* kv = dev(rnd(rows * ld, -3.f, 3.f, 601));
    const auto* v = kv + kSdsaHeadDim;
    auto *q = dev(rnd(q8_size, -2.f, 2.f, 602)), *kw = dev(rnd(rows * ld_kw, -2.f, 2.f, 603));
    auto *kn = dev(rnd(kIdxDim, .5f, 1.5f, 604)), *kb = dev(rnd(kIdxDim, -.2f, .2f, 605));
    auto *pos = dev(std::vector<int32_t>{3, 2, 0, 1}), *local = dev(std::vector<int32_t>{1, 0, 0, 1});
    auto* out = zeros<uint8_t>(bytes);
    // The segment order swaps the cache halves, so local positions address the same cells as pos.
    auto* segs = dev(std::vector<SdsaSeg>{{out + 2 * cs, out + 2 * cs, 0, 2}, {out, out, 2, 2}});
    auto* q8 = out + rows * cs;
    auto* qw = reinterpret_cast<float*>(q8 + q8_size);
    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16, KvFmt::Nvfp4}) {
        const SdsaCache c{out + kv_off, out + idx_off, fmt, cs};
        for (int heads : {0, 4, kIdxMaxHeads}) {
            const float* iq = heads ? q : nullptr;
            auto run = [&](bool fused, bool segmented, int n) {
                if (fused && segmented)
                    sdsa_store_prepare_e4m3_segs(kv, v, ld, iq, kw, ld_kw, kn, kb, eps, local, n, heads, scale,
                                                 fmt, cs, segs, 2, kv_off, idx_off, q8, qw, st);
                else if (fused)
                    sdsa_store_prepare_e4m3(kv, v, ld, iq, kw, ld_kw, kn, kb, eps, pos, n, heads, scale, c, q8, qw, st);
                else if (segmented) {
                    kv_store_segs(kv, v, ld, local, n, fmt, cs, segs, 2, kv_off, st);
                    idx_prepare_e4m3_segs(iq, kw, ld_kw, kn, kb, eps, local, n, heads, scale, cs, segs, 2, idx_off, q8, qw, st);
                } else {
                    kv_store(kv, v, ld, pos, n, c, st);
                    idx_prepare_e4m3(iq, kw, ld_kw, kn, kb, eps, pos, n, heads, scale, c, q8, qw, st);
                }
            };
            std::vector<uint8_t> ref;
            for (bool segmented : {false, true}) for (bool fused : {false, true}) {
                ck(cudaMemsetAsync(out, 0xa5, bytes, st), "reset store/prepare output");
                run(fused, segmented, rows);
                ck(cudaStreamSynchronize(st), "store/prepare parity");
                const auto got = host(out, bytes);
                char label[100];
                std::snprintf(label, sizeof(label), "store/prepare bitwise parity fmt=%d heads=%d segmented=%d fused=%d",
                              (int) fmt, heads, segmented, fused);
                if (!segmented && !fused) ref = got;
                else expect(got == ref, label);
                if (bench && heads != kIdxMaxHeads) for (int n : {1, rows}) {
                    const double us = 1000.0 * bench_ms(st, 10, 100, [&] { run(fused, segmented, n); });
                    const double written = n * (kv_row_bytes(fmt) + kIdxRowBytes + heads * (kIdxDim + sizeof(float)));
                    std::printf("BENCH store/prepare fmt=%d heads=%d segmented=%d fused=%d rows=%d %.2f us/call %.2f GB/s out\n",
                                (int) fmt, heads, segmented, fused, n, us, written / (us * 1e3));
                }
            }
        }
    }
    for (void* p : {(void*) kv, (void*) q, (void*) kw, (void*) kn, (void*) kb, (void*) pos, (void*) local,
                    (void*) segs, (void*) out}) cudaFree(p);
}

void run_microbenches(cudaStream_t st) {
    auto bench = [&](const char* name, int iters, double bytes, auto fn) {
        const double us = bench_ms(st, 10, iters, fn) * 1000.0;
        std::printf("BENCH %-44s %7.2f us/call  (%7.1f GB/s)\n", name, us, bytes / (us * 1e3));
    };

    constexpr int kHeads = 16, kTop = 2048, kIdxH = 4;
    const int64_t n_keys = 65536;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim + 2 * kSdsaHeadDim;

    SdsaCache cache{zeros<uint8_t>((size_t) n_keys * kv_row_bytes(KvFmt::Fp8)),
                    zeros<uint8_t>((size_t) n_keys * kIdxRowBytes), KvFmt::Fp8, 0};
    float *d_q = dev(rnd((size_t) 128 * ld_q, -1.f, 1.f, 401)), *d_qf = dev(rnd((size_t) 16 * kIdxH * kIdxDim, -1.f, 1.f, 402));
    float *d_qw = dev(rnd((size_t) 16 * kIdxH, 0.1f, 1.f, 403)), *d_sc = dev(rnd((size_t) 4 * n_keys, -10.f, 10.f, 404));
    int32_t* d_pos = dev(std::vector<int32_t>(128, (int32_t) (n_keys - 1)));
    std::vector<int32_t> sel_h((size_t) 128 * kTop);
    for (int r = 0; r < 128; ++r)
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 29 + r * 7) % n_keys);
    int32_t* d_sel = dev(sel_h);
    void *d_top_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(4, kTop, n_keys), 256)),
         *d_att_scr = zeros<uint8_t>(attn_scratch_bytes(128, kHeads, kTop, n_keys));
    float* d_out = zeros<float>((size_t) 128 * kHeads * kSdsaHeadDim);
    void* d_q8 = zeros<uint8_t>(basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 16));

    bench("idx_scores rows=4 keys=8192", 100, 8192.0 * kIdxRowBytes + 4.0 * 8192 * 4,
          [&] { idx_scores(d_qf, d_qw, d_pos, 4, kIdxH, kTop, cache, 8192, d_sc, n_keys, st); });
    bench("idx_scores rows=4 keys=65536", 100, 65536.0 * kIdxRowBytes + 4.0 * 65536 * 4,
          [&] { idx_scores(d_qf, d_qw, d_pos, 4, kIdxH, kTop, cache, 65536, d_sc, n_keys, st); });
    std::vector<int32_t> pos8k(4, 8191);
    int32_t* d_pos8k = dev(pos8k);
    bench("idx_topk rows=4 keys=8192", 100, 4.0 * 8192 * 4 * 2,
          [&] { idx_topk(d_sc, n_keys, d_pos8k, 4, kTop, 8192, d_sel, d_top_scr, st); });
    bench("idx_topk rows=4 keys=65536", 100, 4.0 * 65536 * 4 * 2,
          [&] { idx_topk(d_sc, n_keys, d_pos, 4, kTop, 65536, d_sel, d_top_scr, st); });
    bench("sdsa_attend_q8_1 rows=1 nk=2048 fp8", 100, 2048.0 * kv_row_bytes(KvFmt::Fp8),
          [&] { sdsa_attend_q8_1(d_q, ld_q, d_pos, d_sel, 1, kHeads, kTop, scale, cache, n_keys, d_att_scr, d_q8, st); });
    bench("sdsa_attend_q8_1 rows=4 nk=2048 fp8", 100, 4.0 * 2048.0 * kv_row_bytes(KvFmt::Fp8),
          [&] { sdsa_attend_q8_1(d_q, ld_q, d_pos, d_sel, 4, kHeads, kTop, scale, cache, n_keys, d_att_scr, d_q8, st); });
    bench("sdsa_attend rows=128 nk=2048 fp8", 50, 128.0 * 2048.0 * kv_row_bytes(KvFmt::Fp8),
          [&] { sdsa_attend(d_q, ld_q, d_pos, d_sel, 128, kHeads, kTop, scale, cache, n_keys, d_att_scr, d_out, st); });
    bench("sdsa_attend_rows rows=128 nk=2048 fp8", 50, 128.0 * 2048.0 * kv_row_bytes(KvFmt::Fp8),
          [&] { sdsa_attend_rows(d_q, ld_q, d_pos, d_sel, 128, kHeads, kTop, scale, cache, d_out, st); });
    cache.fmt = KvFmt::Nvfp4;
    bench("sdsa_attend_rows rows=128 nk=2048 nvfp4", 50, 128.0 * 2048.0 * kv_row_bytes(cache.fmt),
          [&] { sdsa_attend_rows(d_q, ld_q, d_pos, d_sel, 128, kHeads, kTop, scale, cache, d_out, st); });

    for (void* p : {(void*) cache.kv, (void*) cache.idx, (void*) d_q, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                    (void*) d_pos, (void*) d_pos8k, (void*) d_sel, d_top_scr, d_att_scr, (void*) d_out, d_q8})
        cudaFree(p);
}

void test_idx_scores_topk_tiled_parity(cudaStream_t st, bool do_bench) {
    constexpr int kH = 4, kTop = 2048, kR = 33, kBR = 512, kMax = 200000;
    constexpr size_t kPooled = 6544;
    constexpr int64_t kScoreCap = (int64_t) 1 << 24;
    std::mt19937 g(911);
    std::vector<uint8_t> packed((size_t) kMax * kIdxRowBytes);
    for (int64_t k = 0; k < kMax; ++k) {
        uint8_t* row = packed.data() + (size_t) k * kIdxRowBytes;
        for (int d = 0; d < kIdxDim; ++d) { uint8_t c = (uint8_t) g(); row[d] = (c & 0x7F) == 0x7F ? (c ^ 1) : c; }
        const float s = std::ldexp(1.0f, (int) (g() % 8) - 4);
        std::memcpy(row + kIdxDim, &s, 4);
    }
    std::vector<uint8_t> q8_h((size_t) kBR * kH * kIdxDim);
    for (uint8_t& c : q8_h) { c = (uint8_t) g(); if ((c & 0x7F) == 0x7F) c ^= 1; }
    SdsaCache c_pk{nullptr, dev(packed), KvFmt::Fp8, 0}, c_pl{nullptr, nullptr, KvFmt::Fp8, kPooled};
    ck(cudaMalloc(&c_pl.idx, kMax * kPooled), "malloc pooled keys");
    ck(cudaMemcpy2D(c_pl.idx, kPooled, packed.data(), kIdxRowBytes, kIdxRowBytes, kMax, cudaMemcpyHostToDevice),
       "copy pooled keys");
    uint8_t* d_q8 = dev(q8_h);
    float *d_qw = dev(rnd((size_t) kBR * kH, 0.1f, 1.f, 912)), *d_sc = zeros<float>(kScoreCap);
    int32_t *d_ref = zeros<int32_t>((size_t) kR * kTop), *d_got = zeros<int32_t>((size_t) kBR * kTop);
    void* d_scr = zeros<uint8_t>(idx_topk_scratch_bytes(kBR, kTop, kMax));
    for (const int64_t kb : {16385, 65536, 131072, 200000}) {
        std::vector<int32_t> pos_h((size_t) kR);
        for (int r = 0; r < kR; ++r)
            pos_h[(size_t) r] = r == 0 ? 1500 : (r == 1 ? (int32_t) (kb / 2) : (int32_t) (kb - 1 - (r - 2) * 3));
        int32_t* d_pos = dev(pos_h);
        for (int mode = 0; mode < 2; ++mode) {
            const SdsaCache& c = mode == 0 ? c_pk : c_pl;
            ck(cudaMemsetAsync(d_ref, 0, (size_t) kR * kTop * 4, st), "zero ref");
            idx_scores_e4m3(d_q8, d_qw, d_pos, kR, kH, kTop, c, kb, d_sc, kb, st);
            idx_topk(d_sc, kb, d_pos, kR, kTop, kb, d_ref, d_scr, st);
            ck(cudaStreamSynchronize(st), "idx_scores+topk ref");
            const auto ref = host(d_ref, (size_t) kR * kTop);
            for (const int mg : {1, 4, 8}) {
                const int64_t scap = (int64_t) kR * mg * 8192;
                ck(cudaMemsetAsync(d_got, 0, (size_t) kR * kTop * 4, st), "zero got");
                idx_scores_topk_e4m3(d_q8, d_qw, d_pos, kR, kH, kTop, c, kb, d_sc, scap, d_got, d_scr, st);
                ck(cudaStreamSynchronize(st), "idx_scores_topk_e4m3");
                char msg[128];
                std::snprintf(msg, sizeof(msg), "idx_scores_topk_e4m3 kb=%lld strided=%d max_g=%d bit-exact",
                              (long long) kb, mode, mg);
                expect(host(d_got, (size_t) kR * kTop) == ref, msg);
            }
        }
        cudaFree(d_pos);
    }
    std::vector<int32_t> bpos_h(kBR);
    std::iota(bpos_h.begin(), bpos_h.end(), kMax - kBR);
    auto* d_pos = dev(bpos_h);
    auto* codes = zeros<uint8_t>((size_t) (kMax + kIdxScoreChunkKeys) * kIdxRowBytes);
    const auto gather = [&](int n) {
        auto* scales = reinterpret_cast<float*>(codes + (size_t) n * kIdxDim);
        idx_gather_keys_e4m3(c_pl.idx, kPooled, 0, n, codes, scales, st, d_pos + kBR - 1);
        return IdxPlanarKeys{codes, scales, 0, n};
    };
    const auto run = [&](IdxPlanarKeys planar, int64_t cap) {
        idx_scores_topk_e4m3(d_q8, d_qw, d_pos, kBR, kH, kTop, c_pl, kMax, d_sc, cap, d_got, d_scr, st, planar);
    };
    constexpr int64_t parity_cap = (int64_t) kBR * 3 * kIdxScoreChunkKeys;
    run({}, parity_cap);
    ck(cudaStreamSynchronize(st), "pooled top-k");
    const auto ref = host(d_got, (size_t) kBR * kTop);
    constexpr int tail_keys = kMax - kBR + 1 - (kMax / kIdxScoreChunkKeys) * kIdxScoreChunkKeys;
    const auto tail_ref = host(d_sc, tail_keys);
    for (int n : {kMax + kIdxScoreChunkKeys, 131072}) {
        run(gather(n), parity_cap);
        ck(cudaStreamSynchronize(st), "planar top-k");
        const auto got = host(d_got, ref.size());
        expect(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(int32_t)) == 0,
               n >= kMax ? "full planar keys with padded bound: top-k bit-exact" : "planar prefix and strided tail: top-k bit-exact");
        if (n >= kMax)
            expect(std::memcmp(host(d_sc, tail_keys).data(), tail_ref.data(), tail_keys * sizeof(float)) == 0,
                   "full planar keys: last score tile bit-exact");
    }
    for (int mode = 0; mode < 6; ++mode) {
        constexpr int r = 9;
        const int n = mode == 0 ? 500000 : kMax;
        std::vector<uint8_t> keys((size_t) n * kIdxRowBytes, 0x38), queries(r * kH * kIdxDim, 0x38);
        for (int i = 0; i < n; ++i) {
            uint8_t* key = keys.data() + (size_t) i * kIdxRowBytes;
            if (mode < 2)
                for (int j = 0; j < kIdxDim; ++j) key[j] = g() % 0x7f;
            const float scale = mode == 2 ? 1.f + (i >= n - kTop) : mode == 3 ? 1.f :
                                mode == 4 ? (float) (i + 1) : mode == 5 ? (float) (n - i) : 1.f + (g() % 100);
            std::memcpy(key + kIdxDim, &scale, sizeof(scale));
        }
        auto* q = dev(queries);
        auto* pos = dev(std::vector<int32_t>(kBR, n - 1));
        const SdsaCache cache{nullptr, dev(keys), KvFmt::Fp8, 0};
        auto* scr = zeros<uint8_t>(idx_topk_scratch_bytes(do_bench ? kBR : r, kTop, n));
        idx_scores_e4m3(q, d_qw, pos, r, kH, kTop, cache, n, d_sc, n, st);
        idx_topk(d_sc, n, pos, r, kTop, n, d_ref, scr, st);
        idx_scores_topk_e4m3(q, d_qw, pos, r, kH, kTop, cache, n, d_sc, r * 8192, d_got, scr, st);
        ck(cudaStreamSynchronize(st), "adversarial tiled top-k");
        const auto got = host(d_got, r * kTop);
        expect(got == host(d_ref, r * kTop), "adversarial tiled top-k bit-exact");
        const char* labels[] = {"random_500k", "random_200k", "last_chunk", "ties", "increasing", "decreasing"};
        std::printf("TOPKHASH tiled_%-16s %016llx\n", labels[mode],
                    (unsigned long long) fnv64(reinterpret_cast<const float*>(got.data()), got.size()));
        if (do_bench && mode < 2) {
            const double ms = bench_ms(st, 3, 20, [&] {
                idx_scores_topk_e4m3(d_q8, d_qw, pos, kBR, kH, kTop, cache, n, d_sc, kScoreCap, d_got, scr, st);
            });
            std::printf("BENCH idx_scores_topk_e4m3 rows=512 depth=%d %.3f ms\n", n, ms);
        }
        cudaFree(q), cudaFree(pos), cudaFree((void*) cache.idx), cudaFree(scr);
    }
    for (void* p : {(void*) c_pk.idx, (void*) c_pl.idx, (void*) d_q8, (void*) d_qw, (void*) d_sc, (void*) d_ref,
                    (void*) d_got, d_scr, (void*) d_pos, (void*) codes}) cudaFree(p);
}

}  // namespace
int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    test_idx_scores_parity(st);
    test_idx_scores_depth(st, do_bench);
    test_idx_topk_parity(st);
    test_idx_topk_mixed_depth(st);
    test_idx_scores_topk_tiled_parity(st, do_bench);
    test_attend_and_q8_parity(st);
    test_store_prepare(st, do_bench);
    if (do_bench) {
        run_microbenches(st);
        bench_idx_topk_depth(st);
    }
    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    if (g_fail > 0) {
        std::printf("mistral5_sdsa_parity: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("mistral5_sdsa_parity: all passed\n");
    return 0;
}
