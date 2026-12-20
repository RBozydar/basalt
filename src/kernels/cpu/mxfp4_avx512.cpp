// src/kernels/cpu/mxfp4_avx512.cpp - MXFP4 expert rows against Q8_0 activations, several tokens at once, in 512-bit
// lanes (AVX-512 VNNI).
//
// Each pair of block_mxfp4 (64 values = 2 Q8_0 blocks) is decoded once into one 512-bit vector for all NT tokens
// using unsigned weights shifted by +12 (kvalues_mxfp4 + 12 in [0..24]) paired with a precomputed -12 * sum(y)
// four-wise seed per token block, avoiding per-token sign flips. Both 32-value blocks accumulate with one `vpdpbusd`
// and one `vfmadd231ps`. Low 256 bits hold ggml's `accum1`, high 256 bits hold `accum2`, and the final reduction folds
// them with the same `hsum_float_8(accum1 + accum2)` as `ggml_vec_dot_mxfp4_q8_0`, so every output float is bitwise
// identical to ggml's single-token dot.
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace basalt::kernels::cpu {
namespace {

// E8M0 half-scales as ggml's dot decodes them (GGML_CPU_E8M0_TO_FP32_HALF). Built at compile time so no static
// constructor runs in an AVX-512 translation unit before CPUID probing.
struct E8M0HalfLut {
    float v[256];
    constexpr E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = std::bit_cast<float>(bits);
        }
    }
};
constexpr E8M0HalfLut kE8m0Lut{};

// kvalues_mxfp4 + 12 in [0..24], repeated across all four 128-bit lanes for 512-bit vpshufb.
alignas(64) constexpr uint8_t kValuesU8[64] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Even 128-bit lanes extract low nibbles (shift 0), odd 128-bit lanes extract high nibbles (shift 4).
alignas(64) constexpr int32_t kNibbleShift[16] = {
    0, 0, 0, 0, 4, 4, 4, 4, 0, 0, 0, 0, 4, 4, 4, 4,
};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Pre-packed Q8_0 pair for 64 values (2 block_q8_0) per token: low 256 bits = even block, high 256 bits = odd block.
// Scales live in a separate compact float[2] array so the hot buffer fits in Zen 5's 48 KiB L1D cache at NT=4.
struct alignas(64) TokPair512 {
    __m512i a;
    __m512i seed;
};

struct SparsePlan {
    int n_even = 0;
    int n_odd = 0;
    uint16_t even_idx[kMaxN / (2 * QK_MXFP4)];
    uint16_t odd_idx[kMaxN / (2 * QK_MXFP4)];
    bool dense = false;
};

TokPair512* tok_buf() {
    alignas(64) static thread_local TokPair512 buf[kMaxT * kMaxN / 64];
    return buf;
}

float* tok_scales() {
    alignas(64) static thread_local float buf[2 * kMaxT * kMaxN / 64];
    return buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// One decoded pair of block_mxfp4 (64 values): unsigned weights shifted by +12 in [0..24] and 16-lane E8M0 half-scales.
inline void decode_blocks(const block_mxfp4* x0, const block_mxfp4* x1, const __m512i values, const __m512i m4b,
                          const __m512i nibble, __m512i& wu, __m512& ws) {
    const __m256i q0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x0->qs));
    const __m256i q1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x1->qs));
    const __m512i q = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    const __m512i codes = _mm512_and_si512(_mm512_srlv_epi32(q, nibble), m4b);
    wu = _mm512_shuffle_epi8(values, codes);
    const __m256 s0 = _mm256_set1_ps(kE8m0Lut.v[x0->e]);
    const __m256 s1 = _mm256_set1_ps(kE8m0Lut.v[x1->e]);
    ws = _mm512_insertf32x8(_mm512_castps256_ps512(s0), s1, 1);
}

inline void decode_pair(const block_mxfp4* x, const __m512i values, const __m512i m4b, const __m512i nibble,
                        __m512i& wu, __m512& ws) {
    decode_blocks(x, x + 1, values, m4b, nibble, wu, ws);
}

inline void decode_one(const block_mxfp4* x, const __m256i values, const __m256i m4b, const __m256i nibble,
                       __m256i& wu, __m256& ws) {
    const __m256i q = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x->qs));
    const __m256i codes = _mm256_and_si256(_mm256_srlv_epi32(q, nibble), m4b);
    wu = _mm256_shuffle_epi8(values, codes);
    ws = _mm256_set1_ps(kE8m0Lut.v[x->e]);
}

inline __m512 load_pair_d(const float* dp) {
    const __m256 d0 = _mm256_broadcast_ss(dp);
    const __m256 d1 = _mm256_broadcast_ss(dp + 1);
    return _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int npairs, TokPair512* tb, float* db) {
    const __m512i bias = _mm512_set1_epi8(12);
    const __m512i zero = _mm512_setzero_si512();
    for (int ip = 0; ip < npairs; ++ip) {
        TokPair512* dst_base = tb + (size_t) ip * NT;
        float* ds = db + (size_t) ip * NT * 2;
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* yt = y[t] + 2 * ip;
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) yt[0].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) yt[1].qs);
            const __m512i a = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
            dst_base[t].a = a;
            dst_base[t].seed = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias, a));
            ds[2 * t] = h2f(yt[0].d);
            ds[2 * t + 1] = h2f(yt[1].d);
        }
    }
}

// Builds compact ascending even/odd active block lists (skipping blocks where every token has d == +0.0f).
// Preserves ggml's exact accum1 (even) and accum2 (odd) addition order; falls back to dense if any d == -0.0f.
template <int NT>
inline void prep_tokens_sparse(const block_q8_0* const* y, int npairs, TokPair512* tb, float* db, SparsePlan& plan) {
    int ne = 0, no = 0;
    bool has_neg_zero = false;
    for (int ip = 0; ip < npairs; ++ip) {
        uint16_t any_e = 0, any_o = 0;
        for (int t = 0; t < NT; ++t) {
            const uint16_t de = y[t][2 * ip].d;
            const uint16_t do_ = y[t][2 * ip + 1].d;
            has_neg_zero |= (de == 0x8000u) || (do_ == 0x8000u);
            any_e |= de;
            any_o |= do_;
        }
        if (any_e) plan.even_idx[ne++] = (uint16_t) (2 * ip);
        if (any_o) plan.odd_idx[no++] = (uint16_t) (2 * ip + 1);
    }
    plan.n_even = ne;
    plan.n_odd = no;
    if (has_neg_zero || (ne == npairs && no == npairs)) {
        plan.dense = true;
        prep_tokens<NT>(y, npairs, tb, db);
        return;
    }
    plan.dense = false;
    if (ne == 0 && no == 0) return;

    const __m512i bias = _mm512_set1_epi8(12);
    const __m512i zero = _mm512_setzero_si512();
    const int n_both = ne < no ? ne : no;
    const int n_max = ne > no ? ne : no;
    for (int j = 0; j < n_both; ++j) {
        const int ie = plan.even_idx[j];
        const int io = plan.odd_idx[j];
        TokPair512* dst = tb + (size_t) j * NT;
        float* ds = db + (size_t) j * NT * 2;
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* ye = y[t] + ie;
            const block_q8_0* yo = y[t] + io;
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) ye->qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) yo->qs);
            const __m512i a = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
            dst[t].a = a;
            dst[t].seed = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias, a));
            ds[2 * t] = h2f(ye->d);
            ds[2 * t + 1] = h2f(yo->d);
        }
    }
    if (n_max > n_both) {
        const __m256i bias256 = _mm256_set1_epi8(12);
        const __m256i zero256 = _mm256_setzero_si256();
        const uint16_t* tail_idx = ne > no ? plan.even_idx : plan.odd_idx;
        for (int j = n_both; j < n_max; ++j) {
            const int ib = tail_idx[j];
            TokPair512* dst = tb + (size_t) j * NT;
            float* ds = db + (size_t) j * NT * 2;
            for (int t = 0; t < NT; ++t) {
                const block_q8_0* yb = y[t] + ib;
                const __m256i y0 = _mm256_loadu_si256((const __m256i*) yb->qs);
                const __m256i s0 = _mm256_sub_epi32(zero256, _mm256_dpbusd_epi32(zero256, bias256, y0));
                dst[t].a = _mm512_castsi256_si512(y0);
                dst[t].seed = _mm512_castsi256_si512(s0);
                ds[2 * t] = h2f(yb->d);
                ds[2 * t + 1] = 0.0f;
            }
        }
    }
}

// R rows against NT tokens: res[k][t]. Up to 16 accumulators stay in ZMM registers (8x1, 4x4, or 2x8).
template <int R, int NT>
inline void rows_dot(const block_mxfp4* const* w, int npairs, const TokPair512* tb, const float* db,
                     float (*res)[kMaxT]) {
    const __m512i values = _mm512_load_si512((const __m512i*) kValuesU8);
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __m512i nibble = _mm512_load_si512((const __m512i*) kNibbleShift);
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();

    for (int ip = 0; ip < npairs; ++ip) {
        __m512i wu[R];
        __m512 ws[R];
        for (int k = 0; k < R; ++k) decode_pair(w[k] + 2 * ip, values, m4b, nibble, wu[k], ws[k]);
        const TokPair512* tk = tb + (size_t) ip * NT;
        const float* ds = db + (size_t) ip * NT * 2;
        for (int t = 0; t < NT; ++t) {
            const __m512i a = tk[t].a;
            const __m512i seed = tk[t].seed;
            const __m512 d = load_pair_d(ds + 2 * t);
            for (int k = 0; k < R; ++k) {
                const __m512i p = _mm512_dpbusd_epi32(seed, wu[k], a);
                acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(d, ws[k]), _mm512_cvtepi32_ps(p), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t)
            res[k][t] = hsum8(_mm256_add_ps(_mm512_castps512_ps256(acc[k][t]), _mm512_extractf32x8_ps(acc[k][t], 1)));
}

template <int R, int NT>
inline void rows_dot_sparse(const block_mxfp4* const* w, const SparsePlan& plan, const TokPair512* tb, const float* db,
                            float (*res)[kMaxT]) {
    const __m512i values = _mm512_load_si512((const __m512i*) kValuesU8);
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __m512i nibble = _mm512_load_si512((const __m512i*) kNibbleShift);
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();

    const int n_both = plan.n_even < plan.n_odd ? plan.n_even : plan.n_odd;
    const int n_max = plan.n_even > plan.n_odd ? plan.n_even : plan.n_odd;
    for (int j = 0; j < n_both; ++j) {
        const int ie = plan.even_idx[j];
        const int io = plan.odd_idx[j];
        __m512i wu[R];
        __m512 ws[R];
        for (int k = 0; k < R; ++k) decode_blocks(w[k] + ie, w[k] + io, values, m4b, nibble, wu[k], ws[k]);
        const TokPair512* tk = tb + (size_t) j * NT;
        const float* ds = db + (size_t) j * NT * 2;
        for (int t = 0; t < NT; ++t) {
            const __m512i a = tk[t].a;
            const __m512i seed = tk[t].seed;
            const __m512 d = load_pair_d(ds + 2 * t);
            for (int k = 0; k < R; ++k) {
                const __m512i p = _mm512_dpbusd_epi32(seed, wu[k], a);
                acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(d, ws[k]), _mm512_cvtepi32_ps(p), acc[k][t]);
            }
        }
    }

    if (n_max > n_both) {
        const bool tail_even = plan.n_even > plan.n_odd;
        const uint16_t* tail_idx = tail_even ? plan.even_idx : plan.odd_idx;
        const __m256i values256 = _mm512_castsi512_si256(values);
        const __m256i m4b256 = _mm512_castsi512_si256(m4b);
        const __m256i nibble256 = _mm512_castsi512_si256(nibble);
        __m256 acc_t[R][NT];
        for (int k = 0; k < R; ++k)
            for (int t = 0; t < NT; ++t)
                acc_t[k][t] = tail_even ? _mm512_castps512_ps256(acc[k][t]) : _mm512_extractf32x8_ps(acc[k][t], 1);
        for (int j = n_both; j < n_max; ++j) {
            const int ib = tail_idx[j];
            __m256i wu[R];
            __m256 ws[R];
            for (int k = 0; k < R; ++k) decode_one(w[k] + ib, values256, m4b256, nibble256, wu[k], ws[k]);
            const TokPair512* tk = tb + (size_t) j * NT;
            const float* ds = db + (size_t) j * NT * 2;
            for (int t = 0; t < NT; ++t) {
                const __m256i a = _mm512_castsi512_si256(tk[t].a);
                const __m256i seed = _mm512_castsi512_si256(tk[t].seed);
                const __m256 d = _mm256_broadcast_ss(ds + 2 * t);
                for (int k = 0; k < R; ++k) {
                    const __m256i p = _mm256_dpbusd_epi32(seed, wu[k], a);
                    acc_t[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(d, ws[k]), _mm256_cvtepi32_ps(p), acc_t[k][t]);
                }
            }
        }
        for (int k = 0; k < R; ++k)
            for (int t = 0; t < NT; ++t) {
                const __m256 sum = tail_even ? _mm256_add_ps(acc_t[k][t], _mm512_extractf32x8_ps(acc[k][t], 1))
                                             : _mm256_add_ps(_mm512_castps512_ps256(acc[k][t]), acc_t[k][t]);
                res[k][t] = hsum8(sum);
            }
        return;
    }

    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t)
            res[k][t] = hsum8(_mm256_add_ps(_mm512_castps512_ps256(acc[k][t]), _mm512_extractf32x8_ps(acc[k][t], 1)));
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
             float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokPair512* tb = tok_buf();
    float* db = tok_scales();
    prep_tokens<NT>(y, npairs, tb, db);
    if constexpr (NT <= 4) {
        float res[4][kMaxT];
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* w[4] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                       (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row),
                                       (const block_mxfp4*) (blob + (size_t) (r + 1) * gu_row),
                                       (const block_mxfp4*) (blob + up_off + (size_t) (r + 1) * gu_row)};
            rows_dot<4, NT>(w, npairs, tb, db, res);
            for (int t = 0; t < NT; ++t) {
                ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
                ff[t][r + 1] = swiglu(glu, res[2][t], res[3][t]);
            }
        }
        if (r < r1) {
            const block_mxfp4* w[2] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                       (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row)};
            rows_dot<2, NT>(w, npairs, tb, db, res);
            for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
        }
    } else {
        float res[2][kMaxT];
        for (int r = r0; r < r1; ++r) {
            const block_mxfp4* w[2] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                       (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row)};
            rows_dot<2, NT>(w, npairs, tb, db, res);
            for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
        }
    }
}

template <int NT, bool Sparse>
void down_rows_exec(const uint8_t* w0, size_t row_bytes, int npairs, const SparsePlan& plan, const TokPair512* tb,
                    const float* db, float* const* out, int r0, int r1) {
    auto dot = [&](auto tag, const block_mxfp4* const* w, float (*res)[kMaxT]) {
        constexpr int R = decltype(tag)::value;
        if constexpr (Sparse) rows_dot_sparse<R, NT>(w, plan, tb, db, res);
        else rows_dot<R, NT>(w, npairs, tb, db, res);
    };
    int r = r0;
    if constexpr (NT <= 4) {
        float res[NT == 1 ? 8 : 4][kMaxT];
        if constexpr (NT == 1) {
            for (; r + 8 <= r1; r += 8) {
                const block_mxfp4* w[8] = {
                    (const block_mxfp4*) (w0 + (size_t) r * row_bytes),
                    (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
                    (const block_mxfp4*) (w0 + (size_t) (r + 2) * row_bytes),
                    (const block_mxfp4*) (w0 + (size_t) (r + 3) * row_bytes),
                    (const block_mxfp4*) (w0 + (size_t) (r + 4) * row_bytes),
                    (const block_mxfp4*) (w0 + (size_t) (r + 5) * row_bytes),
                    (const block_mxfp4*) (w0 + (size_t) (r + 6) * row_bytes),
                    (const block_mxfp4*) (w0 + (size_t) (r + 7) * row_bytes),
                };
                dot(std::integral_constant<int, 8>{}, w, res);
                for (int k = 0; k < 8; ++k) out[0][r + k] = res[k][0];
            }
        }
        for (; r + 4 <= r1; r += 4) {
            const block_mxfp4* w[4] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 2) * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 3) * row_bytes)};
            dot(std::integral_constant<int, 4>{}, w, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t];
                out[t][r + 1] = res[1][t];
                out[t][r + 2] = res[2][t];
                out[t][r + 3] = res[3][t];
            }
        }
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* w[2] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
            dot(std::integral_constant<int, 2>{}, w, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t];
                out[t][r + 1] = res[1][t];
            }
        }
        if (r < r1) {
            const block_mxfp4* w[1] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes)};
            dot(std::integral_constant<int, 1>{}, w, res);
            for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
        }
    } else {
        float res[2][kMaxT];
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* w[2] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
            dot(std::integral_constant<int, 2>{}, w, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t];
                out[t][r + 1] = res[1][t];
            }
        }
        if (r < r1) {
            const block_mxfp4* w[1] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes)};
            dot(std::integral_constant<int, 1>{}, w, res);
            for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
        }
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokPair512* tb = tok_buf();
    float* db = tok_scales();
    SparsePlan plan;
    prep_tokens_sparse<NT>(y, npairs, tb, db, plan);
    if (plan.dense) {
        down_rows_exec<NT, false>(w0, row_bytes, npairs, plan, tb, db, out, r0, r1);
    } else if (plan.n_even == 0 && plan.n_odd == 0) {
        for (int t = 0; t < NT; ++t) std::memset(out[t] + r0, 0, (size_t) (r1 - r0) * sizeof(float));
    } else {
        down_rows_exec<NT, true>(w0, row_bytes, npairs, plan, tb, db, out, r0, r1);
    }
}

}  // namespace

void quantize_q8_0_avx512(const float* x, void* dst, int64_t k) {
    block_q8_0* y = (block_q8_0*) dst;
    const int64_t nb = k / QK8_0;
    const __m256i zero256 = _mm256_setzero_si256();
    for (int64_t i = 0; i < nb; ++i, x += QK8_0) {
        const __m512 v0 = _mm512_loadu_ps(x);
        const __m512 v1 = _mm512_loadu_ps(x + 16);
        const float max_scalar = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
        if (max_scalar == 0.0f) {
            y[i].d = 0;
            _mm256_storeu_si256((__m256i*) y[i].qs, zero256);
            continue;
        }
        const float d = max_scalar / 127.f;
        y[i].d = (uint16_t) _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(d), 0));
        const __m512 mul = _mm512_set1_ps(127.f / max_scalar);
        const __m512i i0 = _mm512_cvt_roundps_epi32(_mm512_mul_ps(v0, mul),
                                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512i i1 = _mm512_cvt_roundps_epi32(_mm512_mul_ps(v1, mul),
                                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i*) y[i].qs, _mm512_cvtsepi32_epi8(i0));
        _mm_storeu_si128((__m128i*) (y[i].qs + 16), _mm512_cvtsepi32_epi8(i1));
    }
}

bool mxfp4_512_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            default: gu_rows<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
        }
    }
}

void mxfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, a, o, r0, r1); break;
            default: down_rows<8>(w, row_bytes, n, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
