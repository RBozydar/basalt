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

// Pre-packed Q8_0 pair for 64 values (2 block_q8_0) per token: low 256 bits = block 2*ip, high 256 bits = 2*ip + 1.
struct alignas(64) TokPair512 {
    __m512i a;
    __m512i seed;
    __m512 d;
};

TokPair512* tok_buf() {
    alignas(64) static thread_local TokPair512 buf[kMaxT * kMaxN / 64];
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
inline void decode_pair(const block_mxfp4* x, const __m512i values, const __m512i m4b, const __m512i nibble,
                        __m512i& wu, __m512& ws) {
    const __m256i q0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x[0].qs));
    const __m256i q1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x[1].qs));
    const __m512i q = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    const __m512i codes = _mm512_and_si512(_mm512_srlv_epi32(q, nibble), m4b);
    wu = _mm512_shuffle_epi8(values, codes);
    const __m256 s0 = _mm256_set1_ps(kE8m0Lut.v[x[0].e]);
    const __m256 s1 = _mm256_set1_ps(kE8m0Lut.v[x[1].e]);
    ws = _mm512_insertf32x8(_mm512_castps256_ps512(s0), s1, 1);
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int npairs, TokPair512* tb) {
    const __m512i bias = _mm512_set1_epi8(12);
    const __m512i zero = _mm512_setzero_si512();
    for (int ip = 0; ip < npairs; ++ip) {
        TokPair512* dst_base = tb + (size_t) ip * NT;
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* yt = y[t] + 2 * ip;
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) yt[0].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) yt[1].qs);
            const __m512i a = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
            dst_base[t].a = a;
            dst_base[t].seed = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias, a));
            const __m256 d0 = _mm256_set1_ps(h2f(yt[0].d));
            const __m256 d1 = _mm256_set1_ps(h2f(yt[1].d));
            dst_base[t].d = _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
        }
    }
}

// R rows against NT tokens: res[k][t]. Up to 16 accumulators stay in ZMM registers (4x4 or 2x8).
template <int R, int NT>
inline void rows_dot(const block_mxfp4* const* w, int npairs, const TokPair512* tb, float (*res)[kMaxT]) {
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
        for (int t = 0; t < NT; ++t) {
            const __m512i a = tk[t].a;
            const __m512i seed = tk[t].seed;
            const __m512 d = tk[t].d;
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

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
             float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokPair512* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    if constexpr (NT <= 4) {
        float res[4][kMaxT];
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* w[4] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                       (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row),
                                       (const block_mxfp4*) (blob + (size_t) (r + 1) * gu_row),
                                       (const block_mxfp4*) (blob + up_off + (size_t) (r + 1) * gu_row)};
            rows_dot<4, NT>(w, npairs, tb, res);
            for (int t = 0; t < NT; ++t) {
                ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
                ff[t][r + 1] = swiglu(glu, res[2][t], res[3][t]);
            }
        }
        if (r < r1) {
            const block_mxfp4* w[2] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                       (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row)};
            rows_dot<2, NT>(w, npairs, tb, res);
            for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
        }
    } else {
        float res[2][kMaxT];
        for (int r = r0; r < r1; ++r) {
            const block_mxfp4* w[2] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                       (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row)};
            rows_dot<2, NT>(w, npairs, tb, res);
            for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
        }
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokPair512* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    int r = r0;
    if constexpr (NT <= 4) {
        float res[4][kMaxT];
        for (; r + 4 <= r1; r += 4) {
            const block_mxfp4* w[4] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 2) * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 3) * row_bytes)};
            rows_dot<4, NT>(w, npairs, tb, res);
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
            rows_dot<2, NT>(w, npairs, tb, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t];
                out[t][r + 1] = res[1][t];
            }
        }
        if (r < r1) {
            const block_mxfp4* w[1] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes)};
            rows_dot<1, NT>(w, npairs, tb, res);
            for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
        }
    } else {
        float res[2][kMaxT];
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* w[2] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
            rows_dot<2, NT>(w, npairs, tb, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t];
                out[t][r + 1] = res[1][t];
            }
        }
        if (r < r1) {
            const block_mxfp4* w[1] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes)};
            rows_dot<1, NT>(w, npairs, tb, res);
            for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
        }
    }
}

}  // namespace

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
