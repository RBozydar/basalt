// Dense MXFP4, MXFP8 and BF16 tensor cores against FP64 host dots and single-column calls.
// --bench adds cold decode bandwidth and prompt TFLOPS.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace mmq = basalt::prefill::mmq;
using basalt::kernels::native_mmvq;
using basalt::kernels::native_mxfp4_mmvq;
using basalt::kernels::native_mxfp4_mmvq_relu2_q8_1;
using basalt::kernels::native_mxfp8_mmvq;
using basalt::kernels::native_mxfp8_mmvq_grouped;
using basalt::kernels::native_mxfp8_mmvq_pair;
using basalt::kernels::native_mxfp8_mmvq_relu2_q8_1;
using basalt::kernels::native_mxfp8_pack_planar;
using basalt::kernels::native_mxfp8_planar_mmvq;
using basalt::kernels::native_mxfp8_planar_mmvq_relu2_q8_1;
using basalt::kernels::native_quantize_q8_1;

int failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mmvq_mx_parity: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

double e4m3(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return NAN;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}
double ue8m0(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }
double bf16(uint16_t u) {
    const uint32_t b = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
double half_lo(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    __half_raw r;
    r.x = u;
    return (double) __half2float(__half(r));
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)), "malloc");
    if (!h.empty()) ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

// A matrix of `rows` x `cols` in type 46 (block_mxfp8 rows) or 30 (BF16 rows), and its exact values.
struct Matrix {
    int type, rows, cols;
    std::vector<uint8_t> bytes;
    std::vector<double> v;   // [rows][cols]
};
Matrix make_matrix(int type, int rows, int cols, uint32_t seed, bool edge = false) {
    Matrix m{type, rows, cols, {}, {}};
    std::mt19937 rng(seed);
    m.v.resize((size_t) rows * cols);
    if (type == 46) {
        const size_t rb = (size_t) cols / 128 * 132;
        m.bytes.resize(rb * rows);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < cols / 128; ++b) {
                uint8_t* blk = m.bytes.data() + r * rb + (size_t) b * 132;
                constexpr uint8_t scales[] = {0, 255, 127, 123};
                for (int s = 0; s < 4; ++s) blk[s] = edge ? scales[(r + b + s) & 3] : (uint8_t) (116 + rng() % 8);
                for (int k = 0; k < 128; ++k) {
                    uint8_t c = edge ? (uint8_t) (r * 13 + b * 7 + k) : (uint8_t) rng();
                    if ((c & 0x7F) == 0x7F) c = 0x38;
                    blk[4 + k] = c;
                    m.v[(size_t) r * cols + 128 * b + k] = e4m3(c) * ue8m0(blk[k / 32]);
                }
            }
    } else {
        std::normal_distribution<float> nd(0.0f, 0.02f);
        m.bytes.resize((size_t) rows * cols * 2);
        for (size_t i = 0; i < (size_t) rows * cols; ++i) {
            float f = nd(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t) (u >> 16);
            std::memcpy(m.bytes.data() + 2 * i, &b, 2);
            m.v[i] = bf16(b);
        }
    }
    return m;
}

// --------------------------------------------------------------------------- native_mmvq
__global__ void sweep_kernel(const uint4* p, size_t n, unsigned* sink) {
    uint4 a{};
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w;
    }
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x9E3779B9u) *sink = 1;
}

void* flush = nullptr;  // Shared by all cold_us instantiations.
// The time of one call with L2 cold (a 256 MiB buffer read before it: clean lines, none of the call's), the median of
// `reps`.
template <class F>
double cold_us(F&& call, cudaStream_t s, int reps = 15) {
    const size_t fb = (size_t) 256 << 20;
    if (!flush) {
        ck(cudaMalloc(&flush, fb + 16), "malloc flush");
        ck(cudaMemset(flush, 1, fb + 16), "flush fill");
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<double> t;
    for (int i = 0; i < reps + 2; ++i) {
        sweep_kernel<<<1024, 256, 0, s>>>((const uint4*) flush, fb / 16, (unsigned*) ((char*) flush + fb));
        cudaEventRecord(a, s);
        call();
        cudaEventRecord(b, s);
        ck(cudaEventSynchronize(b), "bench");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        if (i >= 2) t.push_back(1e3 * ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void native_case(const Matrix& m, int max_cols, bool bench, uint64_t frozen = 0, bool edge = false) {
    const int n_in = m.cols, n_out = m.rows;
    if (bench) max_cols = std::max(max_cols, 8);
    std::mt19937 rng(7 + n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) max_cols * n_in);
    // The frozen case uses exact binary fractions independent of the standard library's normal distribution.
    for (float& f : x) f = frozen ? (int(rng() % 2049) - 1024) * (1.0f / 512) : nd(rng);
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qrow * max_cols), "malloc q");
    float *d_y = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * max_cols), "malloc y");
    ck(cudaMalloc(&d_y1, sizeof(float) * (size_t) n_out), "malloc y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    if (edge) {
        std::vector<uint8_t> raw(qrow * max_cols);
        for (int c = 0; c < max_cols; ++c)
            for (int b = 0; b < n_in / 32; ++b) {
                uint8_t* blk = raw.data() + c * qrow + b * 36;
                blk[1] = 0x3c;  // fp16 1.0, full int8 range
                for (int k = 0; k < 32; ++k) blk[4 + k] = (uint8_t) (c * 53 + b * 32 + k - 128);
            }
        ck(cudaMemcpy(d_q, raw.data(), raw.size(), cudaMemcpyHostToDevice), "edge input");
    } else native_quantize_q8_1(d_x, d_q, n_in, max_cols, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> q = host((const uint8_t*) d_q, qrow * max_cols);
    // the activations' exact values
    std::vector<double> xv((size_t) max_cols * n_in);
    for (int c = 0; c < max_cols; ++c)
        for (int b = 0; b < n_in / 32; ++b) {
            const uint8_t* blk = q.data() + c * qrow + (size_t) b * 36;
            const double d = half_lo(blk);
            for (int k = 0; k < 32; ++k) xv[(size_t) c * n_in + 32 * b + k] = d * (int8_t) blk[4 + k];
        }
    const char* tn = edge ? "MXFP8 edge" : m.type == 46 ? "MXFP8" : "BF16";
    // single columns: the references
    std::vector<std::vector<float>> single(max_cols);
    double worst = 0.0, worst_abs = 0.0;
    for (int c = 0; c < max_cols; ++c) {
        native_mmvq(m.type, d_w, (const uint8_t*) d_q + c * qrow, d_y1, n_in, n_out, 1, s);
        single[c] = host(d_y1, n_out);
        for (int r = 0; r < n_out; ++r) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < n_in; ++k) {
                const double p = m.v[(size_t) r * n_in + k] * xv[(size_t) c * n_in + k];
                sum += p;
                mag += std::fabs(p);
            }
            const double diff = std::fabs((double) single[c][r] - sum);
            const double err = diff / std::max(mag, 1e-30);
            worst_abs = std::max(worst_abs, std::isfinite(single[c][r]) ? diff : 1e9);
            worst = std::max(worst, std::isfinite(single[c][r]) ? err : 1e9);
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "%s [%d x %d] vs exact, %d cols (abs %.2e, rel %.2e)", tn, n_out, n_in,
                  max_cols, worst_abs, worst);
    check(worst < std::ldexp(1.0, -20), what);
    if (frozen) {
        uint64_t hash = 14695981039346656037ULL;
        for (const auto& col : single) {
            for (float f : col) {
                uint32_t word;
                std::memcpy(&word, &f, sizeof word);
                hash = (hash ^ word) * 1099511628211ULL;
            }
        }
        std::snprintf(what, sizeof what, "%s [%d x %d]: frozen single-column output", tn, n_out, n_in);
        check(hash == frozen, what);
        // A dependent product may prefetch weights but must wait for fresh activations.
        for (int cols : {1, 4}) {
            if (cols > max_cols) continue;
            ck(cudaMemsetAsync(d_q, 0, qrow * cols, s), "clear input");
            const basalt::kernels::PdlScope scope(true, true);
            native_quantize_q8_1(d_x, d_q, n_in, cols, s);
            native_mmvq(m.type, d_w, d_q, d_y, n_in, n_out, cols, s);
            ck(cudaStreamSynchronize(s), "dependent product");
            const auto y = host(d_y, (size_t) n_out * cols);
            bool equal = true;
            for (int c = 0; c < cols; ++c)
                equal &= std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), sizeof(float) * n_out) == 0;
            std::snprintf(what, sizeof what, "%s [%d x %d]: producer and %d-column product", tn, n_out, n_in, cols);
            check(equal, what);
        }
    }
    bool same = true;
    for (int T : {2, 3, 4, 6, 8, 9, 16, 17, 20, 24, 25, 31, 33, 40}) {
        if (T > max_cols) continue;
        native_mmvq(m.type, d_w, d_q, d_y, n_in, n_out, T, s);
        const std::vector<float> y = host(d_y, (size_t) n_out * T);
        for (int c = 0; c < T && same; ++c) same = std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), 4 * n_out) == 0;
    }
    std::snprintf(what, sizeof what, "%s [%d x %d]: T-column calls bitwise equal to single-column calls", tn, n_out, n_in);
    check(same, what);
    if (m.type == 46) {
        uint8_t* d_wp = nullptr;
        ck(cudaMalloc(&d_wp, m.bytes.size()), "malloc wp");
        native_mxfp8_pack_planar(d_w, d_wp, n_in, n_out, s);
        bool psame = true;
        for (int T : {1, 2, 3, 4, 6, 8, 9, 16, 17, 20, 24, 25, 31, 33, 40}) {
            if (T > max_cols) continue;
            native_mxfp8_planar_mmvq(d_wp, d_q, d_y, n_in, n_out, T, s);
            const std::vector<float> y = host(d_y, (size_t) n_out * T);
            for (int c = 0; c < T && psame; ++c) psame = std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), 4 * n_out) == 0;
        }
        if (frozen) {
            for (int cols : {1, 4}) {
                if (cols > max_cols) continue;
                ck(cudaMemsetAsync(d_q, 0, qrow * cols, s), "clear planar input");
                const basalt::kernels::PdlScope scope(true, true);
                native_quantize_q8_1(d_x, d_q, n_in, cols, s);
                native_mxfp8_planar_mmvq(d_wp, d_q, d_y, n_in, n_out, cols, s);
                ck(cudaStreamSynchronize(s), "planar pdl");
                const auto y = host(d_y, (size_t) n_out * cols);
                for (int c = 0; c < cols; ++c) psame &= std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), 4 * n_out) == 0;
            }
        }
        cudaFree(d_wp);
        std::snprintf(what, sizeof what, "MXFP8 planar [%d x %d]: T<=%d bitwise equal to block_mxfp8", n_out, n_in, max_cols);
        check(psame, what);
    }
    if (m.type == 30) {
        // 8-byte-aligned (non-16-byte-aligned) pointer fallback must match 16-byte-aligned path bit for bit
        uint8_t* d_w8 = nullptr;
        ck(cudaMalloc(&d_w8, m.bytes.size() + 8), "malloc w8");
        ck(cudaMemcpy(d_w8 + 8, m.bytes.data(), m.bytes.size(), cudaMemcpyHostToDevice), "upload w8");
        bool align_same = true;
        for (int T : {1, 6, 9, 16, 33}) {
            if (T > max_cols) continue;
            native_mmvq(m.type, d_w8 + 8, d_q, d_y, n_in, n_out, T, s);
            const std::vector<float> y = host(d_y, (size_t) n_out * T);
            for (int c = 0; c < T && align_same; ++c)
                align_same = std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), 4 * n_out) == 0;
        }
        cudaFree(d_w8);
        std::snprintf(what, sizeof what, "BF16 [%d x %d]: 8-byte-aligned weights bitwise equal to 16-byte-aligned", n_out, n_in);
        check(align_same, what);
    }
    if (bench) {
        for (int T : {1, 6, 8}) {
            if (T > max_cols) continue;
            const double us = cold_us([&] { native_mmvq(m.type, d_w, d_q, d_y, n_in, n_out, T, s); }, s);
            std::printf("  bench %-5s [%6d x %5d] T=%d  %8.1f us  %7.1f GB/s of weights (L2 cold)\n", tn, n_out, n_in, T,
                        us, (double) m.bytes.size() / (us * 1e3));
        }
    }
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_q); cudaFree(d_y); cudaFree(d_y1);
    cudaStreamDestroy(s);
}

void pair_case(int n_out, int n_in, int max_cols, bool bench) {
    const Matrix m0 = make_matrix(46, n_out, n_in, 21 + n_out);
    const Matrix m1 = make_matrix(46, n_out, n_in, 31 + n_out);
    if (bench) max_cols = std::max(max_cols, 8);
    std::mt19937 rng(17 + n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) max_cols * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t *d_w0 = dev(m0.bytes), *d_w1 = dev(m1.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qrow * max_cols), "malloc q");
    float *d_y0 = nullptr, *d_y1 = nullptr, *d_r0 = nullptr, *d_r1 = nullptr;
    const size_t ybytes = sizeof(float) * (size_t) n_out * max_cols;
    ck(cudaMalloc(&d_y0, ybytes), "malloc y0");
    ck(cudaMalloc(&d_y1, ybytes), "malloc y1");
    ck(cudaMalloc(&d_r0, ybytes), "malloc r0");
    ck(cudaMalloc(&d_r1, ybytes), "malloc r1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_quantize_q8_1(d_x, d_q, n_in, max_cols, s);
    bool same = true;
    for (int T : {1, 2, 6, 8, 9, 16, 17, 32, 40}) {
        if (T > max_cols) continue;
        native_mmvq(46, d_w0, d_q, d_r0, n_in, n_out, T, s);
        native_mmvq(46, d_w1, d_q, d_r1, n_in, n_out, T, s);
        native_mxfp8_mmvq_pair(d_w0, d_w1, d_q, d_y0, d_y1, n_in, n_out, T, s);
        const size_t n = (size_t) n_out * T;
        const std::vector<float> r0 = host(d_r0, n), r1 = host(d_r1, n), y0 = host(d_y0, n), y1 = host(d_y1, n);
        same = same && std::memcmp(r0.data(), y0.data(), 4 * n) == 0 && std::memcmp(r1.data(), y1.data(), 4 * n) == 0;
    }
    char what[160];
    std::snprintf(what, sizeof what, "MXFP8 pair 2x[%d x %d] (T<=%d): bitwise equal to two native_mmvq calls", n_out,
                  n_in, max_cols);
    check(same, what);
    if (bench) {
        const double bytes = 2.0 * (double) m0.bytes.size();
        for (int T : {1, 6, 8}) {
            const double us_sep = cold_us(
                [&] {
                    native_mmvq(46, d_w0, d_q, d_r0, n_in, n_out, T, s);
                    native_mmvq(46, d_w1, d_q, d_r1, n_in, n_out, T, s);
                },
                s);
            const double us_pair = cold_us(
                [&] { native_mxfp8_mmvq_pair(d_w0, d_w1, d_q, d_y0, d_y1, n_in, n_out, T, s); }, s);
            std::printf("  bench PAIR  2x[%4d x %4d] T=%d  sep %6.1f us (%6.1f GB/s)  pair %6.1f us (%6.1f GB/s, %.2fx)\n",
                        n_out, n_in, T, us_sep, bytes / (us_sep * 1e3), us_pair, bytes / (us_pair * 1e3),
                        us_sep / us_pair);
        }
    }
    cudaFree(d_w0); cudaFree(d_w1); cudaFree(d_x); cudaFree(d_q);
    cudaFree(d_y0); cudaFree(d_y1); cudaFree(d_r0); cudaFree(d_r1);
    cudaStreamDestroy(s);
}

void grouped_case(int n_groups, int n_out, int n_in, int max_cols, bool bench) {
    if (bench) max_cols = std::max(max_cols, 16);
    const Matrix m = make_matrix(46, n_groups * n_out, n_in, 100 + n_groups * 17 + n_out);
    std::mt19937 rng(70 + n_in + n_groups);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int total_in = n_groups * n_in, total_out = n_groups * n_out;
    std::vector<float> x((size_t) max_cols * total_in);
    for (float& f : x) f = nd(rng);
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    const size_t qgrp = basalt::kernels::native_q8_1_bytes(n_in, 1);
    const size_t wgrp = m.bytes.size() / (size_t) n_groups;
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qgrp * (size_t) n_groups * max_cols), "malloc q");
    float *d_y = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) total_out * max_cols), "malloc y");
    ck(cudaMalloc(&d_y1, sizeof(float) * (size_t) n_out), "malloc y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_quantize_q8_1(d_x, d_q, total_in, max_cols, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> q = host((const uint8_t*) d_q, qgrp * (size_t) n_groups * max_cols);
    std::vector<double> xv((size_t) max_cols * total_in);
    for (int c = 0; c < max_cols; ++c)
        for (int b = 0; b < total_in / 32; ++b) {
            const uint8_t* blk = q.data() + ((size_t) c * n_groups * (n_in / 32) + b) * 36;
            const double d = half_lo(blk);
            for (int k = 0; k < 32; ++k) xv[(size_t) c * total_in + 32 * b + k] = d * (int8_t) blk[4 + k];
        }
    std::vector<std::vector<float>> single(max_cols, std::vector<float>(total_out));
    for (int c = 0; c < max_cols; ++c) {
        for (int g = 0; g < n_groups; ++g) {
            native_mmvq(46, d_w + (size_t) g * wgrp,
                        (const uint8_t*) d_q + ((size_t) c * n_groups + g) * qgrp, d_y1, n_in, n_out, 1, s);
            const auto yh = host(d_y1, n_out);
            std::copy(yh.begin(), yh.end(), single[c].begin() + (size_t) g * n_out);
        }
    }
    bool same = true;
    double ref_max_abs = 0.0, ref_max_rel = 0.0;
    double cpu_max_abs = 0.0, cpu_max_rel = 0.0;
    for (int T : {1, 2, 3, 6, 8, 9, 16, 17, 31, 32, 33, 40}) {
        if (T > max_cols) continue;
        native_mxfp8_mmvq_grouped(d_w, d_q, d_y, n_in, n_out, n_groups, T, s);
        const std::vector<float> y = host(d_y, (size_t) total_out * T);
        for (int c = 0; c < T; ++c) {
            const float* yc = y.data() + (size_t) c * total_out;
            if (std::memcmp(yc, single[c].data(), 4 * (size_t) total_out) != 0) same = false;
            for (int i = 0; i < total_out; ++i) {
                const double ad = std::fabs((double) yc[i] - (double) single[c][i]);
                ref_max_abs = std::max(ref_max_abs, ad);
                ref_max_rel = std::max(ref_max_rel, ad / std::max(std::fabs((double) single[c][i]), 1e-30));
            }
        }
        if (T == max_cols || (T == 8 && max_cols >= 8)) {
            const int row_step = std::max(1, n_out / 32);
            for (int c = 0; c < T; ++c)
                for (int g = 0; g < n_groups; ++g)
                    for (int r = 0; r < n_out; r += row_step) {
                        double sum = 0.0, mag = 0.0;
                        const size_t wrow = (size_t) (g * n_out + r) * n_in;
                        const size_t xoff = (size_t) c * total_in + (size_t) g * n_in;
                        for (int k = 0; k < n_in; ++k) {
                            const double p = m.v[wrow + k] * xv[xoff + k];
                            sum += p;
                            mag += std::fabs(p);
                        }
                        const float got = y[(size_t) c * total_out + (size_t) g * n_out + r];
                        const double ad = std::isfinite(got) ? std::fabs((double) got - sum) : 1e9;
                        cpu_max_abs = std::max(cpu_max_abs, ad);
                        cpu_max_rel = std::max(cpu_max_rel, ad / std::max(mag, 1e-30));
                    }
        }
    }
    char what[192];
    std::snprintf(what, sizeof what,
                  "MXFP8 grouped %dx[%d x %d]: bitwise vs single (max abs %.1e rel %.1e)",
                  n_groups, n_out, n_in, ref_max_abs, ref_max_rel);
    check(same, what);
    std::snprintf(what, sizeof what,
                  "MXFP8 grouped %dx[%d x %d] vs fp64 CPU (max abs %.2e, rel %.2e)",
                  n_groups, n_out, n_in, cpu_max_abs, cpu_max_rel);
    check(cpu_max_rel < std::ldexp(1.0, -20), what);
    if (bench) {
        for (int T : {1, 2, 4, 6, 8, 16}) {
            if (T > max_cols) continue;
            const double us_g = cold_us([&] {
                native_mxfp8_mmvq_grouped(d_w, d_q, d_y, n_in, n_out, n_groups, T, s);
            }, s);
            const double us_s = cold_us([&] {
                for (int c = 0; c < T; ++c)
                    for (int g = 0; g < n_groups; ++g)
                        native_mmvq(46, d_w + (size_t) g * wgrp,
                                    (const uint8_t*) d_q + ((size_t) c * n_groups + g) * qgrp,
                                    d_y + (size_t) c * total_out + (size_t) g * n_out, n_in, n_out, 1, s);
            }, s);
            std::printf("  bench MXFP8 grouped %dx[%4d x %4d] T=%2d  %6.1f us (%6.1f GB/s) vs fallback %6.1f us (%6.1f GB/s, %.2fx)\n",
                        n_groups, n_out, n_in, T, us_g, (double) m.bytes.size() / (us_g * 1e3),
                        us_s, (double) m.bytes.size() / (us_s * 1e3), us_s / us_g);
        }
    }
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_q); cudaFree(d_y); cudaFree(d_y1);
    cudaStreamDestroy(s);
}

// --------------------------------------------------------------------------- prefill::mmq 46
size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * cols + 15) & ~(size_t) 15; }

void mmq_case(int rows, int cols, int T, bool bench) {
    const Matrix m = make_matrix(46, rows, cols, 11 + rows);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * cols);
    for (float& f : x) f = nd(rng);
    std::vector<int32_t> ident(T), rev(T), bounds{0, T};
    for (int i = 0; i < T; ++i) ident[i] = i, rev[i] = T - 1 - i;
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    int32_t *d_ident = dev(ident), *d_rev = dev(rev), *d_bounds = dev(bounds);
    const size_t qb = mmq::q8_bytes(T, cols);
    void *d_q = nullptr, *d_q2 = nullptr;
    ck(cudaMalloc(&d_q, qb), "malloc q");
    ck(cudaMalloc(&d_q2, qb), "malloc q2");
    float* d_y = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) T * rows), "malloc y");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    char what[160];
    check(mmq::supported(46) && mmq::fits(46, rows) && qb >= basalt::prefill::mxfp8::act_bytes(T, cols),
          "mmq: MXFP8 supported, fits, q8 buffers hold its planes");
    mmq::quantize(d_x, nullptr, d_q, 46, cols, cols, T, s);
    mmq::quantize(d_x, d_rev, d_q2, 46, cols, cols, T, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> act = host((const uint8_t*) d_q, basalt::prefill::mxfp8::act_bytes(T, cols));
    const std::vector<uint8_t> act2 = host((const uint8_t*) d_q2, basalt::prefill::mxfp8::act_bytes(T, cols));
    const uint8_t* sc = act.data() + scale_off(T, cols);
    const uint8_t* sc2 = act2.data() + scale_off(T, cols);
    bool mapped = true;
    for (int r = 0; r < T && mapped; ++r)
        mapped = std::memcmp(act2.data() + (size_t) r * cols, act.data() + (size_t) rev[r] * cols, cols) == 0 &&
                 std::memcmp(sc2 + (size_t) r * (cols / 32), sc + (size_t) rev[r] * (cols / 32), cols / 32) == 0;
    check(mapped, "mmq quantize: row r of the planes is row ids[r] of x");
    mmq::Context ctx;
    mmq::Product p;
    p.w = d_w; p.type = 46; p.w_rows = rows; p.w_cols = cols; p.expert_bytes = m.bytes.size();
    p.n = 1; p.xq = d_q; p.bounds = d_bounds; p.ids = d_ident; p.total_rows = T; p.max_rows = T;
    p.dst = d_y; p.ld_dst = rows;
    ctx.run(p, s);
    ck(cudaStreamSynchronize(s), "run");
    const std::vector<float> y = host(d_y, (size_t) T * rows);
    double worst = 0.0;
    for (int t = 0; t < T; t += std::max(1, T / 37))
        for (int r = 0; r < rows; r += 7) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < cols; ++k) {
                const double a = e4m3(act[(size_t) t * cols + k]) * ue8m0(sc[(size_t) t * (cols / 32) + k / 32]);
                const double pr = m.v[(size_t) r * cols + k] * a;
                sum += pr;
                mag += std::fabs(pr);
            }
            const double v = y[(size_t) t * rows + r];
            worst = std::max(worst, std::isfinite(v) ? std::fabs(v - sum) / std::max(mag, 1e-30) : 1e9);
        }
    // fp32 accumulation once per 128-value K step of the GEMM: cols / 128 roundings of at most 2^-24 of the running sum
    const double tol = (cols / 128 + 1) * std::ldexp(1.0, -23);
    std::snprintf(what, sizeof what, "mmq MXFP8 [%d x %d] x %d rows vs exact sums over its planes (worst %.2e, bound %.1e)",
                  rows, cols, T, worst, tol);
    check(worst < tol, what);
    // the clamped SwiGLU's planes: gate/up [T][2 cols] -> h [T][cols]
    std::vector<float> gu((size_t) T * 2 * cols);
    for (float& f : gu) f = 4.0f * nd(rng);
    float* d_gu = dev(gu);
    const float limit = 10.0f;
    mmq::swiglu_clamped_quantize(d_gu, nullptr, d_q, 46, T, cols, limit, s);
    ck(cudaStreamSynchronize(s), "swiglu");
    const std::vector<uint8_t> hs = host((const uint8_t*) d_q, basalt::prefill::mxfp8::act_bytes(T, cols));
    double hw = 0.0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < cols; ++k) {
            const double g = std::min<double>(gu[(size_t) t * 2 * cols + k], limit);
            const double u = std::clamp<double>(gu[(size_t) t * 2 * cols + cols + k], -limit, limit);
            const double h = g / (1.0 + std::exp(-g)) * u;
            const double sb = ue8m0(hs[scale_off(T, cols) + (size_t) t * (cols / 32) + k / 32]);
            const double got = e4m3(hs[(size_t) t * cols + k]) * sb;
            hw = std::max(hw, std::fabs(got - h) / (std::fabs(h) * 0.0625 + sb * std::ldexp(1.0, -9) + 1e-30));
        }
    std::snprintf(what, sizeof what, "mmq MXFP8 clamped SwiGLU planes within E4M3 rounding of h (worst %.2f of it)", hw);
    check(hw <= 1.0001, what);
    // Planar prefill::mxfp8::run parity vs block_mxfp8 (custom kernel, plus cuBLASLt when rows >= 512 && T >= 512).
    if (rows % 128 == 0 && cols % 128 == 0) {
        namespace pmx = basalt::prefill::mxfp8;
        uint8_t* d_wp = nullptr;
        float *d_yp = nullptr, *d_yb = nullptr;
        int32_t* d_blk = nullptr;
        ck(cudaMalloc(&d_wp, m.bytes.size()), "malloc wp");
        ck(cudaMalloc(&d_yp, sizeof(float) * (size_t) T * rows), "malloc yp");
        ck(cudaMalloc(&d_yb, sizeof(float) * (size_t) T * rows), "malloc yb");
        ck(cudaMalloc(&d_blk, 8), "malloc blk");
        native_mxfp8_pack_planar(d_w, d_wp, cols, rows, s);
        mmq::quantize(d_x, nullptr, d_q, 46, cols, cols, T, s);
        pmx::plan_blocks(d_bounds, 1, d_blk, s);
        pmx::Product pb{};
        pb.base = d_w; pb.w_rows = rows; pb.w_cols = cols; pb.n = 1; pb.act = d_q; pb.act_rows = T;
        pb.bounds = d_bounds; pb.blk_off = d_blk; pb.blocks = pmx::max_blocks(T, 1); pb.dst = d_yb; pb.ld_dst = rows;
        pmx::Product pp = pb;
        pp.base = d_wp; pp.dst = d_yp; pp.w_planar = true;
        pmx::run(pb, s); pmx::run(pp, s);
        ck(cudaStreamSynchronize(s), "planar prefill custom");
        std::snprintf(what, sizeof what, "prefill::mxfp8 planar [%d x %d] x %d custom kernel bitwise vs block", rows, cols, T);
        check(host(d_yb, (size_t) T * rows) == host(d_yp, (size_t) T * rows), what);
        if (rows >= 512 && T >= 512) {
            const size_t sb_b = pmx::dense_lt_scratch_bytes(rows, cols, T, false);
            const size_t sb_p = pmx::dense_lt_scratch_bytes(rows, cols, T, true);
            void *scr_b = nullptr, *scr_p = nullptr;
            ck(cudaMalloc(&scr_b, sb_b), "malloc lt_b"); ck(cudaMalloc(&scr_p, sb_p), "malloc lt_p");
            pb.lt_scratch = scr_b; pb.lt_scratch_bytes = sb_b;
            pp.lt_scratch = scr_p; pp.lt_scratch_bytes = sb_p;
            const bool ran_b = pmx::try_run_dense_lt(pb, s), ran_p = pmx::try_run_dense_lt(pp, s);
            ck(cudaStreamSynchronize(s), "planar prefill lt");
            const bool ok_lt = (ran_b == ran_p) && (!ran_b || host(d_yb, (size_t) T * rows) == host(d_yp, (size_t) T * rows));
            pmx::invalidate_dense_lt_cache(scr_b); pmx::invalidate_dense_lt_cache(scr_p);
            cudaFree(scr_b); cudaFree(scr_p);
            if (!ran_b && !ran_p) std::printf("  prefill::mxfp8 planar [%d x %d] x %d cuBLASLt zero-copy SKIP\n", rows, cols, T);
            else {
                std::snprintf(what, sizeof what, "prefill::mxfp8 planar [%d x %d] x %d cuBLASLt zero-copy bitwise vs block", rows, cols, T);
                check(ok_lt, what);
            }
        }
        cudaFree(d_wp); cudaFree(d_yp); cudaFree(d_yb); cudaFree(d_blk);
    }
    if (bench) {
        mmq::quantize(d_x, nullptr, d_q, 46, cols, cols, T, s);
        const double sec = 1e-6 * cold_us([&] { ctx.run(p, s); }, s, 9);
        std::printf("  bench mmq MXFP8 [%6d x %5d] x %5d rows  %8.1f us  %6.1f TFLOPS\n", rows, cols, T, sec * 1e6,
                    2.0 * T * rows * cols / sec / 1e12);
    }
    cudaFree(d_gu); cudaFree(d_w); cudaFree(d_x); cudaFree(d_ident); cudaFree(d_rev);
    cudaFree(d_bounds); cudaFree(d_q); cudaFree(d_q2); cudaFree(d_y);
    cudaStreamDestroy(s);
}

void capture_case() {
    const int n_out = 512, n_in = 5120, T = 6;
    const Matrix m0 = make_matrix(46, n_out, n_in, 41), m1 = make_matrix(46, n_out, n_in, 42);
    std::mt19937 rng(43);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t *d_w0 = dev(m0.bytes), *d_w1 = dev(m1.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1), n = (size_t) n_out * T, ybytes = sizeof(float) * n;
    void* d_q = nullptr;
    float *d_r0 = nullptr, *d_r1 = nullptr, *d_y0 = nullptr, *d_p0 = nullptr, *d_p1 = nullptr;
    ck(cudaMalloc(&d_q, qrow * T), "malloc q");
    ck(cudaMalloc(&d_r0, ybytes), "malloc r0"); ck(cudaMalloc(&d_r1, ybytes), "malloc r1");
    ck(cudaMalloc(&d_y0, ybytes), "malloc y0"); ck(cudaMalloc(&d_p0, ybytes), "malloc p0"); ck(cudaMalloc(&d_p1, ybytes), "malloc p1");
    cudaStream_t st = nullptr, br = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream st");
    ck(cudaStreamCreateWithFlags(&br, cudaStreamNonBlocking), "stream br");
    ck(cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming), "event ev0");
    ck(cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming), "event ev1");
    native_quantize_q8_1(d_x, d_q, n_in, T, st);
    ck(cudaStreamSynchronize(st), "quantize");

    const struct { cudaStreamCaptureMode mode; const char* name; } modes[] = {
        {cudaStreamCaptureModeGlobal, "Global"}, {cudaStreamCaptureModeThreadLocal, "ThreadLocal"}, {cudaStreamCaptureModeRelaxed, "Relaxed"},
    };
    std::vector<std::vector<float>> cap_y0(3), cap_p0(3), cap_p1(3);
    std::vector<std::string> cap_notes(3);
    for (size_t mi = 0; mi < 3; ++mi) {
        ck(cudaMemsetAsync(d_y0, 0, ybytes, st), "zero y0");
        ck(cudaMemsetAsync(d_p0, 0, ybytes, st), "zero p0");
        ck(cudaMemsetAsync(d_p1, 0, ybytes, st), "zero p1");
        ck(cudaStreamSynchronize(st), "zero sync");
        std::string note;
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(st, modes[mi].mode) == cudaSuccess) {
            try {
                native_mmvq(46, d_w0, d_q, d_y0, n_in, n_out, T, st);
                if (cudaEventRecord(ev0, st) != cudaSuccess || cudaStreamWaitEvent(br, ev0, 0) != cudaSuccess)
                    throw std::runtime_error("fork event failed");
                native_mxfp8_mmvq_pair(d_w0, d_w1, d_q, d_p0, d_p1, n_in, n_out, T, br);
                if (cudaEventRecord(ev1, br) != cudaSuccess || cudaStreamWaitEvent(st, ev1, 0) != cudaSuccess)
                    throw std::runtime_error("join event failed");
                if (const cudaError_t ce = cudaStreamEndCapture(st, &g); ce != cudaSuccess) {
                    note = std::string("end capture: ") + cudaGetErrorString(ce);
                } else if (const cudaError_t ci = cudaGraphInstantiateWithFlags(&ge, g, 0); ci != cudaSuccess) {
                    note = std::string("instantiate: ") + cudaGetErrorString(ci);
                } else if (cudaGraphLaunch(ge, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                    note = std::string("replay: ") + cudaGetErrorString(cudaGetLastError());
                } else {
                    cap_y0[mi] = host(d_y0, n); cap_p0[mi] = host(d_p0, n); cap_p1[mi] = host(d_p1, n);
                }
            } catch (const std::exception& ex) {
                note = ex.what();
                cudaGraph_t junk = nullptr;
                (void) cudaStreamEndCapture(st, &junk);
                if (junk) cudaGraphDestroy(junk);
            }
        } else {
            note = std::string("begin capture: ") + cudaGetErrorString(cudaGetLastError());
        }
        if (ge) cudaGraphExecDestroy(ge);
        if (g) cudaGraphDestroy(g);
        (void) cudaGetLastError();
        cap_notes[mi] = note;
    }

    // Plain (non-capturing) reference after capture exercises the cudaStreamGetDevice path too.
    native_mmvq(46, d_w0, d_q, d_r0, n_in, n_out, T, st);
    native_mmvq(46, d_w1, d_q, d_r1, n_in, n_out, T, st);
    ck(cudaStreamSynchronize(st), "plain ref");
    const std::vector<float> r0 = host(d_r0, n), r1 = host(d_r1, n);

    for (size_t mi = 0; mi < 3; ++mi) {
        std::string note = cap_notes[mi];
        bool ok = note.empty() && std::memcmp(cap_y0[mi].data(), r0.data(), ybytes) == 0 &&
                  std::memcmp(cap_p0[mi].data(), r0.data(), ybytes) == 0 &&
                  std::memcmp(cap_p1[mi].data(), r1.data(), ybytes) == 0;
        if (note.empty() && !ok) note = "output mismatch";
        char what[160];
        if (note.empty()) std::snprintf(what, sizeof what, "MXFP8 graph capture (%s, direct + forked pair): bitwise equal", modes[mi].name);
        else std::snprintf(what, sizeof what, "MXFP8 graph capture (%s): %s", modes[mi].name, note.c_str());
        check(ok, what);
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaStreamDestroy(st); cudaStreamDestroy(br);
    cudaFree(d_w0); cudaFree(d_w1); cudaFree(d_x); cudaFree(d_q);
    cudaFree(d_r0); cudaFree(d_r1); cudaFree(d_y0); cudaFree(d_p0); cudaFree(d_p1);
}

__global__ void relu2_q8_1_ref_kernel(const float* x, uint8_t* __restrict__ yq, int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f);
    const float r = __fmul_rn(v, v);
    float amax = fabsf(r), sum = r;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    uint8_t* blk = yq + (i / 32) * 36;
    blk[4 + (i & 31)] = (uint8_t) basalt::kernels::q8_1_quant(r, d, amax);
    if ((i & 31) == 0) *reinterpret_cast<half2*>(blk) = basalt::kernels::q8_1_ds(d, sum);
}

void relu2_q8_1_case(int n_out, int n_in, uint32_t seed) {
    constexpr int kMax = 25;
    constexpr float cap = 16.0f;
    const Matrix m = make_matrix(46, n_out, n_in, seed);
    const Matrix md = make_matrix(46, n_in, n_out, seed + 50);
    std::mt19937 rng(seed + 101);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) kMax * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t *d_w = dev(m.bytes), *d_wd = dev(md.bytes), *d_wp = nullptr, *d_wdp = nullptr;
    ck(cudaMalloc(&d_wp, m.bytes.size()), "malloc wp"); ck(cudaMalloc(&d_wdp, md.bytes.size()), "malloc wdp");
    float* d_x = dev(x);
    const size_t xq_row = basalt::kernels::native_q8_1_bytes(n_in, 1);
    const size_t yq_row = basalt::kernels::native_q8_1_bytes(n_out, 1);
    void *d_xq = nullptr, *d_yq = nullptr, *d_yq_ref = nullptr;
    float *d_y = nullptr, *d_y1 = nullptr, *d_z = nullptr, *d_z_ref = nullptr;
    ck(cudaMalloc(&d_xq, xq_row * kMax), "malloc xq"); ck(cudaMalloc(&d_yq, yq_row * kMax), "malloc yq");
    ck(cudaMalloc(&d_yq_ref, yq_row * kMax), "malloc yq_ref");
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * kMax), "malloc y"); ck(cudaMalloc(&d_y1, sizeof(float) * (size_t) n_out), "malloc y1");
    ck(cudaMalloc(&d_z, sizeof(float) * (size_t) n_in * kMax), "malloc z"); ck(cudaMalloc(&d_z_ref, sizeof(float) * (size_t) n_in * kMax), "malloc z_ref");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_mxfp8_pack_planar(d_w, d_wp, n_in, n_out, s);
    native_mxfp8_pack_planar(d_wd, d_wdp, n_out, n_in, s);
    native_quantize_q8_1(d_x, d_xq, n_in, kMax, s);
    ck(cudaStreamSynchronize(s), "quantize");
    std::vector<std::vector<float>> single(kMax);
    for (int c = 0; c < kMax; ++c) {
        native_mxfp8_mmvq(d_w, (const uint8_t*) d_xq + c * xq_row, d_y1, n_in, n_out, 1, s);
        single[c] = host(d_y1, n_out);
    }
    bool ct3_same = true, relu2_same = true, pdl_direct_same = true, pdl_graph_same = true, planar_same = true;
    for (int M : {1, 4, 8, 16, 17, 20, 24, 25}) {
        native_mxfp8_mmvq(d_w, d_xq, d_y, n_in, n_out, M, s);
        if (M >= 17) {
            const auto y = host(d_y, (size_t) n_out * M);
            for (int c = 0; c < M && ct3_same; ++c)
                ct3_same = std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), sizeof(float) * n_out) == 0;
        }
        const int64_t total = (int64_t) n_out * M;
        relu2_q8_1_ref_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(d_y, (uint8_t*) d_yq_ref, total, cap);
        ck(cudaMemsetAsync(d_yq, 0xA5, yq_row * M, s), "poison yq");
        native_mxfp8_mmvq_relu2_q8_1(d_w, d_xq, d_yq, n_in, n_out, M, cap, s);
        const auto ref = host((const uint8_t*) d_yq_ref, yq_row * M);
        relu2_same &= (host((const uint8_t*) d_yq, yq_row * M) == ref);
        ck(cudaMemsetAsync(d_yq, 0xA5, yq_row * M, s), "poison planar yq");
        native_mxfp8_planar_mmvq_relu2_q8_1(d_wp, d_xq, d_yq, n_in, n_out, M, cap, s);
        planar_same &= (host((const uint8_t*) d_yq, yq_row * M) == ref);
        if (M == 1 || M == 4 || M == 16 || M == 24) {
            const size_t zn = (size_t) n_in * M, zb = sizeof(float) * zn;
            native_mxfp8_mmvq(d_wd, d_yq_ref, d_z_ref, n_out, n_in, M, s);
            const auto zref = host(d_z_ref, zn);
            auto poison = [&] {
                ck(cudaMemsetAsync(d_xq, 0xA5, xq_row * M, s), "poison xq");
                ck(cudaMemsetAsync(d_yq, 0xA5, yq_row * M, s), "poison yq");
                ck(cudaMemsetAsync(d_z, 0xA5, zb, s), "poison z");
            };
            auto run_chain = [&](bool planar, bool& dir_ok, bool& gr_ok) {
                auto chain = [&] {
                    const basalt::kernels::PdlScope scope(true, true);
                    native_quantize_q8_1(d_x, d_xq, n_in, M, s);
                    if (planar) {
                        native_mxfp8_planar_mmvq_relu2_q8_1(d_wp, d_xq, d_yq, n_in, n_out, M, cap, s);
                        native_mxfp8_planar_mmvq(d_wdp, d_yq, d_z, n_out, n_in, M, s);
                    } else {
                        native_mxfp8_mmvq_relu2_q8_1(d_w, d_xq, d_yq, n_in, n_out, M, cap, s);
                        native_mxfp8_mmvq(d_wd, d_yq, d_z, n_out, n_in, M, s);
                    }
                };
                poison(); chain(); ck(cudaStreamSynchronize(s), "pdl direct");
                dir_ok &= (host((const uint8_t*) d_yq, yq_row * M) == ref) && (std::memcmp(host(d_z, zn).data(), zref.data(), zb) == 0);
                cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "pdl begin");
                chain();
                ck(cudaStreamEndCapture(s, &g), "pdl end");
                ck(cudaGraphInstantiateWithFlags(&ge, g, 0), "pdl inst");
                for (int rep = 0; rep < 2; ++rep) {
                    poison(); ck(cudaGraphLaunch(ge, s), "pdl launch"); ck(cudaStreamSynchronize(s), "pdl sync");
                    gr_ok &= (host((const uint8_t*) d_yq, yq_row * M) == ref) && (std::memcmp(host(d_z, zn).data(), zref.data(), zb) == 0);
                }
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
            };
            run_chain(false, pdl_direct_same, pdl_graph_same);
            run_chain(true, planar_same, planar_same);
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "MXFP8 [%d x %d] CT=3 (M=17,20,24,25) bitwise equal to T=1", n_out, n_in);
    check(ct3_same, what);
    std::snprintf(what, sizeof what, "MXFP8 relu2_q8_1 [%d x %d] (M=1..25) bitwise vs mmvq+relu2_q8_1", n_out, n_in);
    check(relu2_same, what);
    std::snprintf(what, sizeof what, "MXFP8 planar relu2_q8_1 + PDL chain [%d x %d]->[%d x %d] bitwise", n_out, n_in, n_in, n_out);
    check(planar_same, what);
    std::snprintf(what, sizeof what, "MXFP8 PDL chain [%d x %d]->[%d x %d] (M=1,4,16,24) direct/graph", n_out, n_in, n_in, n_out);
    check(pdl_direct_same && pdl_graph_same, what);
    cudaFree(d_w); cudaFree(d_wd); cudaFree(d_wp); cudaFree(d_wdp); cudaFree(d_x);
    cudaFree(d_xq); cudaFree(d_yq); cudaFree(d_yq_ref); cudaFree(d_y); cudaFree(d_y1); cudaFree(d_z); cudaFree(d_z_ref);
    cudaStreamDestroy(s);
}

// Dyadic inputs keep even the longest partial sums exact in FP32, so the FP64
// reference can be passed straight to the independent epilogue for byte parity.
void mx4_case(int rows, int K, bool bench, bool edge = false) {
    constexpr int cols = 28;
    constexpr int val[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    constexpr int scales[] = {0, 1, 127, 254, 255};
    const int padded = (rows + 31) / 32 * 32, nb = K / 32;
    std::mt19937 rng(39 + rows);
    std::vector<uint8_t> w((size_t) rows * nb * 17), q(cols * nb * 36);
    std::vector<double> x(cols * K);
    for (int c = 0; c < cols; ++c) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* a = q.data() + (c * nb + b) * 36;
            a[1] = edge ? 0x34 : (rng() & 1 ? 0x20 : 0x24);  // 1/4 or 1/128, 1/64
            for (int j = 0; j < 32; ++j) {
                a[4 + j] = edge ? 1 : (uint8_t) (int(rng() % 25) - 12);
                x[c * K + b * 32 + j] = half_lo(a) * (int8_t) a[4 + j];
            }
        }
    }
    std::vector<float> ref(cols * padded);
    std::vector<double> row(K);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = w.data() + (r * nb + b) * 17;
            p[0] = edge ? scales[r % 5] : 120 + rng() % 3;
            const bool nan_scale = (p[0] == 255);
            for (int j = 0; j < 16; ++j) {
                const uint8_t pair = p[1 + j] = edge ? (b == r % 4 && j == 0) : rng();
                row[b * 32 + j] = nan_scale ? 0.0 : std::ldexp(double(val[pair & 15]), p[0] - 128);
                row[b * 32 + j + 16] = nan_scale ? 0.0 : std::ldexp(double(val[pair >> 4]), p[0] - 128);
            }
        }
        for (int c = 0; c < cols; ++c) {
            double dot = 0;
            for (int j = 0; j < K; ++j) dot += row[j] * x[c * K + j];
            ref[c * padded + r] = (float) dot;
        }
    }
    auto *dw = dev(w), *dx = dev(q);
    auto *dr = dev(ref), *dy = dev(std::vector<float>(cols * rows));
    const int stride = padded / 32 * 36;
    auto *dq = dev(std::vector<uint8_t>(cols * stride)), *expected = dev(std::vector<uint8_t>(cols * stride));
    relu2_q8_1_ref_kernel<<<(cols * padded + 255) / 256, 256>>>(dr, expected, cols * padded, 16.0f);
    const auto bytes = host(expected, cols * stride);
    bool same = true;
    for (int c = 0; c < cols; ++c) {
        const auto* col = dx + c * nb * 36;
        native_mxfp4_mmvq(dw, col, dy, K, rows, 1, nullptr);
        native_mxfp4_mmvq_relu2_q8_1(dw, col, dq, K, rows, 1, 16.0f, nullptr);
        same &= !std::memcmp(host(dy, rows).data(), ref.data() + c * padded, rows * 4);
        same &= !std::memcmp(host(dq, stride).data(), bytes.data() + c * stride, stride);
    }
    for (int n : {1, 2, 4, 8, 16, 28}) {
        auto plain = [&] { native_mxfp4_mmvq(dw, dx, dy, K, rows, n, nullptr); };
        auto fused = [&] { native_mxfp4_mmvq_relu2_q8_1(dw, dx, dq, K, rows, n, 16.0f, nullptr); };
        ck(cudaMemset(dy, 0xa5, n * rows * 4), "poison mx4 output");
        ck(cudaMemset(dq, 0xa5, n * stride), "poison mx4 q8");
        plain(); fused();
        const auto y = host(dy, n * rows);
        for (int c = 0; c < n; ++c) same &= !std::memcmp(y.data() + c * rows, ref.data() + c * padded, rows * 4);
        same &= !std::memcmp(host(dq, n * stride).data(), bytes.data(), n * stride);
        if (bench) {
            const double a = cold_us(plain, nullptr), b = cold_us(fused, nullptr);
            std::printf("  bench MXFP4 [%d x %d] T=%d %.1f us %.1f GB/s, fused %.1f us %.1f GB/s\n",
                        rows, K, n, a, w.size() / (a * 1e3), b, w.size() / (b * 1e3));
        }
    }
    check(same, "MXFP4 [" + std::to_string(rows) + " x " + std::to_string(K) + "] FP64 0 ULP and fused bytes");
    cudaFree(dw); cudaFree(dx); cudaFree(dr); cudaFree(dy); cudaFree(dq); cudaFree(expected);
}

void bench_mxfp8_decode(int n_out, int n_in, bool fused_relu2) {
    constexpr int kMax = 28;
    const Matrix m = make_matrix(46, n_out, n_in, 200 + (uint32_t) n_out + (uint32_t) n_in);
    std::mt19937 rng(300 + n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) kMax * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t *d_w = dev(m.bytes), *d_wp = nullptr;
    ck(cudaMalloc(&d_wp, m.bytes.size()), "malloc bwp");
    float* d_x = dev(x);
    void *d_xq = nullptr, *d_yq = nullptr;
    float* d_y = nullptr;
    ck(cudaMalloc(&d_xq, basalt::kernels::native_q8_1_bytes(n_in, kMax)), "malloc bxq");
    ck(cudaMalloc(&d_yq, basalt::kernels::native_q8_1_bytes(n_out, kMax)), "malloc byq");
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * kMax), "malloc by");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "bstream");
    native_mxfp8_pack_planar(d_w, d_wp, n_in, n_out, s);
    native_quantize_q8_1(d_x, d_xq, n_in, kMax, s);
    ck(cudaStreamSynchronize(s), "bquant");
    for (int T : {1, 2, 4, 8, 16, 24, 28}) {
        const double us_b = cold_us([&] {
            if (fused_relu2) native_mxfp8_mmvq_relu2_q8_1(d_w, d_xq, d_yq, n_in, n_out, T, 16.0f, s);
            else native_mxfp8_mmvq(d_w, d_xq, d_y, n_in, n_out, T, s);
        }, s);
        const double us_p = cold_us([&] {
            if (fused_relu2) native_mxfp8_planar_mmvq_relu2_q8_1(d_wp, d_xq, d_yq, n_in, n_out, T, 16.0f, s);
            else native_mxfp8_planar_mmvq(d_wp, d_xq, d_y, n_in, n_out, T, s);
        }, s);
        const double b = (double) m.bytes.size();
        std::printf("  bench %-5s [%6d x %5d] T=%2d  blk %6.1f us (%6.1f GB/s)  plnr %6.1f us (%6.1f GB/s, %.2fx)\n",
                    fused_relu2 ? "RELU2" : "MXFP8", n_out, n_in, T, us_b, b / (us_b * 1e3), us_p, b / (us_p * 1e3), us_b / us_p);
    }
    cudaFree(d_w); cudaFree(d_wp); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_yq); cudaFree(d_y);
    cudaStreamDestroy(s);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mmvq_mx_parity: no GPU\n");
        return 77;
    }
    std::printf("native_mmvq MXFP4 / MXFP8 / BF16 (tensor cores, Q8_1 activations)\n");
    capture_case();
    // DeepSeek-V4.1's projections: q_a [1280 x 5120], kv [512 x 5120], sh_down [5120 x 2304], q_b [32768 x 1280],
    // o_b [5120 x 8192], and multi-wave long-K [6144 x 5120] covering 8/16/32-warp and 8/16-row dispatches.
    native_case(make_matrix(46, 64, 4096, 314, true), 6, false, 0, true);  // UE8M0 edges and full int8 range
    mx4_case(48, 128, false, true);
    for (int rows : {3072, 12288, 18432, 4096}) mx4_case(rows, 3072, bench);
    mx4_case(3072, 12288, bench);
    // Mistral 5 Nano's shared up projection. Nine columns also exercise the general two-tile loop.
    native_case(make_matrix(46, 4096, 3072, 16), 9, false, 0xbd55a2ab3fcffc45ULL);
    // The mixer output and the two down projections. K=4096 switches row tiles after four columns.
    native_case(make_matrix(46, 3072, 1536, 15), 9, false, 0x88ee3991b5bb9a72ULL);
    native_case(make_matrix(46, 3072, 4096, 17), 9, false, 0x28cd5b5d19cbc9c3ULL);
    native_case(make_matrix(46, 3072, 12288, 20), 9, false, 0x4e87363ef64baf9dULL);
    native_case(make_matrix(46, 512, 3072, 28), 25, false);      // Mistral 5 sdsa_idx_q
    native_case(make_matrix(46, 1280, 5120, 1), 40, bench);
    native_case(make_matrix(46, 512, 5120, 2), 17, bench);
    native_case(make_matrix(46, 5120, 2304, 11), 17, bench);     // 16-warp single-wave path with non-multiple-of-16 nb tail
    native_case(make_matrix(46, 6144, 5120, 12), 17, false);     // 16-warp multi-wave long-K path (nb >= 160)
    native_case(make_matrix(46, 4096, 1280, 3), 17, bench);
    native_case(make_matrix(46, 256, 4224, 8), 17, false);       // 32-warp / 8-row path with non-multiple-of-32 block tail
    native_case(make_matrix(30, 1024, 5120, 4), 33, bench);
    native_case(make_matrix(30, 128, 160, 9), 17, false);        // short-K BF16 (nb < 128)
    native_case(make_matrix(30, 256, 4192, 10), 17, false);      // 32-warp BF16 with non-multiple-of-32 block tail
    pair_case(2304, 5120, 40, bench);                             // shared-expert gate + up (16-warp CT<=2, 8-warp CT=4)
    pair_case(512, 256, 33, false);                               // 8-warp pair path across CT=1,2,4
    grouped_case(3, 64, 256, 40, false);
    grouped_case(8, 1024, 4096, 33, bench);
    relu2_q8_1_case(4096, 3072, 26);   // Width == 3072, CT=1/2/3 + grid.y tiling
    relu2_q8_1_case(256, 4096, 27);    // Width == 0, CT=1/2/3 + grid.y tiling
    if (bench) {
        native_case(make_matrix(46, 32768, 1280, 5), 1, true);
        native_case(make_matrix(46, 5120, 8192, 6), 1, true);
        native_case(make_matrix(46, 25600, 6144, 13), 1, true);  // multi-wave long-K (engram_kv shape)
        native_case(make_matrix(30, 129280, 5120, 7), 1, true);   // the output head
        for (bool fused : {false, true}) {
            for (int rows : {3072, 4096, 12288, 18432}) bench_mxfp8_decode(rows, 3072, fused);
            bench_mxfp8_decode(3072, 12288, fused);
        }
        bench_mxfp8_decode(3072, 4096, false);
        bench_mxfp8_decode(3072, 1536, false);
        bench_mxfp8_decode(512, 3072, false);
    }
    std::printf("prefill::mmq MXFP8 (FP8 block-scaled tensor cores, MXFP8 activations)\n");
    mmq_case(1280, 5120, 512, false);
    mmq_case(512, 2304, 77, false);
    if (bench) {
        mmq_case(1280, 5120, 4096, true);
        mmq_case(5120, 8192, 4096, true);
        mmq_case(32768, 1280, 4096, true);
    }
    if (flush) cudaFree(flush);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
