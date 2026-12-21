// tests/kernels/moe_mxfp8_test.cpp - prefill::mxfp8 parity against double-precision CPU reference on real Inkling 2
// Mini expert shapes (E=2304, F=1152), the MXFP4-weight product (W4A8) against the same reference over its E2M1 codes,
// and --bench TOP/s (the MXFP4 product at Mistral 5 Nano's expert shapes too). Exit 77 without a GPU.
#include "basalt/prefill/moe_mxfp8.hpp"
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_mxfp8_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
double e4m3_d(uint8_t b) {
    int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return 0.0;
    double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + (double) m * 0.125, e - 7);
    return (b & 0x80) ? -v : v;
}
double ue8m0_d(uint8_t u) {
    if (u == 255) return 0.0;
    return std::ldexp(1.0, (int) u - 127);
}
double h2d(uint16_t u) {
    __half_raw r;
    r.x = u;
    return (double) __half2float(__half(r));
}
void fill_blocks(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    const size_t nblk = buf.size() / sizeof(block_mxfp8);
    auto* blk = reinterpret_cast<block_mxfp8*>(buf.data());
    for (size_t i = 0; i < nblk; ++i) {
        for (int s = 0; s < 4; ++s) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].d[s] = (uint8_t) (115 + (x % 6)); // 2^-12 .. 2^-7 (realistic weights)
        }
        for (int k = 0; k < 128; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            uint8_t b = (uint8_t) (x >> 24);
            if ((b & 0x7f) == 0x7f) b = 0x38;
            blk[i].qs[k] = b;
        }
    }
}
double e2m1_d(unsigned c) {
    static const double v[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}

// Random MXFP4 rows: `rows` x `cols` (cols a multiple of 32) of block_mxfp4.
void fill_mxfp4(uint8_t* dst, int64_t rows, int64_t cols, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    auto* blk = reinterpret_cast<block_mxfp4*>(dst);
    for (int64_t i = 0; i < rows * cols / 32; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        blk[i].e = (uint8_t) (118 + (x % 5));
        for (int k = 0; k < 16; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].qs[k] = (uint8_t) (x >> 32);
        }
    }
}

// The MXFP4-weight product: experts of [256 x C] with uneven counts around tile boundaries (0-row, 56-row
// warp_m=1 LiveMT=1 path, 96/97 block boundary, 191 just short of two full blocks and a tail past two blocks) gathered
// from 91 tokens and scattered, against double precision over the stored activation codes and E2M1 codes; and a row
// alone the same bits. The non-GATHER instantiation (ids = null, the down product's) runs the same pairs too.
int mxfp4_section(int C) {
    const int R = 256, tokens = 91;
    const int counts[] = {0, 56, 67, 96, 97, 191, 192, 193, 385, 271};
    const int n = (int) (sizeof(counts) / sizeof(counts[0]));
    int pairs = 0;
    for (int c : counts) pairs += c;
    const size_t mat = (size_t) R * (C / 32) * sizeof(block_mxfp4);
    const size_t stride = (mat + 15) / 16 * 16;
    std::vector<uint8_t> hw((size_t) n * stride, 0);
    for (int j = 0; j < n; ++j) fill_mxfp4(hw.data() + j * stride, R, C, 300 + j);
    // Exercise the reserved scale in every lane of a group on the first nonempty expert.
    auto* first = reinterpret_cast<block_mxfp4*>(hw.data() + stride);
    for (int r = 0; r < 4; ++r) first[r * (C / 32) + r].e = 255;
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * C);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb(n + 1, 0);
    for (int j = 0; j < n; ++j) hb[j + 1] = hb[j] + counts[j];
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }
    uint8_t* dw; float *dx, *dout; void* da; int32_t *db, *dids, *ddst, *dblk;
    ck(cudaMalloc(&dw, hw.size()), "malloc"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dx, hx.size() * 4), "malloc"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dout, (size_t) pairs * R * 4), "malloc");
    ck(cudaMalloc(&da, mx::act_bytes(tokens, C)), "malloc");
    ck(cudaMalloc(&db, (n + 1) * 4), "malloc"); ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dids, pairs * 4), "malloc"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&ddst, pairs * 4), "malloc"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dblk, (n + 1) * 4), "malloc");
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, C, C, da, nullptr);
    mx::Product p{};
    p.base = dw; p.stride = stride; p.w_rows = R; p.w_cols = C; p.n = n; p.act = da; p.act_rows = tokens;
    p.bounds = db; p.blk_off = dblk; p.blocks = mx::max_blocks_w4(pairs, n); p.ids = dids; p.dst_ids = ddst; p.dst = dout;
    p.ld_dst = R; p.w_mxfp4 = true;
    ck(cudaMemset(dout, 0xff, (size_t) pairs * R * 4), "memset");
    mx::run(p, nullptr);
    std::vector<uint8_t> ha(mx::act_bytes(tokens, C));
    std::vector<float> hout((size_t) pairs * R);
    ck(cudaMemcpy(ha.data(), da, ha.size(), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost), "copy");
    const size_t soff = ((size_t) tokens * C + 15) & ~(size_t) 15;
    double worst = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = hb[j]; i < hb[j + 1]; ++i)
            for (int r = 0; r < R; ++r) {
                const auto* wb = reinterpret_cast<const block_mxfp4*>(hw.data() + j * stride) + (size_t) r * (C / 32);
                double sum = 0.0;
                for (int b = 0; b < C / 32; ++b) {
                    double part = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const unsigned c = k < 16 ? wb[b].qs[k] & 15 : wb[b].qs[k - 16] >> 4;
                        part += e4m3_d(ha[(size_t) hids[i] * C + b * 32 + k]) * e2m1_d(c);
                    }
                    sum += part * ue8m0_d(ha[soff + (size_t) hids[i] * (C / 32) + b]) * ue8m0_d(wb[b].e);
                }
                const double got = hout[(size_t) hdst[i] * R + r];
                if (!std::isfinite(got)) worst = INFINITY;
                worst = std::max(worst, std::abs(got - sum) / std::max(1.0, std::abs(sum)));
            }
    // one pair alone: the last expert's first row through a one-row plan
    const int last = n - 1;
    std::vector<int32_t> one_b(n + 1, 0);
    one_b[n] = 1;
    ck(cudaMemcpy(db, one_b.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dids, hids.data() + hb[last], 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(ddst, hdst.data() + hb[last], 4, cudaMemcpyHostToDevice), "copy");
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    p.blocks = mx::max_blocks_w4(1, n);
    ck(cudaMemset(dout, 0, (size_t) pairs * R * 4), "memset");
    mx::run(p, nullptr);
    std::vector<float> alone(R);
    ck(cudaMemcpy(alone.data(), dout + (size_t) hdst[hb[last]] * R, R * 4, cudaMemcpyDeviceToHost), "copy");
    const bool same = std::memcmp(alone.data(), hout.data() + (size_t) hdst[hb[last]] * R, R * 4) == 0;
    std::printf("moe_mxfp8 MXFP4 weights: max_rel=%.3e, a pair alone %s\n", worst, same ? "the same bits" : "DIFFERS");

    // The squared-ReLU epilogue (cap 2: the clamp bites) into MXFP8 planes of the scattered rows, against the FP32
    // product's rows through the same relu2 and quantizer on the host (the host's tanhf may differ from the card's in
    // the last bit, so a code a step away is allowed at a few elements; the zero blocks and the scales of the rest match).
    const float cap = 2.0f;
    ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    void* dh;
    ck(cudaMalloc(&dh, mx::act_bytes(pairs, R)), "malloc");
    ck(cudaMemset(dh, 0xff, mx::act_bytes(pairs, R)), "memset");
    mx::Product f = p;
    f.blocks = mx::max_blocks_w4(pairs, n);
    f.dst = nullptr;
    f.relu2_act = dh;
    f.relu2_rows = pairs;
    f.relu2_cap = cap;
    mx::run(f, nullptr);
    std::vector<uint8_t> hh(mx::act_bytes(pairs, R));
    ck(cudaMemcpy(hh.data(), dh, hh.size(), cudaMemcpyDeviceToHost), "copy");
    const size_t hsoff = ((size_t) pairs * R + 15) & ~(size_t) 15;
    int64_t code_off = 0, code_far = 0, scale_off_n = 0;
    for (int i = 0; i < pairs; ++i)
        for (int b = 0; b < R / 32; ++b) {
            float v[32], amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float c = std::fmax(cap * std::tanh(hout[(size_t) i * R + b * 32 + k] / cap), 0.0f);
                v[k] = c * c;
                amax = std::fmax(amax, v[k]);
            }
            uint8_t sb = 0;
            float inv = 0.0f;
            if (amax > 0.0f) {
                uint32_t bits;
                const float ratio = amax * (1.0f / 448.0f);
                std::memcpy(&bits, &ratio, 4);
                int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                e = std::max(-127, std::min(127, e));
                sb = (uint8_t) (e + 127);
                const uint32_t ib = sb == 0 ? 0x7F000000u : (uint32_t) (254 - sb) << 23;
                std::memcpy(&inv, &ib, 4);
            }
            if (hh[hsoff + (size_t) i * (R / 32) + b] != sb) {   // amax across a power of two: the block's codes follow it
                ++scale_off_n;
                continue;
            }
            for (int k = 0; k < 32; ++k) {
                const uint8_t want = (uint8_t) __nv_cvt_float_to_fp8(v[k] * inv, __NV_SATFINITE, __NV_E4M3);
                const uint8_t got = hh[(size_t) i * R + b * 32 + k];
                if (got != want) (std::abs((int) got - (int) want) == 1 ? code_off : code_far)++;
            }
        }
    const int64_t n_codes = (int64_t) pairs * R;
    std::printf("moe_mxfp8 MXFP4 weights, squared-ReLU planes: %lld of %lld codes a step off, %lld further, %lld scales differ\n",
                (long long) code_off, (long long) n_codes, (long long) code_far, (long long) scale_off_n);
    const bool relu2_ok = code_far == 0 && code_off * 10000 <= n_codes && scale_off_n * 1000 <= (int64_t) pairs * (R / 32);
    // The non-GATHER instantiation (ids = null, the down product's): the same pair rows quantized into pair-indexed
    // activation planes, scattered to the same outputs, checked against double precision.
    void* da_n;
    ck(cudaMalloc(&da_n, mx::act_bytes(pairs, C)), "malloc");
    mx::quantize_rows(dx, dids, pairs, C, C, da_n, nullptr);
    std::vector<uint8_t> han(mx::act_bytes(pairs, C));
    ck(cudaMemcpy(han.data(), da_n, han.size(), cudaMemcpyDeviceToHost), "copy");
    p.act = da_n;
    p.act_rows = pairs;
    p.ids = nullptr;
    p.blocks = mx::max_blocks_w4(pairs, n);
    ck(cudaMemset(dout, 0xff, (size_t) pairs * R * 4), "memset");
    mx::run(p, nullptr);
    std::vector<float> houtn((size_t) pairs * R);
    ck(cudaMemcpy(houtn.data(), dout, houtn.size() * 4, cudaMemcpyDeviceToHost), "copy");
    const size_t nsoff = ((size_t) pairs * C + 15) & ~(size_t) 15;
    double worst_n = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = hb[j]; i < hb[j + 1]; ++i)
            for (int r = 0; r < R; ++r) {
                const auto* wb = reinterpret_cast<const block_mxfp4*>(hw.data() + j * stride) + (size_t) r * (C / 32);
                double sum = 0.0;
                for (int b = 0; b < C / 32; ++b) {
                    double part = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const unsigned c = k < 16 ? wb[b].qs[k] & 15 : wb[b].qs[k - 16] >> 4;
                        part += e4m3_d(han[(size_t) i * C + b * 32 + k]) * e2m1_d(c);
                    }
                    sum += part * ue8m0_d(han[nsoff + (size_t) i * (C / 32) + b]) * ue8m0_d(wb[b].e);
                }
                const double got = houtn[(size_t) hdst[i] * R + r];
                if (!std::isfinite(got)) worst_n = INFINITY;
                worst_n = std::max(worst_n, std::abs(got - sum) / std::max(1.0, std::abs(sum)));
            }
    std::printf("moe_mxfp8 MXFP4 weights, non-GATHER: max_rel=%.3e\n", worst_n);
    for (void* q : {(void*) dw, (void*) dx, (void*) dout, da, (void*) db, (void*) dids, (void*) ddst, (void*) dblk, dh, da_n}) cudaFree(q);
    return worst < 2e-5 && worst_n < 2e-5 && same && relu2_ok ? 0 : 1;
}

// The MXFP4 product at Mistral 5 Nano's shapes: 16,384 tokens x 10 experts over 512 experts, up [4096 x 768] and down
// [768 x 4096].
void mxfp4_bench() {
    const int n = 512, rows = 16384, pairs = rows * 10, L = 768, F = 4096;
    const size_t up = (size_t) F * (L / 32) * 17, dn = (size_t) L * (F / 32) * 17, stride = (up + dn + 15) / 16 * 16;
    uint8_t* dw;
    ck(cudaMalloc(&dw, (size_t) n * stride + 64), "malloc W4");
    ck(cudaMemset(dw, 0x78, (size_t) n * stride), "fill W4");
    void *dax, *dah;
    ck(cudaMalloc(&dax, mx::act_bytes(rows, L)), "malloc W4 input");
    ck(cudaMalloc(&dah, mx::act_bytes(pairs, F)), "malloc W4 hidden");
    ck(cudaMemset(dax, 0x70, mx::act_bytes(rows, L)), "fill W4 input");
    float* dout; ck(cudaMalloc(&dout, (size_t) pairs * L * 4), "malloc W4 output");
    std::vector<int32_t> hb(n + 1), hids(pairs);
    for (int j = 0; j <= n; ++j) hb[j] = (int) ((int64_t) j * pairs / n);
    std::vector<int32_t> scatter(pairs);
    for (int i = 0; i < pairs; ++i) {
        scatter[i] = (i % rows) * 10 + i / rows;
        hids[i] = scatter[i] / 10;
    }
    int32_t *db, *dids, *dblk, *ddst;
    ck(cudaMalloc(&ddst, pairs * 4), "malloc scatter");
    ck(cudaMemcpy(ddst, scatter.data(), pairs * 4, cudaMemcpyHostToDevice), "copy scatter");
    cudaMalloc(&db, (n + 1) * 4); cudaMalloc(&dids, pairs * 4); cudaMalloc(&dblk, (n + 1) * 4);
    cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice);
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    mx::Product u{};
    u.base = dw; u.stride = stride; u.w_rows = F; u.w_cols = L; u.n = n; u.act = dax; u.act_rows = rows; u.bounds = db;
    u.blk_off = dblk; u.blocks = mx::max_blocks_w4(pairs, n); u.ids = dids; u.w_mxfp4 = true;
    mx::Product d = u;
    d.w_off = up; d.w_rows = L; d.w_cols = F; d.act = dah; d.act_rows = pairs; d.ids = nullptr;
    d.ld_dst = L; d.dst = dout; d.dst_ids = ddst;
    u.relu2_act = dah; u.relu2_rows = pairs; u.relu2_cap = 2.0f;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (const mx::Product* pr : {&u, &d}) {
        mx::run(*pr, nullptr);
        ck(cudaEventRecord(a), "start W4");
        for (int i = 0; i < 10; ++i) mx::run(*pr, nullptr);
        ck(cudaEventRecord(b), "stop W4");
        ck(cudaEventSynchronize(b), "sync W4");
        float ms;
        ck(cudaEventElapsedTime(&ms, a, b), "time W4");
        const double time = ms / 10.0, ops = 2.0 * pairs * L * F;
        std::printf("mxfp4 %-4s %d tok x 10 of 512: %.1f us (%.1f TOP/s)\n",
                    pr == &u ? "up" : "down", rows, time * 1e3, ops / (time * 1e9));
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    for (void* q : {(void*) dw, dax, dah, (void*) dout, (void*) db, (void*) dids, (void*) dblk, (void*) ddst}) cudaFree(q);
}

struct DenseShape {
    const char* name;
    int N;
    int K;
    bool relu = false;
};

constexpr DenseShape kMistral5Dense[] = {
    {"gdp_in",   18432,  3072},
    {"gdp_out",   3072,  1536},
    {"sdsa_qkv",  4608,  3072},
    {"sdsa_out",  3072,  4096},
    {"ffn_up",   12288,  3072},
    {"ffn_down",  3072, 12288},
    {"shared_up", 4096,  3072, true},
    {"dense_up", 12288,  3072, true},
};

double dot_mxfp8_row(const uint8_t* ac, const uint8_t* as, const block_mxfp8* wb, int cols) {
    double sum = 0.0;
    for (int b = 0; b < cols / 128; ++b) {
        for (int sb = 0; sb < 4; ++sb) {
            const double d_a = ue8m0_d(as[b * 4 + sb]);
            const double d_w = ue8m0_d(wb[b].d[sb]);
            double part = 0.0;
            for (int k = 0; k < 32; ++k) part += e4m3_d(ac[b * 128 + sb * 32 + k]) * e4m3_d(wb[b].qs[sb * 32 + k]);
            sum += part * d_a * d_w;
        }
    }
    return sum;
}

// Include both sides of each 512- or 1024-row strip boundary and the batch tail.
std::vector<int> repeated_rows(int M) {
    std::vector<int> rows{0};
    for (int row : {511, 512, 1023, 1024})
        if (row < M - 1) rows.push_back(row);
    rows.push_back(M - 1);
    return rows;
}

template <typename Read>
bool check_dense_width(const DenseShape& shape, int M, std::vector<double>& first_row, Read read) {
    if (first_row.empty()) {
        first_row.resize(shape.N);
        for (int n = 0; n < shape.N; ++n) first_row[n] = read(0, n);
    }
    double max_abs = 0.0, max_rel = 0.0;
    for (int m : repeated_rows(M)) {
        for (int n = 0; n < shape.N; ++n) {
            const double ref = first_row[n], got = read(m, n);
            const double diff = std::isfinite(ref) && std::isfinite(got) ? std::abs(got - ref) : INFINITY;
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / (std::isfinite(ref) ? std::max(1.0, std::abs(ref)) : 1.0));
        }
    }
    std::printf("dense_lt %s width M=%d vs M=512: max_abs=%.3e max_rel=%.3e\n", shape.name, M, max_abs, max_rel);
    return shape.relu ? max_abs == 0.0 && max_rel == 0.0 : max_abs <= 2e-3 && max_rel <= 2e-5;
}

bool check_dense_graph(const mx::Product& p, const void* ref, const char* label) {
    const bool relu = p.relu2_act != nullptr;
    void* out = relu ? p.relu2_act : p.dst;
    const size_t bytes = relu ? mx::act_bytes(p.relu2_rows, p.w_rows) : (size_t) p.act_rows * p.ld_dst * sizeof(float);
    ck(cudaMemset(out, 0xff, bytes), "clear graph output");
    ck(cudaDeviceSynchronize(), "sync graph setup");
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create dense graph stream");
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin dense graph");
    mx::run(p, stream);
    ck(cudaStreamEndCapture(stream, &graph), "end dense graph");
    size_t nodes = 0;
    ck(cudaGraphGetNodes(graph, nullptr, &nodes), "count dense graph nodes");
    ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate dense graph");
    ck(cudaGraphLaunch(exec, stream), "replay dense graph");
    ck(cudaStreamSynchronize(stream), "sync dense graph replay");
    ck(cudaGetLastError(), "dense graph replay");
    std::vector<uint8_t> got(bytes), want(bytes);
    ck(cudaMemcpy(got.data(), out, bytes, cudaMemcpyDeviceToHost), "copy dense graph output");
    ck(cudaMemcpy(want.data(), ref, bytes, cudaMemcpyDeviceToHost), "copy dense custom output");
    ck(cudaGraphExecDestroy(exec), "destroy dense graph exec");
    ck(cudaGraphDestroy(graph), "destroy dense graph");
    ck(cudaStreamDestroy(stream), "destroy dense graph stream");
    const bool same = got == want;
    std::printf("dense_lt %s graph: nodes=%zu same=%d\n", label, nodes, same);
    return nodes == 1 && same;
}

// Compare every byte with the fused product, plus independent double dots for sampled complete scale groups.
bool check_relu2(const mx::Product& p, const void* ref, const block_mxfp8* w, const DenseShape& shape,
                 std::vector<double>& first_row) {
    const int M = (int) p.act_rows, N = (int) p.w_rows, K = (int) p.w_cols;
    const size_t codes = (size_t) M * N;
    std::vector<uint8_t> got(mx::act_bytes(M, N)), fused(got.size()), act(mx::act_bytes(M, K));
    ck(cudaMemcpy(got.data(), p.relu2_act, got.size(), cudaMemcpyDeviceToHost), "copy Lt planes");
    ck(cudaMemcpy(fused.data(), ref, got.size(), cudaMemcpyDeviceToHost), "copy fused planes");
    ck(cudaMemcpy(act.data(), p.act, act.size(), cudaMemcpyDeviceToHost), "copy inputs");
    size_t code_diff = 0, scale_diff = 0;
    double max_abs = 0, max_rel = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] == fused[i] && (i >= codes || got[codes + i / 32] == fused[codes + i / 32])) continue;
        if (i >= codes) { ++scale_diff; continue; }
        if (got[i] != fused[i]) ++code_diff;
        const double x = e4m3_d(got[i]) * ue8m0_d(got[codes + i / 32]);
        const double y = e4m3_d(fused[i]) * ue8m0_d(fused[codes + i / 32]);
        max_abs = std::max(max_abs, std::abs(x - y));
        max_rel = std::max(max_rel, std::abs(x - y) / std::max(1.0, std::abs(y)));
    }
    const double cap = p.relu2_cap;
    int cpu_codes = 0, cpu_scales = 0, far = 0;
    double cpu_abs = 0, cpu_rel = 0;
    std::vector<int> samples = repeated_rows(M);
    samples.insert(samples.end(), {1, M / 2 + 1, M - 2});
    for (int m : samples) {
        for (int n : {0, 128, N / 2, N - 32}) {
            double values[32], peak = 0;
            for (int k = 0; k < 32; ++k) {
                const double dot = dot_mxfp8_row(act.data() + (size_t) m * K,
                    act.data() + (size_t) M * K + m * (K / 32), w + (n + k) * (K / 128), K);
                const double y = std::max(0.0, cap * std::tanh(dot / cap));
                values[k] = y * y;
                peak = std::max(peak, values[k]);
            }
            const int sb = peak > 0 ? std::clamp(127 + (int) std::ceil(std::log2(peak / 448.0)), 0, 254) : 0;
            const size_t off = (size_t) m * N + n;
            if (got[codes + off / 32] != sb) ++cpu_scales;
            for (int k = 0; k < 32; ++k) {
                const uint8_t want = __nv_cvt_float_to_fp8((float) (values[k] / ue8m0_d(sb)), __NV_SATFINITE, __NV_E4M3);
                const uint8_t actual = got[off + k];
                if (want != actual) ++cpu_codes;
                if (std::abs((int) want - actual) > 1) ++far;
                const double x = e4m3_d(actual) * ue8m0_d(got[codes + off / 32]);
                const double y = e4m3_d(want) * ue8m0_d(sb);
                cpu_abs = std::max(cpu_abs, std::abs(x - y));
                cpu_rel = std::max(cpu_rel, std::abs(x - y) / std::max(1.0, std::abs(y)));
            }
        }
    }
    const bool width_ok = check_dense_width(shape, M, first_row, [&](int m, int n) {
        const size_t i = (size_t) m * N + n;
        return e4m3_d(got[i]) * ue8m0_d(got[codes + i / 32]);
    });
    std::printf("dense_lt %s relu2 M=%d: fused codes=%zu scales=%zu abs=%.3e rel=%.3e "
                "CPU codes=%d scales=%d abs=%.3e rel=%.3e\n", shape.name, M, code_diff, scale_diff,
                max_abs, max_rel, cpu_codes, cpu_scales, cpu_abs, cpu_rel);
    return width_ok && code_diff == 0 && scale_diff == 0 && cpu_scales == 0 && far == 0 && cpu_codes <= 2;
}

int dense_lt_case(const DenseShape& shape, int M, int ld_dst, uint64_t seed, bool test_cache,
                  std::vector<double>* first_row = nullptr) {
    const auto [label, N, K, relu] = shape;
    const size_t w_bytes = (size_t) N * (size_t) (K / 128) * sizeof(block_mxfp8);
    const size_t a_bytes = mx::act_bytes(M, K);
    const size_t lt_bytes = mx::dense_lt_scratch_bytes(N, K, M) +
        (relu ? (size_t) std::min(M, 1024) * N * sizeof(float) : 0);
    std::vector<uint8_t> hw(w_bytes);
    fill_blocks(hw, seed);
    // Exercise reserved 0xFF UE8M0 scale sanitization in the unpack kernel.
    auto* wblk = reinterpret_cast<block_mxfp8*>(hw.data());
    for (int s = 0; s < 4; ++s) wblk[(size_t) s * (K / 128)].d[s] = 255;

    std::mt19937 rng((unsigned) (seed * 131 + 17));
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) M * K);
    for (float& v : hx) v = nd(rng);

    if (relu) {
        std::fill_n(hx.begin() + K, K, 0.f);
        for (int m = 2; m < M; ++m)
            for (int k = 0; k < K; ++k) hx[m * K + k] *= std::ldexp(1.f, -(m % 6));
    }
    if (first_row)
        for (int m : repeated_rows(M))
            if (m != 0) std::copy_n(hx.begin(), K, hx.begin() + (size_t) m * K);
    uint8_t* dw = nullptr;
    float *dx = nullptr, *dout_ref = nullptr, *dout_lt = nullptr;
    void *da = nullptr, *d_lt = nullptr;
    int32_t *db = nullptr, *dblk = nullptr;
    const int32_t hb[2] = {0, M};
    ck(cudaMalloc(&dw, w_bytes), "malloc dw");
    ck(cudaMemcpy(dw, hw.data(), w_bytes, cudaMemcpyHostToDevice), "copy dw");
    ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "malloc dx");
    ck(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "copy dx");
    ck(cudaMalloc(&da, a_bytes), "malloc da");
    ck(cudaMalloc(&dout_ref, (size_t) M * ld_dst * sizeof(float)), "malloc dout_ref");
    ck(cudaMalloc(&dout_lt, (size_t) M * ld_dst * sizeof(float)), "malloc dout_lt");
    ck(cudaMalloc(&d_lt, lt_bytes), "malloc d_lt");
    ck(cudaMalloc(&db, 2 * sizeof(int32_t)), "malloc db");
    ck(cudaMalloc(&dblk, 2 * sizeof(int32_t)), "malloc dblk");
    ck(cudaMemcpy(db, hb, 2 * sizeof(int32_t), cudaMemcpyHostToDevice), "copy db");

    mx::plan_blocks(db, 1, dblk, nullptr);
    mx::quantize_tokens(dx, M, K, K, da, nullptr);

    mx::Product p{};
    p.base = dw;
    p.w_rows = N;
    p.w_cols = K;
    p.n = 1;
    p.act = da;
    p.act_rows = M;
    p.bounds = db;
    p.blk_off = dblk;
    p.blocks = mx::max_blocks(M, 1);
    if (relu) {
        p.relu2_act = dout_ref;
        p.relu2_cap = 8.0f;
        p.relu2_rows = M;
    } else {
        p.dst = dout_ref;
        p.ld_dst = ld_dst;
    }
    ck(cudaMemset(dout_ref, 0, (size_t) M * ld_dst * sizeof(float)), "memset ref");
    mx::run(p, nullptr);

    if (relu) p.relu2_act = dout_lt;
    else p.dst = dout_lt;
    p.lt_scratch = d_lt;
    p.lt_scratch_bytes = lt_bytes;
    ck(cudaMemset(dout_lt, 0xff, (size_t) M * ld_dst * sizeof(float)), "memset lt");
    const bool used_lt = mx::try_run_dense_lt(p, nullptr);
    ck(cudaDeviceSynchronize(), "dense_lt parity");
    auto cleanup = [&] {
        mx::invalidate_dense_lt_cache(d_lt);
        for (void* q : {(void*) dw, (void*) dx, da, (void*) dout_ref, (void*) dout_lt, d_lt, (void*) db, (void*) dblk})
            cudaFree(q);
    };
    if (!used_lt) {
        std::printf("Lt unavailable for %s M=%d\n", label, M);
        cleanup();
        return 1;
    }
    const bool test_graph = first_row && M == 512;
    if (relu) {
        const bool parity_ok = check_relu2(p, dout_ref, wblk, shape, *first_row);
        const bool graph_ok = !test_graph || check_dense_graph(p, dout_ref, label);
        cleanup();
        return parity_ok && graph_ok ? 0 : 1;
    }

    std::vector<float> href((size_t) M * ld_dst), hlt((size_t) M * ld_dst);
    std::vector<uint8_t> hax(a_bytes);
    ck(cudaMemcpy(href.data(), dout_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy href");
    ck(cudaMemcpy(hlt.data(), dout_lt, hlt.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy hlt");
    ck(cudaMemcpy(hax.data(), da, a_bytes, cudaMemcpyDeviceToHost), "copy hax");
    const bool width_ok = !first_row || check_dense_width(shape, M, *first_row, [&](int m, int n) {
        return hlt[(size_t) m * ld_dst + n];
    });

    double max_abs = 0.0, max_rel = 0.0;
    int non_finite = 0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const double r = href[(size_t) m * ld_dst + n];
            const double g = hlt[(size_t) m * ld_dst + n];
            if (!std::isfinite(r) || !std::isfinite(g)) {
                ++non_finite;
                continue;
            }
            const double diff = std::abs(g - r);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(1.0, std::abs(r)));
        }
    }

    const size_t soff = ((size_t) M * K + 15) & ~(size_t) 15;
    double cpu_rel = 0.0;
    const int m_step = std::max(1, M / 16);
    const int n_step = std::max(1, N / 32);
    for (int m = 0; m < M; m += m_step) {
        for (int n = 0; n < N; n += n_step) {
            const double ref = dot_mxfp8_row(hax.data() + (size_t) m * K, hax.data() + soff + (size_t) m * (K / 32),
                                             wblk + (size_t) n * (K / 128), K);
            const double g = hlt[(size_t) m * ld_dst + n];
            cpu_rel = std::max(cpu_rel, std::abs(g - ref) / std::max(1.0, std::abs(ref)));
        }
    }

    double cache_rel = 0.0;
    if (test_cache) {
        for (float& v : hx) v = nd(rng);
        ck(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "copy dx2");
        mx::quantize_tokens(dx, M, K, K, da, nullptr);
        p.dst = dout_ref;
        p.lt_scratch = nullptr;
        p.lt_scratch_bytes = 0;
        mx::run(p, nullptr);
        p.dst = dout_lt;
        p.lt_scratch = d_lt;
        p.lt_scratch_bytes = lt_bytes;
        if (!mx::try_run_dense_lt(p, nullptr)) { cleanup(); return 1; }
        ck(cudaDeviceSynchronize(), "dense_lt cache hit");
        ck(cudaMemcpy(href.data(), dout_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy href2");
        ck(cudaMemcpy(hlt.data(), dout_lt, hlt.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy hlt2");
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                const double r = href[(size_t) m * ld_dst + n];
                const double g = hlt[(size_t) m * ld_dst + n];
                if (!std::isfinite(g)) ++non_finite;
                else cache_rel = std::max(cache_rel, std::abs(g - r) / std::max(1.0, std::abs(r)));
            }
    }

    const double tol = 5e-5 * std::max(1.0, (double) K / 1536.0);
    std::printf("dense_lt %-10s %5dx%-5d M=%-4d ld=%-5d: max_abs=%.3e max_rel=%.3e cpu_rel=%.3e%s\n", label, N, K, M,
                ld_dst, max_abs, max_rel, cpu_rel, test_cache ? " (cache checked)" : "");
    const bool graph_ok = !test_graph || check_dense_graph(p, dout_ref, label);
    cleanup();
    return width_ok && graph_ok && non_finite == 0 && max_rel < tol && cpu_rel < tol && cache_rel < tol ? 0 : 1;
}

int dense_lt_parity_section() {
    uint64_t seed = 500;
    for (const DenseShape& s : kMistral5Dense) {
        const bool gdp_in = std::strcmp(s.name, "gdp_in") == 0;
        if (s.relu || gdp_in || std::strcmp(s.name, "ffn_down") == 0) {
            std::vector<double> first_row;
            for (int m : {512, 1024, 2048})
                if (dense_lt_case(s, m, s.N, seed, gdp_in && m == 1024, &first_row)) return 1;
        } else if (dense_lt_case(s, 512, s.N, seed, std::strcmp(s.name, "gdp_out") == 0)) {
            return 1;
        }
        ++seed;
    }
    return dense_lt_case({"unaligned", 3072, 1536}, 513, 3088, 777, false);
}

void dense_lt_bench() {
    const int M = 16384;
    size_t max_w = 0, max_a = 0, max_out = 0, max_lt = 0;
    for (const DenseShape& s : kMistral5Dense) {
        max_w = std::max(max_w, (size_t) s.N * (size_t) (s.K / 128) * sizeof(block_mxfp8));
        max_a = std::max(max_a, mx::act_bytes(M, s.K));
        max_out = std::max(max_out, (size_t) M * (size_t) s.N * sizeof(float));
        max_lt = std::max(max_lt, mx::dense_lt_scratch_bytes(s.N, s.K, M));
    }
    uint8_t* dw = nullptr;
    void *da = nullptr, *d_lt = nullptr;
    float* dout = nullptr;
    int32_t *db = nullptr, *dblk = nullptr;
    const int32_t hb[2] = {0, M};
    ck(cudaMalloc(&dw, max_w + 64), "malloc dw");
    ck(cudaMemset(dw, 0x70, max_w), "memset dw");
    ck(cudaMalloc(&da, max_a), "malloc da");
    ck(cudaMemset(da, 0x70, max_a), "memset da");
    ck(cudaMalloc(&dout, max_out), "malloc dout");
    ck(cudaMalloc(&d_lt, max_lt), "malloc d_lt");
    ck(cudaMalloc(&db, 2 * sizeof(int32_t)), "malloc db");
    ck(cudaMalloc(&dblk, 2 * sizeof(int32_t)), "malloc dblk");
    ck(cudaMemcpy(db, hb, 2 * sizeof(int32_t), cudaMemcpyHostToDevice), "copy db");
    mx::plan_blocks(db, 1, dblk, nullptr);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    constexpr int kIters = 10;
    for (const DenseShape& s : kMistral5Dense) {
        mx::Product p{};
        p.base = dw;
        p.w_rows = s.N;
        p.w_cols = s.K;
        p.n = 1;
        p.act = da;
        p.act_rows = M;
        p.bounds = db;
        p.blk_off = dblk;
        p.blocks = mx::max_blocks(M, 1);
        if (s.relu) {
            p.relu2_act = dout;
            p.relu2_rows = M;
            p.relu2_cap = 8.0f;
        } else {
            p.dst = dout;
            p.ld_dst = s.N;
        }

        const double ops = 2.0 * (double) M * (double) s.N * (double) s.K;
        mx::run(p, nullptr);
        cudaEventRecord(ev0);
        for (int i = 0; i < kIters; ++i) mx::run(p, nullptr);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms_kern = 0.0f;
        cudaEventElapsedTime(&ms_kern, ev0, ev1);
        ms_kern /= (float) kIters;

        p.lt_scratch = d_lt;
        p.lt_scratch_bytes = max_lt;
        mx::invalidate_dense_lt_cache(d_lt);
        int heuristic = -1;
        if (!mx::try_run_dense_lt(p, nullptr, &heuristic)) {
            std::printf("dense %s: Lt unavailable\n", s.name);
            continue;
        }
        ck(cudaDeviceSynchronize(), "warm Lt");
        auto run_lt = [&] {
            if (!mx::try_run_dense_lt(p, nullptr)) {
                std::printf("Lt failed during timing for %s\n", s.name);
                std::exit(1);
            }
        };

        cudaEventRecord(ev0);
        for (int i = 0; i < kIters; ++i) {
            mx::invalidate_dense_lt_cache(d_lt);
            run_lt();
        }
        cudaEventRecord(ev1);
        ck(cudaEventSynchronize(ev1), "time cold Lt");
        float ms_cold = 0.0f;
        cudaEventElapsedTime(&ms_cold, ev0, ev1);
        ms_cold /= (float) kIters;

        run_lt();
        cudaEventRecord(ev0);
        for (int i = 0; i < kIters; ++i) run_lt();
        cudaEventRecord(ev1);
        ck(cudaEventSynchronize(ev1), "time hot Lt");
        float ms_hot = 0.0f;
        cudaEventElapsedTime(&ms_hot, ev0, ev1);
        ms_hot /= (float) kIters;

        std::printf("dense %-9s%s %5dx%-5d M=%d heuristic=#%d: kern=%7.1f us (%5.1f TOP/s) | lt_cold=%7.1f us (%5.1f TOP/s, %.2fx) | "
                    "lt_hot=%7.1f us (%5.1f TOP/s, %.2fx)\n",
                    s.name, s.relu ? " relu2" : "", s.N, s.K, M, heuristic, ms_kern * 1e3, ops / (ms_kern * 1e9), ms_cold * 1e3, ops / (ms_cold * 1e9),
                    ms_kern / ms_cold, ms_hot * 1e3, ops / (ms_hot * 1e9), ms_kern / ms_hot);
    }
    mx::invalidate_dense_lt_cache(d_lt);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    for (void* q : {(void*) dw, da, (void*) dout, d_lt, (void*) db, (void*) dblk}) cudaFree(q);
    mxfp4_bench();
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const int E = 2304, F = 1152, n = 128, rows = 4096, k_used = 8, pairs = rows * k_used;
        const size_t gu_bytes = (size_t) (2 * F) * (E / 128) * sizeof(block_mxfp8);
        const size_t d_bytes = (size_t) E * (F / 128) * sizeof(block_mxfp8);
        const size_t blob = gu_bytes + d_bytes;
        const size_t stride = ((blob + 15) / 16) * 16;
        uint8_t* dw; cudaMalloc(&dw, (size_t) n * stride + 64); cudaMemset(dw, 0x38, (size_t) n * stride);
        float *dx, *dout; cudaMalloc(&dx, (size_t) rows * E * 4); cudaMalloc(&dout, (size_t) pairs * E * 4);
        uint16_t* dh16; cudaMalloc(&dh16, (size_t) pairs * F * 2);
        void *da_x, *da_h;
        cudaMalloc(&da_x, mx::act_bytes(rows, E));
        cudaMalloc(&da_h, mx::act_bytes(pairs, F));
        std::vector<int32_t> hb(n + 1), hids(pairs), hdst(pairs);
        for (int j = 0; j <= n; ++j) hb[j] = j * (pairs / n);
        for (int i = 0; i < pairs; ++i) { hids[i] = i % rows; hdst[i] = i; }
        int32_t *db, *dids, *ddst, *dtile, *dblk;
        cudaMalloc(&db, (n + 1) * 4); cudaMalloc(&dids, pairs * 4); cudaMalloc(&ddst, pairs * 4);
        cudaMalloc(&dtile, (n + 1) * 4); cudaMalloc(&dblk, (n + 1) * 4);
        cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice);
        mx::plan_blocks(db, n, dblk, nullptr);

        mx::Product gu{};
        gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
        gu.act = da_x; gu.act_rows = rows; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
        gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;

        mx::Product dn{};
        dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
        dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
        dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;

        mx::quantize_tokens(dx, rows, E, E, da_x, nullptr);
        mx::run(gu, nullptr);
        mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
        mx::run(dn, nullptr);
        cudaDeviceSynchronize();

        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        auto meas = [&](const char* label, double ops, auto fn) {
            cudaEventRecord(a);
            for (int i = 0; i < 10; ++i) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); ms /= 10.0f;
            std::printf("%-14s: %7.1f us (%5.1f TOP/s)\n", label, ms * 1e3, ops / (ms * 1e9));
        };
        meas("quant_x", 0.0, [&]{ mx::quantize_tokens(dx, rows, E, E, da_x, nullptr); });
        meas("gu+swiglu", 2.0 * pairs * (2 * F) * E, [&]{ mx::run(gu, nullptr); });
        meas("quant_h16", 0.0, [&]{ mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr); });
        meas("down", 2.0 * pairs * E * F, [&]{ mx::run(dn, nullptr); });
        meas("full_layer", 2.0 * pairs * (3 * F) * E, [&]{
            mx::quantize_tokens(dx, rows, E, E, da_x, nullptr);
            mx::run(gu, nullptr);
            mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
            mx::run(dn, nullptr);
        });
        dense_lt_bench();
        return 0;
    }

    // Full parity test: 3 experts, uneven row counts (0, 67, 135 rows -> tests 0-row, 1-tile, 2-tile, tail masking)
    const int E = 256, F = 128, n = 3, tokens = 91;
    const int counts[3] = {0, 67, 271};
    const int pairs = counts[0] + counts[1] + counts[2];
    const size_t gu_bytes = (size_t) (2 * F) * (E / 128) * sizeof(block_mxfp8);
    const size_t d_bytes = (size_t) E * (F / 128) * sizeof(block_mxfp8);
    const size_t stride = ((gu_bytes + d_bytes + 15) / 16) * 16;

    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) {
        std::vector<uint8_t> tmp(gu_bytes + d_bytes);
        fill_blocks(tmp, 100 + j);
        std::memcpy(hw.data() + j * stride, tmp.data(), tmp.size());
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * E);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb = {0, counts[0], counts[0] + counts[1], pairs};
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }

    uint8_t* dw; float *dx, *dout; uint16_t* dh16; void *da_x, *da_h;
    int32_t *db, *dids, *ddst, *dtile, *dblk;
    ck(cudaMalloc(&dw, hw.size()), "malloc dw"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy dw");
    ck(cudaMalloc(&dx, hx.size() * 4), "malloc dx"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy dx");
    ck(cudaMalloc(&dh16, (size_t) pairs * F * 2), "malloc dh16");
    ck(cudaMalloc(&dout, (size_t) pairs * E * 4), "malloc dout");
    ck(cudaMalloc(&da_x, mx::act_bytes(tokens, E)), "malloc da_x");
    ck(cudaMalloc(&da_h, mx::act_bytes(pairs, F)), "malloc da_h");
    ck(cudaMalloc(&db, 4 * 4), "malloc db"); ck(cudaMemcpy(db, hb.data(), 16, cudaMemcpyHostToDevice), "copy db");
    ck(cudaMalloc(&dids, pairs * 4), "malloc dids"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy dids");
    ck(cudaMalloc(&ddst, pairs * 4), "malloc ddst"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy ddst");
    ck(cudaMalloc(&dtile, 16), "malloc dtile"); ck(cudaMalloc(&dblk, 16), "malloc dblk");

    mx::plan_blocks(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, E, E, da_x, nullptr);

    mx::Product gu{};
    gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
    gu.act = da_x; gu.act_rows = tokens; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
    gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;
    mx::run(gu, nullptr);

    mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
    mx::Product dn{};
    dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
    dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
    dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;
    mx::run(dn, nullptr);
    ck(cudaDeviceSynchronize(), "sync parity");

    // Read back quantized activations and outputs and compare against double-precision CPU reference on the exact same MXFP8 codes
    const size_t ax_bytes = mx::act_bytes(tokens, E);
    const size_t ah_bytes = mx::act_bytes(pairs, F);
    std::vector<uint8_t> hax(ax_bytes), hah(ah_bytes);
    std::vector<uint16_t> hh16((size_t) pairs * F);
    std::vector<float> hout((size_t) pairs * E);
    ck(cudaMemcpy(hax.data(), da_x, ax_bytes, cudaMemcpyDeviceToHost), "copy hax");
    ck(cudaMemcpy(hah.data(), da_h, ah_bytes, cudaMemcpyDeviceToHost), "copy hah");
    ck(cudaMemcpy(hh16.data(), dh16, hh16.size() * 2, cudaMemcpyDeviceToHost), "copy hh16");
    ck(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost), "copy hout");

    const size_t ax_soff = ((size_t) tokens * E + 15) & ~(size_t) 15;
    const size_t ah_soff = ((size_t) pairs * F + 15) & ~(size_t) 15;
    auto dot_row = [](const uint8_t* ac, const uint8_t* as, const block_mxfp8* wb, int cols) {
        double sum = 0.0;
        for (int b = 0; b < cols / 128; ++b) {
            for (int sb = 0; sb < 4; ++sb) {
                double d_a = ue8m0_d(as[b * 4 + sb]);
                double d_w = ue8m0_d(wb[b].d[sb]);
                double part = 0.0;
                for (int k = 0; k < 32; ++k) part += e4m3_d(ac[b * 128 + sb * 32 + k]) * e4m3_d(wb[b].qs[sb * 32 + k]);
                sum += part * d_a * d_w;
            }
        }
        return sum;
    };

    double max_h_err = 0.0, max_d_err = 0.0;
    int non_finite = 0;
    for (int j = 0; j < n; ++j) {
        const uint8_t* w_gu = hw.data() + j * stride;
        const uint8_t* w_dn = w_gu + gu_bytes;
        const int row_blks_gu = E / 128, row_blks_dn = F / 128;
        for (int i = hb[j]; i < hb[j + 1]; ++i) {
            const int tk = hids[i];
            for (int r = 0; r < F; ++r) {
                const double g = dot_row(hax.data() + tk * E, hax.data() + ax_soff + tk * (E / 32),
                                         reinterpret_cast<const block_mxfp8*>(w_gu) + r * row_blks_gu, E);
                const double u = dot_row(hax.data() + tk * E, hax.data() + ax_soff + tk * (E / 32),
                                         reinterpret_cast<const block_mxfp8*>(w_gu) + (F + r) * row_blks_gu, E);
                const double ref_h = (15.0 * std::tanh(g / 15.0)) * (1.0 / (1.0 + std::exp(-g))) * (15.0 * std::tanh(u / 15.0));
                const double got_h = h2d(hh16[(size_t) i * F + r]);
                const double err = std::abs(got_h - ref_h) / std::max(1.0, std::abs(ref_h));
                if (!std::isfinite(got_h) || !std::isfinite(err)) ++non_finite;
                else max_h_err = std::max(max_h_err, err);
            }
            const int out_r = hdst[i];
            for (int r = 0; r < E; ++r) {
                const double ref_d = dot_row(hah.data() + i * F, hah.data() + ah_soff + i * (F / 32),
                                             reinterpret_cast<const block_mxfp8*>(w_dn) + r * row_blks_dn, F);
                const double got_d = (double) hout[(size_t) out_r * E + r];
                const double err = std::abs(got_d - ref_d) / std::max(1.0, std::abs(ref_d));
                if (!std::isfinite(got_d) || !std::isfinite(err)) ++non_finite;
                else max_d_err = std::max(max_d_err, err);
            }
        }
    }
    ck(cudaGetLastError(), "final");
    std::printf("moe_mxfp8 parity: max_h_rel=%.3e (fp16), max_down_rel=%.3e (fp32), non_finite=%d\n", max_h_err, max_d_err, non_finite);
    if (non_finite > 0 || !std::isfinite(max_h_err) || !std::isfinite(max_d_err) || max_h_err > 2e-3 || max_d_err > 2e-5) {
        std::printf("FAIL parity!\n");
        return 1;
    }
    // Five slices per row cycle the row starts through all four offsets inside a 16-byte segment.
    if (mxfp4_section(512) != 0 || mxfp4_section(640) != 0) {
        std::printf("FAIL MXFP4 weights!\n");
        return 1;
    }
    if (dense_lt_parity_section() != 0) {
        std::printf("FAIL dense cuBLASLt parity!\n");
        return 1;
    }
    mxfp4_bench();
    std::printf("moe_mxfp8_test: PASS\n");
    return 0;
}
