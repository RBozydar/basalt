// src/models/mistral5/kernels/residual_parity.hpp - the residual streams, their activation formats and the draft inputs.
#pragma once

#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

inline void test_residual(void (*expect)(bool, const char*)) {
    const int R = 5, W = 3072;
    const float eps = 1e-5f, mf = 0.1f;
    auto st = seeded_uniform((size_t) R * kStreams * W, -2, 2, 1), lg = seeded_uniform(kStreams, -2, 2, 2), w = seeded_uniform(W, 0.5f, 1.5f, 3);
    auto up = seeded_uniform((size_t) R * W, -1, 1, 4), wl = seeded_uniform(kStreams, -1, 1, 5), rl = seeded_uniform(kStreams, -1, 1, 6);
    float *d_st = dev(st), *d_lg = dev(lg), *d_w = dev(w), *d_up = dev(up), *d_wl = dev(wl), *d_rl = dev(rl);
    auto up2 = seeded_uniform((size_t) R * W, -1, 1, 11), lg2 = seeded_uniform(kStreams, -2, 2, 12), w2 = seeded_uniform(W, 0.5f, 1.5f, 13);
    float *d_up2 = dev(up2), *d_lg2 = dev(lg2), *d_w2 = dev(w2);
    float *d_out = zeros<float>((size_t) R * W), *d_out2 = zeros<float>((size_t) R * W);
    const size_t qb = (size_t) R * W / 32 * 36;
    uint8_t *d_q = zeros<uint8_t>(qb), *d_qref = zeros<uint8_t>(qb);
    // the write of update + update2, then two reads (the second with its q8_1 codes)
    cudaStream_t qs;
    cudaStreamCreate(&qs);
    StreamRead rd[2];
    rd[0].logit = d_lg, rd[0].norm = d_w, rd[0].out = d_out;
    rd[1].logit = d_lg2, rd[1].norm = d_w2, rd[1].out = d_out2, rd[1].out_q = d_q;
    stream_step(d_st, d_up, d_up2, d_wl, d_rl, mf, rd, 2, eps, R, W, nullptr);
    std::vector<double> rs(st.size());
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < kStreams; ++s)
            for (int i = 0; i < W; ++i) {
                const size_t at = ((size_t) r * kStreams + s) * W + i;
                rs[at] = st[at] * (1 - mf * sig(-rl[s])) + 2 * sig(wl[s]) * ((double) up[(size_t) r * W + i] + up2[(size_t) r * W + i]);
            }
    const auto st_got = host(d_st, rs.size());
    report_error("step write", st_got, rs);
    expect(rel_err(st_got, rs, 1e-2) < 3e-5, "stream_step write");   // update + update2 rounds once more
    const auto read_ref = [&](const std::vector<float>& lgv, const std::vector<float>& wv) {
        std::vector<double> ref((size_t) R * W);
        for (int r = 0; r < R; ++r) {
            double ss = 0;
            for (int i = 0; i < W; ++i) {
                double v = 0;
                for (int s = 0; s < kStreams; ++s) v += sig(lgv[s]) * rs[((size_t) r * kStreams + s) * W + i];
                ref[(size_t) r * W + i] = v;
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / W + eps);
            for (int i = 0; i < W; ++i) ref[(size_t) r * W + i] *= inv * wv[i];
        }
        return ref;
    };
    const auto a0 = host(d_out, (size_t) R * W), a1 = host(d_out2, (size_t) R * W);
    const auto ref0 = read_ref(lg, w), ref1 = read_ref(lg2, w2);
    report_error("step read 0", a0, ref0);
    report_error("step read 1", a1, ref1);
    expect(rel_err(a0, ref0, 1e-2) < 1e-4 && rel_err(a1, ref1, 1e-2) < 1e-4, "stream_step reads");
    basalt::kernels::native_quantize_q8_1(d_out2, d_qref, W, R, qs);
    cudaStreamSynchronize(qs);
    const auto codes = host(d_q, qb);
    expect(codes == host(d_qref, qb), "stream_step q8_1 codes are native_quantize_q8_1's bits");
    // Frozen on the general cluster kernel at 3072 columns.
    expect(fnv1a64(st_got.data(), st_got.size() * sizeof(float)) == 0x58ff585fd217c5fdull &&
               fnv1a64(a0.data(), a0.size() * sizeof(float)) == 0x12e4cf128c3f5b52ull &&
               fnv1a64(a1.data(), a1.size() * sizeof(float)) == 0xb9a129744a1fabd6ull &&
               fnv1a64(codes.data(), qb) == 0xb8cc57ba337cdfdeull, "stream_step: frozen streams, reads and codes");
    // a read alone (no write) of one row from the written streams: the same bits as in the call
    float* d_o1 = zeros<float>(W);
    StreamRead one = rd[0];
    one.out = d_o1;
    stream_step(d_st + (size_t) 3 * kStreams * W, nullptr, nullptr, nullptr, nullptr, mf, &one, 1, eps, 1, W, nullptr);
    const auto o_one = host(d_o1, W);
    expect(std::equal(o_one.begin(), o_one.end(), a0.begin() + (size_t) 3 * W), "stream_step: a row alone is bitwise the call");
    // WRITE=false, READS=2 and WRITE=true, READS=0 and rd.out==nullptr with rd.out_q!=nullptr
    {
        float* d_st0 = dev(st);
        stream_step(d_st0, d_up, d_up2, d_wl, d_rl, mf, nullptr, 0, eps, R, W, nullptr);
        expect(host(d_st0, st.size()) == st_got, "stream_step: READS=0 write matches READS=2 streams bitwise");
        float *d_r0 = zeros<float>((size_t) R * W), *d_r1 = zeros<float>((size_t) R * W);
        uint8_t* d_q0 = zeros<uint8_t>(qb);
        StreamRead rw2[2] = {rd[0], rd[1]};
        rw2[0].out = d_r0; rw2[1].out = d_r1; rw2[1].out_q = d_q0;
        stream_step(d_st0, nullptr, nullptr, nullptr, nullptr, mf, rw2, 2, eps, R, W, nullptr);
        expect(host(d_r0, (size_t) R * W) == a0 && host(d_r1, (size_t) R * W) == a1 && host(d_q0, qb) == codes,
               "stream_step: WRITE=false READS=2 matches bitwise");
        cudaMemset(d_q0, 0xA5, qb);
        StreamRead rnull = rd[1];
        rnull.out = nullptr; rnull.out_q = d_q0;
        cudaMemcpy(d_st0, st.data(), st.size() * sizeof(float), cudaMemcpyHostToDevice);
        stream_step(d_st0, d_up, d_up2, d_wl, d_rl, mf, &rnull, 1, eps, R, W, nullptr);
        expect(host(d_st0, st.size()) == st_got && host(d_q0, qb) == codes,
               "stream_step: rd.out==nullptr with out_q matches bitwise");
        cudaFree(d_st0); cudaFree(d_r0); cudaFree(d_r1); cudaFree(d_q0);
    }
    for (int br : {1, 4, 24}) {
        float *bs = dev(rnd((size_t) br * kStreams * W, -2, 2, 61 + br)), *bu = dev(rnd((size_t) br * W, -1, 1, 71 + br));
        float *bu2 = dev(rnd((size_t) br * W, -1, 1, 81 + br)), *bo0 = zeros<float>((size_t) br * W), *bo1 = zeros<float>((size_t) br * W);
        uint8_t* bq = zeros<uint8_t>((size_t) br * W / 32 * 36);
        StreamRead brd[2] = {rd[0], rd[1]};
        brd[0].out = bo0; brd[1].out = bo1; brd[1].out_q = bq;
        const double us = time_us([&] { stream_step(bs, bu, bu2, d_wl, d_rl, mf, brd, 2, eps, br, W, nullptr); }, 200);
        const size_t bytes = ((size_t) br * W * (2 * kStreams + 4) + 2 * W + 4 * kStreams) * sizeof(float) + ((size_t) br * W / 32) * 36;
        std::printf("bench stream_step write + 2 reads + q8_1, %2d rows: %.2f us %.1f GB/s\n", br, us, bytes / (us * 1000));
        StreamRead br1 = brd[1];
        br1.out = nullptr;
        const double us1 = time_us([&] { stream_step(bs, bu, nullptr, d_wl, d_rl, mf, &br1, 1, eps, br, W, nullptr); }, 200);
        const size_t bytes1 = ((size_t) br * W * (2 * kStreams + 1) + W + 3 * kStreams) * sizeof(float) + ((size_t) br * W / 32) * 36;
        std::printf("bench stream_step write + 1 read (null out, q8_1), %2d rows: %.2f us %.1f GB/s\n", br, us1, bytes1 / (us1 * 1000));
        cudaFree(bs); cudaFree(bu); cudaFree(bu2); cudaFree(bo0); cudaFree(bo1); cudaFree(bq);
    }

    // Bitwise parity across decode (1, 4, 16, 24) and prefill (256, 2048) row counts at W = 3072.
    {
        const int RMAX = 2048;
        auto s2k = rnd((size_t) RMAX * kStreams * W, -2, 2, 91), u2k = rnd((size_t) RMAX * W, -1, 1, 92);
        auto u2k2 = rnd((size_t) RMAX * W, -1, 1, 93);
        float *ds_ref = dev(s2k), *ds_tst = dev(s2k), *du_a = dev(u2k), *du_b = dev(u2k2);
        float *do0_ref = zeros<float>((size_t) RMAX * W), *do1_ref = zeros<float>((size_t) RMAX * W);
        float *do0_tst = zeros<float>((size_t) RMAX * W), *do1_tst = zeros<float>((size_t) RMAX * W);
        const size_t q2k = (size_t) RMAX * W / 32 * 36;
        uint8_t *dq_ref = zeros<uint8_t>(q2k), *dq_tst = zeros<uint8_t>(q2k);
        StreamRead rref[2] = {rd[0], rd[1]};
        rref[0].out = do0_ref; rref[1].out = do1_ref; rref[1].out_q = dq_ref;
        stream_step(ds_ref, du_a, du_b, d_wl, d_rl, mf, rref, 2, eps, RMAX, W, nullptr);
        const auto h_st_ref = host(ds_ref, s2k.size()), h_o0_ref = host(do0_ref, (size_t) RMAX * W), h_o1_ref = host(do1_ref, (size_t) RMAX * W);
        const auto h_q_ref = host(dq_ref, q2k);
        bool all_same = true;
        for (int rc : {1, 4, 16, 24, 256}) {
            cudaMemcpy(ds_tst, s2k.data(), (size_t) rc * kStreams * W * sizeof(float), cudaMemcpyHostToDevice);
            StreamRead rt[2] = {rd[0], rd[1]};
            rt[0].out = do0_tst; rt[1].out = do1_tst; rt[1].out_q = dq_tst;
            stream_step(ds_tst, du_a, du_b, d_wl, d_rl, mf, rt, 2, eps, rc, W, nullptr);
            const auto hs = host(ds_tst, (size_t) rc * kStreams * W), h0 = host(do0_tst, (size_t) rc * W), h1 = host(do1_tst, (size_t) rc * W);
            const auto hq = host(dq_tst, (size_t) rc * W / 32 * 36);
            all_same &= std::equal(hs.begin(), hs.end(), h_st_ref.begin()) &&
                        std::equal(h0.begin(), h0.end(), h_o0_ref.begin()) &&
                        std::equal(h1.begin(), h1.end(), h_o1_ref.begin()) &&
                        std::equal(hq.begin(), hq.end(), h_q_ref.begin());
        }
        expect(all_same, "stream_step: rows=1,4,16,24,256 match rows=2048 bitwise at W=3072");
        namespace mx = basalt::prefill::mxfp8;
        uint8_t* d_mx = zeros<uint8_t>(mx::act_bytes(RMAX, W));
        StreamRead rmx{d_lg, d_w, nullptr, nullptr, d_mx};
        const double us_mx = time_us([&] { stream_step(ds_ref, du_a, du_b, d_wl, d_rl, mf, &rmx, 1, eps, RMAX, W, nullptr); }, 40);
        const size_t b_mx = ((size_t) RMAX * W * (2 * kStreams + 2) + W) * sizeof(float) + mx::act_bytes(RMAX, W);
        std::printf("bench stream_step prefill write + 1 MXFP8 read, 2048 rows: %.2f us %.1f GB/s\n", us_mx, b_mx / (us_mx * 1000));
        cudaFree(d_mx); cudaFree(ds_ref); cudaFree(ds_tst); cudaFree(du_a); cudaFree(du_b);
        cudaFree(do0_ref); cudaFree(do1_ref); cudaFree(do0_tst); cudaFree(do1_tst); cudaFree(dq_ref); cudaFree(dq_tst);
    }

    for (int WB : {3072, 4096}) {   // prompt rows must match windows at both widths
        const int RB = 512;
        auto sb = rnd((size_t) RB * kStreams * WB, -2, 2, 41), ub = rnd((size_t) RB * WB, -1, 1, 42), u2 = rnd((size_t) RB * WB, -1, 1, 43);
        auto nb = rnd(WB, 0.5f, 1.5f, 44), nb2 = rnd(WB, 0.5f, 1.5f, 45);
        float *sa = dev(sb), *sc = dev(sb), *dub = dev(ub), *du2 = dev(u2), *dnb = dev(nb), *dnb2 = dev(nb2);
        float *oa = zeros<float>((size_t) RB * WB), *oa2 = zeros<float>((size_t) RB * WB), *ob = zeros<float>((size_t) RB * WB),
              *ob2 = zeros<float>((size_t) RB * WB);
        const size_t qn = (size_t) RB * WB / 32 * 36;
        uint8_t *qa = zeros<uint8_t>(qn), *qb2 = zeros<uint8_t>(qn);
        StreamRead ra[2], rb[2];
        ra[0].logit = d_lg, ra[0].norm = dnb, ra[0].out = oa;
        ra[1].logit = d_lg2, ra[1].norm = dnb2, ra[1].out = oa2, ra[1].out_q = qa;
        rb[0] = ra[0], rb[0].out = ob;
        rb[1] = ra[1], rb[1].out = ob2, rb[1].out_q = qb2;
        stream_step(sa, dub, du2, d_wl, d_rl, mf, ra, 2, eps, RB, WB, nullptr);
        for (int r = 0; r < RB; r += 128) {   // fewer rows than the block path takes
            StreamRead rr[2] = {rb[0], rb[1]};
            rr[0].out = ob + (size_t) r * WB, rr[1].out = ob2 + (size_t) r * WB;
            rr[1].out_q = qb2 + (size_t) r * WB / 32 * 36;
            stream_step(sc + (size_t) r * kStreams * WB, dub + (size_t) r * WB, du2 + (size_t) r * WB, d_wl, d_rl, mf, rr, 2, eps, 128, WB, nullptr);
        }
        expect(host(sa, sb.size()) == host(sc, sb.size()) && host(oa, (size_t) RB * WB) == host(ob, (size_t) RB * WB) &&
                   host(oa2, (size_t) RB * WB) == host(ob2, (size_t) RB * WB) && host(qa, qn) == host(qb2, qn),
               "stream_step: a chunk's rows (a block a row) are bitwise the cluster kernel's");
        namespace mx = basalt::prefill::mxfp8;
        const size_t mb = mx::act_bytes(RB, WB);
        expect(mb <= qn, "room for MXFP8 planes");
        mx::quantize_tokens(oa, RB, WB, WB, qa, nullptr);
        StreamRead rm{d_lg, dnb, nullptr, nullptr, qb2};
        cudaMemcpy(sc, sb.data(), sb.size() * sizeof(float), cudaMemcpyHostToDevice);
        stream_step(sc, dub, du2, d_wl, d_rl, mf, &rm, 1, eps, RB, WB, nullptr);
        expect(host(qa, mb) == host(qb2, mb) && host(sa, sb.size()) == host(sc, sb.size()),
               "stream_step: a direct MXFP8 read matches the materialised row and quantize_tokens");
        // The dense and routed GDP reads pack both formats into the space of one float row.
        uint16_t* bf = zeros<uint16_t>((size_t) RB * WB);
        for (int nr : {1, 2}) {
            for (int rows : {17, RB}) {
                const size_t cells = (size_t) rows * WB, bytes = mx::act_bytes(rows, WB);
                StreamRead pr[2] = {rb[0], rb[1]};
                auto& gdp = pr[nr - 1];
                gdp.out = nullptr;
                gdp.out_q = nullptr;
                gdp.out_bf16 = reinterpret_cast<uint16_t*>(ob2);
                auto* planes = reinterpret_cast<uint8_t*>(gdp.out_bf16 + cells);
                gdp.out_mx = planes;
                const float* ref = ra[nr - 1].out;
                mx::quantize_tokens(ref, rows, WB, WB, qa, nullptr);
                basalt::kernels::f32_to_bf16_bulk(ref, bf, cells, nullptr);
                cudaMemcpy(sc, sb.data(), cells * kStreams * sizeof(float), cudaMemcpyHostToDevice);
                stream_step(sc, dub, du2, d_wl, d_rl, mf, pr, nr, eps, rows, WB, nullptr);
                expect(host(qa, bytes) == host(planes, bytes) && host(bf, cells) == host(gdp.out_bf16, cells) &&
                           (nr == 1 || host(oa, cells) == host(ob, cells)),
                       "stream_step: both GDP formats match separate conversions of the normed row");
            }
        }
        // Direct [bf16_hi | bf16_lo] router emission matches f32_to_bf16_bulk + bf16_lo byte-for-byte.
        for (int nr : {1, 2}) {
            for (int rows : {17, RB}) {
                const size_t cells = (size_t) rows * WB, bytes = mx::act_bytes(rows, WB);
                basalt::kernels::f32_to_bf16_bulk(oa, bf, cells, nullptr);
                const auto ref_hi = host(bf, cells);
                bf16_lo(oa, bf, (int64_t) cells, nullptr);
                const auto ref_lo = host(bf, cells);
                StreamRead hl[2] = {rb[0], rb[1]};
                hl[0].out = nullptr;
                hl[0].out_q = nullptr;
                hl[0].out_mx = nullptr;
                hl[0].out_bf16 = reinterpret_cast<uint16_t*>(ob);
                hl[0].out_bf16_lo = hl[0].out_bf16 + cells;
                uint8_t* planes = nullptr;
                if (nr == 2) {
                    hl[1].out = nullptr;
                    hl[1].out_q = nullptr;
                    hl[1].out_bf16 = reinterpret_cast<uint16_t*>(ob2);
                    planes = reinterpret_cast<uint8_t*>(hl[1].out_bf16 + cells);
                    hl[1].out_mx = planes;
                    mx::quantize_tokens(oa2, rows, WB, WB, qa, nullptr);
                    basalt::kernels::f32_to_bf16_bulk(oa2, bf, cells, nullptr);
                }
                cudaMemcpy(sc, sb.data(), cells * kStreams * sizeof(float), cudaMemcpyHostToDevice);
                stream_step(sc, dub, du2, d_wl, d_rl, mf, hl, nr, eps, rows, WB, nullptr);
                expect(host(hl[0].out_bf16, cells) == ref_hi && host(hl[0].out_bf16_lo, cells) == ref_lo &&
                           (nr == 1 || (host(bf, cells) == host(hl[1].out_bf16, cells) && host(qa, bytes) == host(planes, bytes))),
                       "stream_step: direct bf16 hi+lo matches f32_to_bf16_bulk + bf16_lo bitwise");
            }
        }
        cudaFree(bf);
        for (void* p : {(void*) sa, (void*) sc, (void*) dub, (void*) du2, (void*) dnb, (void*) dnb2, (void*) oa, (void*) oa2, (void*) ob,
                        (void*) ob2, (void*) qa, (void*) qb2})
            cudaFree(p);
    }

    // layernorm_mxfp8 matches layernorm_rows + quantize_tokens byte-for-byte across widths and row counts.
    {
        namespace mx = basalt::prefill::mxfp8;
        for (const int LW : {128, 3072, 4096}) {
            constexpr int kMaxR = 256;
            auto lx = rnd((size_t) kMaxR * LW, -3.f, 3.f, 611 + (unsigned) LW);
            auto lw = rnd((size_t) LW, 0.5f, 1.5f, 612 + (unsigned) LW);
            auto lb = rnd((size_t) LW, -0.5f, 0.5f, 613 + (unsigned) LW);
            float *d_lx = dev(lx), *d_lw = dev(lw), *d_lb = dev(lb), *d_ln = zeros<float>((size_t) kMaxR * LW);
            const size_t mb_max = mx::act_bytes(kMaxR, LW);
            uint8_t *d_got = zeros<uint8_t>(mb_max), *d_ref = zeros<uint8_t>(mb_max);
            std::vector<uint8_t> h256;
            for (const int rows : {256, 17, 1}) {
                const size_t mb = mx::act_bytes(rows, LW);
                cudaMemset(d_got, 0xA5, mb);
                cudaMemset(d_ref, 0x5A, mb);
                basalt::kernels::layernorm_rows(d_lx, d_lw, d_lb, rows, LW, 1e-6f, d_ln, nullptr);
                mx::quantize_tokens(d_ln, rows, LW, LW, d_ref, nullptr);
                layernorm_mxfp8(d_lx, d_lw, d_lb, rows, LW, 1e-6f, d_got, nullptr);
                const auto got = host(d_got, mb), ref = host(d_ref, mb);
                expect(got == ref, "layernorm_mxfp8 matches layernorm_rows + quantize_tokens bitwise");
                if (rows == 256) h256 = got;
                else if (rows == 1) {
                    const size_t row_codes = (size_t) LW, row_scales = (size_t) (LW >> 5);
                    const size_t off_got = (size_t) LW, off_256 = (size_t) 256 * LW;
                    expect(std::equal(got.begin(), got.begin() + row_codes, h256.begin()) &&
                               std::equal(got.begin() + off_got, got.begin() + off_got + row_scales, h256.begin() + off_256),
                           "layernorm_mxfp8 row 0 alone matches rows=256 bitwise");
                }
            }
            for (void* p : {(void*) d_lx, (void*) d_lw, (void*) d_lb, (void*) d_ln, (void*) d_got, (void*) d_ref}) cudaFree(p);
        }
    }

    // Draft residuals use two or three inputs. Preserve the additions and the norm of the materialised sum.
    const auto z = seeded_uniform(R * W, -1, 1, 54);
    float* dz = dev(z);
    for (bool third : {false, true}) {
        auto sum = up;
        for (size_t i = 0; i < sum.size(); ++i) {
            sum[i] += up2[i];
            if (third) sum[i] += z[i];
        }
        float* ds = dev(sum);
        basalt::kernels::rms_norm_rows(ds, d_w, R, W, eps, d_st, nullptr);
        basalt::kernels::add_rms_norm(d_up, d_up2, third ? dz : nullptr, d_w, R, W, eps, third ? nullptr : d_out, d_out2, nullptr);
        if (!third) expect(host(d_out, sum.size()) == sum, "draft residual: saved sum");
        expect(host(d_out2, sum.size()) == host(d_st, sum.size()), "draft residual: normalised sum");
        cudaFree(ds);
    }
    cudaFree(dz);

    // relu2
    auto x = rnd(4096, -30, 30, 7);
    float *d_x = dev(x), *d_y = zeros<float>(x.size());
    relu2(d_x, d_y, (int64_t) x.size(), 16.f, nullptr);
    std::vector<double> r2(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = std::max(16.0 * std::tanh(x[i] / 16.0), 0.0);
        r2[i] = v * v;
    }
    expect(rel_err(host(d_y, r2.size()), r2, 1e-3) < 1e-5, "relu2");
    float* d_y2 = zeros<float>(x.size());
    uint8_t *d_rq = zeros<uint8_t>(x.size() / 32 * 36), *d_rqr = zeros<uint8_t>(x.size() / 32 * 36);
    relu2_q8_1(d_x, d_y2, d_rq, (int64_t) x.size(), 16.f, nullptr);
    basalt::kernels::native_quantize_q8_1(d_y, d_rqr, (int) x.size(), 1, qs);
    cudaStreamSynchronize(qs);
    cudaStreamDestroy(qs);
    expect(host(d_y2, x.size()) == host(d_y, x.size()), "relu2_q8_1: relu2's bits");
    expect(host(d_rq, x.size() / 32 * 36) == host(d_rqr, x.size() / 32 * 36), "relu2_q8_1: native_quantize_q8_1's codes");
    {
        float* b_h = dev(rnd(4096, -30, 30, 14));
        uint8_t* b_q = zeros<uint8_t>(4096 / 32 * 36);
        std::printf("bench relu2_q8_1 4096 values (the shared expert's window row): %.1f us\n",
                    time_us([&] { relu2_q8_1(b_h, b_h, b_q, 4096, 16.f, nullptr); }));
        cudaFree(b_h);
        cudaFree(b_q);
    }

    // mtp_concat
    auto he = rnd((size_t) R * W, -1, 1, 11), hh = rnd((size_t) R * W, -3, 3, 12);
    float *d_he = dev(he), *d_hh = dev(hh), *d_cat = zeros<float>((size_t) R * 2 * W);
    mtp_concat(d_he, d_hh, d_w, d_w, eps, R, W, d_cat, nullptr);
    std::vector<double> cat((size_t) R * 2 * W);
    for (int r = 0; r < R; ++r) {
        double se = 0, sh = 0;
        for (int i = 0; i < W; ++i) {
            se += (double) he[(size_t) r * W + i] * he[(size_t) r * W + i];
            sh += (double) hh[(size_t) r * W + i] * hh[(size_t) r * W + i];
        }
        for (int i = 0; i < W; ++i) {
            cat[(size_t) r * 2 * W + i] = he[(size_t) r * W + i] / std::sqrt(se / W + eps) * w[i];
            cat[(size_t) r * 2 * W + W + i] = hh[(size_t) r * W + i] / std::sqrt(sh / W + eps) * w[i];
        }
    }
    expect(rel_err(host(d_cat, cat.size()), cat, 1e-2) < 1e-4, "mtp_concat");
    for (void* p : {(void*) d_st, (void*) d_lg, (void*) d_w, (void*) d_up, (void*) d_wl, (void*) d_rl, (void*) d_out,
                    (void*) d_x, (void*) d_y, (void*) d_he,
                    (void*) d_hh, (void*) d_cat, (void*) d_up2, (void*) d_lg2, (void*) d_w2, (void*) d_out2, (void*) d_q,
                    (void*) d_qref, (void*) d_o1, (void*) d_y2, (void*) d_rq, (void*) d_rqr})
        cudaFree(p);
}

}  // namespace basalt::models::mistral5::kernel_test
