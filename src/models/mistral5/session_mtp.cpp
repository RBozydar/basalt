// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace {
void drop_capture(cudaStream_t stream) {
    cudaGraph_t dropped = nullptr;
    cudaStreamEndCapture(stream, &dropped);
    if (dropped) cudaGraphDestroy(dropped);
    (void) cudaGetLastError();
}
}  // namespace

// The MTP caches of positions pos0 .. pos0 + rows: row i reads the embedding of next[i] and the final state h[i].
bool Session::mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err) {
    const MtpWeights& mt = *m_.mtp();
    const int E = g_.n_embd;
    const bool chunk = &w != &w_;
    for (int r0 = 0; r0 < rows; r0 += w.R) {
        const int n = std::min(w.R, rows - r0);
        if (chunk) prompt_->stage(next + r0, n, pos0 + r0, stream_);
        else stage(w, next + r0, n, pos0 + r0);
        embed_rows(m_.embedding(), w.io, n, E, w.xr, stream_);
        mtp_concat(w.xr, h + (size_t) r0 * E, mt.enorm, mt.hnorm, g_.rms_eps, n, E, w.proj, stream_);   // proj: 2 E a row and more
        mx8(w, mt.eh, w.proj, n, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, n, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true);
    }
    return check(err);
}

// Solo and batched chains fork the routed experts from the block input and join them after the shared expert.
void Session::draft_block(Work& w, float* x, float* res, int rows, const int32_t* pos, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    bk::rms_norm_rows(x, mt.moe.norm, rows, E, eps, w.xr, stream_);
    cudaEventRecord(fork_ev_, stream_);
    cudaStreamWaitEvent(side_, fork_ev_, 0);
    std::swap(stream_, side_);
    try {
        moe_start(w, mt.moe, w.xr, rows, false);
    } catch (...) {
        std::swap(stream_, side_);
        throw;
    }
    std::swap(stream_, side_);
    cudaEventRecord(join_ev_, side_);
    bk::rms_norm_rows(x, mt.attn_norm, rows, E, eps, w.xa, stream_);
    sdsa(w, mt.sdsa, mtp_cache_, w.xa, rows, pos, keys, w.upd, false, kMtpState);
    bk::add_rms_norm(x, w.upd, nullptr, mt.ffn_norm, rows, E, eps, res, w.xf, stream_);
    window_mlp(w, mt.moe.sh_up, mt.moe.sh_down, rows);
    cudaStreamWaitEvent(stream_, join_ev_, 0);
    moe_finish(w, mt.moe, rows, false, w.routed);
    bk::add_rms_norm(w.routed, w.upd, res, mt.norm, rows, E, eps, nullptr, w.hn, stream_);
}

// The chain of `n` drafts of `rows` slots, a row each (the segments segs_ name, launches only), on the batch window's scratch:
// draft_chain's steps on the window kernels, each slot's attention on its own MTP cache.
void Session::draft_rows(int rows, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    BatchScratch& b = m_.batch();
    Work& w = b.w;
    const int E = g_.n_embd;
    const size_t lp_stride = m_.draft_map() ? 1 : bk::kLogprobStride;
    const float eps = g_.rms_eps;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = b.dr.io + (size_t) j * rows;
        const int32_t* tok = b.dr.io + (size_t) (n + j) * rows;
        int32_t* pick = b.dr.io + (size_t) (n + 1 + j) * rows;
        embed_rows(m_.embedding(), tok, rows, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? b.dr.hin : w.hn, mt.enorm, mt.hnorm, eps, rows, E, b.dr.cat, stream_);
        mx8(w, mt.eh, b.dr.cat, rows, b.dr.x);
        draft_block(w, b.dr.x, b.dr.res, rows, pos, keys);
        const Mx8& head = m_.draft_head();
        float* lp = b.dr.lp + (size_t) j * rows * lp_stride;
        if (m_.head_screen()) {
            bk::native_quantize_q8_1(w.hn, w.xq, E, rows, stream_);
            const size_t qb = (size_t) (E / 32) * 36;
            for (int r = 0; r < rows; ++r) {
                float* out = lp + (size_t) r * lp_stride;
                bk::mx_screen_top1(m_.head_screen(), head.w, static_cast<uint8_t*>(w.xq) + (size_t) r * qb,
                                   E, head.rows, m_.draft_map(), ds_.screen, pick + r,
                                   m_.draft_map() ? out : nullptr, m_.draft_map() ? nullptr : out, stream_);
            }
            continue;
        }
        mx8(w, head, w.hn, rows, b.logits);
        if (m_.draft_map() && bk::sample_greedy_top_prob(b.logits, rows, (int) head.rows, m_.draft_map(), pick, lp, stream_))
            continue;
        if (m_.draft_map()) throw std::runtime_error("the draft head's pick needs thread-block clusters");
        bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, stream_);
        bk::row_logprobs(b.logits, rows, (int) head.rows, pick, 0, lp, b.dr.lp_scr, stream_);
    }
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    BatchScratch& b = m_.batch();
    b.dr.cold = false;
    if (count <= 1 || !m_.mtp() || m_.batch_rows() < count || count > bk::kWindowSegsMax)
        return model::ModelSession::draft_batch(peers, anchors, pos, n, count);
    std::vector<Session*> on;
    std::vector<int> at;   // the peers' indices
    int most = 0;
    for (int i = 0; i < count; ++i) {
        Session* s = static_cast<Session*>(peers[i]);
        int k = n[i];
        if (model::Result r = s->draft_ready(pos[i], k); !r.ok()) return r;
        if (k == 0) continue;
        m_.draft_ctx(nullptr, 0, anchors[i], stream_);
        s->ds_.pending = k;
        on.push_back(s), at.push_back(i);
        most = std::max(most, k);
    }
    // a row of fewer drafts runs the chain's later steps too, its keys at positions its cells must back
    for (size_t r = 0; r < on.size();) {
        const int i = at[r];
        if (on[r]->ds_.pending == most || (pos[i] + most <= m_.context() && on[r]->ensured(pos[i] + most).ok())) {
            ++r;
            continue;
        }
        on[r]->ds_.pending = 0;
        on.erase(on.begin() + (std::ptrdiff_t) r), at.erase(at.begin() + (std::ptrdiff_t) r);
    }
    if (on.empty()) return {};
    const int rows = (int) on.size();
    ++b.dr.generation;
    b.dr.rows = rows;
    b.dr.completion.reset();
    segs_.clear();
    int64_t most_keys = 1;
    for (size_t r = 0; r < on.size(); ++r) {
        const int i = at[r];
        on[r]->ds_.batch_generation = b.dr.generation;
        on[r]->ds_.batch_row = (int) r;
        for (int j = 0; j < most; ++j) b.dr.io_h[(size_t) j * rows + r] = (int32_t) (pos[i] - 1 + j);
        b.dr.io_h[(size_t) most * rows + r] = anchors[i];
        cudaMemcpyAsync(b.dr.hin + r * (size_t) g_.n_embd, on[r]->h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        const int64_t sg_keys = on[r]->keys_of(pos[i] + most - 2);
        most_keys = std::max(most_keys, sg_keys);
        segs_.push_back({on[r], (int) r, 1, pos[i], sg_keys});
    }
    std::string err;
    const auto fail = [&](const std::string& e) {
        segs_.clear();
        for (Session* s : on) s->ds_.pending = 0;
        return model::Result{model::Status::Error, "mistral5: the drafter: " + e};
    };
    const size_t inputs = (size_t) (most + 1) * rows;
    if (cudaMemcpyAsync(b.dr.io, b.dr.io_h, inputs * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return fail("cannot stage draft inputs");
    const int slot = (int) (b.stage_n++ % kStage);   // the MTP caches' row table, staged as a window's
    core::window_sync::host_sync(b.stage_ev[slot]);
    stage_row_kv(slot, true);
    cudaEventRecord(b.stage_ev[slot], stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return fail(err);
    bool capturing = false;
    try {
        const bk::PdlScope pdl(true, true);
        auto& sh = b.dr.shared;
        sh.set_slots(m_.slots());
        model::GraphLru<core::CapturedGraph>::Key key{(uint64_t) rows, (uint64_t) most, (uint64_t) most_keys};
        for (const Seg& sg : segs_) {
            key.push_back((uint64_t) (uintptr_t) sg.s);
            key.push_back((uint64_t) sg.keys);
            key.push_back((uint64_t) (uintptr_t) sg.s->mtp_cache_.kv);
            key.push_back((uint64_t) (uintptr_t) sg.s->mtp_cache_.idx);
        }
        if (core::CapturedGraph* cached = sh.graphs.find(key)) {
            if (!cached->launch(stream_, err)) return fail(err);
        } else if (uint8_t* seen = sh.seen.find(key); seen == nullptr) {
            b.dr.cold = true;
            sh.seen.insert(key, uint8_t(model::BatchShared::kSeenOnce));
            draft_rows(rows, most, most_keys);
        } else if (*seen == model::BatchShared::kGraphless || model::batch_capture_held().load(std::memory_order_relaxed)) {
            b.dr.cold = true;
            draft_rows(rows, most, most_keys);
        } else {
            b.dr.cold = true;
            sh.graphs.make_room();
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return fail(err);
            capturing = true;
            draft_rows(rows, most, most_keys);
            capturing = false;
            if (!gr.end(stream_, err, batch_graph_priority())) {
                if (gr.status() != cudaErrorMemoryAllocation) return fail(err);
                (void) cudaGetLastError();
                err.clear();
                *seen = model::BatchShared::kGraphless;
                draft_rows(rows, most, most_keys);
            } else {
                if (!gr.launch(stream_, err)) return fail(err);
                sh.graphs.insert(std::move(key), std::move(gr));
            }
        }
    } catch (const std::exception& e) {
        if (capturing) drop_capture(stream_);
        return fail(e.what());
    }
    segs_.clear();
    // Reuse the pinned positions for probabilities and the tail for picks, both [step][active row].
    static_assert(sizeof(float) == sizeof(int32_t));
    const size_t outputs = (size_t) most * rows;
    int32_t* picks = b.dr.io_h + (size_t) kMaxDrafts * rows;
    if (cudaMemcpyAsync(picks, b.dr.io + inputs, outputs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
        return fail("cannot read draft picks");
    const cudaError_t copied = m_.draft_map()
        ? cudaMemcpyAsync(b.dr.io_h, b.dr.lp, outputs * sizeof(float), cudaMemcpyDeviceToHost, stream_)
        : cudaMemcpy2DAsync(b.dr.io_h, sizeof(float), b.dr.lp, bk::kLogprobStride * sizeof(float), sizeof(float), outputs,
                            cudaMemcpyDeviceToHost, stream_);
    if (copied != cudaSuccess)
        return fail("cannot read draft results");
    return {};
}

// Draft steps [j0, j1) in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int j0, int j1, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    for (int j = j0; j < j1; ++j) {
        const int32_t* pos = ds_.io + j;
        const int32_t* tok = ds_.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? ds_.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
        mx8(w, mt.eh, ds_.cat, 1, ds_.x);
        draft_block(w, ds_.x, ds_.res, 1, pos, keys);
        // the draft head through its 2-bit copy: the pick (its token through the draft map), its probability with the
        // map (as sample_greedy_top_prob leaves it), else its log probability (as row_logprobs)
        const Mx8& head = m_.draft_head();
        float* lp = ds_.lp + (size_t) j * bk::kLogprobStride;
        bk::native_quantize_q8_1(w.hn, w.xq, E, 1, stream_);
        bk::mx_screen_top1(m_.head_screen(), head.w, w.xq, E, head.rows, m_.draft_map(), ds_.screen, ds_.io + kMaxDrafts + 1 + j,
                           m_.draft_map() ? lp : nullptr, m_.draft_map() ? nullptr : lp, stream_);
    }
}

bool Session::run_draft_steps(int j0, int j1, int64_t keys, std::string& err) {
    static_assert(kMaxDrafts < 16, "draft graph key packs step bounds into 4-bit fields");
    const uint64_t key = ((uint64_t) keys << 8) | ((uint64_t) j0 << 4) | (uint64_t) j1;
    bool capturing = false;
    try {
        const bk::PdlScope pdl(true, true);
        auto it = ds_.graphs.find(key);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return false;
        } else if (ds_.direct.insert(key).second || ds_.nocapture.count(key) != 0) {
            m_.batch().dr.cold = true;
            draft_chain(j0, j1, keys);
        } else {
            m_.batch().dr.cold = true;
            core::CapturedGraph gr;
            bool ok = gr.begin(stream_, err);
            if (ok) {
                capturing = true;
                draft_chain(j0, j1, keys);
                capturing = false;
                using Priority = core::CapturedGraph::Priority;
                const Priority prio = m_.experts()->peer() ? Priority::Launch : Priority::Captured;
                ok = gr.end(stream_, err, prio) && gr.launch(stream_, err);
            }
            if (ok) {
                ds_.graphs.emplace(key, std::move(gr));
            } else if (gr.status() == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                err.clear();
                ds_.graphs.clear();
                ds_.nocapture.insert(key);
                draft_chain(j0, j1, keys);
            } else {
                return false;
            }
        }
    } catch (const std::exception& e) {
        if (capturing) drop_capture(stream_);
        err = e.what();
        return false;
    }
    const int cnt = j1 - j0;
    if (cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1 + j0, ds_.io + kMaxDrafts + 1 + j0, (size_t) cnt * 4,
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaMemcpyAsync(ds_.lp_h + (size_t) j0 * bk::kLogprobStride, ds_.lp + (size_t) j0 * bk::kLogprobStride,
                        (size_t) cnt * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
        err = "reading the draft results failed";
        return false;
    }
    return true;
}

model::Result Session::draft_ready(int64_t pos, int& n) {
    ds_.pending = 0;
    ds_.launched = 0;
    ds_.batch_generation = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context() || !ensured(pos + n).ok()) {   // unbacked: no drafts
        n = 0;
        return {};
    }
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (stale_ || !settle(pos, err) || mtp_next_ != pos - 1) n = 0;   // the next window reports what is wrong; no state for
    return {};                                                        // the row before the anchor
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    std::string err;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    m_.draft_ctx(nullptr, 0, anchor, stream_);
    cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ds_.hin, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return {model::Status::Error, "mistral5: the drafter: " + err};
    const int64_t keys = keys_of(pos + n - 2);
    if (!run_draft_steps(0, 1, keys, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    ds_.pending = n;
    ds_.launched = 1;
    ds_.keys = keys;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    auto& dr = m_.batch().dr;
    if (ds_.batch_generation != 0) {
        if (ds_.batch_generation != dr.generation)
            return {model::Status::Error, "mistral5: draft results were superseded"};
        if (!dr.completion) dr.completion = cudaStreamSynchronize(m_.stream());
        if (*dr.completion != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
        std::string err;
        if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        n = std::min(ds_.pending, max_n);
        for (int i = 0; i < n; ++i) {
            const size_t at = (size_t) i * dr.rows + ds_.batch_row;
            ids[i] = dr.io_h[(size_t) kMaxDrafts * dr.rows + at];
            float v;
            std::memcpy(&v, dr.io_h + at, sizeof(v));
            conf[i] = m_.draft_map() ? v : std::exp(v);
        }
        ds_.pending = 0;
        return {};
    }
    const int pend = ds_.pending;
    const int target = std::min(pend, max_n);
    int launched = ds_.launched;
    ds_.pending = 0;
    ds_.launched = 0;
    const auto sync_step = [&]() -> model::Result {
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
        std::string err;
        if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        return {};
    };
    const auto read_range = [&](int j0, int j1) {
        for (int i = j0; i < j1; ++i) {
            ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
            const float v = ds_.lp_h[(size_t) i * bk::kLogprobStride];
            conf[i] = m_.draft_map() ? v : std::exp(v);   // a subset's probability, else a log probability
        }
    };
    if (target <= 0) return sync_step();
    if (launched < target && !need) {
        std::string err;
        if (!run_draft_steps(launched, target, ds_.keys, err))
            return {model::Status::Error, "mistral5: the drafter: " + err};
        launched = target;
    }
    if (model::Result r = sync_step(); !r.ok()) return r;
    int got = std::min(launched, target);
    read_range(0, got);
    while (got < target && need) {
        float probe[kMaxDrafts];
        for (int i = 0; i < got; ++i) probe[i] = conf[i];
        probe[got] = kUnknownChance;
        if (!need(probe, got, target)) break;
        std::string err;
        if (!run_draft_steps(got, got + 1, ds_.keys, err))
            return {model::Status::Error, "mistral5: the drafter: " + err};
        if (model::Result r = sync_step(); !r.ok()) return r;
        read_range(got, got + 1);
        ++got;
    }
    n = got;
    return {};
}

}  // namespace basalt::models::mistral5
