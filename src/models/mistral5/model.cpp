// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/mistral5/model.hpp"

#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/vhead_policy.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <iterator>

namespace basalt::models::mistral5 {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
// What the start takes after the plan beside the KV pool and the shared scratch (the experts' hand-off, the kernel modules
// a first window loads): the pool's first pages map after it, above the VRAM reserve.
constexpr uint64_t kModuleRoom = 256ull << 20;
// The tier's admission and eviction policy (core::ExpertTierSpec): smooth 64-token half-life heat with
// relative+additive hysteresis so hot experts stay distinguishable without 4-bit saturation and topic shifts adapt fast.
constexpr int kAdmitUses = 2;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 64;
constexpr float kAdmitRatio = 1.25f;
constexpr float kAdmitFloor = 1.0f;
// The main card's copies by layer (core::ExpertTierSpec::layer_weights): the 28 routed layers, then the MTP block. The early
// layers route more widely and miss far more often (at equal copies layers 0-5 give 43% of the CPU's expert work). Derived
// from plain decode routing traces of coding, tool-call, document and chat prompts (not the bench fixtures): per layer, the
// misses an LRU of each size leaves, the copies given 16 at a time where they save the most, and half of that move kept
// (0.5 + 0.5 x copies over their mean), the way the other 512-expert models' tables were made. The MTP block's drafts run
// every step and skip an expert that is off the card, so it keeps all of its experts there.
constexpr float kLayerSlotWeights[29] = {1.412f, 1.412f, 1.412f, 1.265f, 1.353f, 1.294f, 1.0f,   0.971f, 1.088f, 0.824f,
                                         0.882f, 0.824f, 0.912f, 0.853f, 1.0f,   0.735f, 0.971f, 0.794f, 1.059f, 1.0f,
                                         0.941f, 0.735f, 0.794f, 0.794f, 0.824f, 0.824f, 0.971f, 1.059f, 2.15f};
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp4 = 39;
constexpr int kTypeMxfp8 = 46;

uint64_t mx4_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 32) * 17; }
uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

}  // namespace

Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, int slots, bool frozen) {
    Sizing z;
    z.slots = std::max(1, slots);
    z.batch_rows = z.slots > 1 ? std::max(kRows, model::batch_window_rows(z.slots, drafts + 1, kBatchCap)) : 0;
    z.cells = cell_bytes(g, kv, mtp) * (uint64_t) context + (uint64_t) z.slots * (4ull << 20);
    z.pool = z.cells + (uint64_t) z.slots * slot_bytes(g, mtp);
    z.need = z.cells + core::policy::slot_state_room(slot_bytes(g, mtp), z.slots, frozen) + batch_bytes(g, z.batch_rows, context) + kModuleRoom;
    return z;
}

uint64_t expert_slot(const std::vector<ExpertLayer>& layers) {
    uint64_t slot = 0;
    for (const ExpertLayer& el : layers) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
    return slot;
}

core::ExpertTier::Reserve tier_reserve(const Geometry& g, const Sizing& sizing, int64_t context, uint64_t slot, bool elastic_kv) {
    core::ExpertTier::Reserve res;
    // Unmapped cells borrow the copies' segmented arena as the conversation grows.
    const uint64_t initial_cells = std::min<uint64_t>(sizing.cells, 128ull << 20);
    res.copies = elastic_kv ? sizing.need - (sizing.cells - initial_cells) : sizing.need;
    // Prompt buffers for at least an 8K-row chunk and staging for a layer's two-ahead copies of off-card experts.
    res.homes = sizing.need + PromptPath::reserve_bytes(g, context);
    res.per_off = 2 * slot;
    // attach() still needs the full sum for plan_ext(). On reclaim the session is already
    // backed, so a copies-only tier needs just the module allowance above its free floor.
    res.beside_homes = res.homes - kModuleRoom;
    res.modules = kModuleRoom;
    return res;
}

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    if (stream_) cudaStreamSynchronize(stream_);
    batch_.reset();
    prompt_.reset();
    for (cudaEvent_t e : {fork_ev_, join_ev_})
        if (e) cudaEventDestroy(e);
    if (side_) cudaStreamDestroy(side_);
    if (stream_) cudaStreamDestroy(stream_);
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    if (tier_rows_) cudaFreeHost(tier_rows_);
    if (dctx_host_) cudaFreeHost(dctx_host_);
    free_vhead();
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void Mistral5Model::free_vhead() {
    core::OnDevice here(device_);
    if (vhead_ws_) cudaFree(vhead_ws_);
    if (head_vproxy_) cudaFree(head_vproxy_);
    vhead_ws_ = nullptr;
    head_vproxy_ = nullptr;
}

model::PeerHooks* Mistral5Model::peer() const { return tier_.get(); }

bool Mistral5Model::experts_off() const { return experts_ && experts_->off_card(); }

std::string& draft_vocab_file() {
    static std::string path;
    return path;
}

// The MTP head's tokens: --draft-vocab, else the shipped list (one for another vocabulary is skipped); `none` or no list
// leaves the whole head. The list's leading multiple of 16 tokens (the most used first) get their rows on the card, gathered
// from the head at attach.
std::string read_draft_ids(int V, std::vector<int32_t>& ids, std::string& path, std::string& note) {
    path = draft_vocab_file();
    ids.clear();
    note.clear();
    const bool given = !path.empty();
    if (path == "none") return "";
    if (!given) path = platform::install_root() + "/data/draft-vocab/mistral5-mtp.txt";
    if (const std::string e = spec::read_draft_vocab(path, given, V, V, 16, ids, note); !e.empty()) return "--draft-vocab " + path + ": " + e;
    ids.resize(ids.size() / 16 * 16);
    return "";
}

uint64_t draft_head_bytes(const Geometry& g, size_t ids) {
    const int64_t rows = ids ? (int64_t) ids + kDraftCtxRows : (int64_t) g.n_vocab;
    uint64_t sum = core::cuda_malloc_bytes(basalt::kernels::mx_screen_bytes((int) g.n_embd, rows));
    if (ids)
        sum += core::cuda_malloc_bytes(mx8_bytes(rows, g.n_embd)) + core::cuda_malloc_bytes((uint64_t) rows * 4) +
               core::cuda_malloc_bytes((uint64_t) kDraftCtxRows * 4);
    return sum;
}

bool Mistral5Model::draft_vocab(std::string& err) {
    const int V = (int) pack_.geo.n_vocab;
    std::vector<int32_t> ids;
    std::string path, note;
    if (const std::string e = read_draft_ids(V, ids, path, note); !e.empty()) {
        err = e;
        return false;
    }
    if (ids.empty()) {
        basalt::log::info("basalt mistral5", "draft head: the whole vocabulary%s%s", note.empty() ? "" : " (the list is ",
                          note.empty() ? "" : (note + ")").c_str());
        return true;
    }
    // spare rows after the list's: a request's tokens the list lacks (draft_ctx). Until given a token they repeat the
    // list's last row and token, which ties lose to the row itself.
    dbase_ = (int64_t) ids.size();
    dctx_.init(V, ids.data(), dbase_, kDraftCtxRows, kDraftCtxPromptRows);
    ids.resize((size_t) (dbase_ + kDraftCtxRows), ids.back());
    const int64_t n = (int64_t) ids.size(), K = head_.K;
    auto* w = static_cast<uint8_t*>(device_buf(mx8_bytes(n, K)));
    auto* map = static_cast<int32_t*>(device_buf((uint64_t) n * 4));
    if (!w || !map || cudaMemcpy(map, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    if (!(dctx_ids_ = static_cast<int32_t*>(device_buf((uint64_t) kDraftCtxRows * 4))) ||
        cudaMallocHost((void**) &dctx_host_, (size_t) kDraftCtxRows * 4) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    dhead_ = {w, n, K};
    dmap_ = map;
    basalt::log::info("basalt mistral5", "draft head: %lld of %d tokens (%s, %.0f MiB)", (long long) n, V, path.c_str(),
                      (double) mx8_bytes(n, K) / 1048576.0);
    return true;
}

void Mistral5Model::draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream) {
    if (!dctx_.on() || !head_screen_) return;
    const std::lock_guard<std::mutex> lock(dctx_mu_);
    if (prompt) dctx_.prompt(prompt, n);
    if (pick >= 0) dctx_.note(pick);
    const int64_t at = dbase_ + dctx_.rows();
    const std::vector<int32_t> ids = dctx_.take(prompt ? 1 : kDraftCtxMin, 1);
    if (ids.empty()) return;
    const int64_t k = (int64_t) ids.size(), rb = (int64_t) mx8_bytes(1, head_.K);
    const cudaStream_t s = (cudaStream_t) stream;
    // the rows first, then the map: a draft read in between scores a token's row as its old token, some token's own row
    // staged in page-locked memory at the rows' own offset, so the copy never holds the host back
    std::copy(ids.begin(), ids.end(), dctx_host_ + (at - dbase_));
    cudaMemcpyAsync(dctx_ids_ + (at - dbase_), dctx_host_ + (at - dbase_), (size_t) k * 4, cudaMemcpyHostToDevice, s);
    kernels::gather_rows(head_.w, rb, dctx_ids_ + (at - dbase_), k, const_cast<uint8_t*>(dhead_.w) + at * rb, s);
    basalt::kernels::mx_screen_pack_rows(dhead_.w, (int) head_.K, dhead_.rows, at, k, head_screen_, s);
    cudaMemcpyAsync(dmap_ + at, dctx_ids_ + (at - dbase_), (size_t) k * 4, cudaMemcpyDeviceToDevice, s);
}

void* Mistral5Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

void* Mistral5Model::dense_buf(uint64_t bytes) {
    const uint64_t aligned = (bytes + 255) & ~uint64_t(255);
    if (aligned > dense_arena_bytes_ - dense_at_) return nullptr;
    void* p = dense_arena_ + dense_at_;
    dense_at_ += aligned;
    return p;
}

float* Mistral5Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Mistral5Model::mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                        std::string& err) {
    const TensorRef* t = pack_.find(name);
    const bool mx4 = t && t->type == kTypeMxfp4 && name != "output";
    if (!t || (!mx4 && t->type != kTypeMxfp8) || K % 128 || rows % 16 ||
        t->bytes != (mx4 ? mx4_bytes(rows, K) : mx8_bytes(rows, K))) {
        const char* expected = name == "output" ? "MXFP8" : "MXFP8 or MXFP4";
        err = name + (t ? std::string(" is not ") + expected + " [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint8_t*>(p), rows, K, false, mx4};
    return true;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint16_t*>(p), rows, K};
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(n + "_read", kStreams, reads, file, err)) && (p.write = small(n + "_write", kStreams, reads, file, err)) &&
           (p.retain = small(n + "_retain", kStreams, reads, file, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx8(b + "attn_qkv", qd + 2 * g.head_dim, E, reads, file, w.qkv, err) && mx8(b + "attn_out", E, qd, reads, file, w.out, err) &&
           mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16(b + "idx_kw", kw_rows, E, reads, file, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, reads, file, err)) &&
           (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    return (w.norm = small(b + "moe_norm", (uint64_t) E, reads, file, err)) &&
           (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) &&
           bf16(b + "moe_router", g.n_expert, E, reads, file, w.router, err) &&
           bf16(b + "moe_lat_down", LT, E, reads, file, w.lat_down, err) && bf16(b + "moe_lat_up", E, LT, reads, file, w.lat_up, err) &&
           mx8(b + "shexp_up", sf, E, reads, file, w.sh_up, err) && mx8(b + "shexp_down", E, sf, reads, file, w.sh_down, err);
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    flags_ = req;
    // the MTP block's experts are the pack's last layer: without the drafter nothing reads them, so the tier leaves them out
    // (idea from #3131 by Amekn)
    if (pack_.geo.mtp_layers == 0 || req.spec < 2) pack_.experts.resize((size_t) pack_.geo.n_moe);
    cudaGetDevice(&device_);
    kv_ = req.kv == "nvfp4" ? KvFmt::Nvfp4 : req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const Geometry& g = pack_.geo;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (req.gpus.cards.size() > 1 && req.gpus.mode != program::GpuMode::Peer)
        return fail("a second card runs in --gpu-mode peer only");
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);
    const int64_t E = g.n_embd, V = g.n_vocab;

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (in VRAM when host pinning fails)
    {
        const TensorRef* t = pack_.find("token_embd");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) return fail("token_embd is not BF16 [n_vocab][n_embd]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt mistral5", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    dense_arena_bytes_ = dense_weight_bytes(pack_, g.mtp_layers > 0 && req.spec >= 2, err);
    if (!err.empty()) return fail(err + " is missing");
    dense_arena_ = static_cast<uint8_t*>(device_buf(dense_arena_bytes_));
    if (!dense_arena_) return fail("out of device memory for the dense weight arena");
    weight_bytes_ = core::cuda_malloc_bytes(dense_arena_bytes_);
    if (!mx8("output", V, E, reads, file, head_, err) || !(output_norm_ = small("output_norm", (uint64_t) E, reads, file, err)) ||
        !(readout_ = small("readout", kStreams, reads, file, err)))
        return fail(err);

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (w.b.kind == Kind::Mlp) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !mx8(b + "ffn_up", g.n_ff, E, reads, file, w.up, err) || !mx8(b + "ffn_down", E, g.n_ff, reads, file, w.down, err))
                return fail(err);
            continue;
        }
        if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", reads, file, w.attn, err)) return fail(err);
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            if (!mx8(b + "gdp_in", in_rows, E, reads, file, d.in, err) || !mx8(b + "gdp_out", E, gs.out_cols(), reads, file, d.out, err) ||
                !bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, reads, file, d.ab, err) ||
                !(d.conv = S("gdp_conv", (uint64_t) gs.conv_cols() * gs.conv)) || !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
                !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) || !(d.norm = S("gdp_norm", (uint64_t) gs.out_cols())))
                return fail(err);
        } else {
            w.state = n_sdsa++;
            if (!sdsa(b, reads, file, w.sdsa, err)) return fail(err);
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !(w.moe.read = S("moe_read", kStreams)) || !moe(b, w.b.moe, reads, file, w.moe, err))
                return fail(err);
        }
    }
    // the MTP block: drafts with --spec 2 or more
    if (g.mtp_layers > 0 && req.spec >= 2) {
        MtpWeights& m = mtp_w_;
        const std::string b = "mtp.";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) || !(m.norm = S("norm", (uint64_t) E)) ||
            !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
            !mx8(b + "eh_proj", E, 2 * E, reads, file, m.eh, err) || !sdsa(b, reads, file, m.sdsa, err) ||
            !moe(b, g.n_moe, reads, file, m.moe, err))
            return fail(err);
        mtp_ = true;
        drafts_ = std::min(req.spec - 1, kMaxDrafts);
        if (!draft_vocab(err)) return fail(err);
        // the drafts pick from the draft head through a 2-bit copy of its rows: the rows near the copy's best scored exactly
        const int64_t dv = dmap_ ? dhead_.rows : V;
        if (!basalt::kernels::mx_screen_supported((int) E) ||
            !(head_screen_ = (uint8_t*) device_buf(basalt::kernels::mx_screen_bytes((int) E, dv))))
            return fail("the draft head's 2-bit copy: " + std::to_string(basalt::kernels::mx_screen_bytes((int) E, dv) >> 20) + " MiB");
        basalt::log::info("basalt mistral5", "draft head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) dv,
                          (double) basalt::kernels::mx_screen_bytes((int) E, dv) / (1 << 20));
    }
    if (dense_at_ != dense_arena_bytes_) return fail("dense weight arena layout disagrees with the load plan");
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    // [vision] the encoder's weights in page-locked RAM; an encode borrows its buffers from the expert tier's slots
    if (req.vision) {
        if (!g.vision) return fail("--vision: the pack has no image encoder");
        if (!vis_.stage(pack_, fd_, err)) return fail("vision: " + err);
        basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                          "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) vis_.region_bytes() / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMistral5Reserve.mib, 0);
    program::log_vram_reserve("basalt mistral5", reserve);
    // the reserve is the tier's floor: free beside the tier and the session's bytes for good
    if (req.kv_floor != 0) return fail("--kv-pool N|full: the pool holds one conversation of the context and the slots' state; no floor");
    // the KV pool: one conversation of the whole context's cells and every slot's own state (a few allocation granules
    // each beside). The start's placement leaves room for one slot's (continuous.md): the others' map as they run, out of
    // the expert tier's slots when the card is short (Session::ensure), unless the tier is frozen and cannot give any up:
    // then every slot's state is left free at the start.
    const Sizing sz = size_start(g, kv_, mtp_, drafts_, want, req.sessions, req.diag_tier_frozen);
    slots_ = sz.slots;
    batch_rows_ = sz.batch_rows;
    kv_pool_.pool.set_budget(sz.pool);
    const uint64_t need = sz.need, cells = sz.cells;
    reserve_mib_ = reserve.mib;
    basalt::log::info("basalt mistral5", "%d slot%s: KV pool %.0f MiB (cells %.0f, a slot's state %.0f), shared scratch %.0f MiB",
                      slots_, slots_ > 1 ? "s" : "", (double) kv_pool_.pool.budget() / 1048576.0, (double) cells / 1048576.0,
                      (double) slot_bytes(g, mtp_) / 1048576.0, (double) batch_bytes(g, batch_rows_, want) / 1048576.0);
    if (need + (uint64_t) reserve.mib * kMiB > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) +
                                                            " MiB available; lower --max-context" + (kv_ == KvFmt::Nvfp4 ? "" : " or use --kv nvfp4"))};
    ctx_ = want;
    // The optional verify-head proxy leaves the context, reserve, and explicit expert placement untouched.
    {
        VheadProxyBudget vb;
        vb.head_supported = basalt::kernels::mx_vhead_supported((int) E, (int) V, 1);
        vb.free_bytes = free_b;
        vb.need_bytes = need;
        vb.reserve_bytes = (uint64_t) reserve.mib * kMiB;
        vb.tier_headroom_bytes = vhead_min_tier_bytes((int) pack_.experts.size(), g.n_used, expert_slot(pack_.experts));
        vb.explicit_tier_bytes = vhead_explicit_tier_bytes(req.expert_cache, req.diag_tier_vram,
                                                         (int) pack_.experts.size(), g.n_expert, expert_slot(pack_.experts));
        vb.proxy_bytes = vb.head_supported ? basalt::kernels::mx_vproxy_bytes((int) E, V) : 0;
        vb.ws_bytes = vb.head_supported ? basalt::kernels::mx_vhead_scratch_bytes() : 0;
        if (vhead_proxy_fits(vb)) {
            if (cudaMalloc(&head_vproxy_, vb.proxy_bytes) == cudaSuccess &&
                cudaMalloc(&vhead_ws_, vb.ws_bytes) == cudaSuccess) {
                free_b -= vb.proxy_bytes + vb.ws_bytes;
                basalt::log::info("basalt mistral5", "verify head: a 2-bit copy of its %lld rows, %.0f MiB",
                                  (long long) V, (double) vb.proxy_bytes / (double) kMiB);
            } else {
                free_vhead();
                cudaGetLastError();
            }
        }
    }
    if (!open_tier(req, sz, reads, err)) {
        free_vhead();
        return fail(err);
    }
    uint64_t on_card = 0;
    for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) on_card += c.bytes;
    const int layers = (int) pack_.experts.size();
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, experts (MXFP4) %.2f GiB on the cards (%lld of %d a layer), "
                      "%.2f GiB in RAM, embedding %.2f GiB in %s; context %lld, %s KV%s",
                      (double) weight_bytes_ / (double) kGiB, (double) on_card / (double) kGiB,
                      (long long) (tier_->gpu_slots() / layers), g.n_expert, (double) tier_->ram_bytes() / (double) kGiB,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                      kv_ == KvFmt::Nvfp4 ? "nvfp4" : kv_ == KvFmt::Fp8 ? "fp8" : "int8",
                      mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return {};
}

// The tier: copies of the experts on the card beside what the context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, const Sizing& sizing, core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const uint64_t slot = expert_slot(pack_.experts);
    const int layers = (int) pack_.experts.size();
    stage_slot_ = slot;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.n_layers = layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    for (const ExpertLayer& el : pack_.experts) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.relu2 = g.clamp;
        s.layers.push_back(lay);
    }
    s.path = req.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = req.gpus;
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.vram_reserve_mib = reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = req.peer_reserve_mib;
    s.peer_reserves_mib = req.peer_reserves_mib;
    // Prompt passes stage every off-card expert. Leave room on the peer to map the RAM sources.
    if (req.gpus.cards.size() == 2 && !req.peer_reserve_given && req.peer_reserves_mib.empty() &&
        req.peer_reserve_mib == model::flag_default::peer_reserve_mib && !req.resident_budget && req.diag_tier_ram < 0) {
        const uint64_t unit = slot * layers;
        const uint64_t bytes = unit * (g.n_expert + 1);   // one swap spare per layer
        s.peer_prefill_reserve_bytes = core::host_vmm_peer_reserve(req.gpus.cards[1].device, req.peer_reserve_mib * kMiB, bytes, unit);
        if (s.peer_prefill_reserve_bytes)
            basalt::log::info(s.area.c_str(), "peer headroom for prompt copies: %.1f MiB extra",
                              (double) s.peer_prefill_reserve_bytes / kMiB);
    }
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_ratio = kAdmitRatio;
    s.admit_floor = kAdmitFloor;
    if (layers == (int) std::size(kLayerSlotWeights) || layers == (int) std::size(kLayerSlotWeights) - 1)   // the drafter's block last
        s.layer_weights.assign(std::begin(kLayerSlotWeights), std::begin(kLayerSlotWeights) + layers);
    if (g.mtp_layers > 0 && layers == g.n_moe) {   // no drafter: the profile still ranks the drafter's layer too, which the tier drops
        s.profile_layers = g.n_moe + 1;
        s.profile_layer_lo = 0;
    }
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
    if (cudaHostAlloc((void**) &tier_rows_, (size_t) window_rows() * g.n_used * g.n_latent * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    core::PeerExperts::set_capacity(window_rows() * g.n_used);   // a second card takes a whole window's pairs in one launch
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    const bool elastic_kv = !req.diag_tier_frozen && req.expert_cache == 0 && req.diag_tier_vram < 0 && core::vmm::supported();
    const core::ExpertTier::Reserve res = tier_reserve(g, sizing, ctx_, slot, elastic_kv);
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = g.n_expert;
    return true;
}

model::Result Mistral5Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    const auto fail = [&](const std::string& why) {
        free_vhead();
        return model::Result{model::Status::Error, "mistral5: " + why};
    };
    if (!tier_->attach(err) || !(experts_ = TierExperts::make(*this, *tier_, tier_rows_, err)))
        return fail(err);
    // With homes on the card nothing can be lent, so the KV growth keeps the prompt's room free beside them. Copies-only,
    // a prompt borrows the copies (PromptPath::begin) and the floor stays the tier's own. The staging counts the experts
    // the card holds no copy of now: copies beside the homes that a shrink drops free far more than their staging takes
    // (every layer against two).
    prompt_reserve_bytes_ = 0;
    if (tier_->main_card_homes() > 0) {
        int max_off = 0;
        const int layers = (int) pack_.experts.size();
        for (int l = 0; l < layers; ++l) {
            int off = 0;
            for (int e = 0; e < pack_.geo.n_expert; ++e)
                off += tier_->locate(l, e).dev == nullptr;
            max_off = std::max(max_off, off);
        }
        prompt_reserve_bytes_ = PromptPath::reserve_bytes(pack_.geo, ctx_) + 2ull * (uint64_t) max_off * stage_slot_;
        basalt::log::info("basalt mistral5", "prompt reserve: %.0f MiB free above the VRAM reserve (%d expert%s a layer staged)",
                          (double) prompt_reserve_bytes_ / 1048576.0, max_off, max_off == 1 ? "" : "s");
    }
    (void) req;
    // Repack non-head dense MXFP8 weights to planar layout (same byte count, zero net VRAM) for uint4 decode loads
    // and zero-copy cuBLASLt prefill; head_ and dhead_ stay block_mxfp8 for mx_screen / mx_vhead.
    {
        std::vector<Mx8*> planar_mats;
        auto add_mx = [&](Mx8& m) {
            if (!m.mxfp4 && m.w && m.rows > 0 && m.K > 0) planar_mats.push_back(&m);
        };
        for (BlockWeights& bw : blocks_) {
            if (bw.b.kind == Kind::Mlp) {
                add_mx(bw.up);
                add_mx(bw.down);
            } else if (bw.b.kind == Kind::Gdp) {
                add_mx(bw.gdp.in);
                add_mx(bw.gdp.out);
            } else {
                add_mx(bw.sdsa.qkv);
                add_mx(bw.sdsa.out);
                add_mx(bw.sdsa.idx_q);
            }
            if (bw.b.moe >= 0) {
                add_mx(bw.moe.sh_up);
                add_mx(bw.moe.sh_down);
            }
        }
        if (mtp_) {
            add_mx(mtp_w_.eh);
            add_mx(mtp_w_.sdsa.qkv);
            add_mx(mtp_w_.sdsa.out);
            add_mx(mtp_w_.sdsa.idx_q);
            add_mx(mtp_w_.moe.sh_up);
            add_mx(mtp_w_.moe.sh_down);
        }
        uint64_t max_bytes = 0;
        for (const Mx8* m : planar_mats) max_bytes = std::max(max_bytes, mx8_bytes(m->rows, m->K));
        if (max_bytes > 0) {
            void* tmp = nullptr;
            const cudaError_t alloc_err = cudaMalloc(&tmp, max_bytes);
            if (alloc_err == cudaSuccess) {
                struct FreeOnExit {
                    void* ptr;
                    ~FreeOnExit() { if (ptr) cudaFree(ptr); }
                } guard{tmp};
                try {
                    for (Mx8* m : planar_mats) {
                        const size_t b = (size_t) mx8_bytes(m->rows, m->K);
                        basalt::kernels::native_mxfp8_pack_planar(m->w, tmp, (int) m->K, (int) m->rows, nullptr);
                        const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(m->w), tmp, b, cudaMemcpyDeviceToDevice, nullptr);
                        if (ce != cudaSuccess) return fail(std::string("planar MXFP8 repack copy failed: ") + cudaGetErrorString(ce));
                    }
                    const cudaError_t se = cudaDeviceSynchronize();
                    if (se != cudaSuccess) return fail(std::string("planar MXFP8 repack sync failed: ") + cudaGetErrorString(se));
                    for (Mx8* m : planar_mats) m->planar = true;
                } catch (const std::exception& e) {
                    return fail(std::string("planar MXFP8 repack failed: ") + e.what());
                }
            } else if (alloc_err == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                basalt::log::warn("basalt mistral5", "planar MXFP8 repack skipped (no %.1f MiB transient scratch)",
                                  (double) max_bytes / (double) kMiB);
            } else {
                return fail(std::string("planar MXFP8 scratch allocation failed: ") + cudaGetErrorString(alloc_err));
            }
        }
    }
    if (dmap_) {   // the head's rows are on the card now
        kernels::gather_rows(head_.w, (int64_t) mx8_bytes(1, head_.K), dmap_, dhead_.rows, const_cast<uint8_t*>(dhead_.w), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("the draft head's rows did not copy");
    }
    if (head_screen_) {   // the draft head is on the card now
        basalt::kernels::mx_screen_pack(draft_head().w, (int) pack_.geo.n_embd, draft_head().rows, head_screen_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("the draft head's copy failed");
    }
    if (head_vproxy_ && vhead_ws_) {
        if (cudaMemset(vhead_ws_, 0, basalt::kernels::mx_vhead_scratch_bytes()) != cudaSuccess) {
            free_vhead();
            cudaGetLastError();
        } else {
            basalt::kernels::mx_vproxy_pack(head_.w, (int) pack_.geo.n_embd, head_.rows, head_vproxy_, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                free_vhead();
                cudaGetLastError();
            }
        }
    }
    if (!shared_init(err)) return fail(err);
    for (int i = 0; i < slots_; ++i) {
        auto s = make_session(*this, err);
        if (!s) return fail(err);
        sessions.push_back(std::move(s));
    }
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) {
            free_vhead();
            return r;
        }
    return {};
}

uint64_t Mistral5Model::prompt_room() const {
    const uint64_t held = prompt_->held_bytes();
    return prompt_reserve_bytes_ > held ? prompt_reserve_bytes_ - held : 0;
}

}  // namespace basalt::models::mistral5
