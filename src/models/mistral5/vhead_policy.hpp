// src/models/mistral5/vhead_policy.hpp - MXFP8 two-stage verify-head dispatch guards, proxy budget rule, and lazy
// exact-recompute state.  Free of CUDA so a CPU unit test drives every predicate and fallback transition directly.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace basalt::models::mistral5 {

struct VheadEligibility {
    bool want_logits = false;
    bool has_proxy = false;
    bool has_ws = false;
    bool shape_supported = false;
    bool bias_on = false;
    bool has_mask = false;
    bool has_penalties = false;
    bool greedy = false;
    bool narrow_top_k = false;
};

/// True when a session's head pass may run through the two-stage MXFP8 verify head (2-bit proxy screening + exact
/// MXFP8 rescoring of top candidates) rather than full-vocab exact native_mxfp8_mmvq.
inline bool vhead_eligible(const VheadEligibility& e) {
    if (e.want_logits || !e.has_proxy || !e.has_ws || !e.shape_supported) return false;
    if (e.bias_on || e.has_mask || e.has_penalties) return false;
    return e.greedy || e.narrow_top_k;
}

struct VheadBatchSlot {
    int head_rows = 0;
    bool eligible = false;
};

/// True when a batched head launch over `R` total rows may use `mx_vhead`: requires shared proxy, workspace, supported
/// batch geometry, and every slot with `head_rows > 0` individually eligible.
inline bool vhead_batch_eligible(bool has_proxy, bool has_ws, bool shape_supported, const VheadBatchSlot* slots,
                                 int n_slots) {
    if (!has_proxy || !has_ws || !shape_supported) return false;
    for (int i = 0; i < n_slots; ++i)
        if (slots[i].head_rows > 0 && !slots[i].eligible) return false;
    return true;
}

/// Tracks whether a session's current logits buffer holds approximate non-candidate entries from `mx_vhead` and lazily
/// promotes it to full-vocab exact `native_mxfp8_mmvq` logits once before `resample_row`, `row_logprobs`, or
/// `copy_logits`.
struct VheadLazyState {
    bool approx = false;
    int rows = 0;
    int tap_row0 = 0;   // settle() clears the window length before a draft or checkpoint, but keeps its taps

    void record(bool used_vhead, int n_rows, int window_rows) {
        approx = used_vhead;
        rows = n_rows;
        tap_row0 = window_rows - n_rows;
    }

    template <class RecomputeFn>
    bool ensure_exact(RecomputeFn&& recompute, std::string& err) {
        if (!approx) return true;
        if (rows <= 0 || tap_row0 < 0) {
            err = "cannot recompute exact head logits";
            return false;
        }
        if (!recompute(rows, err)) return false;
        approx = false;
        return true;
    }
};

struct VheadProxyBudget {
    bool head_supported = false;        ///< kernels::mx_vhead_supported(n_embd, n_vocab, 1)
    uint64_t free_bytes = 0;            ///< free device memory after dense weights, before open_tier()
    uint64_t need_bytes = 0;            ///< KV pool + slot state + shared scratch + module room
    uint64_t reserve_bytes = 0;         ///< VRAM reserve floor (--vram-reserve-mib)
    uint64_t tier_headroom_bytes = 0;   ///< minimum VRAM kept free for expert tier / runtime headroom
    uint64_t explicit_tier_bytes = 0;   ///< device slots requested explicitly; zero when auto-sizing
    uint64_t proxy_bytes = 0;           ///< mx_vproxy_bytes(n_embd, n_vocab)
    uint64_t ws_bytes = 0;              ///< mx_vhead_scratch_bytes()
};

/// Keep one routed token's expert copies per layer plus runtime and allocation-granule headroom.
inline uint64_t vhead_min_tier_bytes(int layers, int top_k, uint64_t slot, uint64_t floor_bytes = 512ull << 20) {
    constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
    constexpr uint64_t margin = 128ull << 20;
    const uint64_t slots = layers > 0 && top_k > 0 ? (uint64_t) layers * (uint64_t) top_k : 0;
    if (slots && slot > max / slots) return max;
    const uint64_t bytes = slots * slot;
    return std::max(floor_bytes, bytes > max - margin ? max : bytes + margin);
}

/// Device bytes of an explicit placement, matching the tier's whole-layer rounding and expert-count limit.
inline uint64_t vhead_explicit_tier_bytes(int64_t expert_cache, int64_t diag_tier_vram, int layers, int experts,
                                         uint64_t slot) {
    if (layers <= 0 || experts <= 0) return 0;
    const int64_t per_layer = expert_cache > 0 ? std::min<int64_t>(expert_cache / layers, experts)
                                             : std::clamp<int64_t>(diag_tier_vram, 0, experts);
    const uint64_t slots = (uint64_t) per_layer * (uint64_t) layers;
    if (slots && slot > std::numeric_limits<uint64_t>::max() / slots) return std::numeric_limits<uint64_t>::max();
    return slots * slot;
}

/// The optional proxy preserves the context, reserve, and at least the explicitly requested expert placement.
inline bool vhead_proxy_fits(const VheadProxyBudget& b) {
    if (!b.head_supported || b.proxy_bytes == 0 || b.ws_bytes == 0) return false;
    if (b.free_bytes < b.reserve_bytes) return false;
    uint64_t avail = b.free_bytes - b.reserve_bytes;
    if (avail < b.need_bytes) return false;
    avail -= b.need_bytes;
    const uint64_t tier = std::max(b.tier_headroom_bytes, b.explicit_tier_bytes);
    if (avail < tier) return false;
    avail -= tier;
    if (avail < b.proxy_bytes) return false;
    avail -= b.proxy_bytes;
    return avail >= b.ws_bytes;
}

}  // namespace basalt::models::mistral5
