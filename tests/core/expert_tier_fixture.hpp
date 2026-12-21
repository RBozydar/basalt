// Host model and scratch checks for expert_tier_test.cpp.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

// The test translation unit supplies CHECK to record assertion failures.
namespace {

constexpr int kLayers = 3, kExperts = 48, kSlots = 8, kDim = 256, kQ4K = 12;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

// a skewed draw: the low ids are hot
int draw(Lcg& r) {
    const uint32_t a = r.next() % kExperts, b = r.next() % kExperts;
    return (int) std::min(a, b);
}

// the rule on the host: per layer an LRU of kSlots experts seeded 0..kSlots-1 (0 the newest), a miss counted per expert,
// the k-th use admitting it in place of the least recently used, the counts halving at every 128-token boundary
struct Model {
    int k;
    uint64_t token = 0, tick = 0;
    std::vector<std::vector<std::pair<int, uint64_t>>> res;   // [layer] (expert, stamp)
    std::vector<uint16_t> uses;
    int64_t hits = 0, misses = 0;
    explicit Model(int k_) : k(k_), res(kLayers), uses((size_t) kLayers * kExperts, 0) {
        for (auto& l : res)
            for (int e = 0; e < kSlots; ++e) l.push_back({e, (uint64_t) (kExperts - e)});
        tick = kExperts;
    }
    void begin() {
        if (token / 128 != (token + 1) / 128)
            for (uint16_t& u : uses) u >>= 1;
        ++token;
    }
    void look(int layer, int e) {
        const uint64_t now = ++tick;
        for (auto& [ex, st] : res[(size_t) layer])
            if (ex == e) {
                st = now;
                ++hits;
                return;
            }
        ++misses;
        uint16_t& u = uses[(size_t) layer * kExperts + e];
        if (++u < (uint16_t) k) return;
        u = 0;
        auto victim = res[(size_t) layer].begin();
        for (auto it = res[(size_t) layer].begin(); it != res[(size_t) layer].end(); ++it)
            if (it->second < victim->second) victim = it;
        *victim = {e, now};
    }
};

std::vector<int> resident_ids(const core::ExpertTier& tier, int layers) {
    std::vector<int> ids;
    for (int l = 0; l < layers; ++l)
        for (int e = 0; e < kExperts; ++e)
            if (tier.locate(l, e).dev) ids.push_back(l * kExperts + e);
    return ids;
}

// Touch one seed in the tail to force a move. The other layers keep their cold profile order.
void scratch_round_trip(core::ExpertTier& tier, int layers, int32_t tail, uint64_t borrow, std::string& err) {
    const int64_t full = tier.slots();
    const auto before = resident_ids(tier, layers);
    CHECK((int64_t) before.size() == full);
    if ((int64_t) before.size() != full) return;
    const uint8_t* src = tier.locate(0, tail).dev;
    CHECK(src != nullptr);
    tier.begin_token(1);
    core::ExpertTier::Lookup lk;
    CHECK(tier.lookup(0, &tail, 1, lk, err));
    const auto stamps = [&] {
        int32_t ids[kExperts];
        for (int e = 0; e < kExperts; ++e) ids[e] = e;
        std::vector<uint64_t> out((size_t) layers * kExperts);
        for (int l = 0; l < layers; ++l) tier.stamps_of(l, ids, kExperts, out.data() + l * kExperts);
        return out;
    };
    const auto prior = stamps();
    CHECK(prior[tail] > prior[0] && prior[0] > prior[1]);
    size_t free_b = 0, total_b = 0;
    CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
    CHECK(tier.lend(free_b - tier.free_floor() + borrow, /*scratch=*/true));
    CHECK(tier.lent_bytes() > 0 && tier.slots() > 0 && tier.slots() < full);
    if (!tier.lent_bytes()) return;
    CHECK(tier.locate(0, tail).dev && tier.locate(0, tail).dev != src);
    for (int l = 1; l < layers; ++l) CHECK(tier.locate(l, 0).dev != nullptr);
    CHECK(cudaMemset(tier.lent_data(), 0x5a, tier.lent_bytes()) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(tier.reclaim(err, /*restore=*/true));
    const auto after = resident_ids(tier, layers);
    CHECK(tier.slots() == full && (int64_t) after.size() == full);
    CHECK(after == before);
    CHECK(stamps() == prior);
}

}  // namespace
