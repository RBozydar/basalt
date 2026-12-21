// src/models/mistral5/vhead_policy_test.cpp - CPU unit tests for mistral5 MXFP8 verify-head dispatch guards,
// batch eligibility, lazy exact-head recomputation, and VRAM proxy budget arithmetic.
#include "models/mistral5/vhead_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace m5 = basalt::models::mistral5;

namespace {
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        g_fail = 1;
    }
}

m5::VheadEligibility base_ok() {
    m5::VheadEligibility e;
    e.has_proxy = true;
    e.has_ws = true;
    e.shape_supported = true;
    e.greedy = true;
    return e;
}

m5::VheadProxyBudget base_budget() {
    constexpr uint64_t kMiB = 1024ull * 1024ull;
    m5::VheadProxyBudget b;
    b.head_supported = true;
    b.free_bytes = 6000 * kMiB;
    b.need_bytes = 1200 * kMiB;
    b.reserve_bytes = 512 * kMiB;
    b.tier_headroom_bytes = 512 * kMiB;
    b.proxy_bytes = 240 * kMiB;
    b.ws_bytes = 256 * 1024;
    return b;
}
}  // namespace

int main() {
    // Solo eligibility: greedy & narrow top_k allowed; wide top_k, logits, bias, mask, penalties refused.
    {
        auto e = base_ok();
        check(m5::vhead_eligible(e), "greedy eligible");

        e = base_ok();
        e.greedy = false;
        e.narrow_top_k = true;
        check(m5::vhead_eligible(e), "narrow top_k eligible");

        e = base_ok();
        e.greedy = false;
        e.narrow_top_k = false;
        check(!m5::vhead_eligible(e), "wide top_k refused");

        e = base_ok();
        e.want_logits = true;
        check(!m5::vhead_eligible(e), "want_logits refused");

        e = base_ok();
        e.has_proxy = false;
        check(!m5::vhead_eligible(e), "missing proxy refused");

        e = base_ok();
        e.has_ws = false;
        check(!m5::vhead_eligible(e), "missing ws refused");

        e = base_ok();
        e.shape_supported = false;
        check(!m5::vhead_eligible(e), "unsupported shape refused");

        e = base_ok();
        e.bias_on = true;
        check(!m5::vhead_eligible(e), "logit bias refused");

        e = base_ok();
        e.has_mask = true;
        check(!m5::vhead_eligible(e), "allow_mask refused");

        e = base_ok();
        e.has_penalties = true;
        check(!m5::vhead_eligible(e), "penalties refused");
    }

    // Batch eligibility: all active head slots must be eligible; non-head slots ignored.
    {
        const m5::VheadBatchSlot ok_slots[3] = {{4, true}, {0, false}, {1, true}};
        check(m5::vhead_batch_eligible(true, true, true, ok_slots, 3), "batch eligible with inactive ineligible slot");
        check(!m5::vhead_batch_eligible(false, true, true, ok_slots, 3), "batch refused without proxy");
        check(!m5::vhead_batch_eligible(true, false, true, ok_slots, 3), "batch refused without ws");
        check(!m5::vhead_batch_eligible(true, true, false, ok_slots, 3), "batch refused with unsupported shape");

        const m5::VheadBatchSlot bad_slots[2] = {{2, true}, {1, false}};
        check(!m5::vhead_batch_eligible(true, true, true, bad_slots, 2), "batch refused when active slot ineligible");
    }

    // Lazy exact-recompute state transitions: recomputes once, stays exact on repeated calls, propagates errors.
    {
        m5::VheadLazyState st;
        int calls = 0;
        int last_rows = 0;
        std::string err;

        st.record(false, 4, 4);
        check(st.ensure_exact([&](int r, std::string&) { ++calls; last_rows = r; return true; }, err),
              "exact state is a no-op");
        check(calls == 0, "exact state did not invoke recompute");

        st.record(true, 3, 3);
        check(st.tap_row0 == 0, "all head rows start at the first tap");
        check(st.ensure_exact([&](int r, std::string&) { ++calls; last_rows = r; return true; }, err),
              "approx state recomputes");
        check(calls == 1 && last_rows == 3 && !st.approx, "recomputed once with 3 rows and cleared approx");

        check(st.ensure_exact([&](int r, std::string&) { ++calls; last_rows = r; return true; }, err),
              "second ensure_exact is a no-op");
        check(calls == 1, "still only 1 recompute");

        st.record(true, 1, 16);
        check(st.tap_row0 == 15, "last-row head retains its tap offset after the window settles");
        check(!st.ensure_exact([&](int, std::string& e) { e = "boom"; return false; }, err),
              "failed recompute returns false");
        check(err == "boom" && st.approx, "failed recompute keeps approx=true");

        st.record(true, 2, 1);
        check(!st.ensure_exact([&](int, std::string&) { return true; }, err), "head exceeds available taps");

        st.record(true, 0, 0);
        err.clear();
        check(!st.ensure_exact([&](int, std::string&) { return true; }, err), "zero rows fails");
        check(!err.empty(), "zero rows sets error");
    }

    // Proxy VRAM budget rule: fits with headroom, refuses when tight or unsupported, safe against underflow.
    {
        auto b = base_budget();
        check(m5::vhead_proxy_fits(b), "12 GiB typical budget fits");

        b = base_budget();
        b.head_supported = false;
        check(!m5::vhead_proxy_fits(b), "unsupported head refused");

        b = base_budget();
        b.free_bytes = b.need_bytes + b.reserve_bytes + b.tier_headroom_bytes + b.proxy_bytes + b.ws_bytes;
        check(m5::vhead_proxy_fits(b), "exact boundary fits");

        b.free_bytes -= 1;
        check(!m5::vhead_proxy_fits(b), "1 byte under boundary refused");

        b = base_budget();
        b.free_bytes = 100;
        check(!m5::vhead_proxy_fits(b), "free < reserve does not underflow");

        b = base_budget();
        b.proxy_bytes = 0;
        check(!m5::vhead_proxy_fits(b), "zero proxy refused");

        b = base_budget();
        b.explicit_tier_bytes = b.free_bytes - b.need_bytes - b.reserve_bytes;
        check(!m5::vhead_proxy_fits(b), "explicit expert slots take priority over proxy");
        b.explicit_tier_bytes -= b.proxy_bytes + b.ws_bytes;
        check(m5::vhead_proxy_fits(b), "proxy fits beside all explicit expert slots at exact boundary");
        ++b.explicit_tier_bytes;
        check(!m5::vhead_proxy_fits(b), "proxy cannot displace one byte of explicit slots");

        b = base_budget();
        b.explicit_tier_bytes = 1;
        b.free_bytes = b.need_bytes + b.reserve_bytes + b.tier_headroom_bytes + b.proxy_bytes + b.ws_bytes;
        check(m5::vhead_proxy_fits(b), "small explicit placement preserves minimum tier headroom");
        --b.free_bytes;
        check(!m5::vhead_proxy_fits(b), "explicit placement does not replace minimum headroom");

        constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
        b = base_budget();
        b.free_bytes = max;
        b.explicit_tier_bytes = max;
        check(!m5::vhead_proxy_fits(b), "maximum explicit bytes cannot overflow the budget");
        b.explicit_tier_bytes = max - b.need_bytes - b.reserve_bytes - b.proxy_bytes - b.ws_bytes;
        check(m5::vhead_proxy_fits(b), "maximum free bytes fit an exact explicit boundary");
        ++b.ws_bytes;
        check(!m5::vhead_proxy_fits(b), "maximum free bytes reject a one-byte excess");
        b = base_budget();
        b.free_bytes = max;
        b.proxy_bytes = max;
        check(!m5::vhead_proxy_fits(b), "proxy plus workspace cannot overflow");

        check(m5::vhead_explicit_tier_bytes(0, -1, 3, 8, 100) == 0, "auto-sizing has no explicit bytes");
        check(m5::vhead_explicit_tier_bytes(11, -1, 3, 8, 100) == 900, "expert cache rounds down per layer");
        check(m5::vhead_explicit_tier_bytes(100, -1, 3, 8, 100) == 2400, "expert cache stops at all experts");
        check(m5::vhead_explicit_tier_bytes(0, 4, 3, 8, 100) == 1200, "diagnostic cap is per layer");
        check(m5::vhead_explicit_tier_bytes(0, 0, 3, 8, 100) == 0, "zero diagnostic cap requests no slots");
        check(m5::vhead_explicit_tier_bytes(12, 2, 3, 8, 100) == 1200, "diagnostic cap cannot trim exact cache request");
        check(m5::vhead_explicit_tier_bytes(12, -1, 3, 8, max) == max, "explicit slot bytes saturate on overflow");
    }

    // Minimum tier budget: floor, invalid geometry, saturation, and a tight-card startup.
    {
        constexpr uint64_t kMiB = 1ull << 20;
        constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
        constexpr uint64_t margin = 128 * kMiB;
        check(m5::vhead_min_tier_bytes(1, 1, 1) == 512 * kMiB, "default tier floor");
        check(m5::vhead_min_tier_bytes(0, 10, max) == 512 * kMiB, "zero layers use floor");
        check(m5::vhead_min_tier_bytes(29, -1, max) == 512 * kMiB, "negative top_k uses floor");
        check(m5::vhead_min_tier_bytes(-1, 10, max, 0) == margin, "negative layers keep margin");
        check(m5::vhead_min_tier_bytes(29, 0, max, 0) == margin, "zero top_k keeps margin");
        check(m5::vhead_min_tier_bytes(29, 10, 0, 0) == margin, "zero slot keeps margin");
        check(m5::vhead_min_tier_bytes(1, 1, 1, max) == max, "custom tier floor");
        check(m5::vhead_min_tier_bytes(2, 1, max) == max, "slot multiplication saturates");
        check(m5::vhead_min_tier_bytes(1, 1, max - margin) == max, "exact maximum with margin");
        check(m5::vhead_min_tier_bytes(1, 1, max - margin + 1) == max, "margin addition saturates");
        const int max_int = std::numeric_limits<int>::max();
        check(m5::vhead_min_tier_bytes(max_int, max_int, 1, 0) ==
                  (uint64_t) max_int * (uint64_t) max_int + margin, "slot count uses wide multiplication");

        constexpr uint64_t slot = 3342336;
        constexpr uint64_t copies = 29ull * 10 * slot;
        auto b = base_budget();
        b.tier_headroom_bytes = m5::vhead_min_tier_bytes(29, 10, slot);
        check(b.tier_headroom_bytes == copies + margin, "Nano tier keeps routed copies plus margin");
        b.free_bytes = b.need_bytes + b.reserve_bytes + 1024 * kMiB;
        check(!m5::vhead_proxy_fits(b), "Nano 1024 MiB refuses optional proxy");
        check(1024 * kMiB >= copies, "Nano 1024 MiB still fits ten copies per layer");
        b.free_bytes = b.need_bytes + b.reserve_bytes + 1400 * kMiB;
        check(m5::vhead_proxy_fits(b), "Nano 1400 MiB allows optional proxy");
        check(1400 * kMiB - b.proxy_bytes - b.ws_bytes >= copies + margin,
              "Nano proxy leaves minimum tier and margin intact");
    }

    if (g_fail == 0) std::printf("mistral5_vhead_policy_test: OK\n");
    return g_fail;
}
