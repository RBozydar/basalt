// src/models/mistral5/kernels/moe_ring.cu - the experts off the card: the ring that hands a window's rows to the host and the merge
// that takes the host's rows back (basalt/models/mistral5/kernels.hpp).
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/doorbell.cuh"

#include "peer_flags.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kRingThreads = 256;
constexpr int kWarmBlocks = 64;        // L2-warming blocks for small regions (<= 16 MiB)
constexpr int kWarmBlocksWide = 128;   // L2-warming blocks for multi-tensor warming (> 16 MiB)
constexpr size_t kWarmDefaultCap = 80ull << 20;   // fallback L2 warm cap when device L2 size is unavailable

struct WarmArgs {
    const char* ptr[kWarmMaxRegions] = {};
    size_t lines[kWarmMaxRegions] = {};
    int count = 0;
};

size_t l2_warm_cap(cudaStream_t stream) {
    static std::atomic<size_t> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return kWarmDefaultCap;
    }
    if (dev < 0 || dev >= 64) return kWarmDefaultCap;
    size_t v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2 > 0) {
            // Keep warmed bytes within ~5/6 of L2 so later regions do not evict the first region.
            v = std::min(kWarmDefaultCap, ((size_t) l2 * 5u) / 6u);
        } else {
            (void) cudaGetLastError();
            v = kWarmDefaultCap;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v;
}

// Deadlock-free backoff poll for non-leader blocks so only the first host-waiting block polls PCIe at full rate.
__device__ __forceinline__ bool doorbell_spin_backoff(const uint32_t* flag, uint32_t want, const uint32_t* abort,
                                                      int abort_every, uint32_t sleep_ns, uint32_t max_sleep_ns) {
    int until_abort = abort_every;
    for (;;) {
        if (bk::doorbell_load_relaxed(flag) == want) {
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
            return true;
        }
        if (abort && --until_abort == 0) {
            if (bk::doorbell_load_relaxed(abort)) return false;
            until_abort = abort_every;
        }
        __nanosleep(sleep_ns);
        const uint32_t doubled = sleep_ns << 1;
        sleep_ns = doubled < max_sleep_ns ? doubled : max_sleep_ns;
    }
}

__global__ void __launch_bounds__(kRingThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                const unsigned long long* __restrict__ tab,
                                                                const float* __restrict__ x, int width, int layer, float* x_m,
                                                                int32_t* ids_m, MoeBell* bell, uint32_t* seq, uint32_t mode,
                                                                const uint8_t* __restrict__ has) {
    namespace bk = basalt::kernels;
    __shared__ uint32_t off_rows[kBatchCap / 32], stopped;
    const int n = rows * k;
    if (threadIdx.x < kBatchCap / 32) off_rows[threadIdx.x] = 0;
    int any = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e] && !(has && has[e])) {   // (the peer card's pairs, where `has` says so, do not ring)
            atomicOr(&off_rows[i / k / 32], 1u << (i / k % 32));
            any = 1;
        }
    }
    if (!__syncthreads_or(any)) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
    }
    // Another warp can read the host flag while the first advances the ticket.
    if (threadIdx.x == 32) stopped = bk::doorbell_load_acquire(&bell->abort);
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        ids_m[i] = has && e >= 0 && has[e] ? -1 : e;   // the peer card's pairs are not the host's
    }
    for (int r = 0; r < rows; ++r) {
        if (!(off_rows[r / 32] >> (r % 32) & 1)) continue;
        const float* src = x + (size_t) r * width;
        float* dst = x_m + (size_t) r * width;
        if (width == 3 * kRingThreads) {
            const int t = threadIdx.x;
            const float a = src[t], b = src[t + kRingThreads], c = src[t + 2 * kRingThreads];
            dst[t] = a, dst[t + kRingThreads] = b, dst[t + 2 * kRingThreads] = c;
        } else {
            for (int c = threadIdx.x; c < width; c += kRingThreads) dst[c] = src[c];
        }
    }
    if (threadIdx.x == 0) bk::doorbell_store_relaxed(&bell->ticket, ticket);
    // The barrier orders every writer before thread zero publishes the ring. Its system-scope
    // release makes those stores visible to the host thread that acquires ring.
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->ring, mode | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kRingThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                                 const unsigned long long* __restrict__ tab,
                                                                 const float* host_rows, float* __restrict__ out, int width,
                                                                 MoeBell* bell, const uint32_t* seq, int n,
                                                                 WarmArgs warm, PeerLink link) {
    namespace bk = basalt::kernels;
    const int p = blockIdx.x;
    if (p >= n) {   // a warming block: the next weights into L2 while a pair waits on the host
        int off = 0;
        for (int i = threadIdx.x; i < n; i += kRingThreads) off |= ids[i] >= 0 && !tab[ids[i]] && !(link.has && link.has[ids[i]]);
        if (!__syncthreads_or(off)) return;
        const int wb = p - n, nwb = (int) gridDim.x - n;
        for (int r = 0; r < warm.count; ++r) {
            const size_t lines = warm.lines[r];
            const size_t per = (lines + (size_t) nwb - 1) / (size_t) nwb;
            const size_t l0 = (size_t) wb * per, l1 = l0 + per < lines ? l0 + per : lines;
            const char* base = warm.ptr[r];
            for (size_t l = l0 + threadIdx.x; l < l1; l += kRingThreads)
                asm volatile("prefetch.global.L2 [%0];" ::"l"(base + l * 128));
        }
        return;
    }
    const int e = ids[p];
    if (e < 0 || tab[e]) return;
    const bool peer = link.has != nullptr && link.has[e];   // the peer card's pair: its flag was waited for (peer_wait)
    __shared__ uint32_t taken;
    if (threadIdx.x == 0) {
        if (peer) {
            taken = load_flag(link.done) >= load_flag(link.sent);
        } else {
            bool leader = true;
            for (int q = 0; q < p; ++q) {
                const int eq = ids[q];
                if (eq >= 0 && !tab[eq] && !(link.has && link.has[eq])) {
                    leader = false;
                    break;
                }
            }
            const uint32_t want = *seq;
            taken = leader ? bk::doorbell_spin(&bell->done, want, &bell->abort, 8)
                           : doorbell_spin_backoff(&bell->done, want, &bell->abort, 4, 200u, 4000u);
        }
    }
    __syncthreads();
    if (!taken) return;
    const float* src = peer ? link.rows : host_rows;
    float* o = out + (size_t) p * width;
    src += (size_t) p * width;
    if (width == 3 * kRingThreads) {
        const int t = threadIdx.x;
        const float x = __ldcv(src + t), y = __ldcv(src + t + kRingThreads), z = __ldcv(src + t + 2 * kRingThreads);
        o[t] = x, o[t + kRingThreads] = y, o[t + 2 * kRingThreads] = z;
    } else {
        for (int c = threadIdx.x; c < width; c += kRingThreads) o[c] = __ldcv(src + c);
    }
}

}  // namespace

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream, bool peer_only, const uint8_t* peer_has) {
    if (rows <= 0) return;
    if (rows > kBatchCap || rows * k > 16 * kBatchCap || layer < 0 || layer > 0xff)
        throw std::runtime_error("mistral5 moe_ring: rows, pairs or layer");
    moe_ring_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(ids, rows, k, tab, x, width, layer, x_m, ids_m, bell, seq,
                                                                   peer_only ? 3u : 1u, peer_only ? nullptr : peer_has);
    check("moe_ring");
}

void moe_merge_warm(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows,
                    float* out, int width, MoeBell* bell, const uint32_t* seq, void* stream,
                    const WarmRegion* regions, int n_regions, const PeerLink& link) {
    if (rows <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    WarmArgs wa{};
    size_t total_bytes = 0;
    if (regions && n_regions > 0) {
        size_t budget = l2_warm_cap(st);
        const int lim = std::min(n_regions, kWarmMaxRegions);
        for (int i = 0; i < lim && budget >= 128; ++i) {
            if (!regions[i].ptr || regions[i].bytes < 128) continue;
            const size_t take = std::min(regions[i].bytes, budget);
            const size_t lines = take / 128;
            if (lines == 0) continue;
            wa.ptr[wa.count] = static_cast<const char*>(regions[i].ptr);
            wa.lines[wa.count] = lines;
            ++wa.count;
            total_bytes += lines * 128;
            budget -= lines * 128;
        }
    }
    // The return buffer is shared by the layers: wait once on this stream even for a layer without peer picks, so the next
    // layer's copy cannot overwrite it while an earlier one is still in flight.
    if (link.has) peer_wait(link, stream, wa.count ? wa.ptr[0] : nullptr, wa.count ? wa.lines[0] * 128 : 0);
    const int n = rows * k;
    const int warmers = wa.count == 0 ? 0 : (total_bytes > (16ull << 20) ? kWarmBlocksWide : kWarmBlocks);
    moe_merge_kernel<<<(unsigned) (n + warmers), kRingThreads, 0, st>>>(ids, tab, host_rows, out, width, bell, seq, n, wa,
                                                                        link);
    check("moe_merge");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream, const void* warm, size_t warm_bytes,
               const PeerLink& link) {
    const WarmRegion r{warm, warm_bytes};
    moe_merge_warm(ids, rows, k, tab, host_rows, out, width, bell, seq, stream, warm && warm_bytes >= 128 ? &r : nullptr,
                   warm && warm_bytes >= 128 ? 1 : 0, link);
}

}  // namespace basalt::models::mistral5
