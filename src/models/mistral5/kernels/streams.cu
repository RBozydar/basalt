// src/models/mistral5/kernels/streams.cu - the wide residual's step: a sublayer's write into the streams and the next
// reads through their norms, one launch; and the squared ReLU with its q8_1 codes
// (basalt/models/mistral5/kernels.hpp). One CTA of kSplit * kThreads (1,024) threads per row: each slice of kThreads
// holds consecutive strides of the row, and the norms' sums reduce in a fixed order (warps in order within each slice,
// then slices 0..kSplit-1 in order), so a row's bits never depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "q8_1_put.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kSplit = 8;
constexpr int kThreads = 128;
constexpr int kPer = 4;        // values a thread at most: rows of up to kSplit * kThreads * kPer = 4,096

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

struct StepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

// One CTA of kSplit * kThreads threads per row, specialized on Width (3072 -> per=3, no bounds checks), WRITE, READS,
// and direct MXFP8 output. Sigmoid/retain coefficients are computed once in warp 0 into shared memory before pdl_wait
// (bit-exact with device sigmoidf); reduction order is warp XOR -> slice warps 0..3 -> slices 0..7.
template <int Width, bool WRITE, int READS, bool MX>
__global__ void __launch_bounds__(kSplit * kThreads) step_rows_kernel(const StepArgs a) {
    static_assert(Width % (kSplit * kThreads) == 0);
    static_assert(READS >= 0 && READS <= 2);
    static_assert(!MX || READS == 1);
    constexpr bool full = Width != 0;
    constexpr int per = full ? Width / (kSplit * kThreads) : kPer;
    __shared__ float s_wr[kStreams];
    __shared__ float s_ret[kStreams];
    __shared__ float s_f[READS > 0 ? READS : 1][kStreams];
    __shared__ float2 part[kSplit][kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    __shared__ float s_inv[READS > 0 ? READS : 1];

    const int tid = (int) threadIdx.x;
    // Compute the 3 stream gate/retain/read scalars once in warp 0 during the predecessor's PDL tail.
    if (tid < kStreams) {
        if constexpr (WRITE) {
            s_wr[tid] = 2.0f * sigmoidf(a.write[tid]);
            s_ret[tid] = 1.0f - a.max_forget * sigmoidf(-a.retain[tid]);
        }
        if constexpr (READS >= 1) s_f[0][tid] = sigmoidf(a.read[0].logit[tid]);
        if constexpr (READS >= 2) s_f[1][tid] = sigmoidf(a.read[1].logit[tid]);
    }
    __syncthreads();
    bk::pdl_wait();

    const int r = (int) blockIdx.x;
    const int W = full ? Width : a.width;
    const int n = full ? (Width / kSplit) : (W / kSplit);
    const int sl = tid >> 7, tt = tid & 127;
    const int base = sl * n;
    float* x = a.streams + (size_t) r * kStreams * W;

    float wr[kStreams], ret[kStreams];
    if constexpr (WRITE) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = s_wr[s];
            ret[s] = s_ret[s];
        }
    }

    if constexpr (READS == 0) {
#pragma unroll
        for (int k = 0; k < per; ++k) {
            if constexpr (!full) {
                if (tt + k * kThreads >= n) break;
            }
            const int i = base + tt + k * kThreads;
            float u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const float xs = x[(size_t) s * W + i] * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
        }
        bk::pdl_launch_dependents();
        return;
    } else {
        float v[kStreams][per];
#pragma unroll
        for (int k = 0; k < per; ++k) {
            if constexpr (!full) {
                if (tt + k * kThreads >= n) break;
            }
            const int i = base + tt + k * kThreads;
            float u = 0.f;
            if constexpr (WRITE) {
                u = a.update[(size_t) r * W + i];
                if (a.update2) u += a.update2[(size_t) r * W + i];
            }
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                float xs = x[(size_t) s * W + i];
                if constexpr (WRITE) {
                    xs = xs * ret[s] + u * wr[s];
                    x[(size_t) s * W + i] = xs;
                }
                v[s][k] = xs;
            }
        }
        bk::pdl_launch_dependents();

        float f[READS][kStreams];
#pragma unroll
        for (int j = 0; j < READS; ++j)
#pragma unroll
            for (int s = 0; s < kStreams; ++s) f[j][s] = s_f[j][s];

        float o[READS][per];
        float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
        for (int k = 0; k < per; ++k) {
            const bool in = full || (tt + k * kThreads < n);
            {
                float t = 0.f;
                if (in)
#pragma unroll
                    for (int s = 0; s < kStreams; ++s) t += f[0][s] * v[s][k];
                o[0][k] = t;
                ss0 += t * t;
            }
            if constexpr (READS == 2) {
                float t = 0.f;
                if (in)
#pragma unroll
                    for (int s = 0; s < kStreams; ++s) t += f[1][s] * v[s][k];
                o[1][k] = t;
                ss1 += t * t;
            }
        }
#pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) {
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, o2);
            if constexpr (READS == 2) ss1 += __shfl_xor_sync(0xffffffffu, ss1, o2);
        }
        if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss0, ss1);
        __syncthreads();
        if (tid < 32) {
            if (tid < kSplit) {
                float t0 = 0.f, t1 = 0.f;
#pragma unroll
                for (int w = 0; w < kThreads / 32; ++w) {
                    t0 += part[tid][w].x;
                    if constexpr (READS == 2) t1 += part[tid][w].y;
                }
                slice_sum[tid] = make_float2(t0, t1);
            }
            __syncwarp();
            if (tid == 0) {
                float tot0 = 0.f, tot1 = 0.f;
#pragma unroll
                for (int b = 0; b < kSplit; ++b) {
                    tot0 += slice_sum[b].x;
                    if constexpr (READS == 2) tot1 += slice_sum[b].y;
                }
                s_inv[0] = 1.0f / sqrtf(tot0 / (float) W + a.eps);
                if constexpr (READS == 2) s_inv[1] = 1.0f / sqrtf(tot1 / (float) W + a.eps);
            }
        }
        __syncthreads();

#pragma unroll
        for (int j = 0; j < READS; ++j) {
            const float inv = s_inv[j];
            const StreamRead& rd = a.read[j];
#pragma unroll
            for (int k = 0; k < per; ++k) {
                if constexpr (!full) {
                    if (tt + k * kThreads >= n) break;
                }
                const int i = base + tt + k * kThreads;
                const float y = o[j][k] * inv * rd.norm[i];
                const size_t col = (size_t) r * W + i;
                if constexpr (MX) {
                    prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
                } else if (rd.out_bf16) {
                    // Each projection rounds the normed value directly, before it leaves the register.
                    rd.out_bf16[col] = bk::bf16_from_f32(y);
                    prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
                } else if (rd.out_mx) {
                    prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
                } else {
                    if (rd.out) rd.out[col] = y;
                    if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
                }
            }
        }
    }
}

template <int Width>
void dispatch_step(const StepArgs& a, int rows, bool write, int n_reads, bool mx, cudaStream_t s) {
    const dim3 grid((unsigned) rows), block(kSplit * kThreads);
    if (n_reads == 0) {
        if (write) bk::launch_pdl(step_rows_kernel<Width, true, 0, false>, grid, block, 0, s, a);
    } else if (n_reads == 1) {
        if (write) {
            if (mx) bk::launch_pdl(step_rows_kernel<Width, true, 1, true>, grid, block, 0, s, a);
            else bk::launch_pdl(step_rows_kernel<Width, true, 1, false>, grid, block, 0, s, a);
        } else {
            if (mx) bk::launch_pdl(step_rows_kernel<Width, false, 1, true>, grid, block, 0, s, a);
            else bk::launch_pdl(step_rows_kernel<Width, false, 1, false>, grid, block, 0, s, a);
        }
    } else {
        if (write) bk::launch_pdl(step_rows_kernel<Width, true, 2, false>, grid, block, 0, s, a);
        else bk::launch_pdl(step_rows_kernel<Width, false, 2, false>, grid, block, 0, s, a);
    }
}

// y = relu(cap tanh(x / cap))^2 and its q8_1 codes: a warp a block of 32 values
__global__ void relu2_q8_1_kernel(const float* x, float* __restrict__ y, Q81* __restrict__ yq, int64_t n,
                                  float cap) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f);
    const float r = __fmul_rn(v, v);
    if (y) y[i] = r;
    q8_1_put(r, yq, i);
}

}  // namespace

void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    if (n % 32 != 0) throw std::runtime_error("mistral5 relu2_q8_1: a multiple of 32 values");
    bk::launch_pdl(relu2_q8_1_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, x, y,
                   static_cast<Q81*>(yq), n, cap);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 relu2_q8_1: ") + cudaGetErrorString(e));
}

void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kThreads * kPer || n_reads < 0 || n_reads > 2 ||
        (write && !update))
        throw std::runtime_error("mistral5 stream_step: width, reads or update");
    StepArgs a{streams, update, update2, write, retain, max_forget, eps, width, n_reads, {}};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    const bool mx = n_reads == 1 && reads[0].out_mx && !reads[0].out_bf16;
    if (width == 3072) dispatch_step<3072>(a, rows, write != nullptr, n_reads, mx, (cudaStream_t) stream);
    else dispatch_step<0>(a, rows, write != nullptr, n_reads, mx, (cudaStream_t) stream);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 stream_step: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
