// The mix of the hyper-connection streams at the input of a block.
#include "blocks.cuh"

constexpr int kMixThreads = 256;
constexpr int kMaxHc = 8;   // bounds the on-stack matrix in the split kernel

// One block per mixer output. The projection is only [n_hc*d_model, 3N+N*N]
// (16384 x 24 for Flash), so this is a thin matvec, not a hot path - it runs
// twice per layer against 43 layers of expert streaming.
extern "C" __global__ void ds_hc_mix(const __half *__restrict__ fn,
                         const float *__restrict__ streams,
                         float *__restrict__ mix, uint32_t n_in) {
    __shared__ float red[kMixThreads / 32];
    const uint32_t j = blockIdx.x;
    const __half *row = fn + size_t(j) * n_in;

    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_in; i += kMixThreads)
        acc += __half2float(row[i]) * streams[i];

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);

    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) red[warp] = acc;
    __syncthreads();

    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < kMixThreads / 32; i++) s += red[i];
        mix[j] = s;
    }
}

// Batched equivalent of k_rms_norm_noweight, but only stores the scalar
// inverse RMS. k_hc_mix_normalized_batched applies it to each activation as it
// is consumed, avoiding a [tokens][n_hc*d_model] normalized temporary.
extern "C" __global__ void ds_hc_rms_inv_batched(const float *__restrict__ streams,
                                     float *__restrict__ rms_inv,
                                     uint32_t n_in, float eps) {
    __shared__ float red[32];
    const float *x = streams + size_t(blockIdx.x) * n_in;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_in; i += blockDim.x)
        ss += x[i] * x[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (uint32_t i = 0; i < blockDim.x / 32; i++) t += red[i];
        rms_inv[blockIdx.x] = rsqrtf(t / float(n_in) + eps);
    }
}

extern "C" __global__ void ds_hc_mix_normalized_batched(
    const __half *__restrict__ fn, const float *__restrict__ streams,
    const float *__restrict__ rms_inv, float *__restrict__ mix,
    uint32_t n_in, uint32_t mix_width) {
    __shared__ float red[kMixThreads / 32];
    const uint32_t tok = blockIdx.y;
    const uint32_t j = blockIdx.x;
    const __half *row = fn + size_t(j) * n_in;
    const float *x = streams + size_t(tok) * n_in;
    const float inv = rms_inv[tok];

    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_in; i += kMixThreads) {
        // Keep the normalization multiply separate, matching the rounded f32
        // value materialized by the old per-token path.
        const float normalized = x[i] * inv;
        acc += __half2float(row[i]) * normalized;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < kMixThreads / 32; i++) s += red[i];
        mix[size_t(tok) * mix_width + j] = s;
    }
}

// Single thread: the whole job is 24 numbers and a 4x4 matrix. Parallelising it
// would cost more in synchronization than it saves.
//
// N is a template parameter so the matrix lives in REGISTERS. It used to be a
// runtime argument, which forced the 4x4 into `out` — i.e. global memory — and
// `colsum` into local memory. The 20 iterations then did ~80 dependent
// load/stores each, ~1600 serialized round trips on one thread with nothing to
// hide the latency behind, for ~1000 flops of actual arithmetic. That kernel
// was 22% of forward compute.
//
// Measured standalone at the model's N=4, 20 iterations:
//
//   global (was)             77.0 us    bit-identical baseline
//   __shared__               71.9 us    6% — the 64-byte matrix was already
//                                       hot in L1, so shared buys ~nothing
//   templated registers      26.7 us    2.9x, max|diff| 0        <- this
//   + reciprocal-multiply    15.4 us    5.0x, max|diff| 8.9e-08
//   warp-parallel (16 lanes) 10.8 us    7.2x, max|diff| 6.0e-08
//
// The last two are faster but not bit-identical, and end to end they are worth
// only ~1.7 and ~2.4 further points of prefill throughput — the kernel is ~10%
// of prefill wall time, not 22%. In a project with no reference oracle that is
// not a good trade, so the bit-identical one wins; §6.6 made the same call.
// The warp-parallel variant also only works while N*N <= 32.
//
// The real remaining win here is batching across tokens (one block per token)
// rather than making one instance faster — see PROJECT.md §8.2.
template <uint32_t N>
__device__ __forceinline__ void hc_split_sinkhorn(const float *__restrict__ mix,
                                    const float *__restrict__ base,
                                    const float *__restrict__ scale,
                                    float *__restrict__ out,
                                    uint32_t iters, float eps) {
    if (threadIdx.x != 0) return;
    constexpr uint32_t width = 2 * N + N * N;
    mix += size_t(blockIdx.x) * width;
    out += size_t(blockIdx.x) * width;
    const float pre = scale[0], post = scale[1], comb = scale[2];

    for (uint32_t i = 0; i < N; i++)
        out[i] = 1.0f / (1.0f + __expf(-(mix[i] * pre + base[i]))) + eps;
    for (uint32_t i = 0; i < N; i++) {
        const uint32_t o = N + i;
        out[o] = 2.0f / (1.0f + __expf(-(mix[o] * post + base[o])));
    }

    // Register-resident; written back to `out` once, at the end.
    float c[N * N];
    #pragma unroll
    for (uint32_t dst = 0; dst < N; dst++) {
        float row_max = -3.402823466e+38f;  // -FLT_MAX; -INFINITY warns under nvcc
        #pragma unroll
        for (uint32_t src = 0; src < N; src++) {
            const uint32_t o = 2 * N + dst * N + src;
            const float v = mix[o] * comb + base[o];
            c[dst * N + src] = v;
            row_max = fmaxf(row_max, v);
        }
        float row_sum = 0.0f;
        #pragma unroll
        for (uint32_t src = 0; src < N; src++) {
            const float v = __expf(c[dst * N + src] - row_max);
            c[dst * N + src] = v;
            row_sum += v;
        }
        #pragma unroll
        for (uint32_t src = 0; src < N; src++)
            c[dst * N + src] = c[dst * N + src] / row_sum + eps;
    }

    // `iters` stays a runtime value: the convergence sweep in dsd-test-hc
    // varies it, and unrolling this loop is not where the time was.
    float colsum[N];
    for (uint32_t iter = 0; iter < iters; iter++) {
        if (iter > 0) {
            #pragma unroll
            for (uint32_t dst = 0; dst < N; dst++) {
                float s = eps;
                #pragma unroll
                for (uint32_t src = 0; src < N; src++) s += c[dst * N + src];
                #pragma unroll
                for (uint32_t src = 0; src < N; src++) c[dst * N + src] /= s;
            }
        }
        #pragma unroll
        for (uint32_t src = 0; src < N; src++) colsum[src] = eps;
        #pragma unroll
        for (uint32_t dst = 0; dst < N; dst++)
            #pragma unroll
            for (uint32_t src = 0; src < N; src++) colsum[src] += c[dst * N + src];
        #pragma unroll
        for (uint32_t dst = 0; dst < N; dst++)
            #pragma unroll
            for (uint32_t src = 0; src < N; src++) c[dst * N + src] /= colsum[src];
    }

    #pragma unroll
    for (uint32_t i = 0; i < N * N; i++) out[2 * N + i] = c[i];
}

extern "C" __global__ void ds_hc_weighted_sum(const float *__restrict__ streams,
                                  const float *__restrict__ w,
                                  float *__restrict__ out,
                                  uint32_t d_model, uint32_t n_hc) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= d_model) return;
    float acc = 0.0f;
    for (uint32_t h = 0; h < n_hc; h++)
        acc += streams[size_t(h) * d_model + d] * w[h];
    out[d] = acc;
}

// Fuses the weighted sum with its learned RMSNorm. The weighted value is
// recomputed after the reduction instead of being written to a temporary;
// both passes use the same four-term accumulation order as k_hc_weighted_sum.
extern "C" __global__ void ds_hc_weighted_rms_norm_batched(
    const float *__restrict__ streams, const float *__restrict__ split,
    const float *__restrict__ norm_weight, float *__restrict__ out,
    uint32_t d_model, uint32_t n_hc, uint32_t mix_width, float eps) {
    __shared__ float red[8];
    const uint32_t tok = blockIdx.x;
    const float *st = streams + size_t(tok) * n_hc * d_model;
    const float *w = split + size_t(tok) * mix_width;
    float *dst = out + size_t(tok) * d_model;

    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < d_model; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t h = 0; h < n_hc; h++)
            acc += st[size_t(h) * d_model + d] * w[h];
        ss += acc * acc;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (uint32_t i = 0; i < blockDim.x / 32; i++) t += red[i];
        red[0] = rsqrtf(t / float(d_model) + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (uint32_t d = threadIdx.x; d < d_model; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t h = 0; h < n_hc; h++)
            acc += st[size_t(h) * d_model + d] * w[h];
        dst[d] = acc * inv * norm_weight[d];
    }
}


extern "C" __global__ void ds_hc_split_sinkhorn_4(const float *__restrict__ mix, const float *__restrict__ base, const float *__restrict__ scale, float *__restrict__ out, uint32_t iters, float eps) {
    hc_split_sinkhorn<4>(mix, base, scale, out, iters, eps);
}
