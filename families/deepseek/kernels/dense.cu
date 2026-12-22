// Products of the dense matrices with one vector per token, and norms.
#include "blocks.cuh"

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = 8;

// Q8_0 blocks are 34 bytes, so a block's qs array lands at 34*r + 2: only
// 2-byte aligned for even r. Reading it as int32 faults. Two uint16 loads are
// always safe because 34 is even, and combine to the same 4 bytes.
__device__ __forceinline__ int32_t load_int_u16(const int8_t *p) {
    const uint16_t *h = reinterpret_cast<const uint16_t *>(p);
    return int32_t(uint32_t(h[0]) | (uint32_t(h[1]) << 16));
}

__device__ __forceinline__ float warp_reduce(float v) {
    #pragma unroll
    for (int off = kWarp / 2; off > 0; off >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// One warp per output row. Lanes stride over the row's Q8_0 blocks; each block
// is 32 weights, so a lane reads 32 contiguous int8 and the warp covers 1024
// contiguous bytes per pass — coalesced, unlike the MoE path where the codebook
// forces a strided layout.
__device__ float dot_q8_0_row(const BlockQ8_0 *__restrict__ w,
                              const BlockQ8K *__restrict__ y,
                              uint32_t n_blocks, int lane) {
    float acc = 0.0f;
    for (uint32_t b = lane; b < n_blocks; b += kWarp) {
        const BlockQ8_0 &wb = w[b];
        const uint32_t sb = b >> 3;        // which Q8_K block (8 per superblock)
        const uint32_t k  = b & 7;         // which 32-slice inside it
        const int8_t *q8 = y[sb].qs + k * 32;

        int32_t s = 0;
        #pragma unroll
        for (int j = 0; j < 32; j += 4)
            s = __dp4a(load_int_u16(wb.qs + j),
                       *(const int32_t *)(q8 + j), s);

        acc += __half2float(__ushort_as_half(wb.d)) * y[sb].d * float(s);
    }
    return acc;
}

extern "C" __global__ void ds_q8_0_matvec(const BlockQ8_0 *__restrict__ w,
                              const BlockQ8K *__restrict__ x,
                              float *__restrict__ y,
                              uint32_t n_blocks, uint32_t n_out) {
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= n_out) return;

    x += size_t(blockIdx.y) * (n_blocks / 8);
    y += size_t(blockIdx.y) * n_out;

    const float v = warp_reduce(
        dot_q8_0_row(w + size_t(row) * n_blocks, x, n_blocks, lane));
    if (lane == 0) y[row] = v;
}

extern "C" __global__ void ds_q8_0_matvec_pair(const BlockQ8_0 *__restrict__ w0,
                                   const BlockQ8_0 *__restrict__ w1,
                                   const BlockQ8K *__restrict__ x,
                                   float *__restrict__ y0,
                                   float *__restrict__ y1,
                                   uint32_t n_blocks, uint32_t n_out) {
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= n_out) return;
    const bool second = blockIdx.y != 0;
    const BlockQ8_0 *w = second ? w1 : w0;
    float *y = second ? y1 : y0;
    const float v = warp_reduce(
        dot_q8_0_row(w + size_t(row) * n_blocks, x, n_blocks, lane));
    if (lane == 0) y[row] = v;
}

// Same, but row r reads the activation slice belonging to its group.
extern "C" __global__ void ds_q8_0_matvec_grouped(const BlockQ8_0 *__restrict__ w,
                                      const BlockQ8K *__restrict__ x,
                                      float *__restrict__ y,
                                      uint32_t n_blocks, uint32_t rank,
                                      uint32_t n_groups, uint32_t super_per_group) {
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= n_groups * rank) return;

    const uint32_t g = row / rank;
    const float v = warp_reduce(
        dot_q8_0_row(w + size_t(row) * n_blocks,
                     x + size_t(g) * super_per_group, n_blocks, lane));
    if (lane == 0) y[row] = v;
}

// Block-wide RMSNorm. n is 4096 or smaller here, so one block handles the row.
extern "C" __global__ void ds_rms_norm(const float *__restrict__ x,
                           const float *__restrict__ w,
                           float *__restrict__ out, uint32_t n, float eps) {
    __shared__ float red[32];
    x += size_t(blockIdx.x) * n;
    out += size_t(blockIdx.x) * n;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
        ss += x[i] * x[i];

    ss = warp_reduce(ss);
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    if (lane == 0) red[warp] = ss;
    __syncthreads();

    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (uint32_t i = 0; i < blockDim.x / kWarp; i++) t += red[i];
        red[0] = rsqrtf(t / float(n) + eps);
    }
    __syncthreads();

    const float inv = red[0];
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = x[i] * inv * w[i];
}

// One warp per output row of an F16 weight matrix. Lanes stride the row;
// __half2 loads keep it coalesced.
extern "C" __global__ void ds_f16_matvec(const __half *__restrict__ w,
                             const float *__restrict__ x,
                             float *__restrict__ y,
                             uint32_t n_in, uint32_t n_out) {
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= n_out) return;

    const __half *wr = w + size_t(row) * n_in;
    float acc = 0.0f;
    if (n_in % 2 == 0) {
        for (uint32_t i = lane * 2; i + 1 < n_in; i += kWarp * 2) {
            const __half2 h2 = *reinterpret_cast<const __half2 *>(wr + i);
            const float2 f2 = __half22float2(h2);
            acc += f2.x * x[i] + f2.y * x[i + 1];
        }
    } else {
        // Odd n_in leaves odd rows 2-byte aligned; __half2 loads would fault.
        for (uint32_t i = lane; i < n_in; i += kWarp)
            acc += __half2float(wr[i]) * x[i];
    }

    const float v = warp_reduce(acc);
    if (lane == 0) y[row] = v;
}

// Same arithmetic as k_f16_matvec, with one grid row per token. Keeping the
// token dimension in the grid collapses thousands of router launches during
// prefill without changing any dot-product reduction order.
extern "C" __global__ void ds_f16_matvec_batched(const __half *__restrict__ w,
                                     const float *__restrict__ x,
                                     float *__restrict__ y,
                                     uint32_t n_in, uint32_t n_out) {
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= n_out) return;

    x += size_t(blockIdx.y) * n_in;
    y += size_t(blockIdx.y) * n_out;
    const __half *wr = w + size_t(row) * n_in;
    float acc = 0.0f;
    if (n_in % 2 == 0) {
        for (uint32_t i = lane * 2; i + 1 < n_in; i += kWarp * 2) {
            const __half2 h2 = *reinterpret_cast<const __half2 *>(wr + i);
            const float2 f2 = __half22float2(h2);
            acc += f2.x * x[i] + f2.y * x[i + 1];
        }
    } else {
        for (uint32_t i = lane; i < n_in; i += kWarp)
            acc += __half2float(wr[i]) * x[i];
    }
    const float v = warp_reduce(acc);
    if (lane == 0) y[row] = v;
}
