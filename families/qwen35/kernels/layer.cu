// What the layers have besides the shared kernels.
#include "activations.cuh"

// Before a block, one token per block of threads. First what the block before wrote, h += y, unless y is null. Then
// x = h / rms(h) * w, also quantized to q8_1 (xq, xd: a warp per 32 values, as in mp_quant_q8_1). D: a multiple of 32.
MP_KERNEL void q35_norm(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ x,
                        int8_t* __restrict__ xq, float* __restrict__ xd, int D, float eps) {
    const size_t row = (size_t)blockIdx.x * D;
    h += row;
    x += row;
    xq += row;
    xd += row / 32;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = h[i];
        if (y) {
            v += y[row + i];
            h[i] = v;
        }
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = h[i] * inv * w[i];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        x[i] = v;
        xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
    }
}

// Between the products of a feed-forward block, grid (N / 256, T): z = silu(gate) * up, [T][N], also quantized. The rows
// of gate and up are `stride` values apart. N: a multiple of 32.
MP_KERNEL void q35_swiglu(const float* __restrict__ gate, const float* __restrict__ up, int stride, float* __restrict__ z,
                          int8_t* __restrict__ zq, float* __restrict__ zd, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const size_t in = (size_t)blockIdx.y * stride + i, out = (size_t)blockIdx.y * N + i;
    const float v = siluf(gate[in]) * up[in];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    z[out] = v;
    zq[out] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((threadIdx.x & 31) == 0) zd[out >> 5] = d;
}
