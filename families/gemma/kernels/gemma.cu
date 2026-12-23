// What Gemma 4 has besides the kernels of other models.
#include "common.cuh"

// What the layers read about each token besides the sums, grid (layers, T), P threads: x[t][l] = x[t][l] * scale +
// y[t][l] / rms(y[t][l]) * w, rows of P values.
BT_KERNEL void gm_per_layer(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, float scale, float share, float eps) {
    const int P = blockDim.x, i = threadIdx.x;
    const size_t at = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * P + i;
    const float v = y[at];
    const float inv = 1.0f / sqrtf(block_sum(v * v) / P + eps);
    x[at] = x[at] * scale + v * inv * w[i] * share;
}

// y = a / rms(a) * wa + y / rms(y) * wy for rows of D values, one per block of threads.
BT_KERNEL void gm_sum_normed(const float* __restrict__ a, const float* __restrict__ wa, float* __restrict__ y, const float* __restrict__ wy, int D, float eps) {
    const size_t row = (size_t)blockIdx.x * D;
    a += row;
    y += row;
    float sa = 0.0f, sy = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sa += a[i] * a[i], sy += y[i] * y[i];
    const float ia = 1.0f / sqrtf(block_sum(sa) / D + eps), iy = 1.0f / sqrtf(block_sum(sy) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[i] = a[i] * ia * wa[i] + y[i] * iy * wy[i];
}

// The input of the drafter, 2 D values: [e scale ; h], also quantized. D: a multiple of 32.
BT_KERNEL void gm_draft_input(const float* __restrict__ e, float scale, const float* __restrict__ h, float* __restrict__ x, int8_t* __restrict__ xq,
                              float* __restrict__ xd, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * D) return;
    const float v = i < D ? e[i] * scale : h[i - D];
    const float amax = warp_max(fabsf(v)), d = amax / 127.0f;
    x[i] = v;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
}
