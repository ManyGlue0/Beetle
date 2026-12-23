// The n-gram memory (PLE) that enters the streams before one layer.
#include "activations.cuh"

// Grouped RMS norm over groups of D values (grid = groups); group b takes weight row b % wg (w [wg][D]).
BT_KERNEL void qw_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int D, int wg, float eps) {
    x += (size_t)blockIdx.x * D;
    y += (size_t)blockIdx.x * D;
    w += (size_t)(blockIdx.x % wg) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[i] = x[i] * inv * w[i];
}

// grid HC: s = key[s] . query[s] / sqrt(D), gate[s] = sigmoid(sign(s) sqrt(max(|s|, 1e-6)))
BT_KERNEL void qw_engram_gate(const float* __restrict__ key, const float* __restrict__ query, float* __restrict__ gate, int D) {
    key += (size_t)blockIdx.x * D;
    query += (size_t)blockIdx.x * D;
    float d = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) d += key[i] * query[i];
    const float s = block_sum(d) / sqrtf((float)D);
    if (threadIdx.x == 0) {
        const float sg = s > 0.0f ? 1.0f : s < 0.0f ? -1.0f : 0.0f;
        gate[blockIdx.x] = sigm(sg * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    }
}

// gv[t][s][i] = val[t][i] * gate[t][s]
BT_KERNEL void qw_engram_value(const float* __restrict__ val, const float* __restrict__ gate, float* __restrict__ gv, int D, int HC, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gv[i] = val[(i / (HC * D)) * D + i % D] * gate[i / D];
}

// h += a + b
BT_KERNEL void qw_add2(float* __restrict__ h, const float* __restrict__ a, const float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] += a[i] + b[i];
}
