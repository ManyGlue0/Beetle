// What a drafter that guesses a block of tokens at once needs besides the kernels of other models.
#include "common.cuh"

__device__ __forceinline__ void quantize(float v, size_t at, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const float amax = warp_max(fabsf(v)), d = amax / 127.0f;
    xq[at] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((threadIdx.x & 31) == 0) xd[at >> 5] = d;
}

// Rows of h, [T][D], as part j of J in rows [T][J D] in q8_1. Grid (D / 256, T), 256 threads. D: a multiple of 32.
BT_KERNEL void bt_tap(const float* __restrict__ h, int8_t* __restrict__ xq, float* __restrict__ xd, int D, int j, int J) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    const size_t t = blockIdx.y;
    quantize(h[t * D + i], (t * J + j) * D + i, xq, xd);
}

// A convolution over the rows of x, [T][D], in place: x[t] = w0[t] x[t] + w1[t] x[t - 1], where the first row has none
// before it. The weights are those in base, [2 sides][2 taps][D], plus those in dyn, [T][2 sides][2 taps][D / 16], which
// 16 neighbours share. With xq the rows also in q8_1. Grid (D / 256), 256 threads. D: a multiple of 32.
BT_KERNEL void bt_block_conv(float* __restrict__ x, const float* __restrict__ dyn, const float* __restrict__ base, int side, int T, int D,
                             int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, G = D / 16, g = c / 16;
    if (c >= D) return;
    const float b0 = base[(size_t)side * 2 * D + c], b1 = base[(size_t)(side * 2 + 1) * D + c];
    float v = x[(size_t)(T - 1) * D + c];
    for (int t = T - 1; t >= 0; --t) {
        const float* w = dyn + ((size_t)t * 4 + side * 2) * G + g;
        const float before = t ? x[(size_t)(t - 1) * D + c] : 0.0f;
        const float y = (w[0] + b0) * v + (w[G] + b1) * before;
        x[(size_t)t * D + c] = y;
        if (xq) quantize(y, (size_t)t * D + c, xq, xd);
        v = before;
    }
}
