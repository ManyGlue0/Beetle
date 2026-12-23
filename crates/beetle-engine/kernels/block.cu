// What stands between the products of a block, in models of any family.
#include "activations.cuh"

// Before a block, one token per block of threads. First what the block before wrote, h += y, unless y is null. Then
// x = h / rms(h) * w, also quantized to q8_1 (xq, xd: a warp per 32 values, as in bt_quant_q8_1). D: a multiple of 32.
BT_KERNEL void bt_norm(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ x,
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

// The same for few tokens, where one block of threads per token leaves the GPU idle: spread over grid (D / 256, T), 256
// threads each, in two launches. The first does h += y and leaves the sum of squares of each piece in `parts`,
// [T][D / 256]; the second does the rest.
BT_KERNEL void bt_norm_sum(float* __restrict__ h, const float* __restrict__ y, float* __restrict__ parts, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t at = (size_t)blockIdx.y * D + i;
    float v = 0.0f;
    if (i < D) {
        v = h[at];
        if (y) {
            v += y[at];
            h[at] = v;
        }
    }
    const float ss = block_sum(v * v);
    if (threadIdx.x == 0) parts[blockIdx.y * gridDim.x + blockIdx.x] = ss;
}

BT_KERNEL void bt_norm_scale(const float* __restrict__ h, const float* __restrict__ parts, const float* __restrict__ w,
                              float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int D, float eps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t at = (size_t)blockIdx.y * D + i;
    const int p = threadIdx.x < gridDim.x ? threadIdx.x : -1;
    const float ss = block_sum(p >= 0 ? parts[blockIdx.y * gridDim.x + p] : 0.0f);
    if (i >= D) return;  // not before the sum, which needs every thread
    const float v = h[at] * (1.0f / sqrtf(ss / D + eps)) * w[i];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    x[at] = v;
    xq[at] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((threadIdx.x & 31) == 0) xd[at >> 5] = d;
}

// The same as bt_norm after an output with a norm of its own: first h = (h + y / rms(y) * wy) * scale.
BT_KERNEL void bt_norm_both(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ wy, float eps_y, float scale,
                            const float* __restrict__ w, float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd,
                            int D, float eps) {
    const size_t row = (size_t)blockIdx.x * D;
    h += row;
    y += row;
    x += row;
    xq += row;
    xd += row / 32;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += y[i] * y[i];
    const float inv_y = 1.0f / sqrtf(block_sum(ss) / D + eps_y);
    ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = (h[i] + y[i] * inv_y * wy[i]) * scale;
        h[i] = v;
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

// In place of the second of two bt_norm_sum: with the sums of squares of y in `parts`, h = (h + y / rms(y) * w) * scale. The sums of
// squares of h go behind those of y.
BT_KERNEL void bt_norm_add(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ parts,
                           int D, float eps, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t at = (size_t)blockIdx.y * D + i;
    const size_t row = (size_t)blockIdx.y * gridDim.x;
    const float ss = block_sum(threadIdx.x < gridDim.x ? parts[row + threadIdx.x] : 0.0f);
    float v = 0.0f;
    if (i < D) {
        v = (h[at] + y[at] * (1.0f / sqrtf(ss / D + eps)) * w[i]) * scale;
        h[at] = v;
    }
    const float sum = block_sum(v * v);
    if (threadIdx.x == 0) parts[row + (size_t)gridDim.y * gridDim.x + blockIdx.x] = sum;
}

// h = (h + y / rms(y) * w) * scale, a row per block of threads.
BT_KERNEL void bt_add_normed(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ w, int D, float eps, float scale) {
    const size_t row = (size_t)blockIdx.x * D;
    h += row;
    y += row;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += y[i] * y[i];
    const float inv = 1.0f / sqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) h[i] = (h[i] + y[i] * inv * w[i]) * scale;
}

// n values times s.
BT_KERNEL void bt_scale(float* __restrict__ x, int64_t n, float s) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// Rows of h, one per block of threads, divided by their root mean square.
BT_KERNEL void bt_unit(float* __restrict__ h, int D, float eps) {
    h += (size_t)blockIdx.x * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += h[i] * h[i];
    const float inv = 1.0f / sqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) h[i] *= inv;
}

// x = cap tanh(scale / cap x) for n values.
BT_KERNEL void bt_soften(float* __restrict__ x, int64_t n, float scale, float cap) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] * scale / cap);
}

// The logits of some tokens in rows of V become so low that they are never chosen. Grid rows, 32 threads.
BT_KERNEL void bt_never(float* __restrict__ logits, int V, const int* __restrict__ ids, int count) {
    for (int i = threadIdx.x; i < count; i += blockDim.x) logits[(size_t)blockIdx.x * V + ids[i]] = -INFINITY;
}

// The input of the drafting head, grid (2, T), 1024 threads: row t is [rms(e[t]) * we ; rms(s) * ws], quantized, e the
// token's embedding and s the trunk's normed output at the token before it: `before` for the first token, and then the
// rows of `states`. D: a multiple of 32.
BT_KERNEL void bt_head_input(const float* __restrict__ e, const float* __restrict__ before, const float* __restrict__ states,
                              const float* __restrict__ we, const float* __restrict__ ws, int8_t* __restrict__ xq,
                              float* __restrict__ xd, int D, float eps) {
    const size_t t = blockIdx.y, out = (2 * t + blockIdx.x) * D;
    const bool second = blockIdx.x == 1;
    const float* v = !second ? e + t * D : t == 0 ? before : states + (t - 1) * D;
    const float* w = second ? ws : we;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += v[i] * v[i];
    const float inv = 1.0f / sqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float x = v[i] * inv * w[i];
        const float amax = warp_max(fabsf(x));
        const float d = amax / 127.0f;
        xq[out + i] = amax == 0.0f ? 0 : (int8_t)roundf(x / d);
        if ((threadIdx.x & 31) == 0) xd[(out + i) >> 5] = d;
    }
}

// Between the products of a feed-forward block, grid (N / 256, T): z = act(gate) * up, [T][N], also quantized; act 0: silu,
// 1: gelu, 2: without a gate, z = max(limit tanh(up / limit), 0)^2. The rows of gate are `gate_row` values apart, and those of up `up_row`. N: a multiple of 32.
BT_KERNEL void bt_gated(const float* __restrict__ gate, int gate_row, const float* __restrict__ up, int up_row, int act,
                         float limit, float* __restrict__ z, int8_t* __restrict__ zq, float* __restrict__ zd, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const size_t t = blockIdx.y, out = t * N + i;
    const float u = up[t * up_row + i];
    float v;
    if (act == 2) {
        const float s = fmaxf(limit * tanhf(u / limit), 0.0f);
        v = s * s;
    } else {
        const float g = gate[t * gate_row + i];
        v = (act == 0 ? siluf(g) : geluf(g)) * u;
    }
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    z[out] = v;
    zq[out] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((threadIdx.x & 31) == 0) zd[out >> 5] = d;
}
