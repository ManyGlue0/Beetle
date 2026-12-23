// The routing to experts and the sum of what they say. Their products are shared kernels, and `mp_gated` goes between.
#include "argmax.cuh"
#include "activations.cuh"

// The values of a lane: up to 512 experts.
constexpr int ROUTED_VALUES = 16;

// The experts of T tokens: grid T, 32 threads. A token's scores are the softmax of its N logits (score 0) or their
// sigmoid (score 1 and 2). It goes to the `used` experts with the largest score, ties to the lower one, after `bias` is added
// if there is one, to the logits themselves with score 2; their weights are the scores without it, divided by their sum, times `scale` and, if there are `shares`, the
// expert's own of those. ids, weights: [T][used], used <= 32.
MP_KERNEL void __launch_bounds__(32) mp_route(const float* __restrict__ logits, const float* __restrict__ bias, const float* __restrict__ shares, int score, float scale, int N, int used,
                                              int* __restrict__ ids, float* __restrict__ weights) {
    const int lane = threadIdx.x;
    logits += (size_t)blockIdx.x * N;
    // the scores, and what the choice goes by
    const bool raw = bias && score == 2;
    float p[ROUTED_VALUES], by[ROUTED_VALUES], top = -INFINITY, sum = 0.0f;
#pragma unroll
    for (int k = 0; k < ROUTED_VALUES; ++k) {
        p[k] = lane + 32 * k < N ? logits[lane + 32 * k] : -INFINITY;
        top = fmaxf(top, p[k]);
    }
    top = warp_max(top);
#pragma unroll
    for (int k = 0; k < ROUTED_VALUES; ++k) {
        p[k] = lane + 32 * k >= N ? 0.0f : score == 0 ? expf(p[k] - top) : sigm(p[k]);
        sum += p[k];
    }
    sum = score == 0 ? warp_sum(sum) : 1.0f;
#pragma unroll
    for (int k = 0; k < ROUTED_VALUES; ++k) {
        const int i = lane + 32 * k;
        p[k] /= sum;
        by[k] = i >= N ? -INFINITY : bias ? (raw ? logits[i] : p[k]) + bias[i] : p[k];
    }
    float mine = 0.0f, total = 0.0f;
    int id = 0;
    for (int r = 0; r < used; ++r) {
        float v = -INFINITY;
        int i = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < ROUTED_VALUES; ++k) amax_merge(v, i, by[k], lane + 32 * k);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax_merge(v, i, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, i, o));
        float chosen = 0.0f;
#pragma unroll
        for (int k = 0; k < ROUTED_VALUES; ++k)
            if (lane + 32 * k == i) {
                chosen = p[k];
                by[k] = -INFINITY;
            }
        chosen = __shfl_sync(0xffffffffu, chosen, i & 31);
        if (lane == r) mine = chosen, id = i;
        total += chosen;
    }
    if (lane < used) {
        ids[blockIdx.x * used + lane] = id;
        weights[blockIdx.x * used + lane] = mine / fmaxf(total, 6.103515625e-5f) * scale * (shares ? shares[id] : 1.0f);
    }
}

// y[t][i] = sum over s of weights[t][s] x[t][s][i], grid (D / 256, T).
MP_KERNEL void mp_experts_sum(const float* __restrict__ x, const float* __restrict__ weights, int used, float* __restrict__ y, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= D) return;
    float sum = 0.0f;
    for (int s = 0; s < used; ++s) sum += weights[t * used + s] * x[((size_t)t * used + s) * D + i];
    y[(size_t)t * D + i] = sum;
}
