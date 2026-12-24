// Routing and the MoE block's nonlinearity and sum. The experts' products are shared kernels.
#include "activations.cuh"
#include "group.cuh"
#include "mvf.cuh"
#include "route.cuh"

// The MoE router, 256 threads: y = W x for an F32 W [N][K] (two warps per row, each half of K: 4 rows per block)
// and, by the first K / 256 blocks, x quantized to q8_1 (xq, xd) as bt_quant_q8_1 for the expert projections (K a
// multiple of 256).
// The last block to finish (counted in *done, zero between launches) routes over the first n_expert logits
// (moe_route_warp).
BT_KERNEL void __launch_bounds__(256) qw_router(const uint8_t* __restrict__ wt, const float* __restrict__ x, float* __restrict__ y, int N, int K,
                                                int8_t* __restrict__ xq, float* __restrict__ xd, int* __restrict__ ids, float* __restrict__ wts,
                                                int n_expert, int n_used, unsigned* __restrict__ done) {
    const int i = blockIdx.x * 256 + threadIdx.x, w = threadIdx.x >> 5, row = blockIdx.x * 4 + (w >> 1), lane = threadIdx.x & 31;
    if (i < K) {
        const float v = x[i];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if (lane == 0) xd[i >> 5] = d;
    }
    __shared__ float half[4];
    // the second warp of a row takes the second half of K (a row of K / 2 values, from W + K / 2 floats)
    const float acc = row < N ? warp_sum(mvf_dot<0>(wt + (w & 1) * (K / 2) * 4, x + (w & 1) * (K / 2), row, K / 2, lane, K)) : 0.0f;
    if (lane == 0 && (w & 1)) half[w >> 1] = acc;
    __syncthreads();
    if (lane == 0 && !(w & 1) && row < N) y[row] = acc + half[w >> 1];
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    if (threadIdx.x == 0) *done = 0;
    if (threadIdx.x < 32) moe_route_warp(y, ids, wts, n_expert, n_used);
}

// The same for T <= 8 tokens: rows of x K values apart, of y ld. WPR warps take a row of W, 8 / WPR rows a block, and
// the first T K / 256 blocks quantize the activations. The last block to finish routes all tokens and groups their
// experts (moe_group), so n_expert <= 256.
BT_KERNEL void __launch_bounds__(256) qw_router_tokens(const uint8_t* __restrict__ wt, const float* __restrict__ x, float* __restrict__ y, int N, int K,
                                                       int T, int8_t* __restrict__ xq, float* __restrict__ xd, int* __restrict__ ids,
                                                       float* __restrict__ wts, int n_expert, int n_used, unsigned* __restrict__ done,
                                                       int* __restrict__ ent, int4* __restrict__ tiles, int* __restrict__ n_tiles) {
    constexpr int WPR = 4;
    const int i = blockIdx.x * 256 + threadIdx.x, w = threadIdx.x >> 5;
    if (i < T * K) {
        const float v = x[i];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
    }
    mv_ft<0, WPR>(wt, N, K, x, K, y, N, T, blockIdx.x);
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    if (threadIdx.x == 0) *done = 0;
    if (w < T) moe_route_warp(y + (size_t)w * N, ids + w * n_used, wts + w * n_used, n_expert, n_used);
    __syncthreads();
    moe_group<256>(ids, T * n_used, n_expert, 8, ent, tiles, n_tiles);
}

// The routing of T tokens: grid T, 32 threads; logits rows ld apart, ids / wts [T][n_used].
BT_KERNEL void qw_route(const float* __restrict__ logits, int ld, int* __restrict__ ids, float* __restrict__ wts, int n_expert, int n_used) {
    const int t = blockIdx.x;
    moe_route_warp(logits + (size_t)t * ld, ids + t * n_used, wts + t * n_used, n_expert, n_used);
}

// eg = [S][gate FF | up FF]: silu(gate) * up of slot s quantized to q8_1 at xq + s FF (FF a multiple of 32; the
// math of bt_quant_q8_1)
BT_KERNEL void qw_swiglu(const float* __restrict__ eg, int8_t* __restrict__ xq, float* __restrict__ xd, int S, int FF) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * FF) return;  // whole warps: S FF is a multiple of 32
    const int s = i / FF, j = i % FF;
    const float v = siluf(eg[(size_t)s * 2 * FF + j]) * eg[(size_t)s * 2 * FF + FF + j];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((i & 31) == 0) xd[i >> 5] = d;
}

// y[t][i] = sum_s wts[t][s] ed[t n_used + s][i] + sigmoid(logits[t][n_expert]) sd[t][i]
BT_KERNEL void qw_moe_sum(const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd, const float* __restrict__ logits, int ld,
                            int n_expert, float* __restrict__ y, int D, int n_used, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = i / D, j = i % D;
    float acc = 0.0f;
    for (int s = 0; s < n_used; ++s) acc += wts[t * n_used + s] * ed[((size_t)t * n_used + s) * D + j];
    y[i] = acc + sigm(logits[(size_t)t * ld + n_expert]) * sd[i];
}
