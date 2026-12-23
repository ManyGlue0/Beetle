// The indexer: attention only reads the positions that score highest for a token. A score is a weighted sum over some small
// heads of the products of the token's queries with a key that every position has, where they are positive.
#include "kv.cuh"

constexpr int INDEX = 128;  // values of a head

// The keys of T tokens, normalized (mean 0, variance 1, then * w + b), as f16 at their positions. Tokens are the next ones
// from *posp on, or with a row table the next one of stream rt[2 t] at rt[2 t + 1], where each stream has `cells` positions.
// Grid T, 128 threads.
MP_KERNEL void __launch_bounds__(128) ms_index_keys(const float* __restrict__ k, const float* __restrict__ w, const float* __restrict__ b, float eps,
                                                    uint16_t* __restrict__ keys, const int* __restrict__ posp, const int* __restrict__ rt, int cells) {
    const int t = blockIdx.x, i = threadIdx.x;
    const float v = k[(size_t)t * INDEX + i];
    const float mean = block_sum(v) / INDEX;
    const float var = block_sum((v - mean) * (v - mean)) / INDEX;
    const size_t cell = rt ? (size_t)rt[2 * t] * cells + rt[2 * t + 1] : (size_t)(*posp + t);
    keys[cell * INDEX + i] = kv_f2h((v - mean) * rsqrtf(var + eps) * w[i] + b[i]);
}

// The same norm for rows of D values, as quantized activations. Grid T, 1024 threads.
MP_KERNEL void ms_layer_norm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float eps, int8_t* __restrict__ xq,
                             float* __restrict__ xd, int D) {
    const size_t row = (size_t)blockIdx.x * D;
    x += row;
    xq += row;
    xd += row / 32;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += x[i];
    const float mean = block_sum(s) / D;
    s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += (x[i] - mean) * (x[i] - mean);
    const float inv = rsqrtf(block_sum(s) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = (x[i] - mean) * inv * w[i] + b[i];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
    }
}

// The scores of the positions up to each token's own: scores [n][stride]. q [n][heads][128], weights [n][heads]; the tokens
// are number `first` and on of those that ms_index_keys had. Grid (pieces of the positions, n), 256 threads, a warp per
// position.
MP_KERNEL void __launch_bounds__(256) ms_index_scores(const float* __restrict__ q, const float* __restrict__ weights, int heads, float scale,
                                                      const uint16_t* __restrict__ keys, const int* __restrict__ posp, const int* __restrict__ rt,
                                                      int cells, int first, float* __restrict__ scores, int stride) {
    constexpr int R = INDEX / 32, MOST = 8;
    const int t = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int n = (rt ? rt[2 * (first + t) + 1] : *posp + first + t) + 1;
    if (rt) keys += (size_t)rt[2 * (first + t)] * cells * INDEX;
    const int piece = (n + gridDim.x - 1) / gridDim.x, end = min(n, (int)(blockIdx.x + 1) * piece);
    float qr[MOST][R], wr[MOST];
#pragma unroll
    for (int h = 0; h < MOST; ++h)
        if (h < heads) {
#pragma unroll
            for (int r = 0; r < R; ++r) qr[h][r] = q[((size_t)t * heads + h) * INDEX + lane + 32 * r];
            wr[h] = weights[(size_t)t * heads + h] * scale;
        }
    for (int p = blockIdx.x * piece + w; p < end; p += 8) {
        float k[R], total = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) k[r] = kv_h2f(keys[(size_t)p * INDEX + lane + 32 * r]);
#pragma unroll
        for (int h = 0; h < MOST; ++h)
            if (h < heads) {
                float d = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) d += qr[h][r] * k[r];
                total += wr[h] * fmaxf(warp_sum(d), 0.0f);
            }
        if (lane == 0) scores[(size_t)t * stride + p] = total;
    }
}

// Numbers in the order of the floats.
__device__ __forceinline__ uint32_t ordered(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// How many `mine` of the threads before this one add up to; and of all, in `all`.
__device__ __forceinline__ int before(int mine, int (&part)[33], int& all) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, warps = blockDim.x >> 5;
    int s = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, s, o);
        if (lane >= o) s += v;
    }
    __syncthreads();
    if (lane == 31) part[w] = s;
    __syncthreads();
    int lower = 0, total = 0;
    for (int u = 0; u < warps; ++u) {
        const int v = part[u];
        if (u < w) lower += v;
        total += v;
    }
    all = total;
    __syncthreads();
    return lower + s - mine;
}

// The cells of the `top` positions that score highest for each token, or of all if there are no more, in order: list
// [n][top], and how many in count [n]. Of equal scores the earlier ones win. Grid n, 1024 threads.
MP_KERNEL void ms_index_pick(const float* __restrict__ scores, int stride, const int* __restrict__ posp, const int* __restrict__ rt, int cells, int first,
                             int top, int* __restrict__ list, int* __restrict__ count) {
    const int t = blockIdx.x, i = threadIdx.x, threads = blockDim.x;
    const int n = (rt ? rt[2 * (first + t) + 1] : *posp + first + t) + 1, base = rt ? rt[2 * (first + t)] * cells : 0;
    scores += (size_t)t * stride;
    list += (size_t)t * top;
    if (i == 0) count[t] = min(n, top);
    if (n <= top) {
        for (int p = i; p < n; p += threads) list[p] = base + p;
        return;
    }
    // the score of the last one that is picked, eight bits at a time
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_need;
    uint32_t prefix = 0, mask = 0, need = top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int d = i; d < 256; d += threads) hist[d] = 0;
        __syncthreads();
        for (int p = i; p < n; p += threads) {
            const uint32_t u = ordered(scores[p]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1u);
        }
        __syncthreads();
        if (i == 0) {
            uint32_t above = 0;
            int d = 255;
            for (; d > 0 && above + hist[d] < need; --d) above += hist[d];
            s_need = need - above;
            s_prefix = prefix | ((uint32_t)d << shift);
        }
        __syncthreads();
        prefix = s_prefix, need = s_need;
        mask |= 255u << shift;
        __syncthreads();
    }
    // all that score more, and the first `need` that score the same; every thread has some positions that follow each other
    const int piece = (n + threads - 1) / threads, from = min(n, i * piece), to = min(n, from + piece);
    int same = 0, more = 0;
    for (int p = from; p < to; ++p) {
        const uint32_t u = ordered(scores[p]);
        same += u == prefix, more += u > prefix;
    }
    __shared__ int part[33];
    int all;
    int same_before = before(same, part, all);
    const int taken = max(0, min(same, (int)need - same_before));
    int at = before(more + taken, part, all);
    for (int p = from; p < to; ++p) {
        const uint32_t u = ordered(scores[p]);
        if (u > prefix || (u == prefix && same_before++ < (int)need)) list[at++] = base + p;
    }
}
