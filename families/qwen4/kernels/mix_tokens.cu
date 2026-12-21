// The hyper-connection streams of a chunk of tokens: h [T][HC][D], x / y [T][D]. The projections between these kernels
// are the shared matmuls.
#include "activations.cuh"

// h[t][s][i] = x[t][i]
MP_KERNEL void qw_hc_init(const float* __restrict__ x, float* __restrict__ h, int D, int HC, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = x[(i / (HC * D)) * D + i % D];
}

// h[t][s][i] += y[t][i] * 2 sigmoid(inject[t][s])
MP_KERNEL void qw_hc_post(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject, int D, int HC, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] += y[(i / (HC * D)) * D + i % D] * 2.0f * sigm(inject[i / D]);
}

// Fused mix front (grid T, 256 threads, one block per token; HC <= 8 streams of D <= 2048 values, D % 256 == 0):
// first the pending combine h[s] += y * 2 sigmoid(inject[s]) with y the block output (y set), or the unsummed MoE
// output (ed set: y = sum_e wts[e] ed[e] + sigmoid(logits[n_expert]) sd, as qw_moe_sum), h written back; then
// per stream 1 / rms (to inv[t][s]) and xn = h inv nw quantized to q8_1 (xq / xd [T][HC D]).
MP_KERNEL void __launch_bounds__(256) qw_hc_norm_tokens(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject,
                                                   const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd,
                                                   const float* __restrict__ logits, int ld, int n_expert, int n_used, const float* __restrict__ nw,
                                                   int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ inv, int D, int HC, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x, E = D / 256;
    float* ht = h + (size_t)t * HC * D;
    float v[8][8];  // [stream][element k: j = tid + 256 k]
    float g[8];
    const bool pend = y || ed;
#pragma unroll
    for (int s = 0; s < 8; ++s) g[s] = pend && s < HC ? 2.0f * sigm(inject[t * HC + s]) : 0.0f;
    const float sg = ed ? sigm(logits[(size_t)t * ld + n_expert]) : 0.0f;
    float ss[8];
    // constant trip counts with guards: v, g and ss stay in registers
#pragma unroll
    for (int s = 0; s < 8; ++s) ss[s] = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k >= E) break;
        const int j = tid + 256 * k;
        float yj = 0.0f;
        if (ed) {
            for (int e = 0; e < n_used; ++e) yj += wts[t * n_used + e] * ed[((size_t)t * n_used + e) * D + j];
            yj += sg * sd[(size_t)t * D + j];
        } else if (y) {
            yj = y[(size_t)t * D + j];
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s >= HC) break;
            float x = ht[s * D + j];
            if (pend) {
                x += yj * g[s];
                ht[s * D + j] = x;
            }
            v[s][k] = x;
            ss[s] += x * x;
        }
    }
    __shared__ float red[8][8], is[8];
    const int w = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s >= HC) break;
        const float r = warp_sum(ss[s]);
        if (lane == 0) red[s][w] = r;
    }
    __syncthreads();
    if (tid < HC) {
        float r = 0.0f;
        for (int u = 0; u < 8; ++u) r += red[tid][u];
        is[tid] = 1.0f / sqrtf(r / D + eps);
        inv[t * HC + tid] = is[tid];
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s >= HC) break;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k >= E) break;
            const int j = tid + 256 * k;
            const float x = v[s][k] * is[s] * nw[s * D + j];
            const float amax = warp_max(fabsf(x));
            const float d = amax / 127.0f;
            const size_t i = ((size_t)t * HC + s) * D + j;
            xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(x / d);
            if (lane == 0) xd[i >> 5] = d;
        }
    }
}

// qw_hc_norm_tokens for a few tokens, over more blocks: grid (D / 256, T), 256 threads (HC <= 8). Part 1: the pending
// combine (as qw_hc_norm_tokens; h written back) and per stream the column slab's sum of squares to ssp[t][s][slab].
MP_KERNEL void __launch_bounds__(256) qw_hc_norm_1(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject,
                                                    const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd,
                                                    const float* __restrict__ logits, int ld, int n_expert, int n_used, float* __restrict__ ssp, int D,
                                                    int HC) {
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, nb = gridDim.x;
    float* ht = h + (size_t)t * HC * D;
    const bool pend = y || ed;
    float yj = 0.0f;
    if (ed) {
        const float sg = sigm(logits[(size_t)t * ld + n_expert]);
        for (int e = 0; e < n_used; ++e) yj += wts[t * n_used + e] * ed[((size_t)t * n_used + e) * D + j];
        yj += sg * sd[(size_t)t * D + j];
    } else if (y) {
        yj = y[(size_t)t * D + j];
    }
    for (int s = 0; s < HC; ++s) {
        float x = ht[s * D + j];
        if (pend) {
            x += yj * 2.0f * sigm(inject[t * HC + s]);
            ht[s * D + j] = x;
        }
        const float ss = block_sum(x * x);
        if (threadIdx.x == 0) ssp[((size_t)t * HC + s) * nb + blockIdx.x] = ss;
    }
}

// Part 2: per stream 1 / rms from the slabs' sums (to inv[t][s]) and xn = h inv nw quantized to q8_1 (xq / xd
// [T][HC D]). Grid (D / 256, T), 256 threads.
MP_KERNEL void __launch_bounds__(256) qw_hc_norm_2(const float* __restrict__ h, const float* __restrict__ ssp, const float* __restrict__ nw,
                                                    int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ inv, int D, int HC, float eps) {
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, nb = gridDim.x;
    for (int s = 0; s < HC; ++s) {
        float r = 0.0f;
        for (int k = 0; k < nb; ++k) r += ssp[((size_t)t * HC + s) * nb + k];
        const float is = 1.0f / sqrtf(r / D + eps);
        if (blockIdx.x == 0 && threadIdx.x == 0) inv[t * HC + s] = is;
        const size_t i = ((size_t)t * HC + s) * D + j;
        const float x = h[i] * is * nw[s * D + j];
        const float amax = warp_max(fabsf(x));
        const float d = amax / 127.0f;
        xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(x / d);
        if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
    }
}

// lo = silu(li[:R] / HC) quantized to q8_1 (xq / xd [T][R]), inject = li[R:] / HC: grid T, R threads (R % 32 == 0,
// R >= HC); li rows NR apart.
MP_KERNEL void qw_hc_low(const float* __restrict__ li, int NR, int R, int HC, int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ inject) {
    const int t = blockIdx.x, k = threadIdx.x;
    const float inv = 1.0f / (float)HC;
    const float v = siluf(li[(size_t)t * NR + k] * inv);
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const size_t i = (size_t)t * R + k;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((k & 31) == 0) xd[i >> 5] = d;
    if (inject && k < HC) inject[t * HC + k] = li[(size_t)t * NR + R + k] * inv;
}

// x[t][j] = mean_s xn[t][s][j] sigmoid(gate[t][s][j]) with xn = h inv nw rebuilt from the norm, in f32 and quantized
// to q8_1 (xq / xd [T][D]): grid (D / 256, T), 256 threads.
MP_KERNEL void qw_hc_mean(const float* __restrict__ h, const float* __restrict__ inv, const float* __restrict__ nw, const float* __restrict__ gate,
                             float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int D, int HC) {
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    float acc = 0.0f;
    for (int s = 0; s < HC; ++s) {
        const size_t o = ((size_t)t * HC + s) * D + j;
        acc += h[o] * inv[t * HC + s] * nw[s * D + j] * sigm(gate[o]);
    }
    const float v = acc / (float)HC;
    const size_t i = (size_t)t * D + j;
    x[i] = v;
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
}
