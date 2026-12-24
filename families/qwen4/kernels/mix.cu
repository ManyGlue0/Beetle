// The hyper-connection mix of a few tokens in three kernels: qw_hc_norm takes in the output of the block before, norms
// and quantizes; qw_hc_down_F is the down projection with its silu / inject epilogue; qw_hc_up_F quantizes the low-rank
// vector, projects it up and takes the gated mean of the streams.
#include "mvq.cuh"
#include "activations.cuh"

// 1 / rms of stream s from the NB partial sums of squares ssp[s][NB] of its D values.
__device__ __forceinline__ float hc_inv(const float* __restrict__ ssp, int s, int NB, int D, float eps) {
    float ss = 0.0f;
    for (int b = 0; b < NB; ++b) ss += ssp[s * NB + b];
    return 1.0f / sqrtf(ss / D + eps);
}

// Part 1a, grid (HC, D / 256), 256 threads, a value each. With y or ed set first the pending combine of the
// previous block, h += y * 2 sigmoid(inject[s]) (qw_hc_post), written back; ed set: y is the unsummed MoE output,
// y = sum_e wts[e] ed[e] + sigmoid(sg) sd (qw_moe_sum). Then h * nw quantized to q8_1 (xq, xd: a warp per group as
// in bt_quant_q8_1; q8_1 is scale-invariant, so the 1 / rms of the norm is applied by its users), and the block's
// sum of squares of h to ssp[s][blockIdx.y].
__device__ __forceinline__ void hc_norm1(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject,
                                                 const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd,
                                                 const float* __restrict__ sg, int n_used, const float* __restrict__ nw, int8_t* __restrict__ xq,
                                                 float* __restrict__ xd, float* __restrict__ ssp, int D) {
    const int s = blockIdx.x, j = blockIdx.y * 256 + threadIdx.x, i = s * D + j;
    float v = h[i];
    if (y || ed) {
        float yj;
        if (ed) {
            float acc = 0.0f;
            for (int e = 0; e < n_used; ++e) acc += wts[e] * ed[e * D + j];
            yj = acc + sigm(sg[0]) * sd[j];
        } else {
            yj = y[j];
        }
        v += yj * 2.0f * sigm(inject[s]);
        h[i] = v;
    }
    const float ss = block_sum(v * v);
    if (threadIdx.x == 0) ssp[s * gridDim.y + blockIdx.y] = ss;
    const float x = v * nw[i];
    const float amax = warp_max(fabsf(x));
    const float d = amax / 127.0f;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(x / d);
    if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
}

// qw_hc_norm over T tokens (a short pass): grid (HC, D / 256, T), every buffer [T][...]: h, xq [T][HC D], y [T][D],
// inject [T][HC], ed [T][n_used][D], sd [T][D], wts [T][n_used], router logits [T][ld] (the shared expert's gate
// at n_expert), ssp [T][HC][D / 256].
BT_KERNEL void __launch_bounds__(256) qw_hc_norm(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ inject,
                                                   const float* __restrict__ ed, const float* __restrict__ wts, const float* __restrict__ sd,
                                                   const float* __restrict__ logits, int ld, int n_expert, int n_used, const float* __restrict__ nw,
                                                   int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ ssp, int D) {
    const int t = blockIdx.z, HC = gridDim.x, NB = gridDim.y;
    const size_t n = (size_t)HC * D;
    hc_norm1(h + t * n, y ? y + (size_t)t * D : y, inject ? inject + t * HC : inject, ed ? ed + (size_t)t * n_used * D : ed, wts ? wts + t * n_used : wts,
             sd ? sd + (size_t)t * D : sd, logits ? logits + (size_t)t * ld + n_expert : logits, n_used, nw, xq + t * n, xd + t * n / 32, ssp + (size_t)t * HC * NB, D);
}

// Part 1b, for MIXED tokens at a time as in part 2: rows of the down projection W [NR][HC D] against part 1a's activations,
// TPR (<= D / 32) threads per row, each stream's part of the dot scaled by its 1 / rms: lo[r] = silu(acc / HC) for r < R,
// inject[r - R] = acc / HC for the rest (inject may be null when NR == R).
constexpr int MIXED = 4;
template <int FM, int TPR, int TOKENS>
__device__ __forceinline__ void hc_down(const int8_t* __restrict__ xq, const float* __restrict__ xd, const uint8_t* __restrict__ W, int NR, int D, int R,
                                        int HC, float* __restrict__ lo, float* __restrict__ inject, const float* __restrict__ ssp, int NB, float eps) {
    __shared__ float inv[TOKENS][8];
    const int tr = threadIdx.x % TPR, row = blockIdx.x * (256 / TPR) + threadIdx.x / TPR, gps = D / 32;
    const size_t n = (size_t)HC * D;
    const bool fast = row < NR && gps == TPR && HC == 4;
    const uint8_t* r = W + (size_t)min(row, NR - 1) * cdc::row_bytes(FM, HC * D);
    const cdc::Tabs TB = cdc::global_tabs(FM);
    float acc[TOKENS] = {};
    // one group per stream and thread (the usual shape): every stream's weights and activations loaded at once,
    // before the norm's 1 / rms is read and shared, then the dots (a loop over the streams waits for one round
    // trip to memory per stream)
    cdc::G32 q[4];
    int4 u[4], b[4];
    float sc[4];
    const auto activations = [&](int c) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t g = c * (n / 32) + s * gps + tr;
            u[s] = *reinterpret_cast<const int4*>(xq + 32 * g);
            b[s] = *reinterpret_cast<const int4*>(xq + 32 * g + 16);
            sc[s] = xd[g];
        }
    };
    if (fast) {
#pragma unroll
        for (int s = 0; s < 4; ++s) q[s] = cdc::g32t(FM, r, s * gps + tr, TB);
        activations(0);
    }
    if (threadIdx.x < HC * TOKENS) inv[threadIdx.x / HC][threadIdx.x % HC] = hc_inv(ssp + threadIdx.x / HC * HC * NB, threadIdx.x % HC, NB, D, eps);
    __syncthreads();
    if (fast) {
#pragma unroll
        for (int c = 0; c < TOKENS; ++c) {
            if (c > 0) activations(c);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int x[8] = {u[s].x, u[s].y, u[s].z, u[s].w, b[s].x, b[s].y, b[s].z, b[s].w};
                acc[c] += cdc::g32_dot(q[s], x, sc[s], sc[s]) * inv[c][s];
            }
        }
    } else if (row < NR) {
        for (int s = 0; s < HC; ++s) {
            float a[TOKENS] = {};
            for (int g = s * gps + tr; g < (s + 1) * gps; g += TPR) {
                const cdc::G32 q = cdc::g32t(FM, r, g, TB);
#pragma unroll
                for (int c = 0; c < TOKENS; ++c) {
                    const int8_t* xg = xq + c * n + 32 * g;
                    const int4 u = *reinterpret_cast<const int4*>(xg), b = *reinterpret_cast<const int4*>(xg + 16);
                    const int x[8] = {u.x, u.y, u.z, u.w, b.x, b.y, b.z, b.w};
                    const float sc = xd[c * (n / 32) + g];
                    a[c] += cdc::g32_dot(q, x, sc, sc);
                }
            }
#pragma unroll
            for (int c = 0; c < TOKENS; ++c) acc[c] += a[c] * inv[c][s];
        }
    }
#pragma unroll
    for (int c = 0; c < TOKENS; ++c) {
        const float v = row_sum<TPR>(acc[c]) / (float)HC;
        if (tr == 0 && row < NR) {
            if (row < R) lo[c * R + row] = siluf(v);
            else if (inject) inject[c * HC + row - R] = v;
        }
    }
}

// Part 2, for TOKENS tokens at a time, from MIXED blockIdx.y on, of which the first nt count: they share the loads of W.
// Every block quantizes lo (R = 256 values) into shared memory and computes the up projection rows s D + i (W [HC D][R],
// TPR threads each) of E = 256 / TPR / HC consecutive elements i, a multiple of 32, then
// x[i] = mean_s xn[s][i] * sigmoid(acc[s][i]) with xn = h * inv[s] * nw rebuilt from part 1's norm. With xq set, x also
// quantized as by bt_quant_q8_1.
constexpr int UP_TPR = 2;
template <int FM, int TPR, int TOKENS>
__device__ __forceinline__ void hc_mix2(const float* __restrict__ lo, const uint8_t* __restrict__ W, const float* __restrict__ h,
                                        const float* __restrict__ nw, const float* __restrict__ ssp, int NB, float eps,
                                        float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int HC, int D, int nt) {
    constexpr int R = 256, RPB = 256 / TPR;
    __shared__ __align__(16) int8_t sxq[TOKENS][R];
    __shared__ float sxd[TOKENS][R / 32];
    __shared__ float sg[TOKENS][RPB];
    __shared__ float inv[TOKENS][8];
    const int t = threadIdx.x;
    const size_t n = (size_t)HC * D;
    if (t < HC * nt) inv[t / HC][t % HC] = hc_inv(ssp + t / HC * HC * NB, t % HC, NB, D, eps);
    const int E = RPB / HC, j = t / TPR, s = j / E, e = j % E, i = blockIdx.x * E + e, row = s * D + i, tr = t % TPR;
    // this thread's weight groups and the row's stream values first: they do not depend on lo
    constexpr int GROUPS = R / 32 / TPR;
    cdc::G32 q[GROUPS];
    const uint8_t* w = W + (size_t)row * cdc::row_bytes(FM, R);
    const cdc::Tabs TB = cdc::global_tabs(FM);
#pragma unroll
    for (int g = 0; g < GROUPS; ++g) q[g] = cdc::g32t(FM, w, g * TPR + tr, TB);
    float hv[TOKENS], v[TOKENS];
    const float norm = nw[row];
#pragma unroll
    for (int c = 0; c < TOKENS; ++c) {
        hv[c] = h[c * n + row] * norm;
        v[c] = lo[c * R + t];
    }
#pragma unroll
    for (int c = 0; c < TOKENS; ++c) {
        const float amax = warp_max(fabsf(v[c]));
        const float d = amax / 127.0f;
        sxq[c][t] = amax == 0.0f ? 0 : (int8_t)roundf(v[c] / d);
        if ((t & 31) == 0) sxd[c][t >> 5] = d;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < TOKENS; ++c) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < GROUPS; ++k) {
            const int g = k * TPR + tr;
            const int4 u = *reinterpret_cast<const int4*>(sxq[c] + 32 * g), b = *reinterpret_cast<const int4*>(sxq[c] + 32 * g + 16);
            const int xv[8] = {u.x, u.y, u.z, u.w, b.x, b.y, b.z, b.w};
            acc += cdc::g32_dot(q[k], xv, sxd[c][g], sxd[c][g]);
        }
        acc = row_sum<TPR>(acc);
        if (tr == 0) sg[c][j] = hv[c] * inv[c][s] * sigm(acc);
    }
    __syncthreads();
    // E is 32 or more: whole warps
    if (t >= E * TOKENS) return;
    const int c = t / E, at = t % E;
    float a = 0.0f;
    for (int k = 0; k < HC; ++k) a += sg[c][k * E + at];
    a /= (float)HC;
    const size_t to = (size_t)c * D + blockIdx.x * E + at;
    x[to] = a;
    if (!xq) return;
    const float amax = warp_max(fabsf(a));
    const float d = amax / 127.0f;
    xq[to] = amax == 0.0f ? 0 : (int8_t)roundf(a / d);
    if ((t & 31) == 0) xd[to >> 5] = d;
}

// qw_hc_down_F: grid (ceil(NR tpr / 256), T / MIXED), 256 threads, tpr 32 or 64 (<= D / 32). qw_hc_up_F: grid
// (D / E, T / MIXED), 256 threads; R = 256. ssp: qw_hc_norm's NB partial sums of squares per stream. Token t's part of
// each buffer: xq / xd [T][HC D], lo [T][R], inject [T][HC], ssp [T][HC][NB], h [T][HC D], x [T][D].
#define QW_HC_KERNELS(FM)                                                                                              \
    BT_KERNEL void __launch_bounds__(256)                                                                              \
        qw_hc_down_##FM(const int8_t* __restrict__ xq, const float* __restrict__ xd, const uint8_t* __restrict__ W, int NR, \
                        int D, int R, int HC, float* __restrict__ lo, float* __restrict__ inject, int tpr,             \
                        const float* __restrict__ ssp, int NB, float eps, int T) {                                     \
        const int t = MIXED * blockIdx.y, nt = min(T - t, MIXED);                                                      \
        const size_t n = (size_t)HC * D;                                                                               \
        xq += t * n;                                                                                                   \
        xd += t * n / 32;                                                                                              \
        lo += t * R;                                                                                                   \
        if (inject) inject += t * HC;                                                                                  \
        ssp += t * HC * NB;                                                                                            \
        if (nt == 1) {                                                                                                 \
            if (tpr == 64) hc_down<FM, 64, 1>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                      \
            else hc_down<FM, 32, 1>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                                \
        }                                                                                                              \
        else if (nt == 2) {                                                                                            \
            if (tpr == 64) hc_down<FM, 64, 2>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                      \
            else hc_down<FM, 32, 2>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                                \
        }                                                                                                              \
        else if (nt == 3) {                                                                                            \
            if (tpr == 64) hc_down<FM, 64, 3>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                      \
            else hc_down<FM, 32, 3>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                                \
        }                                                                                                              \
        else {                                                                                                         \
            if (tpr == 64) hc_down<FM, 64, 4>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                      \
            else hc_down<FM, 32, 4>(xq, xd, W, NR, D, R, HC, lo, inject, ssp, NB, eps);                                \
        }                                                                                                              \
    }                                                                                                                  \
    BT_KERNEL void __launch_bounds__(256)                                                                                  \
        qw_hc_up_##FM(const float* __restrict__ lo, const uint8_t* __restrict__ W, const float* __restrict__ h,            \
                      const float* __restrict__ nw, const float* __restrict__ ssp, int NB, float eps,                      \
                      float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int HC, int D, int R, int T) {                             \
        const int t = MIXED * blockIdx.y, nt = min(T - t, MIXED);                                                         \
        const size_t n = (size_t)HC * D;                                                                                  \
        lo += (size_t)t * R;                                                                                              \
        h += t * n;                                                                                                       \
        ssp += t * HC * NB;                                                                                               \
        x += (size_t)t * D;                                                                                               \
        if (xq) xq += (size_t)t * D, xd += (size_t)t * D / 32;                                                            \
        if (nt == 1) hc_mix2<FM, UP_TPR, 1>(lo, W, h, nw, ssp, NB, eps, x, xq, xd, HC, D, 1);                       \
        else if (nt == 2) hc_mix2<FM, UP_TPR, 2>(lo, W, h, nw, ssp, NB, eps, x, xq, xd, HC, D, 2);                  \
        else if (nt == 3) hc_mix2<FM, UP_TPR, 3>(lo, W, h, nw, ssp, NB, eps, x, xq, xd, HC, D, 3);                  \
        else hc_mix2<FM, UP_TPR, 4>(lo, W, h, nw, ssp, NB, eps, x, xq, xd, HC, D, 4);                               \
    }
QW_HC_KERNELS(8)
QW_HC_KERNELS(12)
QW_HC_KERNELS(13)
QW_HC_KERNELS(14)
QW_HC_KERNELS(23)
QW_HC_KERNELS(108)
