// Gated DeltaNet for one token: the input projection with the causal conv as its epilogue, then the recurrence.
#include "mvq.cuh"
#include "activations.cuh"

// Rows of W [N][K] against q8_1 activations, TPR threads per row: y[row] = acc for every row; rows below C (the
// conv channels) also go through the depthwise causal conv of kernel KC (dilation 1) and silu, as qw_conv:
//   out[c] = silu(cw[c][KC-1] acc + sum_k cw[c][k] state[k][c]),  state shifted by one token, acc appended.
template <int FM, int TPR>
__device__ __forceinline__ void mv_conv_rows(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                             float* __restrict__ y, int N, int K, int C, float* __restrict__ state, const float* __restrict__ cw,
                                             float* __restrict__ out, int KC) {
    const int t = threadIdx.x % TPR, row = blockIdx.x * (256 / TPR) + threadIdx.x / TPR;
    // the conv's weights and history do not depend on the dot: loaded before it (kernel 4, the usual size), so the
    // epilogue is arithmetic and stores instead of a chain of loads at the end of every block
    constexpr int KM = 4;
    float cwv[KM - 1], st[KM - 1], cl = 0.0f;
    const bool conv_row = t == 0 && row < C && KC <= KM;
    if (conv_row) {
        cl = cw[row * KC + KC - 1];
#pragma unroll
        for (int k = 0; k < KM - 1; ++k) cwv[k] = k < KC - 1 ? cw[row * KC + k] : 0.0f;
#pragma unroll
        for (int j = 0; j < KM - 1; ++j) st[j] = j < KC - 1 ? state[(size_t)j * C + row] : 0.0f;
    }
    float acc = row < N ? mvq_dot<FM, TPR>(w, xq, xd, row, K, t) : 0.0f;
    acc = row_sum<TPR>(acc);
    if (t != 0 || row >= N) return;
    y[row] = acc;
    if (row >= C) return;
    const int c = row, hist = KC - 1;
    if (conv_row) {
        // state rows j = 0 .. hist-1 hold the last hist inputs, oldest first
        float a = cl * acc;
#pragma unroll
        for (int k = 0; k < KM - 1; ++k)
            if (k < hist) a += cwv[k] * st[k];
#pragma unroll
        for (int j = 0; j < KM - 2; ++j)
            if (j < hist - 1) state[(size_t)j * C + c] = st[j + 1];
        state[(size_t)(hist - 1) * C + c] = acc;
        out[c] = siluf(a);
        return;
    }
    float a = cw[c * KC + KC - 1] * acc;
    for (int k = 0; k < KC - 1; ++k) a += cw[c * KC + k] * state[(size_t)(hist - (KC - 1 - k)) * C + c];
    for (int j = 0; j < hist - 1; ++j) state[(size_t)j * C + c] = state[(size_t)(j + 1) * C + c];
    state[(size_t)(hist - 1) * C + c] = acc;
    out[c] = siluf(a);
}

// qw_mv_conv_F: grid ceil(N tpr / 256) + ceil(nb tpr / 256), 256 threads; tpr 16, 32 or 64. The blocks past the
// projection's run the beta / alpha rows wb [nb][K] (repacked Q8_0, the same x) into yb: one launch for both.
#define QW_MV_CONV(FM)                                                                                                 \
    MP_KERNEL void __launch_bounds__(256)                                                                              \
        qw_mv_conv_##FM(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,     \
                        float* __restrict__ y, int N, int K, int C, float* __restrict__ state, const float* __restrict__ cw, \
                        float* __restrict__ out, int KC, int tpr, const uint8_t* __restrict__ wb,                      \
                        float* __restrict__ yb, int nb) {                                                              \
        const int bq = (N * tpr + 255) / 256;                                                                          \
        if ((int)blockIdx.x >= bq) return mvq_tpr<108>(wb, xq, xd, yb, nb, K, 0, 0, tpr, blockIdx.x - bq);             \
        if (tpr == 64) mv_conv_rows<FM, 64>(w, xq, xd, y, N, K, C, state, cw, out, KC);                                \
        else if (tpr == 16) mv_conv_rows<FM, 16>(w, xq, xd, y, N, K, C, state, cw, out, KC);                           \
        else mv_conv_rows<FM, 32>(w, xq, xd, y, N, K, C, state, cw, out, KC);                                          \
    }
QW_MV_CONV(8)
QW_MV_CONV(12)
QW_MV_CONV(13)
QW_MV_CONV(14)
QW_MV_CONV(23)
QW_MV_CONV(108)

// Grid (nv V heads, 4 chunks of 32 value channels), 128 threads: lane = value channel j of the chunk, warp w = key
// rows 32 w .. 32 w + 31. conv = silu'd [q (nk heads) | k (nk) | v (nv)], ba = [beta (nv) | alpha (nv)],
// S = state [nv][128 (key i)][128 (value j)]. After the delta rule update, o = S^T q / sqrt(128) -> o[h][j] (the
// gated norm follows in qw_delta_out).
MP_KERNEL void __launch_bounds__(128) qw_deltanet(const float* __restrict__ conv, const float* __restrict__ ba, const float* __restrict__ dt_bias,
                                                  const float* __restrict__ ssm_a, float* __restrict__ S, float* __restrict__ o, int nk, int nv,
                                                  float eps) {
    constexpr int DH = 128;
    const int h = blockIdx.x, kh = h % nk, t = threadIdx.x, lane = t & 31, w = t >> 5, j = 32 * blockIdx.y + lane;
    __shared__ float qs[DH], ks[DH], red[4][32];
    float q = conv[kh * DH + t], k = conv[(nk + kh) * DH + t];
    // l2 norms (x / sqrt(sum x^2 + eps)); q also takes the 1/sqrt(d) attention scale
    const float sq = block_sum(q * q), sk = block_sum(k * k);
    qs[t] = q / sqrtf(sq + eps) * rsqrtf((float)DH);
    ks[t] = k / sqrtf(sk + eps);
    __syncthreads();
    const float v = conv[2 * nk * DH + h * DH + j];
    const float beta = sigm(ba[h]);
    const float a = ba[nv + h] + dt_bias[h];
    const float sp = a > 20.0f ? a : log1pf(expf(a));
    const float decay = expf(sp * ssm_a[h]);
    float* Sh = S + (size_t)h * DH * DH + (size_t)(32 * w) * DH + j;
    float s[32], kv = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        s[i] = Sh[i * DH];
        kv += s[i] * ks[32 * w + i];
    }
    red[w][lane] = kv;
    __syncthreads();
    kv = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    const float delta = (v - decay * kv) * beta;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float sn = s[i] * decay + ks[32 * w + i] * delta;
        Sh[i * DH] = sn;
        acc += sn * qs[32 * w + i];
    }
    __syncthreads();
    red[w][lane] = acc;
    __syncthreads();
    if (w == 0) o[h * DH + j] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
}
