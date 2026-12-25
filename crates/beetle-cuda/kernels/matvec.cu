// Generic kernels for a weight matrix in any supported format: activation quantization, the matvec and the row gather.
// Quantized formats go through codecs.cuh with int8 activations (q8_1 blocks of 32, as in llama.cpp); F32 / F16 / BF16
// matrices take f32 activations.
#include "mvq.cuh"
#include "mvf.cuh"

// q8_1 activations: one warp per 32-value block, d = amax / 127, xq = round(x / d). n a multiple of 32.
BT_KERNEL void bt_quant_q8_1(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? x[i] : 0.0f;
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    if (i < n) {
        xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
    }
}

// One kernel per weight format, so that each has the register count of its own decoder.
//
// bt_mv_q_<format>: y[n] (+)= W[n] . x for a quantized W [N][K]. tpr threads per row (8, 16, 32, 64 or 128: short rows
// take fewer, few rows more), 256 / tpr rows per block; add != 0 accumulates into y.
//
// bt_mv_q_ex_<format>, for experts: grid (N tpr / 256, slots). W stacks N rows per expert; slot s multiplies those of
// expert ids[s] with the activations at xq + s x_stride (0 when every slot reads the same) into y + s y_stride.
#define BT_MV_Q(FM) \
    BT_KERNEL void __launch_bounds__(256) \
        bt_mv_q_##FM(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd, \
                     float* __restrict__ y, int N, int K, int add, int tpr) { \
        mvq_tpr<FM>(w, xq, xd, y, N, K, add, 0, tpr); \
    } \
    BT_KERNEL void __launch_bounds__(256) \
        bt_mv_q_ex_##FM(const uint8_t* __restrict__ w, const int* __restrict__ ids, const int8_t* __restrict__ xq, \
                        const float* __restrict__ xd, int x_stride, float* __restrict__ y, int y_stride, int N, int K, \
                        int tpr) { \
        const int s = blockIdx.y; \
        mvq_tpr<FM>(w, xq + (size_t)s * x_stride, xd + (size_t)s * x_stride / 32, y + (size_t)s * y_stride, N, K, 0, \
                    (size_t)ids[s] * N, tpr); \
    }
BT_MV_Q(2)
BT_MV_Q(3)
BT_MV_Q(6)
BT_MV_Q(7)
BT_MV_Q(8)
BT_MV_Q(10)
BT_MV_Q(11)
BT_MV_Q(12)
BT_MV_Q(13)
BT_MV_Q(14)
BT_MV_Q(16)
BT_MV_Q(17)
BT_MV_Q(18)
BT_MV_Q(19)
BT_MV_Q(20)
BT_MV_Q(21)
BT_MV_Q(22)
BT_MV_Q(23)
BT_MV_Q(29)
BT_MV_Q(39)
BT_MV_Q(42)
BT_MV_Q(108)

// bt_mv_q_multi_<format>: up to four matrices of one format reading the same x (K values) in one launch, y_i = W_i x:
// the blocks of matrix 0 first, then those of 1, ... (ceil(n_i tpr / 256) each; n_i 0 for an unused slot).
#define BT_MV_Q_MULTI(FM) \
    BT_KERNEL void __launch_bounds__(256) \
        bt_mv_q_multi_##FM(const int8_t* __restrict__ xq, const float* __restrict__ xd, int K, int tpr, \
                           const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0, \
                           const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1, \
                           const uint8_t* __restrict__ w2, float* __restrict__ y2, int n2, \
                           const uint8_t* __restrict__ w3, float* __restrict__ y3, int n3) { \
        const int rpb = 256 / tpr, b0 = (n0 + rpb - 1) / rpb, b1 = (n1 + rpb - 1) / rpb, b2 = (n2 + rpb - 1) / rpb; \
        int b = blockIdx.x; \
        if (b < b0) return mvq_tpr<FM>(w0, xq, xd, y0, n0, K, 0, 0, tpr, b); \
        b -= b0; \
        if (b < b1) return mvq_tpr<FM>(w1, xq, xd, y1, n1, K, 0, 0, tpr, b); \
        b -= b1; \
        if (b < b2) return mvq_tpr<FM>(w2, xq, xd, y2, n2, K, 0, 0, tpr, b); \
        mvq_tpr<FM>(w3, xq, xd, y3, n3, K, 0, 0, tpr, b - b2); \
    }
BT_MV_Q_MULTI(12)
BT_MV_Q_MULTI(13)
BT_MV_Q_MULTI(14)
BT_MV_Q_MULTI(23)
BT_MV_Q_MULTI(108)

// y[n] (+)= W[n] . x for a float-typed W [N][K] (F32 / F16 / BF16) and f32 x; a warp per row.
BT_KERNEL void __launch_bounds__(256) bt_mv_f(const uint8_t* __restrict__ w, int fmt, const float* __restrict__ x, float* __restrict__ y, int N, int K,
                                              int add) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const float acc = warp_sum(fmt == 0 ? mvf_dot<0>(w, x, row, K, lane) : fmt == 1 ? mvf_dot<1>(w, x, row, K, lane) : mvf_dot<30>(w, x, row, K, lane));
    if (lane == 0) y[row] = add ? y[row] + acc : acc;
}

// Up to eight matrices of several formats, float ones among them, that read the same activations: x, and xq and xd for the
// quantized ones. The blocks of matrix 0 come first, then those of 1, ...; `end` is where those of a matrix end, 0 for an
// unused place.
struct MvPart {
    const uint8_t* w;
    float* y;
    int n, fmt, end, unused;
};
struct MvParts {
    MvPart at[8];
};

BT_KERNEL void __launch_bounds__(256) bt_mv_mixed(MvParts parts, const float* __restrict__ x, const int8_t* __restrict__ xq,
                                                  const float* __restrict__ xd, int K, int tpr) {
    int i = 0;
    while (i < 7 && (int)blockIdx.x >= parts.at[i].end) ++i;
    const MvPart p = parts.at[i];
    const int b = blockIdx.x - (i ? parts.at[i - 1].end : 0);
    switch (p.fmt) {
        case 12: return mvq_tpr<12>(p.w, xq, xd, p.y, p.n, K, 0, 0, tpr, b);
        case 13: return mvq_tpr<13>(p.w, xq, xd, p.y, p.n, K, 0, 0, tpr, b);
        case 14: return mvq_tpr<14>(p.w, xq, xd, p.y, p.n, K, 0, 0, tpr, b);
        case 23: return mvq_tpr<23>(p.w, xq, xd, p.y, p.n, K, 0, 0, tpr, b);
        case 108: return mvq_tpr<108>(p.w, xq, xd, p.y, p.n, K, 0, 0, tpr, b);
    }
    const int row = b * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= p.n) return;
    const float acc = warp_sum(p.fmt == 0 ? mvf_dot<0>(p.w, x, row, K, lane) : p.fmt == 1 ? mvf_dot<1>(p.w, x, row, K, lane) : mvf_dot<30>(p.w, x, row, K, lane));
    if (lane == 0) p.y[row] = acc;
}

// bt_mv_f over up to two float matrices of the same format reading the same x: the blocks of matrix 0, then of 1.
BT_KERNEL void __launch_bounds__(256) bt_mv_f_multi(int fmt, const float* __restrict__ x, int K, const uint8_t* __restrict__ w0, float* __restrict__ y0,
                                                    int n0, const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1) {
    const int b0 = (n0 + 7) / 8, second = (int)blockIdx.x >= b0;
    const uint8_t* w = second ? w1 : w0;
    float* y = second ? y1 : y0;
    const int N = second ? n1 : n0, row = ((int)blockIdx.x - (second ? b0 : 0)) * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const float acc = warp_sum(fmt == 0 ? mvf_dot<0>(w, x, row, K, lane) : fmt == 1 ? mvf_dot<1>(w, x, row, K, lane) : mvf_dot<30>(w, x, row, K, lane));
    if (lane == 0) y[row] = acc;
}

// out[b][:] = dequant(W[rows[b]]) for any format, K values per row; grid = number of rows.
BT_KERNEL void bt_rows(const uint8_t* __restrict__ w, int fmt, const int* __restrict__ rows, int K, float* __restrict__ out) {
    const size_t r = (size_t)rows[blockIdx.x];
    out += (size_t)blockIdx.x * K;
    if (fmt == 0 || fmt == 1 || fmt == 30) {
        const uint8_t* p = w + r * (size_t)K * (fmt == 0 ? 4 : 2);
        for (int i = threadIdx.x; i < K; i += blockDim.x) out[i] = fval(p, fmt, i);
        return;
    }
    const uint8_t* p = w + r * cdc::row_bytes(fmt, K);
    for (int g = threadIdx.x; g < K / 32; g += blockDim.x) {
        const cdc::G32 q = cdc::g32(fmt, p, g);
#pragma unroll
        for (int i = 0; i < 32; ++i) out[32 * g + i] = cdc::g32_value(q, i);
    }
}
