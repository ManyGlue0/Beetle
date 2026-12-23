// Products of a few token rows (up to 8: drafts to verify, parallel requests), where the tiles of matmul.cu would be
// mostly empty. The arguments are those of matmul.cu's kernels.
#include "mvq.cuh"
#include "mvf.cuh"

// Up to 8 token rows against W at once, each weight group decoded once. Dense: activation and output row r for r < T. Grouped (MoE, tiles of at most 8 entries):
// block y takes tile k = (expert, first, end) of the entry list; entry c reads activation row ent[c] / adiv and
// writes output row ent[c]. tpr (8, 16 or 32) threads per weight row, 256 / tpr rows per block.
template <int FM, int TPR>
__device__ __forceinline__ void mvqt_rows(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                          float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles,
                                          const int* __restrict__ n_tiles) {
    __shared__ int sA[8], sO[8];
    __shared__ float red[8][8];  // [warp][token row], TPR > 32
    int nr, expert = 0;
    if (tiles) {
        if ((int)blockIdx.y >= *n_tiles) return;
        const int4 tl = tiles[blockIdx.y];
        expert = tl.x;
        nr = min(8, tl.z - tl.y);
        if ((int)threadIdx.x < nr) {
            sA[threadIdx.x] = ent[tl.y + threadIdx.x] / adiv;
            sO[threadIdx.x] = ent[tl.y + threadIdx.x];
        }
    } else {
        nr = min(T, 8);
        if ((int)threadIdx.x < nr) sA[threadIdx.x] = sO[threadIdx.x] = threadIdx.x;
    }
    __syncthreads();
    const int t = threadIdx.x % TPR, row = blockIdx.x * (256 / TPR) + threadIdx.x / TPR;
    const int G = K / 32;
    const uint8_t* r = W + ((size_t)expert * N + min(row, N - 1)) * cdc::row_bytes(FM, K);
    const cdc::Tabs TB = cdc::global_tabs(FM);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // rows past N compute nothing but stay for the reductions
    for (int g = row < N ? t : G; g < G; g += TPR) {
        const cdc::G32 q = cdc::g32t(FM, r, g, TB);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < nr) {
                const int8_t* xg = xq + (size_t)sA[j] * K + 32 * g;
                const int4 a = *reinterpret_cast<const int4*>(xg), b = *reinterpret_cast<const int4*>(xg + 16);
                const int x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                const float sc = xd[(size_t)sA[j] * G + g];
                acc[j] += cdc::g32_dot(q, x, sc, sc);
            }
        }
    }
    constexpr int WS = TPR < 32 ? TPR : 32;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int o = WS / 2; o > 0; o >>= 1) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], o);
    }
    if (TPR > 32) {
        const int w = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) red[w][j] = acc[j];
        }
        __syncthreads();
        if (t == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = 0.0f;
                for (int k = 0; k < TPR / 32; ++k) v += red[w + k][j];
                acc[j] = v;
            }
        }
    }
    if (t == 0 && row < N) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (j < nr) y[(size_t)sO[j] * ldy + row] = acc[j];
    }
}

#define BT_MV_QT(FM) \
    BT_KERNEL void __launch_bounds__(256) \
        bt_mv_qt_##FM(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, \
                      float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, int adiv, \
                      const int4* __restrict__ tiles, const int* __restrict__ n_tiles, int tpr) { \
        switch (tpr) { \
            case 8: mvqt_rows<FM, 8>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break; \
            case 16: mvqt_rows<FM, 16>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break; \
            case 64: mvqt_rows<FM, 64>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break; \
            case 128: mvqt_rows<FM, 128>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break; \
            default: mvqt_rows<FM, 32>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break; \
        } \
    }
BT_MV_QT(2)
BT_MV_QT(6)
BT_MV_QT(7)
BT_MV_QT(8)
BT_MV_QT(10)
BT_MV_QT(11)
BT_MV_QT(12)
BT_MV_QT(13)
BT_MV_QT(14)
BT_MV_QT(16)
BT_MV_QT(17)
BT_MV_QT(18)
BT_MV_QT(19)
BT_MV_QT(20)
BT_MV_QT(21)
BT_MV_QT(22)
BT_MV_QT(23)
BT_MV_QT(29)
BT_MV_QT(39)
BT_MV_QT(42)
BT_MV_QT(108)

// bt_mv_qt_g2_F_S: the grouped short chain of bt_mv_qt_F (routed experts, tiles in block y < gridDim.y - 1) and,
// in the last block row, the shared expert Ws [N][K] of format S over the T dense rows (activations xqs / xds,
// output ys rows ldys apart): one launch for both. tpr 16 or 32.
#define BT_MV_QT_G2(FM, FS) \
    BT_KERNEL void __launch_bounds__(256) \
        bt_mv_qt_g2_##FM##_##FS(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int N, int K, \
                                const int8_t* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, \
                                int ldy, int T, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles, \
                                const int* __restrict__ n_tiles, int tpr, const int8_t* __restrict__ xqs, \
                                const float* __restrict__ xds, float* __restrict__ ys, int ldys) { \
        if (blockIdx.y == gridDim.y - 1) { \
            if (tpr == 16) mvqt_rows<FS, 16>(Ws, N, K, xqs, xds, ys, ldys, T, nullptr, 1, nullptr, nullptr); \
            else mvqt_rows<FS, 32>(Ws, N, K, xqs, xds, ys, ldys, T, nullptr, 1, nullptr, nullptr); \
            return; \
        } \
        if (tpr == 16) mvqt_rows<FM, 16>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); \
        else mvqt_rows<FM, 32>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); \
    }
#define BT_SHORT_EXPERTS(FM) BT_MV_QT_G2(FM, 13) BT_MV_QT_G2(FM, 14) BT_MV_QT_G2(FM, 108)
BT_SHORT_EXPERTS(12)
BT_SHORT_EXPERTS(13)
BT_SHORT_EXPERTS(14)
BT_SHORT_EXPERTS(16)
BT_SHORT_EXPERTS(17)
BT_SHORT_EXPERTS(18)
BT_SHORT_EXPERTS(19)
BT_SHORT_EXPERTS(21)
BT_SHORT_EXPERTS(22)
BT_SHORT_EXPERTS(23)
BT_SHORT_EXPERTS(29)

// y[t][n] = W[n] . x[t] for a float W (F32 / BF16) and T <= 8 token rows of f32 x (rows ldx apart; y rows ldy
// apart): WPR warps per weight row, each a WPR-th of K (a multiple of 128 WPR), 8 / WPR rows per block. The
// weights are read once for all the rows (a short pass: speculative verify, draft rows), where the tensor-core
// tile of bt_mm_fm would be mostly empty.
template <int FM, int WPR>
__device__ __forceinline__ void mv_ft(const uint8_t* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                                      int T) {
    constexpr int ES = FM == 0 ? 4 : 2, RPB = 8 / WPR;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * RPB + w / WPR, pw = w % WPR, kp = K / WPR;
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (row < N) {
        const uint8_t* r = W + ((size_t)row * K + (size_t)pw * kp) * ES;
        const float* xr = x + pw * kp;
#pragma unroll 4
        for (int i = 4 * lane; i < kp; i += 128) {
            float a, b, c, d;
            if (FM == 0) {
                const float4 v = *reinterpret_cast<const float4*>(r + 4 * (size_t)i);
                a = v.x; b = v.y; c = v.z; d = v.w;
            } else {
                const uint2 v = *reinterpret_cast<const uint2*>(r + 2 * (size_t)i);
                a = bf2f(v.x & 0xffff); b = bf2f(v.x >> 16); c = bf2f(v.y & 0xffff); d = bf2f(v.y >> 16);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    const float4 xv = *reinterpret_cast<const float4*>(xr + (size_t)t * ldx + i);
                    acc[t] = fmaf(a, xv.x, fmaf(b, xv.y, fmaf(c, xv.z, fmaf(d, xv.w, acc[t]))));
                }
            }
        }
    }
    __shared__ float part[8][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) part[w][t] = v;
    }
    __syncthreads();
    if (pw == 0 && lane < T && row < N) {
        float v = 0.0f;
        for (int k = 0; k < WPR; ++k) v += part[w + k][lane];
        y[(size_t)lane * ldy + row] = v;
    }
}

// bt_mv_ft: grid ceil(N / (8 / wpr)), 256 threads; fmt 0 (F32) or 30 (BF16), wpr 1, 2, 4 or 8.
BT_KERNEL void __launch_bounds__(256) bt_mv_ft(const uint8_t* __restrict__ W, int fmt, int N, int K, const float* __restrict__ x, int ldx,
                                               float* __restrict__ y, int ldy, int T, int wpr) {
#define BT_MV_FT(P) \
    if (wpr == P) { \
        if (fmt == 0) mv_ft<0, P>(W, N, K, x, ldx, y, ldy, T); \
        else mv_ft<30, P>(W, N, K, x, ldx, y, ldy, T); \
        return; \
    }
    BT_MV_FT(1)
    BT_MV_FT(2)
    BT_MV_FT(4)
    BT_MV_FT(8)
}

// bt_mv_qr_<format>: dense products of T token rows (2 to 8) like bt_mv_qt_<format>'s with 32 threads per row, and equal
// to them bit by bit, but a thread takes four rows of W, for which it loads and sums the activations once: with more than
// one token those loads take longer than those of W. A block per 32 rows, so that a small product does not fill the GPU.
template <int FM, int T>
__device__ __forceinline__ void mvqr_rows(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                          float* __restrict__ y, int ldy) {
    constexpr int R = 4;
    const int t = threadIdx.x & 31, first = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R, G = K / 32;
    const size_t bytes = cdc::row_bytes(FM, K);
    const uint8_t* w = W + first * bytes;
    const int rows = min(R, N - first);
    const cdc::Tabs TB = cdc::global_tabs(FM);
    float acc[R][T] = {};
    for (int g = t; g < G; g += 32) {
        int x[T][8], lo[T], hi[T];
        float s[T];
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const int8_t* xg = xq + (size_t)j * K + 32 * g;
            const int4 a = *reinterpret_cast<const int4*>(xg), b = *reinterpret_cast<const int4*>(xg + 16);
            x[j][0] = a.x, x[j][1] = a.y, x[j][2] = a.z, x[j][3] = a.w;
            x[j][4] = b.x, x[j][5] = b.y, x[j][6] = b.z, x[j][7] = b.w;
            s[j] = xd[(size_t)j * G + g];
            lo[j] = hi[j] = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lo[j] = __dp4a(0x01010101, x[j][i], lo[j]);
                hi[j] = __dp4a(0x01010101, x[j][i + 4], hi[j]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= rows) break;
            const cdc::G32 q = cdc::g32t(FM, w + r * bytes, g, TB);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                int a = 0, b = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a = __dp4a(q.q[i], x[j][i], a);
                    b = __dp4a(q.q[i + 4], x[j][i + 4], b);
                }
                acc[r][j] += cdc::g32_fin(a, b, lo[j], hi[j], q, s[j], s[j]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float v = warp_sum(acc[r][j]);
            if (t == 0 && r < rows) y[(size_t)j * ldy + first + r] = v;
        }
}

// Not for Q2_K (10) and Q3_K (11), which it makes slower.
#define BT_MV_QR(FM) \
    BT_KERNEL void __launch_bounds__(256) \
        bt_mv_qr_##FM(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, \
                      float* __restrict__ y, int ldy, int T) { \
        switch (T) { \
            case 2: mvqr_rows<FM, 2>(W, N, K, xq, xd, y, ldy); break; \
            case 3: mvqr_rows<FM, 3>(W, N, K, xq, xd, y, ldy); break; \
            case 4: mvqr_rows<FM, 4>(W, N, K, xq, xd, y, ldy); break; \
            case 5: mvqr_rows<FM, 5>(W, N, K, xq, xd, y, ldy); break; \
            case 6: mvqr_rows<FM, 6>(W, N, K, xq, xd, y, ldy); break; \
            case 7: mvqr_rows<FM, 7>(W, N, K, xq, xd, y, ldy); break; \
            case 8: mvqr_rows<FM, 8>(W, N, K, xq, xd, y, ldy); break; \
        } \
    }
BT_MV_QR(2)
BT_MV_QR(6)
BT_MV_QR(7)
BT_MV_QR(8)
BT_MV_QR(12)
BT_MV_QR(13)
BT_MV_QR(14)
BT_MV_QR(16)
BT_MV_QR(17)
BT_MV_QR(18)
BT_MV_QR(19)
BT_MV_QR(20)
BT_MV_QR(21)
BT_MV_QR(22)
BT_MV_QR(23)
BT_MV_QR(29)
BT_MV_QR(39)
BT_MV_QR(42)
BT_MV_QR(108)
