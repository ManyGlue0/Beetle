// Products of a few token rows (up to 8: drafts to verify, parallel requests), where the tiles of matmul.cu would be
// mostly empty. The arguments are those of matmul.cu's kernels.
#include "mvq.cuh"
#include "mvf.cuh"

// Tokens whose activations a thread of mvqt_tokens loads together: more would take more registers, and then fewer blocks
// fit on a multiprocessor.
constexpr int AT_ONCE = 2;
// Rows of an expert that a thread takes, with 16 and with 32 threads to a row (`expert_rows` in ops.rs).
constexpr int EXPERT_ROWS_16 = 4, EXPERT_ROWS_32 = 2;

// NR token rows against the rows of W, of which each thread takes R and TPR threads share each: token j reads row
// ent[j] / adiv of the activations and writes row ent[j] of y, or row j of both without a list. Only the first nr
// count. The number is a constant so that a thread sends the loads of a step together, and does not wait for those of
// one token before it asks for the next's.
template <int FM, int TPR, int R, int NR>
__device__ __forceinline__ void mvqt_tokens(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                            float* __restrict__ y, int ldy, int nr, const int* __restrict__ ent, unsigned few, int adiv) {
    const int t = threadIdx.x % TPR, row = (blockIdx.x * (256 / TPR) + threadIdx.x / TPR) * R;
    const int G = K / 32, rows = min(R, N - row);
    const size_t bytes = cdc::row_bytes(FM, K);
    const uint8_t* w = W + (size_t)min(row, N - 1) * bytes;
    const cdc::Tabs TB = cdc::global_tabs(FM);
    const auto token = [&](int j) {
        const int i = min(j, nr - 1);
        return NR <= 4 ? (int)(few >> 8 * i & 0xff) : ent ? ent[i] : i;
    };
    __shared__ int many[8];
    int from[NR];
    if (NR > 4) {
        if (threadIdx.x < 8) many[threadIdx.x] = token(threadIdx.x) / adiv;
        __syncthreads();
    } else {
#pragma unroll
        for (int j = 0; j < NR; ++j) from[j] = token(j) / adiv;
    }
    float acc[R][NR] = {};
    // rows past N compute nothing but stay for the reductions
    for (int g = rows > 0 ? t : G; g < G; g += TPR) {
        constexpr int CH = NR < AT_ONCE ? NR : AT_ONCE;
        cdc::G32 q[R];
#pragma unroll
        for (int c = 0; c < NR; c += CH) {
            int x[CH][8];
            float sc[CH];
#pragma unroll
            for (int j = 0; j < CH; ++j) {
                const int i = NR > 4 ? many[c + j] : from[c + j];
                const int8_t* xg = xq + (size_t)i * K + 32 * g;
                const int4 u = *reinterpret_cast<const int4*>(xg), v = *reinterpret_cast<const int4*>(xg + 16);
                x[j][0] = u.x, x[j][1] = u.y, x[j][2] = u.z, x[j][3] = u.w;
                x[j][4] = v.x, x[j][5] = v.y, x[j][6] = v.z, x[j][7] = v.w;
                sc[j] = xd[(size_t)i * G + g];
            }
            if (c == 0) {
#pragma unroll
                for (int r = 0; r < R; ++r) q[r] = cdc::g32t(FM, w + min(r, rows - 1) * bytes, g, TB);
            }
#pragma unroll
            for (int j = 0; j < CH; ++j)
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r][c + j] += cdc::g32_dot(q[r], x[j], sc[j], sc[j]);
        }
    }
    constexpr int WS = TPR < 32 ? TPR : 32;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NR; ++j)
#pragma unroll
            for (int s = WS / 2; s > 0; s >>= 1) acc[r][j] += __shfl_xor_sync(0xffffffffu, acc[r][j], s);
    if (TPR > 32) {
        static_assert(TPR <= 32 || R == 1);
        __shared__ float red[8][NR];
        const int w = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) {
#pragma unroll
            for (int j = 0; j < NR; ++j) red[w][j] = acc[0][j];
        }
        __syncthreads();
        if (t == 0) {
#pragma unroll
            for (int j = 0; j < NR; ++j) {
                float v = 0.0f;
                for (int k = 0; k < TPR / 32; ++k) v += red[w + k][j];
                acc[0][j] = v;
            }
        }
    }
    if (t == 0) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
            if (j >= nr) break;
            float* to = y + (size_t)token(j) * ldy + row;
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (r < rows) to[r] = acc[r][j];
        }
    }
}

// Up to 8 token rows against W at once. Dense: activation and output row r for r < T. Grouped (MoE, tiles of at most 8
// entries): block y takes tile k = (expert, first, end) of the entry list, whose entries name the rows. tpr (8, 16 or
// 32) threads per weight row, 256 / tpr R rows per block.
template <int FM, int TPR, int R = 1>
__device__ __forceinline__ void mvqt_rows(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                          float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles,
                                          const int* __restrict__ n_tiles) {
    int nr = min(T, 8);
    unsigned few = 0x03020100;
    if (tiles) {
        const int4 tl = tiles[blockIdx.y];
        if ((int)blockIdx.y >= *n_tiles) return;
        W += (size_t)tl.x * N * cdc::row_bytes(FM, K);
        ent += tl.y;
        few = tl.w;
        nr = min(8, tl.z - tl.y);
    } else {
        ent = nullptr;
        adiv = 1;
    }
    if (nr == 1) mvqt_tokens<FM, TPR, R, 1>(W, N, K, xq, xd, y, ldy, nr, ent, few, adiv);
    else if (nr == 2) mvqt_tokens<FM, TPR, R, 2>(W, N, K, xq, xd, y, ldy, nr, ent, few, adiv);
    else if (nr <= 4) mvqt_tokens<FM, TPR, R, 4>(W, N, K, xq, xd, y, ldy, nr, ent, few, adiv);
    else mvqt_tokens<FM, TPR, R, 8>(W, N, K, xq, xd, y, ldy, nr, ent, few, adiv);
}

#define BT_MV_QT(FM) \
    BT_KERNEL void __launch_bounds__(256) \
        bt_mv_qt_##FM(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, \
                      float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, int adiv, \
                      const int4* __restrict__ tiles, const int* __restrict__ n_tiles, int tpr) { \
        switch (tpr) { \
            case 8: mvqt_rows<FM, 8>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break; \
            case 16: \
                if (tiles) mvqt_rows<FM, 16, EXPERT_ROWS_16>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); \
                else mvqt_rows<FM, 16>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); \
                break; \
            case 64: mvqt_rows<FM, 64>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break; \
            case 128: mvqt_rows<FM, 128>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); break; \
            default: \
                if (tiles) mvqt_rows<FM, 32, EXPERT_ROWS_32>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); \
                else mvqt_rows<FM, 32>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); \
        } \
    }
BT_MV_QT(2)
BT_MV_QT(3)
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
            if (tpr == 16) mvqt_rows<FS, 16, EXPERT_ROWS_16>(Ws, N, K, xqs, xds, ys, ldys, T, nullptr, 1, nullptr, nullptr); \
            else mvqt_rows<FS, 32, EXPERT_ROWS_32>(Ws, N, K, xqs, xds, ys, ldys, T, nullptr, 1, nullptr, nullptr); \
            return; \
        } \
        if (tpr == 16) mvqt_rows<FM, 16, EXPERT_ROWS_16>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); \
        else mvqt_rows<FM, 32, EXPERT_ROWS_32>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles); \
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

// bt_mv_ft: grid ceil(N / (8 / wpr)), 256 threads; fmt 0 (F32) or 30 (BF16), wpr 1, 2, 4 or 8.
BT_KERNEL void __launch_bounds__(256) bt_mv_ft(const uint8_t* __restrict__ W, int fmt, int N, int K, const float* __restrict__ x, int ldx,
                                               float* __restrict__ y, int ldy, int T, int wpr) {
#define BT_MV_FT(P) \
    if (wpr == P) { \
        if (fmt == 0) mv_ft<0, P>(W, N, K, x, ldx, y, ldy, T, blockIdx.x); \
        else mv_ft<30, P>(W, N, K, x, ldx, y, ldy, T, blockIdx.x); \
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
                                          float* __restrict__ y, int ldy, int blk) {
    constexpr int R = 4;
    const int t = threadIdx.x & 31, first = (blk * 8 + (threadIdx.x >> 5)) * R, G = K / 32;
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
            const cdc::G32 q = cdc::g32t(FM, w + min(r, rows - 1) * bytes, g, TB);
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
#define BT_MV_QR_OF(FM, T) \
    BT_KERNEL void __launch_bounds__(256, 2) \
        bt_mv_qr_##FM##_##T(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, \
                            float* __restrict__ y, int ldy) { \
        mvqr_rows<FM, T>(W, N, K, xq, xd, y, ldy, blockIdx.x); \
    }
#define BT_MV_QR(FM) \
    BT_MV_QR_OF(FM, 2) BT_MV_QR_OF(FM, 3) BT_MV_QR_OF(FM, 4) BT_MV_QR_OF(FM, 5) BT_MV_QR_OF(FM, 6) BT_MV_QR_OF(FM, 7) \
    BT_MV_QR_OF(FM, 8)
BT_MV_QR(2)
BT_MV_QR(3)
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

// Up to eight matrices of several formats, float ones among them, whose rows are all multiplied with the same T token
// rows: x, K values apart, and xq and xd for the quantized matrices. The blocks of matrix 0 come first, then those of 1,
// ...; `end` is where those of a matrix end, 0 for an unused place. A quantized matrix has a block per 32 rows, as
// in bt_mv_qr_F_T, a float one per 8.
struct MvtPart {
    const uint8_t* w;
    float* y;
    int n, fmt, end, ldy;
};
struct MvtParts {
    MvtPart at[8];
};

template <int T>
__device__ __forceinline__ void mvt_mixed(const MvtParts& parts, const float* __restrict__ x, const int8_t* __restrict__ xq,
                                          const float* __restrict__ xd, int K) {
    int i = 0;
    while (i < 7 && (int)blockIdx.x >= parts.at[i].end) ++i;
    const MvtPart p = parts.at[i];
    const int b = blockIdx.x - (i ? parts.at[i - 1].end : 0);
    switch (p.fmt) {
        case 0: return mv_ft<0, 1>(p.w, p.n, K, x, K, p.y, p.ldy, T, b);
        case 30: return mv_ft<30, 1>(p.w, p.n, K, x, K, p.y, p.ldy, T, b);
        case 12: return mvqr_rows<12, T>(p.w, p.n, K, xq, xd, p.y, p.ldy, b);
        case 13: return mvqr_rows<13, T>(p.w, p.n, K, xq, xd, p.y, p.ldy, b);
        case 14: return mvqr_rows<14, T>(p.w, p.n, K, xq, xd, p.y, p.ldy, b);
        case 23: return mvqr_rows<23, T>(p.w, p.n, K, xq, xd, p.y, p.ldy, b);
        case 108: return mvqr_rows<108, T>(p.w, p.n, K, xq, xd, p.y, p.ldy, b);
    }
}
#define BT_MV_MIXED(T) \
    BT_KERNEL void __launch_bounds__(256, 2) \
        bt_mv_mixed_##T(MvtParts parts, const float* __restrict__ x, const int8_t* __restrict__ xq, const float* __restrict__ xd, int K) { \
        mvt_mixed<T>(parts, x, xq, xd, K); \
    }
BT_MV_MIXED(2)
BT_MV_MIXED(3)
BT_MV_MIXED(4)
