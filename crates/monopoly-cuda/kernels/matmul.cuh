#pragma once
// Batched matrix products for prefill: Y[T][N] = X[T][K] W^T for many tokens at once, so each weight is read once
// per tile of tokens instead of once per token.
//
// mp_mm_q_F_BN: W [N][K] in GGUF format F (any codec of codecs.cuh) against q8_1 activations. A block takes some rows
// and BN tokens; per stage of a few groups (32 values each) it decodes its weights into shared memory as int8 plus
// scales, loads the tokens' activations beside them, and each warp multiplies 16 rows by the tokens with int8
// tensor-core MMAs (m16n8k32, or two m16n8k16 for the formats with a scale per 16 values). The integer sum of every group
// is scaled as the decode matvec does it (g32_fin), so per group the results are the same; only the order of the sum
// over groups differs.
//
// The tokens of a block are either consecutive (dense: tile blockIdx.y of T tokens) or, for the MoE, a tile of a
// list grouped by expert (mp_moe_group): entry c of the list names token c / adiv's activations and output row c,
// and the tile's expert selects rows [e N, e N + N) of a stacked expert tensor.
#include "mvq.cuh"

namespace mmq {

// formats whose two halves of a group have their own scale (s0 != s1)
__host__ __device__ constexpr bool two_sc(int f) { return f == 10 || f == 11 || f == 14 || f == 17 || f == 22 || f == 29; }
// formats with an offset (m != 0)
__host__ __device__ constexpr bool has_min(int f) { return f == 7 || f == 10 || f == 12 || f == 13 || f == 19; }
// formats with an offset per half (m0 != m1)
__host__ __device__ constexpr bool two_min(int f) { return f == 10; }

__device__ __forceinline__ void mma_k32(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_k16(int (&c)[4], int a0, int a1, int b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
#endif
}

// A group of 32 int8 in shared memory is stored with its words permuted: position 2t holds word t (values 4t..4t+3)
// and 2t + 1 word t + 4 (values 16 + 4t..), so lane t of an MMA quad loads its two fragment words with one 8-byte load.
__device__ __forceinline__ void st_group(int* dst, const int (&q)[8]) {
    reinterpret_cast<int4*>(dst)[0] = make_int4(q[0], q[4], q[1], q[5]);
    reinterpret_cast<int4*>(dst)[1] = make_int4(q[2], q[6], q[3], q[7]);
}

// The sums of an MMA start at the bits of the float 1.5 2^23: what they end as is that number plus the sum, as long as
// it is below 2^22 (32 products of int8 are), so that a subtraction takes the place of a conversion, of which the GPU
// can do a quarter as many.
constexpr int ZERO = 0x4b400000;
__device__ __forceinline__ float sum_of(int c) { return __int_as_float(c) - 12582912.0f; }

// A thread's share of a stage's weights: two groups, read ahead into registers (fetch) and stored once the stage before
// is done with the shared memory (group). Formats with a `Pair` of their own keep them packed until they are stored, and
// take groups kg and kg + 1 of one row, kg even. The others can take any two.
template <int FM>
struct Pair {
    static constexpr bool PACKED = false;
    cdc::G32 q[2];
    __device__ __forceinline__ void fetch(const uint8_t* const (&rows)[2], int kg, int kg1, const cdc::Tabs& tabs) {
        q[0] = cdc::g32t(FM, rows[0], kg, tabs);
        q[1] = cdc::g32t(FM, rows[1], kg1, tabs);
    }
    __device__ __forceinline__ cdc::G32 group(int, int i) const { return q[i]; }
};

// The two share their bytes in Q4_K, and those are all it keeps. Rows are a multiple of 16 bytes.
template <>
struct Pair<12> {
    static constexpr bool PACKED = true;
    int4 head, lo, hi;
    __device__ __forceinline__ void fetch(const uint8_t* const (&rows)[2], int kg, int, const cdc::Tabs&) {
        const int4* b = reinterpret_cast<const int4*>(rows[0]) + (kg >> 3) * 9;
        head = b[0], lo = b[1 + (kg & 7)], hi = b[2 + (kg & 7)];
    }
    __device__ __forceinline__ cdc::G32 group(int kg, int i) const {
        int sc, mn;
        cdc::scale_min_k4(head.y, head.z, head.w, (kg & 7) + i, sc, mn);
        const int sh = 4 * i, m = 0x0F0F0F0F;
        cdc::G32 r = {{(lo.x >> sh) & m, (lo.y >> sh) & m, (lo.z >> sh) & m, (lo.w >> sh) & m,
                       (hi.x >> sh) & m, (hi.y >> sh) & m, (hi.z >> sh) & m, (hi.w >> sh) & m}};
        r.s0 = r.s1 = cdc::h2f(head.x & 0xffff) * sc;
        r.m0 = r.m1 = cdc::h2f((uint32_t)head.x >> 16) * mn;
        return r;
    }
};

// The same with a fifth bit of each value: 32 bytes with those of all eight groups come before the others.
template <>
struct Pair<13> {
    static constexpr bool PACKED = true;
    int4 head, lo, hi, lo5, hi5;
    __device__ __forceinline__ void fetch(const uint8_t* const (&rows)[2], int kg, int, const cdc::Tabs&) {
        const int4* b = reinterpret_cast<const int4*>(rows[0]) + (kg >> 3) * 11;
        head = b[0], lo5 = b[1], hi5 = b[2], lo = b[3 + (kg & 7)], hi = b[4 + (kg & 7)];
    }
    __device__ __forceinline__ cdc::G32 group(int kg, int i) const {
        const int j = (kg & 7) + i, sh = 4 * i;
        const auto word = [&](int low, int high) { return ((low >> sh) & 0x0F0F0F0F) | (((high >> j) & 0x01010101) << 4); };
        int sc, mn;
        cdc::scale_min_k4(head.y, head.z, head.w, j, sc, mn);
        cdc::G32 r = {{word(lo.x, lo5.x), word(lo.y, lo5.y), word(lo.z, lo5.z), word(lo.w, lo5.w),
                       word(hi.x, hi5.x), word(hi.y, hi5.y), word(hi.z, hi5.z), word(hi.w, hi5.w)}};
        r.s0 = r.s1 = cdc::h2f(head.x & 0xffff) * sc;
        r.m0 = r.m1 = cdc::h2f((uint32_t)head.x >> 16) * mn;
        return r;
    }
};

// The values of the two are next to each other in IQ4_XS, packed in half the room. Blocks are a multiple of 8 bytes.
template <>
struct Pair<23> {
    static constexpr bool PACKED = true;
    int2 head, v[4];
    __device__ __forceinline__ void fetch(const uint8_t* const (&rows)[2], int kg, int, const cdc::Tabs&) {
        const int2* b = reinterpret_cast<const int2*>(rows[0]) + (kg >> 3) * 17;
        head = b[0];
#pragma unroll
        for (int w = 0; w < 4; ++w) v[w] = b[1 + 2 * (kg & 7) + w];
    }
    __device__ __forceinline__ cdc::G32 group(int kg, int i) const {
        const int j = (kg & 7) + i;
        const uint32_t words[4] = {(uint32_t)v[2 * i].x, (uint32_t)v[2 * i].y, (uint32_t)v[2 * i + 1].x, (uint32_t)v[2 * i + 1].y};
        cdc::G32 r;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int2 q = cdc::lut16_iq4nl(words[w]);
            r.q[w] = q.x, r.q[w + 4] = q.y;
        }
        const uint32_t high = (uint32_t)head.x >> 16;
        const int scale = ((head.y >> (4 * j)) & 15) | (((high >> (2 * j)) & 3) << 4);
        r.s0 = r.s1 = cdc::h2f(head.x & 0xffff) * (float)(scale - 32);
        r.m0 = r.m1 = 0.0f;
        return r;
    }
};

// A stage in shared memory: GK groups of BM rows of weights and of BN tokens' activations.
template <int FM, int BM, int BN, int GK>
struct Stage {
    static constexpr bool TWO = two_sc(FM), MIN = has_min(FM), MIN2 = two_min(FM);
    int w[GK][BM][8];
    int x[GK][BN][8];
    float xd[GK][BN];
    float xs[GK][MIN ? BN : 2];    // xd times the sum of the group's int8 values, or of its first half's
    float xs1[GK][MIN2 ? BN : 2];  // the same for the second half
    float s0[GK][BM], s1[GK][TWO ? BM : 1], m[GK][MIN ? BM : 1], m1[GK][MIN2 ? BM : 1];

    __device__ __forceinline__ void put_weights(int gk, int r, const cdc::G32& g) {
        st_group(w[gk][r], g.q);
        s0[gk][r] = g.s0;
        if (TWO) s1[gk][r] = g.s1;
        if (MIN) m[gk][r] = g.m0;
        if (MIN2) m1[gk][r] = g.m1;
    }
    __device__ __forceinline__ void put_tokens(int gk, int c, int4 u, int4 v, float d) {
        const int x8[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
        st_group(x[gk][c], x8);
        xd[gk][c] = d;
        if (MIN) {
            int s = 0, s1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) s = __dp4a(0x01010101, x8[i], s), s1 = __dp4a(0x01010101, x8[i + 4], s1);
            xs[gk][c] = d * (float)(MIN2 ? s : s + s1);
            if (MIN2) xs1[gk][c] = d * (float)s1;
        }
    }
};

// What a thread of a warp needs of 16 rows from r on, and of 8 tokens from c on, for a product of one group.
template <class S>
struct RowPart {
    int2 lo, hi;
    float s0a, s0b, s1a, s1b, ma, mb, m1a, m1b;
    const int *wa, *wb;
    __device__ __forceinline__ void load(const S& s, int gk, int r) {
        const int a = r + ((threadIdx.x & 31) >> 2), t = threadIdx.x & 3;
        wa = s.w[gk][a], wb = s.w[gk][a + 8];
        lo = *reinterpret_cast<const int2*>(wa + 2 * t), hi = *reinterpret_cast<const int2*>(wb + 2 * t);
        s0a = s.s0[gk][a], s0b = s.s0[gk][a + 8];
        s1a = S::TWO ? s.s1[gk][a] : s0a, s1b = S::TWO ? s.s1[gk][a + 8] : s0b;
        ma = S::MIN ? s.m[gk][a] : 0.0f, mb = S::MIN ? s.m[gk][a + 8] : 0.0f;
        m1a = S::MIN2 ? s.m1[gk][a] : 0.0f, m1b = S::MIN2 ? s.m1[gk][a + 8] : 0.0f;
    }
};

template <class S>
struct TokenPart {
    int2 b;
    float2 d, m, m1;
    const int *x0, *x1;
    __device__ __forceinline__ void load(const S& s, int gk, int c) {
        const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
        b = *reinterpret_cast<const int2*>(&s.x[gk][c + g][2 * t]);
        d = *reinterpret_cast<const float2*>(&s.xd[gk][c + 2 * t]);
        m = S::MIN ? *reinterpret_cast<const float2*>(&s.xs[gk][c + 2 * t]) : make_float2(0.0f, 0.0f);
        m1 = S::MIN2 ? *reinterpret_cast<const float2*>(&s.xs1[gk][c + 2 * t]) : make_float2(0.0f, 0.0f);
        x0 = s.x[gk][c + 2 * t], x1 = s.x[gk][c + 2 * t + 1];
    }
};

// Add the product to the sums of (row g, tokens 2t, 2t + 1), (row g + 8, same tokens). With w = s q - m that is
// xd (s sum(q x)) - m xd sum(x).
template <class S>
__device__ __forceinline__ void add_product(float (&a)[4], const RowPart<S>& w, const TokenPart<S>& x) {
#if __CUDA_ARCH__ >= 800
    if (S::TWO) {
        int lo[4] = {ZERO, ZERO, ZERO, ZERO}, hi[4] = {ZERO, ZERO, ZERO, ZERO};
        mma_k16(lo, w.lo.x, w.hi.x, x.b.x);
        mma_k16(hi, w.lo.y, w.hi.y, x.b.y);
        a[0] = fmaf(x.d.x, fmaf(w.s1a, sum_of(hi[0]), w.s0a * sum_of(lo[0])), a[0]);
        a[1] = fmaf(x.d.y, fmaf(w.s1a, sum_of(hi[1]), w.s0a * sum_of(lo[1])), a[1]);
        a[2] = fmaf(x.d.x, fmaf(w.s1b, sum_of(hi[2]), w.s0b * sum_of(lo[2])), a[2]);
        a[3] = fmaf(x.d.y, fmaf(w.s1b, sum_of(hi[3]), w.s0b * sum_of(lo[3])), a[3]);
    } else {
        int c[4] = {ZERO, ZERO, ZERO, ZERO};
        mma_k32(c, w.lo.x, w.hi.x, w.lo.y, w.hi.y, x.b.x, x.b.y);
        a[0] = fmaf(sum_of(c[0]), w.s0a * x.d.x, a[0]);
        a[1] = fmaf(sum_of(c[1]), w.s0a * x.d.y, a[1]);
        a[2] = fmaf(sum_of(c[2]), w.s0b * x.d.x, a[2]);
        a[3] = fmaf(sum_of(c[3]), w.s0b * x.d.y, a[3]);
    }
    if (S::MIN) {
        a[0] = fmaf(-w.ma, x.m.x, a[0]);
        a[1] = fmaf(-w.ma, x.m.y, a[1]);
        a[2] = fmaf(-w.mb, x.m.x, a[2]);
        a[3] = fmaf(-w.mb, x.m.y, a[3]);
    }
    if (S::MIN2) {
        a[0] = fmaf(-w.m1a, x.m1.x, a[0]);
        a[1] = fmaf(-w.m1a, x.m1.y, a[1]);
        a[2] = fmaf(-w.m1b, x.m1.x, a[2]);
        a[3] = fmaf(-w.m1b, x.m1.y, a[3]);
    }
#else
    // no int8 MMA (before sm_80): the same four sums with dp4a straight from shared memory
    int l[4] = {0, 0, 0, 0}, h[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        l[0] = __dp4a(w.wa[2 * i], x.x0[2 * i], l[0]), h[0] = __dp4a(w.wa[2 * i + 1], x.x0[2 * i + 1], h[0]);
        l[1] = __dp4a(w.wa[2 * i], x.x1[2 * i], l[1]), h[1] = __dp4a(w.wa[2 * i + 1], x.x1[2 * i + 1], h[1]);
        l[2] = __dp4a(w.wb[2 * i], x.x0[2 * i], l[2]), h[2] = __dp4a(w.wb[2 * i + 1], x.x0[2 * i + 1], h[2]);
        l[3] = __dp4a(w.wb[2 * i], x.x1[2 * i], l[3]), h[3] = __dp4a(w.wb[2 * i + 1], x.x1[2 * i + 1], h[3]);
    }
    a[0] += x.d.x * (w.s0a * (float)l[0] + w.s1a * (float)h[0]) - w.ma * x.m.x - w.m1a * x.m1.x;
    a[1] += x.d.y * (w.s0a * (float)l[1] + w.s1a * (float)h[1]) - w.ma * x.m.y - w.m1a * x.m1.y;
    a[2] += x.d.x * (w.s0b * (float)l[2] + w.s1b * (float)h[2]) - w.mb * x.m.x - w.m1b * x.m1.x;
    a[3] += x.d.y * (w.s0b * (float)l[3] + w.s1b * (float)h[3]) - w.mb * x.m.y - w.m1b * x.m1.y;
#endif
}

// The tokens of this block, and with tiles its expert: per column the row of its activations and of its output.
template <int BN>
struct Columns {
    int from[BN], to[BN];
    // Returns how many there are, 0 past the last tile. The caller waits for the block before it reads them.
    __device__ __forceinline__ int fill(int T, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles,
                                        const int* __restrict__ n_tiles, int& expert) {
        const int tid = threadIdx.x;
        expert = 0;
        if (!tiles) {
            const int c0 = blockIdx.y * BN, n = min(BN, T - c0);
            if (tid < BN) from[tid] = to[tid] = c0 + min(tid, n - 1);
            return n;
        }
        if ((int)blockIdx.y >= *n_tiles) return 0;
        const int4 tl = tiles[blockIdx.y];
        expert = tl.x;
        if (tid < BN) {
            const int c = tl.y + min(tid, tl.z - tl.y - 1);
            from[tid] = ent[c] / adiv;
            to[tid] = ent[c];
        }
        return tl.z - tl.y;
    }
};

// BM rows of weights with BN tokens. With few tokens, reading the weights is most of the work: fewer rows, in longer
// stages, let a thread's neighbours read what is next to its own. The next stage is read while this one is computed.
template <int FM, int BN, int BM>
__device__ __forceinline__ void mm_q(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                     float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles,
                                     const int* __restrict__ n_tiles, int kslice, size_t pstride) {
    constexpr int GK = 512 / BM, XP = (BN * GK + 255) / 256;
    // a warp has WR times 16 rows, WN times 8 tokens and one of PARTS parts of the groups
    constexpr int WR = BN == 128 ? 2 : 1, WN = BN / 8 / WR, PARTS = 128 / BM, PART = GK / PARTS;
    using S = Stage<FM, BM, BN, GK>;
    __shared__ __align__(16) S st;
    __shared__ Columns<BN> cols;

    const int tid = threadIdx.x, warp = tid >> 5, g = (tid & 31) >> 2, t = tid & 3;
    const int row0 = blockIdx.x * BM;
    int expert;
    const int ncol = cols.fill(T, ent, adiv, tiles, n_tiles, expert);
    if (ncol <= 0 || row0 >= N) return;
    __syncthreads();
    const size_t rb = cdc::row_bytes(FM, K);
    const cdc::Tabs TB = cdc::global_tabs(FM);
    const int kgb = blockIdx.z * (kslice / 32), kge = min(K, (int)(blockIdx.z + 1) * kslice) / 32;
    y += blockIdx.z * pstride;

    // GK threads take a token's activations, and the same or half as many a row's weights. K is a multiple of 2 groups, so
    // the last stage and the last part of it can be short.
    constexpr bool ONE_ROW = Pair<FM>::PACKED || BM < 128;
    const int r = ONE_ROW ? 2 * tid / GK : tid / GK, own = ONE_ROW ? 2 * tid % GK : tid % GK, gx = tid % GK, part = warp * PARTS / 8;
    const int wr0 = warp % (8 / PARTS) / WR * 16 * WR, wc0 = warp % WR * 8 * WN;
    const int r1 = ONE_ROW ? r : r + BM / 2, own1 = ONE_ROW ? own + 1 : own;
    const uint8_t* const w[2] = {W + ((size_t)expert * N + min(row0 + r, N - 1)) * rb, W + ((size_t)expert * N + min(row0 + r1, N - 1)) * rb};
    size_t xa[XP];
#pragma unroll
    for (int p = 0; p < XP; ++p) xa[p] = (size_t)cols.from[min((tid + 256 * p) / GK, BN - 1)] * K + 32 * gx;
    Pair<FM> q;
    int4 xu[XP], xv[XP];
    float xdv[XP];
    auto load = [&](int kg) {
        if (kg + own < kge) q.fetch(w, kg + own, kg + own1, TB);
        if (kg + gx >= kge) return;
#pragma unroll
        for (int p = 0; p < XP; ++p) {
            xu[p] = *reinterpret_cast<const int4*>(xq + xa[p] + 32 * kg);
            xv[p] = *reinterpret_cast<const int4*>(xq + xa[p] + 32 * kg + 16);
            xdv[p] = xd[(xa[p] >> 5) + kg];
        }
    };
    float acc[WR][WN][4];
#pragma unroll
    for (int i = 0; i < WR; ++i)
#pragma unroll
        for (int j = 0; j < WN; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    load(kgb);
    for (int kg0 = kgb; kg0 < kge; kg0 += GK) {
        if (kg0 + own < kge) {
            st.put_weights(own, r, q.group(kg0 + own, 0));
            st.put_weights(own1, r1, q.group(kg0 + own, 1));
        }
#pragma unroll
        for (int p = 0; p < XP; ++p) {
            const int c = (tid + 256 * p) / GK;
            if (c < BN && kg0 + gx < kge) st.put_tokens(gx, c, xu[p], xv[p], xdv[p]);
        }
        load(kg0 + GK);
        __syncthreads();
        if (kg0 + PART * part < kge) {
#pragma unroll
            for (int i = 0; i < PART; ++i) {
                const int gk = PART * part + i;
                if (kg0 + gk >= kge) break;
                RowPart<S> a[WR];
#pragma unroll
                for (int k = 0; k < WR; ++k) a[k].load(st, gk, wr0 + 16 * k);
#pragma unroll
                for (int j = 0; j < WN; ++j) {
                    TokenPart<S> x;
                    x.load(st, gk, wc0 + 8 * j);
#pragma unroll
                    for (int k = 0; k < WR; ++k) add_product(acc[k][j], a[k], x);
                }
            }
        }
        __syncthreads();
    }
    // the parts' sums, [PARTS][BN][BM], in the place of the weights and the activations
    static_assert(PARTS == 1 || sizeof(S) >= PARTS * BN * BM * sizeof(float), "no room for the sums");
    float* sums = reinterpret_cast<float*>(&st);
#pragma unroll
    for (int k = 0; k < WR; ++k)
#pragma unroll
        for (int j = 0; j < WN; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c = wc0 + 8 * j + 2 * t + (e & 1), n = wr0 + 16 * k + g + 8 * (e >> 1);
                if (PARTS > 1) sums[(part * BN + c) * BM + n] = acc[k][j][e];
                else if (c < ncol && row0 + n < N) y[(size_t)cols.to[c] * ldy + row0 + n] = acc[k][j][e];
            }
    if (PARTS == 1) return;
    __syncthreads();
    for (int i = tid; i < BN * BM; i += 256) {
        const int c = i / BM, n = row0 + i % BM;
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < PARTS; ++p) sum += sums[i + p * BN * BM];
        if (c < ncol && n < N) y[(size_t)cols.to[c] * ldy + n] = sum;
    }
}

}  // namespace mmq

// mp_mm_q_F_BN: grid (row tiles, token tiles, K slices), 256 threads; row tiles of 64 rows for up to 32 tokens, and of
// 128 for more. K is a multiple of 64 and kslice of 128. With more than one K slice, slice z writes its partial sums to
// y + z pstride (summed by mp_sum_parts). Dense (tiles null): tile y takes tokens y BN .. of T, activation row = output
// row = token. MoE (tiles set): tile y < *n_tiles is (expert, begin, end) into the grouped list ent; column c reads
// activation row ent[c] / adiv and writes output row ent[c]. Output row r is y + r ldy.
#define MP_MM_Q_TILE(FM, BN) \
    MP_KERNEL void __launch_bounds__(256) \
        mp_mm_q_##FM##_##BN(const uint8_t* __restrict__ W, int N, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, \
                            float* __restrict__ y, int ldy, int T, const int* __restrict__ ent, int adiv, \
                            const int4* __restrict__ tiles, const int* __restrict__ n_tiles, int kslice, long long pstride) { \
        mmq::mm_q<FM, BN, (BN <= 32 ? 64 : 128)>(W, N, K, xq, xd, y, ldy, T, ent, adiv, tiles, n_tiles, kslice, (size_t)pstride); \
    }
#define MP_MM_Q(FM) MP_MM_Q_TILE(FM, 8) MP_MM_Q_TILE(FM, 16) MP_MM_Q_TILE(FM, 32) MP_MM_Q_TILE(FM, 64) MP_MM_Q_TILE(FM, 128)
