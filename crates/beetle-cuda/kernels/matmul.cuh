#pragma once
// Batched matrix products for prefill: Y[T][N] = X[T][K] W^T for many tokens at once, so each weight is read once
// per tile of tokens instead of once per token.
//
// bt_mm_q_F_BN: W [N][K] in GGUF format F (any codec of codecs.cuh) against q8_1 activations. A block takes some rows
// and BN tokens; per stage of a few groups (32 values each) it decodes its weights into shared memory as int8 plus
// scales, loads the tokens' activations beside them, and each warp multiplies 16 rows by the tokens with int8
// tensor-core MMAs (m16n8k32, or two m16n8k16 for the formats with a scale per 16 values). The integer sum of every group
// is scaled as the decode matvec does it (g32_fin), so per group the results are the same; only the order of the sum
// over groups differs.
//
// The tokens of a block are either consecutive (dense: tile blockIdx.y of T tokens) or, for the MoE, a tile of a
// list grouped by expert (bt_moe_group): entry c of the list names token c / adiv's activations and output row c,
// and the tile's expert selects rows [e N, e N + N) of a stacked expert tensor.
#include <cuda_fp16.h>

#include "mvq.cuh"

namespace mmq {

// formats whose two halves of a group have their own scale (s0 != s1)
__host__ __device__ constexpr bool two_sc(int f) { return f == 10 || f == 11 || f == 14 || f == 17 || f == 22 || f == 29; }
// formats with an offset (m != 0)
__host__ __device__ constexpr bool has_min(int f) { return f == 3 || f == 7 || f == 10 || f == 12 || f == 13 || f == 19; }
// formats with an offset per half (m0 != m1)
__host__ __device__ constexpr bool two_min(int f) { return f == 10; }

// c = A B
__device__ __forceinline__ void mma_k32(int (&c)[4], const int (&a)[4], int b0, int b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
#endif
}

__device__ __forceinline__ void mma_k16(int (&c)[4], int a0, int a1, int b0) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
#endif
}

// c += A B, of halves
__device__ __forceinline__ void mma_f16(float (&c)[4], const int (&a)[4], int b0, int b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// The part of 16 rows of 32 int8 or 16 halves each that a thread needs for a product: words t of rows g and g + 8, and then
// words t + 4 of them, in the registers next to each other in which the MMA wants them. `half`: half lane / 16 of row lane % 16.
__device__ __forceinline__ void ld_rows(int (&a)[4], const void* half) {
    const uint32_t p = (uint32_t)__cvta_generic_to_shared(half);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(p));
}

constexpr bool TENSOR_CORES = __CUDA_ARCH__ >= 800;

// A thread's share of a stage's weights: two groups, read ahead into registers (fetch) and stored once the stage before
// is done with the shared memory (group). Formats with a `Pair` of their own keep them packed until they are stored, and
// take groups kg and kg + 1 of one row, kg even. The others can take any two.
template <int FM>
struct Pair {
    static constexpr bool PACKED = false;
    cdc::G32 q[2];
    template <bool SECOND>
    __device__ __forceinline__ void fetch(const uint8_t* const (&rows)[2], int kg, int kg1, const cdc::Tabs& tabs) {
        q[0] = cdc::g32t(FM, rows[0], kg, tabs);
        if (SECOND) q[1] = cdc::g32t(FM, rows[1], kg1, tabs);
    }
    __device__ __forceinline__ cdc::G32 group(int, int i) const { return q[i]; }
};

// The two share their bytes in Q4_K, and those are all it keeps. Rows are a multiple of 16 bytes.
template <>
struct Pair<12> {
    static constexpr bool PACKED = true;
    int4 head, lo, hi;
    template <bool SECOND>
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
    template <bool SECOND>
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
    template <bool SECOND>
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

// A stage in shared memory: GK groups of BM rows of weights and of BN tokens' activations. The scales and offsets that a
// thread needs for a product are next to each other, for one load of 8 or 16 bytes: loads are what the threads wait for.
//
// Shared memory has 32 banks of 4 bytes, and takes the accesses of 8 neighbouring threads of 16 bytes, or 16 of 8 bytes, at
// once if each goes to a bank of its own. Neighbours store different groups, whose places are a multiple of 128 bytes apart:
// the same banks. So groups permute the pieces of every 128 bytes, each in its own way (the xors in `*_at`).
//
// Wide tiles have the offsets APART: sum_k m xd sum(x) over the groups k is a small product of matrices itself, and with
// both factors as halves, which have more digits than the activations had, the tensor cores do 16 groups of it at once.
template <int FM, int BM, int BN, int GK>
struct Stage {
    static constexpr bool APART = TENSOR_CORES && BN == 128 && has_min(FM) && !two_min(FM);
    static constexpr bool TWO = two_sc(FM), MIN = has_min(FM) && !APART, MIN2 = two_min(FM);
    // of row g, and then of g + 8: the scale or those of both halves, and the offset or those
    static constexpr int M = TWO ? 2 : 1, R = MIN2 ? 4 : TWO || MIN ? 2 : 1, W = 2 * R;
    // of token 2 t, and then of 2 t + 1: the scale, and that times the sum of the group's int8 values, or its first half's
    static constexpr int X = MIN ? 4 : 2, PAIRS = BN * X / 2 < 32 ? 32 / X : BN / 2;
    static_assert(!(TWO && MIN) || MIN2, "no room for the offset");
    int w[GK][BM][8];
    int x[GK][BN][8];
    alignas(16) float ws[GK][BM / 2][W];
    alignas(16) float xs[GK][PAIRS][X];
    float2 xs1[GK][MIN2 ? BN / 2 : 1];  // and of the second halves
    // APART: -m of each row, and xd times the sum, of the groups of the last 16 / GK stages; words in the order of w and x
    alignas(16) __half ms[APART ? BM : 1][16];
    alignas(16) __half xm[APART ? BN : 1][16];
    static constexpr float UNIT = 32.0f;  // the mean instead of the sum, which could be too large for a half

    // 16 bytes of a row of weights
    __device__ __forceinline__ const int* w_at(int gk, int r, int half) const {
        const int at = 32 * r + 16 * ((half ^ (r >> 2)) & 1);
        return w[gk][0] + ((at ^ ((gk & 2) << 3) ^ (((gk >> 2) ^ gk) & 1) << 6) >> 2);
    }
    // The scales and offsets of row r % 8 of 16 (second 0) or of the one 8 further, as the first or the last half of what a
    // thread loads: which one depends on the group too.
    __device__ __forceinline__ const float* ws_at(int gk, int r, int second) const {
        const int at = ((r >> 4) * 8 + (r & 7)) * W + ((second ^ (gk >> 1)) & 1) * R;
        return ws[gk][0] + (at ^ (((gk >> 2) ^ gk) & 1) << 4);
    }
    // 16 bytes of a token: a group is stored with its words permuted. Position 2t holds word t (values 4t..4t+3) and 2t + 1
    // word t + 4 (values 16 + 4t..), so lane t of an MMA quad loads its two fragment words with one 8-byte load.
    __device__ __forceinline__ const int* x_at(int gk, int c, int half) const {
        return x[gk][0] + ((8 * c + 4 * half) ^ (GK == 8 ? gk << 2 : (gk & 2) << 3 | (gk & 1) << 2));
    }
    __device__ __forceinline__ static int across_pairs(int gk) { return GK == 8 ? gk << 2 : gk << 3; }
    __device__ __forceinline__ const float* xs_at(int gk, int pair) const { return xs[gk][0] + ((pair * X) ^ across_pairs(gk)); }
    __device__ __forceinline__ const __half* ms_at(int r, int half) const { return ms[r] + 8 * ((half ^ (r >> 2)) & 1); }

    __device__ __forceinline__ void put_offset(int k, int r, float m) {
        const_cast<__half*>(ms_at(r, k >> 3))[k & 7] = __float2half_rn(-UNIT * m);
    }
    __device__ __forceinline__ void put_sum(int k, int c, float sum) {
        const int word = k >> 1;
        xm[c][2 * (word < 4 ? 2 * word : 2 * word - 7) + (k & 1)] = __float2half_rn(sum * (1.0f / UNIT));
    }

    template <class V>
    __device__ __forceinline__ static void put(const void* to, V v) { *static_cast<V*>(const_cast<void*>(to)) = v; }
    __device__ __forceinline__ void put_weights(int gk, int r, const cdc::G32& g) {
        put(w_at(gk, r, 0), make_int4(g.q[0], g.q[1], g.q[2], g.q[3]));
        put(w_at(gk, r, 1), make_int4(g.q[4], g.q[5], g.q[6], g.q[7]));
        const float* s = ws_at(gk, r, r >> 3);
        if (R == 4) put(s, make_float4(g.s0, g.s1, g.m0, g.m1));
        else if (R == 2) put(s, make_float2(g.s0, TWO ? g.s1 : g.m0));
        else put(s, g.s0);
    }
    __device__ __forceinline__ void put_tokens(int gk, int c, int4 u, int4 v, float d, int k) {
        put(x_at(gk, c, 0), make_int4(u.x, v.x, u.y, v.y));
        put(x_at(gk, c, 1), make_int4(u.z, v.z, u.w, v.w));
        const float* s = xs_at(gk, c >> 1) + (c & 1) * (X / 2);
        if (!MIN) put(s, d);
        if (MIN || APART) {
            const int x8[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) s0 = __dp4a(0x01010101, x8[i], s0), s1 = __dp4a(0x01010101, x8[i + 4], s1);
            if (APART) return put_sum(k, c, d * (float)(s0 + s1));
            put(s, make_float2(d, d * (float)(MIN2 ? s0 : s0 + s1)));
            if (MIN2) reinterpret_cast<float*>(&xs1[gk][c >> 1])[c & 1] = d * (float)s1;
        }
    }
};

// 2, 4 or 8 floats next to each other
template <int N>
__device__ __forceinline__ void ld_floats(float (&to)[8], const float* from) {
    if (N == 2) {
        const float2 v = *reinterpret_cast<const float2*>(from);
        to[0] = v.x, to[1] = v.y;
    } else {
#pragma unroll
        for (int i = 0; i < N; i += 4) {
            const float4 v = reinterpret_cast<const float4*>(from)[i / 4];
            to[i] = v.x, to[i + 1] = v.y, to[i + 2] = v.z, to[i + 3] = v.w;
        }
    }
}

// What a thread of a warp needs of 16 rows from r on, and of 8 tokens from c on, for a product of one group.
template <class S>
struct RowPart {
    int q[4];
    float s0a, s0b, s1a, s1b, ma, mb, m1a, m1b;
    const int *wa[2], *wb[2];
    __device__ __forceinline__ void load(const S& s, int gk, int r) {
        const int lane = threadIdx.x & 31, g = lane >> 2;
        if (TENSOR_CORES) ld_rows(q, s.w_at(gk, r + (lane & 15), lane >> 4));
        else for (int h = 0; h < 2; ++h) wa[h] = s.w_at(gk, r + g, h), wb[h] = s.w_at(gk, r + g + 8, h);
        // rows g and g + 8, or the other way round
        float v[8];
        const int swapped = (gk >> 1) & 1;
        ld_floats<S::W>(v, s.ws_at(gk, r + g, swapped));
        const float *a = v + (swapped ? S::R : 0), *b = v + (swapped ? 0 : S::R);
        s0a = a[0], s0b = b[0];
        s1a = S::TWO ? a[1] : s0a, s1b = S::TWO ? b[1] : s0b;
        ma = S::MIN ? a[S::M] : 0.0f, mb = S::MIN ? b[S::M] : 0.0f;
        m1a = S::MIN2 ? a[S::M + 1] : 0.0f, m1b = S::MIN2 ? b[S::M + 1] : 0.0f;
    }
};

template <class S>
struct TokenPart {
    int2 b;
    float2 d, m, m1;
    const int *x0[2], *x1[2];
    // Tokens from c + 8 j on, c a multiple of 32 or 0. Where the first 8 are, and how much further the others, are found
    // separately: with j known to the compiler, only the first takes registers.
    __device__ __forceinline__ void load(const S& s, int gk, int c, int j) {
        const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3, low = 4 * S::X - 1, mask = S::across_pairs(gk);
        b = reinterpret_cast<const int2*>(s.x_at(gk, g, t >> 1) + 8 * c)[(t & 1) + 32 * j];
        float v[8];
        ld_floats<S::X>(v, s.xs[gk][c / 2] + ((t * S::X) ^ (mask & low)) + ((j * 4 * S::X) ^ (mask & ~low)));
        c += 8 * j;
        d = make_float2(v[0], v[S::X / 2]);
        m = S::MIN ? make_float2(v[1], v[3]) : make_float2(0.0f, 0.0f);
        m1 = S::MIN2 ? s.xs1[gk][c / 2 + t] : make_float2(0.0f, 0.0f);
        if (!TENSOR_CORES)
            for (int h = 0; h < 2; ++h) x0[h] = s.x_at(gk, c + 2 * t, h), x1[h] = s.x_at(gk, c + 2 * t + 1, h);
    }
};

// Add the product to the sums of (row g, tokens 2t, 2t + 1), (row g + 8, same tokens). With w = s q - m that is
// xd (s sum(q x)) - m xd sum(x).
template <class S>
__device__ __forceinline__ void add_product(float (&a)[4], const RowPart<S>& w, const TokenPart<S>& x) {
#if __CUDA_ARCH__ >= 800
    if (S::TWO) {
        int lo[4], hi[4];
        mma_k16(lo, w.q[0], w.q[1], x.b.x);
        mma_k16(hi, w.q[2], w.q[3], x.b.y);
        a[0] = fmaf(x.d.x, fmaf(w.s1a, (float)hi[0], w.s0a * (float)lo[0]), a[0]);
        a[1] = fmaf(x.d.y, fmaf(w.s1a, (float)hi[1], w.s0a * (float)lo[1]), a[1]);
        a[2] = fmaf(x.d.x, fmaf(w.s1b, (float)hi[2], w.s0b * (float)lo[2]), a[2]);
        a[3] = fmaf(x.d.y, fmaf(w.s1b, (float)hi[3], w.s0b * (float)lo[3]), a[3]);
    } else {
        int c[4];
        mma_k32(c, w.q, x.b.x, x.b.y);
        a[0] = fmaf((float)c[0], w.s0a * x.d.x, a[0]);
        a[1] = fmaf((float)c[1], w.s0a * x.d.y, a[1]);
        a[2] = fmaf((float)c[2], w.s0b * x.d.x, a[2]);
        a[3] = fmaf((float)c[3], w.s0b * x.d.y, a[3]);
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
        l[0] = __dp4a(w.wa[0][i], x.x0[i >> 1][2 * i & 3], l[0]), h[0] = __dp4a(w.wa[1][i], x.x0[i >> 1][(2 * i & 3) + 1], h[0]);
        l[1] = __dp4a(w.wa[0][i], x.x1[i >> 1][2 * i & 3], l[1]), h[1] = __dp4a(w.wa[1][i], x.x1[i >> 1][(2 * i & 3) + 1], h[1]);
        l[2] = __dp4a(w.wb[0][i], x.x0[i >> 1][2 * i & 3], l[2]), h[2] = __dp4a(w.wb[1][i], x.x0[i >> 1][(2 * i & 3) + 1], h[2]);
        l[3] = __dp4a(w.wb[0][i], x.x1[i >> 1][2 * i & 3], l[3]), h[3] = __dp4a(w.wb[1][i], x.x1[i >> 1][(2 * i & 3) + 1], h[3]);
    }
    a[0] += x.d.x * (w.s0a * (float)l[0] + w.s1a * (float)h[0]) - w.ma * x.m.x - w.m1a * x.m1.x;
    a[1] += x.d.y * (w.s0a * (float)l[1] + w.s1a * (float)h[1]) - w.ma * x.m.y - w.m1a * x.m1.y;
    a[2] += x.d.x * (w.s0b * (float)l[2] + w.s1b * (float)h[2]) - w.mb * x.m.x - w.m1b * x.m1.x;
    a[3] += x.d.y * (w.s0b * (float)l[3] + w.s1b * (float)h[3]) - w.mb * x.m.y - w.m1b * x.m1.y;
#endif
}

// Matrices of one format and width whose products with the same activations are one launch: the tiles of the first come
// before those of the second, and so on. `end`: how many tiles there are up to the last of a matrix.
struct Part {
    const uint8_t* w;
    float* y;
    int n, ldy, end, unused;
};
struct Parts {
    Part a, b, c, d;
    // Which matrix a tile belongs to. The tile is then counted from the first of that one.
    __device__ __forceinline__ int find(int& tile) const {
        const int m = tile < a.end ? 0 : tile < b.end ? 1 : tile < c.end ? 2 : 3;
        tile -= m == 0 ? 0 : m == 1 ? a.end : m == 2 ? b.end : c.end;
        return m;
    }
    // Something of matrix m. With an index in its place the compiler copies all of them to local memory.
    template <class V>
    __device__ __forceinline__ V of(int m, V Part::*v) const { return m == 0 ? a.*v : m == 1 ? b.*v : m == 2 ? c.*v : d.*v; }
};

// The tokens of this block, and with tiles its expert: per column the row of its activations and of its output.
template <int BN>
struct Columns {
    int from[BN], to[BN];
    // Returns how many there are, 0 past the last tile. The caller waits for the block before it reads them.
    __device__ __forceinline__ int fill(int T, int tile, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles,
                                        const int* __restrict__ n_tiles, int& expert) {
        const int tid = threadIdx.x;
        expert = 0;
        if (!tiles) {
            const int c0 = tile * BN, n = min(BN, T - c0);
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

// Threads of a block with tiles of so many tokens. One block with tiles of 128 is all that fits on a multiprocessor: with
// 16 warps more of them have something to do while others wait for the tensor cores or the shared memory.
__host__ __device__ constexpr int threads(int BN) { return BN == 128 ? 512 : 256; }

// BM rows of weights with BN tokens. With few tokens, reading the weights is most of the work: fewer rows, in longer
// stages, let a thread's neighbours read what is next to its own. The next stage is read while this one is computed.
template <int FM, int BN, int BM>
__device__ __forceinline__ void mm_q(const Parts& parts, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                     int T, const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles,
                                     const int* __restrict__ n_tiles, int whole, int slices, int kslice, float* __restrict__ part_y) {
    constexpr int GK = 512 / BM, THREADS = threads(BN), XP = (BN * GK + THREADS - 1) / THREADS;
    // a warp has WR times 16 rows, WN times 8 tokens and one of PARTS parts of the groups
    constexpr int WR = BN == 128 ? 2 : 1, WN = BN * 32 / (THREADS * WR), PARTS = 128 / BM, PART = GK / PARTS;
    using S = Stage<FM, BM, BN, GK>;
    __shared__ __align__(16) S st;
    __shared__ Columns<BN> cols;

    const int tid = threadIdx.x, warp = tid >> 5, g = (tid & 31) >> 2, t = tid & 3;
    // of the dense tiles: which one this is, and which slice of its K
    const int cut = tiles ? -1 : (int)blockIdx.x - whole, slice = cut < 0 ? 0 : cut % slices;
    int tile = cut < 0 ? blockIdx.x : whole + cut / slices;
    const int m = tiles ? 0 : parts.find(tile), N = parts.of(m, &Part::n), ldy = parts.of(m, &Part::ldy);
    const uint8_t* __restrict__ W = parts.of(m, &Part::w);
    float* __restrict__ y = parts.of(m, &Part::y);
    const int across = (T + BN - 1) / BN, row0 = (tiles ? blockIdx.x : tile / across) * BM;
    int expert;
    const int ncol = cols.fill(T, tile % across, ent, adiv, tiles, n_tiles, expert);
    if (ncol <= 0 || row0 >= N) return;
    __syncthreads();
    const size_t rb = cdc::row_bytes(FM, K);
    const cdc::Tabs TB = cdc::global_tabs(FM);
    const int kgb = slice * (kslice / 32), kge = (cut < 0 ? K : min(K, (slice + 1) * kslice)) / 32;
    const auto put = [&](int c, int n, float v) {
        if (c >= ncol || row0 + n >= N) return;
        if (cut < 0) y[(size_t)cols.to[c] * ldy + row0 + n] = v;
        else part_y[((size_t)cut * BN + c) * BM + n] = v;
    };

    // GK threads take a token's activations, and the same or half as many a row's weights. K is a multiple of 2 groups, so
    // the last stage and the last part of it can be short. A thread takes two groups of weights, next to each other or of two
    // rows, or one if there are threads enough and the format does not keep two together.
    constexpr bool ONE_ROW = Pair<FM>::PACKED || BM < 128, SECOND = Pair<FM>::PACKED || THREADS < BM * GK;
    const int r = ONE_ROW ? 2 * tid / GK : tid / GK, own = ONE_ROW ? 2 * tid % GK : tid % GK, gx = tid % GK, part = PARTS == 1 ? 0 : warp * PARTS / 8;
    constexpr int DOWN = 8 / PARTS / WR;  // warps one below the other
    const int wr0 = warp % DOWN * 16 * WR, wc0 = PARTS == 1 ? warp / DOWN * 8 * WN : 0;
    const int r1 = ONE_ROW || !SECOND ? r : r + BM / 2, own1 = ONE_ROW ? own + 1 : own;
    const uint8_t* const w[2] = {W + ((size_t)expert * N + min(row0 + r, N - 1)) * rb, W + ((size_t)expert * N + min(row0 + r1, N - 1)) * rb};
    size_t xa[XP];
#pragma unroll
    for (int p = 0; p < XP; ++p) xa[p] = (size_t)cols.from[min((tid + THREADS * p) / GK, BN - 1)] * K + 32 * gx;
    Pair<FM> q;
    int4 xu[XP], xv[XP];
    float xdv[XP];
    auto load = [&](int kg) {
        if (r < BM && kg + own < kge) q.template fetch<SECOND>(w, kg + own, kg + own1, TB);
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
        const int k0 = (kg0 - kgb) % 16;  // where the groups of this stage are in the product of the offsets
        const bool last = kg0 + GK >= kge;
        static_assert(!S::APART || (BM == 128 && BN == 128), "a thread clears a row and a token");
        if (r < BM && kg0 + own < kge) {
            const cdc::G32 a = q.group(kg0 + own, 0);
            st.put_weights(own, r, a);
            if (S::APART) st.put_offset(k0 + own, r, a.m0);
            if (SECOND) {
                const cdc::G32 b = q.group(kg0 + own, 1);
                st.put_weights(own1, r1, b);
                if (S::APART) st.put_offset(k0 + own1, r1, b.m0);
            }
        }
        // what is left of the last product: zeros on both sides, because what the memory held before could be infinite
        if (S::APART && last && tid < 128)
            for (int k = k0 + kge - kg0; k < 16; ++k) st.put_sum(k, tid, 0.0f), st.put_offset(k, tid, 0.0f);
#pragma unroll
        for (int p = 0; p < XP; ++p) {
            const int c = (tid + THREADS * p) / GK;
            if (c < BN && kg0 + gx < kge) st.put_tokens(gx, c, xu[p], xv[p], xdv[p], k0 + gx);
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
                    x.load(st, gk, wc0, j);
#pragma unroll
                    for (int k = 0; k < WR; ++k) add_product(acc[k][j], a[k], x);
                }
            }
        }
        if (S::APART && (last || k0 + GK == 16)) {
            int a[WR][4];
#pragma unroll
            for (int k = 0; k < WR; ++k) ld_rows(a[k], st.ms_at(wr0 + 16 * k + (tid & 15), (tid >> 4) & 1));
#pragma unroll
            for (int j = 0; j < WN; ++j) {
                const int2 b = reinterpret_cast<const int2*>(st.xm[wc0 + 8 * j + g])[t];
#pragma unroll
                for (int k = 0; k < WR; ++k) mma_f16(acc[k][j], a[k], b.x, b.y);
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
                else put(c, n, acc[k][j][e]);
            }
    if (PARTS == 1) return;
    __syncthreads();
    for (int i = tid; i < BN * BM; i += 256) {
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < PARTS; ++p) sum += sums[i + p * BN * BM];
        put(i / BM, i % BM, sum);
    }
}

}  // namespace mmq

// bt_mm_q_F_BN: `threads(BN)` threads; a tile has BN tokens and 64 rows for up to 32 tokens, or 128 for more. K is a multiple
// of 64. Output row r is y + r ldy.
// Dense (tiles null): up to four matrices, grid (blocks), a tile for each, all token tiles of the first rows before those of the next: blocks that
// run at the same time read the same weights, which are then still in the L2 cache. Activation row = output row = token. The
// tiles from `whole` on take `slices` blocks each, for kslice values of K, a multiple of 128, and leave their sums in part_y,
// [block - whole][BN][BM], for bt_sum_tiles. That fills the GPU where the last few tiles would leave most of it idle.
// MoE: one matrix, grid (row tiles, tiles); tile y < *n_tiles is (expert, begin, end) into the grouped list ent; column c reads
// activation row ent[c] / adiv and writes output row ent[c].
#define BT_MM_Q_TILE(FM, BN) \
    BT_KERNEL void __launch_bounds__(mmq::threads(BN)) \
        bt_mm_q_##FM##_##BN(mmq::Parts parts, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, int T, \
                            const int* __restrict__ ent, int adiv, const int4* __restrict__ tiles, const int* __restrict__ n_tiles, \
                            int whole, int slices, int kslice, float* __restrict__ part_y) { \
        mmq::mm_q<FM, BN, (BN <= 32 ? 64 : 128)>(parts, K, xq, xd, T, ent, adiv, tiles, n_tiles, whole, slices, kslice, part_y); \
    }
#define BT_MM_Q(FM) BT_MM_Q_TILE(FM, 8) BT_MM_Q_TILE(FM, 16) BT_MM_Q_TILE(FM, 32) BT_MM_Q_TILE(FM, 64) BT_MM_Q_TILE(FM, 128)
