#pragma once
// Woven weights: the blocks of 256 values of 16 rows, sorted so that what each thread of a warp needs for the tensor cores
// is in one piece. They take as much room as in the file.
//
// An int8 MMA multiplies 16 rows by 8 tokens, over 32 values (a group). Lane 4 g + t brings 8 values each of rows g and
// g + 8, and 8 of token g. In the block formats those bytes are all over 16 rows, so a warp would have to read a few bytes
// from each of many cache lines, or bring its weights through shared memory. Woven, a thread reads them with a few loads of
// 16 bytes, those of a warp next to each other, and unpacks just its own values.
//
// Which 8 of the 32 values lane t takes: words 2 t and 2 t + 1 (of 4 values each) of formats with a scale per group; words
// t and t + 4 of those with a scale per 16 values (TWO), so that one MMA per half has all of its words.
//
// Woven<F>::BYTES is the size of 16 blocks. `weave` sorts a lane's part of 16 rows; `load` reads it; `open` does what is
// done once per block; `group<J>` gives group J: a[2 h + r] is word h of row g + 8 r, k the scale's integer factor per row (and
// half), m the offset's; `scale` and `offset` are the float factors, per row.
#include "matmul.cuh"

namespace woven {
using cdc::h2f;
using cdc::ld16;
using cdc::ldu32;

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
template <class V>
__device__ __forceinline__ V at(const uint8_t* p, int i) { return reinterpret_cast<const V*>(p)[i]; }
template <class V>
__device__ __forceinline__ void put(uint8_t* p, int i, V v) { reinterpret_cast<V*>(p)[i] = v; }
__device__ __forceinline__ uint32_t pick(const int4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ int4 pack(const uint32_t (&v)[4]) { return make_int4(v[0], v[1], v[2], v[3]); }

struct Factors {
    int k[2], k1[2], m[2], m1[2];
};

// Signs: value i of word p (0 to 7) of 4 groups is bit p of byte i. As bytes of 0xFF where the value is negative:
__device__ __forceinline__ uint32_t negative(uint32_t signs, int p) { return prmt(signs << (7 - p), 0, 0xBA98); }
// -v = (v ^ 0xFF) + 1 per byte; no byte is 0, so nothing carries into the next
__device__ __forceinline__ int with_signs(uint32_t v, uint32_t mask) { return (int)((v ^ mask) + (mask & 0x01010101u)); }

// The signs of IQ2_XXS and IQ3_XXS: a group has 7 bits for each 8 values, whose eighth sign makes them even, and a scale of
// 4 bits. Lane t has the 7 of its values, and in place of the eighth bit t of the scale.
struct Even {
    uint32_t signs[2], scales[2];  // of groups 0 to 3 and 4 to 7: as above; a byte per group
    __device__ __forceinline__ void open(uint32_t a, uint32_t b, int t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t v = i ? b : a, s = v & 0x55FFFFFFu;
            uint32_t p = s ^ (s >> 16);
            p ^= p >> 8;
            p ^= p >> 1;
            signs[i] = s | (p & 0x55u) << 25;
            uint32_t z = ((((v >> 25) & 0x55u) * 0x41041u) & 0x01010101u) << t;
            z |= __shfl_xor_sync(0xffffffffu, z, 1);
            scales[i] = z | __shfl_xor_sync(0xffffffffu, z, 2);
        }
    }
    __device__ __forceinline__ int scale(int j) const { return 1 + 2 * ((scales[j >> 2] >> (8 * (j & 3))) & 15); }
    // aux: the 28 sign bits and the scale of each of 4 groups
    __device__ __forceinline__ static uint32_t weave(const uint32_t (&aux)[4], int t) {
        uint32_t v = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t s = ((aux[j] >> (7 * t)) & 127) | ((aux[j] >> (28 + t)) & 1) << 7;
#pragma unroll
            for (int i = 0; i < 8; ++i) v |= ((s >> i) & 1) << (8 * (i & 3) + 2 * j + (i >> 2));
        }
        return v;
    }
};

struct OneScale {
    static constexpr bool TWO = false, MIN = false;
    __device__ __forceinline__ int offset_of(int, int) const { return 0; }
};
struct TwoScales {
    static constexpr bool TWO = true, MIN = false;
    __device__ __forceinline__ int offset_of(int, int) const { return 0; }
};

template <int FM>
struct Woven;

// Two words of 4-bit values to 4 bytes: the first in the low halves. Four of those of a row to a load.
struct Nibbles {
    int4 v[4];  // rows g: groups 0 to 3, 4 to 7; rows g + 8
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = at<int4>(b + 512 * i, lane);
    }
    template <int J>
    __device__ __forceinline__ uint32_t two(int r) const { return pick(v[2 * r + (J >> 2)], J & 3); }
};

// Q4_K: nibbles | 16 x (d, dmin, scales and offsets)
template <>
struct Woven<12> {
    static constexpr bool TWO = false, MIN = true;
    static constexpr int BYTES = 16 * 144, TABLE = 0;
    Nibbles n;
    int4 head[2];
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
        n.load(b, lane);
#pragma unroll
        for (int r = 0; r < 2; ++r) head[r] = at<int4>(b + 2048 + 128 * r, lane >> 2);
    }
    __device__ __forceinline__ void open(int) {}
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t*) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t v = n.two<J>(r);
            a[r] = v & 0x0F0F0F0F, a[2 + r] = (v >> 4) & 0x0F0F0F0F;
            cdc::scale_min_k4(head[r].y, head[r].z, head[r].w, J, f.k[r], f.m[r]);
        }
    }
    __device__ __forceinline__ float2 scale(int) const { return make_float2(h2f(head[0].x & 0xffff), h2f(head[1].x & 0xffff)); }
    __device__ __forceinline__ float2 offset() const {
        return make_float2(h2f((uint32_t)head[0].x >> 16), h2f((uint32_t)head[1].x >> 16));
    }
    __device__ __forceinline__ int offset_of(int r, int j) const {
        int k, m;
        cdc::scale_min_k4(head[r].y, head[r].z, head[r].w, j, k, m);
        return m;
    }
    // qs: 32 bytes per two groups, the first in the low halves
    __device__ __forceinline__ static void nibbles(const uint8_t* qs, uint8_t* to, int r, int lane) {
        const int t = lane & 3;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* p = qs + 32 * (2 * i + (j >> 1)) + 8 * t;
                const int sh = 4 * (j & 1);
                v[j] = ((ldu32(p) >> sh) & 0x0F0F0F0F) | ((ldu32(p + 4) >> sh) & 0x0F0F0F0F) << 4;
            }
            put(to + 512 * (2 * r + i), lane, pack(v));
        }
    }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        nibbles(from + 16, to, r, lane);
        put(to + 2048 + 128 * r, lane >> 2, make_int4(ldu32(from), ldu32(from + 4), ldu32(from + 8), ldu32(from + 12)));
    }
    __device__ static const uint32_t* table() { return nullptr; }
};

// Q5_K: nibbles | fifth bits: of value i of word p (0 to 15) of a row bit p % 8 of byte i of word p / 8 | heads
template <>
struct Woven<13> {
    static constexpr bool TWO = false, MIN = true;
    static constexpr int BYTES = 16 * 176, TABLE = 0;
    Woven<12> low;
    int4 fifth;
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
        low.n.load(b, lane);
        fifth = at<int4>(b + 2048, lane);
#pragma unroll
        for (int r = 0; r < 2; ++r) low.head[r] = at<int4>(b + 2560 + 128 * r, lane >> 2);
    }
    __device__ __forceinline__ void open(int) {}
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t* T) const {
        low.group<J>(a, f, T);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t v = pick(fifth, 2 * r + (J >> 2)) >> (2 * (J & 3));
            a[r] |= (v & 0x01010101) << 4, a[2 + r] |= ((v >> 1) & 0x01010101) << 4;
        }
    }
    __device__ __forceinline__ float2 scale(int j) const { return low.scale(j); }
    __device__ __forceinline__ float2 offset() const { return low.offset(); }
    __device__ __forceinline__ int offset_of(int r, int j) const { return low.offset_of(r, j); }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        const int t = lane & 3;
        Woven<12>::nibbles(from + 48, to, r, lane);
        uint32_t v[2] = {0, 0};
#pragma unroll
        for (int p = 0; p < 16; ++p) v[p >> 3] |= ((ldu32(from + 16 + 8 * t + 4 * (p & 1)) >> (p >> 1)) & 0x01010101) << (p & 7);
        put(to + 2048, 2 * lane + r, make_int2(v[0], v[1]));
        put(to + 2560 + 128 * r, lane >> 2, make_int4(ldu32(from), ldu32(from + 4), ldu32(from + 8), ldu32(from + 12)));
    }
    __device__ static const uint32_t* table() { return nullptr; }
};

// Q6_K: nibbles | the high two bits: of value i of word p (0 to 15) of a row bits 2 (p % 4) of byte i of word p / 4 | 16 x 16
// scales | d
template <>
struct Woven<14> : TwoScales {
    static constexpr int BYTES = 16 * 210, TABLE = 0;
    Nibbles n;
    int4 high[2], sc[2];
    uint32_t d;
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
        n.load(b, lane);
#pragma unroll
        for (int r = 0; r < 2; ++r) high[r] = at<int4>(b + 2048 + 512 * r, lane), sc[r] = at<int4>(b + 3072 + 128 * r, lane >> 2);
        d = at<uint32_t>(b + 3328, lane >> 2);
    }
    __device__ __forceinline__ void open(int) {}
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t*) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t v = n.two<J>(r), h = pick(high[r], J >> 1) >> (4 * (J & 1));
            // minus 32, without a borrow from the next byte
            a[r] = (int)((((v & 0x0F0F0F0Fu) | (h & 0x03030303u) << 4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            a[2 + r] = (int)((((v >> 4 & 0x0F0F0F0Fu) | (h >> 2 & 0x03030303u) << 4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int s = (int)pick(sc[r], J >> 1) >> (16 * (J & 1));
            f.k[r] = (int8_t)(s & 0xff), f.k1[r] = (int8_t)(s >> 8 & 0xff);
        }
    }
    __device__ __forceinline__ float2 scale(int) const { return make_float2(h2f(d & 0xffff), h2f(d >> 16)); }
    __device__ __forceinline__ float2 offset() const { return make_float2(0.0f, 0.0f); }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        const int t = lane & 3;
        uint32_t v[8], h[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int half = j >> 2, jj = j & 3;
            const uint8_t *ql = from + 64 * half + 32 * (jj & 1) + 4 * t, *qh = from + 128 + 32 * half + 4 * t;
            v[j] = ((ldu32(ql) >> (4 * (jj >> 1))) & 0x0F0F0F0F) | ((ldu32(ql + 16) >> (4 * (jj >> 1))) & 0x0F0F0F0F) << 4;
            h[j >> 1] |= (((ldu32(qh) >> (2 * jj)) & 0x03030303) | ((ldu32(qh + 16) >> (2 * jj)) & 0x03030303) << 2) << (4 * (j & 1));
        }
        put(to + 1024 * r, lane, make_int4(v[0], v[1], v[2], v[3]));
        put(to + 1024 * r + 512, lane, make_int4(v[4], v[5], v[6], v[7]));
        put(to + 2048 + 512 * r, lane, pack(h));
        put(to + 3072 + 128 * r, lane >> 2, make_int4(ldu32(from + 192), ldu32(from + 196), ldu32(from + 200), ldu32(from + 204)));
        put(to + 3328, 2 * (lane >> 2) + r, ld16(from + 208));
    }
    __device__ static const uint32_t* table() { return nullptr; }
};

// Q2_K: value i of word p (0 to 15) of a row at bits 2 (p % 4) of byte i of word p / 4 | 16 x 16 (scale, offset) | d, dmin
template <>
struct Woven<10> : TwoScales {
    static constexpr bool MIN = true;
    static constexpr int BYTES = 16 * 84, TABLE = 0;
    int4 v[2], sc[2];
    int2 d;
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
#pragma unroll
        for (int r = 0; r < 2; ++r) v[r] = at<int4>(b + 512 * r, lane), sc[r] = at<int4>(b + 1024 + 128 * r, lane >> 2);
        d = at<int2>(b + 1280, lane >> 2);
    }
    __device__ __forceinline__ void open(int) {}
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t*) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t h = pick(v[r], J >> 1) >> (4 * (J & 1)), s = pick(sc[r], J >> 1) >> (16 * (J & 1));
            a[r] = h & 0x03030303, a[2 + r] = (h >> 2) & 0x03030303;
            f.k[r] = s & 15, f.m[r] = s >> 4 & 15, f.k1[r] = s >> 8 & 15, f.m1[r] = s >> 12 & 15;
        }
    }
    __device__ __forceinline__ float2 scale(int) const { return make_float2(h2f(d.x & 0xffff), h2f(d.y & 0xffff)); }
    __device__ __forceinline__ float2 offset() const { return make_float2(h2f((uint32_t)d.x >> 16), h2f((uint32_t)d.y >> 16)); }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        const int t = lane & 3;
        uint32_t h[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t* qs = from + 16 + 32 * (j >> 2) + 4 * t;
            const int sh = 2 * (j & 3);
            h[j >> 1] |= (((ldu32(qs) >> sh) & 0x03030303) | ((ldu32(qs + 16) >> sh) & 0x03030303) << 2) << (4 * (j & 1));
        }
        put(to + 512 * r, lane, pack(h));
        put(to + 1024 + 128 * r, lane >> 2, make_int4(ldu32(from), ldu32(from + 4), ldu32(from + 8), ldu32(from + 12)));
        put(to + 1280, 2 * (lane >> 2) + r, ldu32(from + 80));
    }
    __device__ static const uint32_t* table() { return nullptr; }
};

// Q8_0, 8 blocks of the file: 4 x 2 groups of values per row | 16 x 8 scales
template <>
struct Woven<8> : OneScale {
    static constexpr int BYTES = 16 * 272, TABLE = 0;
    int4 v[8], s[2];
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = at<int4>(b + 512 * i, lane);
#pragma unroll
        for (int r = 0; r < 2; ++r) s[r] = at<int4>(b + 4096 + 128 * r, lane >> 2);
    }
    __device__ __forceinline__ void open(int) {}
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t*) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int4& p = v[4 * r + (J >> 1)];
            a[r] = J & 1 ? p.z : p.x, a[2 + r] = J & 1 ? p.w : p.y;
            f.k[r] = 1;
        }
    }
    __device__ __forceinline__ float2 scale(int j) const {
        const int sh = 16 * (j & 1);
        return make_float2(h2f(pick(s[0], j >> 1) >> sh & 0xffff), h2f(pick(s[1], j >> 1) >> sh & 0xffff));
    }
    __device__ __forceinline__ float2 offset() const { return make_float2(0.0f, 0.0f); }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        const int t = lane & 3;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t *a = from + 34 * (2 * i) + 2 + 8 * t, *b = a + 34;
            put(to + 512 * (4 * r + i), lane, make_int4(ldu32(a), ldu32(a + 4), ldu32(b), ldu32(b + 4)));
        }
        const auto two = [&](int i) { return (int)(ld16(from + 34 * i) | (uint32_t)ld16(from + 34 * (i + 1)) << 16); };
        put(to + 4096 + 128 * r, lane >> 2, make_int4(two(0), two(2), two(4), two(6)));
    }
    __device__ static const uint32_t* table() { return nullptr; }
};

// IQ4_XS: nibbles | 16 x (d, scales)
template <>
struct Woven<23> : OneScale {
    static constexpr int BYTES = 16 * 136, TABLE = 0;
    Nibbles n;
    int4 head;
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
        n.load(b, lane);
        head = at<int4>(b + 2048, lane >> 2);
    }
    __device__ __forceinline__ void open(int) {}
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t*) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int2 v = cdc::lut16_iq4nl(n.two<J>(r));
            a[r] = v.x, a[2 + r] = v.y;
            const uint32_t high = (uint32_t)(r ? head.z : head.x) >> 16, low = r ? head.w : head.y;
            f.k[r] = (int)((low >> (4 * J) & 15) | (high >> (2 * J) & 3) << 4) - 32;
        }
    }
    __device__ __forceinline__ float2 scale(int) const { return make_float2(h2f(head.x & 0xffff), h2f(head.z & 0xffff)); }
    __device__ __forceinline__ float2 offset() const { return make_float2(0.0f, 0.0f); }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        const int t = lane & 3, sh = 4 * (t >> 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* p = from + 8 + 16 * (4 * i + j) + 8 * (t & 1);
                v[j] = ((ldu32(p) >> sh) & 0x0F0F0F0F) | ((ldu32(p + 4) >> sh) & 0x0F0F0F0F) << 4;
            }
            put(to + 512 * (2 * r + i), lane, pack(v));
        }
        put(to + 2048, 2 * (lane >> 2) + r, make_int2(ldu32(from), ldu32(from + 4)));
    }
    __device__ static const uint32_t* table() { return nullptr; }
};

// IQ3_S: index bytes, a word of two groups to a word of the load | signs | ninth bits: of word h of group j of row g + 8 r bit
// 2 (j / 2) + h of byte 2 r + j % 2 | scales | d
template <>
struct Woven<21> : OneScale {
    static constexpr int BYTES = 16 * 110, TABLE = 512;
    int4 ix[2], signs;
    uint32_t ninth, d;
    int2 sc;
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
        ix[0] = at<int4>(b, lane), ix[1] = at<int4>(b + 512, lane), signs = at<int4>(b + 1024, lane);
        ninth = at<uint32_t>(b + 1536, lane);
        sc = at<int2>(b + 1664, lane >> 2);
        d = at<uint32_t>(b + 1728, lane >> 2);
    }
    __device__ __forceinline__ void open(int) {}
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t* T) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t v = pick(ix[r], J >> 1), s = pick(signs, 2 * r + (J >> 2));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t e = (v >> (8 * h)) & 0x00FF00FFu, z = (ninth >> (2 * (J >> 1) + h)) & 0x01010101u;
                const uint32_t i = prmt(e, z, 0x1100u | (4 + 2 * r + (J & 1)) << 4 | 2 * (J & 1));
                // -v = v ^ 0xFE of an odd v
                a[2 * h + r] = (int)(T[i] ^ (negative(s, 2 * (J & 3) + h) & 0xFEFEFEFEu));
            }
            f.k[r] = 1 + 2 * ((r ? sc.y : sc.x) >> (4 * J) & 15);
        }
    }
    __device__ __forceinline__ float2 scale(int) const { return make_float2(h2f(d & 0xffff), h2f(d >> 16)); }
    __device__ __forceinline__ float2 offset() const { return make_float2(0.0f, 0.0f); }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        const int t = lane & 3;
        uint32_t ix[4], s[2] = {0, 0}, n = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) ix[i] = ld16(from + 2 + 16 * i + 2 * t) | (uint32_t)ld16(from + 10 + 16 * i + 2 * t) << 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t two = (from[66 + j] >> (2 * t)) & 3, sg = from[74 + 4 * j + t];
            n |= two << (8 * (j & 1) + 2 * (j >> 1));
#pragma unroll
            for (int i = 0; i < 8; ++i) s[j >> 2] |= ((sg >> i) & 1) << (8 * (i & 3) + 2 * (j & 3) + (i >> 2));
        }
        put(to + 512 * r, lane, pack(ix));
        put(to + 1024, 2 * lane + r, make_int2(s[0], s[1]));
        put(to + 1536, 2 * lane + r, (uint16_t)n);
        put(to + 1664, 2 * (lane >> 2) + r, ldu32(from + 106));
        put(to + 1728, 2 * (lane >> 2) + r, ld16(from));
    }
    __device__ static const uint32_t* table() { return cdc::iq3s_grid; }
};

// IQ3_XXS: index bytes as in IQ3_S | signs and scales | d
template <>
struct Woven<18> : OneScale {
    static constexpr int BYTES = 16 * 98, TABLE = 256;
    int4 ix[2], aux;
    uint32_t d;
    Even even[2];
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
        ix[0] = at<int4>(b, lane), ix[1] = at<int4>(b + 512, lane), aux = at<int4>(b + 1024, lane);
        d = at<uint32_t>(b + 1536, lane >> 2);
    }
    __device__ __forceinline__ void open(int t) { even[0].open(aux.x, aux.y, t), even[1].open(aux.z, aux.w, t); }
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t* T) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t v = pick(ix[r], J >> 1) >> (16 * (J & 1)), s = even[r].signs[J >> 2];
            a[r] = with_signs(T[v & 255], negative(s, 2 * (J & 3)));
            a[2 + r] = with_signs(T[v >> 8 & 255], negative(s, 2 * (J & 3) + 1));
            f.k[r] = even[r].scale(J);
        }
    }
    __device__ __forceinline__ float2 scale(int) const { return make_float2(0.25f * h2f(d & 0xffff), 0.25f * h2f(d >> 16)); }
    __device__ __forceinline__ float2 offset() const { return make_float2(0.0f, 0.0f); }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        const int t = lane & 3;
        uint32_t ix[4], aux[2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) ix[i] = ld16(from + 2 + 16 * i + 2 * t) | (uint32_t)ld16(from + 10 + 16 * i + 2 * t) << 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) aux[j >> 2][j & 3] = ldu32(from + 66 + 4 * j);
        put(to + 512 * r, lane, pack(ix));
        put(to + 1024, 2 * lane + r, make_int2(Even::weave(aux[0], t), Even::weave(aux[1], t)));
        put(to + 1536, 2 * (lane >> 2) + r, ld16(from));
    }
    __device__ static const uint32_t* table() { return cdc::iq3xxs_grid; }
};

// IQ2_XXS: an index byte per group, for the 8 values of a lane | signs and scales | d
template <>
struct Woven<16> : OneScale {
    static constexpr int BYTES = 16 * 66, TABLE = 512;
    int4 ix, aux;
    uint32_t d;
    Even even[2];
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
        ix = at<int4>(b, lane), aux = at<int4>(b + 512, lane);
        d = at<uint32_t>(b + 1024, lane >> 2);
    }
    __device__ __forceinline__ void open(int t) { even[0].open(aux.x, aux.y, t), even[1].open(aux.z, aux.w, t); }
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t* T) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint2 v = reinterpret_cast<const uint2*>(T)[pick(ix, 2 * r + (J >> 2)) >> (8 * (J & 3)) & 255];
            const uint32_t s = even[r].signs[J >> 2];
            a[r] = with_signs(v.x, negative(s, 2 * (J & 3)));
            a[2 + r] = with_signs(v.y, negative(s, 2 * (J & 3) + 1));
            f.k[r] = even[r].scale(J);
        }
    }
    __device__ __forceinline__ float2 scale(int) const { return make_float2(0.125f * h2f(d & 0xffff), 0.125f * h2f(d >> 16)); }
    __device__ __forceinline__ float2 offset() const { return make_float2(0.0f, 0.0f); }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        const int t = lane & 3;
        uint32_t ix[2] = {0, 0}, aux[2][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ix[j >> 2] |= (uint32_t)from[2 + 8 * j + t] << (8 * (j & 3));
            aux[j >> 2][j & 3] = ldu32(from + 6 + 8 * j);
        }
        put(to, 2 * lane + r, make_int2(ix[0], ix[1]));
        put(to + 512, 2 * lane + r, make_int2(Even::weave(aux[0], t), Even::weave(aux[1], t)));
        put(to + 1024, 2 * (lane >> 2) + r, ld16(from));
    }
    __device__ static const uint32_t* table() { return reinterpret_cast<const uint32_t*>(cdc::iq2xxs_grid); }
};

// In IQ2_S and IQ2_XS an index is for 8 values: words t and t + 4 are half t % 2 of entries t / 2 and 2 + t / 2 of a group.
// Lanes t and t ^ 1 read the same indices.
struct HalfEntries : TwoScales {
    // the scales of a group's halves
    __device__ __forceinline__ static void scales(Factors& f, int r, uint32_t s) { f.k[r] = 1 + 2 * (s & 15), f.k1[r] = 1 + 2 * (s >> 4 & 15); }
};

// IQ2_S: 8 x 2 index bytes | signs | bits 8 and 9 of the indices: of entry n (0 to 15) bits 2 (n / 4) of byte n % 4 | scales | d
template <>
struct Woven<22> : HalfEntries {
    static constexpr int BYTES = 16 * 82, TABLE = 2048;
    int4 ix[2], signs, sc;
    int2 high;
    uint32_t d;
    int half;
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
        ix[0] = at<int4>(b, lane >> 1), ix[1] = at<int4>(b + 256, lane >> 1), signs = at<int4>(b + 512, lane);
        high = at<int2>(b + 1024, lane >> 1);
        sc = at<int4>(b + 1152, lane >> 2);
        d = at<uint32_t>(b + 1280, lane >> 2);
    }
    __device__ __forceinline__ void open(int t) { half = t & 1; }
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t* T) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t v = pick(ix[r], J >> 1), s = pick(signs, 2 * r + (J >> 2)), z = ((r ? high.y : high.x) >> (2 * (J >> 1))) & 0x03030303u;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t e = (v >> (8 * h)) & 0x00FF00FFu;
                const uint32_t i = prmt(e, z, 0x1100u | (4 + 2 * (J & 1) + h) << 4 | 2 * (J & 1));
                a[2 * h + r] = with_signs((T + half)[2 * i], negative(s, 2 * (J & 3) + h));
            }
            scales(f, r, pick(sc, 2 * r + (J >> 2)) >> (8 * (J & 3)));
        }
    }
    __device__ __forceinline__ float2 scale(int) const { return make_float2(0.125f * h2f(d & 0xffff), 0.125f * h2f(d >> 16)); }
    __device__ __forceinline__ float2 offset() const { return make_float2(0.0f, 0.0f); }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        const int t = lane & 3, e = t >> 1;
        uint32_t ix[4] = {0, 0, 0, 0}, s[2] = {0, 0}, z = 0;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int j = n >> 1, h = n & 1, entry = 2 * h + e;
            ix[n >> 2] |= (uint32_t)from[2 + 4 * j + entry] << (8 * (n & 3));
            z |= ((uint32_t)(from[66 + j] >> (2 * entry)) & 3) << (8 * (n & 3) + 2 * (n >> 2));
            const uint32_t sg = from[34 + 4 * j + entry] >> (4 * (t & 1));
#pragma unroll
            for (int i = 0; i < 4; ++i) s[n >> 3] |= ((sg >> i) & 1) << (8 * i + (n & 7));
        }
        put(to + 512, 2 * lane + r, make_int2(s[0], s[1]));
        if (t & 1) return;
        put(to + 256 * r, lane >> 1, pack(ix));
        put(to + 1024, 2 * (lane >> 1) + r, z);
        if (t) return;
        put(to + 1152, 2 * (lane >> 2) + r, make_int2(ldu32(from + 74), ldu32(from + 78)));
        put(to + 1280, 2 * (lane >> 2) + r, ld16(from));
    }
    __device__ static const uint32_t* table() { return reinterpret_cast<const uint32_t*>(cdc::iq2s_grid); }
};

// IQ2_XS: 4 x 256 bytes of entries (9 bits of index, 7 signs of which the eighth makes them even), two of a group to a word | scales | d
template <>
struct Woven<17> : HalfEntries {
    static constexpr int BYTES = 16 * 74, TABLE = 1024;
    int4 v[4], sc;
    uint32_t d;
    int half;
    __device__ __forceinline__ void load(const uint8_t* b, int lane) {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = at<int4>(b + 256 * i, lane >> 1);
        sc = at<int4>(b + 1024, lane >> 2);
        d = at<uint32_t>(b + 1152, lane >> 2);
    }
    __device__ __forceinline__ void open(int t) { half = t & 1; }
    template <int J>
    __device__ __forceinline__ void group(int (&a)[4], Factors& f, const uint32_t* T) const {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t w = pick(v[2 * r + (J >> 2)], J & 3), u = (w >> 9) & 0x007F007Fu;
            uint32_t p = u ^ (u >> 4);
            p ^= p >> 2;
            p ^= p >> 1;
            const uint32_t s = ((u | (p & 0x00010001u) << 7) >> (4 * half)) & 0x000F000Fu;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                // bit i to the top of byte 3 - i
                const uint32_t mask = prmt((s >> (16 * h) & 15) * 0x80402010u, 0, 0x89AB);
                a[2 * h + r] = with_signs((T + half)[2 * (w >> (16 * h) & 511)], mask);
            }
            scales(f, r, pick(sc, 2 * r + (J >> 2)) >> (8 * (J & 3)));
        }
    }
    __device__ __forceinline__ float2 scale(int) const { return make_float2(0.125f * h2f(d & 0xffff), 0.125f * h2f(d >> 16)); }
    __device__ __forceinline__ float2 offset() const { return make_float2(0.0f, 0.0f); }
    __device__ __forceinline__ static void weave(const uint8_t* from, uint8_t* to, int r, int lane) {
        const int t = lane & 3;
        if (t & 1) return;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* p = from + 2 + 8 * (4 * i + j) + 2 * (t >> 1);
                w[j] = ld16(p) | (uint32_t)ld16(p + 4) << 16;
            }
            put(to + 256 * (2 * r + i), lane >> 1, pack(w));
        }
        if (t) return;
        put(to + 1024, 2 * (lane >> 2) + r, make_int2(ldu32(from + 66), ldu32(from + 70)));
        put(to + 1152, 2 * (lane >> 2) + r, ld16(from));
    }
    __device__ static const uint32_t* table() { return reinterpret_cast<const uint32_t*>(cdc::iq2xs_grid); }
};

// Copy a format's codebook to shared memory, where an index is an address without arithmetic of 64 bits. The caller waits.
template <class W, int SIZE>
__device__ __forceinline__ void fill(uint32_t (&table)[SIZE]) {
    if (W::TABLE)
        for (int i = threadIdx.x; i < W::TABLE; i += blockDim.x) table[i] = W::table()[i];
}

// Sort 16 rows for each warp and step: grid (tiles), 256 threads, from `from` [n][K] in the file's layout. Rows past n are 0.
template <int FM>
__device__ __forceinline__ void weave(const uint8_t* __restrict__ from, uint8_t* __restrict__ to, int n, int K) {
    using W = Woven<FM>;
    const int lane = threadIdx.x & 31, row = 16 * blockIdx.x + (lane >> 2), blocks = K / 256;
    const size_t bytes = W::BYTES / 16;
    for (int b = threadIdx.x >> 5; b < blocks; b += 8) {
        uint8_t* tile = to + ((size_t)blockIdx.x * blocks + b) * W::BYTES;
#pragma unroll
        for (int r = 0; r < 2; ++r)
            if (row + 8 * r < n) W::weave(from + ((size_t)(row + 8 * r) * blocks + b) * bytes, tile, r, lane);
    }
}

// Add group J's products with 8 tokens to the sums of (row g, tokens 2 t and 2 t + 1), (row g + 8, the same). b0 and b1: the lane's words
// of token g; d: the tokens' scales; o: with offsets, the sums of the tokens' values in the group, times their scales, of each half.
template <int J, class W>
__device__ __forceinline__ void add_group(float (&acc)[4], const W& w, float2 scale, float2 offset, const uint32_t* T, int b0, int b1, float2 d,
                                          float2 o, float2 o1) {
#if __CUDA_ARCH__ >= 800
    int a[4], c[4];
    Factors f;
    w.template group<J>(a, f, T);
    if (W::TWO) {
        int hi[4];
        mmq::mma_k16(c, a[0], a[1], b0);
        mmq::mma_k16(hi, a[2], a[3], b1);
        c[0] = c[0] * f.k[0] + hi[0] * f.k1[0], c[1] = c[1] * f.k[0] + hi[1] * f.k1[0];
        c[2] = c[2] * f.k[1] + hi[2] * f.k1[1], c[3] = c[3] * f.k[1] + hi[3] * f.k1[1];
    } else {
        mmq::mma_k32(c, a, b0, b1);
        c[0] *= f.k[0], c[1] *= f.k[0], c[2] *= f.k[1], c[3] *= f.k[1];
    }
    acc[0] = fmaf((float)c[0], scale.x * d.x, acc[0]), acc[1] = fmaf((float)c[1], scale.x * d.y, acc[1]);
    acc[2] = fmaf((float)c[2], scale.y * d.x, acc[2]), acc[3] = fmaf((float)c[3], scale.y * d.y, acc[3]);
    if (W::MIN) {
        const float m0 = -offset.x * (float)f.m[0], m1 = -offset.y * (float)f.m[1];
        acc[0] = fmaf(m0, o.x, acc[0]), acc[1] = fmaf(m0, o.y, acc[1]), acc[2] = fmaf(m1, o.x, acc[2]), acc[3] = fmaf(m1, o.y, acc[3]);
        if (W::TWO) {
            const float n0 = -offset.x * (float)f.m1[0], n1 = -offset.y * (float)f.m1[1];
            acc[0] = fmaf(n0, o1.x, acc[0]), acc[1] = fmaf(n0, o1.y, acc[1]), acc[2] = fmaf(n1, o1.x, acc[2]), acc[3] = fmaf(n1, o1.y, acc[3]);
        }
    }
#endif
}

// Up to 8 tokens, each a row of K activations. S warps share 16 rows, each with a part of K; a block has 8 / S times 16 rows.
// Up to four matrices of the same K: the blocks of the first come first. FM is the format of the one that this block is for.
// `table` and `sums` are shared memory.
template <int FM, int SIZE>
__device__ __forceinline__ void few(const mmq::Parts& parts, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, int T, int S,
                                    uint32_t (&table)[SIZE], float (&sums)[8][128]) {
#if __CUDA_ARCH__ >= 800
    using W = Woven<FM>;
    static_assert(W::TABLE <= SIZE, "no room for the codebook");
    fill<W>(table);
    if (W::TABLE) __syncthreads();
    int block = blockIdx.x;
    const int m = parts.find(block), N = parts.of(m, &mmq::Part::n), ldy = parts.of(m, &mmq::Part::ldy);
    float* __restrict__ y = parts.of(m, &mmq::Part::y);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, g = lane >> 2;
    const int down = 8 / S, tile = block * down + warp / S, B = K / 256, s = warp % S;
    const uint8_t* w = parts.of(m, &mmq::Part::w) + (size_t)tile * B * W::BYTES;
    // tokens past the last are the last again
    const int8_t* x = xq + (size_t)min(g, T - 1) * K + (W::TWO ? 4 : 8) * t;
    const float *d0 = xd + (size_t)min(2 * t, T - 1) * (K / 32), *d1 = xd + (size_t)min(2 * t + 1, T - 1) * (K / 32);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int end = 16 * tile < N ? B * (s + 1) / S : 0;
    // what a step multiplies is loaded during the step before
    struct Input {
        W w;
        int2 x[8];
        float4 d[4];
    } now, next;
    const auto load = [&](Input& to, int b) {
        to.w.load(w + (size_t)b * W::BYTES, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t* p = x + 256 * b + 32 * j;
            to.x[j] = W::TWO ? make_int2(*reinterpret_cast<const int*>(p), *reinterpret_cast<const int*>(p + 16)) : *reinterpret_cast<const int2*>(p);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            to.d[i] = reinterpret_cast<const float4*>(d0 + 8 * b)[i];
            to.d[2 + i] = reinterpret_cast<const float4*>(d1 + 8 * b)[i];
        }
    };
    int b = B * s / S;
    if (b < end) load(now, b);
#pragma unroll 1
    for (; b < end; ++b) {
        if (b + 1 < end) load(next, b + 1);
        W& v = now.w;
        const int2 (&xw)[8] = now.x;
        const float4 u0 = now.d[0], u1 = now.d[1], v0 = now.d[2], v1 = now.d[3];
        v.open(t);
        const float2 offset = v.offset();
#define BT_GROUP(J, D0, D1) { \
            const float2 d = make_float2(D0, D1); \
            float2 o = make_float2(0.0f, 0.0f), o1 = o; \
            if (W::MIN) { \
                /* the sums of the tokens' values: a product with ones */ \
                const int one = 0x01010101, ones[4] = {one, one, one, one}; \
                int c[4]; \
                if (W::TWO) { \
                    mmq::mma_k16(c, one, one, xw[J].x); \
                    o = make_float2(d.x * (float)c[0], d.y * (float)c[1]); \
                    mmq::mma_k16(c, one, one, xw[J].y); \
                    o1 = make_float2(d.x * (float)c[0], d.y * (float)c[1]); \
                } else { \
                    mmq::mma_k32(c, ones, xw[J].x, xw[J].y); \
                    o = make_float2(d.x * (float)c[0], d.y * (float)c[1]); \
                } \
            } \
            add_group<J>(acc, v, v.scale(J), offset, table, xw[J].x, xw[J].y, d, o, o1); \
        }
        BT_GROUP(0, u0.x, v0.x)
        BT_GROUP(1, u0.y, v0.y)
        BT_GROUP(2, u0.z, v0.z)
        BT_GROUP(3, u0.w, v0.w)
        BT_GROUP(4, u1.x, v1.x)
        BT_GROUP(5, u1.y, v1.y)
        BT_GROUP(6, u1.z, v1.z)
        BT_GROUP(7, u1.w, v1.w)
#undef BT_GROUP
        now = next;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sums[warp][(2 * t + (i & 1)) * 16 + g + 8 * (i >> 1)] = acc[i];
    __syncthreads();
    for (int i = tid; i < down * 128; i += 256) {
        const int at = i >> 7, token = (i & 127) >> 4, row = (block * down + at) * 16 + (i & 15);
        if (token >= T || row >= N) continue;
        float v = 0.0f;
        for (int k = 0; k < S; ++k) v += sums[at * S + k][i & 127];
        y[(size_t)token * ldy + row] = v;
    }
#endif
}

// Many tokens: tiles of 128 rows and BN tokens, of which a warp has 16 rows and WN times 8 tokens: with more, the sums take so many
// registers that too few warps fit on a multiprocessor. The arguments are those of mmq::mm_q, but slices of K are whole blocks.
//
// The activations go through shared memory, half a block of 256 values at a time: while the warps multiply with one half, they load the
// next in the place of the one before.
//
// Wide tiles have the offsets APART, as in mmq::Stage: sum_j m xd sum(x) over groups j is an MMA of halves.
__host__ __device__ constexpr int threads(int BN) { return BN == 128 ? 512 : 256; }

template <int FM, int BN>
struct Tile {
    using W = Woven<FM>;
    static constexpr int BM = 128, WN = BN * 32 / threads(BN), OFFSETS = W::MIN ? W::TWO ? 2 : 1 : 0;
    static constexpr bool APART = OFFSETS == 1 && BN == 128;
    static constexpr float UNIT = 32.0f;  // the mean instead of the sum, which could be too large for a half
    int2 x[8][BN][4];
    float2 d[8][BN / 2], o[OFFSETS ? OFFSETS : 1][8][OFFSETS && !APART ? BN / 2 : 1];
    __half2 means[APART ? BN : 1][4];
    uint32_t table[W::TABLE ? W::TABLE : 1];

    // The activations of tokens first to last for groups 4 h to 4 h + 3 of block b of K. The caller waits.
    __device__ __forceinline__ void put(const int8_t* __restrict__ xq, const float* __restrict__ xd, int K, int first, int last, int b, int h) {
        // a thread has 16 bytes each of two groups of a token
        const int tid = threadIdx.x, c = tid >> 2, half = tid & 1, token = min(first + c, last);
        if (c >= BN) return;
        const int4* from = reinterpret_cast<const int4*>(xq + (size_t)token * K + 256 * b) + half;
        const float* scales = xd + (size_t)token * (K / 32) + 8 * b;
        if ((tid & 3) == 0) {
            const float4 s = reinterpret_cast<const float4*>(scales)[h];
#pragma unroll
            for (int j = 0; j < 4; ++j) reinterpret_cast<float*>(d[4 * h + j])[c] = j == 0 ? s.x : j == 1 ? s.y : j == 2 ? s.z : s.w;
        }
        int4 q[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) q[i] = from[2 * (4 * h + (tid & 2) + i)];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = 4 * h + (tid & 2) + i;
            if (W::TWO) {
                int* to = reinterpret_cast<int*>(x[j][c]) + half;
                to[0] = q[i].x, to[2] = q[i].y, to[4] = q[i].z, to[6] = q[i].w;
            } else {
                reinterpret_cast<int4*>(x[j][c])[half] = q[i];
            }
            if constexpr (OFFSETS > 0) {
                int sum = __dp4a(0x01010101, q[i].x, 0);
                sum = __dp4a(0x01010101, q[i].y, sum);
                sum = __dp4a(0x01010101, q[i].z, sum);
                sum = __dp4a(0x01010101, q[i].w, sum);
                // the other half of a group is the neighbour's
                if (OFFSETS == 1) sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                const float scaled = scales[j] * (float)sum;
                if (OFFSETS == 2) reinterpret_cast<float*>(o[half][j])[c] = scaled;
                else if (!half && APART) reinterpret_cast<__half*>(means[c])[j] = __float2half_rn(scaled * (1.0f / UNIT));
                else if (!half) reinterpret_cast<float*>(o[0][j])[c] = scaled;
            }
        }
    }

#if __CUDA_ARCH__ >= 800
    // Group J of the warp's rows with all of its tokens, the first of which is c0.
    template <int J>
    __device__ __forceinline__ void add(float (&acc)[WN][4], const W& w, int c0, int g, int t) const {
        int a[4];
        Factors f;
        w.template group<J>(a, f, table);
        const float2 s = w.scale(J), offset = w.offset();
        const float k0 = s.x * (float)f.k[0], k1 = s.y * (float)f.k[1];
#pragma unroll
        for (int i = 0; i < WN; ++i) {
            float (&to)[4] = acc[i];
            const int2 q = x[J][c0 + 8 * i + g][t];
            const float2 e = d[J][c0 / 2 + 4 * i + t];
            int c[4];
            if (W::TWO) {
                const float h0 = s.x * (float)f.k1[0], h1 = s.y * (float)f.k1[1];
                int hi[4];
                mmq::mma_k16(c, a[0], a[1], q.x);
                mmq::mma_k16(hi, a[2], a[3], q.y);
                to[0] = fmaf(e.x, fmaf(h0, (float)hi[0], k0 * (float)c[0]), to[0]);
                to[1] = fmaf(e.y, fmaf(h0, (float)hi[1], k0 * (float)c[1]), to[1]);
                to[2] = fmaf(e.x, fmaf(h1, (float)hi[2], k1 * (float)c[2]), to[2]);
                to[3] = fmaf(e.y, fmaf(h1, (float)hi[3], k1 * (float)c[3]), to[3]);
            } else {
                mmq::mma_k32(c, a, q.x, q.y);
                to[0] = fmaf((float)c[0], k0 * e.x, to[0]), to[1] = fmaf((float)c[1], k0 * e.y, to[1]);
                to[2] = fmaf((float)c[2], k1 * e.x, to[2]), to[3] = fmaf((float)c[3], k1 * e.y, to[3]);
            }
            if (OFFSETS && !APART) {
                const float2 u = o[0][J][c0 / 2 + 4 * i + t];
                const float m0 = -offset.x * (float)f.m[0], m1 = -offset.y * (float)f.m[1];
                to[0] = fmaf(m0, u.x, to[0]), to[1] = fmaf(m0, u.y, to[1]), to[2] = fmaf(m1, u.x, to[2]), to[3] = fmaf(m1, u.y, to[3]);
            }
            if (OFFSETS == 2) {
                const float2 u = o[1][J][c0 / 2 + 4 * i + t];
                const float m0 = -offset.x * (float)f.m1[0], m1 = -offset.y * (float)f.m1[1];
                to[0] = fmaf(m0, u.x, to[0]), to[1] = fmaf(m0, u.y, to[1]), to[2] = fmaf(m1, u.x, to[2]), to[3] = fmaf(m1, u.y, to[3]);
            }
        }
    }

    // Groups 4 H to 4 H + 3. Of the 16 values of the offsets' MMA lane t has those of groups 2 t and 2 t + 1, of rows g and g + 8;
    // the others are 0, on both sides, because what is not there yet could be infinite.
    template <int H>
    __device__ __forceinline__ void add_half(float (&acc)[WN][4], const W& w, int c0, int g, int t) const {
        if (APART) {
            const float2 offset = w.offset();
            const bool here = t >> 1 == H;
            int a[4] = {0, 0, 0, 0};
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float m = -UNIT * (r ? offset.y : offset.x);
                const __half2 two = __floats2half2_rn(m * (float)w.offset_of(r, 2 * t), m * (float)w.offset_of(r, 2 * t + 1));
                if (here) a[r] = *reinterpret_cast<const int*>(&two);
            }
#pragma unroll
            for (int i = 0; i < WN; ++i) mmq::mma_f16(acc[i], a, here ? reinterpret_cast<const int*>(means[c0 + 8 * i + g])[t] : 0, 0);
        }
        add<4 * H>(acc, w, c0, g, t);
        add<4 * H + 1>(acc, w, c0, g, t);
        add<4 * H + 2>(acc, w, c0, g, t);
        add<4 * H + 3>(acc, w, c0, g, t);
    }
#endif
};

template <int FM, int BN>
__device__ __forceinline__ void many(const mmq::Parts& parts, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, int T, int whole,
                                     int slices, int kslice, float* __restrict__ part_y) {
#if __CUDA_ARCH__ >= 800
    using W = Woven<FM>;
    using S = Tile<FM, BN>;
    constexpr int BM = S::BM, WN = S::WN;
    __shared__ __align__(16) S st;
    fill<W>(st.table);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
    const int r0 = warp % 8 * 16, c0 = warp / 8 * 8 * WN;  // the warp's first row and token in the tile
    const int cut = (int)blockIdx.x - whole, slice = cut < 0 ? 0 : cut % slices;
    int tile = cut < 0 ? blockIdx.x : whole + cut / slices;
    const int m = parts.find(tile), N = parts.of(m, &mmq::Part::n), ldy = parts.of(m, &mmq::Part::ldy);
    float* __restrict__ y = parts.of(m, &mmq::Part::y);
    const int across = (T + BN - 1) / BN, row0 = tile / across * BM + r0, first = tile % across * BN, B = K / 256;
    const uint8_t* w = parts.of(m, &mmq::Part::w) + (size_t)(row0 / 16) * B * W::BYTES;
    const bool rows = row0 < N;
    float acc[WN][4];
#pragma unroll
    for (int i = 0; i < WN; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    int b = slice * kslice / 256;
    const int end = (cut < 0 ? K : min(K, (slice + 1) * kslice)) / 256;
    W now, next;
    if (rows && b < end) now.load(w + (size_t)b * W::BYTES, lane);
    if (b < end) st.put(xq, xd, K, first, T - 1, b, 0);
    __syncthreads();
#pragma unroll 1
    for (; b < end; ++b) {
        st.put(xq, xd, K, first, T - 1, b, 1);
        if (rows) {
            if (b + 1 < end) next.load(w + (size_t)(b + 1) * W::BYTES, lane);
            now.open(t);
            st.template add_half<0>(acc, now, c0, g, t);
        }
        __syncthreads();
        if (b + 1 < end) st.put(xq, xd, K, first, T - 1, b + 1, 0);
        if (rows) st.template add_half<1>(acc, now, c0, g, t);
        now = next;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < WN; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c = c0 + 8 * i + 2 * t + (e & 1), n = g + 8 * (e >> 1);
            if (cut >= 0) part_y[((size_t)cut * BN + c) * BM + r0 + n] = acc[i][e];
            else if (row0 + n < N && first + c < T) y[(size_t)(first + c) * ldy + row0 + n] = acc[i][e];
        }
#endif
}

}  // namespace woven

#define BT_WOVEN(FM) \
    BT_KERNEL void __launch_bounds__(256) bt_weave_##FM(const uint8_t* __restrict__ from, uint8_t* __restrict__ to, int n, int K) { \
        woven::weave<FM>(from, to, n, K); \
    } \
    BT_KERNEL void __launch_bounds__(256) \
        bt_wv_##FM(mmq::Parts parts, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, int T, int S) { \
        __shared__ uint32_t table[woven::Woven<FM>::TABLE ? woven::Woven<FM>::TABLE : 1]; \
        __shared__ float sums[8][128]; \
        woven::few<FM>(parts, K, xq, xd, T, S, table, sums); \
    } \
    BT_WOVEN_MANY(FM, 32) BT_WOVEN_MANY(FM, 64) BT_WOVEN_MANY(FM, 128)
#define BT_WOVEN_MANY(FM, BN) \
    BT_KERNEL void __launch_bounds__(woven::threads(BN)) \
        bt_wm_##FM##_##BN(mmq::Parts parts, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, int T, int whole, int slices, \
                          int kslice, float* __restrict__ part_y) { \
        woven::many<FM, BN>(parts, K, xq, xd, T, whole, slices, kslice, part_y); \
    }
