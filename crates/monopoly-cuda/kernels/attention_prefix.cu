// Prefill attention on the tensor cores for chunks whose tokens all attend to their whole causal prefix (cells
// 0..position), or to the last `window` tokens of it: mp_attn_prefix_HD_G then mp_attn_prefix_combine. HD: the head size,
// G query heads per KV head. Needs sm_80 (f16 m16n8k16 MMA, ldmatrix, cvt.f16x2); the host takes the per-token
// path (mp_attn_split_HD_G) before that, and where a block cannot have the shared memory that heads of 512 need. mp_attn_sets_HD_G is the same for a prompt that is read whole, both ways.
#include "common.cuh"
#include "kv.cuh"

namespace fa {
constexpr int R = 64;    // query rows per block: 64 / G tokens x the G heads of one KV head (rows left over: unused)
constexpr int BC = 16;   // cells per KV tile
__host__ __device__ constexpr int tiles(int HD) { return (R + 2 * BC) * HD; }  // the queries', the keys' and the values'

// [rows][HD] f16 tiles without padding: 16-byte chunk c of row r stored at chunk c ^ (r & 7), so the 8 row
// addresses of an ldmatrix (same logical chunk) fall in 8 different bank groups.
template <int HD>
__device__ __forceinline__ int sw(int row, int col) { return row * HD + ((((col >> 3) ^ (row & 7))) << 3) + (col & 7); }

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    uint32_t r;
#if __CUDA_ARCH__ >= 800
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
#else
    r = 0;
#endif
    return r;
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const uint16_t* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const uint16_t* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// 4 f32 values to 4 f16 at a swizzled tile position (col % 4 == 0)
template <int HD>
__device__ __forceinline__ void st4(uint16_t* tile, int row, int col, float4 v, float s) {
    uint2 u;
    u.x = pack(v.x * s, v.y * s);
    u.y = pack(v.z * s, v.w * s);
    *reinterpret_cast<uint2*>(tile + sw<HD>(row, col)) = u;
}
// channels col .. col + 7 of a cache row into a swizzled f16 tile
template <int HD>
__device__ __forceinline__ void st8(uint16_t* tile, int r, int col, const void* cache, int fmt, size_t row) {
    uint4 u;
    if (fmt == KV_F16) {
        u = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(cache) + row * 2 * HD + 2 * col);
    } else {
        float o[8];
        kv_load<8>(cache, fmt, HD, row, col >> 3, o);
        u = make_uint4(pack(o[0], o[1]), pack(o[2], o[3]), pack(o[4], o[5]), pack(o[6], o[7]));
    }
    *reinterpret_cast<uint4*>(tile + sw<HD>(r, col)) = u;
}
}  // namespace fa

// Grid (token tiles of 64 / G, n_kv, cell chunks), 128 threads (warp w: query rows 16 w .. 16 w + 15). With heads of 512
// it is 256 threads: two warps have the same rows, compute the same scores, and sum half of the channels each. Tokens
// x < T at positions *posp + x; q [T][n_kv G][HD] (f32, roped), kc / vc [cell][n_kv][HD] (cells up to the chunk's last
// position written; wrap: a ring of so many cells). Block (tile, kvh, sp) takes the positions from first + sp CH on, CH of
// them, up to the tile's last position; `first` is the first one that any token of the chunk attends to (prefix_first).
// Per row (token x, head h) part[((x n_head + h) NS + sp)][HD] = sum p v and ml[..] = (max score, sum p)
// with scores in log2 units (q pre-scaled by scale log2 e). Rows whose position is before the chunk keep (-inf, 0).
// CH = 0: as `prefix_width` says, for a pass that is recorded before the position is known.
// ends: [T], for tokens that attend to some after them too, up to this position; it never decreases.
// tiles: fa::tiles(HD) halves of shared memory.
// SETS: the T tokens are a whole prompt, from cell 0 on. Token x attends to the first `shared` cells and to those from
// own[2 x] up to own[2 x + 1], wherever it is itself; there is no window.
__device__ __forceinline__ int prefix_first(int pos, int window) { return window ? max(0, pos - window + 1) : 0; }

// Cells per chunk where NS chunks have to hold everything that T tokens from pos on attend to: `Step::attend_prefix`.
__device__ __forceinline__ int prefix_width(int pos, int T, int window, int NS) {
    const int cells = pos + T - prefix_first(pos, window);
    return max(((cells + NS - 1) / NS + 15) / 16 * 16, 128);
}

template <int HD, int G, bool SETS = false>
__device__ __forceinline__ void attn_pf(uint16_t* tiles, const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, int kf, int vf,
                                        const int* __restrict__ posp, float* __restrict__ part, float* __restrict__ ml, int T, int n_kv,
                                        int NS, int CH, float scale, int window, int wrap, const int* __restrict__ ends,
                                        const int* __restrict__ own = nullptr, int shared = 0) {
    using namespace fa;
    constexpr int TQ = R / G, HALVES = HD > 256 ? 2 : 1, THREADS = 128 * HALVES;
    uint16_t *const sQ = tiles, *const sK = sQ + R * HD, *const sV = sK + BC * HD;
    const int kvh = blockIdx.y, sp = blockIdx.z, tid = threadIdx.x, warp = (tid >> 5) / HALVES, half = (tid >> 5) % HALVES, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int pos0 = *posp, t0 = blockIdx.x * TQ, n_head = n_kv * G;
    const auto until = [&](int x) { return ends ? ends[x] : pos0 + x; };
    const int pmax = SETS ? T - 1 : until(min(t0 + TQ, T) - 1);
    if (CH == 0) CH = prefix_width(pos0, T, window, NS);
    const int c0 = prefix_first(pos0, window) + sp * CH, lo = prefix_first(pos0 + t0, window);
    if (c0 > pmax) return;
    const int c1 = min(c0 + CH, pmax + 1);
    if (c1 <= lo) return;

    const float qs = scale * 1.4426950408889634f;
    for (int i = tid; i < R * HD / 4; i += THREADS) {
        const int r = i / (HD / 4), col = (i % (HD / 4)) * 4;
        const int x = min(t0 + r / G, T - 1), h = kvh * G + r % G;
        st4<HD>(sQ, r, col, *reinterpret_cast<const float4*>(q + ((size_t)x * n_head + h) * HD + col), qs);
    }
    // this thread's rows: 16 warp + g (a) and + 8 (b)
    const int ra = 16 * warp + g, rb = ra + 8;
    const int ta = min(t0 + ra / G, T - 1), tb = min(t0 + rb / G, T - 1);
    const int pa = pos0 + ta, pb = pos0 + tb, ea = until(ta), eb = until(tb);
    const int2 oa = SETS ? reinterpret_cast<const int2*>(own)[pa] : make_int2(0, 0);
    const int2 ob = SETS ? reinterpret_cast<const int2*>(own)[pb] : make_int2(0, 0);
    const auto hidden = [&](int c, int p, int e, int2 o) {
        if (SETS) return c >= shared && (c < o.x || c >= o.y);
        return c > e || (window && c <= p - window);
    };
    constexpr int NV = HD / 8 / HALVES;  // of this warp
    float o[NV][4];
#pragma unroll
    for (int n = 0; n < NV; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;  // l: this thread's columns only, summed at the end

    for (int cb = c0 + max(0, lo - c0) / BC * BC; cb < c1; cb += BC) {
        __syncthreads();
        // the KV tile: 16 cells x HD / 8 chunks of 8 channels of K and of V; cells past the last
        // position repeat it. f16 caches copy straight in.
#pragma unroll
        for (int u = 0; u < HD / 64 / HALVES; ++u) {
            const int i = tid + THREADS * u, r = i / (HD / 8), col = i % (HD / 8) * 8;
            const size_t row = (size_t)ring_cell(min(cb + r, pmax), wrap) * n_kv + kvh;
            st8<HD>(sK, r, col, kc, kf, row);
            st8<HD>(sV, r, col, vc, vf, row);
        }
        __syncthreads();
        // S = Q K^T: 16 rows x 16 cells (two n-tiles) per warp
        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            uint32_t a[4], b[4];
            ldsm4(a, sQ + sw<HD>(16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4)));
            ldsm4(b, sK + sw<HD>((lane & 7) + 8 * (lane >> 4), 16 * kk + 8 * ((lane >> 3) & 1)));
            mma(s[0], a, b[0], b[1]);
            mma(s[1], a, b[2], b[3]);
        }
        // mask, online softmax (log2 units); the row max over the quad sharing the row
        float xa = -INFINITY, xb = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int c = cb + 8 * j + 2 * t4 + e;
                if (hidden(c, pa, ea, oa)) s[j][e] = -INFINITY;
                if (hidden(c, pb, eb, ob)) s[j][2 + e] = -INFINITY;
                xa = fmaxf(xa, s[j][e]);
                xb = fmaxf(xb, s[j][2 + e]);
            }
        }
        xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 1));
        xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 2));
        xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 1));
        xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 2));
        const float na = fmaxf(ma, xa), nb = fmaxf(mb, xb);
        // a row with no cell yet keeps max -inf: offsets 0 there (its p are all exp2(-inf) = 0)
        const float ba = na == -INFINITY ? 0.0f : na, bb = nb == -INFINITY ? 0.0f : nb;
        const float fa_ = exp2f(ma - ba), fb = exp2f(mb - bb);
        ma = na, mb = nb;
        float p[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            p[j][0] = exp2f(s[j][0] - ba), p[j][1] = exp2f(s[j][1] - ba);
            p[j][2] = exp2f(s[j][2] - bb), p[j][3] = exp2f(s[j][3] - bb);
        }
        la = la * fa_ + (p[0][0] + p[0][1]) + (p[1][0] + p[1][1]);
        lb = lb * fb + (p[0][2] + p[0][3]) + (p[1][2] + p[1][3]);
#pragma unroll
        for (int n = 0; n < NV; ++n) o[n][0] *= fa_, o[n][1] *= fa_, o[n][2] *= fb, o[n][3] *= fb;
        // O += P V: P (16 rows x 16 cells) as the A fragment straight from the S layout
        const uint32_t pa4[4] = {pack(p[0][0], p[0][1]), pack(p[0][2], p[0][3]), pack(p[1][0], p[1][1]), pack(p[1][2], p[1][3])};
#pragma unroll
        for (int n2 = 0; n2 < NV / 2; ++n2) {
            uint32_t b[4];
            ldsm4t(b, sV + sw<HD>((lane & 7) + 8 * ((lane >> 3) & 1), 16 * n2 + 8 * (lane >> 4) + half * 8 * NV));
            mma(o[2 * n2], pa4, b[0], b[1]);
            mma(o[2 * n2 + 1], pa4, b[2], b[3]);
        }
    }
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1);
    lb += __shfl_xor_sync(0xffffffffu, lb, 2);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const int r = hf ? rb : ra, x = t0 + r / G;
        if (x >= T || r >= TQ * G) continue;
        const size_t idx = ((size_t)x * n_head + kvh * G + r % G) * NS + sp;
        float* po = part + idx * HD + half * 8 * NV + 2 * t4;
#pragma unroll
        for (int n = 0; n < NV; ++n) *reinterpret_cast<float2*>(po + 8 * n) = make_float2(o[n][2 * hf], o[n][2 * hf + 1]);
        if (t4 == 0 && half == 0) ml[2 * idx] = hf ? mb : ma, ml[2 * idx + 1] = hf ? lb : la;
    }
}

#define MP_ATTN_PREFIX(HD, G)                                                                                                              \
    MP_KERNEL void __launch_bounds__(128, 2)                                                                                               \
        mp_attn_prefix_##HD##_##G(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, int kf, int vf,   \
                                  const int* __restrict__ posp, float* __restrict__ part, float* __restrict__ ml, int T, int n_kv,         \
                                  int NS, int CH, float scale, int window, int wrap, const int* __restrict__ ends) {                       \
        __shared__ __align__(16) uint16_t tiles[fa::tiles(HD)];                                                                            \
        attn_pf<HD, G>(tiles, q, kc, vc, kf, vf, posp, part, ml, T, n_kv, NS, CH, scale, window, wrap, ends);                              \
    }
MP_ATTN_PREFIX(256, 1)
MP_ATTN_PREFIX(256, 2)
MP_ATTN_PREFIX(256, 4)
MP_ATTN_PREFIX(256, 6)
MP_ATTN_PREFIX(256, 8)
MP_ATTN_PREFIX(256, 16)
MP_ATTN_PREFIX(128, 1)
MP_ATTN_PREFIX(128, 2)
MP_ATTN_PREFIX(128, 4)
MP_ATTN_PREFIX(128, 8)
MP_ATTN_PREFIX(128, 16)
MP_ATTN_PREFIX(64, 1)
MP_ATTN_PREFIX(64, 2)
MP_ATTN_PREFIX(64, 4)
MP_ATTN_PREFIX(64, 8)

// More than a block may have without asking: the launch says how much, as in `Heads::shared`.
#define MP_ATTN_PREFIX_WIDE(HD, G)                                                                                                         \
    MP_KERNEL void __launch_bounds__(256, 1)                                                                                               \
        mp_attn_prefix_##HD##_##G(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, int kf, int vf,   \
                                  const int* __restrict__ posp, float* __restrict__ part, float* __restrict__ ml, int T, int n_kv,         \
                                  int NS, int CH, float scale, int window, int wrap, const int* __restrict__ ends) {                       \
        extern __shared__ __align__(16) uint16_t tiles[];                                                                                  \
        attn_pf<HD, G>(tiles, q, kc, vc, kf, vf, posp, part, ml, T, n_kv, NS, CH, scale, window, wrap, ends);                              \
    }
MP_ATTN_PREFIX_WIDE(512, 1)
MP_ATTN_PREFIX_WIDE(512, 2)
MP_ATTN_PREFIX_WIDE(512, 4)
MP_ATTN_PREFIX_WIDE(512, 8)
MP_ATTN_PREFIX_WIDE(512, 16)

#define MP_ATTN_SETS(HD, G)                                                                                                     \
    MP_KERNEL void __launch_bounds__(128, 2)                                                                                \
        mp_attn_sets_##HD##_##G(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, int kf, int vf, \
                                const int* __restrict__ posp, float* __restrict__ part, float* __restrict__ ml, int T, int n_kv, \
                                int NS, int CH, float scale, const int* __restrict__ own, int shared) {                     \
        __shared__ __align__(16) uint16_t tiles[fa::tiles(HD)];                                                             \
        attn_pf<HD, G, true>(tiles, q, kc, vc, kf, vf, posp, part, ml, T, n_kv, NS, CH, scale, 0, 0, nullptr, own, shared); \
    }
MP_ATTN_SETS(64, 1)
MP_ATTN_SETS(64, 2)
MP_ATTN_SETS(64, 4)
MP_ATTN_SETS(64, 8)
MP_ATTN_SETS(128, 1)
MP_ATTN_SETS(128, 2)
MP_ATTN_SETS(128, 4)
MP_ATTN_SETS(128, 8)

// Grid (n_head, T), hd threads: token z (position *posp + z) merges its chunks of mp_attn_prefix_HD_G, or with `sets` all
// chunks of mp_attn_sets_HD_G:
// out[z][h] = attention * sigmoid(gate), if there is one: gate + z g_row + h g_head, and g_value
// values on for each of a head's.
MP_KERNEL void mp_attn_prefix_combine(const float* __restrict__ part, const float* __restrict__ ml, const float* __restrict__ gate, int g_row,
                                      int g_head, int g_value, float* __restrict__ out, const int* __restrict__ posp, int n_head, int NS, int CH, int hd,
                                      int window, int sets, const int* __restrict__ ends) {
    const int h = blockIdx.x, z = blockIdx.y, i = threadIdx.x;
    if (CH == 0) CH = prefix_width(*posp, gridDim.y, window, NS);
    const int first = prefix_first(*posp, window), pos = sets ? gridDim.y - 1 : *posp + z;
    const int s0 = (prefix_first(pos, window) - first) / CH, s1 = ((ends ? ends[z] : pos) - first) / CH;
    const size_t o0 = ((size_t)z * n_head + h) * NS;
    float M = -INFINITY;
    for (int sp = s0; sp <= s1; ++sp) M = fmaxf(M, ml[2 * (o0 + sp)]);
    float a = 0.0f, L = 0.0f;
    for (int sp = s0; sp <= s1; ++sp) {
        const float w = exp2f(ml[2 * (o0 + sp)] - M);
        L += w * ml[2 * (o0 + sp) + 1];
        a += w * part[(o0 + sp) * hd + i];
    }
    const float v = a / L;
    out[((size_t)z * n_head + h) * hd + i] = gate ? v / (1.0f + expf(-gate[(size_t)z * g_row + (size_t)h * g_head + i * g_value])) : v;
}
