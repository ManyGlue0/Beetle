// Attention of each token over its own cells, split into chunks of cells: bt_attn_prep, bt_attn_split_HD_G, then
// bt_attn_combine. HD: the head size; G query heads per KV head (whose keys and values are read once for all G).
#include "kv.cuh"
#include "rope.cuh"

// Grid (n_head + n_kv, T), hd threads: the queries of token y, [T][n_head][hd], and its keys and values in the cache,
// normed and rotated. Token y is the one at position *posp + y, or with a table rt, [T][2], of stream rt[2 y] at
// position rt[2 y + 1]; each stream has ctx cells of the cache and fstride floats of the rope tables. Query head h of
// token y is at q + y q_row + h q_head; kin / vin [T][n_kv hd]. Without qn and kn there is no norm; unit_v: a head's
// values are divided by their root mean square.
BT_KERNEL void bt_attn_prep(const float* __restrict__ q, int q_row, int q_head, const float* __restrict__ kin, const float* __restrict__ vin,
                            const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ qo, void* __restrict__ kc,
                            void* __restrict__ vc, int kf, int vf, const int* __restrict__ posp, const int* __restrict__ rt, int ctx, int wrap,
                            int n_head, int n_kv, int hd, int n_rot, const float* __restrict__ freq, int fstride, float eps, int unit_v) {
    extern __shared__ float tb[];
    const int b = blockIdx.x, y = blockIdx.y, i = threadIdx.x;
    const int s = rt ? rt[2 * y] : 0, pos = rt ? rt[2 * y + 1] : *posp + y;
    const bool isq = b < n_head;
    const int kvh = b - n_head;
    const float x = isq ? q[(size_t)y * q_row + (size_t)b * q_head + i] : kin[((size_t)y * n_kv + kvh) * hd + i];
    const float* w = isq ? qn : kn;
    const float ss = block_sum(x * x);
    tb[i] = w ? x / sqrtf(ss / hd + eps) * w[i] : x;
    __syncthreads();
    const float r = rope_at(tb, i, pos, n_rot, freq + (size_t)s * fstride);
    if (isq) {
        qo[((size_t)y * n_head + b) * hd + i] = r;
    } else {
        const size_t row = ((size_t)s * ctx + ring_cell(pos, wrap)) * n_kv + kvh;
        kv_store(kc, kf, hd, row, i, r);
        float v = vin[((size_t)y * n_kv + kvh) * hd + i];
        if (unit_v) v /= sqrtf(block_sum(v * v) / hd + eps);
        kv_store(vc, vf, hd, row, i, v);
    }
}

// Chunks in use for T cells: at least 32 cells each (4 per warp), at most the NS of the grid.
__device__ __forceinline__ int attn_chunks(int T, int NS) { return max(1, min(NS, (T + 15) / 16)); }

// The cells of tokens that attend to everything up to themselves, or to the last `window` tokens, for
// bt_attn_split_HD_G without a list: spans [T][4] = how many, the first one, and the stream's first cell. The tokens are
// at *posp and on, or those of rt. wrap: the cells are a ring of so many. block: they see those after them too. With
// ends, [T], token t sees those after it up to position ends[t].
BT_KERNEL void bt_attn_spans(const int* __restrict__ posp, const int* __restrict__ rt, int ctx, int window, int wrap, int T,
                             int block, const int* __restrict__ ends, int* __restrict__ spans) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const int n = (rt ? rt[2 * t + 1] : *posp + t) + 1, count = window ? min(n, window) : n;
    spans[4 * t] = count + (ends ? ends[t] + 1 - n : block ? T - 1 - t : 0);
    spans[4 * t + 1] = ring_cell(n - count, wrap);
    spans[4 * t + 2] = rt ? rt[2 * t] * ctx : 0;
}

// Grid (n_kv S, NS, tokens), 256 threads. Token z attends to the n_cells[z] cells listed at cells + z cstride, or
// without a list to those of row z of spans, which is n_cells then. Block (kvh, sp) takes the sp-th of attn_chunks equal
// chunks of them (blocks past the chunks in use exit); warp w every 8th cell of it, lane J = HD / 32 dims. Online
// softmax per warp, merged over the warps: per query head g, part[(kvh NS + sp) G + g][HD] = sum p v and
// ml[..] = (max score, sum p) relative to that max (-inf, 0 for an empty chunk). For wide heads there are not enough
// registers for all of a KV head's query heads: S blocks take G / S of them each.
template <int HD, int ALL, int S = 1>
__device__ __forceinline__ void attn_split(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, int kf, int vf,
                                           const int* __restrict__ cells, const int* __restrict__ n_cells, float* __restrict__ part,
                                           float* __restrict__ ml, int n_kv, float scale, int cstride, int wrap) {
    constexpr int J = HD / 32, G = ALL / S;
    const int kvh = blockIdx.x / S, some = blockIdx.x % S * G, sp = blockIdx.y, NS = gridDim.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, z = blockIdx.z;
    // batched (grid z = tokens): token z's query, cell list and partials
    q += (size_t)z * n_kv * ALL * HD;
    part += (size_t)z * n_kv * NS * ALL * HD;
    ml += (size_t)z * n_kv * NS * ALL * 2;
    if (cells) cells += (size_t)z * cstride;
    const int T = n_cells[cells ? z : 4 * z], first = cells ? 0 : n_cells[4 * z + 1], base = cells ? 0 : n_cells[4 * z + 2];
    const auto cell = [&](int t) -> size_t {
        if (cells) return cells[t];
        const int c = first + t;
        return (size_t)base + (wrap && c >= wrap ? c - wrap : c);
    };
    const int nc = attn_chunks(T, NS);
    if (sp >= nc) return;
    const int chunk = (T + nc - 1) / nc, t0 = sp * chunk, t1 = min(T, t0 + chunk);
    float qr[G][J], acc[G][J], m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int j = 0; j < J; ++j) qr[g][j] = q[(size_t)(kvh * ALL + some + g) * HD + lane * J + j], acc[g][j] = 0.0f;
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }
    // two cells per step (their loads in flight together); t1 - t0 is padded by a masked cell when odd
    for (int t = t0 + w; t < t1; t += 16) {
        const bool two = t + 8 < t1;
        const size_t c = cell(t) * n_kv + kvh;
        const size_t c2 = two ? cell(t + 8) * n_kv + kvh : c;
        float k[2][J], v[2][J];
        kv_load<J>(kc, kf, HD, c, lane, k[0]);
        kv_load<J>(kc, kf, HD, c2, lane, k[1]);
        kv_load<J>(vc, vf, HD, c, lane, v[0]);
        kv_load<J>(vc, vf, HD, c2, lane, v[1]);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u == 1 && !two) break;
            float d[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                d[g] = 0.0f;
#pragma unroll
                for (int j = 0; j < J; ++j) d[g] += qr[g][j] * k[u][j];
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float s = warp_sum(d[g]) * scale;  // every lane gets the sum
                const float mn = fmaxf(m[g], s), corr = expf(m[g] - mn), p = expf(s - mn);
                l[g] = l[g] * corr + p;
#pragma unroll
                for (int j = 0; j < J; ++j) acc[g][j] = acc[g][j] * corr + p * v[u][j];
                m[g] = mn;
            }
        }
    }
    __shared__ float sm[8][G], sl[8][G], buf[8][HD];
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) sm[w][g] = m[g], sl[w][g] = l[g];
    }
    __syncthreads();
    const int i = threadIdx.x;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = -INFINITY;
        for (int u = 0; u < 8; ++u) M = fmaxf(M, sm[u][g]);
        const float f = m[g] == -INFINITY ? 0.0f : expf(m[g] - M);
#pragma unroll
        for (int j = 0; j < J; ++j) buf[w][lane * J + j] = acc[g][j] * f;
        __syncthreads();
        const size_t o = (size_t)(kvh * NS + sp) * ALL + some + g;
#pragma unroll
        for (int d = i; d < HD; d += 256) {
            float s = 0.0f;
            for (int u = 0; u < 8; ++u) s += buf[u][d];
            part[o * HD + d] = s;
        }
        float L = 0.0f;
        for (int u = 0; u < 8; ++u)
            if (sm[u][g] != -INFINITY) L += sl[u][g] * expf(sm[u][g] - M);
        if (i == 0) ml[2 * o] = M, ml[2 * o + 1] = L;
        __syncthreads();
    }
}

#define BT_ATTN_SPLIT(HD, G) BT_ATTN_SPLIT_BY(HD, G, 1)
#define BT_ATTN_SPLIT_BY(HD, G, S)                                                                                     \
    BT_KERNEL void __launch_bounds__(256)                                                                              \
        bt_attn_split_##HD##_##G(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, int kf, int vf, \
                                 const int* __restrict__ cells, const int* __restrict__ n_cells, float* __restrict__ part, \
                                 float* __restrict__ ml, int n_kv, float scale, int cstride, int wrap) {                \
        attn_split<HD, G, S>(q, kc, vc, kf, vf, cells, n_cells, part, ml, n_kv, scale, cstride, wrap);                     \
    }
// as in `Heads::check`, and S as in `Heads::split`
BT_ATTN_SPLIT(512, 1)
BT_ATTN_SPLIT(512, 2)
BT_ATTN_SPLIT(512, 4)
BT_ATTN_SPLIT_BY(512, 8, 2)
BT_ATTN_SPLIT_BY(512, 16, 4)
BT_ATTN_SPLIT(256, 1)
BT_ATTN_SPLIT(256, 2)
BT_ATTN_SPLIT(256, 4)
BT_ATTN_SPLIT(256, 6)
BT_ATTN_SPLIT(256, 8)
BT_ATTN_SPLIT_BY(256, 16, 2)
BT_ATTN_SPLIT(128, 1)
BT_ATTN_SPLIT(128, 2)
BT_ATTN_SPLIT(128, 4)
BT_ATTN_SPLIT(128, 8)
BT_ATTN_SPLIT(128, 16)
BT_ATTN_SPLIT(64, 1)
BT_ATTN_SPLIT(64, 2)
BT_ATTN_SPLIT(64, 4)
BT_ATTN_SPLIT(64, 8)

// Grid (n_head, tokens), hd threads: merges the partials of head h of token z (the chunks in use for its cells, at most
// 64; cells and n_cells as in bt_attn_split_HD_G), out[h] = attention * sigmoid(gate), if there is one: gate + z g_row +
// h g_head, and g_value values on for each of a head's.
BT_KERNEL void bt_attn_combine(const float* __restrict__ part, const float* __restrict__ ml, const float* __restrict__ gate, int g_row, int g_head, int g_value,
                               float* __restrict__ out, int n_head, int n_kv, int NS, int hd, const int* __restrict__ cells,
                               const int* __restrict__ n_cells) {
    const int h = blockIdx.x, G = n_head / n_kv, kvh = h / G, g = h % G, i = threadIdx.x, z = blockIdx.y;
    part += (size_t)z * n_head * NS * hd;
    ml += (size_t)z * n_head * NS * 2;
    out += (size_t)z * n_head * hd;
    const int nc = attn_chunks(n_cells[cells ? z : 4 * z], NS);
    const size_t o0 = (size_t)kvh * NS * G + g;  // partial of chunk sp: o0 + sp G
    // chunk weights exp(max_sp - max) in parallel (thread sp), their sum L
    __shared__ float wsp[64];
    __shared__ float Ls;
    if (i < 32) {
        float ms[2], M = -INFINITY;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int sp = i + 32 * u;
            ms[u] = sp < nc ? ml[2 * (o0 + (size_t)sp * G)] : -INFINITY;
            M = fmaxf(M, ms[u]);
        }
        M = warp_max(M);
        float L = 0.0f;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int sp = i + 32 * u;
            const float f = ms[u] == -INFINITY ? 0.0f : expf(ms[u] - M);
            if (sp < 64) wsp[sp] = f;
            if (sp < nc) L += f * ml[2 * (o0 + (size_t)sp * G) + 1];
        }
        L = warp_sum(L);
        if (i == 0) Ls = L;
    }
    __syncthreads();
    float a = 0.0f;
#pragma unroll 16
    for (int sp = 0; sp < nc; ++sp) a += part[(o0 + (size_t)sp * G) * hd + i] * wsp[sp];
    const float v = a / Ls;
    out[h * hd + i] = gate ? v / (1.0f + expf(-gate[(size_t)z * g_row + (size_t)h * g_head + i * g_value])) : v;
}
