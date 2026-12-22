// Attention of each token over its own list of cells, split into chunks of cells: qw_attn_prep, qw_attn_split_G, then
// qw_attn_combine. Head size 256, G query heads per KV head (whose keys and values are read once for all G).
#include "kv.cuh"
#include "rope.cuh"

// qw_attn_prep over T tokens: grid (n_head + n_kv, T), hd threads; token y at position *posp + y. qg [T][n_head 2
// hd], kin / vin [T][n_kv hd], qo [T][n_head hd].
// (token y: rotated at position pos, stored at cell `cell`)
__device__ __forceinline__ void attn_prep_row(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin,
                                              const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ qo, void* __restrict__ kc,
                                              void* __restrict__ vc, int kf, int vf, int y, int pos, int cell, int n_head, int n_kv, int hd, int n_rot,
                                              const float* __restrict__ freq, float eps) {
    extern __shared__ float tb[];
    const int b = blockIdx.x, i = threadIdx.x;
    const bool isq = b < n_head;
    const int kvh = b - n_head;
    const float x = isq ? qg[((size_t)y * n_head + b) * 2 * hd + i] : kin[((size_t)y * n_kv + kvh) * hd + i];
    const float ss = block_sum(x * x);
    tb[i] = x / sqrtf(ss / hd + eps) * (isq ? qn[i] : kn[i]);
    __syncthreads();
    const float r = rope_at(tb, i, pos, n_rot, freq);
    if (isq) {
        qo[((size_t)y * n_head + b) * hd + i] = r;
    } else {
        const size_t row = (size_t)cell * n_kv + kvh;
        kv_store(kc, kf, row, i, r);
        kv_store(vc, vf, row, i, vin[((size_t)y * n_kv + kvh) * hd + i]);
    }
}

MP_KERNEL void qw_attn_prep(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ qn,
                              const float* __restrict__ kn, float* __restrict__ qo, void* __restrict__ kc, void* __restrict__ vc, int kf, int vf,
                              const int* __restrict__ posp, int n_head, int n_kv, int hd, int n_rot, const float* __restrict__ freq, float eps, int wrap) {
    const int pos = *posp + blockIdx.y;
    attn_prep_row(qg, kin, vin, qn, kn, qo, kc, vc, kf, vf, blockIdx.y, pos, ring_cell(pos, wrap), n_head, n_kv, hd, n_rot, freq, eps);
}

// Chunks in use for T cells: at least 32 cells each (4 per warp), at most the NS of the grid.
__device__ __forceinline__ int attn_chunks(int T, int NS) { return max(1, min(NS, (T + 15) / 16)); }

// The cells of tokens that attend to everything up to themselves, for qw_attn_split_G without a list: spans [T][2] =
// how many, and the first one. The tokens are at *posp and on, or those of rt (as in delta.cu; ctx cells per stream).
MP_KERNEL void qw_attn_spans(const int* __restrict__ posp, const int* __restrict__ rt, int ctx, int T, int* __restrict__ spans) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    spans[2 * t] = (rt ? rt[2 * t + 1] : *posp + t) + 1;
    spans[2 * t + 1] = rt ? rt[2 * t] * ctx : 0;
}

// Grid (n_kv, NS, tokens), 256 threads. Token z attends to the n_cells[z] cells listed at cells + z cstride, or
// without a list to n_cells[2 z] cells from n_cells[2 z + 1] on. Block (kvh, sp) takes the sp-th of attn_chunks equal
// chunks of them (blocks past the chunks in use exit); warp w every 8th cell of it, lane the dims 8 lane .. 8 lane + 7. Online
// softmax per warp, merged over the warps: per query head g, part[(kvh NS + sp) G + g][256] = sum p v and
// ml[..] = (max score, sum p) relative to that max (-inf, 0 for an empty chunk).
template <int G>
__device__ __forceinline__ void attn_split(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, int kf, int vf,
                                           const int* __restrict__ cells, const int* __restrict__ n_cells, float* __restrict__ part,
                                           float* __restrict__ ml, int n_kv, float scale, int cstride) {
    constexpr int HD = 256;
    const int kvh = blockIdx.x, sp = blockIdx.y, NS = gridDim.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, z = blockIdx.z;
    // batched (grid z = tokens): token z's query, cell list and partials
    q += (size_t)z * n_kv * G * HD;
    part += (size_t)z * n_kv * NS * G * HD;
    ml += (size_t)z * n_kv * NS * G * 2;
    if (cells) cells += (size_t)z * cstride;
    const int T = n_cells[cells ? z : 2 * z], first = cells ? 0 : n_cells[2 * z + 1];
    const int nc = attn_chunks(T, NS);
    if (sp >= nc) return;
    const int chunk = (T + nc - 1) / nc, t0 = sp * chunk, t1 = min(T, t0 + chunk);
    float qr[G][8], acc[G][8], m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* qp = reinterpret_cast<const float4*>(q + (size_t)(kvh * G + g) * HD + lane * 8);
        const float4 a = qp[0], b = qp[1];
        qr[g][0] = a.x, qr[g][1] = a.y, qr[g][2] = a.z, qr[g][3] = a.w, qr[g][4] = b.x, qr[g][5] = b.y, qr[g][6] = b.z, qr[g][7] = b.w;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][j] = 0.0f;
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }
    // two cells per step (their loads in flight together); t1 - t0 is padded by a masked cell when odd
    for (int t = t0 + w; t < t1; t += 16) {
        const bool two = t + 8 < t1;
        const size_t c = (size_t)(cells ? cells[t] : first + t) * n_kv + kvh;
        const size_t c2 = two ? (size_t)(cells ? cells[t + 8] : first + t + 8) * n_kv + kvh : c;
        float k[2][8], v[2][8];
        kv_load8(kc, kf, c, lane, k[0]);
        kv_load8(kc, kf, c2, lane, k[1]);
        kv_load8(vc, vf, c, lane, v[0]);
        kv_load8(vc, vf, c2, lane, v[1]);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u == 1 && !two) break;
            float d[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                d[g] = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) d[g] += qr[g][j] * k[u][j];
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float s = warp_sum(d[g]) * scale;  // every lane gets the sum
                const float mn = fmaxf(m[g], s), corr = expf(m[g] - mn), p = expf(s - mn);
                l[g] = l[g] * corr + p;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[g][j] = acc[g][j] * corr + p * v[u][j];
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
        for (int j = 0; j < 8; ++j) buf[w][lane * 8 + j] = acc[g][j] * f;
        __syncthreads();
        float s = 0.0f, L = 0.0f;
        for (int u = 0; u < 8; ++u) {
            s += buf[u][i];
            if (sm[u][g] != -INFINITY) L += sl[u][g] * expf(sm[u][g] - M);
        }
        const size_t o = (size_t)(kvh * NS + sp) * G + g;
        part[o * HD + i] = s;
        if (i == 0) ml[2 * o] = M, ml[2 * o + 1] = L;
        __syncthreads();
    }
}

#define QW_ATTN_SPLIT(G)                                                                                               \
    MP_KERNEL void __launch_bounds__(256)                                                                              \
        qw_attn_split_##G(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, int kf, int vf, \
                          const int* __restrict__ cells, const int* __restrict__ n_cells, float* __restrict__ part,     \
                          float* __restrict__ ml, int n_kv, float scale, int cstride) {                                 \
        attn_split<G>(q, kc, vc, kf, vf, cells, n_cells, part, ml, n_kv, scale, cstride);                               \
    }
QW_ATTN_SPLIT(1)
QW_ATTN_SPLIT(2)
QW_ATTN_SPLIT(4)
QW_ATTN_SPLIT(6)
QW_ATTN_SPLIT(8)

// Grid (n_head, tokens), hd threads (token y's partials, gate and output; cells as in qw_attn_split_G): merges the partials of head h (the chunks in use for its cells;
// at most 64), out[h] = attention * sigmoid(gate[h]) (gate from qg).
MP_KERNEL void qw_attn_combine(const float* __restrict__ part, const float* __restrict__ ml, const float* __restrict__ qg, float* __restrict__ out,
                               int n_head, int n_kv, int NS, int hd, const int* __restrict__ cells, const int* __restrict__ n_cells) {
    const int h = blockIdx.x, G = n_head / n_kv, kvh = h / G, g = h % G, i = threadIdx.x, z = blockIdx.y;
    part += (size_t)z * n_head * NS * hd;
    ml += (size_t)z * n_head * NS * 2;
    qg += (size_t)z * 2 * n_head * hd;
    out += (size_t)z * n_head * hd;
    const int nc = attn_chunks(n_cells[cells ? z : 2 * z], NS);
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
    const float gt = qg[(size_t)h * 2 * hd + hd + i];
    out[h * hd + i] = a / Ls / (1.0f + expf(-gt));
}

// qw_attn_prep with a stream and a position per row (rt, as in delta.cu). Each stream has ctx cells of the cache and
// fstride floats of the rope tables.
MP_KERNEL void qw_attn_prep_rows(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ qn,
                                const float* __restrict__ kn, float* __restrict__ qo, void* __restrict__ kc, void* __restrict__ vc, int kf, int vf,
                                const int* __restrict__ rt, int ctx, int n_head, int n_kv, int hd, int n_rot, const float* __restrict__ freq, int fstride,
                                float eps) {
    const int y = blockIdx.y, s = rt[2 * y], pos = rt[2 * y + 1];
    attn_prep_row(qg, kin, vin, qn, kn, qo, kc, vc, kf, vf, y, pos, s * ctx + pos, n_head, n_kv, hd, n_rot, freq + (size_t)s * fstride, eps);
}
