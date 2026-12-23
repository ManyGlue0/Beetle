// Which cells a token attends to: the indexer keys pooled per block of cells, the blocks' scores, and the best blocks'
// cells followed by the token's own unfinished block.
#include "kv.cuh"
#include "rope.cuh"

// qw_norm_rope over T tokens: grid (heads, T), hd threads; x / y [T][heads][hd]
BT_KERNEL void qw_norm_rope(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int hd, const int* __restrict__ posp, int n_rot,
                              const float* __restrict__ freq, float eps) {
    extern __shared__ float tb[];
    const int i = threadIdx.x, pos = *posp + blockIdx.y;
    const size_t o = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * hd;
    const float v = x[o + i];
    const float ss = block_sum(v * v);
    tb[i] = v / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    y[o + i] = rope_at(tb, i, pos, n_rot, freq);
}

// Store this cell's raw indexer key (kr -> kraw[pos % bs], a ring of the block's bs keys); when it completes block
// b = pos / bs, pool the block:
// rope(rms(mean of its raw keys) * w, pos of the first cell) -> kpool[b]. One block of hd threads.
BT_KERNEL void qw_idx_step(const float* __restrict__ kr, float* __restrict__ kraw, const float* __restrict__ w, float* __restrict__ kpool,
                                 const int* __restrict__ posp, int bs, int hd, int n_rot, const float* __restrict__ freq, float eps, int wrap) {
    extern __shared__ float t[];
    const int i = threadIdx.x, pos = *posp, b = pos / bs;
    kraw[(size_t)(pos % bs) * hd + i] = kr[i];  // thread i reads back only element i below: no barrier needed
    if ((pos + 1) % bs != 0) return;
    float m = 0.0f;
    for (int j = 0; j < bs; ++j) m += kraw[(size_t)j * hd + i];
    m /= (float)bs;
    const float ss = block_sum(m * m);
    t[i] = m / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    kpool[(size_t)(wrap ? b % (wrap / bs) : b) * hd + i] = rope_at(t, i, b * bs, n_rot, freq);
}

// Every block the T tokens' raw indexer keys kr [T][hd] complete, pooled as qw_idx_step does it (keys of the
// block from before the chunk come from the ring kraw [bs][hd], slot = position % bs): grid T / bs + 1, block i the
// i-th block completed in the batch (if any). Then (qw_idx_store, grid T, hd threads) the last bs keys go into
// the ring.
BT_KERNEL void qw_idx_store(const float* __restrict__ kr, float* __restrict__ kraw, const int* __restrict__ posp, int T, int bs, int hd) {
    const int y = blockIdx.x;
    if (y < T - bs) return;
    kraw[(size_t)((*posp + y) % bs) * hd + threadIdx.x] = kr[(size_t)y * hd + threadIdx.x];
}

BT_KERNEL void qw_idx_pool(const float* __restrict__ kr, const float* __restrict__ kraw, const float* __restrict__ w, float* __restrict__ kpool,
                             const int* __restrict__ posp, int T, int bs, int hd, int n_rot, const float* __restrict__ freq, float eps, int wrap) {
    extern __shared__ float tb[];
    const int p0 = *posp, i = threadIdx.x;
    const int first = (p0 + bs) / bs - 1, last = (p0 + T) / bs - 1;  // blocks whose last cell is in p0 .. p0 + T - 1
    const int b = first + blockIdx.x;
    if (b > last) return;
    float m = 0.0f;
    for (int j = 0; j < bs; ++j) {
        const int p = b * bs + j;
        m += p >= p0 ? kr[(size_t)(p - p0) * hd + i] : kraw[(size_t)(p % bs) * hd + i];
    }
    m /= (float)bs;
    const float ss = block_sum(m * m);
    tb[i] = m / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    kpool[(size_t)(wrap ? b % (wrap / bs) : b) * hd + i] = rope_at(tb, i, b * bs, n_rot, freq);
}

// Block scores: warp per complete block b < nblk = (pos + 1) / bs: sum_h relu(qi[h] . kpool[b]) * scale. The grid
// covers the largest context; warps past nblk exit. With a window (wrap) block lo + j scores to score[j].
__device__ __forceinline__ void idx_score(const float* __restrict__ qi, const float* __restrict__ kpool, float* __restrict__ score, int r, int bs, int n_ih,
                                          int hd, float scale, int wrap = 0) {
    const int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, nblk = (r + 1) / bs;
    const int b = ring_lo(nblk, bs, wrap) + j;
    if (b >= nblk) return;
    const float* k = kpool + (size_t)(wrap ? b % (wrap / bs) : b) * hd;
    float tot = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        float d = 0.0f;
        for (int i = lane; i < hd; i += 32) d += qi[h * hd + i] * k[i];
        tot += fmaxf(warp_sum(d), 0.0f);
    }
    if (lane == 0) score[j] = tot * scale;
}

// Batched: grid (blocks / 8, T), token y at position *posp + y0 + y with its query qi + y n_ih hd and scores at
// score + y ld (a slice of the chunk's rows from row y0).
BT_KERNEL void qw_idx_score(const float* __restrict__ qi, const float* __restrict__ kpool, float* __restrict__ score, const int* __restrict__ posp, int bs,
                              int n_ih, int hd, float scale, int ld, int y0, int wrap) {
    const int y = blockIdx.y;
    idx_score(qi + (size_t)y * n_ih * hd, kpool, score + (size_t)y * ld, *posp + y0 + y, bs, n_ih, hd, scale, wrap);
}

// Exclusive prefix sum of v over the block (blockDim.x a multiple of 32); `total` gets the sum. sh: 32 ints of shared
// memory, free again on return.
__device__ __forceinline__ int block_scan_excl(int v, int* sh, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = lane < nw ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        sh[lane] = t;
    }
    __syncthreads();
    total = sh[nw - 1];
    const int r = x - v + (w > 0 ? sh[w - 1] : 0);
    __syncthreads();
    return r;
}

// The cells token r = *posp attends to: with at most `topb` complete blocks (nblk = (r + 1) / bs) every cell 0..r;
// past that, the cells of its top `topb` complete blocks by score (scores >= 0) in block order, plus its tail (cells
// bs * nblk .. r). One block of 1024 threads; writes cells[] and *n_cells. The topb-th largest score is found by a
// radix select on the float bits (non-negative floats order as their bits), 8 bits per pass; ties at it are taken in
// block order until topb blocks are picked.
__device__ __forceinline__ void qsa_select(const float* __restrict__ score, int r, int topb, int bs, int* __restrict__ cells, int* __restrict__ n_cells,
                                           int off = 0, int wrap = 0) {
    __shared__ int hist[256], sh[32], sel_d, sel_k;
    // with a window (wrap): the blocks from lo on, their scores from score[0], their cells in the ring
    const int tail0 = (r + 1) / bs * bs, lo = ring_lo((r + 1) / bs, bs, wrap), nblk = (r + 1) / bs - lo, c0 = lo * bs;
    if (nblk <= topb) {
        for (int t = c0 + threadIdx.x; t <= r; t += blockDim.x) cells[t - c0] = off + ring_cell(t, wrap);
        if (threadIdx.x == 0) *n_cells = r + 1 - c0;
        return;
    }
    const unsigned* sb = reinterpret_cast<const unsigned*>(score);
    unsigned prefix = 0, mask = 0;
    int k = topb;  // rank still to find among the values matching prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < nblk; b += blockDim.x) {
            const unsigned u = sb[b];
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            // lane l holds digits 255 - 8 l down to 248 - 8 l: lanes in descending digit order
            const int lane = threadIdx.x;
            int c[8], tot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) tot += c[j] = hist[255 - 8 * lane - j];
            int inc = tot;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += y;
            }
            const int first = __ffs(__ballot_sync(0xffffffffu, inc >= k)) - 1;
            if (lane == first) {
                int acc = inc - tot;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (acc + c[j] >= k) {
                        sel_d = 255 - 8 * lane - j;
                        sel_k = k - acc;
                        break;
                    }
                    acc += c[j];
                }
            }
        }
        __syncthreads();
        prefix |= (unsigned)sel_d << shift;
        mask |= 255u << shift;
        k = sel_k;
        __syncthreads();
    }
    // prefix: the topb-th largest value; k: how many blocks equal to it are taken (those above it all are)
    const unsigned th = prefix;
    const int chunk = (nblk + blockDim.x - 1) / blockDim.x, b0 = min(nblk, (int)threadIdx.x * chunk), b1 = min(nblk, b0 + chunk);
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        gt += sb[b] > th;
        eq += sb[b] == th;
    }
    int tot;
    const int eq_before = block_scan_excl(eq, sh, tot);
    const int take_eq = max(0, min(eq, k - eq_before));
    int p = block_scan_excl(gt + take_eq, sh, tot) * bs;
    int e = take_eq;
    for (int b = b0; b < b1; ++b) {
        const unsigned u = sb[b];
        if (u > th || (u == th && e-- > 0)) {
            for (int j = 0; j < bs; ++j) cells[p + j] = off + ring_cell(c0 + b * bs + j, wrap);
            p += bs;
        }
    }
    const int base = tot * bs;
    for (int t = tail0 + threadIdx.x; t <= r; t += blockDim.x) cells[base + t - tail0] = off + ring_cell(t, wrap);
    if (threadIdx.x == 0) *n_cells = base + r + 1 - tail0;
}

// Batched: grid T, token x at position *posp + x0 + x: scores score + x ld_s, cells + x ld_c, n_cells + x (a slice of
// the chunk's rows from row x0).
BT_KERNEL void __launch_bounds__(1024) qw_select(const float* __restrict__ score, int ld_s, const int* __restrict__ posp, int topb, int bs,
                                                       int* __restrict__ cells, int ld_c, int* __restrict__ n_cells, int x0, int wrap) {
    const int x = blockIdx.x;
    qsa_select(score + (size_t)x * ld_s, *posp + x0 + x, topb, bs, cells + (size_t)x * ld_c, n_cells + x, 0, wrap);
}

// Before qw_idx_store, for taking drafts back: the ring after each of the first ns tokens, slots [ns][bs][hd]. Grid
// (ns, bs), hd threads.
BT_KERNEL void qw_ring_slots(const float* __restrict__ kr, const float* __restrict__ kraw, float* __restrict__ slots, const int* __restrict__ posp, int bs,
                             int hd) {
    const int t = blockIdx.x, k = blockIdx.y, i = threadIdx.x, p0 = *posp, p = p0 + t;
    const int q = p - ((p - k) % bs + bs) % bs;  // the last position up to p in ring slot k
    slots[((size_t)t * bs + k) * hd + i] = q >= p0 ? kr[(size_t)(q - p0) * hd + i] : kraw[(size_t)k * hd + i];
}

// The kernels for a stream and a position per row (rt, as in delta.cu). Each stream has ctx cells, and fstride floats of
// the rope tables.
BT_KERNEL void qw_norm_rope_rows(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int hd, const int* __restrict__ rt, int n_rot,
                                const float* __restrict__ freq, int fstride, float eps) {
    extern __shared__ float tb[];
    const int i = threadIdx.x, r = blockIdx.y, pos = rt[2 * r + 1];
    const size_t o = ((size_t)r * gridDim.x + blockIdx.x) * hd;
    const float v = x[o + i];
    const float ss = block_sum(v * v);
    tb[i] = v / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    y[o + i] = rope_at(tb, i, pos, n_rot, freq + (size_t)rt[2 * r] * fstride);
}

// Grid T: a row pools the block that its token completes, if it does.
BT_KERNEL void qw_idx_pool_rows(const float* __restrict__ kr, const float* __restrict__ kraw, const float* __restrict__ w, float* __restrict__ kpool,
                               const int* __restrict__ rt, int ctx, int bs, int hd, int n_rot, const float* __restrict__ freq, int fstride, float eps) {
    extern __shared__ float tb[];
    const int t = blockIdx.x, s = rt[2 * t], p = rt[2 * t + 1], i = threadIdx.x;
    if ((p + 1) % bs != 0) return;
    const float* ring = kraw + (size_t)s * bs * hd;
    float m = kr[(size_t)t * hd + i];
    for (int j = 0; j + 1 < bs; ++j) m += ring[(size_t)j * hd + i];
    m /= (float)bs;
    const float ss = block_sum(m * m);
    tb[i] = m / sqrtf(ss / hd + eps) * w[i];
    __syncthreads();
    const int b = p / bs;
    kpool[((size_t)s * (ctx / bs) + b) * hd + i] = rope_at(tb, i, b * bs, n_rot, freq + (size_t)s * fstride);
}

// After qw_idx_pool_rows. Grid T, hd threads.
BT_KERNEL void qw_idx_store_rows(const float* __restrict__ kr, float* __restrict__ kraw, const int* __restrict__ rt, int bs, int hd) {
    const int t = blockIdx.x, s = rt[2 * t], p = rt[2 * t + 1];
    kraw[((size_t)s * bs + p % bs) * hd + threadIdx.x] = kr[(size_t)t * hd + threadIdx.x];
}

// Grid (blocks / 8, T).
BT_KERNEL void qw_idx_score_rows(const float* __restrict__ qi, const float* __restrict__ kpool, float* __restrict__ score, const int* __restrict__ rt, int ctx,
                                int bs, int n_ih, int hd, float scale, int ld) {
    const int y = blockIdx.y, s = rt[2 * y], pos = rt[2 * y + 1];
    idx_score(qi + (size_t)y * n_ih * hd, kpool + (size_t)s * (ctx / bs) * hd, score + (size_t)y * ld, pos, bs, n_ih, hd, scale);
}

// The cells are numbered over all streams. Grid T.
BT_KERNEL void __launch_bounds__(1024) qw_select_rows(const float* __restrict__ score, int ld_s, const int* __restrict__ rt, int ctx, int topb, int bs,
                                                         int* __restrict__ cells, int ld_c, int* __restrict__ n_cells) {
    const int x = blockIdx.x;
    qsa_select(score + (size_t)x * ld_s, rt[2 * x + 1], topb, bs, cells + (size_t)x * ld_c, n_cells + x, rt[2 * x] * ctx);
}
