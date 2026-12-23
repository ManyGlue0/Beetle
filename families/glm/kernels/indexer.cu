// The indexer picks the positions that latent attention reads.
#include "common.cuh"

// ---- DSA k-pool indexer (Glm5NextTextIndexer) --------------------------------------------------------
// Raw key/gate rows are only needed until their pool of `kpool` positions is complete, so they live
// in the current chunk ([T][Dk], positions p0..p0+T-1) or in a ring of kpool rows (older positions).
static __device__ __forceinline__ const float *idx_row(const float *chunk, const float *ring, int64_t pos, int p0, int Dk,
                                                       int kpool) {
    return pos >= p0 ? chunk + (pos - p0) * Dk : ring + (pos % kpool) * Dk;
}

// Pooled key of every pool j in [j0, j0+n_pools): P[j][c] = sum_m softmax_m(gate + ape)[m][c] * key[m][c]
BT_KERNEL void glm_idx_pool(const float *kc, const float *gc, const float *rk, const float *rg, const float *ape, float *P,
                           int p0, int j0, int Dk, int kpool) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t j = j0 + blockIdx.y;
    if (c >= Dk) return;
    float mx = -INFINITY;
    for (int m = 0; m < kpool; m++) {
        const int64_t pos = j * kpool + m;
        mx = fmaxf(mx, idx_row(gc, rg, pos, p0, Dk, kpool)[c] + ape[m * Dk + c]);
    }
    float sum = 0.f, acc = 0.f;
    for (int m = 0; m < kpool; m++) {
        const int64_t pos = j * kpool + m;
        const float e = expf(idx_row(gc, rg, pos, p0, Dk, kpool)[c] + ape[m * Dk + c] - mx);
        sum += e;
        acc += e * idx_row(kc, rk, pos, p0, Dk, kpool)[c];
    }
    P[j * Dk + c] = acc / sum;
}
// After a chunk: copy rows of the trailing incomplete pool into the ring.
BT_KERNEL void glm_idx_ring_store(const float *kc, const float *gc, float *rk, float *rg, int p0, int first, int last,
                                 int Dk, int kpool) {
    const int64_t pos = first + blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= last || c >= Dk) return;
    rk[(pos % kpool) * Dk + c] = kc[(pos - p0) * Dk + c];
    rg[(pos % kpool) * Dk + c] = gc[(pos - p0) * Dk + c];
}

// score[t][p] = sum_h w[t][h] * relu(scale * q[t][h] . P[p])   for p < n_pool(t) = (pos0 + t + 1) / kpool
// One block per (group of 8 pools, query); a warp per pool.
BT_KERNEL void glm_idx_score(const float *q, const float *w, const float *P, float *score, int64_t score_stride, int pos0,
                            int kpool, int Hq, int Dk, float scale) {
    const int t = blockIdx.y;
    const int n_pool = (pos0 + t + 1) / kpool;
    const int p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if ((int) (blockIdx.x * (blockDim.x >> 5)) >= n_pool) return;
    extern __shared__ float sq[];
    const float *qt = q + (int64_t) t * Hq * Dk;
    for (int i = threadIdx.x; i < Hq * Dk; i += blockDim.x) sq[i] = qt[i];
    __syncthreads();
    if (p >= n_pool) return;
    const int lane = threadIdx.x & 31;
    const float *pk = P + (int64_t) p * Dk;
    float kreg[4];
#pragma unroll
    for (int r = 0; r < 4; r++) kreg[r] = (lane + 32 * r) < Dk ? pk[lane + 32 * r] : 0.f;
    const float *wt = w + (int64_t) t * Hq;
    float total = 0.f;
    for (int h = 0; h < Hq; h++) {
        float d = 0.f;
#pragma unroll
        for (int r = 0; r < 4; r++) d += (lane + 32 * r) < Dk ? sq[h * Dk + lane + 32 * r] * kreg[r] : 0.f;
        d = warp_sum(d);
        total += wt[h] * fmaxf(d * scale, 0.f);
    }
    if (lane == 0) score[(int64_t) t * score_stride + p] = total;
}

// Build the attended position list of each query t (position pos0 + t):
//   n_pool <= top_k: every position 0..pos (dense);
//   else: the 4 positions of each of the top_k highest-scoring pools + the incomplete tail.
// Top-k is an exact radix select on the order-preserving uint32 image of the scores.
static __device__ __forceinline__ uint32_t f2ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
template <bool Deterministic>
__device__ __forceinline__ void idx_select(const float *score, int64_t score_stride, int pos0, int kpool, int top_k, int *sel,
                             int sel_stride, int *cnt) {
    const int t = blockIdx.x;
    const int pos = pos0 + t;
    const int n_pool = (pos + 1) / kpool;
    int *out = sel + (int64_t) t * sel_stride;
    if (n_pool <= top_k) {
        for (int i = threadIdx.x; i <= pos; i += blockDim.x) out[i] = i;
        if (threadIdx.x == 0) cnt[t] = pos + 1;
        return;
    }
    const float *sc = score + (int64_t) t * score_stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_mask, s_need, s_count;
    if (threadIdx.x == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_need = top_k;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
        for (int p = threadIdx.x; p < n_pool; p += blockDim.x) {
            const uint32_t u = f2ord(sc[p]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t need = s_need, acc = 0;
            int d = 255;
            for (; d > 0; d--) {
                if (acc + hist[d] >= need) break;
                acc += hist[d];
            }
            s_need = need - acc;  // how many to take among those equal to the prefix so far
            s_prefix = prefix | ((uint32_t) d << shift);
            s_mask = mask | (255u << shift);
        }
        __syncthreads();
    }
    // threshold value U = s_prefix; take all > U, and s_need of those == U
    const uint32_t U = s_prefix;
    if (threadIdx.x == 0) s_count = 0;
    __shared__ uint32_t s_eq;
    if (threadIdx.x == 0) s_eq = 0;
    __syncthreads();
    const uint32_t need_eq = s_need;
    if constexpr (Deterministic) {
        // Chronological order, with earlier pools winning ties at the radix threshold.
        if (threadIdx.x == 0) {
            uint32_t slot = 0, ties = 0;
            for (int p = 0; p < n_pool; p++) {
                const uint32_t u = f2ord(sc[p]);
                if (u > U || (u == U && ties++ < need_eq)) {
                    for (int m = 0; m < kpool; m++) out[slot * kpool + m] = p * kpool + m;
                    slot++;
                }
            }
        }
    } else {
        for (int p = threadIdx.x; p < n_pool; p += blockDim.x) {
            const uint32_t u = f2ord(sc[p]);
            bool take = u > U;
            if (u == U) take = atomicAdd(&s_eq, 1u) < need_eq;
            if (take) {
                const uint32_t slot = atomicAdd(&s_count, 1u);
                for (int m = 0; m < kpool; m++) out[slot * kpool + m] = p * kpool + m;
            }
        }
    }
    __syncthreads();
    const int base = top_k * kpool;
    const int tail0 = n_pool * kpool;
    for (int i = threadIdx.x; tail0 + i <= pos; i += blockDim.x) out[base + i] = tail0 + i;
    if (threadIdx.x == 0) cnt[t] = base + (pos + 1 - tail0);
}

BT_KERNEL void glm_idx_select(const float *score, int64_t score_stride, int pos0, int kpool, int top_k, int *sel, int sel_stride, int *cnt) {
    idx_select<false>(score, score_stride, pos0, kpool, top_k, sel, sel_stride, cnt);
}
BT_KERNEL void glm_idx_select_ordered(const float *score, int64_t score_stride, int pos0, int kpool, int top_k, int *sel, int sel_stride, int *cnt) {
    idx_select<true>(score, score_stride, pos0, kpool, top_k, sel, sel_stride, cnt);
}
