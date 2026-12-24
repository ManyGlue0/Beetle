// The selector of a drafter that guesses a block of tokens at once (DFlash2): the best tokens for each place, and of
// those the ones that fit best after each other.
#include "common.cuh"
#include <cuda_bf16.h>

namespace {
constexpr int BEST = 16, RANK = 256;

// Sixteen rounds of the best of a warp's lists, whose winner drops out of its list; the lists are sorted, best first.
__device__ __forceinline__ void merge_lists(float (&v)[BEST], int (&id)[BEST], float* __restrict__ out_v, int* __restrict__ out_id) {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int r = 0; r < BEST; ++r) {
        float bv = v[0];
        int bi = id[0], bl = lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o), ol = __shfl_xor_sync(0xffffffffu, bl, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi, bl = ol;
        }
        if (lane == 0) out_v[r] = bv, out_id[r] = bi;
        if (lane == bl) {
#pragma unroll
            for (int k = 0; k < BEST - 1; ++k) v[k] = v[k + 1], id[k] = id[k + 1];
            v[BEST - 1] = -INFINITY;
            id[BEST - 1] = 0x7fffffff;
        }
    }
}
}  // namespace

// The BEST largest of the first V values of each row of logits, largest first (of equals the lower id), scaled, and with
// cap > 0 softened to cap tanh(v / cap). Grid (rows), 512 threads: a sorted list each, merged per warp, then all.
BT_KERNEL void bt_best(const float* __restrict__ logits, int stride, int V, float scale, float cap, int* __restrict__ ids,
                       float* __restrict__ values) {
    constexpr int WARPS = 16;
    __shared__ float wv[WARPS][BEST], fv[BEST];
    __shared__ int wi[WARPS][BEST], fi[BEST];
    const float* row = logits + (size_t)blockIdx.x * stride;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float v[BEST];
    int id[BEST];
#pragma unroll
    for (int k = 0; k < BEST; ++k) v[k] = -INFINITY, id[k] = 0x7fffffff;
    constexpr int AT_ONCE = 8;  // loads on their way together
    for (int i = threadIdx.x; i < V; i += AT_ONCE * blockDim.x) {
        float next[AT_ONCE], most = -INFINITY;
#pragma unroll
        for (int u = 0; u < AT_ONCE; ++u) {
            const int at = i + u * blockDim.x;
            next[u] = __ldg(row + min(at, V - 1));
            if (at >= V) next[u] = -INFINITY;
        }
#pragma unroll
        for (int u = 0; u < AT_ONCE; ++u) most = fmaxf(most, next[u]);
        if (!(most > v[BEST - 1])) continue;
#pragma unroll
        for (int u = 0; u < AT_ONCE; ++u) {
            float cv = next[u];
            if (!(cv > v[BEST - 1])) continue;
            int ci = i + u * blockDim.x;
#pragma unroll
            for (int k = 0; k < BEST; ++k) {
                if (cv > v[k]) {
                    const float tv = v[k];
                    const int ti = id[k];
                    v[k] = cv, id[k] = ci;
                    cv = tv, ci = ti;
                }
            }
        }
    }
    merge_lists(v, id, wv[warp], wi[warp]);
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int k = 0; k < BEST; ++k) v[k] = lane < WARPS ? wv[lane][k] : -INFINITY, id[k] = lane < WARPS ? wi[lane][k] : 0x7fffffff;
    merge_lists(v, id, fv, fi);
    __syncwarp();
    if (lane >= BEST) return;
    const float x = fv[lane] * scale;
    ids[blockIdx.x * BEST + lane] = fi[lane];
    values[blockIdx.x * BEST + lane] = cap > 0.0f ? cap * tanhf(x / cap) : x;
}

// gate[t][r] = W[r] . h[t], W bf16 [RANK][D]; D: a multiple of 8. Grid (RANK / 8, rows), 256 threads: a warp per value.
BT_KERNEL void bt_selector_gate(const __nv_bfloat16* __restrict__ W, const float* __restrict__ h, float* __restrict__ gate, int D) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y, lane = threadIdx.x & 31;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)r * D);
    const float* hr = h + (size_t)t * D;
    float acc = 0.0f;
    for (int i = lane; i < D / 8; i += 32) {
        const uint4 u = __ldg(wr + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(p[k]);
            acc = fmaf(f.x, hr[8 * i + 2 * k], fmaf(f.y, hr[8 * i + 2 * k + 1], acc));
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) gate[(size_t)t * RANK + r] = acc;
}

// tok[0] is given. For p = 0 .. k - 1, tok[p + 1] is the candidate j of row p with the largest
//   after[ids[p][j]] . (before[tok[p]] * gate[p]) + values[p][j]
// (the first of equals), and chances[p], unless null, its share of the softmax over the row's candidates. One block of 512 threads, a warp per candidate.
BT_KERNEL void bt_select(const int* __restrict__ ids, const float* __restrict__ values, const float* __restrict__ gate,
                         const __nv_bfloat16* __restrict__ before, const __nv_bfloat16* __restrict__ after, int* __restrict__ tok, int k,
                         float* __restrict__ chances) {
    __shared__ float cond[RANK], score[BEST];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int p = 0; p < k; ++p) {
        if (threadIdx.x < RANK) {
            cond[threadIdx.x] = __bfloat162float(before[(size_t)tok[p] * RANK + threadIdx.x]) * gate[(size_t)p * RANK + threadIdx.x];
        }
        __syncthreads();
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(after + (size_t)ids[p * BEST + warp] * RANK) + lane);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(h[q]);
            acc = fmaf(f.x, cond[8 * lane + 2 * q], fmaf(f.y, cond[8 * lane + 2 * q + 1], acc));
        }
        acc = warp_sum(acc);
        if (lane == 0) score[warp] = acc + values[p * BEST + warp];
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int j = 1; j < BEST; ++j)
                if (score[j] > score[best]) best = j;
            tok[p + 1] = ids[p * BEST + best];
            if (chances) {
                float sum = 0.0f;
                for (int j = 0; j < BEST; ++j) sum += expf(score[j] - score[best]);
                chances[p] = 1.0f / sum;
            }
        }
        __syncthreads();
    }
}
