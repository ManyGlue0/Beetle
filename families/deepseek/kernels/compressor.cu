// The compressor of old rows, and the indexer that picks the compressed rows a token sees.
#include "blocks.cuh"

constexpr float kNegInf = -1e30f;

__device__ __forceinline__ uint32_t state_row_for(uint32_t ratio,
                                                  uint32_t pos) {
    const uint32_t pm = pos % ratio;
    return ratio == 4 ? ratio + pm : pm;
}

// ---- e2m1 (fp4) rounding, ds4 port ---------------------------------------

__device__ __forceinline__ float e2m1_value(int i) {
    const float v[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return v[i & 7];
}

__device__ __forceinline__ float e2m1_round(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float ax = fminf(fabsf(x), 6.0f);
    int best = 0;
    float best_diff = fabsf(ax - e2m1_value(0));
    for (int i = 1; i < 8; i++) {
        const float diff = fabsf(ax - e2m1_value(i));
        if (diff < best_diff ||
            (diff == best_diff && (i & 1) == 0 && (best & 1) != 0)) {
            best = i;
            best_diff = diff;
        }
    }
    return sign * e2m1_value(best);
}

// ---- kernels --------------------------------------------------------------

extern "C" __global__ void ds_comp_store(const float *__restrict__ kv_cur,
                             const float *__restrict__ sc_cur,
                             const __half *__restrict__ ape,
                             float *__restrict__ state_kv,
                             float *__restrict__ state_score, uint32_t width,
                             uint32_t row, uint32_t pos_mod) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width) return;
    state_kv[size_t(row) * width + j] = kv_cur[j];
    state_score[size_t(row) * width + j] =
        sc_cur[j] + __half2float(ape[size_t(pos_mod) * width + j]);
}

// One block; channel j strided over threads. Rows are <= 256, loop is cheap.
extern "C" __global__ void ds_comp_pool(const float *__restrict__ state_kv,
                            const float *__restrict__ state_score,
                            const float *__restrict__ norm,
                            float *__restrict__ out, uint32_t head_dim,
                            uint32_t ratio, float eps) {
    const uint32_t coff = ratio == 4 ? 2u : 1u;
    const uint32_t width = coff * head_dim;
    __shared__ float red[32];
    __shared__ float s_inv;

    // pooled value per channel, kept in registers via grid-stride
    float ss = 0.0f;
    for (uint32_t j = threadIdx.x; j < head_dim; j += blockDim.x) {
        float max_score = kNegInf;
        if (ratio == 4) {
            for (uint32_t r = 0; r < ratio; r++) {
                const float sp = state_score[size_t(r) * width + j];
                const float sc =
                    state_score[size_t(ratio + r) * width + head_dim + j];
                max_score = fmaxf(max_score, fmaxf(sp, sc));
            }
        } else {
            for (uint32_t r = 0; r < ratio; r++)
                max_score = fmaxf(max_score, state_score[size_t(r) * width + j]);
        }

        float pooled = 0.0f;
        if (max_score > kNegInf * 0.5f) {
            float denom = 0.0f, sum = 0.0f;
            if (ratio == 4) {
                for (uint32_t r = 0; r < ratio; r++) {
                    const float wp =
                        expf(state_score[size_t(r) * width + j] - max_score);
                    const float wc =
                        expf(state_score[size_t(ratio + r) * width + head_dim + j] -
                             max_score);
                    denom += wp + wc;
                    sum += wp * state_kv[size_t(r) * width + j];
                    sum += wc * state_kv[size_t(ratio + r) * width + head_dim + j];
                }
            } else {
                for (uint32_t r = 0; r < ratio; r++) {
                    const float w =
                        expf(state_score[size_t(r) * width + j] - max_score);
                    denom += w;
                    sum += w * state_kv[size_t(r) * width + j];
                }
            }
            pooled = denom > 0.0f ? sum / denom : 0.0f;
        }
        out[j] = pooled;  // pre-norm value parked in out
        ss += pooled * pooled;
    }

    // block RMS over out[0..head_dim)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (uint32_t i = 0; i < blockDim.x / 32; i++) t += red[i];
        s_inv = rsqrtf(t / float(head_dim) + eps);
    }
    __syncthreads();
    for (uint32_t j = threadIdx.x; j < head_dim; j += blockDim.x)
        out[j] = out[j] * s_inv * norm[j];
}

extern "C" __global__ void ds_comp_shift(float *__restrict__ state_kv,
                             float *__restrict__ state_score, uint32_t width,
                             uint32_t ratio) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width) return;
    for (uint32_t r = 0; r < ratio; r++) {
        // current half -> previous half; ds4 then mirrors it back, leaving
        // both halves equal until new tokens overwrite the current rows.
        state_kv[size_t(r) * width + j] = state_kv[size_t(ratio + r) * width + j];
        state_score[size_t(r) * width + j] =
            state_score[size_t(ratio + r) * width + j];
    }
}

// One warp per 32-wide fp4 block after a block-wide Hadamard-128.
extern "C" __global__ void ds_qat_rows(float *__restrict__ x) {
    __shared__ float row[128];
    float *p = x + size_t(blockIdx.x) * 128;
    if (threadIdx.x < 128) row[threadIdx.x] = p[threadIdx.x];
    __syncthreads();

    if (threadIdx.x == 0) {
        for (uint32_t stride = 1; stride < 128; stride <<= 1) {
            for (uint32_t base = 0; base < 128; base += 2 * stride) {
                for (uint32_t i = 0; i < stride; i++) {
                    const float a = row[base + i];
                    const float b = row[base + stride + i];
                    row[base + i] = a + b;
                    row[base + stride + i] = a - b;
                }
            }
        }
        for (uint32_t i = 0; i < 128; i++) row[i] *= 0.08838834764831845f;
    }
    __syncthreads();

    // fp4 per-32 block quantization
    if (threadIdx.x < 128) {
        const uint32_t blk = threadIdx.x / 32;
        __shared__ float amax[4];
        // compute block amax with one thread per block of 32 (cheap)
        if (threadIdx.x % 32 == 0) {
            float m = 0.0f;
            for (uint32_t i = 0; i < 32; i++)
                m = fmaxf(m, fabsf(row[blk * 32 + i]));
            if (m < 7.052966104933725e-38f) m = 7.052966104933725e-38f;
            amax[blk] = m;
        }
        __syncthreads();
        const float scale = exp2f(ceilf(log2f(amax[blk] / 6.0f)));
        float v = row[threadIdx.x] / scale;
        v = fminf(fmaxf(v, -6.0f), 6.0f);
        // f16 round on store matches ds4's kv_cache_push_comp
        p[threadIdx.x] = __half2float(__float2half(e2m1_round(v) * scale));
    }
}

// One block per compressed row; 64 heads x 128 dims of ReLU dots.
extern "C" __global__ void ds_indexer_scores(const float *__restrict__ q,
                                 const float *__restrict__ w,
                                 const float *__restrict__ comp,
                                 float *__restrict__ scores, uint32_t n_head,
                                 uint32_t head_dim, float w_scale) {
    __shared__ float red[32];
    const float *row = comp + size_t(blockIdx.x) * head_dim;

    float acc = 0.0f;
    for (uint32_t h = threadIdx.x / 32; h < n_head; h += blockDim.x / 32) {
        const float *qh = q + size_t(h) * head_dim;
        float dot = 0.0f;
        for (uint32_t i = threadIdx.x % 32; i < head_dim; i += 32)
            dot += qh[i] * row[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (threadIdx.x % 32 == 0) acc += fmaxf(dot, 0.0f) * w[h] * w_scale;
    }
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (uint32_t i = 0; i < blockDim.x / 32; i++) t += red[i];
        scores[blockIdx.x] = t;
    }
}

// Floats to keys that sort the same way as unsigned ints: flip the sign bit of
// a positive, invert a negative entirely. Scores are finite, so no NaN case.
__device__ __forceinline__ uint32_t score_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Radix select, not a sort. Four 8-bit passes narrow the key of the k-th
// largest score one byte at a time, each pass histogramming into 256 shared
// bins and re-reading the scores from global memory. Shared use is ~1.2 KB
// whatever n_comp is — the previous one-block bitonic sort held the whole
// candidate array in shared memory, which capped context at 32,768 positions
// (8192 rows x ratio 4) long before attention's own ceiling.
extern "C" __global__ void ds_indexer_topk_mask(const float *__restrict__ scores,
                                    uint8_t *__restrict__ allowed,
                                    uint32_t n_comp, uint32_t top_k) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp[32];
    __shared__ uint32_t s_prefix;  // key bits agreed so far, high bytes first
    __shared__ uint32_t s_need;    // still to take from the current bin
    __shared__ uint32_t s_taken;
    __shared__ uint32_t s_next;

    for (uint32_t i = threadIdx.x; i < n_comp; i += blockDim.x) allowed[i] = 0;
    const uint32_t keep = min(top_k, n_comp);
    if (!keep) return;

    if (threadIdx.x == 0) {
        s_prefix = 0;
        s_need = keep;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        // Bits already fixed by earlier passes; nothing is fixed on the first.
        const uint32_t mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
        const uint32_t prefix = s_prefix;
        for (uint32_t i = threadIdx.x; i < 256; i += blockDim.x) s_hist[i] = 0;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < n_comp; i += blockDim.x) {
            const uint32_t k = score_key(scores[i]);
            if ((k & mask) == prefix)
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            // Walk bins from the top: the first one that can supply what is
            // still needed contains the k-th largest key.
            uint32_t need = s_need, bin = 0;
            for (int b = 255; b >= 0; b--) {
                const uint32_t c = s_hist[b];
                if (c >= need) { bin = uint32_t(b); break; }
                need -= c;
            }
            s_need = need;
            s_prefix = prefix | (bin << shift);
        }
        __syncthreads();
    }

    const uint32_t thr = s_prefix;  // key of the k-th largest score
    const uint32_t ties = s_need;   // how many rows at exactly thr are in
    for (uint32_t i = threadIdx.x; i < n_comp; i += blockDim.x)
        if (score_key(scores[i]) > thr) allowed[i] = 1;

    // Rows sitting exactly on the threshold go lowest-index-first, the same
    // tie-break the sort had. Ranked in index order a block at a time.
    if (threadIdx.x == 0) s_taken = 0;
    __syncthreads();
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t warps = blockDim.x >> 5;
    for (uint32_t base = 0; base < n_comp; base += blockDim.x) {
        const uint32_t i = base + threadIdx.x;
        const bool eq = i < n_comp && score_key(scores[i]) == thr;
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, eq);
        if (lane == 0) s_warp[warp] = __popc(ballot);
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t run = s_taken;
            for (uint32_t w = 0; w < warps; w++) {
                const uint32_t c = s_warp[w];
                s_warp[w] = run;
                run += c;
            }
            s_next = run;
        }
        __syncthreads();
        const uint32_t rank =
            s_warp[warp] + __popc(ballot & ((1u << lane) - 1u));
        if (eq && rank < ties) allowed[i] = 1;
        __syncthreads();
        if (threadIdx.x == 0) s_taken = s_next;
        __syncthreads();
        if (s_taken >= ties) break;
    }
}
