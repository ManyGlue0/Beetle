// Choosing the next token: the argmax, and sampling by the rules of beetle-core's sampling.rs.
#include "argmax.cuh"

// Argmax, pass 1: block b writes the best (value, index) of its grid-strided slice of x[0..n) to pv[b], pi[b], and when
// ps is set the sum of exp(value - best) over the slice to ps[b].
BT_KERNEL void bt_argmax_part(const float* __restrict__ x, int n, float* __restrict__ pv, int* __restrict__ pi, float* __restrict__ ps) {
    float v = -INFINITY, sum = 0.0f;
    int i = 0x7fffffff;
    const int first = blockIdx.x * blockDim.x + threadIdx.x, step = gridDim.x * blockDim.x;
    if (ps) {
        for (int k = first; k < n; k += step) {
            const float best = fmaxf(v, x[k]);
            sum = sum * __expf(v - best) + __expf(x[k] - best);
            amax_merge(v, i, x[k], k);
        }
    } else {
        for (int k = first; k < n; k += step) amax_merge(v, i, x[k], k);
    }
    const float own = v;
    block_argmax(v, i);
    if (ps) sum = block_sum(own == -INFINITY ? 0.0f : sum * __expf(own - v));
    if (threadIdx.x == 0) {
        pv[blockIdx.x] = v;
        pi[blockIdx.x] = i;
        if (ps) ps[blockIdx.x] = sum;
    }
}

// The best of the first n values in each of several rows (of equals the first), one block for each: out[y].
BT_KERNEL void bt_argmax_rows(const float* __restrict__ x, int stride, int n, int* __restrict__ out) {
    const float* row = x + (size_t)blockIdx.x * stride;
    float v = -INFINITY;
    int i = 0x7fffffff;
    constexpr int AHEAD = 8;
    for (int k = threadIdx.x; k < n; k += AHEAD * blockDim.x) {
        float next[AHEAD];
#pragma unroll
        for (int a = 0; a < AHEAD; ++a) next[a] = k + a * (int)blockDim.x < n ? row[k + a * blockDim.x] : -INFINITY;
#pragma unroll
        for (int a = 0; a < AHEAD; ++a)
            if (next[a] > v) v = next[a], i = k + a * blockDim.x;
    }
    block_argmax(v, i);
    if (threadIdx.x == 0) out[blockIdx.x] = i;
}

// Argmax, pass 2: one block over the m partial results; the index goes to out[0] (and out2[0] when set), and
// *pos_inc (when set) moves on by one: the next step's token and position, already in place for greedy decoding. With
// the sums of pass 1 in ps, *chance is the best one's probability at temperature 1.
BT_KERNEL void bt_argmax_final(const float* __restrict__ pv, const int* __restrict__ pi, int m, int* __restrict__ out, int* __restrict__ out2,
                               int* __restrict__ pos_inc, const float* __restrict__ ps, float* __restrict__ chance) {
    float v = -INFINITY;
    int i = 0x7fffffff;
    for (int k = threadIdx.x; k < m; k += blockDim.x) amax_merge(v, i, pv[k], pi[k]);
    block_argmax(v, i);
    if (chance) {
        float sum = 0.0f;
        for (int k = threadIdx.x; k < m; k += blockDim.x) sum += pv[k] == -INFINITY ? 0.0f : ps[k] * __expf(pv[k] - v);
        sum = block_sum(sum);
        if (threadIdx.x == 0) *chance = 1.0f / sum;
    }
    if (threadIdx.x == 0) {
        out[0] = i;
        if (out2) out2[0] = i;
        if (pos_inc) pos_inc[0] += 1;
    }
}

// One block of 1024 threads samples the next token from x[0..n) (changed in place), with the rules of the CPU
// sampler: penalties on the npen distinct tokens pen[2 i] seen pen[2 i + 1] times
// (l = l > 0 ? l / rp : l rp, then l -= count fp + pp); `ban` (-1: none) never sampled; candidates within
// 30 max(1, T) of the best logit (the bound tightened while more than CAP remain), sorted by logit (ties by index),
// cut to top_k (0: off), then top-p and min-p on the untempered probabilities, and one drawn at temperature T > 0
// with a counter-based RNG (seed, ctr). The token goes to out[0] and out2[0] (the next step's input).
namespace smp {
constexpr int CAP = 1024;
__device__ __forceinline__ unsigned long long splitmix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
}  // namespace smp

// With a draft token (>= 0, speculative sampling) it is first accepted with its probability p(draft) under these
// rules (*acc = 1, the token is the draft), else the token is drawn with the draft left out (*acc = 0): the tokens
// come out as if sampled directly.
__device__ __forceinline__ void sample_body(float* __restrict__ x, int n, float T, float top_p, float min_p, int top_k, long long seed,
                                            long long ctr, const int* __restrict__ pen, int npen, float rp, float pp, float fp, int ban,
                                            int draft, int* __restrict__ out, int* __restrict__ out2, int* __restrict__ acc) {
    using namespace smp;
    __shared__ float cl[CAP];
    __shared__ int ci[CAP];
    __shared__ float wv[32];
    __shared__ int wi[32];
    __shared__ int ncand, s_tok;
    __shared__ float s_max;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nt = blockDim.x;
    for (int k = tid; k < npen; k += nt) {
        const int t = pen[2 * k];
        if (t >= 0 && t < n && x[t] != -INFINITY) {
            float l = x[t];
            l = l > 0.0f ? l / rp : l * rp;
            x[t] = l - (float)pen[2 * k + 1] * fp - pp;
        }
    }
    __syncthreads();
    if (tid == 0 && ban >= 0 && ban < n) x[ban] = -INFINITY;
    __syncthreads();
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int i = tid; i < n; i += nt) {
        const float t = x[i];
        if (t > v) v = t, idx = i;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
    }
    if (lane == 0) wv[warp] = v, wi[warp] = idx;
    __syncthreads();
    if (warp == 0) {
        v = lane < (nt >> 5) ? wv[lane] : -INFINITY;
        idx = lane < (nt >> 5) ? wi[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
        }
        if (lane == 0) s_max = v, s_tok = idx;
    }
    __syncthreads();
    const float M = s_max;
    if (T > 0.0f && top_k != 1 && M != -INFINITY) {
        float span = 30.0f * fmaxf(T, 1.0f);
        for (int attempt = 0; attempt < 12; ++attempt) {
            if (tid == 0) ncand = 0;
            __syncthreads();
            int mine = 0;
            for (int i = tid; i < n; i += nt) mine += x[i] >= M - span;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mine += __shfl_xor_sync(0xffffffffu, mine, o);
            if (lane == 0) atomicAdd(&ncand, mine);
            __syncthreads();
            const int c = ncand;
            __syncthreads();
            if (c <= CAP) break;
            span *= 0.5f;
        }
        if (tid == 0) ncand = 0;
        __syncthreads();
        for (int i = tid; i < n; i += nt) {
            const float t = x[i];
            if (t >= M - span) {
                const int slot = atomicAdd(&ncand, 1);
                if (slot < CAP) cl[slot] = t, ci[slot] = i;
            }
        }
        __syncthreads();
        const int c = min(ncand, CAP);
        for (int i = c + tid; i < CAP; i += nt) cl[i] = -INFINITY, ci[i] = 0x7fffffff;
        __syncthreads();
        // bitonic sort: descending logit, ascending index on ties
        for (int k = 2; k <= CAP; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < CAP; i += nt) {
                    const int l = i ^ j;
                    if (l > i) {
                        const bool desc = (i & k) == 0;
                        const bool i_first = cl[i] > cl[l] || (cl[i] == cl[l] && ci[i] < ci[l]);
                        if (desc != i_first) {
                            const float tl = cl[i];
                            cl[i] = cl[l], cl[l] = tl;
                            const int ti = ci[i];
                            ci[i] = ci[l], ci[l] = ti;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (warp == 0) {
            const int kmax = top_k > 0 ? min(c, top_k) : c;
            // untempered probabilities (unnormalized: e^(l - M)) and their total
            float total = 0.0f;
            for (int i = lane; i < kmax; i += 32) total += expf(cl[i] - M);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
            int kept = kmax;
            if (top_p < 1.0f) {
                const float target = top_p * total;
                float run = 0.0f;
                for (int base = 0; base < kmax; base += 32) {
                    const int i = base + lane;
                    float e = i < kmax ? expf(cl[i] - M) : 0.0f;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const float t = __shfl_up_sync(0xffffffffu, e, o);
                        if (lane >= o) e += t;
                    }
                    const unsigned m = __ballot_sync(0xffffffffu, i < kmax && run + e >= target);
                    if (m) {
                        kept = base + __ffs(m);
                        break;
                    }
                    run += __shfl_sync(0xffffffffu, e, 31);
                }
            }
            if (min_p > 0.0f) {
                // p_i >= min_p p_0  <=>  l_i >= l_0 + ln(min_p)
                const float floor_l = M + logf(min_p);
                int cnt = 0;
                for (int i = lane; i < kept; i += 32) cnt += cl[i] >= floor_l;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
                kept = max(1, min(kept, cnt));  // sorted: the ones above the floor are a prefix
            }
            // tempered weights over the kept prefix, then the draw
            float wsum = 0.0f;
            for (int i = lane; i < kept; i += 32) wsum += expf((cl[i] - M) / T);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
            // a draft: accepted with its probability, else left out of the draw
            int skip = -1;
            bool took = false;
            if (draft >= 0) {
                for (int base = 0; base < kept && skip < 0; base += 32) {
                    const unsigned m = __ballot_sync(0xffffffffu, base + lane < kept && ci[base + lane] == draft);
                    if (m) skip = base + __ffs(m) - 1;
                }
                const float pd = skip >= 0 ? expf((cl[skip] - M) / T) / wsum : 0.0f;
                const unsigned long long ha = splitmix((unsigned long long)seed ^ splitmix((unsigned long long)ctr + 0xACCE97ull));
                took = (float)((double)(ha >> 11) * (1.0 / 9007199254740992.0)) < pd;
                if (!took && skip >= 0) wsum -= expf((cl[skip] - M) / T);
            }
            const unsigned long long h = splitmix((unsigned long long)seed ^ splitmix((unsigned long long)ctr + 0x51ED27ull));
            const float target = (float)((double)(h >> 11) * (1.0 / 9007199254740992.0)) * wsum;
            int tok = ci[kept - 1] == draft && kept > 1 ? ci[kept - 2] : ci[kept - 1];
            float run = 0.0f;
            for (int base = 0; base < kept && !took; base += 32) {
                const int i = base + lane;
                float e = i < kept && i != skip ? expf((cl[i] - M) / T) : 0.0f;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const float t = __shfl_up_sync(0xffffffffu, e, o);
                    if (lane >= o) e += t;
                }
                const unsigned m = __ballot_sync(0xffffffffu, i < kept && run + e > target);
                if (m) {
                    tok = ci[base + __ffs(m) - 1];
                    break;
                }
                run += __shfl_sync(0xffffffffu, e, 31);
            }
            if (lane == 0) {
                s_tok = took ? draft : tok;
                if (acc) *acc = took;
            }
        }
        __syncthreads();
    } else if (tid == 0 && acc) {
        *acc = draft == s_tok;
    }
    if (tid == 0) {
        out[0] = s_tok;
        if (out2) out2[0] = s_tok;
    }
}

BT_KERNEL void __launch_bounds__(1024) bt_sample(float* __restrict__ x, int n, float T, float top_p, float min_p, int top_k, long long seed,
                                                 long long ctr, const int* __restrict__ pen, int npen, float rp, float pp, float fp, int ban,
                                                 int* __restrict__ out, int* __restrict__ out2) {
    sample_body(x, n, T, top_p, min_p, top_k, seed, ctr, pen, npen, rp, pp, fp, ban, -1, out, out2, nullptr);
}

// Speculative sampling over the rows of a verify pass, a block per row r: logits x + r ld, the seed counter ctr + r,
// penalty pairs pen + r pld (npen[r] of them), draft drafts[r] (-1: none, the row after the last draft); the token
// to out[r] and whether the draft was taken to acc[r].
BT_KERNEL void __launch_bounds__(1024) bt_sample_rows(float* __restrict__ x, int n, long long ld, float T, float top_p, float min_p, int top_k,
                                                      long long seed, long long ctr, const int* __restrict__ pen, int pld, const int* __restrict__ npen,
                                                      float rp, float pp, float fp, int ban, const int* __restrict__ drafts, int* __restrict__ out,
                                                      int* __restrict__ acc) {
    const int r = blockIdx.x;
    sample_body(x + r * ld, n, T, top_p, min_p, top_k, seed, ctr + r, pen + (size_t)r * pld, npen[r], rp, pp, fp, ban, drafts[r], out + r, nullptr, acc + r);
}

// Bring n values and floats to the CPU: first those, then the flag after most of each.
BT_KERNEL void bt_land(const int* __restrict__ values, const float* __restrict__ floats, int n, int most, volatile int* host) {
    if (threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) {
        host[i] = values[i];
        reinterpret_cast<volatile float*>(host)[most + i] = floats[i];
    }
    __threadfence_system();
    host[2 * most] = 1;
}
