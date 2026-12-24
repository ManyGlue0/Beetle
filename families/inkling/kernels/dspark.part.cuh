// DSpark drafter (Inkling 2 Mini's block drafter, llama.cpp `dflash` architecture with the DSpark Markov head).
//
// Drafter: 3 dense layers (D = 2304, 24 q heads / 8 kv heads of 128, NeoX RoPE, SiLU FFN), non-causal attention over
// its own KV cache. Context K/V come from the target's features of every committed token (KV injection); the draft
// block [anchor, mask x k] writes its own K/V at positions pos0.. and attends to the context before the anchor plus
// the whole block. A rank-256 recurrent Markov head then walks the k draft slots, adding a vocabulary bias.

#include "common.cuh"
#include <cuda_bf16.h>

namespace ds {
constexpr int D = 2304, HD = 128, NQ = 24, NKV = 8, R = 256, NJ = 5120;

// sum over a 128-thread block (4 warps)
__device__ __forceinline__ float sum128b(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float s = red[0] + red[1] + red[2] + red[3];
    __syncthreads();
    return s;
}

// NeoX RoPE of one 128-dim head held one value per thread (tid < 128); returns the rotated value of dim tid
__device__ __forceinline__ float rope_neox(float v, int pos, float base, float* sh) {
    const int tid = threadIdx.x;
    sh[tid] = v;
    __syncthreads();
    const int i = tid & 63;
    const float theta = (float)pos * powf(base, -2.0f * (float)i / (float)HD);
    float s, c;
    sincosf(theta, &s, &c);
    const float x1 = sh[i], x2 = sh[i + 64];
    __syncthreads();
    return tid < 64 ? x1 * c - x2 * s : x2 * c + x1 * s;
}
}  // namespace ds

// q / k head norms + RoPE, K/V cache write. Grid (nq + 8 + 8, T), 128 threads; token t sits at position step[1] + t.
//   blocks 0..nq-1: q head (q_norm, rope) in place in q [T][qs]
//   next 8: k head (k_norm, rope) -> Kc[pos]; last 8: v head -> Vc[pos] (caches f16 [cap][1024], ring index pos % cap)
INK_EXTERN void __launch_bounds__(128) ink_ds_qk_rope(float* __restrict__ q, int qs, const float* __restrict__ kv, int kvs, int nq,
                                                      const float* __restrict__ qn, const float* __restrict__ kn, const int* __restrict__ step, float eps,
                                                      float base, __half* __restrict__ Kc, __half* __restrict__ Vc, int cap) {
    using namespace ds;
    __shared__ float red[4], sh[HD];
    const int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, pos = step[1] + t;
    if (b < nq) {
        float v = q[(size_t)t * qs + b * HD + tid];
        v = v * rsqrtf(sum128b(v * v, red) / HD + eps) * qn[tid];
        q[(size_t)t * qs + b * HD + tid] = rope_neox(v, pos, base, sh);
    } else if (gridDim.y - 1 - t >= cap) {
        return;  // a later row of this batch lands on the same ring slot
    } else if (b < nq + NKV) {
        const int h = b - nq;
        float v = kv[(size_t)t * kvs + h * HD + tid];
        v = v * rsqrtf(sum128b(v * v, red) / HD + eps) * kn[tid];
        Kc[(size_t)(pos % cap) * (NKV * HD) + h * HD + tid] = __float2half(rope_neox(v, pos, base, sh));
    } else {
        const int h = b - nq - NKV;
        Vc[(size_t)(pos % cap) * (NKV * HD) + h * HD + tid] = __float2half(kv[(size_t)t * kvs + NKV * HD + h * HD + tid]);
    }
}

// Non-causal block attention (pos0 = step[1]): query t (head blockIdx.x) attends to positions [lo, pos0 + T), lo = max(0, pos0 - win)
// (win = 0: no window). Grid (nq, T), 128 threads = 4 warps splitting the keys; lane l holds dims 4l..4l+3.
// Writes att [T][nq * 128] as q8_1 (values + one scale per 32) for the output projection.
INK_EXTERN void __launch_bounds__(128) ink_ds_attn(const float* __restrict__ q, int qs, int nq, const __half* __restrict__ Kc, const __half* __restrict__ Vc,
                                                   int cap, const int* __restrict__ step, int T, int win, int8_t* __restrict__ oq, float* __restrict__ od) {
    using namespace ds;
    const int pos0 = step[1];
    __shared__ float sm[4], sl[4], so[4][HD];
    const int h = blockIdx.x, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = h / (nq / NKV);
    const float scale = rsqrtf((float)HD);
    const float4 qv = *reinterpret_cast<const float4*>(q + (size_t)t * qs + h * HD + 4 * lane);
    const int lo = win > 0 ? max(0, pos0 - win) : 0, hi = pos0 + T;
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int p = lo + warp; p < hi; p += 4) {
        const size_t off = (size_t)(p % cap) * (NKV * HD) + kvh * HD + 4 * lane;
        const __half2* kp = reinterpret_cast<const __half2*>(Kc + off);
        const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]);
        const float s = warp_sum(qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y) * scale;
        const float mn = fmaxf(m, s);
        const float c = __expf(m - mn), e = __expf(s - mn);
        const __half2* vp = reinterpret_cast<const __half2*>(Vc + off);
        const float2 v01 = __half22float2(vp[0]), v23 = __half22float2(vp[1]);
        l = l * c + e;
        a0 = a0 * c + e * v01.x;
        a1 = a1 * c + e * v01.y;
        a2 = a2 * c + e * v23.x;
        a3 = a3 * c + e * v23.y;
        m = mn;
    }
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    so[warp][4 * lane] = a0;
    so[warp][4 * lane + 1] = a1;
    so[warp][4 * lane + 2] = a2;
    so[warp][4 * lane + 3] = a3;
    __syncthreads();
    const int d = threadIdx.x;
    const float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float L = 0.0f, o = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float c = sm[w] == -INFINITY ? 0.0f : __expf(sm[w] - M);
        L += sl[w] * c;
        o += so[w][d] * c;
    }
    o = L > 0.0f ? o / L : 0.0f;
    // q8_1: one scale per 32 values (= one warp)
    float amax = fabsf(o);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
    const float id = amax == 0.0f ? 0.0f : 127.0f / amax;
    const size_t e = (size_t)t * (nq * HD) + h * HD + d;
    oq[e] = (int8_t)__float2int_rn(o * id);
    if (lane == 0) od[e / 32] = amax / 127.0f;
}

// x += y (n floats)
INK_EXTERN void ink_ds_add(float* __restrict__ x, const float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// h = silu(gate) * up from gu [T][2F] (gate | up), quantized q8_1 into hq [T][F] / hd [T][F/32].
// Grid (F / 256, T), 256 threads: warp = one group of 32.
INK_EXTERN void ink_ds_swiglu_q8(const float* __restrict__ gu, int F, int8_t* __restrict__ hq, float* __restrict__ hd) {
    const int t = blockIdx.y, f = blockIdx.x * blockDim.x + threadIdx.x;
    const float g = gu[(size_t)t * 2 * F + f], u = gu[(size_t)t * 2 * F + F + f];
    const float h = g / (1.0f + __expf(-g)) * u;
    float amax = fabsf(h);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
    const float id = amax == 0.0f ? 0.0f : 127.0f / amax;
    hq[(size_t)t * F + f] = (int8_t)__float2int_rn(h * id);
    if ((threadIdx.x & 31) == 0) hd[((size_t)t * F + f) / 32] = amax / 127.0f;
}

// Feature mix + norm: y[t] = rms_norm(sum_i a[i] feat[i][t]) * w, feat [4][T][D] (tap-major, stride T*D);
// optional q8_1 copy (yq / yd). Grid (T), 768 threads (3 values each).
INK_EXTERN void __launch_bounds__(768) ink_ds_mix4(const float* __restrict__ feat, int T, float a0, float a1, float a2, float a3,
                                                    const float* __restrict__ w, float eps, float* __restrict__ y, int8_t* __restrict__ yq,
                                                    float* __restrict__ yd) {
    using namespace ds;
    __shared__ float red[24];
    const int t = blockIdx.x;
    const size_t st = (size_t)T * D;
    float v[3], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const size_t i = (size_t)t * D + threadIdx.x + j * 768;
        v[j] = a0 * feat[i] + a1 * feat[st + i] + a2 * feat[2 * st + i] + a3 * feat[3 * st + i];
        ss += v[j] * v[j];
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 24; ++k) tot += red[k];
    const float inv = rsqrtf(tot / D + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int c = threadIdx.x + j * 768;
        const float o = v[j] * inv * w[c];
        y[(size_t)t * D + c] = o;
        if (yq) {
            float amax = fabsf(o);
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
            const float id = amax == 0.0f ? 0.0f : 127.0f / amax;
            yq[(size_t)t * D + c] = (int8_t)__float2int_rn(o * id);
            if ((threadIdx.x & 31) == 0) yd[((size_t)t * D + c) / 32] = amax / 127.0f;
        }
    }
}

// The Markov head goes from guess to guess and corrects the logits of each for the token before:
//   joint = W [3R][NJ] . [state | w1[token before] | hidden | context] + b,  state = 0 at first
//   state = c + g (state - c),  g = sigmoid(joint[0..R)),  c = tanh(joint[R..2R))
//   logits[v] = softcap(base[v] + b2[v] + W2[v] . tanh(joint[2R..3R)))
// What does not depend on the token before is done for all guesses at once, and only the best tokens by base + b2 are
// compared.

// parts[t] = W[.][2R..] . [hidden[t] | context] + b, t < T <= 8, rows of 3R. Grid (3R / 8), 256 threads: a warp per row.
INK_EXTERN void __launch_bounds__(256) ink_ds_joint_rows(const float* __restrict__ hidden, const float* __restrict__ context,
                                                         const __nv_bfloat16* __restrict__ W, const float* __restrict__ b, int T,
                                                         float* __restrict__ parts) {
    using namespace ds;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * NJ + 2 * R);  // 8 bf16 per uint4
    float acc[8] = {}, same = 0.0f;
    // 9 rounds over the hidden rows, 9 over the context
    for (int i = lane; i < D / 8; i += 32) {
        const uint4 u = __ldg(wr + i), v = __ldg(wr + D / 8 + i);
        const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);
        const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(hu[k]), g = __bfloat1622float2(hv[k]);
            const float2 c = __ldg(reinterpret_cast<const float2*>(context) + 4 * i + k);
            same = fmaf(g.x, c.x, fmaf(g.y, c.y, same));
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t >= T) continue;
                const float2 x = __ldg(reinterpret_cast<const float2*>(hidden + (size_t)t * D) + 4 * i + k);
                acc[t] = fmaf(f.x, x.x, fmaf(f.y, x.y, acc[t]));
            }
        }
    }
    same = warp_sum(same) + b[row];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= T) continue;
        const float v = warp_sum(acc[t]);
        if (lane == 0) parts[t * 3 * R + row] = v + same;
    }
}

// logits[t][v] += b2[v], v < V. Grid (ceil(V / 256), T), 256 threads.
INK_EXTERN void ink_ds_add_bias(float* __restrict__ logits, int stride, const float* __restrict__ b2, int V) {
    const int v = blockIdx.x * 256 + threadIdx.x;
    if (v < V) logits[(size_t)blockIdx.y * stride + v] += b2[v];
}

// joint = W[.][0..2R) . [state | w1[token]] + part. Grid (3R / 8), 256 threads.
INK_EXTERN void __launch_bounds__(256) ink_ds_joint(const float* __restrict__ state, int first, const __nv_bfloat16* __restrict__ w1,
                                                    const int* __restrict__ token, const __nv_bfloat16* __restrict__ W,
                                                    const float* __restrict__ part, float* __restrict__ joint) {
    using namespace ds;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * NJ) + lane;
    const uint4 u = __ldg(wr), v = __ldg(wr + 32);
    const uint4 e = __ldg(reinterpret_cast<const uint4*>(w1 + (size_t)*token * R) + lane);
    const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&v);
    const __nv_bfloat162* he = reinterpret_cast<const __nv_bfloat162*>(&e);
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 g = __bfloat1622float2(hv[k]), x = __bfloat1622float2(he[k]);
        acc = fmaf(g.x, x.x, fmaf(g.y, x.y, acc));
        if (!first) {
            const float2 f = __bfloat1622float2(hu[k]), y = reinterpret_cast<const float2*>(state)[4 * lane + k];
            acc = fmaf(f.x, y.x, fmaf(f.y, y.y, acc));
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) joint[row] = acc + part[row];
}

// The new state, and of the BEST tokens ids with base + b2 in values the likeliest one, with its share of their softmax to
// chance. One block of 512 threads, a warp per token.
INK_EXTERN void ink_ds_pick(float* __restrict__ state, int first, const float* __restrict__ joint, const __nv_bfloat16* __restrict__ W2,
                            const int* __restrict__ ids, const float* __restrict__ values, float cap, int* __restrict__ token,
                            float* __restrict__ chance) {
    using namespace ds;
    constexpr int BEST = 16;
    __shared__ float markov[R], score[BEST];
    const int i = threadIdx.x, warp = i >> 5, lane = i & 31;
    if (i < R) {
        const float g = 1.0f / (1.0f + __expf(-joint[i])), c = tanhf(joint[R + i]);
        state[i] = c + g * ((first ? 0.0f : state[i]) - c);
        markov[i] = tanhf(joint[2 * R + i]);
    }
    __syncthreads();
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(W2 + (size_t)ids[warp] * R) + lane);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(h[k]);
        acc = fmaf(f.x, markov[8 * lane + 2 * k], fmaf(f.y, markov[8 * lane + 2 * k + 1], acc));
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const float z = values[warp] + acc;
        score[warp] = cap > 0.0f ? cap * tanhf(z / cap) : z;
    }
    __syncthreads();
    if (i == 0) {
        int best = 0;
        for (int j = 1; j < BEST; ++j)
            if (score[j] > score[best]) best = j;
        float sum = 0.0f;
        for (int j = 0; j < BEST; ++j) sum += expf(score[j] - score[best]);
        *token = ids[best];
        *chance = 1.0f / sum;
    }
}

// Commit deferred short-conv states: state <- the last 3 of (state, x[0..n)) for every (state, x, ch) entry.
// Grid (ceil(maxch / 256), entries), 256 threads. x rows are ch apart.
struct ConvCommit {
    float* state[64];
    const float* x[64];
    int ch[64];
};
INK_EXTERN void ink_conv_commit(ConvCommit a, int n) {
    const int e = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x, ch = a.ch[e];
    if (c >= ch || n <= 0) return;
    float* st = a.state[e];
    const float* x = a.x[e];
    float v[3];
#pragma unroll
    for (int m = 3; m >= 1; --m) {
        const int j = n - m;  // input index; negative: from the old state
        v[3 - m] = j >= 0 ? x[(size_t)j * ch + c] : st[(3 + j) * ch + c];
    }
    st[c] = v[0];
    st[ch + c] = v[1];
    st[2 * ch + c] = v[2];
}

// Per-row sampler steps of a verify pass: row r = token at position step[1] + r; ink_sample with steps[4r..] writes
// its token to hist[r]. One thread per row.
INK_EXTERN void ink_spec_steps(const int* __restrict__ step, int* __restrict__ steps, int n) {
    const int r = threadIdx.x;
    if (r < n) {
        steps[4 * r] = 0;
        steps[4 * r + 1] = step[1] + r;
        steps[4 * r + 2] = r;
        steps[4 * r + 3] = 0;
    }
}
