// Delta attention, the linear mixer with a recurrent state.
#include "common.cuh"

// ---- KDA (Glm5NextTextLinearAttention) ------------------------------------------------------------
// Depthwise causal conv (kernel K <= 8) + SiLU over T consecutive tokens.
// x, y: [T][n]; state: [n][K-1] previous inputs (oldest first); w: [n][K] (w[0] multiplies the oldest).
// If 0 <= save_at < T, the state after token `save_at` is also written to `save` (speculative rollback).
MP_KERNEL void glm_conv_scan(const float *x, float *state, const float *w, float *y, int T, int n, int K, int save_at,
                            float *save) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float st[7], wc[8];
    for (int j = 0; j < K - 1; j++) st[j] = state[(int64_t) c * (K - 1) + j];
    for (int j = 0; j < K; j++) wc[j] = w[(int64_t) c * K + j];
    for (int t = 0; t < T; t++) {
        const float xn = x[(int64_t) t * n + c];
        float acc = wc[K - 1] * xn;
        for (int j = 0; j < K - 1; j++) acc += wc[j] * st[j];
        for (int j = 0; j < K - 2; j++) st[j] = st[j + 1];
        st[K - 2] = xn;
        y[(int64_t) t * n + c] = acc / (1.f + expf(-acc));
        if (t == save_at)
            for (int j = 0; j < K - 1; j++) save[(int64_t) c * (K - 1) + j] = st[j];
    }
    for (int j = 0; j < K - 1; j++) state[(int64_t) c * (K - 1) + j] = st[j];
}

// Forget gate (Glm5NextTextForgetGate). ssm_a holds -exp(A_log) (llama.cpp convention).
// f, g: [T][H][head_dim]. lower bound lb > -inf: g = lb * sigmoid(exp(A_log) * (f + dt_b));
// else g = -exp(A_log) * softplus(f + dt_b)
MP_KERNEL void glm_kda_gate(const float *f, const float *dt_b, const float *ssm_a, float *g, int64_t n, int head_dim, int H,
                           float lb) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int) (i % ((int64_t) head_dim * H));
    const float a = ssm_a[c / head_dim];
    const float x = f[i] + dt_b[c];
    if (isinf(lb)) {
        const float sp = x > 20.f ? x : log1pf(expf(x));
        g[i] = a * sp;
    } else {
        g[i] = lb * sigmoidf(-a * x);
    }
}

// Recurrent delta-rule scan (recurrent_kimi_delta_attention) over T tokens. One block per head,
// thread j owns column j of the head's [D][D] state in registers for the whole scan.
// S: [H][D][D]; q (l2normed, pre-scaled by 1/sqrt(D)), k (l2normed), v, g (log-decay): [T][H][D];
// beta_logit: [T][H]; out: [T][H][D]. save_at/S_save: state snapshot after token save_at.
template <int D>
__device__ __forceinline__ void kda_scan(float *S, const float *q, const float *k, const float *v, const float *g,
                                                const float *beta_logit, float *out, int T, int H, int save_at,
                                                float *S_save) {
    const int h = blockIdx.x, j = threadIdx.x;
    __shared__ float sq[D], sk[D], sg[D];
    float s[D];
    float *Sh = S + (int64_t) h * D * D;
#pragma unroll
    for (int i = 0; i < D; i++) s[i] = Sh[i * D + j];
    for (int t = 0; t < T; t++) {
        const int64_t base = ((int64_t) t * H + h) * D;
        __syncthreads();
        sq[j] = q[base + j];
        sk[j] = k[base + j];
        sg[j] = expf(g[base + j]);
        __syncthreads();
        const float beta = sigmoidf(beta_logit[(int64_t) t * H + h]);
        float kv = 0.f;
#pragma unroll
        for (int i = 0; i < D; i++) {
            s[i] *= sg[i];
            kv += s[i] * sk[i];
        }
        const float delta = (v[base + j] - kv) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < D; i++) {
            s[i] += sk[i] * delta;
            o += s[i] * sq[i];
        }
        out[base + j] = o;
        if (t == save_at) {
            float *Ss = S_save + (int64_t) h * D * D;
#pragma unroll
            for (int i = 0; i < D; i++) Ss[i * D + j] = s[i];
        }
    }
#pragma unroll
    for (int i = 0; i < D; i++) Sh[i * D + j] = s[i];
}
// Same recurrence for a few tokens (decode / MTP verify): the columns of a head's state are
// independent, so a head is split over D/32 blocks of 32 columns, and each block's 8 warps own
// D/8 rows each (coalesced 128-byte row segments); the two dot products over rows (k.S and q.S)
// are reduced through shared memory. 256 blocks instead of 64, 16 state values per thread.
template <int D>
__device__ __forceinline__ void kda_step(float *S, const float *q, const float *k, const float *v, const float *g,
                                                 const float *beta_logit, float *out, int T, int H, int save_at,
                                                 float *S_save) {
    constexpr int RG = 8, RPT = D / RG;
    const int h = blockIdx.x, lane = threadIdx.x & 31, r = threadIdx.x >> 5;
    const int j = blockIdx.y * 32 + lane, i0 = r * RPT;
    __shared__ float sq[D], sk[D], sg[D], red[RG][32];
    float s[RPT];
    float *Sh = S + (int64_t) h * D * D;
#pragma unroll
    for (int ii = 0; ii < RPT; ii++) s[ii] = Sh[(i0 + ii) * D + j];
    for (int t = 0; t < T; t++) {
        const int64_t base = ((int64_t) t * H + h) * D;
        __syncthreads();
        if (threadIdx.x < D) {
            sq[threadIdx.x] = q[base + threadIdx.x];
            sk[threadIdx.x] = k[base + threadIdx.x];
            sg[threadIdx.x] = expf(g[base + threadIdx.x]);
        }
        const float vj = v[base + j]; // read before `out` (may alias v) is written below
        __syncthreads();
        float kv = 0.f;
#pragma unroll
        for (int ii = 0; ii < RPT; ii++) {
            s[ii] *= sg[i0 + ii];
            kv += s[ii] * sk[i0 + ii];
        }
        red[r][lane] = kv;
        __syncthreads();
        kv = 0.f;
#pragma unroll
        for (int x = 0; x < RG; x++) kv += red[x][lane];
        const float delta = (vj - kv) * sigmoidf(beta_logit[(int64_t) t * H + h]);
        float o = 0.f;
#pragma unroll
        for (int ii = 0; ii < RPT; ii++) {
            s[ii] += sk[i0 + ii] * delta;
            o += s[ii] * sq[i0 + ii];
        }
        __syncthreads(); // everyone has read red (kv) before it is reused
        red[r][lane] = o;
        __syncthreads();
        if (r == 0) {
            o = 0.f;
#pragma unroll
            for (int x = 0; x < RG; x++) o += red[x][lane];
            out[base + j] = o;
        }
        if (t == save_at) {
            float *Ss = S_save + (int64_t) h * D * D;
#pragma unroll
            for (int ii = 0; ii < RPT; ii++) Ss[(i0 + ii) * D + j] = s[ii];
        }
    }
#pragma unroll
    for (int ii = 0; ii < RPT; ii++) Sh[(i0 + ii) * D + j] = s[ii];
}

#define SCAN_ARGS float *S, const float *q, const float *k, const float *v, const float *g, const float *beta_logit, float *out, int T, int H, int save_at, float *S_save

MP_KERNEL void __launch_bounds__(128) glm_kda_scan(SCAN_ARGS) { kda_scan<128>(S, q, k, v, g, beta_logit, out, T, H, save_at, S_save); }
MP_KERNEL void __launch_bounds__(256) glm_kda_step(SCAN_ARGS) { kda_step<128>(S, q, k, v, g, beta_logit, out, T, H, save_at, S_save); }
