// The causal convs and Gated DeltaNet over the tokens of a chunk.
#include "activations.cuh"

// qw_conv: the causal conv over T tokens: in[t][c] (rows ld_in apart), out[t][c] (rows ld_out apart); the state (the
// last (K-1) dil inputs, oldest first, [hist][C]) supplies the inputs before token 0. Grid (C / 256, T): a thread
// per (channel, token); qw_conv_state then moves the state on.
BT_KERNEL void qw_conv(const float* __restrict__ in, int ld_in, const float* __restrict__ state, const float* __restrict__ w, float* __restrict__ out,
                         int ld_out, int C, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    float acc = w[c * K + K - 1] * in[(size_t)t * ld_in + c];
    for (int k = 0; k < K - 1; ++k) {
        const int src = t - (K - 1 - k) * dil;
        acc += w[c * K + k] * (src >= 0 ? in[(size_t)src * ld_in + c] : state[(size_t)(hist + src) * C + c]);
    }
    out[(size_t)t * ld_out + c] = siluf(acc);
}

// The conv state after T tokens: the last hist inputs (thread per channel).
BT_KERNEL void qw_conv_state(const float* __restrict__ in, int ld_in, float* __restrict__ state, int C, int K, int dil, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    // input T - hist + j: from the batch, or from the old state (index T + j > j, not yet overwritten)
    for (int j = 0; j < hist; ++j) {
        const int src = T - hist + j;
        state[(size_t)j * C + c] = src >= 0 ? in[(size_t)src * ld_in + c] : state[(size_t)(T + j) * C + c];
    }
}

// l2 norm of every q and k head of the conv output conv [T][ld] = [q (nk heads) | k (nk) | v]: x / sqrt(sum x^2 +
// eps), q also times 1/sqrt(128) (as qw_deltanet). Grid (2 nk, T), 128 threads; in place.
BT_KERNEL void __launch_bounds__(128) qw_l2norm_qk(float* __restrict__ conv, int ld, int nk, float eps) {
    float* p = conv + (size_t)blockIdx.y * ld + blockIdx.x * 128;
    const float v = p[threadIdx.x];
    const float ss = block_sum(v * v);
    p[threadIdx.x] = v / sqrtf(ss + eps) * ((int)blockIdx.x < nk ? rsqrtf(128.0f) : 1.0f);
}

// qw_conv, qw_conv_slots with ns > 0, qw_conv_state and with nk > 0 qw_l2norm_qk in one, for T <= 8 tokens. Grid C / 256,
// 256 threads, one per channel.
BT_KERNEL void __launch_bounds__(256) qw_conv_tokens(const float* __restrict__ in, int ld_in, float* __restrict__ state, const float* __restrict__ w,
                                                     float* __restrict__ out, int ld_out, int C, int K, int dil, int T, float* __restrict__ slots,
                                                     int ns, int nk, float eps) {
    const int c = blockIdx.x * 256 + threadIdx.x, hist = (K - 1) * dil, warp = threadIdx.x >> 5;
    const bool normed = (int)blockIdx.x < nk;  // two heads of 128 to a block, first the queries and then the keys
    float y[8] = {};
    if (c < C) {
        // input t of the channel, t >= -hist
        const auto input = [&](int t) { return t >= 0 ? in[(size_t)t * ld_in + c] : state[(size_t)(hist + t) * C + c]; };
        for (int t = 0; t < T; ++t) {
            float acc = w[c * K + K - 1] * input(t);
            for (int k = 0; k < K - 1; ++k) acc += w[c * K + k] * input(t - (K - 1 - k) * dil);
            y[t] = siluf(acc);
            if (!normed) out[(size_t)t * ld_out + c] = y[t];
        }
        for (int t = 0; t < ns; ++t)
            for (int j = 0; j < hist; ++j) slots[((size_t)t * hist + j) * C + c] = input(t + 1 - hist + j);
        // from the inputs, or from the old state (index T + j > j, not yet overwritten)
        for (int j = 0; j < hist; ++j) state[(size_t)j * C + c] = input(T - hist + j);
    }
    if (!normed) return;
    __shared__ float part[8][8];
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(y[t] * y[t]);
        if ((threadIdx.x & 31) == 0) part[t][warp] = v;
    }
    __syncthreads();
    const int first = warp & 4;
    for (int t = 0; t < T; ++t) {
        const float ss = part[t][first] + part[t][first + 1] + part[t][first + 2] + part[t][first + 3];
        out[(size_t)t * ld_out + c] = y[t] / sqrtf(ss + eps) * (2 * (int)blockIdx.x < nk ? rsqrtf(128.0f) : 1.0f);
    }
}

// The recurrence of qw_deltanet over T tokens (q, k already normalized by qw_l2norm_qk): grid (nv, 4), 128
// threads, the block's 128 x 32 slice of the state in registers throughout. conv [T][ldc], ba [T][ldba] =
// [beta (nv) | alpha (nv)], o [T][nv 128]. Two barriers per token: q / k of the next token are staged in the other
// half of the double buffers before the first.
__device__ __forceinline__ void deltanet_run(const float* __restrict__ conv, int ldc, const float* __restrict__ ba, int ldba,
                                             const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, float* __restrict__ S,
                                             float* __restrict__ o, int nk, int nv, int T, float* __restrict__ slots, int ns) {
    constexpr int DH = 128;
    const int h = blockIdx.x, kh = h % nk, t = threadIdx.x, lane = t & 31, w = t >> 5, j = 32 * blockIdx.y + lane;
    __shared__ float qs[2][DH], ks[2][DH], red[2][4][32], red2[2][4][32];
    float* Sh = S + (size_t)h * DH * DH + (size_t)(32 * w) * DH + j;
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = Sh[i * DH];
    const float A = ssm_a[h], db = dt_bias[h];
    qs[0][t] = conv[kh * DH + t];
    ks[0][t] = conv[(nk + kh) * DH + t];
    __syncthreads();
    for (int tk = 0; tk < T; ++tk) {
        const int b = tk & 1;
        const float* ct = conv + (size_t)tk * ldc;
        const float v = ct[2 * nk * DH + h * DH + j];
        const float beta = sigm(ba[(size_t)tk * ldba + h]);
        const float a = ba[(size_t)tk * ldba + nv + h] + db;
        const float sp = a > 20.0f ? a : log1pf(expf(a));
        const float decay = expf(sp * A);
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) kv += s[i] * ks[b][32 * w + i];
        red[b][w][lane] = kv;
        if (tk + 1 < T) {
            qs[b ^ 1][t] = ct[ldc + kh * DH + t];
            ks[b ^ 1][t] = ct[ldc + (nk + kh) * DH + t];
        }
        __syncthreads();
        kv = red[b][0][lane] + red[b][1][lane] + red[b][2][lane] + red[b][3][lane];
        const float delta = (v - decay * kv) * beta;
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            s[i] = s[i] * decay + ks[b][32 * w + i] * delta;
            acc += s[i] * qs[b][32 * w + i];
        }
        red2[b][w][lane] = acc;
        __syncthreads();
        if (w == 0) o[(size_t)tk * nv * DH + h * DH + j] = red2[b][0][lane] + red2[b][1][lane] + red2[b][2][lane] + red2[b][3][lane];
        if (tk < ns) {
            // the state after this token, for a speculative rollback (slots [ns][nv][128][128])
            float* St = slots + (size_t)tk * nv * DH * DH + (Sh - S);
#pragma unroll
            for (int i = 0; i < 32; ++i) St[i * DH] = s[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) Sh[i * DH] = s[i];
}

BT_KERNEL void __launch_bounds__(128) qw_deltanet_seq(const float* __restrict__ conv, int ldc, const float* __restrict__ ba, int ldba,
                                                      const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, float* __restrict__ S,
                                                      float* __restrict__ o, int nk, int nv, int T, float* __restrict__ slots, int ns) {
    deltanet_run(conv, ldc, ba, ldba, dt_bias, ssm_a, S, o, nk, nv, T, slots, ns);
}

// qw_delta_out over T tokens: grid (nv, T), 128 threads. o [T][nv 128], z rows ldz apart; q8_1 out [T][nv 128]. The
// gate is the sigmoid of z, or its silu.
BT_KERNEL void __launch_bounds__(128) qw_delta_out(const float* __restrict__ o, const float* __restrict__ z, int ldz, const float* __restrict__ norm_w,
                                                     int8_t* __restrict__ xq, float* __restrict__ xd, float eps, int silu) {
    constexpr int DH = 128;
    const size_t i = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * DH + threadIdx.x;
    const float v = o[i];
    const float so = block_sum(v * v);
    const float gate = z[(size_t)blockIdx.y * ldz + blockIdx.x * DH + threadIdx.x];
    const float r = v / sqrtf(so / DH + eps) * norm_w[threadIdx.x] * (silu ? siluf(gate) : sigm(gate));
    const float amax = warp_max(fabsf(r));
    const float d = amax / 127.0f;
    xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(r / d);
    if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
}

// Before qw_conv_state, for taking drafts back: the state after each of the first ns tokens, slots [ns][hist][C].
BT_KERNEL void qw_conv_slots(const float* __restrict__ in, int ld_in, const float* __restrict__ state, float* __restrict__ slots, int C, int K, int dil,
                             int ns) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    for (int t = 0; t < ns; ++t)
        for (int j = 0; j < hist; ++j) {
            const int src = t + 1 - hist + j;
            slots[((size_t)t * hist + j) * C + c] = src >= 0 ? in[(size_t)src * ld_in + c] : state[(size_t)(hist + src) * C + c];
        }
}

// A pass over several streams: row t is the next token of stream rt[2 t], at position rt[2 t + 1]. A buffer of the
// streams' state holds one stream after the other, here sstride floats each. qw_conv, then qw_conv_state, with one
// token per row. Grid (C / 256, T).
BT_KERNEL void qw_conv_rows(const float* __restrict__ in, int ld_in, float* __restrict__ state, int sstride, const float* __restrict__ w,
                           float* __restrict__ out, int ld_out, int C, int K, int dil, const int* __restrict__ rt) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    float* st = state + (size_t)rt[2 * t] * sstride;
    const int hist = (K - 1) * dil;
    const float x = in[(size_t)t * ld_in + c];
    float acc = w[c * K + K - 1] * x;
    for (int k = 0; k < K - 1; ++k) acc += w[c * K + k] * st[(size_t)(hist - (K - 1 - k) * dil) * C + c];
    out[(size_t)t * ld_out + c] = siluf(acc);
    // the state after the token: the inputs one later (each slot read before it is overwritten)
    for (int j = 0; j + 1 < hist; ++j) st[(size_t)j * C + c] = st[(size_t)(j + 1) * C + c];
    if (hist > 0) st[(size_t)(hist - 1) * C + c] = x;
}

// qw_deltanet_seq with one token per row. Grid (nv, 4, T).
BT_KERNEL void __launch_bounds__(128) qw_deltanet_rows(const float* __restrict__ conv, int ldc, const float* __restrict__ ba, int ldba,
                                                      const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, float* __restrict__ S,
                                                      long long sstride, float* __restrict__ o, int nk, int nv, const int* __restrict__ rt) {
    const int t = blockIdx.z;
    deltanet_run(conv + (size_t)t * ldc, ldc, ba + (size_t)t * ldba, ldba, dt_bias, ssm_a, S + (size_t)rt[2 * t] * sstride, o + (size_t)t * nv * 128, nk,
                 nv, 1, nullptr, 0);
}
