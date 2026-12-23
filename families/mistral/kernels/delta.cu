// Mistral 5's DeltaNet: a linear attention whose state takes three updates for every token.
//
// A head has a state S of 128 keys by 64 values. For a token with keys k0..k2, values v0..v2 and weights b0..b2 it becomes
//   S = decay S;  for each i: S += k_i d_i with d_i = b_i (v_i - k_i^T S),
// and the output is q^T S. One after the other that is a sum over the keys of the head for every update and one more for
// the output, each waiting for the one before. But k_i^T S before update i is k_i^T of the old state plus what the updates
// before it added, which are products of keys with each other. So all four sums are taken of the old state at once.
#include "activations.cuh"

constexpr int KEYS = 128, VALUES = 64, UPDATES = 3;
// k1 k0, k2 k0, k2 k1, q k0, q k1, q k2
constexpr int GRAMS = 6;

// Divide the queries and keys of a head by their length, and the queries also by sqrt(128), in place, and write the products
// of them with each other to grams [T][H][6]. conv: [T][C], each row [q (H) | k0 (H) | k1 (H) | k2 (H) | v0.. (H 64 each)].
// Grid (H, T), 128 threads.
BT_KERNEL void __launch_bounds__(128) ms_delta_norm(float* __restrict__ conv, int C, float* __restrict__ grams, float eps) {
    const int h = blockIdx.x, H = gridDim.x, i = threadIdx.x;
    float* row = conv + (size_t)blockIdx.y * C;
    float v[1 + UPDATES], by[1 + UPDATES];
#pragma unroll
    for (int k = 0; k <= UPDATES; ++k) {
        v[k] = row[(k * H + h) * KEYS + i];
        by[k] = rsqrtf(block_sum(v[k] * v[k]) + eps) * (k == 0 ? rsqrtf((float)KEYS) : 1.0f);
        v[k] *= by[k];
        row[(k * H + h) * KEYS + i] = v[k];
    }
    const float g[GRAMS] = {block_sum(v[2] * v[1]), block_sum(v[3] * v[1]), block_sum(v[3] * v[2]),
                            block_sum(v[0] * v[1]), block_sum(v[0] * v[2]), block_sum(v[0] * v[3])};
    if (i < GRAMS) grams[((size_t)blockIdx.y * H + h) * GRAMS + i] = g[i];
}

// The recurrence, grid (H, 2, 1), 128 threads: a block has 32 of a head's values, a warp 32 of its keys, and the state stays
// in registers throughout. raw: [T][ldr], each row [b0 (H) | b1 (H) | b2 (H) | alpha (H)] before their functions; the
// logarithm of the decay is a softplus(alpha + db), and at least `least` if that is negative. S [H][128][64], o [T][H][64].
// slots: the state after each of the first ns tokens. With a row table rt the grid is (H, 2, T), and row t is the next token
// of stream rt[2 t], whose state is sstride values after the one before.
BT_KERNEL void __launch_bounds__(128) ms_delta(const float* __restrict__ conv, int C, const float* __restrict__ grams, const float* __restrict__ raw,
                                               int ldr, const float* __restrict__ db, const float* __restrict__ a, float least,
                                               float* __restrict__ S, int64_t sstride, const int* __restrict__ rt, float* __restrict__ o, int T,
                                               float* __restrict__ slots, int ns) {
    constexpr int ROWS = KEYS / 4;
    const int h = blockIdx.x, H = gridDim.x, i = threadIdx.x, lane = i & 31, w = i >> 5, j = 32 * blockIdx.y + lane;
    const int t0 = blockIdx.z, end = rt ? t0 + 1 : T;
    if (rt) S += rt[2 * t0] * sstride;
    // three rounds of keys: one that others still read, the current one, and the next
    __shared__ float keys[3][1 + UPDATES][KEYS], red[2][1 + UPDATES][4][32];
    const auto stage = [&](int t, int b) {
        const float* row = conv + (size_t)t * C;
#pragma unroll
        for (int k = 0; k <= UPDATES; ++k) keys[b][k][i] = row[(k * H + h) * KEYS + i];
    };
    float* Sh = S + ((size_t)h * KEYS + ROWS * w) * VALUES + j;
    float s[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) s[r] = Sh[r * VALUES];
    const float ah = a[h], dbh = db[h];
    int now = 0;
    stage(t0, now);
    __syncthreads();
    for (int t = t0; t < end; ++t) {
        const int next = now == 2 ? 0 : now + 1, r2 = t & 1;
        float sums[1 + UPDATES] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int k = 0; k <= UPDATES; ++k) sums[k] += s[r] * keys[now][k][ROWS * w + r];
#pragma unroll
        for (int k = 0; k <= UPDATES; ++k) red[r2][k][w][lane] = sums[k];
        if (t + 1 < end) stage(t + 1, next);
        const float* vs = conv + (size_t)t * C + (size_t)(1 + UPDATES) * H * KEYS + h * VALUES + j;
        const float* rw = raw + (size_t)t * ldr + h;
        const float* g = grams + ((size_t)t * H + h) * GRAMS;
        const float x = rw[UPDATES * H] + dbh;
        float log_decay = ah * (x > 20.0f ? x : log1pf(expf(x)));
        if (least < 0.0f) log_decay = fminf(fmaxf(log_decay, least), 0.0f);
        const float decay = expf(log_decay);
        const float v0 = vs[0], v1 = vs[H * VALUES], v2 = vs[2 * H * VALUES];
        const float b0 = sigm(rw[0]), b1 = sigm(rw[H]), b2 = sigm(rw[2 * H]);
        const float g10 = g[0], g20 = g[1], g21 = g[2], q0 = g[3], q1 = g[4], q2 = g[5];
        __syncthreads();
#pragma unroll
        for (int k = 0; k <= UPDATES; ++k)
            sums[k] = (red[r2][k][0][lane] + red[r2][k][1][lane] + red[r2][k][2][lane] + red[r2][k][3][lane]) * decay;
        const float d0 = b0 * (v0 - sums[1]);
        const float d1 = b1 * (v1 - sums[2] - g10 * d0);
        const float d2 = b2 * (v2 - sums[3] - g20 * d0 - g21 * d1);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int at = ROWS * w + r;
            s[r] = s[r] * decay + keys[now][1][at] * d0 + keys[now][2][at] * d1 + keys[now][3][at] * d2;
        }
        if (w == 0) o[((size_t)t * H + h) * VALUES + j] = sums[0] + q0 * d0 + q1 * d1 + q2 * d2;
        if (t < ns) {
            float* to = slots + (size_t)t * H * KEYS * VALUES + (Sh - S);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) to[r * VALUES] = s[r];
        }
        now = next;
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) Sh[r * VALUES] = s[r];
}

// The output of each head times silu(gate), then divided by its root mean square and times w, as quantized activations.
// Grid (H, T), 64 threads. o [T][H][64], the rows of gate ldg apart.
BT_KERNEL void __launch_bounds__(64) ms_delta_out(const float* __restrict__ o, const float* __restrict__ gate, int ldg, const float* __restrict__ w,
                                                  int8_t* __restrict__ xq, float* __restrict__ xd, float eps) {
    const int c = blockIdx.x * VALUES + threadIdx.x;
    const size_t at = (size_t)blockIdx.y * gridDim.x * VALUES + c;
    const float v = o[at] * siluf(gate[(size_t)blockIdx.y * ldg + c]);
    const float r = v / sqrtf(block_sum(v * v) / VALUES + eps) * w[c];
    const float amax = warp_max(fabsf(r));
    const float d = amax / 127.0f;
    xq[at] = amax == 0.0f ? 0 : (int8_t)roundf(r / d);
    if ((threadIdx.x & 31) == 0) xd[at >> 5] = d;
}

// All of it from the conv on for the next token of one stream. Grid (H), 256 threads: a warp has 32 of the 64 values and 32
// of the 128 keys. row: [C] conv inputs | gate [H][64] | b0 (H) | b1 (H) | b2 (H) | alpha (H). cs: the last K - 1 inputs of
// the conv, oldest first, which become those after this token. The output as in ms_delta_out.
BT_KERNEL void __launch_bounds__(256) ms_delta_one(const float* __restrict__ row, int C, float* __restrict__ cs, const float* __restrict__ cw, int K,
                                                   const float* __restrict__ db, const float* __restrict__ a, float least, float* __restrict__ S,
                                                   const float* __restrict__ nw, int8_t* __restrict__ xq, float* __restrict__ xd, float eps_keys,
                                                   float eps) {
    constexpr int ROWS = 32, SUMS = 1 + UPDATES + GRAMS;
    const int h = blockIdx.x, H = gridDim.x, i = threadIdx.x, lane = i & 31, quarter = i >> 5 & 3, half = i >> 7, j = 32 * half + lane;
    __shared__ float keys[1 + UPDATES][KEYS], values[UPDATES][VALUES], first[SUMS][4], red[1 + UPDATES][4][VALUES], squares[2];
    const auto conv = [&](int c) {
        const float x = row[c];
        float acc = cw[c * K + K - 1] * x;
        for (int k = 0; k < K - 1; ++k) {
            const float old = cs[(size_t)k * C + c];
            acc += cw[c * K + k] * old;
            if (k) cs[(size_t)(k - 1) * C + c] = old;
        }
        cs[(size_t)(K - 2) * C + c] = x;
        return siluf(acc);
    };
    float* Sh = S + ((size_t)h * KEYS + ROWS * quarter) * VALUES + j;
    float s[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) s[r] = Sh[r * VALUES];
    if (half == 0) {
        // the keys, and the sums of their squares and products with each other
        float v[1 + UPDATES];
#pragma unroll
        for (int k = 0; k <= UPDATES; ++k) keys[k][i] = v[k] = conv((k * H + h) * KEYS + i);
        const float sums[SUMS] = {v[0] * v[0], v[1] * v[1], v[2] * v[2], v[3] * v[3], v[2] * v[1],
                                  v[3] * v[1], v[3] * v[2], v[0] * v[1], v[0] * v[2], v[0] * v[3]};
#pragma unroll
        for (int k = 0; k < SUMS; ++k) {
            const float sum = warp_sum(sums[k]);
            if (lane == 0) first[k][quarter] = sum;
        }
    } else if (i - KEYS < VALUES) {
#pragma unroll
        for (int u = 0; u < UPDATES; ++u) values[u][i - KEYS] = conv((1 + UPDATES) * H * KEYS + (u * H + h) * VALUES + i - KEYS);
    }
    __syncthreads();
    float whole[SUMS], by[1 + UPDATES], sums[1 + UPDATES];
#pragma unroll
    for (int k = 0; k < SUMS; ++k) whole[k] = first[k][0] + first[k][1] + first[k][2] + first[k][3];
#pragma unroll
    for (int k = 0; k <= UPDATES; ++k) {
        by[k] = rsqrtf(whole[k] + eps_keys) * (k == 0 ? rsqrtf((float)KEYS) : 1.0f);
        sums[k] = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) sums[k] += s[r] * keys[k][ROWS * quarter + r];
        red[k][quarter][j] = sums[k];
    }
    __syncthreads();
    const float* rw = row + C + H * VALUES + h;
    const float x = rw[UPDATES * H] + db[h];
    float log_decay = a[h] * (x > 20.0f ? x : log1pf(expf(x)));
    if (least < 0.0f) log_decay = fminf(fmaxf(log_decay, least), 0.0f);
    const float decay = expf(log_decay);
#pragma unroll
    for (int k = 0; k <= UPDATES; ++k) sums[k] = (red[k][0][j] + red[k][1][j] + red[k][2][j] + red[k][3][j]) * decay * by[k];
    const float g10 = whole[4] * by[2] * by[1], g20 = whole[5] * by[3] * by[1], g21 = whole[6] * by[3] * by[2];
    const float q0 = whole[7] * by[0] * by[1], q1 = whole[8] * by[0] * by[2], q2 = whole[9] * by[0] * by[3];
    const float d0 = sigm(rw[0]) * (values[0][j] - sums[1]);
    const float d1 = sigm(rw[H]) * (values[1][j] - sums[2] - g10 * d0);
    const float d2 = sigm(rw[2 * H]) * (values[2][j] - sums[3] - g20 * d0 - g21 * d1);
    const float e0 = by[1] * d0, e1 = by[2] * d1, e2 = by[3] * d2;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int at = ROWS * quarter + r;
        Sh[r * VALUES] = s[r] * decay + keys[1][at] * e0 + keys[2][at] * e1 + keys[3][at] * e2;
    }
    const int c = h * VALUES + j;
    const float o = (sums[0] + q0 * d0 + q1 * d1 + q2 * d2) * siluf(row[C + c]);
    const float ss = warp_sum(o * o);
    if (quarter == 0 && lane == 0) squares[half] = ss;
    __syncthreads();
    if (quarter) return;
    const float r = o / sqrtf((squares[0] + squares[1]) / VALUES + eps) * nw[c];
    const float amax = warp_max(fabsf(r));
    const float d = amax / 127.0f;
    xq[c] = amax == 0.0f ? 0 : (int8_t)roundf(r / d);
    if (lane == 0) xd[c >> 5] = d;
}
