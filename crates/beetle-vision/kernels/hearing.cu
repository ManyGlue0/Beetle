// Encoders of sound. Rows are moments of a sound, one after the other. As in vision.cu they are f16 between the kernels but
// for the sums that every block adds to.
#include "common.cuh"

namespace {
enum Act { PLAIN, RELU, SILU };
__device__ __forceinline__ float act(float v, int kind) { return kind == RELU ? fmaxf(v, 0.0f) : kind == SILU ? v * sigmoidf(v) : v; }
}  // namespace

// A convolution over 3 x 3 moments and frequencies in steps of two, with zeros around: x [T][F][in] after `before` ->
// out [ceil(T / 2)][ceil(F / 2)][C] as f16 or as f32. Weights are [C][in][3 moments][3 frequencies], or [C][3][3] with
// `apart`, where each of the C channels only reads itself. Grid (F', T'), 256 threads.
BT_KERNEL void hear_conv(const float* __restrict__ x, int T, int F, int in, int before, const float* __restrict__ w, const float* __restrict__ b,
                         int C, int apart, __half* __restrict__ halves, float* __restrict__ floats) {
    const int t = 2 * blockIdx.y, f = 2 * blockIdx.x;
    const size_t out = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float* wc = w + (size_t)c * (apart ? 1 : in) * 9;
        float s = 0.0f;
        for (int k = 0; k < 9; ++k) {
            const int tk = t + k / 3 - 1, fk = f + k % 3 - 1;
            if (tk < 0 || tk >= T || fk < 0 || fk >= F) continue;
            const float* xk = x + ((size_t)tk * F + fk) * in;
            if (apart) s += wc[k] * act(xk[c], before);
            else
                for (int i = 0; i < in; ++i) s += wc[i * 9 + k] * act(xk[i], before);
        }
        if (b) s += b[c];
        if (halves) halves[out + c] = __float2half_rn(s);
        else floats[out + c] = s;
    }
}

// x [T][F][C] after `kind` as rows of F * C values: the frequencies of a channel follow each other, or with `channels` the
// channels of a frequency. Grid (ceil(F C / 256), T), 256 threads.
BT_KERNEL void hear_flat(const float* __restrict__ x, int F, int C, int kind, int channels, __half* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= F * C) return;
    const int from = channels ? i : (i % F) * C + i / F;
    const size_t row = (size_t)blockIdx.y * F * C;
    out[row + i] = __float2half_rn(act(x[row + from], kind));
}

// Attention among n moments, qkv [n][3 D] -> y [n][D]: each reads those from `back` before it to `ahead` after it. A score is
// s (q f . (k ks) + q f . p + u . k + v . p), where p is the row of pos [][D] for the distance to the other moment, the one
// for no distance being row `zero`; f, u, v and pos can be missing. With `cap` scores go through cap tanh(s / cap). Grid
// (n, heads), 128 threads. The scores of a block are in shared memory: no more than 2048.
BT_KERNEL void hear_attn(const __half* __restrict__ qkv, __half* __restrict__ y, int n, int D, int hd, int back, int ahead, float s, float ks,
                         const float* __restrict__ f, const __half* __restrict__ pos, int zero, const float* __restrict__ u, const float* __restrict__ v,
                         float cap) {
    constexpr int WARPS = 4, MOST = 2048;
    __shared__ float score[MOST];
    __shared__ float most[WARPS];
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, parts = hd / 32;
    const int first = max(t - back, 0), count = min(min(t + ahead + 1, n) - first, MOST);
    const __half* rows = qkv + h * hd;
    float qk[WARPS], qp[WARPS];
#pragma unroll
    for (int r = 0; r < WARPS; ++r) {
        if (r >= parts) continue;
        const int i = 32 * r + lane;
        const float q = __half2float(rows[(size_t)t * 3 * D + i]) * (f ? f[i] : 1.0f);
        qk[r] = q * ks + (u ? u[h * hd + i] : 0.0f);
        qp[r] = q + (v ? v[h * hd + i] : 0.0f);
    }
    float top = -1e30f;
    for (int j = warp; j < count; j += WARPS) {
        const __half* k = rows + (size_t)(first + j) * 3 * D + D;
        const __half* p = pos ? pos + (size_t)(t - first - j + zero) * D + h * hd : nullptr;
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < WARPS; ++r) {
            if (r >= parts) continue;
            const int i = 32 * r + lane;
            sum += qk[r] * __half2float(k[i]);
            if (p) sum += qp[r] * __half2float(p[i]);
        }
        sum = warp_sum(sum) * s;
        if (cap > 0.0f) sum = cap * tanhf(sum / cap);
        if (lane == 0) score[j] = sum;
        top = fmaxf(top, sum);
    }
    if (lane == 0) most[warp] = top;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < WARPS; ++i) top = fmaxf(top, most[i]);
    float all = 0.0f;
    for (int j = tid; j < count; j += blockDim.x) all += score[j] = expf(score[j] - top);
    const float inv = 1.0f / block_sum(all);
    __syncthreads();
    if (tid >= hd) return;
    float sum = 0.0f;
    for (int j = 0; j < count; ++j) sum += score[j] * __half2float(rows[(size_t)(first + j) * 3 * D + 2 * D + tid]);
    y[(size_t)t * D + h * hd + tid] = __float2half_rn(sum * inv);
}

// Between the matrices of a convolution block: x [n][parts D] -> y [n][D]. Each value is a sum over K moments, the first of them
// `left` before its own, with weights w [D][K]: of a * sigmoid(b) with two parts a and b, and of a * c with three, times b
// after it. Then + bias, * nw + nb, or with `rms` * nw / root mean square; and SiLU. Grid n, 256 threads.
BT_KERNEL void hear_shift(const __half* __restrict__ x, int parts, int n, int D, const float* __restrict__ w, int K, int left,
                          const float* __restrict__ bias, const float* __restrict__ nw, const float* __restrict__ nb, int rms, float eps, int silu,
                          __half* __restrict__ y) {
    const int t = blockIdx.x;
    const size_t row = (size_t)parts * D;
    // a thread has every 256th value: no more than 8 of them
    float mine[8], squares = 0.0f;
    for (int i = threadIdx.x, m = 0; i < D; i += blockDim.x, ++m) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int at = t - left + k;
            if (at < 0 || at >= n) continue;
            const __half* r = x + at * row + i;
            const float a = __half2float(r[0]), b = __half2float(r[(size_t)(parts - 1) * D]);
            s += w[(size_t)i * K + k] * a * (parts == 2 ? sigmoidf(b) : b);
        }
        if (parts == 3) s *= __half2float(x[t * row + D + i]);
        if (bias) s += bias[i];
        mine[m] = s;
        squares += s * s;
    }
    const float inv = rms ? rsqrtf(block_sum(squares) / (float)D + eps) : 1.0f;
    for (int i = threadIdx.x, m = 0; i < D; i += blockDim.x, ++m) {
        float s = mine[m] * inv;
        if (nw) s = s * nw[i] + (nb ? nb[i] : 0.0f);
        y[(size_t)t * D + i] = __float2half_rn(act(s, silu ? SILU : PLAIN));
    }
}

// x = SiLU(x) for n halves. Grid ceil(n / 256), 256 threads.
BT_KERNEL void hear_silu(__half* x, long long n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)n) x[i] = __float2half_rn(act(__half2float(x[i]), SILU));
}

// x += y for n values. Grid ceil(n / 256), 256 threads.
BT_KERNEL void hear_add(float* __restrict__ x, const float* __restrict__ y, long long n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)n) x[i] += y[i];
}
