// The residual of Mistral 5: three streams, of which every block reads one mix and to which it writes with its own weights.
#include "common.cuh"

constexpr int STREAMS = 3;

// Between two blocks, grid (D / 256, T), 256 threads. table: mix [3][3] | write [3] | read [3] | second [3]. First the
// output of the block before, y and `more` if there is any: stream_i = sum over j of mix[i][j] stream_j + write[i] (y + more).
// Without y all streams become h, the embeddings. Then h = sum over i of read[i] stream_i, and the same for `second` with
// the other weights. streams [T][3][D]. The sums of squares of each piece go to parts [T][D / 256], those of `second`
// behind them, as mp_norm_scale takes them.
MP_KERNEL void ms_turn(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ more, float* __restrict__ streams,
                       const float* __restrict__ table, float* __restrict__ second, float* __restrict__ parts, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y, at = t * D + i;
    float a = 0.0f, b = 0.0f;
    if (i < D) {
        float s[STREAMS];
        float* st = streams + t * STREAMS * D + i;
        if (y) {
            float old[STREAMS];
#pragma unroll
            for (int j = 0; j < STREAMS; ++j) old[j] = st[(size_t)j * D];
            const float u = y[at] + (more ? more[at] : 0.0f);
#pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                s[k] = table[9 + k] * u;
#pragma unroll
                for (int j = 0; j < STREAMS; ++j) s[k] += table[3 * k + j] * old[j];
            }
        } else {
#pragma unroll
            for (int k = 0; k < STREAMS; ++k) s[k] = h[at];
        }
#pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            st[(size_t)k * D] = s[k];
            a += table[12 + k] * s[k];
            b += table[15 + k] * s[k];
        }
        h[at] = a;
        if (second) second[at] = b;
    }
    const float sa = block_sum(a * a);
    const float sb = second ? block_sum(b * b) : 0.0f;
    if (threadIdx.x == 0) {
        const size_t p = t * gridDim.x + blockIdx.x;
        parts[p] = sa;
        if (second) parts[p + (size_t)gridDim.y * gridDim.x] = sb;
    }
}

// y += x for n values.
MP_KERNEL void ms_add(float* __restrict__ y, const float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}
