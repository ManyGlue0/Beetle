// The residual of Mistral 5: three streams, of which every block reads one mix and to which it writes with its own weights.
#include "common.cuh"

constexpr int STREAMS = 3;

// What a block reads: norm(sum of the streams times `read`) * w as floats, and rounded to q8. Without w: no such reader.
struct Reader {
    float* x;
    int8_t* xq;
    float* xd;
    const float* w;
};

// Values of a token for each of 1024 threads, at most.
constexpr int EACH = 4;

__device__ __forceinline__ void read_mix(const Reader& to, const float (&v)[EACH], int D, float eps) {
    float ss = 0.0f;
#pragma unroll
    for (int r = 0; r < EACH; ++r) ss += v[r] * v[r];
    const float inv = 1.0f / sqrtf(block_sum(ss) / D + eps);
    const size_t row = (size_t)blockIdx.x * D;
#pragma unroll
    for (int r = 0; r < EACH; ++r) {
        const int i = threadIdx.x + r * blockDim.x;
        if (i >= D) break;
        const float x = v[r] * inv * to.w[i];
        const float amax = warp_max(fabsf(x));
        const float d = amax / 127.0f;
        to.x[row + i] = x;
        to.xq[row + i] = amax == 0.0f ? 0 : (int8_t)roundf(x / d);
        if ((threadIdx.x & 31) == 0) to.xd[(row + i) >> 5] = d;
    }
}

// Between two blocks, grid (T), 1024 threads. table: mix [3][3] | write [3] | read [3] | second [3]. First the output of the
// block before, y and `more` if there is any: stream_i = sum over j of mix[i][j] stream_j + write[i] (y + more). Without y
// all streams become h, the embeddings. Then the first reader gets the sum over i of read[i] stream_i, and the second one
// that with the other weights. Without readers the first sum becomes h. streams [T][3][D].
MP_KERNEL void __launch_bounds__(1024) ms_turn(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ more,
                                               float* __restrict__ streams, const float* __restrict__ table, Reader first, Reader second, int D,
                                               float eps) {
    const size_t row = (size_t)blockIdx.x * D;
    float t[3 * (STREAMS + 3)], a[EACH] = {}, b[EACH] = {};
#pragma unroll
    for (int k = 0; k < 3 * (STREAMS + 3); ++k) t[k] = table[k];
#pragma unroll
    for (int r = 0; r < EACH; ++r) {
        const int i = threadIdx.x + r * blockDim.x;
        if (i >= D) break;
        float s[STREAMS];
        float* st = streams + STREAMS * row + i;
        if (y) {
            float old[STREAMS];
#pragma unroll
            for (int j = 0; j < STREAMS; ++j) old[j] = st[(size_t)j * D];
            const float u = y[row + i] + (more ? more[row + i] : 0.0f);
#pragma unroll
            for (int k = 0; k < STREAMS; ++k) {
                s[k] = t[9 + k] * u;
#pragma unroll
                for (int j = 0; j < STREAMS; ++j) s[k] += t[3 * k + j] * old[j];
            }
        } else {
#pragma unroll
            for (int k = 0; k < STREAMS; ++k) s[k] = h[row + i];
        }
#pragma unroll
        for (int k = 0; k < STREAMS; ++k) {
            st[(size_t)k * D] = s[k];
            a[r] += t[12 + k] * s[k];
            b[r] += t[15 + k] * s[k];
        }
        if (!first.w) h[row + i] = a[r];
    }
    if (first.w) read_mix(first, a, D, eps);
    if (second.w) read_mix(second, b, D, eps);
}

// y += x for n values.
MP_KERNEL void ms_add(float* __restrict__ y, const float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}
