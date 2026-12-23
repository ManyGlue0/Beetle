// The short convolution of the LFM models between its two products. The first gives each token three rows of D values, b, c
// and x: the output is c * conv(b * x), with a causal conv of its own for each channel. A stream remembers b * x of its last
// tokens, a row of D per position in `rows`: `cells` rows for each stream, which are a ring if `wrap` is not 0.
#include "kv.cuh"

// Grid (ceil(D / 256), T), 256 threads: a thread per channel. Token y is at position *posp + y, or with a table rt, [T][2],
// it is of stream rt[2 y] at position rt[2 y + 1]. in [T][3 D]; w [D][K], the last value for the token itself. The output
// [T][D] is also quantized to q8_1 (as in bt_quant_q8_1). keep: remember the tokens' own rows too, which must not be those
// that others still read. D: a multiple of 32.
BT_KERNEL void bt_short_conv(const float* __restrict__ in, const float* __restrict__ w, float* rows, const int* __restrict__ posp,
                             const int* __restrict__ rt, int cells, int wrap, int D, int K, int keep, float* __restrict__ out,
                             int8_t* __restrict__ outq, float* __restrict__ outd) {
    const int y = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    const int s = rt ? rt[2 * y] : 0, pos = rt ? rt[2 * y + 1] : *posp + y;
    const auto product = [&](int t) { return in[(size_t)t * 3 * D + i] * in[(size_t)t * 3 * D + 2 * D + i]; };
    const auto row = [&](int p) { return ((size_t)s * cells + ring_cell(p, wrap)) * D + i; };
    const float own = product(y);
    float acc = w[(size_t)i * K + K - 1] * own;
    for (int j = 1; j < K && j <= pos; ++j) {
        const float v = !rt && j <= y ? product(y - j) : rows[row(pos - j)];
        acc += w[(size_t)i * K + K - 1 - j] * v;
    }
    if (keep) rows[row(pos)] = own;
    const float v = acc * in[(size_t)y * 3 * D + D + i];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const size_t o = (size_t)y * D + i;
    out[o] = v;
    outq[o] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((threadIdx.x & 31) == 0) outd[o >> 5] = d;
}

// After bt_short_conv without `keep`: remember the last tokens of a pass over T, as many as the grid (ceil(D / 256), n) has.
BT_KERNEL void bt_short_conv_keep(const float* __restrict__ in, float* __restrict__ rows, const int* __restrict__ posp, int wrap, int D,
                                  int T) {
    const int y = T - gridDim.y + blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    in += (size_t)y * 3 * D;
    rows[(size_t)ring_cell(*posp + y, wrap) * D + i] = in[i] * in[2 * D + i];
}

// The same for a prompt that is read whole: the conv of K tokens, an odd number, has as many after a token as before it, and w
// has the weight of the first of them first. What is outside of the prompt is 0, and to the first `apart` tokens so are the others.
BT_KERNEL void bt_centred_conv(const float* __restrict__ in, const float* __restrict__ w, int T, int apart, int D, int K,
                               float* __restrict__ out, int8_t* __restrict__ outq, float* __restrict__ outd) {
    const int y = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    const int end = y < apart ? apart : T;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int t = y + j - K / 2;
        if (t >= 0 && t < end) acc += w[(size_t)i * K + j] * in[(size_t)t * 3 * D + i] * in[(size_t)t * 3 * D + 2 * D + i];
    }
    const float v = acc * in[(size_t)y * 3 * D + D + i];
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const size_t o = (size_t)y * D + i;
    out[o] = v;
    outq[o] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
    if ((threadIdx.x & 31) == 0) outd[o >> 5] = d;
}
