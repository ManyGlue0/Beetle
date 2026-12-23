// Speech: from what a model computed for the next moment of its voice to codes, and from those to sound. All of it is about
// a few rows at a time, so the kernels take each row of a matrix once and all rows of values with it. As in vision.cu rows
// are f16 between the kernels but for the sums that every block adds to.
#include "common.cuh"

namespace {
// What a frame is made with; `Ask` in speaking.rs.
struct Ask {
    int order[16];  // the codebooks in the order in which they are chosen
    int now;        // frames before this one
    int at;         // rows that the decoder has read before
    float temperature, penalty;
    int top_k, window;
    unsigned long long seed;
};

constexpr int MOST_ROWS = 16, MOST_CODES = 2080;

// Eight values that lie next to each other.
struct Eight {
    float2 v[4];
};

__device__ __forceinline__ Eight eight(const __half* x) {
    union {
        uint4 whole;
        __half2 pairs[4];
    } u;
    u.whole = *(const uint4*)x;
    return {{__half22float2(u.pairs[0]), __half22float2(u.pairs[1]), __half22float2(u.pairs[2]), __half22float2(u.pairs[3])}};
}

__device__ __forceinline__ float dot(const Eight& a, const Eight& b) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) s += a.v[i].x * b.v[i].x + a.v[i].y * b.v[i].y;
    return s;
}

__device__ __forceinline__ unsigned long long mixed(unsigned long long x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// A float as an integer with the same order.
__device__ __forceinline__ int ordered(float v) {
    const int i = __float_as_int(v);
    return i ^ ((i >> 31) & 0x7fffffff);
}

// Value i of a head's row after a norm and the rope: pairs are half a head apart, or neighbours.
__device__ __forceinline__ float turned(const __half* row, const float* w, const float* freq, int hd, int neighbours, float scale, int pos, int i) {
    const int half = hd / 2, pair = neighbours ? i / 2 : i % half, second = neighbours ? i & 1 : i >= half;
    const int other = neighbours ? i ^ 1 : (second ? i - half : i + half);
    float s, c;
    sincosf(pos * freq[pair], &s, &c);
    const float a = __half2float(row[i]) * w[i], b = __half2float(row[other]) * w[other];
    return (second ? a * c + b * s : a * c - b * s) * scale;
}
}  // namespace

// Y = X W^T + bias (if any) for T rows of K values, K a multiple of 256: to f16 (`halves`) or to f32 (`floats`), where it is
// added with `add`. Rows of Y are ldy apart. Grid ceil(N / 8), 256 threads: a warp for each row of W, since with so few rows
// of X there is little to do but to wait for W.
MP_KERNEL void say_mm(const __half* __restrict__ X, int K, const __half* __restrict__ W, const float* __restrict__ bias, int N, int T, int ldy,
                      __half* __restrict__ halves, float* __restrict__ floats, int add) {
    const int lane = threadIdx.x & 31, n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    const __half* w = W + (size_t)n * K;
    float sum[MOST_ROWS] = {};
    for (int k = 8 * lane; k < K; k += 256) {
        const Eight a = eight(w + k);
        for (int t = 0; t < T; ++t) sum[t] += dot(a, eight(X + (size_t)t * K + k));
    }
    for (int t = 0; t < T; ++t) {
        const float s = warp_sum(sum[t]) + (bias ? bias[n] : 0.0f);
        if (lane != 0) continue;
        const size_t y = (size_t)t * ldy + n;
        if (halves) halves[y] = __float2half_rn(s);
        else floats[y] = add ? floats[y] + s : s;
    }
}

// The first input of the rows of a frame, one for each codebook: x = from + the embedding of the codebook's code, or + mask
// where the code is not known yet, which are those that come after the first `known` in the order. Without a mask it is
// one row, and `codes` is the code that belongs to it, if there is one. table [codebooks][V][D]. Grid (ceil(D / 256), rows),
// 256 threads.
MP_KERNEL void say_enter(const float* __restrict__ from, const Ask* __restrict__ ask, int known, const int* __restrict__ codes,
                         const __half* __restrict__ table, int V, const float* __restrict__ mask, float* __restrict__ x, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= D) return;
    int code = codes ? codes[t] : -1;
    if (mask) {
        bool is_known = false;
        for (int j = 0; j < known; ++j) is_known |= ask->order[j] == t;
        if (!is_known) code = -1;
    }
    float v = from[(size_t)t * D + i];
    if (code >= 0) v += __half2float(table[((size_t)t * V + code) * D + i]);
    else if (mask) v += mask[i];
    x[(size_t)t * D + i] = v;
}

// The keys and values of T rows, `values` after the keys in rows that are ldx apart, to their cells: position p is in
// p % cells. Positions count from *at (or 0) + step. Grid (heads, T), 64 threads.
MP_KERNEL void say_keep(const __half* __restrict__ x, int ldx, int values, int hd, const float* __restrict__ w, const float* __restrict__ freq,
                        int neighbours, float eps, const int* __restrict__ at, int step, int cells, float* __restrict__ keys,
                        float* __restrict__ kept) {
    const int h = blockIdx.x, heads = gridDim.x, i = threadIdx.x, pos = (at ? *at : 0) + step + blockIdx.y;
    const __half* row = x + (size_t)blockIdx.y * ldx + h * hd;
    const float v = i < hd ? __half2float(row[i]) : 0.0f;
    const float scale = rsqrtf(block_sum(v * v) / hd + eps);
    if (i >= hd) return;
    const size_t cell = ((size_t)(pos % cells) * heads + h) * hd + i;
    keys[cell] = turned(row, w, freq, hd, neighbours, scale, pos, i);
    kept[cell] = __half2float(row[values + i]);
}

// Attention of T rows of queries, x being ldx apart, over the cells: with a window over so many positions up to a row's own,
// and else over all that there are. A head's output times sigmoid(x[gate + head]) if there is a gate. out [T][heads * hd].
// Grid (heads, T), 64 threads, one for each cell.
MP_KERNEL void say_attend(const __half* __restrict__ x, int ldx, int gate, int kv, int hd, const float* __restrict__ w, const float* __restrict__ freq,
                          int neighbours, float eps, const int* __restrict__ at, int step, int window, int cells,
                          const float* __restrict__ keys, const float* __restrict__ kept, __half* __restrict__ out) {
    __shared__ float q[64], score[64];
    const int h = blockIdx.x, heads = gridDim.x, i = threadIdx.x, own = h / (heads / kv);
    const int first = (at ? *at : 0) + step, pos = first + blockIdx.y;
    const int last = window ? pos : first + gridDim.y - 1, from = window ? max(0, pos - window + 1) : 0, count = last - from + 1;
    const __half* rows = x + (size_t)blockIdx.y * ldx;
    const float v = i < hd ? __half2float(rows[h * hd + i]) : 0.0f;
    const float scale = rsqrtf(block_sum(v * v) / hd + eps);
    if (i < hd) q[i] = turned(rows + h * hd, w, freq, hd, neighbours, scale, pos, i);
    __syncthreads();
    if (i < count) {
        const float* k = keys + ((size_t)((from + i) % cells) * kv + own) * hd;
        float s = 0.0f;
        for (int j = 0; j < hd; ++j) s += q[j] * k[j];
        score[i] = s / sqrtf((float)hd);
    }
    __syncthreads();
    if (i >= hd) return;
    float top = -INFINITY, all = 0.0f, sum = 0.0f;
    for (int j = 0; j < count; ++j) top = fmaxf(top, score[j]);
    for (int j = 0; j < count; ++j) {
        const float p = expf(score[j] - top);
        all += p;
        sum += p * kept[((size_t)((from + j) % cells) * kv + own) * hd + i];
    }
    sum /= all;
    if (gate > 0) sum *= sigmoidf(__half2float(rows[gate + h]));
    out[((size_t)blockIdx.y * heads + h) * hd + i] = __float2half_rn(sum);
}

// Between the matrices of a short convolution: abc [T][3 D] -> out [T][D] = b * (the last K values of a * c, times w [D][K]).
// a * c is kept in `cells` rows, of which position p has p % cells. Grid ceil(D / 256), 256 threads, one for each value.
MP_KERNEL void say_conv(const __half* __restrict__ abc, int T, int D, const float* __restrict__ w, int K, const int* __restrict__ at, int cells,
                        float* __restrict__ kept, __half* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    for (int t = 0; t < T; ++t) {
        const __half* row = abc + (size_t)t * 3 * D + i;
        const int pos = *at + t;
        kept[(size_t)(pos % cells) * D + i] = __half2float(row[0]) * __half2float(row[2 * D]);
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int p = pos - (K - 1) + k;
            if (p >= 0) s += w[(size_t)i * K + k] * kept[(size_t)(p % cells) * D + i];
        }
        out[(size_t)t * D + i] = __float2half_rn(s * __half2float(row[D]));
    }
}

// The logits of the codebooks that are chosen next, `first` in the order, one for each y: row c of x [codebooks][D] after a
// norm with `w` (if any) and one with row c of `own` -> W [codebooks][stride][D]. With `single` there is one row, whatever its
// codebook, with the norm and the matrix for it. Grid (ceil(V / 8), choices), 256 threads.
MP_KERNEL void say_logits(const float* __restrict__ x, int D, const float* __restrict__ w, const float* __restrict__ own, float eps,
                          const __half* __restrict__ W, int V, int stride, const Ask* __restrict__ ask, int first, int single,
                          float* __restrict__ logits) {
    __shared__ float row[2048];
    const int c = single ? 0 : ask->order[first + blockIdx.y], tid = threadIdx.x;
    x += (size_t)c * D;
    own += (size_t)c * D;
    float squares = 0.0f, both = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = x[i] * (w ? w[i] : 1.0f);
        squares += x[i] * x[i];
        both += v * v;
    }
    float scale = rsqrtf(block_sum(squares) / D + eps);
    both = block_sum(both);
    if (w) scale *= rsqrtf(both * scale * scale / D + eps);
    for (int i = tid; i < D; i += blockDim.x) row[i] = x[i] * (w ? w[i] : 1.0f) * own[i] * scale;
    __syncthreads();
    const int lane = tid & 31, n = blockIdx.x * 8 + (tid >> 5);
    if (n >= V) return;
    const __half* m = W + ((size_t)c * stride + n) * D;
    float s = 0.0f;
    for (int k = 8 * lane; k < D; k += 256) {
        const Eight a = eight(m + k);
#pragma unroll
        for (int i = 0; i < 4; ++i) s += a.v[i].x * row[k + 2 * i] + a.v[i].y * row[k + 2 * i + 1];
    }
    s = warp_sum(s);
    if (lane == 0) logits[(size_t)blockIdx.y * V + n] = s;
}

// Choose the codes of these codebooks from logits [choices][V]: those that the codebook had in the last `window` frames are
// made less likely, then only the best `top_k` and as good ones are left, and one is drawn by adding noise to all (Gumbel).
// seen [codebooks][V] has the frame that last had a code, plus 1. Grid choices, 256 threads.
MP_KERNEL void say_choose(const float* __restrict__ logits, int V, const Ask* __restrict__ ask, int first, const int* __restrict__ seen,
                          int* __restrict__ codes) {
    __shared__ float value[MOST_CODES];
    __shared__ float best[256];
    __shared__ int which[256];
    const int c = ask->order[first + blockIdx.x], tid = threadIdx.x;
    for (int i = tid; i < V; i += blockDim.x) {
        float l = logits[(size_t)blockIdx.x * V + i];
        const int last = seen[(size_t)c * V + i];
        if (ask->penalty != 1.0f && last > 0 && ask->now - last < ask->window) l = l > 0.0f ? l / ask->penalty : l * ask->penalty;
        value[i] = l;
    }
    long long low = INT_MIN, high = INT_MAX;
    if (ask->top_k > 0 && ask->top_k < V && ask->temperature > 0.0f) {
        // the largest bound that so many are not below
        while (low < high) {
            const long long middle = low + (high - low + 1) / 2;
            int n = 0;
            for (int i = tid; i < V; i += blockDim.x) n += ordered(value[i]) >= middle;
            if (block_sum((float)n) >= ask->top_k) low = middle;
            else high = middle - 1;
        }
    }
    float most = -INFINITY;
    int chosen = V;
    const unsigned long long seed = mixed(ask->seed + 0x9e3779b97f4a7c15ull * (unsigned long long)(ask->now * 16 + c + 1));
    for (int i = tid; i < V; i += blockDim.x) {
        float v = value[i];
        if (ordered(v) < low) continue;
        if (ask->temperature > 0.0f) {
            const unsigned long long noise = mixed(seed + 0x9e3779b97f4a7c15ull * (unsigned long long)(i + 1));
            v = v / ask->temperature - logf(-logf(((float)(noise >> 41) + 0.5f) * 0x1p-23f));
        }
        if (v > most) most = v, chosen = i;
    }
    best[tid] = most;
    which[tid] = chosen;
    __syncthreads();
    if (tid != 0) return;
    for (int i = 1; i < 256; ++i)
        if (best[i] > most || (best[i] == most && which[i] < chosen)) most = best[i], chosen = which[i];
    codes[c] = min(chosen, V - 1);
}

// Once the n codes of a frame are chosen: if one of them is the last of its codebook, or the first one is without `any`, the
// speech ends and all are. If not, remember them. One block of 32 threads.
MP_KERNEL void say_end(int* __restrict__ codes, int n, int V, int any, const Ask* __restrict__ ask, int* __restrict__ seen) {
    if (threadIdx.x != 0) return;
    bool end = false;
    for (int c = 0; c < (any ? n : 1); ++c) end |= codes[c] == V - 1;
    for (int c = 0; c < n; ++c) {
        if (end) codes[c] = V - 1;
        else seen[(size_t)c * V + codes[c]] = ask->now + 1;
    }
}

// The sum of the rows that the n codes of a frame have in table [n][stride][D], of which `V` are used, times `scale`, + bias
// (if any), for frames that follow each other in `codes`. Each is there `times` times. Grid (ceil(D / 256), frames * times),
// 256 threads.
MP_KERNEL void say_sum(const int* __restrict__ codes, int n, const __half* __restrict__ table, int stride, int V, int D, float scale,
                       const float* __restrict__ bias, int times, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    const int* own = codes + (size_t)(blockIdx.y / times) * n;
    float s = 0.0f;
    for (int c = 0; c < n; ++c) s += __half2float(table[((size_t)c * stride + min(max(own[c], 0), V - 1)) * D + i]);
    out[(size_t)blockIdx.y * D + i] = s * scale + (bias ? bias[i] : 0.0f);
}

// One moment of sound for each row of n / 2 + 1 logarithms of magnitudes and as many angles: the inverse Fourier transform to n
// values, times a Hann window. Grid (ceil(n / 256), rows), 256 threads.
MP_KERNEL void say_wave(const float* __restrict__ polar, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, bins = n / 2 + 1;
    if (i >= n) return;
    const float* size = polar + (size_t)blockIdx.y * 2 * bins;
    const float turn = 6.283185307179586f / n;
    float s = 0.0f;
    for (int k = 0; k < bins; ++k) {
        const float v = expf(size[k]) * cosf(size[bins + k] + (k * i % n) * turn);
        s += k == 0 || k == bins - 1 ? v : 2.0f * v;
    }
    out[(size_t)blockIdx.y * n + i] = s / n * (0.5f - 0.5f * cosf(i * turn));
}
