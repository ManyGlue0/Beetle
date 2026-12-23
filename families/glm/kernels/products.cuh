// Products of weights in their GGUF format, decoded to f32, with f32 activations.
#pragma once
#include "decode.cuh"

// ---- GEMV: y[b][r] (+)= sum_k W[r][k] * x[b][k]   for b < B (B = 1..8 vectors) ------------
// Each warp computes R rows; lanes stride over 8-element groups of a row so that a warp reads a
// contiguous stretch of each block, and each group of x (read through the read-only cache) is
// loaded once for the warp's R rows instead of once per row.
constexpr int GEMV_WARPS = 4;

template <class Q, int B, int R>
__device__ __forceinline__ void gemv(const uint8_t *__restrict__ W, int64_t row_stride, int K, int rows,
       const float *__restrict__ x, int64_t x_stride, float *__restrict__ y, int64_t y_stride, int accumulate,
       int64_t w_bs, int64_t x_bs, int64_t y_bs) {
    // blockIdx.y selects one of several independent matrices (batched GEMV, e.g. per attention head)
    W += blockIdx.y * w_bs;
    x += blockIdx.y * x_bs;
    y += blockIdx.y * y_bs;
    extern __shared__ __align__(16) uint8_t sm[];
    Q::init_smem(sm, threadIdx.x, blockDim.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int GPB = Q::QK / 8;
    const int n_groups = K / 8;

    // persistent blocks: each warp walks many row groups so the table setup above is amortized
    for (int row0 = (blockIdx.x * GEMV_WARPS + warp) * R; row0 < rows; row0 += gridDim.x * GEMV_WARPS * R) {
        float acc[R][B];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int b = 0; b < B; b++) acc[r][b] = 0.f;
        const int nr = rows - row0 < R ? rows - row0 : R;

        for (int g = lane; g < n_groups; g += 32) {
            float4 xa[B], xc[B];
#pragma unroll
            for (int b = 0; b < B; b++) {
                const float4 *xp = (const float4 *) (x + b * x_stride + 8 * g);
                xa[b] = __ldg(xp);
                xc[b] = __ldg(xp + 1);
            }
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (r < nr) {
                    float v[8];
                    Q::deq8(W + (int64_t) (row0 + r) * row_stride + (g / GPB) * Q::BB, g % GPB, v, sm);
#pragma unroll
                    for (int b = 0; b < B; b++) {
                        const float4 a = xa[b], c = xc[b];
                        acc[r][b] += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
#pragma unroll
            for (int b = 0; b < B; b++) {
                float s = acc[r][b];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
                if (lane == 0 && r < nr) {
                    float *dst = y + b * y_stride + row0 + r;
                    *dst = accumulate ? *dst + s : s;
                }
            }
        }
    }
}

// Few rows, long K (e.g. the 24-row hyper-connection projections): one block of GEMV_WIDE warps
// per row, the warps split the row and reduce through shared memory.
constexpr int GEMV_WIDE = 8;
template <class Q, int B>
__device__ __forceinline__ void gemv_wide(const uint8_t *__restrict__ W, int64_t row_stride, int K, int rows,
            const float *__restrict__ x, int64_t x_stride, float *__restrict__ y, int64_t y_stride, int accumulate,
            int64_t w_bs, int64_t x_bs, int64_t y_bs) {
    W += blockIdx.y * w_bs;
    x += blockIdx.y * x_bs;
    y += blockIdx.y * y_bs;
    extern __shared__ __align__(16) uint8_t sm[];
    Q::init_smem(sm, threadIdx.x, blockDim.x);
    __shared__ float red[GEMV_WIDE][B];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int GPB = Q::QK / 8;
    const int n_groups = K / 8;
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint8_t *wr = W + (int64_t) row * row_stride;
        float acc[B];
#pragma unroll
        for (int b = 0; b < B; b++) acc[b] = 0.f;
        for (int g = threadIdx.x; g < n_groups; g += GEMV_WIDE * 32) {
            float v[8];
            Q::deq8(wr + (g / GPB) * Q::BB, g % GPB, v, sm);
#pragma unroll
            for (int b = 0; b < B; b++) {
                const float4 *xp = (const float4 *) (x + b * x_stride + 8 * g);
                const float4 a = __ldg(xp), c = __ldg(xp + 1);
                acc[b] += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
            }
        }
#pragma unroll
        for (int b = 0; b < B; b++) {
            float s = acc[b];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
            if (lane == 0) red[warp][b] = s;
        }
        __syncthreads();
        if (threadIdx.x < B) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < GEMV_WIDE; w++) s += red[w][threadIdx.x];
            float *dst = y + threadIdx.x * y_stride + row;
            *dst = accumulate ? *dst + s : s;
        }
        __syncthreads();
    }
}

// ---- fused routed-expert FFN for decode (1 token, or 2 for an MTP verify step) -----------------
// A batch of up to MOE_MAX experts of one layer whose weights are on the GPU. Two launches per
// batch instead of five per expert and token group:
//   gate/up: h[e][t][r] = swiglu(gate_e[r] . x[t], up_e[r] . x[t])   (blockIdx.y = expert)
//   down:    y[t][r] += sum_e w[t][e] * (down_e[r] . h[e][t])        (one warp per output row)
// Every expert runs on all NT tokens (the weights are read once either way); w[t][e] = 0 marks
// a token not routed to e, whose contribution is skipped.
constexpr int MOE_MAX = 16;
constexpr int MOE_NT = 2;
struct MoeBatch {
    const uint8_t *gate[MOE_MAX];
    const uint8_t *up[MOE_MAX];
    const uint8_t *down[MOE_MAX];
    float w[MOE_NT][MOE_MAX];
    int n;
};

static __device__ __forceinline__ float dot8(const float *v, const float4 p, const float4 q) {
    return v[0] * p.x + v[1] * p.y + v[2] * p.z + v[3] * p.w + v[4] * q.x + v[5] * q.y + v[6] * q.z + v[7] * q.w;
}

template <class Q, int NT>
__device__ __forceinline__ void moe_gateup(MoeBatch b, int64_t row_stride, int K, int rows, const float *__restrict__ x, float *__restrict__ h, float lim) {
    extern __shared__ __align__(16) uint8_t sm[];
    Q::init_smem(sm, threadIdx.x, blockDim.x);
    __syncthreads();
    const int e = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int GPB = Q::QK / 8;
    const int n_groups = K / 8;
    for (int row = blockIdx.x * GEMV_WARPS + warp; row < rows; row += gridDim.x * GEMV_WARPS) {
        const uint8_t *wg = b.gate[e] + (int64_t) row * row_stride, *wu = b.up[e] + (int64_t) row * row_stride;
        float ag[NT], au[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) ag[t] = au[t] = 0.f;
        for (int g = lane; g < n_groups; g += 32) {
            float vg[8], vu[8];
            Q::deq8(wg + (g / GPB) * Q::BB, g % GPB, vg, sm);
            Q::deq8(wu + (g / GPB) * Q::BB, g % GPB, vu, sm);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                const float4 *xp = (const float4 *) (x + (int64_t) t * K + 8 * g);
                const float4 p = __ldg(xp), q = __ldg(xp + 1);
                ag[t] += dot8(vg, p, q);
                au[t] += dot8(vu, p, q);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            float a = ag[t], c = au[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                a += __shfl_xor_sync(0xffffffff, a, o);
                c += __shfl_xor_sync(0xffffffff, c, o);
            }
            if (lane == 0) {
                if (lim > 0.f) {
                    a = fminf(a, lim);
                    c = fminf(fmaxf(c, -lim), lim);
                }
                h[((int64_t) e * NT + t) * rows + row] = a / (1.f + expf(-a)) * c;
            }
        }
    }
}

template <class Q, int NT>
__device__ __forceinline__ void moe_down(MoeBatch b, int64_t row_stride, int K, int rows, const float *__restrict__ h, float *__restrict__ y) {
    extern __shared__ __align__(16) uint8_t sm[];
    Q::init_smem(sm, threadIdx.x, blockDim.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int GPB = Q::QK / 8;
    const int n_groups = K / 8;
    for (int row = blockIdx.x * GEMV_WARPS + warp; row < rows; row += gridDim.x * GEMV_WARPS) {
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) acc[t] = 0.f;
        for (int e = 0; e < b.n; e++) {
            const uint8_t *wr = b.down[e] + (int64_t) row * row_stride;
            float a[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) a[t] = 0.f;
            for (int g = lane; g < n_groups; g += 32) {
                float v[8];
                Q::deq8(wr + (g / GPB) * Q::BB, g % GPB, v, sm);
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    const float4 *xp = (const float4 *) (h + ((int64_t) e * NT + t) * K + 8 * g);
                    a[t] += dot8(v, xp[0], xp[1]);
                }
            }
#pragma unroll
            for (int t = 0; t < NT; t++)
                if (b.w[t][e] != 0.f) acc[t] += b.w[t][e] * a[t];
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            float s = acc[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
            if (lane == 0) y[(int64_t) t * rows + row] += s;
        }
    }
}

// gate/up: K = n_embd (row length), rows = n_ff; x: [nt][K]; h: [n][nt][rows].
// down: K = n_ff, rows = n_embd; y: [nt][rows]. nt = 1 or 2 tokens.

#define MV_ARGS const uint8_t *W, int64_t row_stride, int K, int rows, const float *x, int64_t x_stride, float *y, int64_t y_stride, int accumulate, int64_t w_bs, int64_t x_bs, int64_t y_bs
#define MV(F, Q, B, R) BT_KERNEL void __launch_bounds__(GEMV_WARPS * 32) glm_mv_##F##_##B##_##R(MV_ARGS) { gemv<Q, B, R>(W, row_stride, K, rows, x, x_stride, y, y_stride, accumulate, w_bs, x_bs, y_bs); }
#define MV_WIDE(F, Q, B) BT_KERNEL void __launch_bounds__(GEMV_WIDE * 32) glm_mv_wide_##F##_##B(MV_ARGS) { gemv_wide<Q, B>(W, row_stride, K, rows, x, x_stride, y, y_stride, accumulate, w_bs, x_bs, y_bs); }
#define EXPERTS(F, Q, NT) \
    BT_KERNEL void __launch_bounds__(GEMV_WARPS * 32) glm_moe_gateup_##F##_##NT(MoeBatch b, int64_t row_stride, int K, int rows, const float *x, float *h, float lim) { moe_gateup<Q, NT>(b, row_stride, K, rows, x, h, lim); } \
    BT_KERNEL void __launch_bounds__(GEMV_WARPS * 32) glm_moe_down_##F##_##NT(MoeBatch b, int64_t row_stride, int K, int rows, const float *h, float *y) { moe_down<Q, NT>(b, row_stride, K, rows, h, y); }

#define EACH_COUNT(M, F, Q) M(F, Q, 1) M(F, Q, 2) M(F, Q, 3) M(F, Q, 4) M(F, Q, 5) M(F, Q, 6) M(F, Q, 7) M(F, Q, 8)
#define MV1(F, Q, B) MV(F, Q, B, 1)
#define PRODUCTS(F, Q) EACH_COUNT(MV1, F, Q) EACH_COUNT(MV_WIDE, F, Q) EXPERTS(F, Q, 1) EXPERTS(F, Q, 2)
// formats that are cheap to decode also have kernels with 2 and 4 rows per warp
#define PRODUCTS_ROWS(F, Q) PRODUCTS(F, Q) MV(F, Q, 1, 2) MV(F, Q, 1, 4) MV(F, Q, 2, 2) MV(F, Q, 2, 4)
