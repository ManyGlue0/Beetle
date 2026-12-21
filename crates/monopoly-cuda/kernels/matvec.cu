// Generic kernels for a weight matrix in any supported format: activation quantization, the matvec and the row gather.
// Quantized formats go through codecs.cuh with int8 activations (q8_1 blocks of 32, as in llama.cpp); F32 / F16 / BF16
// matrices take f32 activations.
#include "mvq.cuh"

// q8_1 activations: one warp per 32-value block, d = amax / 127, xq = round(x / d). n a multiple of 32.
MP_KERNEL void mp_quant_q8_1(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? x[i] : 0.0f;
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    if (i < n) {
        xq[i] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if ((threadIdx.x & 31) == 0) xd[i >> 5] = d;
    }
}

// mp_mv_q_<format>: y[n] (+)= W[n] . x for a quantized W [N][K]. tpr threads per row (8, 16, 32, 64 or 128: short rows
// take fewer, few rows more), 256 / tpr rows per block; add != 0 accumulates into y. One kernel per format, so that
// each has the register count of its own decoder.
#define MP_MV_Q(FM) \
    MP_KERNEL void __launch_bounds__(256) \
        mp_mv_q_##FM(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd, \
                     float* __restrict__ y, int N, int K, int add, int tpr) { \
        mvq_tpr<FM>(w, xq, xd, y, N, K, add, 0, tpr); \
    }
MP_MV_Q(2)
MP_MV_Q(6)
MP_MV_Q(7)
MP_MV_Q(8)
MP_MV_Q(10)
MP_MV_Q(11)
MP_MV_Q(12)
MP_MV_Q(13)
MP_MV_Q(14)
MP_MV_Q(16)
MP_MV_Q(17)
MP_MV_Q(18)
MP_MV_Q(19)
MP_MV_Q(20)
MP_MV_Q(21)
MP_MV_Q(22)
MP_MV_Q(23)
MP_MV_Q(29)
MP_MV_Q(39)
MP_MV_Q(42)
MP_MV_Q(108)

// element i of a float-typed row (ggml ids: 0 F32, 1 F16, 30 BF16)
__device__ __forceinline__ float fval(const void* row, int fmt, int i) {
    if (fmt == 0) return reinterpret_cast<const float*>(row)[i];
    const uint16_t v = reinterpret_cast<const uint16_t*>(row)[i];
    return fmt == 1 ? cdc::h2f(v) : bf2f(v);
}

// Row `row` of W (rows `ld` values apart, K by default) against x: this lane's partial sum.
template <int FM>
__device__ __forceinline__ float mvf_dot(const uint8_t* __restrict__ w, const float* __restrict__ x, size_t row, int K, int lane, int ld = 0) {
    constexpr int ES = FM == 0 ? 4 : 2;
    const uint8_t* r = w + row * (size_t)(ld ? ld : K) * ES;
    float acc = 0.0f;
    if (K % 128 == 0) {  // 4 values per lane and step (16-byte loads for F32, 8-byte for the halves)
        // unrolled: the loads of several steps in flight at once (one at a time is latency bound)
#pragma unroll 8
        for (int i = 4 * lane; i < K; i += 128) {
            const float4 xv = *reinterpret_cast<const float4*>(x + i);
            float a, b, c, d;
            if (FM == 0) {
                const float4 v = *reinterpret_cast<const float4*>(r + 4 * (size_t)i);
                a = v.x; b = v.y; c = v.z; d = v.w;
            } else {
                const uint2 v = *reinterpret_cast<const uint2*>(r + 2 * (size_t)i);
                if (FM == 1) {
                    a = cdc::h2f(v.x & 0xffff); b = cdc::h2f(v.x >> 16); c = cdc::h2f(v.y & 0xffff); d = cdc::h2f(v.y >> 16);
                } else {
                    a = bf2f(v.x & 0xffff); b = bf2f(v.x >> 16); c = bf2f(v.y & 0xffff); d = bf2f(v.y >> 16);
                }
            }
            acc = fmaf(a, xv.x, acc);
            acc = fmaf(b, xv.y, acc);
            acc = fmaf(c, xv.z, acc);
            acc = fmaf(d, xv.w, acc);
        }
    } else {
        for (int i = lane; i < K; i += 32) acc = fmaf(fval(r, FM, i), x[i], acc);
    }
    return acc;
}

// y[n] (+)= W[n] . x for a float-typed W [N][K] (F32 / F16 / BF16) and f32 x; a warp per row.
MP_KERNEL void __launch_bounds__(256) mp_mv_f(const uint8_t* __restrict__ w, int fmt, const float* __restrict__ x, float* __restrict__ y, int N, int K,
                                              int add) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const float acc = warp_sum(fmt == 0 ? mvf_dot<0>(w, x, row, K, lane) : fmt == 1 ? mvf_dot<1>(w, x, row, K, lane) : mvf_dot<30>(w, x, row, K, lane));
    if (lane == 0) y[row] = add ? y[row] + acc : acc;
}

// out[b][:] = dequant(W[rows[b]]) for any format, K values per row; grid = number of rows.
MP_KERNEL void mp_rows(const uint8_t* __restrict__ w, int fmt, const int* __restrict__ rows, int K, float* __restrict__ out) {
    const size_t r = (size_t)rows[blockIdx.x];
    out += (size_t)blockIdx.x * K;
    if (fmt == 0 || fmt == 1 || fmt == 30) {
        const uint8_t* p = w + r * (size_t)K * (fmt == 0 ? 4 : 2);
        for (int i = threadIdx.x; i < K; i += blockDim.x) out[i] = fval(p, fmt, i);
        return;
    }
    const uint8_t* p = w + r * cdc::row_bytes(fmt, K);
    for (int g = threadIdx.x; g < K / 32; g += blockDim.x) {
        const cdc::G32 q = cdc::g32(fmt, p, g);
#pragma unroll
        for (int i = 0; i < 32; ++i) out[32 * g + i] = cdc::g32_value(q, i);
    }
}
