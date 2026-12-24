#pragma once
// Rows of float matrices (F32 / F16 / BF16) against f32 activations.
#include "codecs.cuh"

// element i of a float-typed row (ggml ids: 0 F32, 1 F16, 30 BF16)
__device__ __forceinline__ float fval(const void* row, int fmt, size_t i) {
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

// y[t][n] = W[n] . x[t] for a float W (F32 / BF16) and T <= 8 token rows of f32 x (rows ldx apart; y rows ldy
// apart): WPR warps per weight row, each a WPR-th of K (a multiple of 128 WPR), 8 / WPR rows per block. The
// weights are read once for all the rows (a short pass: speculative verify, draft rows), where the tensor-core
// tile of bt_mm_fm would be mostly empty. blk: the block's number.
template <int FM, int WPR>
__device__ __forceinline__ void mv_ft(const uint8_t* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                                      int T, int blk) {
    constexpr int ES = FM == 0 ? 4 : 2, RPB = 8 / WPR;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blk * RPB + w / WPR, pw = w % WPR, kp = K / WPR;
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (row < N) {
        const uint8_t* r = W + ((size_t)row * K + (size_t)pw * kp) * ES;
        const float* xr = x + pw * kp;
#pragma unroll 4
        for (int i = 4 * lane; i < kp; i += 128) {
            float a, b, c, d;
            if (FM == 0) {
                const float4 v = *reinterpret_cast<const float4*>(r + 4 * (size_t)i);
                a = v.x; b = v.y; c = v.z; d = v.w;
            } else {
                const uint2 v = *reinterpret_cast<const uint2*>(r + 2 * (size_t)i);
                a = bf2f(v.x & 0xffff); b = bf2f(v.x >> 16); c = bf2f(v.y & 0xffff); d = bf2f(v.y >> 16);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    const float4 xv = *reinterpret_cast<const float4*>(xr + (size_t)t * ldx + i);
                    acc[t] = fmaf(a, xv.x, fmaf(b, xv.y, fmaf(c, xv.z, fmaf(d, xv.w, acc[t]))));
                }
            }
        }
    }
    __shared__ float part[8][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) part[w][t] = v;
    }
    __syncthreads();
    if (pw == 0 && lane < T && row < N) {
        float v = 0.0f;
        for (int k = 0; k < WPR; ++k) v += part[w + k][lane];
        y[(size_t)lane * ldy + row] = v;
    }
}
