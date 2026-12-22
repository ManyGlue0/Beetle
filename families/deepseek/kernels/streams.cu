// Rounding of the cache, norms, and the hyper-connections around a block.
#include "blocks.cuh"

// ---- fp8 e4m3fn rounding, faithful port of ds4's table + binary search ----

__device__ __forceinline__ float e4m3_value(int i) {
    const float exp_scale[16] = {
        0.0f, 0.015625f, 0.03125f, 0.0625f, 0.125f, 0.25f, 0.5f, 1.0f,
        2.0f, 4.0f, 8.0f, 16.0f, 32.0f, 64.0f, 128.0f, 256.0f,
    };
    const int e = (i >> 3) & 0x0f;
    const int m = i & 0x07;
    return e == 0 ? float(m) * 0.001953125f
                  : (1.0f + float(m) * 0.125f) * exp_scale[e];
}

__device__ __forceinline__ float e4m3_round(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabsf(x);
    if (ax > 448.0f) ax = 448.0f;

    int lo = 0, hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (e4m3_value(mid) <= ax) lo = mid;
        else                       hi = mid - 1;
    }
    int best = lo;
    if (best < 126) {
        const float bd = fabsf(ax - e4m3_value(best));
        const float nd = fabsf(ax - e4m3_value(best + 1));
        // Ties round toward the even mantissa, matching ds4.
        if (nd < bd || (nd == bd && ((best + 1) & 1) == 0 && (best & 1) != 0))
            best++;
    }
    return sign * e4m3_value(best);
}

__device__ __forceinline__ float fp8_block_round(float v, float scale) {
    float t = v / scale;
    if (t > 448.0f) t = 448.0f;
    if (t < -448.0f) t = -448.0f;
    return e4m3_round(t) * scale;
}

// ---- kernels --------------------------------------------------------------

extern "C" __global__ void ds_head_rms_norm(float *x, uint32_t head_dim, float eps) {
    __shared__ float red[8];
    float *head = x + size_t(blockIdx.x) * head_dim;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x)
        ss += head[i] * head[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (uint32_t i = 0; i < blockDim.x / 32; i++) t += red[i];
        red[0] = rsqrtf(t / float(head_dim) + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x)
        head[i] *= inv;
}

extern "C" __global__ void ds_rms_norm_noweight(const float *__restrict__ x,
                                    float *__restrict__ out, uint32_t n,
                                    float eps) {
    __shared__ float red[32];
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (uint32_t i = 0; i < blockDim.x / 32; i++) t += red[i];
        red[0] = rsqrtf(t / float(n) + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = x[i] * inv;
}

// One block per 64-value chunk. Chunks below n_nope get the fp8 treatment;
// the rotary tail is only f16-rounded.
extern "C" __global__ void ds_kv_round_store(const float *__restrict__ kv,
                                 float *__restrict__ slot, uint32_t head_dim,
                                 uint32_t n_nope) {
    __shared__ float s_amax;
    kv += size_t(blockIdx.y) * head_dim;
    slot += size_t(blockIdx.y) * head_dim;
    const uint32_t base = blockIdx.x * 64;
    const uint32_t i = base + threadIdx.x;
    float v = kv[i];

    if (base < n_nope) {
        float a = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a = fmaxf(a, __shfl_down_sync(0xFFFFFFFFu, a, off));
        __shared__ float warp_amax[2];
        if (threadIdx.x % 32 == 0) warp_amax[threadIdx.x / 32] = a;
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = fmaxf(warp_amax[0], warp_amax[1]);
            if (m < 1.0e-4f) m = 1.0e-4f;
            s_amax = m;
        }
        __syncthreads();
        const float scale = exp2f(ceilf(log2f(s_amax / 448.0f)));
        v = fp8_block_round(v, scale);
    }

    slot[i] = __half2float(__float2half(v));
}

extern "C" __global__ void ds_swiglu(const float *__restrict__ gate,
                         const float *__restrict__ up,
                         float *__restrict__ out, uint32_t n, float clamp) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i], u = up[i];
    if (clamp > 1.0e-6f) {
        if (g > clamp) g = clamp;
        if (u > clamp) u = clamp;
        if (u < -clamp) u = -clamp;
    }
    const float silu = g / (1.0f + expf(-g));
    out[i] = silu * u;
}

extern "C" __global__ void ds_add(float *__restrict__ y, const float *__restrict__ x,
                      uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

extern "C" __global__ void ds_fill(float *__restrict__ x, float v, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}

extern "C" __global__ void ds_hc_post(const float *__restrict__ block_out,
                          const float *__restrict__ residual_hc,
                          const float *__restrict__ split,
                          float *__restrict__ out_hc, uint32_t d_model,
                          uint32_t n_hc) {
    const uint32_t tok = blockIdx.z;
    const uint32_t split_width = 2 * n_hc + n_hc * n_hc;
    block_out += size_t(tok) * d_model;
    residual_hc += size_t(tok) * n_hc * d_model;
    split += size_t(tok) * split_width;
    out_hc += size_t(tok) * n_hc * d_model;
    const uint32_t dst = blockIdx.y;
    const float post = split[n_hc + dst];
    for (uint32_t d = blockIdx.x * blockDim.x + threadIdx.x; d < d_model;
         d += gridDim.x * blockDim.x) {
        float acc = block_out[d] * post;
        for (uint32_t src = 0; src < n_hc; src++)
            acc += split[2 * n_hc + src * n_hc + dst] *
                   residual_hc[size_t(src) * d_model + d];
        out_hc[size_t(dst) * d_model + d] = acc;
    }
}

extern "C" __global__ void ds_hc_out_gate(const float *__restrict__ pre,
                              const float *__restrict__ scale,
                              const float *__restrict__ base,
                              float *__restrict__ w, uint32_t n_hc,
                              float hc_eps) {
    const uint32_t i = threadIdx.x;
    if (i < n_hc)
        w[i] = 1.0f / (1.0f + expf(-(pre[i] * scale[0] + base[i]))) + hc_eps;
}
