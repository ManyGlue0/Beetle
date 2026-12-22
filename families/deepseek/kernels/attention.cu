// Attention of one token over the raw window, and over the window and compressed rows together.
#include "blocks.cuh"

constexpr int kThreads = 256;
extern "C" __global__ void ds_attention_decode(const float *__restrict__ q,
                                   const float *__restrict__ kv,
                                   const float *__restrict__ sinks,
                                   float *__restrict__ out,
                                   uint32_t head_dim, uint32_t start,
                                   uint32_t count) {
    extern __shared__ float smem[];
    float *score = smem;              // [count]
    __shared__ float red[kThreads / 32];
    __shared__ float s_max, s_denom;

    const uint32_t h = blockIdx.x;
    const float *qh = q + size_t(h) * head_dim;
    const float scale = rsqrtf(float(head_dim));

    // --- scores, and the running max (seeded with the sink) ---
    float local_max = sinks[h];
    for (uint32_t j = threadIdx.x; j < count; j += kThreads) {
        const float *k = kv + size_t(start + j) * head_dim;
        float dot = 0.0f;
        for (uint32_t i = 0; i < head_dim; i++) dot += qh[i] * k[i];
        const float s = dot * scale;
        score[j] = s;
        local_max = fmaxf(local_max, s);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = red[0];
        for (int i = 1; i < kThreads / 32; i++) m = fmaxf(m, red[i]);
        s_max = m;
    }
    __syncthreads();

    // --- exponentiate, and sum including the sink term ---
    const float m = s_max;
    float local_sum = 0.0f;
    for (uint32_t j = threadIdx.x; j < count; j += kThreads) {
        const float e = __expf(score[j] - m);
        score[j] = e;
        local_sum += e;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = local_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < kThreads / 32; i++) t += red[i];
        // The sink adds to the denominator only. It has no value vector, so
        // the numerator below never sees it and the weights sum to < 1.
        s_denom = t + __expf(sinks[h] - m);
    }
    __syncthreads();

    // --- weighted sum over the shared latent ---
    const float inv = 1.0f / s_denom;
    float *oh = out + size_t(h) * head_dim;
    for (uint32_t i = threadIdx.x; i < head_dim; i += kThreads) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < count; j++)
            acc += kv[size_t(start + j) * head_dim + i] * score[j];
        oh[i] = acc * inv;
    }
}

// Mixed variant: raw window rows plus compressed rows, one softmax over both
// (plus the sink). `allowed_b` masks compressed rows only (null = all pass);
// masked rows are excluded from the max, the denominator and the sum, exactly
// like ds4's layer_attention_mixed_one.
extern "C" __global__ void ds_attention_decode_mixed(
    const float *__restrict__ q, const float *__restrict__ kv_a, uint32_t n_a,
    const float *__restrict__ kv_b, uint32_t n_b,
    const uint8_t *__restrict__ allowed_b, const float *__restrict__ sinks,
    float *__restrict__ out, uint32_t head_dim) {
    extern __shared__ float smem[];
    float *score = smem;  // [n_a + n_b]
    __shared__ float red[kThreads / 32];
    __shared__ float s_max, s_denom;

    const uint32_t h = blockIdx.x;
    const uint32_t total = n_a + n_b;
    const float *qh = q + size_t(h) * head_dim;
    const float scale = rsqrtf(float(head_dim));

    float local_max = sinks[h];
    for (uint32_t j = threadIdx.x; j < total; j += kThreads) {
        float s;
        if (j >= n_a && allowed_b && !allowed_b[j - n_a]) {
            s = -1e30f;
        } else {
            const float *k = j < n_a ? kv_a + size_t(j) * head_dim
                                     : kv_b + size_t(j - n_a) * head_dim;
            float dot = 0.0f;
            for (uint32_t i = 0; i < head_dim; i++) dot += qh[i] * k[i];
            s = dot * scale;
        }
        score[j] = s;
        local_max = fmaxf(local_max, s);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = red[0];
        for (int i = 1; i < kThreads / 32; i++) m = fmaxf(m, red[i]);
        s_max = m;
    }
    __syncthreads();

    const float m = s_max;
    float local_sum = 0.0f;
    for (uint32_t j = threadIdx.x; j < total; j += kThreads) {
        const float e = score[j] <= -5e29f ? 0.0f : __expf(score[j] - m);
        score[j] = e;
        local_sum += e;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = local_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < kThreads / 32; i++) t += red[i];
        s_denom = t + __expf(sinks[h] - m);
    }
    __syncthreads();

    const float inv = 1.0f / s_denom;
    float *oh = out + size_t(h) * head_dim;
    for (uint32_t i = threadIdx.x; i < head_dim; i += kThreads) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < n_a; j++)
            acc += kv_a[size_t(j) * head_dim + i] * score[j];
        for (uint32_t j = 0; j < n_b; j++) {
            // Rejected rows have an exact zero score. Loading every 512-float
            // value row anyway made sparse attention dense again in its
            // bandwidth-heaviest phase. The branch is uniform across the
            // block for each j and visible rows retain their original order.
            if (allowed_b && !allowed_b[j]) continue;
            acc += kv_b[size_t(j) * head_dim + i] * score[n_a + j];
        }
        oh[i] = acc * inv;
    }
}

// Asks the driver for the biggest dynamic shared-memory allocation this device
// will give a block, and tells both attention kernels they may use it. Failure
// is not fatal: the default 48 KB still works, just with a lower ceiling.
