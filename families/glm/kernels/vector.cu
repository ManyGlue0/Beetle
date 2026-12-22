// Norms, element-wise steps and row copies.
#include "common.cuh"

// ---- norms ---------------------------------------------------------------------------------
// RMSNorm (Glm5NextTextRMSNorm / UnweightedRMSNorm): y = x * rsqrt(mean(x^2) + eps) [* w]
MP_KERNEL void glm_rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    const float *xr = x + (int64_t) blockIdx.x * n;
    float *yr = y + (int64_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * (w ? w[i] : 1.f);
}

// LayerNorm with affine (the indexer's key norm): y = (x - mean) / sqrt(var + eps) * w + b
MP_KERNEL void glm_layernorm(const float *x, const float *w, const float *b, float *y, int n, float eps) {
    const float *xr = x + (int64_t) blockIdx.x * n;
    float *yr = y + (int64_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s) / n;
    float v = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v += (xr[i] - mean) * (xr[i] - mean);
    const float r = rsqrtf(block_sum(v) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = (xr[i] - mean) * r * w[i] + b[i];
}

// FLA-style l2norm (x / sqrt(sum x^2 + eps)) followed by a scale, per row.
MP_KERNEL void glm_l2norm(const float *x, float *y, int n, float eps, float scale) {
    const float *xr = x + (int64_t) blockIdx.x * n;
    float *yr = y + (int64_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = scale / sqrtf(block_sum(ss) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r;
}

// Gated RMSNorm (Glm5NextTextRMSNormGated): y = rmsnorm(x) * w * sigmoid(gate), per row of n
MP_KERNEL void glm_rmsnorm_gated(const float *x, const float *w, const float *gate, float *y, int n, float eps) {
    const int64_t o = (int64_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[o + i] * x[o + i];
    const float r = rsqrtf(block_sum(ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[o + i] = x[o + i] * r * w[i] * sigmoidf(gate[o + i]);
}

// ---- element-wise ---------------------------------------------------------------------------
// SwiGLU with clamp (ggml_swiglu_clamp): silu(min(g, L)) * clamp(u, -L, L); L <= 0 -> no clamp
MP_KERNEL void glm_swiglu(const float *g, const float *u, float *y, int64_t n, float lim) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = g[i], b = u[i];
    if (lim > 0.f) {
        a = fminf(a, lim);
        b = fminf(fmaxf(b, -lim), lim);
    }
    y[i] = a / (1.f + expf(-a)) * b;
}

// y += a * x
MP_KERNEL void glm_axpy(float *y, const float *x, float a, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

// ---- row gather / scatter for MoE token groups ------------------------------------------------------
// y[i][:] = x[idx[i]][:]
MP_KERNEL void glm_gather_rows(const float *x, const int *idx, float *y, int n) {
    const int i = blockIdx.y;
    const float *src = x + (int64_t) idx[i] * n;
    float *dst = y + (int64_t) i * n;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) dst[c] = src[c];
}
// acc[idx[i]][:] += w[i] * y[i][:]   (idx unique within one call)
MP_KERNEL void glm_scatter_add_rows(float *acc, const int *idx, const float *w, const float *y, int n) {
    const int i = blockIdx.y;
    float *dst = acc + (int64_t) idx[i] * n;
    const float *src = y + (int64_t) i * n;
    const float a = w[i];
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) dst[c] += a * src[c];
}

// f32 -> f16 conversion (latent cache writes)
MP_KERNEL void glm_f32_to_f16(const float *x, half *y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
