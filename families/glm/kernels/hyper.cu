// Hyper-connections: the residual is four streams, mixed anew around every block.
#include "common.cuh"

// ---- mHC (Glm5NextTextHyperConnection) ----------------------------------------------------------
// streams: [T][HC][D]. mixes: [T][24] = fn @ rmsnorm(flatten(streams)) (computed by gemv).
// Writes hcw[T][24] = pre[4] | post[4] | comb[4][4] (comb[src][dst]) and collapsed[T][D] = sum_i pre_i * stream_i.
constexpr int HC = 4;
MP_KERNEL void glm_hc_pre(const float *streams, const float *mixes, const float *scale, const float *base,
                         float *hcw, float *collapsed, int D, float eps, int iters) {
    const int t = blockIdx.x;
    __shared__ float w[24];
    if (threadIdx.x == 0) {
        const float *m = mixes + t * 24;
        for (int i = 0; i < HC; i++) {
            w[i] = sigmoidf(m[i] * scale[0] + base[i]) + eps;
            w[HC + i] = 2.f * sigmoidf(m[HC + i] * scale[1] + base[HC + i]);
        }
        float c[HC][HC];
        for (int i = 0; i < HC; i++) {
            float mx = -INFINITY;
            for (int j = 0; j < HC; j++) {
                c[i][j] = m[2 * HC + HC * i + j] * scale[2] + base[2 * HC + HC * i + j];
                mx = fmaxf(mx, c[i][j]);
            }
            float sum = 0.f;
            for (int j = 0; j < HC; j++) {
                c[i][j] = expf(c[i][j] - mx);
                sum += c[i][j];
            }
            for (int j = 0; j < HC; j++) c[i][j] = c[i][j] / sum + eps;
        }
        // column normalize (sum over dim -2 == over i), then (iters-1) x (rows, cols)
        auto norm_cols = [&]() {
            for (int j = 0; j < HC; j++) {
                float s = 0.f;
                for (int i = 0; i < HC; i++) s += c[i][j];
                for (int i = 0; i < HC; i++) c[i][j] /= (s + eps);
            }
        };
        auto norm_rows = [&]() {
            for (int i = 0; i < HC; i++) {
                float s = 0.f;
                for (int j = 0; j < HC; j++) s += c[i][j];
                for (int j = 0; j < HC; j++) c[i][j] /= (s + eps);
            }
        };
        norm_cols();
        for (int it = 1; it < iters; it++) {
            norm_rows();
            norm_cols();
        }
        for (int i = 0; i < HC; i++)
            for (int j = 0; j < HC; j++) w[2 * HC + HC * i + j] = c[i][j];
        for (int i = 0; i < 24; i++) hcw[t * 24 + i] = w[i];
    }
    __syncthreads();
    const float *st = streams + (int64_t) t * HC * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) acc += w[i] * st[i * D + d];
        collapsed[(int64_t) t * D + d] = acc;
    }
}

// streams[t][d][:] = post[d] * out[t][:] + sum_s comb[s][d] * streams[t][s][:]   (in place)
MP_KERNEL void glm_hc_post(float *streams, const float *out, const float *hcw, int D) {
    const int t = blockIdx.y;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= D) return;
    const float *w = hcw + t * 24;
    float *st = streams + (int64_t) t * HC * D;
    float r[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) r[i] = st[i * D + x];
    const float o = out[(int64_t) t * D + x];
#pragma unroll
    for (int d = 0; d < HC; d++) {
        float acc = w[HC + d] * o;
#pragma unroll
        for (int src = 0; src < HC; src++) acc += w[2 * HC + HC * src + d] * r[src];
        st[d * D + x] = acc;
    }
}

// y[t][:] = mean over the 4 streams (Glm5NextTextHyperHead)
MP_KERNEL void glm_hc_mean(const float *streams, float *y, int D) {
    const int t = blockIdx.y;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= D) return;
    const float *st = streams + (int64_t) t * HC * D;
    y[(int64_t) t * D + x] = 0.25f * (st[x] + st[D + x] + st[2 * D + x] + st[3 * D + x]);
}

// streams[t][i][:] = x[t][:] for all 4 streams (model input expansion)
MP_KERNEL void glm_hc_expand(const float *x, float *streams, int D) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    const float v = x[(int64_t) t * D + i];
#pragma unroll
    for (int s = 0; s < HC; s++) streams[((int64_t) t * HC + s) * D + i] = v;
}
