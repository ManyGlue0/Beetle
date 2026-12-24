// The input of the drafting head, and how drafts get from it to the pass that checks them.
#include "common.cuh"

// The head's input rows, token b of grid.x: out[b][s] = [rms(e) * enorm ; (rms(H) * hnorm)[s]] for each of the HC
// streams, e the token's embedding (D values) and H the HC D streams after the token before (one norm over all of it).
// 1024 threads.
BT_KERNEL void __launch_bounds__(1024) qw_head_input(const float* __restrict__ e, const float* __restrict__ H, const float* __restrict__ enorm,
                                                const float* __restrict__ hnorm, float* __restrict__ out, int D, int HC, float eps) {
    const int n = HC * D;
    e += (size_t)blockIdx.x * D;
    H += (size_t)blockIdx.x * n;
    out += (size_t)blockIdx.x * 2 * n;
    float se = 0.0f, sh = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) se += e[i] * e[i];
    for (int i = threadIdx.x; i < n; i += blockDim.x) sh += H[i] * H[i];
    se = block_sum(se);
    sh = block_sum(sh);
    const float ie = 1.0f / sqrtf(se / D + eps), ih = 1.0f / sqrtf(sh / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int s = i / D, j = i - s * D;
        out[2 * s * D + j] = e[j] * ie * enorm[j];
        out[2 * s * D + D + j] = H[i] * ih * hnorm[i];
    }
}

// dst[0] = src[0] + add
BT_KERNEL void qw_add_i32(const int* __restrict__ src, int add, int* __restrict__ dst) {
    if (threadIdx.x == 0) dst[0] = src[0] + add;
}

// After the drafts: the tokens of the pass that checks them, tok[0..n] = {tok[t - 1], drafts[0..n)}, and the drafts to
// pinned memory, host[0..n), their chances to host[7..7 + n), then host[15] = 1 for the waiting CPU. drafts: [8] and
// then the chances.
BT_KERNEL void qw_draft_tokens(int* __restrict__ tok, int t, const int* __restrict__ drafts, int n, int* __restrict__ host) {
    if (threadIdx.x == 0) {
        tok[0] = tok[t - 1];
        for (int i = 0; i < n; i++) {
            const int d = drafts[i];
            tok[1 + i] = d;
            ((volatile int*)host)[i] = d;
            ((volatile int*)host)[7 + i] = drafts[8 + i];
        }
        __threadfence_system();
        ((volatile int*)host)[15] = 1;
    }
}
