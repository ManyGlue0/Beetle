// DFlash2 drafter (Inco AI, block diffusion with dynamic convolutions; its candidate selector is monopoly-cuda's), reference:
// llama.cpp src/models/dflash.cpp + dflash2.cpp, common/speculative.cpp (draft-dflash2). Shares the block attention,
// q/k norm + RoPE and SwiGLU kernels of dspark.cu.

#include "common.cuh"

namespace df {
constexpr int D = 2304;
}

// Target features [4][stride][D] (tap-major) -> q8_1 rows [T][4 D] (the fc input: taps concatenated).
// Grid (4, T), 768 threads (3 values each; a warp covers 32 consecutive values of each third).
INK_EXTERN void __launch_bounds__(768) ink_df_feat_q8(const float* __restrict__ feat, int stride, int8_t* __restrict__ xq, float* __restrict__ xd) {
    using namespace df;
    const int j = blockIdx.x, t = blockIdx.y;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int c = threadIdx.x + s * 768;
        const float v = feat[((size_t)j * stride + t) * D + c];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float id = amax == 0.0f ? 0.0f : 127.0f / amax;
        const size_t e = (size_t)t * 4 * D + j * D + c;
        xq[e] = (int8_t)__float2int_rn(v * id);
        if ((threadIdx.x & 31) == 0) xd[e / 32] = amax / 127.0f;
    }
}

// Dynamic two-tap causal convolution over the block (token axis), per channel c of group c / 16:
//   out[t] (+)= w0[t] x[t] + w1[t] x[t-1],  w_tap[t] = dyn[t][side][tap][c / 16] + base[side][tap][c]
// (dyn rows of 576 = 2 sides x 2 taps x 144 groups; x[-1] = 0). Optional q8_1 copy of the output (oq / od).
// Grid (T), 768 threads (3 channels each).
INK_EXTERN void __launch_bounds__(768) ink_df_conv(const float* __restrict__ x, const float* __restrict__ dyn, const float* __restrict__ base, int side,
                                                   float* __restrict__ out, int accumulate, int8_t* __restrict__ oq, float* __restrict__ od) {
    using namespace df;
    constexpr int G = D / 16;
    const int t = blockIdx.x;
    const float* dr = dyn + (size_t)t * (4 * G) + side * 2 * G;
    const float* br = base + (size_t)side * 2 * D;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int c = threadIdx.x + s * 768, g = c / 16;
        float v = (dr[g] + br[c]) * x[(size_t)t * D + c];
        if (t > 0) v = fmaf(dr[G + g] + br[D + c], x[(size_t)(t - 1) * D + c], v);
        float* o = out + (size_t)t * D + c;
        if (accumulate) v += *o;
        *o = v;
        if (oq) {
            float amax = fabsf(v);
#pragma unroll
            for (int k = 16; k > 0; k >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, k));
            const float id = amax == 0.0f ? 0.0f : 127.0f / amax;
            oq[(size_t)t * D + c] = (int8_t)__float2int_rn(v * id);
            if ((threadIdx.x & 31) == 0) od[((size_t)t * D + c) / 32] = amax / 127.0f;
        }
    }
}
