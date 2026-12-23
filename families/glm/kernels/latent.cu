// Latent attention over the selected positions.
#include "common.cuh"

// ---- MLA attention (absorbed, flash-style, f16 latent cache) -----------------------------------------
// For query t and head h: score_s = scale * q[t][h] . C[sel[t][s]], softmax over s < cnt[t],
// o[t][h] = sum_s p_s * C[sel[t][s]]. All MLA_HG heads of a block share each key tile, keys are streamed
// in tiles of 32 with an online softmax. With splits > 1 the key range is split across blocks and
// partial results go to `part` (combined by mla_combine), which keeps decode (T=1) parallel.
#if __CUDA_ARCH__ >= 800
constexpr int MLA_HG = 16;
#else
constexpr int MLA_HG = 8;  // a block has 64 KB of shared memory at most, and 16 heads take 66
#endif
constexpr int MLA_KT = 32;

// Latent cache formats: f16 [ctx][R], or Q8 = int8 [ctx][R] + f16 scale per 32 values [ctx][R/32].
template <int R, bool Q8>
__device__ __forceinline__ void mla_flash(const float *q, const void *C, const half *Cs, const int *sel,
                                                   int sel_stride, const int *cnt, float scale, float *o, float *part,
                                                   int H, int splits) {
    constexpr int RC = R / 256;
    const int split = blockIdx.x, hg = blockIdx.y, t = blockIdx.z;
    const int h0 = hg * MLA_HG;
    extern __shared__ __align__(16) float smf[];
    float *sq = smf;                                // [HG][R]
    half *sc = (half *) (sq + MLA_HG * R);          // [KT][R]
    float *sp = (float *) (sc + MLA_KT * R);        // [HG][KT]
    float *sm_m = sp + MLA_HG * MLA_KT, *sm_l = sm_m + MLA_HG, *sm_f = sm_l + MLA_HG;
    int *sidx = (int *) (sm_f + MLA_HG);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < MLA_HG * R; i += 256) sq[i] = q[((int64_t) t * H + h0) * R + i];
    if (tid < MLA_HG) {
        sm_m[tid] = -INFINITY;
        sm_l[tid] = 0.f;
    }
    const int n = cnt[t];
    const int per = (n + splits - 1) / splits;
    const int s0 = split * per, s1 = min(n, s0 + per);
    float acc[MLA_HG][RC];
#pragma unroll
    for (int h = 0; h < MLA_HG; h++)
#pragma unroll
        for (int c = 0; c < RC; c++) acc[h][c] = 0.f;
    const int *srow = sel + (int64_t) t * sel_stride;
    __syncthreads();
    for (int kb = s0; kb < s1; kb += MLA_KT) {
        const int nk = min(MLA_KT, s1 - kb);
        if (tid < MLA_KT) sidx[tid] = tid < nk ? srow[kb + tid] : 0;
        __syncthreads();
        if constexpr (Q8) {
            // 16 int8 per thread-iteration -> 16 halves, scaled by the block's f16 scale
            for (int i = tid; i < MLA_KT * R / 16; i += 256) {
                const int kk = i / (R / 16), c = i % (R / 16);
                half2 *dst = (half2 *) (sc + kk * R + c * 16);
                if (kk < nk) {
                    const int64_t row = sidx[kk];
                    const uint4 v = ((const uint4 *) ((const int8_t *) C + row * R))[c];
                    const float d = __half2float(Cs[row * (R / 32) + c / 2]);
                    const int8_t *b = (const int8_t *) &v;
#pragma unroll
                    for (int j = 0; j < 8; j++) dst[j] = __floats2half2_rn(d * b[2 * j], d * b[2 * j + 1]);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; j++) dst[j] = __floats2half2_rn(0.f, 0.f);
                }
            }
        } else {
            for (int i = tid; i < MLA_KT * R / 8; i += 256) {
                const int kk = i / (R / 8), c = i % (R / 8);
                uint4 val = make_uint4(0, 0, 0, 0);
                if (kk < nk) val = ((const uint4 *) ((const half *) C + (int64_t) sidx[kk] * R))[c];
                ((uint4 *) (sc + kk * R))[c] = val;
            }
        }
        __syncthreads();
        for (int kk = warp * 4; kk < warp * 4 + 4; kk++) {
            float d[MLA_HG];
#pragma unroll
            for (int h = 0; h < MLA_HG; h++) d[h] = 0.f;
            for (int r = lane; r < R; r += 32) {
                const float cv = __half2float(sc[kk * R + r]);
#pragma unroll
                for (int h = 0; h < MLA_HG; h++) d[h] += sq[h * R + r] * cv;
            }
#pragma unroll
            for (int h = 0; h < MLA_HG; h++) d[h] = warp_sum(d[h]);
            if (lane == 0)
#pragma unroll
                for (int h = 0; h < MLA_HG; h++) sp[h * MLA_KT + kk] = kk < nk ? d[h] * scale : -INFINITY;
        }
        __syncthreads();
        if (tid < MLA_HG) {
            const float m_old = sm_m[tid];
            float mx = m_old;
            for (int kk = 0; kk < nk; kk++) mx = fmaxf(mx, sp[tid * MLA_KT + kk]);
            const float f = m_old == -INFINITY ? 0.f : expf(m_old - mx);
            float l = sm_l[tid] * f;
            for (int kk = 0; kk < MLA_KT; kk++) {
                const float p = kk < nk ? expf(sp[tid * MLA_KT + kk] - mx) : 0.f;
                sp[tid * MLA_KT + kk] = p;
                l += p;
            }
            sm_m[tid] = mx;
            sm_l[tid] = l;
            sm_f[tid] = f;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < MLA_HG; h++) {
            const float f = sm_f[h];
#pragma unroll
            for (int c = 0; c < RC; c++) {
                float a = acc[h][c] * f;
                for (int kk = 0; kk < nk; kk++) a += sp[h * MLA_KT + kk] * __half2float(sc[kk * R + tid + 256 * c]);
                acc[h][c] = a;
            }
        }
        __syncthreads();
    }
    if (splits == 1) {
#pragma unroll
        for (int h = 0; h < MLA_HG; h++) {
            const float l = sm_l[h];
            const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
            for (int c = 0; c < RC; c++) o[((int64_t) t * H + h0 + h) * R + tid + 256 * c] = acc[h][c] * inv;
        }
    } else {
        float *pp = part + (((int64_t) t * (H / MLA_HG) + hg) * splits + split) * (MLA_HG * R + 2 * MLA_HG);
#pragma unroll
        for (int h = 0; h < MLA_HG; h++)
#pragma unroll
            for (int c = 0; c < RC; c++) pp[h * R + tid + 256 * c] = acc[h][c];
        if (tid < MLA_HG) {
            pp[MLA_HG * R + tid] = sm_m[tid];
            pp[MLA_HG * R + MLA_HG + tid] = sm_l[tid];
        }
    }
}

template <int R>
__device__ __forceinline__ void mla_combine(const float *part, float *o, int H, int splits) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int hg = h / MLA_HG, hh = h % MLA_HG;
    const int64_t stride = MLA_HG * R + 2 * MLA_HG;
    const float *base = part + ((int64_t) t * (H / MLA_HG) + hg) * splits * stride;
    float M = -INFINITY;
    for (int s = 0; s < splits; s++) M = fmaxf(M, base[s * stride + MLA_HG * R + hh]);
    float L = 0.f;
    for (int s = 0; s < splits; s++) {
        const float m = base[s * stride + MLA_HG * R + hh];
        if (m != -INFINITY) L += base[s * stride + MLA_HG * R + MLA_HG + hh] * expf(m - M);
    }
    const float inv = L > 0.f ? 1.f / L : 0.f;
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        float a = 0.f;
        for (int s = 0; s < splits; s++) {
            const float m = base[s * stride + MLA_HG * R + hh];
            if (m != -INFINITY) a += base[s * stride + hh * R + r] * expf(m - M);
        }
        o[((int64_t) t * H + h) * R + r] = a * inv;
    }
}

// part must hold T * H * splits * (R + 2) floats when splits > 1.

// Q8 latent rows: per block of 32 values, d = amax / 127, q = round(x / d)
BT_KERNEL void glm_quant_q8_rows(const float *x, int8_t *q, half *d, int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const float v = x[b * 32 + lane];
    const float amax = warp_max(fabsf(v));
    const float dd = amax / 127.f;
    const float inv = dd > 0.f ? 1.f / dd : 0.f;
    q[b * 32 + lane] = (int8_t) __float2int_rn(v * inv);
    if (lane == 0) d[b] = __float2half(dd);
}

BT_KERNEL void __launch_bounds__(256) glm_mla_f16(const float *q, const void *C, const half *Cs, const int *sel, int sel_stride, const int *cnt, float scale, float *o, float *part, int H, int splits) {
    mla_flash<512, false>(q, C, Cs, sel, sel_stride, cnt, scale, o, part, H, splits);
}
BT_KERNEL void __launch_bounds__(256) glm_mla_q8(const float *q, const void *C, const half *Cs, const int *sel, int sel_stride, const int *cnt, float scale, float *o, float *part, int H, int splits) {
    mla_flash<512, true>(q, C, Cs, sel, sel_stride, cnt, scale, o, part, H, splits);
}
BT_KERNEL void glm_mla_combine(const float *part, float *o, int H, int splits) { mla_combine<512>(part, o, H, splits); }
