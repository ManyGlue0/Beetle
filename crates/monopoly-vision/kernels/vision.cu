// Vision transformers. Rows between the kernels are f16, but for the sums that every block adds to, which are f32;
// matrices are f16 rows of K values, K a multiple of 32. A row belongs to the patch whose (y, x) in the grid `at`
// tells; the patches of a token follow each other, so that the final merge is a plain reshape of its rows into one.
#include "common.cuh"

namespace {
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    // Turing: k 0..7 (a0, a1, b0) then k 8..15 (a2, a3, b1)
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred) {
#if __CUDA_ARCH__ >= 800
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int n = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(n));
#else
    *reinterpret_cast<uint4*>(smem) = pred ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void cp_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;");
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
#endif
}

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }

__device__ __forceinline__ float silu(float x) { return x * sigmoidf(x); }

enum Mode { HALVES, GELU, GELU_TANH, ADD, FLOATS, SILU, RELU };
}  // namespace

// pix [3][H][W] (normalized) -> rows of 3 * ps * ps values (channel, ky, kx; kx fastest: the conv weight's layout) and
// zeros up to ld, as f16 (`halves`) or as f32 (`floats`). Grid N patches, 256 threads.
MP_KERNEL void vit_patch(const float* __restrict__ pix, int W, int H, int ps, const int2* __restrict__ at, __half* __restrict__ halves,
                         float* __restrict__ floats, int ld) {
    const int r = blockIdx.x, kk = ps * ps, n = 3 * kk, py = at[r].x, px = at[r].y;
    for (int j = threadIdx.x; j < ld; j += blockDim.x) {
        const int c = j / kk, ky = (j % kk) / ps, kx = j % ps;
        const float v = j < n ? pix[((size_t)c * H + py * ps + ky) * W + px * ps + kx] : 0.0f;
        if (halves) halves[(size_t)r * ld + j] = __float2half_rn(v);
        else floats[(size_t)r * ld + j] = v;
    }
}

// where patch p of n is on a side of `side` places
__device__ __forceinline__ float vit_place(int p, int n, int side, int grid) {
    if (grid == 0) return n > 1 ? (float)p * (float)(side - 1) / (float)(n - 1) : 0.0f;
    return fminf(fmaxf(((float)p + 0.5f) * (float)side / (float)n - 0.5f, 0.0f), (float)(side - 1));
}

// The places that patch p of n takes from with linear weights that reach further where the grid gets smaller: the first,
// how many, and by how much what the place `at` adds counts, before all are divided by their sum.
struct Smooth {
    float center, spread;
    int first, end;
    __device__ __forceinline__ Smooth(int p, int n, int side) {
        const float scale = (float)side / (float)n;
        spread = fmaxf(scale, 1.0f);
        center = ((float)p + 0.5f) * scale;
        first = max((int)(center - spread + 0.5f), 0);
        end = min((int)(center + spread + 0.5f), side);
    }
    __device__ __forceinline__ float weight(int at) const { return fmaxf(1.0f - fabsf((float)at + 0.5f - center) / spread, 0.0f); }
};

// x[r] += bias (if any) + the learned position embedding (side x side rows of D, row y * side + x) bilinearly
// resampled to hp x wp patches, with aligned corners (grid 0), with aligned edges (1), or those and smoothed where there
// are fewer patches than places (2). Or the sum of two of its rows, the column's and the one `side` after the row's
// (3). Grid N, 256 threads.
MP_KERNEL void vit_pos(float* __restrict__ x, const float* __restrict__ bias, const float* __restrict__ pe, int side, int hp, int wp,
                       const int2* __restrict__ at, int grid, int D) {
    const int r = blockIdx.x;
    if (grid == 3) {
        const float *px = pe + (size_t)at[r].y * D, *py = pe + (size_t)(side + at[r].x) * D;
        for (int i = threadIdx.x; i < D; i += blockDim.x) x[(size_t)r * D + i] += (bias ? bias[i] : 0.0f) + px[i] + py[i];
        return;
    }
    if (grid == 2) {
        const Smooth y(at[r].x, hp, side), c(at[r].y, wp, side);
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            float sum = 0.0f, all = 0.0f;
            for (int gy = y.first; gy < y.end; ++gy)
                for (int gx = c.first; gx < c.end; ++gx) {
                    const float w = y.weight(gy) * c.weight(gx);
                    sum += w * pe[(size_t)(gy * side + gx) * D + i];
                    all += w;
                }
            x[(size_t)r * D + i] += (bias ? bias[i] : 0.0f) + sum / all;
        }
        return;
    }
    const float sy = vit_place(at[r].x, hp, side, grid), sx = vit_place(at[r].y, wp, side, grid);
    const int y0 = min((int)floorf(sy), side - 1), x0 = min((int)floorf(sx), side - 1);
    const int y1 = min(y0 + 1, side - 1), x1 = min(x0 + 1, side - 1);
    const float fy = sy - (float)y0, fx = sx - (float)x0;
    const float w00 = (1 - fy) * (1 - fx), w01 = (1 - fy) * fx, w10 = fy * (1 - fx), w11 = fy * fx;
    const float *p00 = pe + (size_t)(y0 * side + x0) * D, *p01 = pe + (size_t)(y0 * side + x1) * D;
    const float *p10 = pe + (size_t)(y1 * side + x0) * D, *p11 = pe + (size_t)(y1 * side + x1) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        x[(size_t)r * D + i] += (bias ? bias[i] : 0.0f) + w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
}

// LayerNorm(x[r]) * w + b (if any) over D values, without taking the mean away with `rms`; to f16 (`halves`) or to f32
// (`floats`, which may be x), where it is added with `add`. Grid N, 256 threads.
MP_KERNEL void vit_norm(const float* x, const float* __restrict__ w, const float* __restrict__ b, __half* __restrict__ halves, float* floats, int D,
                        float eps, int rms, int add) {
    const size_t row = (size_t)blockIdx.x * D;
    const float* xr = x + row;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += xr[i];
    const float all = block_sum(s), mean = rms ? 0.0f : all / (float)D;
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = xr[i] - mean;
        v += d * d;
    }
    const float inv = rsqrtf(block_sum(v) / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float y = (xr[i] - mean) * inv * w[i] + (b ? b[i] : 0.0f);
        if (halves) halves[row + i] = __float2half_rn(y);
        else floats[row + i] = add ? floats[row + i] + y : y;
    }
}

// Rows of `width` values in x, which are `ld` apart and f16 or f32 (`floats`), limited to pairs of the least and the most,
// one for each `per` values. Grid (ceil(width / 256), rows), 256 threads.
MP_KERNEL void vit_limit(void* x, int floats, int ld, int width, const float2* __restrict__ limits, int per) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const size_t at = (size_t)blockIdx.y * ld + i;
    const float2 l = limits[i / per];
    if (floats) {
        float* p = static_cast<float*>(x) + at;
        *p = fminf(fmaxf(*p, l.x), l.y);
    } else {
        __half* p = static_cast<__half*>(x) + at;
        *p = __float2half_rn(fminf(fmaxf(__half2float(*p), l.x), l.y));
    }
}

// The mean of `per` rows of D values that follow each other, times `factor`, then (v - less) * scale if they are there,
// and divided by the root mean square of the D values. Grid N / per, 256 threads.
MP_KERNEL void vit_pool(const float* __restrict__ x, int per, float factor, const float* __restrict__ less, const float* __restrict__ scale,
                        __half* __restrict__ out, int D, float eps) {
    const float* rows = x + (size_t)blockIdx.x * per * D;
    // a thread has every 256th value: no more than 32 of them
    float mine[32], v = 0.0f;
    for (int i = threadIdx.x, n = 0; i < D; i += blockDim.x, ++n) {
        float sum = 0.0f;
        for (int p = 0; p < per; ++p) sum += rows[(size_t)p * D + i];
        sum *= factor / (float)per;
        mine[n] = less ? (sum - less[i]) * scale[i] : sum;
        v += mine[n] * mine[n];
    }
    const float inv = rsqrtf(block_sum(v) / (float)D + eps);
    for (int i = threadIdx.x, n = 0; i < D; i += blockDim.x, ++n) out[(size_t)blockIdx.x * D + i] = __float2half_rn(mine[n] * inv);
}

// The mean of `per` rows of D values that follow each other. Grid (ceil(D / 256), N / per), 256 threads.
MP_KERNEL void vit_mean(const float* __restrict__ x, int per, __half* __restrict__ out, int D) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= D) return;
    const float* rows = x + (size_t)blockIdx.y * per * D;
    float sum = 0.0f;
    for (int p = 0; p < per; ++p) sum += rows[(size_t)p * D + i];
    out[(size_t)blockIdx.y * D + i] = __float2half_rn(sum / (float)per);
}

// out[i] = x[i] for i < n. Grid ceil(n / 256), 256 threads.
MP_KERNEL void vit_halves(const float* __restrict__ x, __half* __restrict__ out, long long n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)n) out[i] = __float2half_rn(x[i]);
}

// out[r] = x[r] + row for rows of D values. Grid (ceil(D / 256), rows), 256 threads.
MP_KERNEL void vit_add_row(const float* __restrict__ x, const float* __restrict__ row, float* __restrict__ out, int D) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < D) out[(size_t)blockIdx.y * D + i] = x[(size_t)blockIdx.y * D + i] + row[i];
}

// Y = X W^T + bias (if any) for M rows, and then by mode: f16 out, as it is or after a GELU (exact or with tanh), a SiLU or a ReLU; or
// f32 out, times `scale` (if any), added to what is there or not. X rows are ldx apart, those of out ldo; N is even.
// Grid (ceil(N / 128), ceil(M / 128)), 256 threads: 8 warps as 2 (m) x 4 (n), with a tile of 64 x 32 each.
MP_KERNEL void __launch_bounds__(256) vit_mm(const __half* __restrict__ X, int ldx, const __half* __restrict__ W, const float* __restrict__ bias,
                                             const float* __restrict__ scale, void* out, int ldo, int M, int N, int K, int mode) {
    constexpr int BM = 128, BN = 128, BK = 32, SS = 40;  // SS: shared row stride in halves (80 B, ldmatrix conflict-free)
    __shared__ __align__(16) __half as[2][BM * SS];
    __shared__ __align__(16) __half ws[2][BN * SS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

    // each thread copies 2 x 16 B of A and of W per stage (128 rows x 4 chunks of 8 halves)
    auto stage = [&](int buf, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + 256 * i, r = idx >> 2, c = (idx & 3) * 8;
            const int m = m0 + r;
            cp_async16(&as[buf][r * SS + c], X + (size_t)min(m, M - 1) * ldx + k0 + c, m < M);
            cp_async16(&ws[buf][r * SS + c], W + (size_t)min(n0 + r, N - 1) * K + k0 + c, n0 + r < N);
        }
        cp_commit();
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int nk = K / BK;
    stage(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < nk) {
            stage(buf ^ 1, (kt + 1) * BK);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const __half* A = as[buf];
        const __half* B = ws[buf];
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[4][4], bf[2][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) ldsm_x4(af[mt], A + (wm * 64 + mt * 16 + (lane & 15)) * SS + kk + (lane >> 4) * 8);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int mi = lane >> 3, row = lane & 7;
                ldsm_x4(bf[np], B + (wn * 32 + np * 16 + (mi >> 1) * 8 + row) * SS + kk + (mi & 1) * 8);
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    mma_f16(acc[mt][2 * np], af[mt], bf[np][0], bf[np][1]);
                    mma_f16(acc[mt][2 * np + 1], af[mt], bf[np][2], bf[np][3]);
                }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n = n0 + wn * 32 + nt * 8 + 2 * tig;
            if (n >= N) continue;
            const float b0 = bias ? bias[n] : 0.0f, b1 = bias ? bias[n + 1] : 0.0f;
            const float s0 = scale ? scale[n] : 1.0f, s1 = scale ? scale[n + 1] : 1.0f;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int m = m0 + wm * 64 + mt * 16 + g + 8 * hh;
                if (m >= M) continue;
                const size_t o = (size_t)m * ldo + n;
                const float v0 = acc[mt][nt][2 * hh] + b0, v1 = acc[mt][nt][2 * hh + 1] + b1;
                if (mode <= GELU_TANH || mode >= SILU) {
                    const __half2 h = mode == HALVES ? __floats2half2_rn(v0, v1) : mode == SILU ? __floats2half2_rn(silu(v0), silu(v1)) : mode == RELU ? __floats2half2_rn(fmaxf(v0, 0.0f), fmaxf(v1, 0.0f)) : mode == GELU ? __floats2half2_rn(gelu(v0), gelu(v1))
                                                                                                : __floats2half2_rn(gelu_tanh(v0), gelu_tanh(v1));
                    *reinterpret_cast<__half2*>(static_cast<__half*>(out) + o) = h;
                } else {
                    float2* p = reinterpret_cast<float2*>(static_cast<float*>(out) + o);
                    const float2 before = mode == ADD ? *p : make_float2(0.0f, 0.0f);
                    *p = make_float2(before.x + s0 * v0, before.y + s1 * v1);
                }
            }
        }
    }
}

// qkv [N][3 D]: the 2D rope on q and k. Of the hd / 2 pairs of a head the first half turns with one coordinate of the
// patch and the rest with the other (`swap`: the column first), counted from `from`; freq [hd / 2] has theirs. The
// values of a pair are hd / 2 apart (`pairs` 0), neighbours (1), or hd / 4 apart, with each half of a head for one of the
// coordinates (2). Grid N, 256 threads.
MP_KERNEL void vit_rope(__half* __restrict__ qkv, int D, int hd, const int2* __restrict__ at, const float* __restrict__ freq, int swap, int from,
                        int pairs) {
    const int r = blockIdx.x, half = hd / 2, q4 = hd / 4, np = 2 * (D / hd) * half;
    __half* row = qkv + (size_t)r * 3 * D;
    const float first = (float)((swap ? at[r].y : at[r].x) + from), second = (float)((swap ? at[r].x : at[r].y) + from);
    for (int p = threadIdx.x; p < np; p += blockDim.x) {
        const int which = p / (np / 2), h = (p % (np / 2)) / half, i = p % half;
        const int o = which * D + h * hd + (pairs == 1 ? 2 * i : pairs == 2 && i >= q4 ? i + q4 : i);
        const int o2 = o + (pairs == 1 ? 1 : pairs == 2 ? q4 : half);
        const float a = __half2float(row[o]), c = __half2float(row[o2]);
        const float theta = (i < q4 ? first : second) * freq[i];
        // reduced to [-pi, pi]: the fast-math sine is only accurate on small arguments
        const float red = theta - 6.283185307179586f * rintf(theta * 0.15915494309189535f);
        float sn, cs;
        __sincosf(red, &sn, &cs);
        row[o] = __float2half_rn(a * cs - c * sn);
        row[o2] = __float2half_rn(a * sn + c * cs);
    }
}

// The rows of a head of q (which 0), k (1) or v (2) in qkv [N][3 D] divided by their root mean square, times w [HD] for q
// and k. Grid (N, heads, 2 or 3), 128 threads: sums over a block need whole warps, and HD may be 72.
MP_KERNEL void vit_head_norm(__half* __restrict__ qkv, int D, int hd, const float* __restrict__ wq, const float* __restrict__ wk, float eps) {
    const int i = threadIdx.x, which = blockIdx.z;
    __half* p = qkv + ((size_t)blockIdx.x * 3 + which) * D + blockIdx.y * hd + i;
    const float v = i < hd ? __half2float(*p) : 0.0f;
    const float inv = rsqrtf(block_sum(v * v) / (float)hd + eps);
    if (i < hd) *p = __float2half_rn(v * inv * (which == 2 ? 1.0f : (which ? wk : wq)[i]));
}

// Between the matrices of a convolution block: abc [N][3 D], out [N][D] = b * conv(a * c), where the conv of each value is
// over the 3 x 3 patches around a patch, w [D][3][3], with zeros outside the image. The patches are in the order of
// tokens, row by row, in an image `columns` patches wide. Grid N, 256 threads.
MP_KERNEL void vit_conv(const __half* __restrict__ abc, const float* __restrict__ w, const int2* __restrict__ at, int columns, int rows,
                        __half* __restrict__ out, int D) {
    const int r = blockIdx.x, y = at[r].x, x = at[r].y;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float sum = 0.0f;
#pragma unroll
        for (int dy = -1; dy <= 1; ++dy)
#pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                const int py = y + dy, px = x + dx;
                if (py < 0 || px < 0 || py >= rows || px >= columns) continue;
                const __half* p = abc + (size_t)((py / 2 * (columns / 2) + px / 2) * 4 + py % 2 * 2 + px % 2) * 3 * D;
                sum += w[i * 9 + (dy + 1) * 3 + dx + 1] * __half2float(p[i]) * __half2float(p[2 * D + i]);
            }
        out[(size_t)r * D + i] = __float2half_rn(sum * __half2float(abc[((size_t)r * 3 + 1) * D + i]));
    }
}

// Between the matrices of a gated MLP: gu [T][2 N], out [T][N] = act(first half) * second half, where act is a SiLU or a
// GELU with tanh. Grid (N / 256, T), 256 threads.
MP_KERNEL void vit_gated(const __half* __restrict__ gu, __half* __restrict__ out, int N, int gelu) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const __half* p = gu + (size_t)blockIdx.y * 2 * N + i;
    const float g = __half2float(p[0]);
    out[(size_t)blockIdx.y * N + i] = __float2half_rn((gelu ? gelu_tanh(g) : g / (1.0f + __expf(-g))) * __half2float(p[N]));
}

// Non-causal attention over N patches: qkv [N][3 D] (q, k, v of H heads of HD values), out [N][D]. Heads are filled up
// with zeros to whole 16s. Grid (ceil(N / 64), H), 128 threads, 16 queries for each warp.
template <int HD>
__device__ __forceinline__ void vit_attn(const __half* __restrict__ qkv, __half* __restrict__ out, int N, int D) {
    constexpr int KP = (HD + 15) / 16, B = 64, S = 16 * KP + 8;
    __shared__ __align__(16) __half ks[B * S];
    __shared__ __align__(16) __half vs[B * S];
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int qw = blockIdx.x * 64 + 16 * warp;
    const int ra = min(qw + g, N - 1), rb = min(qw + g + 8, N - 1);
    const size_t ld = 3 * (size_t)D;
    const float scale = rsqrtf((float)HD);

    uint32_t qf[KP][4];
    {
        const __half* qa = qkv + (size_t)ra * ld + h * HD;
        const __half* qb = qkv + (size_t)rb * ld + h * HD;
#pragma unroll
        for (int k = 0; k < KP; ++k) {
            const bool full = 16 * k + 8 < HD;
            qf[k][0] = *reinterpret_cast<const uint32_t*>(qa + 16 * k + 2 * tig);
            qf[k][1] = *reinterpret_cast<const uint32_t*>(qb + 16 * k + 2 * tig);
            qf[k][2] = full ? *reinterpret_cast<const uint32_t*>(qa + 16 * k + 8 + 2 * tig) : 0;
            qf[k][3] = full ? *reinterpret_cast<const uint32_t*>(qb + 16 * k + 8 + 2 * tig) : 0;
        }
    }
    float o[2 * KP][4];
#pragma unroll
    for (int i = 0; i < 2 * KP; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) o[i][j] = 0.0f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;

    for (int k0 = 0; k0 < N; k0 += B) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < KP; ++i) {
            const int idx = threadIdx.x + 128 * i, rr = idx / (2 * KP), pp = idx % (2 * KP);
            const int j = k0 + rr;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (j < N && 8 * pp < HD) {
                kv = *reinterpret_cast<const uint4*>(qkv + (size_t)j * ld + D + h * HD + pp * 8);
                vv = *reinterpret_cast<const uint4*>(qkv + (size_t)j * ld + 2 * D + h * HD + pp * 8);
            }
            *reinterpret_cast<uint4*>(ks + rr * S + pp * 8) = kv;
            *reinterpret_cast<uint4*>(vs + rr * S + pp * 8) = vv;
        }
        __syncthreads();

        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0.0f;
#pragma unroll
        for (int k = 0; k < KP; ++k) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int mi = lane >> 3, row = lane & 7;
                uint32_t b[4];
                ldsm_x4(b, ks + (16 * np + (mi >> 1) * 8 + row) * S + 16 * k + (mi & 1) * 8);
                mma_f16(s[2 * np], qf[k], b[0], b[1]);
                mma_f16(s[2 * np + 1], qf[k], b[2], b[3]);
            }
        }
        float tma = -INFINITY, tmb = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = k0 + 8 * nt + 2 * tig + e;
                float x0 = s[nt][e] * scale, x1 = s[nt][2 + e] * scale;
                if (j >= N) x0 = x1 = -INFINITY;
                s[nt][e] = x0;
                s[nt][2 + e] = x1;
                tma = fmaxf(tma, x0);
                tmb = fmaxf(tmb, x1);
            }
        }
        tma = fmaxf(tma, __shfl_xor_sync(0xffffffffu, tma, 1));
        tma = fmaxf(tma, __shfl_xor_sync(0xffffffffu, tma, 2));
        tmb = fmaxf(tmb, __shfl_xor_sync(0xffffffffu, tmb, 1));
        tmb = fmaxf(tmb, __shfl_xor_sync(0xffffffffu, tmb, 2));
        const float na = fmaxf(ma, tma), nb = fmaxf(mb, tmb);
        const float ca = __expf(ma - na), cb = __expf(mb - nb);
        ma = na;
        mb = nb;
        float sa = 0.0f, sb = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = __expf(s[nt][0] - na);
            s[nt][1] = __expf(s[nt][1] - na);
            s[nt][2] = __expf(s[nt][2] - nb);
            s[nt][3] = __expf(s[nt][3] - nb);
            sa += s[nt][0] + s[nt][1];
            sb += s[nt][2] + s[nt][3];
        }
        la = la * ca + sa;
        lb = lb * cb + sb;
#pragma unroll
        for (int i = 0; i < 2 * KP; ++i) {
            o[i][0] *= ca;
            o[i][1] *= ca;
            o[i][2] *= cb;
            o[i][3] *= cb;
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t pf[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                    pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int dp = 0; dp < KP; ++dp) {
                const int mi = lane >> 3, row = lane & 7;
                uint32_t b[4];
                ldsm_x4_t(b, vs + (16 * kk + (mi & 1) * 8 + row) * S + 16 * dp + (mi >> 1) * 8);
                mma_f16(o[2 * dp], pf, b[0], b[1]);
                mma_f16(o[2 * dp + 1], pf, b[2], b[3]);
            }
        }
    }
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1);
    lb += __shfl_xor_sync(0xffffffffu, lb, 2);
    const float ia = 1.0f / la, ib = 1.0f / lb;
    const int ta = qw + g, tb = qw + g + 8;
#pragma unroll
    for (int nt = 0; nt < HD / 8; ++nt) {
        const int dim = h * HD + 8 * nt + 2 * tig;
        if (ta < N) *reinterpret_cast<__half2*>(out + (size_t)ta * D + dim) = __floats2half2_rn(o[nt][0] * ia, o[nt][1] * ia);
        if (tb < N) *reinterpret_cast<__half2*>(out + (size_t)tb * D + dim) = __floats2half2_rn(o[nt][2] * ib, o[nt][3] * ib);
    }
}
MP_KERNEL void __launch_bounds__(128) vit_attn_64(const __half* __restrict__ qkv, __half* __restrict__ out, int N, int D) {
    vit_attn<64>(qkv, out, N, D);
}
MP_KERNEL void __launch_bounds__(128) vit_attn_72(const __half* __restrict__ qkv, __half* __restrict__ out, int N, int D) {
    vit_attn<72>(qkv, out, N, D);
}
MP_KERNEL void __launch_bounds__(128) vit_attn_96(const __half* __restrict__ qkv, __half* __restrict__ out, int N, int D) {
    vit_attn<96>(qkv, out, N, D);
}
MP_KERNEL void __launch_bounds__(128) vit_attn_128(const __half* __restrict__ qkv, __half* __restrict__ out, int N, int D) {
    vit_attn<128>(qkv, out, N, D);
}
