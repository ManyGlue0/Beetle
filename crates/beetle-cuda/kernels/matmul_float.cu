#include "mvf.cuh"

// Float weights (ggml F32 = 0, F16 = 1, BF16 = 30) against f32 activations: Y[T][N] = X W^T, a classic tiled
// SGEMM. Block 256 threads takes 64 rows x 64 tokens, 16 values of K per stage; thread (ty, tx) computes rows
// ty + 16 i and tokens tx + 16 j (i, j < 4). Any N, T; K a multiple of 16. x rows are ldx floats apart.
template <int FT>
__device__ __forceinline__ void mm_f(const uint8_t* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                                     int T, int kslice, size_t pstride) {
    __shared__ float sw[16][65], sx[16][65];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int row0 = blockIdx.x * 64, col0 = blockIdx.y * 64;
    float acc[4][4] = {};
    const int kb = blockIdx.z * kslice, ke = min(K, kb + kslice);
    y += blockIdx.z * pstride;
    for (int k0 = kb; k0 < ke; k0 += 16) {
        // 64 x 16 of each: 4 values per thread, k fastest (coalesced along K)
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = tid + 256 * p, kk = i & 15, r = i >> 4;
            sw[kk][r] = row0 + r < N ? fval(W, FT, (size_t)(row0 + r) * K + k0 + kk) : 0.0f;
            sx[kk][r] = col0 + r < T ? x[(size_t)(col0 + r) * ldx + k0 + kk] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sw[kk][ty + 16 * i], b[i] = sx[kk][tx + 16 * i];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = row0 + ty + 16 * i, c = col0 + tx + 16 * j;
            if (r < N && c < T) y[(size_t)c * ldy + r] = acc[i][j];
        }
}

// bt_mm_f: grid (ceil(N / 64), ceil(T / 64), K slices), 256 threads; fmt the ggml type of W; kslice a multiple of
// 16 (partial sums of slice z at y + z pstride, as bt_mm_q).
BT_KERNEL void __launch_bounds__(256) bt_mm_f(const uint8_t* __restrict__ W, int fmt, int N, int K, const float* __restrict__ x, int ldx,
                                              float* __restrict__ y, int ldy, int T, int kslice, long long pstride) {
    if (fmt == 0) mm_f<0>(W, N, K, x, ldx, y, ldy, T, kslice, (size_t)pstride);
    else if (fmt == 1) mm_f<1>(W, N, K, x, ldx, y, ldy, T, kslice, (size_t)pstride);
    else mm_f<30>(W, N, K, x, ldx, y, ldy, T, kslice, (size_t)pstride);
}

// Float weights on the BF16 tensor cores (sm_80 on): x split as hi + lo (both bf16, ~16 mantissa bits together), F32
// weights too (W = hi + lo; BF16 weights are exact): Y = Wh Xh + Wh Xl (+ Wl Xh), f32 accumulation. Block 256
// threads: 128 rows x 64 tokens, 32 values of K per stage; warp w rows 32 (w % 4), tokens 32 (w / 4). Any N, T;
// K and kslice multiples of 32.
namespace mmf {
// [rows][32] bf16 tiles: chunk c (8 values) of row r at chunk c ^ ((r >> 1) & 3), conflict-free ldmatrix
__device__ __forceinline__ int sw(int row, int col) { return row * 32 + ((((col >> 3) ^ ((row >> 1) & 3))) << 3) + (col & 7); }
__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r = 0;
#if __CUDA_ARCH__ >= 800
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
#endif
    return r;
}
__device__ __forceinline__ float bf_lo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float bf_hi(uint32_t p) { return __uint_as_float(p & 0xffff0000u); }
// 4 floats to hi (and lo) bf16 at a tile position (col % 4 == 0)
__device__ __forceinline__ void st4(uint16_t* th, uint16_t* tl, int row, int col, float4 v) {
    uint2 h;
    h.x = bf2(v.x, v.y), h.y = bf2(v.z, v.w);
    *reinterpret_cast<uint2*>(th + sw(row, col)) = h;
    if (tl) {
        uint2 l;
        l.x = bf2(v.x - bf_lo(h.x), v.y - bf_hi(h.x)), l.y = bf2(v.z - bf_lo(h.y), v.w - bf_hi(h.y));
        *reinterpret_cast<uint2*>(tl + sw(row, col)) = l;
    }
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const uint16_t* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

template <int FT>
__device__ __forceinline__ void mm_fm(const uint8_t* __restrict__ W, int N, int K, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                                      int T, int kslice, size_t pstride) {
    constexpr bool WL = FT == 0;  // weights need a lo part
    __shared__ __align__(16) uint16_t sWh[128 * 32], sWl[WL ? 128 * 32 : 8], sXh[64 * 32], sXl[64 * 32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 128, col0 = blockIdx.y * 64, wm = 32 * (warp & 3), wn = 32 * (warp >> 2);
    const int kb = blockIdx.z * kslice, ke = min(K, kb + kslice);
    y += blockIdx.z * pstride;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    // this thread's global loads per stage: W (F32: 4 float4, rows i >> 3; BF16: 2 x 8 values, rows i >> 2) and
    // x (2 float4, tokens i >> 3), with i = tid + 256 p; rows past N read row N - 1, tokens past T token T - 1
    float4 wf[WL ? 4 : 1];
    uint4 wb[WL ? 1 : 2];
    float4 xf[2];
    auto load = [&](int k0) {
        if (WL) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int i = tid + 256 * p;
                wf[p] = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(W) + (size_t)min(row0 + (i >> 3), N - 1) * K + k0 + (i & 7) * 4);
            }
        } else {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = tid + 256 * p;
                wb[p] = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(W) + (size_t)min(row0 + (i >> 2), N - 1) * K + k0 + (i & 3) * 8);
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + 256 * p;
            xf[p] = *reinterpret_cast<const float4*>(x + (size_t)min(col0 + (i >> 3), T - 1) * ldx + k0 + (i & 7) * 4);
        }
    };
    load(kb);
    for (int k0 = kb; k0 < ke; k0 += 32) {
        if (WL) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int i = tid + 256 * p;
                st4(sWh, sWl, i >> 3, (i & 7) * 4, wf[p]);
            }
        } else {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = tid + 256 * p;
                *reinterpret_cast<uint4*>(sWh + sw(i >> 2, (i & 3) * 8)) = wb[p];
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + 256 * p;
            st4(sXh, sXl, i >> 3, (i & 7) * 4, xf[p]);
        }
        __syncthreads();
        if (k0 + 32 < ke) load(k0 + 32);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t ah[2][4], al[2][4], bh[2][4], bl[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int o = sw(wm + 16 * i + (lane & 7) + 8 * ((lane >> 3) & 1), 16 * kk + 8 * (lane >> 4));
                ldsm4(ah[i], sWh + o);
                if (WL) ldsm4(al[i], sWl + o);
            }
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int o = sw(wn + 16 * jj + (lane & 7) + 8 * (lane >> 4), 16 * kk + 8 * ((lane >> 3) & 1));
                ldsm4(bh[jj], sXh + o);
                ldsm4(bl[jj], sXl + o);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t* h = &bh[j >> 1][2 * (j & 1)];
                    const uint32_t* l = &bl[j >> 1][2 * (j & 1)];
                    mma(acc[i][j], ah[i], l[0], l[1]);
                    if (WL) mma(acc[i][j], al[i], h[0], h[1]);
                    mma(acc[i][j], ah[i], h[0], h[1]);
                }
        }
        __syncthreads();
    }
    // C fragment: (row g, tokens 2 t4, 2 t4 + 1), (row g + 8, same tokens)
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = row0 + wm + 16 * i + g + 8 * (e >> 1), c = col0 + wn + 8 * j + 2 * t4 + (e & 1);
                if (r < N && c < T) y[(size_t)c * ldy + r] = acc[i][j][e];
            }
}
}  // namespace mmf

// bt_mm_fm: grid (ceil(N / 128), ceil(T / 64), K slices), 256 threads; fmt 0 (F32) or 30 (BF16).
BT_KERNEL void __launch_bounds__(256) bt_mm_fm(const uint8_t* __restrict__ W, int fmt, int N, int K, const float* __restrict__ x, int ldx,
                                               float* __restrict__ y, int ldy, int T, int kslice, long long pstride) {
    if (fmt == 0) mmf::mm_fm<0>(W, N, K, x, ldx, y, ldy, T, kslice, (size_t)pstride);
    else mmf::mm_fm<30>(W, N, K, x, ldx, y, ldy, T, kslice, (size_t)pstride);
}

// y[t][n] = sum_z parts[z pstride + t ldy + n] for n < N, t < T (the split-K partials, in slice order)
BT_KERNEL void bt_sum_parts(const float* __restrict__ parts, int S, long long pstride, float* __restrict__ y, int ldy, int N, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * T) return;
    const size_t o = (size_t)(i / N) * ldy + i % N;
    float s = 0.0f;
    for (int z = 0; z < S; ++z) s += parts[z * pstride + o];
    y[o] = s;
}

// The tiles that bt_mm_q cut into slices: y of tile whole + i = sum of parts[i slices .. (i + 1) slices][BN][BM].
BT_KERNEL void bt_sum_tiles(const float* __restrict__ parts, int slices, int whole, int n_tiles, int BM, int BN, float* __restrict__ y, int ldy, int N, int T) {
    const int size = BM * BN, i = blockIdx.x * blockDim.x + threadIdx.x, o = i % size, tile = whole + i / size, across = (T + BN - 1) / BN;
    const int row = tile / across * BM + o % BM, token = tile % across * BN + o / BM;
    if (tile >= n_tiles || row >= N || token >= T) return;
    float s = 0.0f;
    for (int z = 0; z < slices; ++z) s += parts[((size_t)(i / size) * slices + z) * size + o];
    y[(size_t)token * ldy + row] = s;
}

// The expert lists of a batch: ids [n] (n = tokens x n_used, entry i = token i / n_used's slot i % n_used) grouped
// by expert into ent (entry indices, expert-major), and the tiles of at most BN entries of one expert: tiles[k] =
// (expert, begin, end, 0), *n_tiles of them. One block of 1024 threads; n_expert <= 1024.
BT_KERNEL void __launch_bounds__(1024) bt_moe_group(const int* __restrict__ ids, int n, int n_expert, int BN, int* __restrict__ ent, int4* __restrict__ tiles,
                                                    int* __restrict__ n_tiles) {
    __shared__ int cnt[1024], off[1024], wc[32], wt[32];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 1024) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    // exclusive scans of the entry counts and of the tile counts over the experts (thread e: expert e)
    const int c = tid < n_expert ? cnt[tid] : 0, nt = (c + BN - 1) / BN;
    int sc = c, st = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, sc, o), b = __shfl_up_sync(0xffffffffu, st, o);
        if (lane >= o) {
            sc += a;
            st += b;
        }
    }
    if (lane == 31) {
        wc[w] = sc;
        wt[w] = st;
    }
    __syncthreads();
    if (w == 0) {
        int a = wc[lane], b = wt[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, a, o), y = __shfl_up_sync(0xffffffffu, b, o);
            if (lane >= o) {
                a += x;
                b += y;
            }
        }
        wc[lane] = a;
        wt[lane] = b;
    }
    __syncthreads();
    const int eo = sc - c + (w > 0 ? wc[w - 1] : 0), to = st - nt + (w > 0 ? wt[w - 1] : 0);
    off[tid] = eo;
    for (int b = 0; b < nt; ++b) tiles[to + b] = make_int4(tid, eo + b * BN, eo + min((b + 1) * BN, c), 0);
    if (tid == 1023) *n_tiles = to + nt;
    __syncthreads();
    for (int i = tid; i < n; i += 1024) ent[atomicAdd(&off[ids[i]], 1)] = i;
}
