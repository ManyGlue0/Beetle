// Q8_0 matrices times the q8_1 activations of a few tokens: every row of a matrix is read once for all of them.

#include "common.cuh"

struct MVSegQB {
    const int8_t* qs;  // int8 [rows][K]
    const __half* d;   // [rows][K/32]
    const int8_t* xq;  // [T][K]
    const float* xd;   // [T][K/32]
    float* y;          // y[t * ldy + row]
    int n;
    int ldy;
};
struct MVQB4 {
    MVSegQB s[4];
    int nseg;
    int K;
};

namespace mvb {
// The part of a row from group c0 of 16 values on, ROUNDS * 32 groups or what there is. All of the weights are asked for
// before the first is used, or each round would wait for memory again; a lane past the end asks for a group that is
// needed anyway and counts it as 0, as a branch would make them wait too.
template <int T, int ROUNDS>
__device__ __forceinline__ void dots(const MVSegQB& s, int row, int K, int c0, float (&acc)[T]) {
    const int lane = threadIdx.x & 31, groups = K / 16;
    const int4* qs = reinterpret_cast<const int4*>(s.qs + (size_t)row * K);
    const __half* d = s.d + (size_t)row * (K / 32);
    int4 q[ROUNDS];
    float wd[ROUNDS];
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int c = c0 + r * 32 + lane, at = c < groups ? c : min(lane, groups - 1);
        q[r] = __ldg(qs + at);
        wd[r] = c < groups ? __half2float(__ldg(d + (at >> 1))) : 0.0f;
    }
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int c = c0 + r * 32 + lane, at = c < groups ? c : min(lane, groups - 1);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 x = __ldg(reinterpret_cast<const int4*>(s.xq + (size_t)t * K) + at);
            int is = __dp4a(q[r].x, x.x, 0);
            is = __dp4a(q[r].y, x.y, is);
            is = __dp4a(q[r].z, x.z, is);
            is = __dp4a(q[r].w, x.w, is);
            acc[t] = fmaf((float)is, wd[r] * __ldg(s.xd + (size_t)t * (K / 32) + (at >> 1)), acc[t]);
        }
    }
}

template <int T>
__device__ __forceinline__ void rows(const MVQB4& a) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int seg = 0;
    while (seg < a.nseg && row >= a.s[seg].n) { row -= a.s[seg].n; ++seg; }
    if (seg >= a.nseg) return;
    const MVSegQB& s = a.s[seg];
    float acc[T] = {};
    const int groups = a.K / 16;
    if (groups > 128 && groups <= 160) {
        dots<T, 5>(s, row, a.K, 0, acc);  // as wide as the model
    } else {
        for (int c = 0; c < groups; c += 64) dots<T, 2>(s, row, a.K, c, acc);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(acc[t]);
        if ((threadIdx.x & 31) == 0) s.y[(size_t)t * s.ldy + row] = v;
    }
}
}  // namespace mvb

// Grid (ceil(rows / 8)), 256 threads: a warp per row. A kernel for each number of tokens, as each needs other registers.
#define INK_MV_Q8(T) \
    INK_EXTERN void __launch_bounds__(256) ink_mv_q8_##T(MVQB4 a) { mvb::rows<T>(a); }
INK_MV_Q8(1)
INK_MV_Q8(2)
INK_MV_Q8(3)
INK_MV_Q8(4)
INK_MV_Q8(5)
INK_MV_Q8(6)
INK_MV_Q8(7)
INK_MV_Q8(8)
#undef INK_MV_Q8
