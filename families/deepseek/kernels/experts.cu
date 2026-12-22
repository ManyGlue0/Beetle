// The experts: IQ2_XXS gate and up, Q2_K down, and activations quantized to Q8_K.
#include "blocks.cuh"

// The IQ2_XXS codebook: 2 KB of grid + 128 B of sign masks.
//
// These live in ordinary __device__ memory and get staged into __shared__ at
// block entry, NOT in __constant__ — which is where they started, and which
// cost 5.8x. __constant__ is a broadcast path: one cycle when every lane of a
// warp reads the SAME address, serialized when they don't. Here the index is
// the weight data itself (`aux0`'s bytes), so every lane wants a different
// grid entry on every one of the 32 expansions per superblock, and the warp
// replays the load up to 32 times. Shared memory is banked and services
// divergent indices in parallel.
//
// Measured on sm_86 at the routed-expert shape (d_model 4096, d_ff 2048), the
// gate+up kernel, output bitwise identical in all three:
//
//     __constant__   85.5 us    50.6 GB/s    5.4% of the 3090's 936 GB/s
//     __shared__     14.8 us   291.5 GB/s   31.1%
//     __ldg global   17.6 us   246.4 GB/s   26.3%
//
// Shared wins over __ldg because the table is re-read ~32x per superblock and
// the read-only cache still costs an L1 round trip each time. 2176 B of the
// 48 KB per-block budget is cheap enough that occupancy is unaffected.
static const __device__ uint64_t g_grid[256] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x08080808082b0808ull,
    0x08080808082b082bull, 0x08080808082b2b08ull, 0x08080808082b2b2bull, 0x0808080819080819ull,
    0x0808080819081908ull, 0x0808080819190808ull, 0x0808080819192b08ull, 0x08080808192b0819ull,
    0x08080808192b1908ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b082b2bull,
    0x080808082b2b082bull, 0x0808081908080819ull, 0x0808081908081908ull, 0x0808081908190808ull,
    0x0808081908191919ull, 0x0808081919080808ull, 0x080808192b081908ull, 0x080808192b192b08ull,
    0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b082b082bull, 0x0808082b2b08082bull,
    0x0808190808080819ull, 0x0808190808081908ull, 0x0808190808190808ull, 0x08081908082b0819ull,
    0x08081908082b1908ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819082b08ull,
    0x08081908192b0808ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull,
    0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull, 0x0808191908082b08ull,
    0x08081919082b0808ull, 0x080819191908192bull, 0x08081919192b2b19ull, 0x080819192b080808ull,
    0x080819192b190819ull, 0x0808192b08082b19ull, 0x0808192b08190808ull, 0x0808192b19080808ull,
    0x0808192b2b081908ull, 0x0808192b2b2b1908ull, 0x08082b0808080808ull, 0x08082b0808081919ull,
    0x08082b0808082b08ull, 0x08082b0808191908ull, 0x08082b08082b2b08ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b082b082b08ull,
    0x08082b1908081908ull, 0x08082b1919080808ull, 0x08082b2b0808082bull, 0x08082b2b08191908ull,
    0x0819080808080819ull, 0x0819080808081908ull, 0x0819080808190808ull, 0x08190808082b0819ull,
    0x0819080819080808ull, 0x08190808192b0808ull, 0x081908082b081908ull, 0x081908082b190808ull,
    0x081908082b191919ull, 0x0819081908080808ull, 0x0819081908082b08ull, 0x08190819082b0808ull,
    0x0819081919190808ull, 0x0819081919192b2bull, 0x081908192b080808ull, 0x0819082b082b1908ull,
    0x0819082b19081919ull, 0x0819190808080808ull, 0x0819190808082b08ull, 0x08191908082b0808ull,
    0x08191908082b1919ull, 0x0819190819082b19ull, 0x081919082b080808ull, 0x0819191908192b08ull,
    0x08191919192b082bull, 0x0819192b08080808ull, 0x0819192b0819192bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b0808190808ull, 0x08192b0819080808ull, 0x08192b082b080819ull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b192b2b0808ull, 0x08192b2b19190819ull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808082b2bull, 0x082b080819081908ull,
    0x082b0808192b0819ull, 0x082b08082b080808ull, 0x082b08082b08082bull, 0x082b0819082b2b19ull,
    0x082b081919082b08ull, 0x082b082b08080808ull, 0x082b082b0808082bull, 0x082b190808080819ull,
    0x082b190808081908ull, 0x082b190808190808ull, 0x082b190819080808ull, 0x082b19081919192bull,
    0x082b191908080808ull, 0x082b191919080819ull, 0x082b1919192b1908ull, 0x082b192b2b190808ull,
    0x082b2b0808082b08ull, 0x082b2b08082b0808ull, 0x082b2b082b191908ull, 0x082b2b2b19081908ull,
    0x1908080808080819ull, 0x1908080808081908ull, 0x1908080808190808ull, 0x1908080808192b08ull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x1908080819080808ull, 0x1908080819082b08ull,
    0x190808081919192bull, 0x19080808192b0808ull, 0x190808082b080819ull, 0x190808082b081908ull,
    0x190808082b190808ull, 0x1908081908080808ull, 0x19080819082b0808ull, 0x19080819192b0819ull,
    0x190808192b080808ull, 0x190808192b081919ull, 0x1908082b08080819ull, 0x1908082b08190808ull,
    0x1908082b19082b08ull, 0x1908082b1919192bull, 0x1908082b192b2b08ull, 0x1908190808080808ull,
    0x1908190808082b08ull, 0x19081908082b0808ull, 0x190819082b080808ull, 0x190819082b192b19ull,
    0x190819190819082bull, 0x19081919082b1908ull, 0x1908192b08080808ull, 0x19082b0808080819ull,
    0x19082b0808081908ull, 0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull,
    0x19082b1908080808ull, 0x19082b1919192b08ull, 0x19082b19192b0819ull, 0x19082b192b08082bull,
    0x19082b2b19081919ull, 0x19082b2b2b190808ull, 0x1919080808080808ull, 0x1919080808082b08ull,
    0x1919080808190819ull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x191908082b080808ull,
    0x191908082b082b08ull, 0x1919081908081908ull, 0x191908191908082bull, 0x191908192b2b1908ull,
    0x1919082b2b190819ull, 0x191919082b190808ull, 0x191919082b19082bull, 0x1919191908082b2bull,
    0x1919192b08080819ull, 0x1919192b19191908ull, 0x19192b0808080808ull, 0x19192b0808190819ull,
    0x19192b0808192b19ull, 0x19192b08192b1908ull, 0x19192b1919080808ull, 0x19192b2b08082b08ull,
    0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull, 0x192b0808192b2b08ull,
    0x192b081908080808ull, 0x192b081919191919ull, 0x192b082b08192b08ull, 0x192b082b192b0808ull,
    0x192b190808080808ull, 0x192b190808081919ull, 0x192b191908190808ull, 0x192b19190819082bull,
    0x192b19192b081908ull, 0x192b2b081908082bull, 0x2b08080808080808ull, 0x2b0808080808082bull,
    0x2b08080808082b2bull, 0x2b08080819080819ull, 0x2b0808082b08082bull, 0x2b08081908081908ull,
    0x2b08081908192b08ull, 0x2b08081919080808ull, 0x2b08082b08190819ull, 0x2b08190808080819ull,
    0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b08190808191919ull, 0x2b08190819080808ull,
    0x2b081908192b0808ull, 0x2b08191908080808ull, 0x2b0819191908192bull, 0x2b0819192b191908ull,
    0x2b08192b08082b19ull, 0x2b08192b19080808ull, 0x2b08192b192b0808ull, 0x2b082b080808082bull,
    0x2b082b1908081908ull, 0x2b082b2b08190819ull, 0x2b19080808081908ull, 0x2b19080808190808ull,
    0x2b190808082b1908ull, 0x2b19080819080808ull, 0x2b1908082b2b0819ull, 0x2b1908190819192bull,
    0x2b1908192b080808ull, 0x2b19082b19081919ull, 0x2b19190808080808ull, 0x2b191908082b082bull,
    0x2b19190819081908ull, 0x2b19191919190819ull, 0x2b192b082b080819ull, 0x2b192b19082b0808ull,
    0x2b2b08080808082bull, 0x2b2b080819190808ull, 0x2b2b08082b081919ull, 0x2b2b081908082b19ull,
    0x2b2b082b08080808ull, 0x2b2b190808192b08ull, 0x2b2b2b0819190808ull, 0x2b2b2b1908081908ull,
};
static const __device__ uint8_t g_signs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

// Staged copy of the codebook, shared by every warp in the block.
struct Codebook {
    uint64_t grid[256];
    uint8_t  signs[128];
};

// Cooperatively fills `cb` from global memory. Every thread of the block must
// reach this, and the __syncthreads() inside is why: a warp that started
// reading the table before another finished writing it would see garbage.
__device__ __forceinline__ void load_codebook(Codebook &cb) {
    for (int i = int(threadIdx.x); i < 256; i += int(blockDim.x))
        cb.grid[i] = g_grid[i];
    for (int i = int(threadIdx.x); i < 128; i += int(blockDim.x))
        cb.signs[i] = g_signs[i];
    __syncthreads();
}

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = 8;   // 256 threads per block
constexpr uint32_t kMaxGroupedExperts = 16;

// CUDA kernel arguments are copied by value at launch. Keeping the selected
// device pointers here avoids a separate host-to-device pointer-table copy on
// every one of the 43 decode layers.
struct GateUpGroup {
    const BlockIQ2XXS *gate[kMaxGroupedExperts];
    const BlockIQ2XXS *up[kMaxGroupedExperts];
    float weight[kMaxGroupedExperts];
};

struct DownGroup {
    const BlockQ2K *down[kMaxGroupedExperts];
};

// PERFORMANCE NOTE (measured, sm_86, RTX 3090):
// One lane per superblock makes the int32 accumulation exact and cuts float
// work 8x, but it also makes the 16 lanes of a group read addresses 66 bytes
// apart, so each 32-byte sector delivers only 8 useful bytes. The previous
// layout (one lane per 32-weight sub-block) coalesced well but did 8x the float
// work. Do NOT redo that restructure: it moved throughput 2.5%.
//
// What DID move it was the codebook's memory space (see Codebook above):
// gate+up went 85.5 -> 14.8 us, 50.6 -> 291.5 GB/s, once the divergent grid
// lookup stopped serializing on __constant__. The old note here claimed both
// layouts landed at ~72 GB/s and that compute was 5-20x away from mattering;
// the first number was measuring the constant-memory stall, not the layout,
// and the second followed from it.
//
// The 66-byte stride is now the live bottleneck: at 291 GB/s the kernel is at
// 31% of peak and each sector still delivers 8 useful bytes of 32. Fixing it
// means staging each row through shared memory with a coalesced load, then
// reading it back per superblock (~17 KB/block, which fits) — the next thing
// to try if the MoE kernels need to go faster again.
//
// k_down_accum reads Q2_K and never touches the codebook, which is why it was
// always the faster of the two per byte (~380 GB/s) and why it is untouched.
//
// A row is split across LANES lanes, so a warp covers 32/LANES rows at once.
// LANES is chosen to equal the number of 256-weight superblocks in a row, which
// gives each lane exactly one superblock and lets it accumulate that whole
// superblock in exact int32 before touching a float. Offsets stay inside the
// lane group, so no mask juggling is needed.
template <int LANES>
__device__ __forceinline__ float group_sum(float v) {
    #pragma unroll
    for (int off = LANES / 2; off > 0; off >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// Expands one IQ2_XXS grid+sign pair into 8 int8 lanes packed as two int32.
//
// c_signs maps a 7-bit index to an 8-bit negate mask; replicating that byte
// across an int32 and testing one bit per byte gives a per-lane 0x00/0xFF mask.
// Then (g ^ mask) - mask is a branchless conditional two's-complement negate:
// mask 0xFF yields -g, mask 0x00 leaves g alone.
__device__ __forceinline__ void iq2_expand(const Codebook &cb, uint8_t gidx,
                                           uint32_t sidx,
                                           int32_t *w0, int32_t *w1) {
    const uint32_t s   = uint32_t(cb.signs[sidx]) * 0x01010101u;
    const int32_t  sm0 = __vcmpne4(s & 0x08040201u, 0);
    const int32_t  sm1 = __vcmpne4(s & 0x80402010u, 0);
    const uint64_t g   = cb.grid[gidx];
    *w0 = __vsub4(int32_t(uint32_t(g)) ^ sm0, sm0);
    *w1 = __vsub4(int32_t(uint32_t(g >> 32)) ^ sm1, sm1);
}

// Partial dot of an IQ2_XXS row against a Q8_K activation, one superblock per
// lane.
//
// The per-sub-block scale `ls` is an odd integer, so it can be folded into an
// int32 running sum: only the per-superblock fp16 scale needs float. That makes
// this one float multiply-add and one half->float conversion per 256 weights
// instead of per 32, and the int32 accumulation is exact.
template <int LANES>
__device__ float dot_iq2_row(const Codebook &cb, const BlockIQ2XXS *w,
                             const BlockQ8K *y, int n_super, int sublane) {
    float acc = 0.0f;

    for (int sb = sublane; sb < n_super; sb += LANES) {
        const BlockIQ2XXS &b = w[sb];
        const int8_t *q8 = y[sb].qs;
        int32_t bsum = 0;

        #pragma unroll
        for (int ib = 0; ib < 8; ib++) {
            // The block is 66 bytes, so qs is only 16-bit aligned: never read
            // it as int32.
            const uint16_t *q = b.qs + ib * 4;
            const uint32_t aux0 = uint32_t(q[0]) | (uint32_t(q[1]) << 16);
            const uint32_t aux1 = uint32_t(q[2]) | (uint32_t(q[3]) << 16);
            const int32_t  ls   = int32_t(2u * (aux1 >> 28) + 1u);

            int32_t sumi = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int32_t w0, w1;
                iq2_expand(cb, uint8_t((aux0 >> (8 * k)) & 0xFFu),
                           (aux1 >> (7 * k)) & 127u, &w0, &w1);
                const int8_t *p = q8 + ib * 32 + k * 8;
                sumi = __dp4a(w0, *(const int32_t *)(p + 0), sumi);
                sumi = __dp4a(w1, *(const int32_t *)(p + 4), sumi);
            }
            bsum += sumi * ls;
        }
        acc += 0.125f * __half2float(__ushort_as_half(b.d)) * y[sb].d * float(bsum);
    }
    return acc;
}

// Partial dot of a Q2_K row against a Q8_K activation, one superblock per lane.
//
// Same trick: the 4-bit scale and 4-bit min are small integers, so both the
// weighted sum and the min correction accumulate exactly in int32 across all
// 16 sub-blocks. Worst case is 16 * 15 * (16 * 3 * 127) ~ 1.5e6, far inside
// int32. The min term rides on the activation's per-16 sums, so the weights
// are read only once.
template <int LANES>
__device__ float dot_q2k_row(const BlockQ2K *w, const BlockQ8K *y,
                             int n_super, int sublane) {
    float acc = 0.0f;

    for (int sb = sublane; sb < n_super; sb += LANES) {
        const BlockQ2K &b = w[sb];
        const int8_t *q8 = y[sb].qs;
        int32_t isum = 0, imin = 0;

        #pragma unroll
        for (int is = 0; is < 16; is++) {
            // is -> (which 128-weight half, which 2-bit shift, which 16B half)
            const int local = is & 7;
            const uint8_t *q = b.qs + (is >> 3) * 32 + (local & 1) * 16;
            const int shift  = (local >> 1) * 2;

            int32_t sumi = 0;
            #pragma unroll
            for (int l = 0; l < 16; l += 4) {
                const int32_t v = (*(const int32_t *)(q + l) >> shift) & 0x03030303;
                sumi = __dp4a(v, *(const int32_t *)(q8 + is * 16 + l), sumi);
            }
            const uint8_t sc = b.scales[is];
            isum += int32_t(sc & 0xF) * sumi;
            imin += int32_t(sc >> 4) * int32_t(y[sb].bsums[is]);
        }
        acc += y[sb].d * (__half2float(__ushort_as_half(b.d)) * float(isum) -
                          __half2float(__ushort_as_half(b.dmin)) * float(imin));
    }
    return acc;
}

template <int LANES>
__device__ __forceinline__ void gate_up_swiglu(const BlockIQ2XXS *__restrict__ gate,
                                 const BlockIQ2XXS *__restrict__ up,
                                 const BlockQ8K *__restrict__ x,
                                 float *__restrict__ mid,
                                 uint32_t d_model, uint32_t d_ff,
                                 float clamp, float route_weight) {
    // Before the bounds check on purpose: load_codebook ends in a
    // __syncthreads(), so every thread of the block has to reach it. Returning
    // early here would hang the block whenever d_ff is not a multiple of the
    // block's row count.
    __shared__ Codebook cb;
    load_codebook(cb);

    constexpr int kRowsPerWarp = kWarp / LANES;
    const int warp    = threadIdx.x / kWarp;
    const int lane    = threadIdx.x % kWarp;
    const int group   = lane / LANES;      // which row inside this warp
    const int sublane = lane % LANES;      // which superblock of that row

    const uint32_t row = blockIdx.x * (kWarpsPerBlock * kRowsPerWarp) +
                         warp * kRowsPerWarp + group;
    if (row >= d_ff) return;

    const int n_super = int(d_model / QK_K);
    const BlockIQ2XXS *grow = gate + size_t(row) * n_super;
    const BlockIQ2XXS *urow = up   + size_t(row) * n_super;

    float g = group_sum<LANES>(dot_iq2_row<LANES>(cb, grow, x, n_super, sublane));
    float u = group_sum<LANES>(dot_iq2_row<LANES>(cb, urow, x, n_super, sublane));

    if (sublane == 0) {
        // Asymmetric on purpose: silu saturates to 0 for large negative g, so
        // only the upper tail can blow up, while u multiplies through directly.
        if (clamp > 1.0e-6f) {
            g = fminf(g, clamp);
            u = fminf(fmaxf(u, -clamp), clamp);
        }
        // expf, not __expf: this runs once per output row, outside the ~8192
        // dp4a ops that dominate, so the fast intrinsic saves nothing and its
        // ~1e-5 relative error would be the largest term in the whole kernel.
        const float silu = g / (1.0f + expf(-g));
        mid[row] = silu * u * route_weight;
    }
}

template <int LANES>
__device__ __forceinline__ void down_accum(const BlockQ2K *__restrict__ down,
                             const BlockQ8K *__restrict__ mid,
                             float *__restrict__ out,
                             uint32_t d_model, uint32_t d_ff) {
    constexpr int kRowsPerWarp = kWarp / LANES;
    const int warp    = threadIdx.x / kWarp;
    const int lane    = threadIdx.x % kWarp;
    const int group   = lane / LANES;
    const int sublane = lane % LANES;

    const uint32_t row = blockIdx.x * (kWarpsPerBlock * kRowsPerWarp) +
                         warp * kRowsPerWarp + group;
    if (row >= d_model) return;

    const int n_super = int(d_ff / QK_K);
    const float v = group_sum<LANES>(
        dot_q2k_row<LANES>(down + size_t(row) * n_super, mid, n_super, sublane));

    // Accumulate so several experts sum into one buffer.
    if (sublane == 0) out[row] += v;
}

// The same row arithmetic as k_gate_up_swiglu, with expert index on grid.y.
// Six independent expert launches become one without changing any dot or
// activation operation inside an expert.
template <int LANES>
__device__ __forceinline__ void gate_up_swiglu_grouped(GateUpGroup experts,
                                         const BlockQ8K *__restrict__ x,
                                         float *__restrict__ mid,
                                         uint32_t d_model, uint32_t d_ff,
                                         float clamp) {
    __shared__ Codebook cb;
    load_codebook(cb);

    constexpr int kRowsPerWarp = kWarp / LANES;
    const int warp    = threadIdx.x / kWarp;
    const int lane    = threadIdx.x % kWarp;
    const int group   = lane / LANES;
    const int sublane = lane % LANES;
    const uint32_t row = blockIdx.x * (kWarpsPerBlock * kRowsPerWarp) +
                         warp * kRowsPerWarp + group;
    if (row >= d_ff) return;

    const uint32_t e = blockIdx.y;
    const int n_super = int(d_model / QK_K);
    const BlockIQ2XXS *grow = experts.gate[e] + size_t(row) * n_super;
    const BlockIQ2XXS *urow = experts.up[e] + size_t(row) * n_super;
    float g = group_sum<LANES>(dot_iq2_row<LANES>(cb, grow, x, n_super,
                                                   sublane));
    float u = group_sum<LANES>(dot_iq2_row<LANES>(cb, urow, x, n_super,
                                                   sublane));
    if (sublane == 0) {
        if (clamp > 1.0e-6f) {
            g = fminf(g, clamp);
            u = fminf(fmaxf(u, -clamp), clamp);
        }
        const float silu = g / (1.0f + expf(-g));
        mid[size_t(e) * d_ff + row] = silu * u * experts.weight[e];
    }
}

// One launch for all selected down projections. The expert loop is deliberately
// ordered and the lane-zero additions mirror six sequential out[row] += v
// launches, preserving the model's selection-order accumulation invariant.
template <int LANES>
__device__ __forceinline__ void down_sum_grouped(DownGroup experts,
                                   const BlockQ8K *__restrict__ mid,
                                   float *__restrict__ out,
                                   uint32_t d_model, uint32_t d_ff,
                                   uint32_t n_expert) {
    constexpr int kRowsPerWarp = kWarp / LANES;
    const int warp    = threadIdx.x / kWarp;
    const int lane    = threadIdx.x % kWarp;
    const int group   = lane / LANES;
    const int sublane = lane % LANES;
    const uint32_t row = blockIdx.x * (kWarpsPerBlock * kRowsPerWarp) +
                         warp * kRowsPerWarp + group;
    if (row >= d_model) return;

    const int n_super = int(d_ff / QK_K);
    float acc = 0.0f;
    #pragma unroll 1
    for (uint32_t e = 0; e < n_expert; e++) {
        const float v = group_sum<LANES>(dot_q2k_row<LANES>(
            experts.down[e] + size_t(row) * n_super,
            mid + size_t(e) * n_super, n_super, sublane));
        if (sublane == 0) acc += v;
    }
    if (sublane == 0) out[row] = acc;
}

// One block per 256-element group. Mirrors quantize_q8_k() on the host.
extern "C" __global__ void ds_quantize_q8k(const float *__restrict__ x,
                               BlockQ8K *__restrict__ out,
                               uint32_t blocks_per_row) {
    __shared__ float s_amax[kWarp];
    const int blk  = blockIdx.x;
    const int t    = threadIdx.x;          // 0..255, one per element
    const int lane = t % kWarp, warp = t / kWarp;

    x += size_t(blockIdx.y) * blocks_per_row * QK_K;
    out += size_t(blockIdx.y) * blocks_per_row;

    const float v = x[blk * QK_K + t];

    float a = fabsf(v);
    #pragma unroll
    for (int off = kWarp / 2; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_down_sync(0xFFFFFFFFu, a, off));
    if (lane == 0) s_amax[warp] = a;
    __syncthreads();

    if (t == 0) {
        float m = 0.0f;
        for (int i = 0; i < QK_K / kWarp; i++) m = fmaxf(m, s_amax[i]);
        s_amax[kWarp - 1] = m;
    }
    __syncthreads();

    const float amax = s_amax[kWarp - 1];
    const float iscale = amax > 0.0f ? 127.0f / amax : 0.0f;

    int q = __float2int_rn(iscale * v);
    q = min(127, max(-127, q));
    out[blk].qs[t] = int8_t(q);
    if (t == 0) out[blk].d = amax > 0.0f ? amax / 127.0f : 0.0f;
    __syncthreads();

    // Per-16 sums, used by the Q2_K dot to apply sub-block minima.
    if (t < QK_K / 16) {
        int32_t s = 0;
        for (int j = 0; j < 16; j++) s += out[blk].qs[t * 16 + j];
        out[blk].bsums[t] = int16_t(s);
    }
}

// Shared-expert SwiGLU immediately followed by the same Q8_K block reduction
// as k_quantize_q8k. Avoids materializing and rereading the 2048-float mid.
extern "C" __global__ void ds_swiglu_quantize_q8k(const float *__restrict__ gate,
                                      const float *__restrict__ up,
                                      BlockQ8K *__restrict__ out,
                                      float clamp) {
    __shared__ float s_amax[kWarp];
    const int blk = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t % kWarp, warp = t / kWarp;
    const uint32_t i = uint32_t(blk) * QK_K + uint32_t(t);
    float g = gate[i], u = up[i];
    if (clamp > 1.0e-6f) {
        if (g > clamp) g = clamp;
        if (u > clamp) u = clamp;
        if (u < -clamp) u = -clamp;
    }
    const float v = (g / (1.0f + expf(-g))) * u;

    float a = fabsf(v);
    #pragma unroll
    for (int off = kWarp / 2; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_down_sync(0xFFFFFFFFu, a, off));
    if (lane == 0) s_amax[warp] = a;
    __syncthreads();
    if (t == 0) {
        float m = 0.0f;
        for (int j = 0; j < QK_K / kWarp; j++) m = fmaxf(m, s_amax[j]);
        s_amax[kWarp - 1] = m;
    }
    __syncthreads();

    const float amax = s_amax[kWarp - 1];
    const float iscale = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = __float2int_rn(iscale * v);
    q = min(127, max(-127, q));
    out[blk].qs[t] = int8_t(q);
    if (t == 0) out[blk].d = amax > 0.0f ? amax / 127.0f : 0.0f;
    __syncthreads();
    if (t < QK_K / 16) {
        int32_t sum = 0;
        for (int j = 0; j < 16; j++) sum += out[blk].qs[t * 16 + j];
        out[blk].bsums[t] = int16_t(sum);
    }
}


extern "C" __global__ void ds_gate_up_swiglu_8(const BlockIQ2XXS *__restrict__ gate, const BlockIQ2XXS *__restrict__ up, const BlockQ8K *__restrict__ x, float *__restrict__ mid, uint32_t d_model, uint32_t d_ff, float clamp, float route_weight) {
    gate_up_swiglu<8>(gate, up, x, mid, d_model, d_ff, clamp, route_weight);
}

extern "C" __global__ void ds_gate_up_swiglu_16(const BlockIQ2XXS *__restrict__ gate, const BlockIQ2XXS *__restrict__ up, const BlockQ8K *__restrict__ x, float *__restrict__ mid, uint32_t d_model, uint32_t d_ff, float clamp, float route_weight) {
    gate_up_swiglu<16>(gate, up, x, mid, d_model, d_ff, clamp, route_weight);
}

extern "C" __global__ void ds_gate_up_swiglu_32(const BlockIQ2XXS *__restrict__ gate, const BlockIQ2XXS *__restrict__ up, const BlockQ8K *__restrict__ x, float *__restrict__ mid, uint32_t d_model, uint32_t d_ff, float clamp, float route_weight) {
    gate_up_swiglu<32>(gate, up, x, mid, d_model, d_ff, clamp, route_weight);
}

extern "C" __global__ void ds_down_accum_8(const BlockQ2K *__restrict__ down, const BlockQ8K *__restrict__ mid, float *__restrict__ out, uint32_t d_model, uint32_t d_ff) {
    down_accum<8>(down, mid, out, d_model, d_ff);
}

extern "C" __global__ void ds_down_accum_16(const BlockQ2K *__restrict__ down, const BlockQ8K *__restrict__ mid, float *__restrict__ out, uint32_t d_model, uint32_t d_ff) {
    down_accum<16>(down, mid, out, d_model, d_ff);
}

extern "C" __global__ void ds_down_accum_32(const BlockQ2K *__restrict__ down, const BlockQ8K *__restrict__ mid, float *__restrict__ out, uint32_t d_model, uint32_t d_ff) {
    down_accum<32>(down, mid, out, d_model, d_ff);
}

extern "C" __global__ void ds_gate_up_swiglu_grouped_8(GateUpGroup experts, const BlockQ8K *__restrict__ x, float *__restrict__ mid, uint32_t d_model, uint32_t d_ff, float clamp) {
    gate_up_swiglu_grouped<8>(experts, x, mid, d_model, d_ff, clamp);
}

extern "C" __global__ void ds_gate_up_swiglu_grouped_16(GateUpGroup experts, const BlockQ8K *__restrict__ x, float *__restrict__ mid, uint32_t d_model, uint32_t d_ff, float clamp) {
    gate_up_swiglu_grouped<16>(experts, x, mid, d_model, d_ff, clamp);
}

extern "C" __global__ void ds_gate_up_swiglu_grouped_32(GateUpGroup experts, const BlockQ8K *__restrict__ x, float *__restrict__ mid, uint32_t d_model, uint32_t d_ff, float clamp) {
    gate_up_swiglu_grouped<32>(experts, x, mid, d_model, d_ff, clamp);
}

extern "C" __global__ void ds_down_sum_grouped_8(DownGroup experts, const BlockQ8K *__restrict__ mid, float *__restrict__ out, uint32_t d_model, uint32_t d_ff, uint32_t n_expert) {
    down_sum_grouped<8>(experts, mid, out, d_model, d_ff, n_expert);
}

extern "C" __global__ void ds_down_sum_grouped_16(DownGroup experts, const BlockQ8K *__restrict__ mid, float *__restrict__ out, uint32_t d_model, uint32_t d_ff, uint32_t n_expert) {
    down_sum_grouped<16>(experts, mid, out, d_model, d_ff, n_expert);
}

extern "C" __global__ void ds_down_sum_grouped_32(DownGroup experts, const BlockQ8K *__restrict__ mid, float *__restrict__ out, uint32_t d_model, uint32_t d_ff, uint32_t n_expert) {
    down_sum_grouped<32>(experts, mid, out, d_model, d_ff, n_expert);
}
