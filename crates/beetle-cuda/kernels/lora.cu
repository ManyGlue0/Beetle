// What LoRA adapters add to products that are there already: y += scale * B u, where u = A x is a product like any
// other. They are not merged into the weights, because what they change is a few percent of one step of a quantized
// value and would be rounded away.
#include "common.cuh"

struct LoraPart {
    const __half* b;  // B's columns as rows of n values
    const float* u;   // rows of `stride` values, of which `count` are used
    float* y;         // rows of ldy values
    int n, ldy, stride, count;
    float scale;
};
struct LoraParts {
    LoraPart p[4];
};

// Grid (ceil(largest n / 256), parts, ceil(T / 16)), 256 threads: a thread per row, which keeps its row of B for a tile
// of up to 16 tokens. R >= count of every part.
template <int R>
__device__ __forceinline__ void lora_add(const LoraParts& parts, int T) {
    constexpr int TILE = 16;
    __shared__ float us[TILE][R];
    const LoraPart& p = parts.p[blockIdx.y];
    const int t0 = blockIdx.z * TILE, nt = min(TILE, T - t0);
    // zeros after the last: the products below run over all R, and 0 * what was there before could be NaN
    for (int i = threadIdx.x; i < nt * R; i += 256) {
        const int t = i / R, j = i % R;
        us[t][j] = j < p.count ? p.u[(size_t)(t0 + t) * p.stride + j] : 0.0f;
    }
    __syncthreads();
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row >= p.n) return;
    float b[R];
#pragma unroll
    for (int j = 0; j < R; ++j) b[j] = j < p.count ? __half2float(p.b[(size_t)j * p.n + row]) : 0.0f;
    for (int t = 0; t < nt; ++t) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < R; ++j) acc = fmaf(b[j], us[t][j], acc);
        p.y[(size_t)(t0 + t) * p.ldy + row] += p.scale * acc;
    }
}
BT_KERNEL void __launch_bounds__(256) bt_lora_16(LoraParts parts, int T) { lora_add<16>(parts, T); }
BT_KERNEL void __launch_bounds__(256) bt_lora_32(LoraParts parts, int T) { lora_add<32>(parts, T); }
BT_KERNEL void __launch_bounds__(256) bt_lora_64(LoraParts parts, int T) { lora_add<64>(parts, T); }
