// Batched products of quantized weights, by weight format (several files, which compile side by side).
#include "matmul.cuh"

BT_MM_Q(12)
BT_MM_Q(13)
BT_MM_Q(14)
BT_MM_Q(108)
BT_MM_Q(8)
BT_MM_Q(2)
BT_MM_Q(3)
BT_MM_Q(6)

// The tiles that bt_mm_q cut into slices: y of tile whole + i = sum of parts[i slices .. (i + 1) slices][BN][BM].
BT_KERNEL void bt_sum_tiles(const float* __restrict__ parts, int slices, int whole, int n_tiles, int BM, int BN, mmq::Parts to, int T) {
    const int size = BM * BN, i = blockIdx.x * blockDim.x + threadIdx.x, o = i % size, across = (T + BN - 1) / BN;
    int tile = whole + i / size;
    if (tile >= n_tiles) return;
    const int m = to.find(tile), N = to.of(m, &mmq::Part::n), ldy = to.of(m, &mmq::Part::ldy);
    const int row = tile / across * BM + o % BM, token = tile % across * BN + o / BM;
    if (row >= N || token >= T) return;
    float s = 0.0f;
    for (int z = 0; z < slices; ++z) s += parts[((size_t)(i / size) * slices + z) * size + o];
    to.of(m, &mmq::Part::y)[(size_t)token * ldy + row] = s;
}
