// Woven matrices of several formats that read the same activations, with one launch.
#include "woven.cuh"

// As bt_wv_F, with the format of each matrix in its part.
BT_KERNEL void __launch_bounds__(256)
    bt_wv_mixed(mmq::Parts parts, int K, const int8_t* __restrict__ xq, const float* __restrict__ xd, int T, int S) {
    __shared__ uint32_t table[2048];
    __shared__ float sums[8][128];
    int block = blockIdx.x;
    switch (parts.of(parts.find(block), &mmq::Part::fmt)) {
#define BT_CASE(FM) \
    case FM: return woven::few<FM>(parts, K, xq, xd, T, S, table, sums);
        BT_CASE(8)
        BT_CASE(10)
        BT_CASE(12)
        BT_CASE(13)
        BT_CASE(14)
        BT_CASE(16)
        BT_CASE(17)
        BT_CASE(18)
        BT_CASE(21)
        BT_CASE(22)
        BT_CASE(23)
#undef BT_CASE
    }
}
