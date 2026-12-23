// A mixture's routed experts and its shared expert, in different formats, in one launch: the small shared product
// runs beside the routed ones instead of after them.
#include "mvq.cuh"

// bt_mv_q_ex2_<routed>_<shared>: bt_mv_q_ex_<routed> over the routed slots plus the shared expert ws [N][K] as the last
// slot (grid y: slots + 1).
#define BT_MV_Q_EX2(FM, FS) \
    BT_KERNEL void __launch_bounds__(256) \
        bt_mv_q_ex2_##FM##_##FS(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, const int* __restrict__ ids, \
                                const int8_t* __restrict__ xq, const float* __restrict__ xd, int x_stride, \
                                float* __restrict__ y, int y_stride, int N, int K, int tpr) { \
        const int s = blockIdx.y; \
        xq += (size_t)s * x_stride; \
        xd += (size_t)s * x_stride / 32; \
        y += (size_t)s * y_stride; \
        if (s == gridDim.y - 1) mvq_tpr<FS>(ws, xq, xd, y, N, K, 0, 0, tpr); \
        else mvq_tpr<FM>(w, xq, xd, y, N, K, 0, (size_t)ids[s] * N, tpr); \
    }
#define BT_EXPERTS(FM) BT_MV_Q_EX2(FM, 13) BT_MV_Q_EX2(FM, 14) BT_MV_Q_EX2(FM, 108)
BT_EXPERTS(12)
BT_EXPERTS(13)
BT_EXPERTS(14)
BT_EXPERTS(16)
BT_EXPERTS(17)
BT_EXPERTS(18)
BT_EXPERTS(19)
BT_EXPERTS(21)
BT_EXPERTS(22)
BT_EXPERTS(23)
BT_EXPERTS(29)
