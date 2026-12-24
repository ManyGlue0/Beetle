#pragma once
#include "common.cuh"

// dst[0..n) = src[0..n) (not overlapping; dst may be host-mapped memory) over the x of the grid, 16 bytes per thread and
// step when both are aligned: a copy as a kernel, which runs right behind the previous kernel (on Windows a copy-engine
// copy between kernels starts tens of microseconds late).
static __device__ void copy_part(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, long long n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x, len = (size_t)n;
    size_t done = 0;
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0) {
        const size_t n16 = len / 16;
        for (size_t k = i; k < n16; k += stride) reinterpret_cast<int4*>(dst)[k] = reinterpret_cast<const int4*>(src)[k];
        done = n16 * 16;
    } else if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3) == 0) {
        const size_t n4 = len / 4;
        for (size_t k = i; k < n4; k += stride) reinterpret_cast<int*>(dst)[k] = reinterpret_cast<const int*>(src)[k];
        done = n4 * 4;
    }
    for (size_t k = done + i; k < len; k += stride) dst[k] = src[k];
}
