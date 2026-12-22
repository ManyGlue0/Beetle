#pragma once
#include "common.cuh"

// The rope position of cell `cell` for rotated pair p. The frequency table holds, after the n_rot / 2 frequencies,
// each pair's M-RoPE section (0 t, 1 h, 2 w; int bits) and then the image positions: {delta, img_end, neighbours, -} and
// per cell below img_end its (t, h, w). Cells from img_end on (text after the last image, or every cell without
// images: img_end 0) sit at cell - delta in every section.
__device__ __forceinline__ int mrope_pos(const float* __restrict__ freq, int n_rot, int cell, int p) {
    const int* mr = reinterpret_cast<const int*>(freq + n_rot);
    return cell >= mr[1] ? cell - mr[0] : mr[4 + 3 * cell + __float_as_int(freq[n_rot / 2 + p])];
}

// RoPE over the first n_rot dims, in pairs (i, i + n_rot/2), or (2 i, 2 i + 1) with `neighbours` in the table, of t[0..n_rot) held in shared memory; returns
// element i. The angle as ggml computes it, pos * theta_scale^p in float (freq[p] = theta_scale^p, a host-made
// table: fast-math powf is too coarse); reduced to [-pi, pi] in double before the fast-math sine and cosine,
// which are only accurate on small arguments (long positions reach 1e6 radians).
__device__ __forceinline__ float rope_at(const float* t, int i, int cell, int n_rot, const float* __restrict__ freq) {
    if (i >= n_rot) return t[i];
    const int half = n_rot / 2;
    const bool near = reinterpret_cast<const int*>(freq + n_rot)[2];
    const int p = near ? i >> 1 : i % half;
    const bool second = near ? i & 1 : i >= half;
    const float other = t[near ? i ^ 1 : second ? i - half : i + half];
    const float theta = (float)mrope_pos(freq, n_rot, cell, p) * freq[p];
    const double td = (double)theta;
    const float r = (float)(td - 6.283185307179586 * rint(td * 0.15915494309189535));
    float sn, cs;
    __sincosf(r, &sn, &cs);
    return second ? other * sn + t[i] * cs : t[i] * cs - other * sn;
}
