#pragma once
#include "common.cuh"

// The expert lists of a batch: ids [n] (n = tokens x n_used, entry i = token i / n_used's slot i % n_used) grouped
// by expert into ent (entry indices, expert-major), and the tiles of at most BN entries of one expert: tiles[k] =
// (expert, begin, end, w), *n_tiles of them; with n <= 256, w has the first four entries, a byte each. For a whole block of THREADS threads, a multiple of 32; n_expert <= THREADS.
template <int THREADS>
__device__ __forceinline__ void moe_group(const int* __restrict__ ids, int n, int n_expert, int BN, int* __restrict__ ent, int4* __restrict__ tiles,
                                          int* __restrict__ n_tiles) {
    __shared__ int cnt[THREADS], off[THREADS], wc[32], wt[32], few[256];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += THREADS) atomicAdd(&cnt[ids[i]], 1);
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
        int a = lane < THREADS / 32 ? wc[lane] : 0, b = lane < THREADS / 32 ? wt[lane] : 0;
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
    if (tid == THREADS - 1) *n_tiles = to + nt;
    __syncthreads();
    for (int i = tid; i < n; i += THREADS) {
        const int at = atomicAdd(&off[ids[i]], 1);
        ent[at] = i;
        if (n <= 256) few[at] = i;
    }
    __syncthreads();
    if (n > 256) return;
    for (int b = 0; b < nt; ++b) {
        const int first = eo + b * BN;
        tiles[to + b].w = few[first] | few[min(first + 1, n - 1)] << 8 | few[min(first + 2, n - 1)] << 16 | few[min(first + 3, n - 1)] << 24;
    }
}
