// Experts of layers in RAM that are in VRAM too, because they were used lately. `held` is the table of a layer: the slot of
// each of its experts, or -1.
#include "copy.cuh"

// Split n picks between the CPU and the GPU. ids has the experts and becomes the slots, with any slot and weight 0 for the
// ones that are not there. The CPU gets the weights as they were, and the experts: e if it has to compute it, ~e if not.
// weights and cpu_weights are null if the outputs are not added up by weights that the CPU gets.
BT_KERNEL void bt_recent_split(const int* __restrict__ held, int slots, int* __restrict__ ids, float* __restrict__ weights, int n,
                               int* __restrict__ cpu_ids, float* __restrict__ cpu_weights) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int e = ids[i], slot = held[e];
        cpu_ids[i] = slot < 0 ? e : ~e;
        ids[i] = slot < 0 ? e % slots : slot;
        if (weights) {
            cpu_weights[i] = weights[i];
            if (slot < 0) weights[i] = 0.0f;
        }
    }
}

// The outputs of the experts that the CPU computed, from memory of the host to their places in y: a block for each pick, of
// d values.
BT_KERNEL void bt_recent_take(const int* __restrict__ cpu_ids, const float* __restrict__ x, float* __restrict__ y, int d) {
    if (cpu_ids[blockIdx.x] < 0) return;
    for (int i = threadIdx.x; i < d; i += blockDim.x) y[blockIdx.x * d + i] = x[blockIdx.x * d + i];
}

// y[0..n) += x[0..n), from memory of the host.
BT_KERNEL void bt_recent_add(const float* __restrict__ x, float* __restrict__ y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] += x[i];
}

struct Changes { int2 at[2 * 48]; };

// Changes of the tables of all layers: (place, slot or -1), of which the first n count.
BT_KERNEL void bt_recent_change(int* held, Changes changes, int n) {
    if ((int)threadIdx.x < n) held[changes.at[threadIdx.x].x] = changes.at[threadIdx.x].y;
}

// Give the slots of a layer to the experts that the n picks of a chunk went to most. The ones that have a slot already come
// first among equals, and keep it. moves: the slot of each expert that is new there, or -1. order: for each expert that has a
// slot or was picked, how many come before it; or -1. All slots must be taken. One block; up to 1024 experts.
BT_KERNEL void bt_recent_choose(int* __restrict__ held, const int* __restrict__ ids, int n, int count, int slots,
                                int* __restrict__ moves, int* __restrict__ order) {
    __shared__ int key[1024], rank[1024], freed[1024];
    const int first = threadIdx.x, step = blockDim.x;
    for (int e = first; e < count; e += step) key[e] = held[e] >= 0;
    __syncthreads();
    for (int i = first; i < n; i += step) atomicAdd(&key[ids[i]], 2);
    __syncthreads();
    for (int e = first; e < count; e += step) {
        int before = 0;
        for (int j = 0; j < count; j++) before += key[j] > key[e] || (key[j] == key[e] && j < e);
        rank[e] = before;
        order[e] = key[e] > 0 ? before : -1;
    }
    __syncthreads();
    // the i-th one that comes takes the slot of the i-th one that goes
    const auto comes = [&](int e) { return rank[e] < slots && !(key[e] & 1); };
    const auto goes = [&](int e) { return rank[e] >= slots && (key[e] & 1); };
    for (int e = first; e < count; e += step) {
        if (!goes(e)) continue;
        int i = 0;
        for (int j = 0; j < e; j++) i += goes(j);
        freed[i] = held[e];
        held[e] = -1;
    }
    __syncthreads();
    for (int e = first; e < count; e += step) {
        int slot = -1;
        if (comes(e)) {
            int i = 0;
            for (int j = 0; j < e; j++) i += comes(j);
            held[e] = slot = freed[i];
        }
        moves[e] = slot;
    }
}

// Copy the experts that are new in slots there, from their places among all of the layer's: grid (any, experts).
BT_KERNEL void bt_recent_refill(const int* __restrict__ moves, const uint8_t* __restrict__ all, uint8_t* __restrict__ slots, long long bytes) {
    const int slot = moves[blockIdx.y];
    if (slot >= 0) copy_part(all + blockIdx.y * bytes, slots + slot * bytes, bytes);
}

// Copy the experts that are in slots, of `bytes` bytes each, to their places among all of the layer's: grid (any, experts).
BT_KERNEL void bt_recent_gather(const int* __restrict__ held, const uint8_t* __restrict__ slots, uint8_t* __restrict__ all, long long bytes) {
    const int slot = held[blockIdx.y];
    if (slot >= 0) copy_part(slots + slot * bytes, all + blockIdx.y * bytes, bytes);
}
