// Experts of layers in RAM that are in VRAM too, because they were used lately. `held` is the table of a layer: the slot of
// each of its experts, or -1.
#include "copy.cuh"

// Split n picks between the CPU and the GPU. ids has the experts and becomes the slots, with any slot and weight 0 for the
// ones that are not there. The CPU gets the weights as they were, and the experts: e if it has to compute it, ~e if not.
BT_KERNEL void bt_recent_split(const int* __restrict__ held, int slots, int* __restrict__ ids, float* __restrict__ weights, int n,
                               int* __restrict__ cpu_ids, float* __restrict__ cpu_weights) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int e = ids[i], slot = held[e];
        cpu_ids[i] = slot < 0 ? e : ~e;
        cpu_weights[i] = weights[i];
        ids[i] = slot < 0 ? e % slots : slot;
        if (slot < 0) weights[i] = 0.0f;
    }
}

// y[0..n) += x[0..n), from memory of the host.
BT_KERNEL void bt_recent_add(const float* __restrict__ x, float* __restrict__ y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] += x[i];
}

struct Changes { int2 at[16]; };

// Changes of the tables of all layers: (place, slot or -1), of which the first n count.
BT_KERNEL void bt_recent_change(int* held, Changes changes, int n) {
    if ((int)threadIdx.x < n) held[changes.at[threadIdx.x].x] = changes.at[threadIdx.x].y;
}

// Copy the experts that are in slots, of `bytes` bytes each, to their places among all of the layer's: grid (any, experts).
BT_KERNEL void bt_recent_gather(const int* __restrict__ held, const uint8_t* __restrict__ slots, uint8_t* __restrict__ all, long long bytes) {
    const int slot = held[blockIdx.y];
    if (slot >= 0) copy_part(slots + slot * bytes, all + blockIdx.y * bytes, bytes);
}
