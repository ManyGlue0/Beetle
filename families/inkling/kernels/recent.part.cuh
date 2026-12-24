// Layers in RAM of which some experts are in VRAM (beetle_cuda::recent): the CPU computes the others, and what it finds is
// added after the kernels for a layer in VRAM have run.

// Split the 8 picks of each token (a block each) between the CPU and the GPU. held: the slot of each expert, or -1. The CPU
// gets the weights and the experts, as ~e if it has nothing to do. sel becomes slots: a pick for the CPU gets one that no
// other pick of its token has, and weight 0.
INK_EXTERN void ink_moe_split(const int* __restrict__ held, int slots, int* __restrict__ sel, float* __restrict__ wts,
                              int* __restrict__ cpu_sel, float* __restrict__ cpu_wts) {
    __shared__ int s[8];
    const int k = threadIdx.x, a = blockIdx.x * 8 + k;
    if (k >= 8) return;
    const int e = sel[a];
    s[k] = held[e];
    cpu_wts[a] = wts[a];
    cpu_sel[a] = s[k] < 0 ? e : ~e;
    __syncthreads();
    int mine = s[k];
    if (mine < 0) {
        // of the slots that no pick has, as many come before mine as there are picks for the CPU before this one
        int before = 0;
        for (int j = 0; j < k; ++j) before += s[j] < 0;
        for (mine = 0; mine < slots; ++mine) {
            bool taken = false;
            for (int j = 0; j < 8; ++j) taken |= s[j] == mine;
            if (!taken && before-- == 0) break;
        }
        wts[a] = 0.0f;
    }
    sel[a] = mine;
}

// Add the CPU's sums y [T][D], in memory of the host, to the input of a layer's last convolution, after that has run over
// the rest: to its output in x, to dbg if that has it too, and to the inputs it keeps, in yin or in its state. Grid
// (D / 256, T). Arguments as of ink_moe8b.
INK_EXTERN void ink_moe_late(const float* __restrict__ y, int T, const float* __restrict__ cw, float* __restrict__ state,
                             float* __restrict__ x, float* __restrict__ yin, float* __restrict__ dbg, const int* __restrict__ rt,
                             int cs, int D) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= D) return;
    const float now = y[(size_t)t * D + c];
    float o = now + now * cw[(size_t)c * 4 + 3];
    for (int k = 1; k <= 3 && k <= t && !rt; ++k) o += y[(size_t)(t - k) * D + c] * cw[(size_t)c * 4 + 3 - k];
    o *= rsqrtf(5.0f);
    x[(size_t)t * D + c] += o;
    if (dbg) dbg[(size_t)t * D + c] += o;
    if (yin) yin[(size_t)t * D + c] += now;
    else if (rt) state[(size_t)rt[2 * t] * cs + 2 * D + c] += now;
    else if (t >= T - 3) state[(size_t)(t - (T - 3)) * D + c] += now;
}
