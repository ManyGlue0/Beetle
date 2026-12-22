// The blocks of the formats in a model, and of activations.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

constexpr int QK_K = 256;

#pragma pack(push, 1)

// 2.0625 bpw codebook quant. See iq2_tables.h for the encoding.
struct BlockIQ2XXS {
    uint16_t d;        // fp16 block scale
    uint16_t qs[QK_K / 8];  // 32 uint16 = 8 sub-blocks x 4
};
static_assert(sizeof(BlockIQ2XXS) == 66, "IQ2_XXS block must be 66 bytes");

// 2.625 bpw k-quant: 16 sub-blocks of 16, each with a 4-bit scale and 4-bit min.
struct BlockQ2K {
    uint8_t  scales[QK_K / 16];  // low nibble = scale, high nibble = min
    uint8_t  qs[QK_K / 4];       // 2 bits per weight
    uint16_t d;                  // fp16 scale for the scales
    uint16_t dmin;               // fp16 scale for the mins
};
static_assert(sizeof(BlockQ2K) == 84, "Q2_K block must be 84 bytes");

// 8.5 bpw: one fp16 scale per 32 int8 weights.
struct BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block must be 34 bytes");

// Activation format. Carries per-16 partial sums so k-quant dot products can
// apply their per-sub-block minima without a second pass over the weights.
struct BlockQ8K {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
};
static_assert(sizeof(BlockQ8K) == 292, "Q8_K block must be 292 bytes");

#pragma pack(pop)
