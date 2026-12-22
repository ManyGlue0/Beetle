#pragma once
#include "common.cuh"

__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
// As tanh approximates it.
__device__ __forceinline__ float geluf(float x) { return 0.5f * x * (1.0f + tanhf(0.797884560802865f * x * (1.0f + 0.044715f * x * x))); }
