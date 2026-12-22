// Several files, which compile side by side.
#include "matmul.cuh"

MATMUL(0, QF32)
MATMUL(1, QF16)
MATMUL(30, QBF16)
