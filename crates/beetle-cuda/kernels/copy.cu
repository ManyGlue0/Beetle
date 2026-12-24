#include "copy.cuh"

BT_KERNEL void bt_copy(const uint8_t* src, uint8_t* dst, long long n) { copy_part(src, dst, n); }

struct CopyPart { const uint8_t* src; uint8_t* dst; long long n; };
struct CopyParts { CopyPart at[4]; };

// Several copies at once: one for each y of the grid.
BT_KERNEL void bt_copies(CopyParts parts) {
    const CopyPart p = parts.at[blockIdx.y];
    copy_part(p.src, p.dst, p.n);
}

// Ask the CPU for the work it does between or beside launches, and with `wait` do not end before it is done; without a
// question only wait. Both flags are in memory of the host, which other launches have written before this one: the fence
// makes the CPU see that before the question.
BT_KERNEL void bt_call_host(volatile unsigned* question, volatile unsigned* answer, int wait) {
    if (question) {
        *answer = 0;
        __threadfence_system();
        *question = 1;
    }
    if (wait) {
        while (*answer == 0) {
        }
        __threadfence_system();
    }
}
