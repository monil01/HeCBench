/* Original exact integer kernel; separate TU preserves physical repeat calls. */
#include "hamming.h"
static uint64_t calls;
void hamming(const unsigned char *data, int *distance) {
    for (int gx=0; gx<INSTANCES; ++gx)
        for (int gy=0; gy<INSTANCES; ++gy) {
            int sum=0;
            for (int k=0; k<ATTRIBUTES; ++k)
                sum += data[gx*ATTRIBUTES+k] != data[gy*ATTRIBUTES+k];
            distance[gx*INSTANCES+gy]=sum;
        }
    ++calls;
}
uint64_t hamming_calls(void) { return calls; }
