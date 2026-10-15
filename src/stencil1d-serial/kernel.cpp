#include "kernel.h"
#define RADIUS 7
#define BLOCK_SIZE 256
void stencil_1d(const int*a,int*b,int length){
    for (int base = 0; base < length; base += BLOCK_SIZE) {
      int temp[BLOCK_SIZE + 2 * RADIUS];

      for (int j = 0; j < BLOCK_SIZE; ++j) {
        int gindex = base + j;
        temp[j + RADIUS] = a[gindex];
        if (j < RADIUS) {
          temp[j] = (gindex < RADIUS) ? 0 : a[gindex - RADIUS];
          temp[j + RADIUS + BLOCK_SIZE] = a[gindex + BLOCK_SIZE];
        }
      }

      for (int j = 0; j < BLOCK_SIZE; ++j) {
        int result = 0;
        for (int offset = -RADIUS; offset <= RADIUS; ++offset) {
          result += temp[j + RADIUS + offset];
        }
        b[base + j] = result;
      }
    }
}
