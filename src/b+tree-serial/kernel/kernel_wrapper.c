#include <stdio.h>
#include <string.h>
#include "../common.h"                // (in directory provided here)
#include "./kernel_wrapper.h"      // (in directory provided here)


void 
kernel_wrapper(  record *records,
    long records_mem, // not length in byte
    knode *knodes,
    long knodes_elem,
    long knodes_mem,  // not length in byte

    int order,
    long maxheight,
    int count,

    long *currKnode,
    long *offset,
    int *keys,
    record *ans)
{

  //======================================================================================================================================================150
  //  CPU VARIABLES
  //======================================================================================================================================================150

  // findK kernel

  int threads = order < 256 ? order : 256;

  {
    auto kstart = std::chrono::steady_clock::now();

    for (int bid = 0; bid < count; ++bid) {
      for (long level = 0; level < maxheight; ++level) {
        // All lanes inspect the same level before lane0 advances the node.
        const long current = currKnode[bid];
        const long previousOffset = offset[bid];
        for (int thid = 0; thid < threads; ++thid) {
          if (knodes[current].keys[thid] <= keys[bid] &&
              knodes[current].keys[thid+1] > keys[bid]) {
            const int next = knodes[previousOffset].indices[thid];
            if (next >= 0 && next < knodes_elem) offset[bid] = next;
          }
        }
        currKnode[bid] = offset[bid];
      }
      for (int thid = 0; thid < threads; ++thid) {
        if (knodes[currKnode[bid]].keys[thid] == keys[bid]) {
          const int index = knodes[currKnode[bid]].indices[thid];
          if (index >= 0 && index < records_mem) ans[bid].value = records[index].value;
        }
      }
    }
    auto kend = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(kend - kstart).count();
    printf("Kernel execution time: %f (us)\n", time * 1e-3);
  } 

#ifdef DEBUG
  for (int i = 0; i < count; i++)
    printf("ans[%d] = %d\n", i, ans[i].value);
  printf("\n");
#endif

}

