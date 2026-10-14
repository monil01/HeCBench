#include <stdio.h>
#include <string.h>
#include <chrono>
#include "../common.h"                // (in directory provided here)
#include "./kernel2_wrapper.h"      // (in directory provided here)

//========================================================================================================================================================================================================200
//  KERNEL_GPU_CUDA_WRAPPER FUNCTION
//========================================================================================================================================================================================================200

void 
kernel2_wrapper(
    knode *knodes,
    long knodes_elem,
    long knodes_mem,  // not length in byte

    int order,
    long maxheight,
    int count,

    long *currKnode,
    long *offset,
    long *lastKnode,
    long *offset_2,
    int *start,
    int *end,
    int *recstart,
    int *reclength)
{

  //======================================================================================================================================================150
  //  CPU VARIABLES
  //======================================================================================================================================================150

  // findRangeK kernel

  size_t threads;
  threads = order < 256 ? order : 256;

  {
    auto kstart = std::chrono::steady_clock::now();

    for (int bid = 0; bid < count; ++bid) {
      for (long level = 0; level < maxheight; ++level) {
        const long first = currKnode[bid], last = lastKnode[bid];
        // All comparisons at this level precede either node update.
        for (size_t thid = 0; thid < threads; ++thid) {
          if (knodes[first].keys[thid] <= start[bid] &&
              knodes[first].keys[thid+1] > start[bid]) {
            const int next = knodes[first].indices[thid];
            if (next >= 0 && next < knodes_elem) offset[bid] = next;
          }
          if (knodes[last].keys[thid] <= end[bid] &&
              knodes[last].keys[thid+1] > end[bid]) {
            const int next = knodes[last].indices[thid];
            if (next >= 0 && next < knodes_elem) offset_2[bid] = next;
          }
        }
        currKnode[bid] = offset[bid];
        lastKnode[bid] = offset_2[bid];
      }
      // Complete start-index phase before computing any range length.
      for (size_t thid = 0; thid < threads; ++thid)
        if (knodes[currKnode[bid]].keys[thid] == start[bid])
          recstart[bid] = knodes[currKnode[bid]].indices[thid];
      for (size_t thid = 0; thid < threads; ++thid)
        if (knodes[lastKnode[bid]].keys[thid] == end[bid])
          reclength[bid] = knodes[lastKnode[bid]].indices[thid] - recstart[bid]+1;
    }
    auto kend = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(kend - kstart).count();
    printf("Kernel execution time: %f (us)\n", time * 1e-3);
  }

#ifdef DEBUG
  for (int i = 0; i < count; i++)
	  printf("recstart[%d] = %d\n", i, recstart[i]);
  for (int i = 0; i < count; i++)
	  printf("reclength[%d] = %d\n", i, reclength[i]);
#endif

}

