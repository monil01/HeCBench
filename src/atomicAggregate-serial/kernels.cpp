#include "aggregate.h"
// Explicit original block/lane geometry, every block/warp executes every call.
#if defined(__GNUC__)
__attribute__((noinline,noipa))
#endif
void aggregate_kernel(Word* state,int slots,int blocks,Word returned[32]) {
  for(int block=0;block<blocks;++block)
    for(int warp=0;warp<8;++warp)aggregate_warp(state,slots,warp,returned);
}
