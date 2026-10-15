// Modified 2026-10-15 from vote-cuda/kernels.h; NVIDIA terms in LICENSE.
// Separate non-LTO TU plus noipa prevents repeat-identical step elision.
// Volatile scratch enforces every scalar predicate/reduce/publish stage, even
// for the source's fixed mixed-warp predicate. No atomics, threads or SIMD.
#include "kernels.h"
#include <climits>
static_assert(UINT_MAX==0xffffffffU && sizeof(bool)==1,"source 32-bit/byte-bool context");

static void reduce_any(volatile unsigned int *p,volatile unsigned int *published) {
  for(int step=1;step<32;step*=2)
    for(int lane=0;lane<32;lane+=step*2)p[lane]=p[lane]|p[lane+step];
  for(int lane=0;lane<32;++lane)published[lane]=p[0];
}
static void reduce_all(volatile unsigned int *p,volatile unsigned int *published) {
  for(int step=1;step<32;step*=2)
    for(int lane=0;lane<32;lane+=step*2)p[lane]=p[lane]&p[lane+step];
  for(int lane=0;lane<32;++lane)published[lane]=p[0];
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline,noipa))
#endif
void vote_any_step(const unsigned int *input,unsigned int *result) {
  for(int warp=0;warp<4;++warp) {
    volatile unsigned int predicates[32],published[32];
    for(int lane=0;lane<32;++lane)predicates[lane]=input[warp*32+lane]!=0U;
    // All32 predicates published before reduction and all32 return values.
    reduce_any(predicates,published);
    for(int lane=0;lane<32;++lane)result[warp*32+lane]=published[lane];
  }
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline,noipa))
#endif
void vote_all_step(const unsigned int *input,unsigned int *result) {
  for(int warp=0;warp<4;++warp) {
    volatile unsigned int predicates[32],published[32];
    for(int lane=0;lane<32;++lane)predicates[lane]=input[warp*32+lane]!=0U;
    reduce_all(predicates,published);
    for(int lane=0;lane<32;++lane)result[warp*32+lane]=published[lane];
  }
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline,noipa))
#endif
void vote_mixed_step(bool *info) {
  const int warp_size=32;
  for(int warp=0;warp<3;++warp) {
    volatile unsigned int predicates[32],published[32];
    for(int lane=0;lane<32;++lane) {
      int tx=warp*warp_size+lane;
      predicates[lane]=(tx>=(warp_size*3)/2);
    }
    reduce_any(predicates,published);
    for(int lane=0;lane<32;++lane)info[(warp*32+lane)*3]=(published[lane]!=0U);
    for(int lane=0;lane<32;++lane) {
      int tx=warp*warp_size+lane;
      info[tx*3+1]=(tx>=(warp_size*3)/2?true:false);
    }
    // A separate ALL collective, not reuse of the ANY result/predicate fold.
    for(int lane=0;lane<32;++lane) {
      int tx=warp*warp_size+lane;
      predicates[lane]=(tx>=(warp_size*3)/2);
    }
    reduce_all(predicates,published);
    for(int lane=0;lane<32;++lane) {
      if(published[lane])info[(warp*32+lane)*3+2]=true;
      // Source false branch has NO STORE; do not assign false here.
    }
  }
}
