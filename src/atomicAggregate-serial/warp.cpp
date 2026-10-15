// Scalar public MatchAny/ffs/popcount/add/shuffle semantics, not GPU internals.
#include "aggregate.h"
std::uint64_t warp_visits=0;
static unsigned popcount(Word x) {
  // Plain scalar uint32 bit-count operations; no SIMD/intrinsic/template.
  x=x-((x>>1)&0x55555555U);
  x=(x&0x33333333U)+((x>>2)&0x33333333U);
  x=(x+(x>>4))&0x0f0f0f0fU;
  return (x*0x01010101U)>>24;
}
#if defined(__GNUC__)
__attribute__((noinline,noipa))
#endif
void aggregate_warp(Word* state,int slots,int warp,Word returned[32]) {
  ++warp_visits;
  Word masks[32]={},old[32]={};int location[32],leader[32]={};
  // Public match-any contract: member bit iff lane has the identical pointer.
  // Source pointers are state+(threadIdx.x%slots), so offsets identify equality.
  for(int lane=0;lane<32;++lane) {
    int index=(warp*32+lane)%slots;location[lane]=index;
    if(!masks[index])leader[index]=lane;
    masks[index]|=Word(1)<<lane;
  }
  // Only each pointer-group leader performs the actual cumulative reservation.
  for(int lane=0;lane<32;++lane) {
    int index=location[lane];
    if(lane==leader[index]) {old[index]=state[index];state[index]+=popcount(masks[index]);}
  }
  // Publish leader old value to member lanes, then exclusive member rank.
  for(int lane=0;lane<32;++lane) {
    Word mask=masks[location[lane]];
    returned[lane]=old[location[lane]]+popcount(mask&((Word(1)<<lane)-Word(1)));
  }
}
