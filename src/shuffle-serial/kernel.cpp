#include "shuffle.h"
#include <cstring>
static uint64_t bc[6]={},tc[3]={};
static int kind(int sg){return sg==8?0:sg==16?1:2;}
uint64_t broadcast_calls(int sg,bool pattern){return bc[kind(sg)+(pattern?3:0)];}
uint64_t transpose_calls(int sg){return tc[kind(sg)];}
void bcast_xor(int *out,int subgroup){
 ++bc[kind(subgroup)];
 for(int warp=0;warp<8;warp++){
  int value[32],next[32];
  for(int lane=0;lane<32;lane++)value[lane]=lane&(subgroup-1);
  for(int mask=1;mask<subgroup-1;mask*=2){
   // Every source warp lane reads the previous synchronized register state.
   for(int lane=0;lane<32;lane++)next[lane]=value[lane]+value[lane^mask];
   std::memcpy(value,next,sizeof(value));
  }
  for(int lane=0;lane<32;lane++)out[32*warp+lane]=value[lane];
 }
}
void bcast_pattern(int arg,int *out,int subgroup){
 ++bc[kind(subgroup)+3];
 for(int warp=0;warp<8;warp++){
  int value[32];for(int lane=0;lane<32;lane++)value[lane]=((lane&(subgroup-1))==0)?arg:0;
  // Source __shfl_sync uses full warp width and source lane0, even for sg8/16.
  for(int lane=0;lane<32;lane++)out[32*warp+lane]=value[0];
 }
}
void transpose_shfl(float *out,const float *in,int total,int subgroup){
 ++tc[kind(subgroup)];
 for(int block=0;block<total/subgroup;block++){
  float lane_value[32];
  for(int lane=0;lane<subgroup;lane++)lane_value[lane]=in[block*subgroup+lane];
  // All participating block lanes load before the synchronous shuffle reads.
  for(int lane=0;lane<subgroup;lane++)out[block*subgroup+lane]=lane_value[subgroup-lane-1];
 }
}
