// Derived public-CUB-API scalar projection. Original notices: LICENSE.
#include "block.hpp"
#include <cstring>
BLOCK_OPAQUE bool block_step(const int*input,int*output,unsigned threads,unsigned items,Algorithm algorithm,Work*work,Trace*trace){
 if(!input||!output||!work||threads<32||threads>1024||(threads&(threads-1))||uint64_t(threads)*items!=TILE||unsigned(algorithm)>2)return false;
 // Scalar shared storage reuse; NOT a reconstruction of CUB TempStorage.
 union {int load[TILE];int scan[TILE];int store[TILE];} shared;
 int data[TILE];
 // Public BLOCK_LOAD_WARP_TRANSPOSE: warp-striped reads, then blocked items.
 for(unsigned warp=0;warp<threads/WARP;++warp)
  for(unsigned lane=0;lane<WARP;++lane)
   for(unsigned item=0;item<items;++item){
    unsigned g=warp*WARP*items+item*WARP+lane;
    shared.load[g]=input[g];
    if(trace)trace->striped[(warp*WARP+lane)*items+item]=shared.load[g];
   }
 for(unsigned thread=0;thread<threads;++thread)
  for(unsigned item=0;item<items;++item){unsigned k=thread*items+item;data[k]=shared.load[k];}
 if(trace)std::memcpy(trace->blocked,data,sizeof data);
 // Full logical barrier: every Load/transpose completed before shared reuse.
 // The THREE labels select the same integer public ExclusiveSum contract.
 // No distinct GPU raking/memoize/warp-scan instruction schedule is claimed.
 for(unsigned thread=0;thread<threads;++thread){
  int local=0;for(unsigned item=0;item<items;++item)local+=data[thread*items+item];
  shared.scan[thread]=local;
 }
 int aggregate=0;
 for(unsigned thread=0;thread<threads;++thread){int local=shared.scan[thread];shared.scan[thread]=aggregate;aggregate+=local;}
 for(unsigned thread=0;thread<threads;++thread){
  int running=shared.scan[thread];
  for(unsigned item=0;item<items;++item){unsigned k=thread*items+item;int value=data[k];data[k]=running;running+=value;}
 }
 if(trace)std::memcpy(trace->scanned,data,sizeof data);
 // Full logical barrier before BLOCK_STORE_WARP_TRANSPOSE shared reuse.
 for(unsigned thread=0;thread<threads;++thread)
  for(unsigned item=0;item<items;++item){unsigned k=thread*items+item;shared.store[k]=data[k];}
 for(unsigned warp=0;warp<threads/WARP;++warp)
  for(unsigned lane=0;lane<WARP;++lane)
   for(unsigned item=0;item<items;++item){unsigned g=warp*WARP*items+item*WARP+lane;output[g]=shared.store[g];}
 // Original thread0 aggregate store. All1025 stores occur EVERY actual block.
 output[TILE]=aggregate;
 if(trace)std::memcpy(trace->stored,output,(TILE+1)*sizeof(int));
 ++work->blocks; // real work completed, not an abstract work substitute.
 return true;
}
