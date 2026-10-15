#include "filter.h"
#include <vector>
static uint64_t calls=0;
uint64_t filter_calls(){return calls;}
int filter_shared(int *dst,const int *src,int n,int block_size){
 ++calls;
 int nres=0; // Original per-iteration device-global counter reset.
 std::vector<int> value(block_size),position(block_size);
 for(int64_t base=0;base<n;base+=block_size){
  int local_count=0;
  // Every valid lane loads/evaluates and obtains its block-local rank first.
  for(int lane=0;lane<block_size;lane++){
   int64_t i=base+lane;
   if(i<n){value[lane]=src[i];if(value[lane]>0)position[lane]=local_count++;}
  }
  // Publication barrier, leader's global atomic reservation, publication.
  int old=nres;nres+=local_count;local_count=old;
  for(int lane=0;lane<block_size;lane++){
   int64_t i=base+lane;
   if(i<n&&value[lane]>0){int pos=position[lane]+local_count;dst[pos]=value[lane];}
  }
  // All stores finish before the next serial team reuses local storage.
 }
 return nres;
}
