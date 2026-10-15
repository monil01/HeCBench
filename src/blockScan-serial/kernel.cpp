// Opaque block_step in a separate TU prevents repeated-grid work collapse.
#include "block.hpp"
bool BlockPrefixSumKernel(const int*in,int*out,unsigned grid,unsigned threads,unsigned items,Algorithm algorithm,Work*work){
 if(grid==0)return false;
 for(unsigned block=0;block<grid;++block)
  if(!block_step(in,out,threads,items,algorithm,work,nullptr))return false;
 ++work->kernels;
 return true;
}
