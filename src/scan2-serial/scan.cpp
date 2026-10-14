// Original algorithm and redistribution notice: see main.cpp and scan.h.
#include "scan.h"

// Compute all lane caches before committing shared memory: both source barriers.
static void tree(unsigned steps,unsigned len,const float *input,
                 float *output,float *sum,float *block,float *cache) {
  for(unsigned j=0;j<len;++j) block[j]=input[j];
  for(unsigned lane=0;lane<len/2;++lane) {
    cache[2*lane]=block[0];
    cache[2*lane+1]=block[0]+block[1];
  }
  for(unsigned stride=1;stride<steps;stride*=2) {
    for(unsigned lane=0;lane<len/2;++lane) {
      unsigned j=2*lane;
      if(j>=stride) {
        cache[j]=block[j-stride]+block[j];
        cache[j+1]=block[j+1-stride]+block[j+1];
      }
    }
    for(unsigned j=0;j<len;++j) block[j]=cache[j];
  }
  if(sum) *sum=block[len-1];
  output[0]=0;
  for(unsigned j=1;j<len;++j) output[j]=block[j-1];
}
void bScan(unsigned size,unsigned len,const float *input,float *out,
           float *sums,float *work,float *cache) {
  for(unsigned bid=0;bid<len/size;++bid)
    tree(size,size,input+bid*size,out+bid*size,sums+bid,work,cache);
}
void pScan(unsigned size,unsigned len,const float *input,float *out,
           float *work,float *cache) {
  // P1: full len storage instead of the OMP source's unsafe four floats.
  tree(size,len,input,out,nullptr,work,cache);
}
void bAddition(unsigned size,unsigned len,const float *input,float *out) {
  for(unsigned bid=0;bid<len/size;++bid) {
    float value=input[bid];
    for(unsigned lane=0;lane<size;++lane) out[bid*size+lane]+=value;
  }
}
ScanBuffers::ScanBuffers(unsigned len,unsigned size):blockSize(size) {
  // Exact floor(log_size(len)), minus one for exact powers: no FP sizing.
  unsigned top=len;
  do {
    output.emplace_back(top); sums.emplace_back(top/size); top/=size;
  } while(top>size);
  temp.resize(top);
  work.resize(std::max(top,size)); cache.resize(work.size());
}
void ScanBuffers::run(const float *input) {
  for(unsigned i=0;i<output.size();++i)
    bScan(blockSize,output[i].size(),i?sums[i-1].data():input,
          output[i].data(),sums[i].data(),work.data(),cache.data());
  pScan(blockSize,temp.size(),sums.back().data(),temp.data(),work.data(),cache.data());
  bAddition(blockSize,output.back().size(),temp.data(),output.back().data());
  for(unsigned i=output.size()-1;i>0;--i)
    bAddition(blockSize,output[i-1].size(),output[i].data(),output[i-1].data());
}
