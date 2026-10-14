/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#include "Scan.h"
#include <stdexcept>
#include <cstdint>
#include "Scan_kernels.cpp"

void scanExclusiveLocal1(unsigned* dst,unsigned* src,unsigned n,unsigned size) {
  if(!dst||!src||size<4||size>1024||(size&(size-1))||
     uint64_t(n)*size%1024)throw std::invalid_argument("invalid local1 scan shape");
  const unsigned blocks=uint64_t(n)*size/1024;
  for(unsigned block=0;block<blocks;++block) {
    uint4 input[256],output[256];
    for(unsigned lane=0;lane<256;++lane) {
      const unsigned i=block*1024+lane*4;
      input[lane]={src[i],src[i+1],src[i+2],src[i+3]};
    }
    scan4ExclusiveBlock(input,output,size);
    for(unsigned lane=0;lane<256;++lane) {
      const unsigned i=block*1024+lane*4;const uint4 v=output[lane];
      dst[i]=v.x;dst[i+1]=v.y;dst[i+2]=v.z;dst[i+3]=v.w;
    }
  }
}
void scanExclusiveLocal2(unsigned* buffer,unsigned* dst,unsigned* src,unsigned n,unsigned size) {
  if(!buffer||!dst||!src||!n||!size||size>256||(size&(size-1)))
    throw std::invalid_argument("invalid local2 scan shape");
  const unsigned elements=n*size;
  for(unsigned block=0;block<(elements+255)/256;++block) {
    unsigned input[256]={},output[256];
    for(unsigned lane=0;lane<256;++lane) {
      unsigned i=block*256+lane;
      if(i<elements)input[lane]=dst[1023+1024*i]+src[1023+1024*i];
    }
    scan1ExclusiveBlock(input,output,size);
    for(unsigned lane=0;lane<256;++lane) {
      unsigned i=block*256+lane;if(i<elements)buffer[i]=output[lane];
    }
  }
}
void uniformUpdate(unsigned* dst,unsigned* buffer,unsigned n) {
  if(!dst||!buffer)throw std::invalid_argument("null uniform-update buffer");
  for(unsigned block=0;block<n;++block) {
    const unsigned shared=buffer[block];
    for(unsigned lane=0;lane<256;++lane)for(unsigned component=0;component<4;++component)
      dst[block*1024+lane*4+component]+=shared;
  }
}
void scanExclusiveLarge(unsigned* dst,unsigned* src,unsigned* buffer,
    unsigned batch,unsigned length,unsigned numElements) {
  if(!batch||length<MIN_LARGE_ARRAY_SIZE||length>MAX_LARGE_ARRAY_SIZE||
     (length&(length-1))||uint64_t(batch)*length>MAX_BATCH_ELEMENTS||
     !dst||!src||!buffer)throw std::invalid_argument("unsupported large scan shape");
  (void)numElements; // original argument is only used by DEBUG assertions
#ifdef DEBUG
  assert(numElements==length/16*128*2);
#endif
  scanExclusiveLocal1(dst,src,batch*length/1024,1024);
#ifdef DEBUG
  for(unsigned i=0;i<numElements/16;++i)printf("local1 %d: %x\n",i,dst[i]);
#endif
  scanExclusiveLocal2(buffer,dst,src,batch,length/1024);
#ifdef DEBUG
  for(unsigned i=0;i<length/1024;++i)printf("local2 %d: %x\n",i,buffer[i]);
#endif
  uniformUpdate(dst,buffer,batch*length/1024);
#ifdef DEBUG
  for(unsigned i=0;i<numElements/16;++i)printf("uniform %d: %x\n",i,dst[i]);
#endif
}
