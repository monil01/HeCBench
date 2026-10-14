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

#include "RadixSort.h"
#include <stdexcept>
#include <cstdint>
#include "RadixSort_kernels.cpp"

static void checkLocal(unsigned n,unsigned bits,unsigned start) {
  if(!n||n%512||!bits||bits>4||start>32-bits)
    throw std::invalid_argument("unsupported radix block shape/bits");
}
void radixSortBlocksKeysOnly(unsigned* keys,unsigned* temp,unsigned bits,
    unsigned start,unsigned n,unsigned* values,unsigned* tempValues) {
  checkLocal(n,bits,start);
  if(!keys||!temp||(values&&!tempValues)||(!values&&tempValues))
    throw std::invalid_argument("null or incomplete radix buffers");
#ifdef DEBUG
  printf("nbits: %d startbit: %d\n",bits,start);
#endif
  for(unsigned block=0;block<n/512;++block) {
    uint4 key[128],value[128],preds[128],rank[128];
    unsigned shared[512],sharedValues[512],numtrue;
    for(unsigned lane=0;lane<128;++lane) {
      const unsigned i=block*512+lane*4;
      key[lane]={keys[i],keys[i+1],keys[i+2],keys[i+3]};
      if(values)value[lane]={values[i],values[i+1],values[i+2],values[i+3]};
    }
    for(unsigned shift=start;shift<start+bits;++shift) {
      for(unsigned lane=0;lane<128;++lane) {
        const uint4 k=key[lane];
        preds[lane]={!((k.x>>shift)&1),!((k.y>>shift)&1),
                     !((k.z>>shift)&1),!((k.w>>shift)&1)};
      }
      rank4Block(preds,rank,&numtrue);
      // Shared scatter phase: source bank-conflict-remapping exactly retained.
      for(unsigned lane=0;lane<128;++lane) {
        const uint4 r=rank[lane],k=key[lane];
        shared[(r.x&3)*128+(r.x>>2)]=k.x;
        shared[(r.y&3)*128+(r.y>>2)]=k.y;
        shared[(r.z&3)*128+(r.z>>2)]=k.z;
        shared[(r.w&3)*128+(r.w>>2)]=k.w;
        if(values) {
          const uint4 v=value[lane];
          sharedValues[(r.x&3)*128+(r.x>>2)]=v.x;
          sharedValues[(r.y&3)*128+(r.y>>2)]=v.y;
          sharedValues[(r.z&3)*128+(r.z>>2)]=v.z;
          sharedValues[(r.w&3)*128+(r.w>>2)]=v.w;
        }
      }
      // Barrier, then gather: no lane may read a partially-written shared phase.
      for(unsigned lane=0;lane<128;++lane) {
        key[lane]={shared[lane],shared[lane+128],shared[lane+256],shared[lane+384]};
        if(values)value[lane]={sharedValues[lane],sharedValues[lane+128],
                             sharedValues[lane+256],sharedValues[lane+384]};
      }
    }
    for(unsigned lane=0;lane<128;++lane) {
      const unsigned i=block*512+lane*4;const uint4 k=key[lane];
      temp[i]=k.x;temp[i+1]=k.y;temp[i+2]=k.z;temp[i+3]=k.w;
      if(values) {
        const uint4 v=value[lane];tempValues[i]=v.x;tempValues[i+1]=v.y;
        tempValues[i+2]=v.z;tempValues[i+3]=v.w;
      }
    }
  }
}
void findRadixOffsets(unsigned* temp,unsigned* counters,unsigned* offsets,
    unsigned start,unsigned n) {
  if(!temp||!counters||!offsets||!n||n%256||start>28)
    throw std::invalid_argument("invalid radix counter shape");
  const unsigned blocks=n/256;
  for(unsigned block=0;block<blocks;++block) {
    unsigned radix[256],starts[16]={},counts[16]={};
    for(unsigned lane=0;lane<128;++lane) {
      unsigned i=block*256+lane*2;
      radix[2*lane]=(temp[i]>>start)&15;radix[2*lane+1]=(temp[i+1]>>start)&15;
    }
    for(unsigned lane=0;lane<128;++lane) {
      if(lane&&radix[lane]!=radix[lane-1])starts[radix[lane]]=lane;
      const unsigned i=lane+128;
      if(radix[i]!=radix[i-1])starts[radix[i]]=i;
    }
    for(unsigned bin=0;bin<16;++bin)offsets[block*16+bin]=starts[bin];
    for(unsigned lane=0;lane<128;++lane) {
      if(lane&&radix[lane]!=radix[lane-1])counts[radix[lane-1]]=lane-starts[radix[lane-1]];
      const unsigned i=lane+128;
      if(radix[i]!=radix[i-1])counts[radix[i-1]]=i-starts[radix[i-1]];
    }
    counts[radix[255]]=256-starts[radix[255]];
    for(unsigned bin=0;bin<16;++bin)counters[bin*blocks+block]=counts[bin];
  }
}
void reorderDataKeysOnly(unsigned* keys,unsigned* temp,unsigned* blockOffsets,
    unsigned* sums,unsigned* counters,unsigned start,unsigned n,
    unsigned* values,unsigned* tempValues) {
  (void)counters; // original OMP parameter is unused by the kernel
  if(!keys||!temp||!blockOffsets||!sums||!n||n%256||start>28||
      (values&&!tempValues)||(!values&&tempValues))
    throw std::invalid_argument("invalid reorder shape");
  const unsigned blocks=n/256;
  for(unsigned block=0;block<blocks;++block) {
    unsigned offsets[16],starts[16],shared[256],payload[256];
    for(unsigned lane=0;lane<128;++lane) {
      unsigned i=block*256+lane*2;
      shared[2*lane]=temp[i];shared[2*lane+1]=temp[i+1];
      if(values){payload[2*lane]=tempValues[i];payload[2*lane+1]=tempValues[i+1];}
    }
    for(unsigned bin=0;bin<16;++bin) {
      offsets[bin]=sums[bin*blocks+block];starts[bin]=blockOffsets[block*16+bin];
    }
    for(unsigned lane=0;lane<128;++lane)for(unsigned half=0;half<2;++half) {
      unsigned local=lane+half*128,bin=(shared[local]>>start)&15;
      unsigned destination=offsets[bin]+local-starts[bin];
      if(destination<n) {keys[destination]=shared[local];if(values)values[destination]=payload[local];}
    }
  }
}
void radixSortStepKeysOnly(unsigned* keys,unsigned* temp,unsigned* counters,
    unsigned* offsets,unsigned* sums,unsigned* buffer,unsigned bits,unsigned start,
    unsigned n,unsigned batch,unsigned* values,unsigned* tempValues) {
  if(batch!=1)throw std::invalid_argument("radix source supports batchSize1 only");
  radixSortBlocksKeysOnly(keys,temp,bits,start,n,values,tempValues);
#ifdef DEBUG
  for(unsigned i=0;i<n;++i)printf("temp key %d: %x\n",i,temp[i]);
#endif
  findRadixOffsets(temp,counters,offsets,start,n);
#ifdef DEBUG
  for(unsigned i=0;i<n/16;++i)printf("counters %d: %x\n",i,counters[i]);
#endif
  scanExclusiveLarge(sums,counters,buffer,batch,n/256*16,n);
#ifdef DEBUG
  for(unsigned i=0;i<n/16;++i)printf("countersSum %d: %x\n",i,sums[i]);
#endif
  reorderDataKeysOnly(keys,temp,offsets,sums,counters,start,n,values,tempValues);
}
static void radixSort(unsigned* keys,unsigned* temp,unsigned* counters,unsigned* offsets,
    unsigned* sums,unsigned* buffer,unsigned n,unsigned bits,unsigned batch,
    unsigned* values,unsigned* tempValues) {
  if(bits>32||batch!=1||n<32768||n>4194304||(n&(n-1))||!keys||!temp||
      !counters||!offsets||!sums||!buffer||(values&&!tempValues)||(!values&&tempValues))
    throw std::invalid_argument("unsupported source radix sort shape");
  // Source rounds keyBits up to a whole nibble; do not silently mask its final pass.
  for(unsigned start=0;start<bits;start+=bitStep)
    radixSortStepKeysOnly(keys,temp,counters,offsets,sums,buffer,bitStep,start,n,batch,values,tempValues);
}
void radixSortKeys(unsigned* keys,unsigned* temp,unsigned* counters,unsigned* offsets,
    unsigned* sums,unsigned* buffer,unsigned n,unsigned bits,unsigned batch) {
  radixSort(keys,temp,counters,offsets,sums,buffer,n,bits,batch,nullptr,nullptr);
}
void radixSortKeyValues(unsigned* keys,unsigned* values,unsigned* temp,unsigned* tempValues,
    unsigned* counters,unsigned* offsets,unsigned* sums,unsigned* buffer,
    unsigned n,unsigned bits,unsigned batch) {
  if(!values||!tempValues)throw std::invalid_argument("key/value sort requires value buffers");
  radixSort(keys,temp,counters,offsets,sums,buffer,n,bits,batch,values,tempValues);
}
