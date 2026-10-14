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
unsigned int factorRadix2(unsigned int& log2L,unsigned int L) {
  log2L=0;if(!L)return 0;
  while((L&1)==0) {L>>=1;++log2L;}return L;
}
// Scalar lane/warp hierarchy, exact uint32 addition, with source segmentation.
static void scan1ExclusiveBlock(const unsigned* input,unsigned* output,unsigned size) {
  unsigned warpTotals[8],warpOffsets[8];
  const unsigned segment=size<32?size:32;
  for(unsigned first=0;first<256;first+=segment) {
    unsigned sum=0;
    for(unsigned lane=first;lane<first+segment;++lane) {output[lane]=sum;sum+=input[lane];}
    if(size>=32) warpTotals[first/32]=sum;
  }
  if(size>32) {
    unsigned sum=0;
    for(unsigned warp=0;warp<8;++warp) {
      if(warp%(size/32)==0)sum=0;
      warpOffsets[warp]=sum;sum+=warpTotals[warp];
    }
    for(unsigned lane=0;lane<256;++lane)output[lane]+=warpOffsets[lane/32];
  }
}
static void scan4ExclusiveBlock(const uint4* input,uint4* output,unsigned size) {
  unsigned totals[256],prefix[256];
  uint4 intra[256];
  for(unsigned lane=0;lane<256;++lane) {
    const uint4 v=input[lane];
    intra[lane]={0,v.x,v.x+v.y,v.x+v.y+v.z};
    totals[lane]=v.x+v.y+v.z+v.w;
  }
  scan1ExclusiveBlock(totals,prefix,size/4);
  for(unsigned lane=0;lane<256;++lane) {
    unsigned p=prefix[lane];output[lane]=intra[lane]+uint4{p,p,p,p};
  }
}

