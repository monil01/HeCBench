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
// Whole-CTA counterpart of source scan4/rank4. Each loop is a completed
// collective phase; uint4 is a four-scalar struct, not an authored SIMD type.
void rank4Block(const uint4* preds, uint4* rank, unsigned* numtrue) {
  unsigned laneTotals[CTA_SIZE], warpPrefix[CTA_SIZE], warpTotals[4], warpOffsets[4];
  uint4 intra[CTA_SIZE];
  for (unsigned lane=0; lane<CTA_SIZE; ++lane) {
    const uint4 p=preds[lane];
    intra[lane]={0,p.x,p.x+p.y,p.x+p.y+p.z};
    laneTotals[lane]=p.x+p.y+p.z+p.w;
  }
  // Serial exclusive warp scan, same modulo-2^32 prefix as source scanwarp.
  for(unsigned warp=0;warp<4;++warp) {
    unsigned sum=0;
    for(unsigned thread=0;thread<32;++thread) {
      unsigned lane=warp*32+thread;
      warpPrefix[lane]=sum; sum+=laneTotals[lane];
    }
    warpTotals[warp]=sum;
  }
  unsigned total=0;
  for(unsigned warp=0;warp<4;++warp) {warpOffsets[warp]=total;total+=warpTotals[warp];}
  *numtrue=total;  // source last lane address.w + predicate.w
  for(unsigned lane=0;lane<CTA_SIZE;++lane) {
    const unsigned base=warpOffsets[lane/32]+warpPrefix[lane];
    const uint4 p=preds[lane],a=intra[lane]+uint4{base,base,base,base};
    const unsigned idx=lane*4;
    rank[lane]={p.x?a.x:total+idx-a.x, p.y?a.y:total+idx+1-a.y,
                p.z?a.z:total+idx+2-a.z,p.w?a.w:total+idx+3-a.w};
  }
}


