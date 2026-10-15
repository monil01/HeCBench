/*
GFC code: A GPU-based compressor for arrays of double-precision
floating-point values.

Copyright (c) 2011-2020, Texas State University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

   * Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.
   * Neither the name of Texas State University nor the names of its
     contributors may be used to endorse or promote products derived from
     this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL TEXAS STATE UNIVERSITY BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Authors: Molly A. O'Neil and Martin Burtscher

URL: The latest version of this code is available at
https://userweb.cs.txstate.edu/~burtscher/research/GFC/.

Publication: This work is described in detail in the following paper.
Molly A. O'Neil and Martin Burtscher. Floating-Point Data Compression at 75
Gb/s on a GPU. Proceedings of the Fourth Workshop on General Purpose Processing
Using GPUs, pp. 7:1-7:7. March 2011.
*/


#include "kernels.h"
#include <cstdio>
#include <cstdlib>

int clzll(ull value) {
  if (!value) return 64; // CUDA __clzll(0) semantics
  int zeros=0;
  for (ull mask=1ULL<<63; !(value&mask); mask>>=1) ++zeros;
  return zeros;
}
void CompressionKernel(int nTeams,int nThreads,int dimensionality,
                       const ull *input,char *output,const int *cut,int *end_offsets) {
  if(nTeams<1 || nTeams>255 || nThreads<32 || nThreads>1024 ||
      nThreads%32 || dimensionality<1 || dimensionality>32) {
    std::fprintf(stderr,"Unsupported GFC geometry\n");std::exit(1);
  }
  const int warps=nThreads/32;
  for(int team=0;team<nTeams;++team) {
    int ibufs[32*48]={};
    ull previous[1024]={},delta[1024];
    int offset[1024],code[1024],bytes[1024],prefix_next[1024];
    int start[32],term[32],total[32],rounds=0;
    for(int local=0;local<warps;++local) {
      int warp=team*warps+local;
      start[local]=warp?cut[warp-1]:0;term[local]=cut[warp];
      int count=(term[local]-start[local])/32;
      if(count>rounds)rounds=count;
    }
    for(int lane=0;lane<nThreads;++lane)
      offset[lane]=((start[lane/32]+1)/2*17);
    for(int round=0;round<rounds;++round) {
      for(int lane=0;lane<nThreads;++lane) {
        int local=lane/32,within=lane%32,pos=start[local]+32*round+within;
        if(pos<term[local]) {
          // Restore authoritative original GFC modular signed-delta/code math.
          // Benchmark OMP/CUDA lost sign initialization and read code undefined.
          ull diff=input[pos]-previous[lane];
          code[lane]=(diff>>60)&8;
          if(code[lane])diff=0ULL-diff;
          delta[lane]=diff;
          bytes[lane]=8-(clzll(diff)>>3);
          if(bytes[lane]==2)bytes[lane]=3;
          ibufs[local*48+16+within]=bytes[lane];
        }
      } // original warp-wide count publication
      for(int stride=1;stride<=16;stride*=2) {
        // Explicit all-read then all-write phases; no host in-place scan race.
        for(int lane=0;lane<nThreads;++lane) {
          int local=lane/32,within=lane%32,pos=start[local]+32*round+within;
          if(pos<term[local]) {
            int index=local*48+16+within;
            prefix_next[lane]=ibufs[index]+ibufs[index-stride];
          }
        }
        for(int lane=0;lane<nThreads;++lane) {
          int local=lane/32,within=lane%32,pos=start[local]+32*round+within;
          if(pos<term[local])ibufs[local*48+16+within]=prefix_next[lane];
        }
      }
      for(int local=0;local<warps;++local)total[local]=ibufs[local*48+47];
      for(int lane=0;lane<nThreads;++lane) {
        int local=lane/32,within=lane%32,pos=start[local]+32*round+within;
        if(pos<term[local]) {
          int begin=offset[lane]+16+ibufs[local*48+15+within];
          ull diff=delta[lane];
          for(int j=0;j<bytes[lane];++j) {
            output[begin+j]=(char)(unsigned char)diff;diff>>=8;
          }
          int count=bytes[lane];if(count>=3)--count;
          code[lane]|=count;
        }
      }
      for(int lane=0;lane<nThreads;++lane) {
        int local=lane/32,within=lane%32,pos=start[local]+32*round+within;
        if(pos<term[local])ibufs[local*48+16+within]=code[lane];
      } // all nibble codes published before odd-lane pair packing
      for(int lane=0;lane<nThreads;++lane) {
        int local=lane/32,within=lane%32,pos=start[local]+32*round+within;
        if(pos<term[local]) {
          if(within&1)output[offset[lane]+within/2]=(char)(unsigned char)(
              ibufs[local*48+15+within]|(code[lane]<<4));
          offset[lane]+=16+total[local];
          int predictor=32-(dimensionality-within%dimensionality)-within;
          previous[lane]=input[pos+predictor];
        }
      }
    }
    for(int lane=0;lane<nThreads;++lane)
      if(lane%32==31)end_offsets[team*warps+lane/32]=offset[lane];
  }
}
