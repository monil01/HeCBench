// Copyright (C) 2013-2018 Altera Corporation, San Jose, California, USA. All rights reserved.
// Permission is hereby granted, free of charge, to any person obtaining a copy of this
// software and associated documentation files (the "Software"), to deal in the Software
// without ion, including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to
// whom the Software is furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
// 
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
// OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
// HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
// WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
// OTHER DEALINGS IN THE SOFTWARE.
// 
// This agreement shall be governed in all respects by the laws of the State of California and
// by the laws of the United States of America.
// Scalar lowering of the actual OMP two-stage kernels; source arithmetic intact.
#include "score_kernels.h"
#define MANUAL_VECTOR 8
#define NUM_THREADS_PER_WG 64
#define BLOOM_1 5
#define BLOOM_2 0x7FFFF
#define docEndingTag 0xFFFFFFFF
#ifdef SCORE_DIAGNOSTIC
void score_lane_seen(unsigned int team,unsigned int lane,unsigned int gid);
#define SCORE_LANE(team,lane,gid) score_lane_seen(team,lane,gid)
#endif
#ifndef SCORE_LANE
#define SCORE_LANE(team, lane, gid) ((void)0)
#endif
unsigned long mulfp( unsigned long weight, unsigned int freq )
{
  unsigned int part1 = weight & 0xFFFFF;         // lower 24-bits of weight
  unsigned int part2 = (weight >> 24) & 0xFFFF;  // next 16-bits

  unsigned int res1 = part1 * freq;
  unsigned int res2 = part2 * freq;

  return (unsigned long)res1 + (((unsigned long)res2) << 24);
}


void score_compute(const unsigned int *d_docWordFrequencies_dimm1,
 const unsigned int *d_docWordFrequencies_dimm2, const unsigned long *d_profileWeights,
 const unsigned int *d_isWordInProfileHash, unsigned int groups,
 unsigned int *d_partialSums_dimm1, unsigned int *d_partialSums_dimm2) {
  for (unsigned int team=0; team<groups; ++team) {
    unsigned long partial[8];
    for (unsigned int lane=0; lane<8; ++lane) {
      unsigned int gid=team*8+lane;
         unsigned int curr_entry[MANUAL_VECTOR];
         unsigned int word_id[MANUAL_VECTOR];
         unsigned int freq[MANUAL_VECTOR];
         unsigned int hash1[MANUAL_VECTOR];
         unsigned int hash2[MANUAL_VECTOR];
         bool is_end[MANUAL_VECTOR];
         bool make_access[MANUAL_VECTOR];
     
         unsigned long sum = 0;
         //#pragma unroll
         for (unsigned int i=0; i<MANUAL_VECTOR; i++) {
           curr_entry[i] = d_docWordFrequencies_dimm1[gid*MANUAL_VECTOR + i]; 
           freq[i] = curr_entry[i] & 0xff;
           word_id[i] = curr_entry[i] >> 8;
           is_end[i] = curr_entry[i] == docEndingTag;
           hash1[i] = word_id[i] >> BLOOM_1;
           hash2[i] = word_id[i] & BLOOM_2;
           make_access[i] = !is_end[i] && ((d_isWordInProfileHash[ hash1[i] >> 5 ] >> (hash1[i] & 0x1f)) & 0x1) 
             && ((d_isWordInProfileHash[ hash2[i] >> 5 ] >> (hash2[i] & 0x1f)) & 0x1); 
           if (make_access[i]) {
             sum += mulfp(d_profileWeights[word_id[i]],freq[i]);
           }
         }
     
         //#pragma unroll
         for (unsigned int i=0; i<MANUAL_VECTOR; i++) {
           curr_entry[i] = d_docWordFrequencies_dimm2[gid*MANUAL_VECTOR + i]; 
           freq[i] = curr_entry[i] & 0xff;
           word_id[i] = curr_entry[i] >> 8;
           is_end[i] = curr_entry[i] == docEndingTag;
           hash1[i] = word_id[i] >> BLOOM_1;
           hash2[i] = word_id[i] & BLOOM_2;
           make_access[i] = !is_end[i] && ((d_isWordInProfileHash[ hash1[i] >> 5 ] >> (hash1[i] & 0x1f)) & 0x1) 
             && ((d_isWordInProfileHash[ hash2[i] >> 5 ] >> (hash2[i] & 0x1f)) & 0x1); 
           if (make_access[i]) {
             sum += mulfp(d_profileWeights[word_id[i]],freq[i]);
           }
         }
     

      partial[lane]=sum;
      SCORE_LANE(team,lane,gid);
    }
    // All eight logical workers have completed: source barrier.
    unsigned long final_result = partial[0]+partial[1]+partial[2]+partial[3]+
                                 partial[4]+partial[5]+partial[6]+partial[7];
    d_partialSums_dimm1[team]=(unsigned int)(final_result>>32);
    d_partialSums_dimm2[team]=(unsigned int)(final_result&0xFFFFFFFF);
  }
}

void score_reduce(const unsigned long *d_docInfo,
 const unsigned int *d_partialSums_dimm1,const unsigned int *d_partialSums_dimm2,
 unsigned int documents,unsigned long *d_profileScore) {
  for (unsigned int gid=0; gid<documents; ++gid) {
      unsigned long info = d_docInfo[gid];
      unsigned start = info >> 32;
      unsigned end = info & 0xFFFFFFFF;
    
      unsigned long total = 0;
      //#pragma unroll 2
      for (unsigned i=start; i<=end; i++) {
        unsigned long upper = d_partialSums_dimm1[i];
        unsigned long lower = d_partialSums_dimm2[i];
        unsigned long sum = (upper << 32) | lower;
        total += sum;
      }
      d_profileScore[gid] = total;
  }
}
