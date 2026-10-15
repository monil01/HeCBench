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
// Diagnostic only: literal original CUDA mulfp/compute/reduction scalarized.
// The two original ulong4 loads are eight ordinary scalar loads; no intrinsics.
#ifndef COMPUTE_SCORE_SOURCE_CPU_H
#define COMPUTE_SCORE_SOURCE_CPU_H
namespace source_cpu {
enum { MANUAL_VECTOR=8, BLOOM_1=5, BLOOM_2=0x7FFFF };
const uint docEndingTag=0xFFFFFFFF;
ulong mulfp( ulong weight, uint freq )
{
  uint part1 = weight & 0xFFFFF;         // lower 24-bits of weight
  uint part2 = (weight >> 24) & 0xFFFF;  // next 16-bits

  uint res1 = part1 * freq;
  uint res2 = part2 * freq;

  return (ulong)res1 + (((ulong)res2) << 24);
}

void compute(const uint *docWordFrequencies_dimm1,const uint *docWordFrequencies_dimm2,
 const ulong *profileWeights_dimm1,const ulong *profileWeights_dimm2,
 const uint *isWordInProfileHash,uint *profileScorePerGroup_highbits_dimm1,
 uint *profileScorePerGroup_lowbits_dimm2,uint groups) {
 for(uint group=0;group<groups;++group) {
  ulong partial[8];
  for(uint lane=0;lane<8;++lane) {
  uint curr_entry[MANUAL_VECTOR];
  uint word_id[MANUAL_VECTOR];
  uint freq[MANUAL_VECTOR];
  uint hash1[MANUAL_VECTOR];
  uint hash2[MANUAL_VECTOR];
  bool is_end[MANUAL_VECTOR];
  bool make_access[MANUAL_VECTOR];



  int gid = group * 8 + lane;

  ulong sum = 0;
  //#pragma unroll
  for (uint i=0; i<MANUAL_VECTOR; i++) {
    curr_entry[i] = docWordFrequencies_dimm1[gid*MANUAL_VECTOR + i]; 
    freq[i] = curr_entry[i] & 0xff;
    word_id[i] = curr_entry[i] >> 8;
    is_end[i] = curr_entry[i] == docEndingTag;
    hash1[i] = word_id[i] >> BLOOM_1;
    hash2[i] = word_id[i] & BLOOM_2;
    make_access[i] = !is_end[i] && ((isWordInProfileHash[ hash1[i] >> 5 ] >> (hash1[i] & 0x1f)) & 0x1) 
      && ((isWordInProfileHash[ hash2[i] >> 5 ] >> (hash2[i] & 0x1f)) & 0x1); 
    if (make_access[i]) {
      sum += mulfp(profileWeights_dimm1[word_id[i]],freq[i]);
    }
  }

  //#pragma unroll
  for (uint i=0; i<MANUAL_VECTOR; i++) {
    curr_entry[i] = docWordFrequencies_dimm2[gid*MANUAL_VECTOR + i]; 
    freq[i] = curr_entry[i] & 0xff;
    word_id[i] = curr_entry[i] >> 8;
    is_end[i] = curr_entry[i] == docEndingTag;
    hash1[i] = word_id[i] >> BLOOM_1;
    hash2[i] = word_id[i] & BLOOM_2;
    make_access[i] = !is_end[i] && ((isWordInProfileHash[ hash1[i] >> 5 ] >> (hash1[i] & 0x1f)) & 0x1) 
      && ((isWordInProfileHash[ hash2[i] >> 5 ] >> (hash2[i] & 0x1f)) & 0x1); 
    if (make_access[i]) {
      sum += mulfp(profileWeights_dimm2[word_id[i]],freq[i]);
    }
  }


   partial[lane]=sum;
  }
  // Original __syncthreads: all eight partials available before lane0 reduce.
  ulong final_result=partial[0]+partial[1]+partial[2]+partial[3]+
                     partial[4]+partial[5]+partial[6]+partial[7];
  profileScorePerGroup_highbits_dimm1[group]=(uint)(final_result>>32);
  profileScorePerGroup_lowbits_dimm2[group]=(uint)(final_result&0xFFFFFFFF);
 }
}
void reduction(const ulong *docInfo,const uint *partial_highbits_dimm1,
 const uint *partial_lowbits_dimm2,ulong *result,uint docs) {
 for(uint gid=0;gid<docs;++gid) {
  ulong info = docInfo[gid];
  unsigned start = info >> 32;
  unsigned end = info & 0xFFFFFFFF;

  ulong total = 0;
  #pragma unroll 2
  for (unsigned i=start; i<=end; i++) {
    ulong upper = partial_highbits_dimm1[i];
    ulong lower = partial_lowbits_dimm2[i];
    ulong sum = (upper << 32) | lower;
    total += sum;
  }
  result[gid] = total;
 }
}
}
#endif
