/**********************************************************************
  Copyright ©2013 Advanced Micro Devices, Inc. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

  • Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
  • Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
  OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ********************************************************************/
#include "search_kernels.h"
#include <cstdint>
#include <climits>
#ifdef SS_PHASE_AUDIT
#define SS_EVENT(phase,s1,s2,hits) ssPhaseAudit(phase,s1,s2,hits)
#else
#define SS_EVENT(phase,s1,s2,hits) ((void)0)
#endif

int compare(const uchar*text,const uchar*pattern,uint length) {
  for(uint l=0;l<length;++l)if(TOLOWER(text[l])!=pattern[l])return 0;
  return 1;
}
static bool valid(const uchar*text,uint textLength,const uchar*pattern,uint length,
                  uint*result,uint*counts,uint groups,uint maximum) {
  if(!text||!pattern||!result||!counts||!length||length>textLength||
     textLength>INT_MAX||!maximum||maximum>INT_MAX-3*LOCAL_SIZE)return false;
  return groups==(uint64_t(textLength-length+1)+maximum-1)/maximum;
}
bool searchNaive(const uchar*text,uint textLength,const uchar*pattern,uint length,
                 uint*result,uint*counts,uint groups,uint maximum) {
  if(length!=1||!valid(text,textLength,pattern,length,result,counts,groups,maximum))return false;
  const uint lastSearchIdx=textLength-length+1;
  for(uint groupIdx=0;groupIdx<groups;++groupIdx) {
    uchar localPattern[1];uint groupSuccessCounter=0;
    const uint beginSearchIdx=groupIdx*maximum;
    uint endSearchIdx=beginSearchIdx+maximum;if(endSearchIdx>lastSearchIdx)endSearchIdx=lastSearchIdx;
    for(uint localIdx=0;localIdx<LOCAL_SIZE;++localIdx)
      for(uint idx=localIdx;idx<length;idx+=LOCAL_SIZE)localPattern[idx]=TOLOWER(pattern[idx]);
    // Source publication barrier before all reader lanes.
    for(uint localIdx=0;localIdx<LOCAL_SIZE;++localIdx)
      for(uint pos=beginSearchIdx+localIdx;pos<endSearchIdx;pos+=LOCAL_SIZE)
        if(compare(text+pos,localPattern,length))result[beginSearchIdx+groupSuccessCounter++]=pos;
    counts[groupIdx]=groupSuccessCounter;SS_EVENT(0,0,0,groupSuccessCounter);
  }
  return true;
}
bool searchLoadBalance(const uchar*text,uint textLength,const uchar*pattern,uint length,
                       uint*result,uint*counts,uint groups,uint maximum,bool secondFilter) {
  if(length<2||length>(secondFilter?32u:16u)||(secondFilter&&length<10)||
     !valid(text,textLength,pattern,length,result,counts,groups,maximum))return false;
  const uint lastSearchIdx=textLength-length+1;
  for(uint groupIdx=0;groupIdx<groups;++groupIdx) {
    uchar localPattern[32];uint stack1[LOCAL_SIZE*2],stack2[LOCAL_SIZE*2];
    uint stack1Counter=0,stack2Counter=0,groupSuccessCounter=0;
    int stringPos[LOCAL_SIZE];
    const uint beginSearchIdx=groupIdx*maximum;
    uint endSearchIdx=beginSearchIdx+maximum;if(endSearchIdx>lastSearchIdx)endSearchIdx=lastSearchIdx;
    const uint searchLength=endSearchIdx-beginSearchIdx;
    for(uint localIdx=0;localIdx<LOCAL_SIZE;++localIdx) {
      for(uint idx=localIdx;idx<length;idx+=LOCAL_SIZE)localPattern[idx]=TOLOWER(pattern[idx]);
      stringPos[localIdx]=localIdx;
    }
    const uchar first=localPattern[0],second=localPattern[1];
    // Pattern and all private cursors are published before the first round.
    for(;;) {
      // Level1: every lane's candidate push completes before counter snapshot.
      for(uint localIdx=0;localIdx<LOCAL_SIZE;++localIdx) {
        int pos=stringPos[localIdx];
        if(uint(pos)<searchLength&&first==TOLOWER(text[beginSearchIdx+pos])&&
           second==TOLOWER(text[beginSearchIdx+pos+1])) {
          if(stack1Counter>=LOCAL_SIZE*2)return false;
          stack1[stack1Counter++]=pos;
        }
        stringPos[localIdx]+=LOCAL_SIZE;
      }
      uint stackSize=stack1Counter;
      const bool more=(uint(stringPos[0])/LOCAL_SIZE)*LOCAL_SIZE<searchLength;
      SS_EVENT(1,stack1Counter,stack2Counter,groupSuccessCounter);
      if(stackSize<LOCAL_SIZE&&more)continue;
      if(secondFilter) {
        // Level2: source atomic LIFO pops and ordered eight-byte filter.
        for(uint localIdx=0;localIdx<LOCAL_SIZE;++localIdx)if(localIdx<stackSize) {
          uint pos=stack1[--stack1Counter];
          bool status=localPattern[2]==TOLOWER(text[beginSearchIdx+pos+2]);
          status=status&&(localPattern[3]==TOLOWER(text[beginSearchIdx+pos+3]));
          status=status&&(localPattern[4]==TOLOWER(text[beginSearchIdx+pos+4]));
          status=status&&(localPattern[5]==TOLOWER(text[beginSearchIdx+pos+5]));
          status=status&&(localPattern[6]==TOLOWER(text[beginSearchIdx+pos+6]));
          status=status&&(localPattern[7]==TOLOWER(text[beginSearchIdx+pos+7]));
          status=status&&(localPattern[8]==TOLOWER(text[beginSearchIdx+pos+8]));
          status=status&&(localPattern[9]==TOLOWER(text[beginSearchIdx+pos+9]));
          if(status){if(stack2Counter>=LOCAL_SIZE*2)return false;stack2[stack2Counter++]=pos;}
        }
        stackSize=stack2Counter;
        SS_EVENT(2,stack1Counter,stack2Counter,groupSuccessCounter);
        if(stackSize<LOCAL_SIZE&&more)continue;
      }
      // Level3: every selected lane completes remainder compare/result capture.
      for(uint localIdx=0;localIdx<LOCAL_SIZE;++localIdx)if(localIdx<stackSize) {
        uint pos=secondFilter?stack2[--stack2Counter]:stack1[--stack1Counter];
        const uint offset=secondFilter?10:2;
        if(compare(text+beginSearchIdx+pos+offset,localPattern+offset,length-offset))
          result[beginSearchIdx+groupSuccessCounter++]=beginSearchIdx+pos;
      }
      SS_EVENT(3,stack1Counter,stack2Counter,groupSuccessCounter);
      if(!more&&stack1Counter==0&&stack2Counter==0)break;
    }
    counts[groupIdx]=groupSuccessCounter;
  }
  return true;
}
