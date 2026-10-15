// Per-operation CPU loops from CUDA reference.h, with defined word/shift policy.
#ifndef ATOMIC_INTRINSICS_SOURCE_REFERENCE_H
#define ATOMIC_INTRINSICS_SOURCE_REFERENCE_H
#include "word.h"
template <class T>
static void sourceGold(T *v, size_t len, unsigned int calls)
{
  for (unsigned int c=0;c<calls;++c) {
    for (size_t i=0;i<len;++i) v[0]=word(uint32_t(v[0])+10U,v);
    for (size_t i=0;i<len;++i) v[1]=word(uint32_t(v[1])-10U,v);
    for (size_t i=0;i<len;++i) { T x=word(uint32_t(i),v); v[2]=v[2]>x?v[2]:x; }
    for (size_t i=0;i<len;++i) { T x=word(uint32_t(i),v); v[3]=v[3]<x?v[3]:x; }
    for (size_t i=0;i<len;++i) v[4]=word(uint32_t(v[4])&uint32_t(2*i+7),v);
    for (size_t i=0;i<len;++i) v[5]=word(uint32_t(v[5])|source_shift(i),v);
    for (size_t i=0;i<len;++i) v[6]=word(uint32_t(v[6])^uint32_t(i),v);
    for (size_t i=0;i<len;++i) v[7]=(v[7]>=T(17))?T(0):T(v[7]+1);
    for (size_t i=0;i<len;++i) v[8]=((v[8]==0)||(v[8]>T(137)))?T(137):T(v[8]-1);
  }
}
#endif
