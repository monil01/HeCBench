#include "scatter.h"
#include <cstdlib>
static uint64_t calls[6]={};
uint64_t scatter_calls(int dtype){return calls[dtype];}
void scatter_copy(int type,int64_t n,const int64_t *idx,const void *src,void *out){
 ++calls[type];
 // Plain API-equivalent indexed stores; no guessed Thrust GPU internals.
 switch(type){
  case 0:for(int64_t i=0;i<n;i++)((int8_t*)out)[idx[i]]=((const int8_t*)src)[i];break;
  case 1:for(int64_t i=0;i<n;i++)((int16_t*)out)[idx[i]]=((const int16_t*)src)[i];break;
  case 2:for(int64_t i=0;i<n;i++)((int32_t*)out)[idx[i]]=((const int32_t*)src)[i];break;
  case 3:for(int64_t i=0;i<n;i++)((int64_t*)out)[idx[i]]=((const int64_t*)src)[i];break;
  case 4:for(int64_t i=0;i<n;i++)((float*)out)[idx[i]]=((const float*)src)[i];break;
  case 5:for(int64_t i=0;i<n;i++)((double*)out)[idx[i]]=((const double*)src)[i];break;
  default:std::abort();
 }
}
