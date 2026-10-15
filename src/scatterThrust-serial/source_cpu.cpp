#include "scatter.h"
#include <cstdlib>
#include <cstring>
static int8_t narrow8(int64_t i){int z=int(uint64_t(i)&255);return int8_t(z<=INT8_MAX?z:z-256);}
static int16_t narrow16(int64_t i){int z=int(uint64_t(i)&65535);return int16_t(z<=INT16_MAX?z:z-65536);}
static int32_t narrow32(int64_t i){uint32_t z=uint32_t(i);return int32_t(z<=INT32_MAX?int64_t(z):int64_t(z)-INT64_C(4294967296));}
size_t type_width(int t){const size_t w[]={1,2,4,8,4,8};return w[t];}
void source_initialize(int type,int64_t n,int64_t *index,void *src){
 std::srand(123); // Original per-type call remains, although source draws no RNG.
 for(int64_t i=0;i<n;i++)index[i]=n-1-i;
 switch(type){
  case 0:for(int64_t i=0;i<n;i++)((int8_t*)src)[i]=narrow8(i);break;
  case 1:for(int64_t i=0;i<n;i++)((int16_t*)src)[i]=narrow16(i);break;
  case 2:for(int64_t i=0;i<n;i++)((int32_t*)src)[i]=narrow32(i);break;
  case 3:for(int64_t i=0;i<n;i++)((int64_t*)src)[i]=i;break;
  case 4:for(int64_t i=0;i<n;i++)((float*)src)[i]=float(i);break;
  case 5:for(int64_t i=0;i<n;i++)((double*)src)[i]=double(i);break;
 }
}
// Original CUDA's native expected scalar_t(n-1-i), using the explicit selected
// signed narrowing projection only where C++17 otherwise implementation-defined.
bool source_native_check(int type,int64_t n,const void *out){
 const unsigned char *bytes=(const unsigned char*)out;
 switch(type){
  case 0:for(int64_t i=0;i<n;i++){int8_t v;std::memcpy(&v,bytes+i,1);if(v!=narrow8(n-1-i))return false;}break;
  case 1:for(int64_t i=0;i<n;i++){int16_t v;std::memcpy(&v,bytes+i*2,2);if(v!=narrow16(n-1-i))return false;}break;
  case 2:for(int64_t i=0;i<n;i++){int32_t v;std::memcpy(&v,bytes+i*4,4);if(v!=narrow32(n-1-i))return false;}break;
  case 3:for(int64_t i=0;i<n;i++){int64_t v;std::memcpy(&v,bytes+i*8,8);if(v!=n-1-i)return false;}break;
  case 4:for(int64_t i=0;i<n;i++){float v;std::memcpy(&v,bytes+i*4,4);if(v!=float(n-1-i))return false;}break;
  case 5:for(int64_t i=0;i<n;i++){double v;std::memcpy(&v,bytes+i*8,8);if(v!=double(n-1-i))return false;}break;
 }
 return true;
}
