#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>

// Binary16 storage/conversion, round-to-nearest-even without a binary32
// intermediate. The arithmetic below rounds once at each CUDA half operation.
static inline uint16_t ert_half(double value) {
  uint64_t u;std::memcpy(&u,&value,8);
  const uint16_t sign=(u>>48)&0x8000;
  const unsigned e=(u>>52)&0x7ff;
  const uint64_t fraction=u&0xfffffffffffffULL;
  if(e==0x7ff)return sign|0x7c00|(fraction?0x200:0);
  if(!e)return sign;
  int power=int(e)-1023;
  uint64_t significand=(uint64_t(1)<<52)|fraction;
  const unsigned shift=power< -14?unsigned(28-power):42;
  if(shift>=64)return sign;
  uint64_t result=significand>>shift;
  const uint64_t remainder=significand&((uint64_t(1)<<shift)-1),halfway=uint64_t(1)<<(shift-1);
  result+=remainder>halfway||(remainder==halfway&&(result&1));
  if(power< -14)return sign|uint16_t(result);
  if(result==2048){result>>=1;++power;}
  if(power>15)return sign|0x7c00;
  return sign|uint16_t((power+15)<<10)|uint16_t(result&1023);
}
static inline float ert_float(uint16_t value) {
  const unsigned e=(value>>10)&31,fraction=value&1023;
  float decoded=e==31?(fraction?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::infinity()):e?std::ldexp(float(1024|fraction),int(e)-25):std::ldexp(float(fraction),-24);
  return value&0x8000?-decoded:decoded;
}
static inline uint16_t ert_half_add(uint16_t a,uint16_t b) {
  return ert_half(double(ert_float(a))+double(ert_float(b)));
}
static inline uint16_t ert_half_fma(uint16_t a,uint16_t b,uint16_t c) {
  return ert_half(std::fma(double(ert_float(a)),double(ert_float(b)),double(ert_float(c))));
}
