#ifndef SOFTMAX_FUSED_DTYPE_H
#define SOFTMAX_FUSED_DTYPE_H
#include <cstdint>
#include <cstring>

enum Dtype { Half, BFloat16 };
static uint32_t float_bits(float v) {
  uint32_t bits;
  std::memcpy(&bits,&v,sizeof bits);
  return bits;
}
static float bits_float(uint32_t bits) {
  float v;
  std::memcpy(&v,&bits,sizeof v);
  return v;
}
// Initializer ONLY: reference.h's double literals select the CUDA dtype's
// direct double assignment. Integer rounding prevents an extra float round.
static uint16_t encode_initial(double value, Dtype dtype) {
  uint64_t bits;
  std::memcpy(&bits,&value,sizeof bits);
  const uint16_t sign=(bits>>48)&0x8000;
  uint64_t mantissa=bits&0xfffffffffffffULL;
  const int exponent=int((bits>>52)&2047);
  const int mbits=dtype==Half ? 10 : 7, bias=dtype==Half ? 15 : 127;
  const int inf_exp=dtype==Half ? 31 : 255;
  if (exponent==2047)
    return uint16_t(sign|(inf_exp<<mbits)|(mantissa ? 1<<(mbits-1) : 0));
  const int e=exponent-1023+bias;
  if (e>=inf_exp) return uint16_t(sign|(inf_exp<<mbits));
  int shift=52-mbits;
  uint64_t result;
  if (e<=0) {
    if (e < -mbits) return sign;
    mantissa|=1ULL<<52;
    shift+=1-e;
    result=mantissa>>shift;
  } else result=(uint64_t(e)<<mbits)|(mantissa>>shift);
  const uint64_t remainder=mantissa&((1ULL<<shift)-1), midpoint=1ULL<<(shift-1);
  if (remainder>midpoint || (remainder==midpoint && (result&1))) ++result;
  return uint16_t(sign|result);
}
// IEEE binary16/bfloat16 round-to-nearest, ties-to-even. Half conversion
// adapted from the read-only hadamard-serial/half.h helper into this owner.
static uint16_t encode(float value, Dtype dtype) {
  const uint32_t bits=float_bits(value);
  if (dtype==BFloat16) {
    if ((bits&0x7fffffff)>0x7f800000) return uint16_t((bits>>16)|0x40);
    return uint16_t((bits+0x7fff+((bits>>16)&1))>>16);
  }
  const uint16_t sign=(bits>>16)&0x8000;
  uint32_t mantissa=bits&0x7fffff;
  const int exponent=int((bits>>23)&255);
  if (exponent==255) return sign|(mantissa ? 0x7e00 : 0x7c00);
  const int e=exponent-127+15;
  if (e>=31) return sign|0x7c00;
  if (e<=0) {
    if (e < -10) return sign;
    mantissa|=0x800000;
    const int shift=14-e;
    uint32_t result=mantissa>>shift;
    const uint32_t remainder=mantissa&((uint32_t(1)<<shift)-1);
    const uint32_t midpoint=uint32_t(1)<<(shift-1);
    if (remainder>midpoint || (remainder==midpoint && (result&1))) ++result;
    return uint16_t(sign|result);
  }
  uint32_t result=(uint32_t(e)<<10)|(mantissa>>13);
  const uint32_t remainder=mantissa&8191;
  if (remainder>4096 || (remainder==4096 && (result&1))) ++result;
  return uint16_t(sign|result);
}
static float decode(uint16_t value, Dtype dtype) {
  if (dtype==BFloat16) return bits_float(uint32_t(value)<<16);
  const uint32_t sign=uint32_t(value&0x8000)<<16;
  int e=(value>>10)&31;
  uint32_t m=value&1023;
  if (e==31) return bits_float(sign|0x7f800000|(m<<13));
  if (e==0) {
    if (m==0) return bits_float(sign);
    e=1;
    while (!(m&1024)) { m<<=1; --e; }
    m&=1023;
  }
  return bits_float(sign|(uint32_t(e+112)<<23)|(m<<13));
}
#endif
