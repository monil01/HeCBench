#ifndef FMA_LOW_PRECISION_H
#define FMA_LOW_PRECISION_H
#include <cstdint>
#include <cstring>
struct Half {
  _Float16 value;
  Half() : value(0) {}
  Half(int v) : value(v) {}
  Half(float v) : value(v) {}
  Half(double v) : value(v) {}
  operator float() const { return static_cast<float>(value); }
  Half &operator+=(Half b) { value=static_cast<_Float16>(float(*this)+float(b));return *this; }
};
inline Half operator+(Half a,Half b) {a+=b;return a;}
inline Half operator*(Half a,Half b) {return Half(float(a)*float(b));}

// Packed BF16, with RN-even conversion after every scalar operation.
// Binary64 represents every BF16 product exactly, including small products
// that would suffer double rounding through a binary32 subnormal temporary.
struct BFloat16 {
  uint16_t bits;
  static uint64_t rounded(uint64_t significand,unsigned shift) {
    uint64_t q=significand>>shift;
    uint64_t tail=significand&((uint64_t(1)<<shift)-1),halfway=uint64_t(1)<<(shift-1);
    return q+(tail>halfway||(tail==halfway&&(q&1)));
  }
  static uint16_t encode(double value) {
    uint64_t raw;std::memcpy(&raw,&value,sizeof(raw));
    uint16_t sign=uint16_t((raw>>48)&0x8000);
    unsigned exponent=unsigned((raw>>52)&0x7ff);
    uint64_t fraction=raw&((uint64_t(1)<<52)-1);
    if(exponent==0x7ff)return sign|(fraction?0x7fc0:0x7f80);
    if(exponent==0)return sign;
    int e=int(exponent)-1023;uint64_t significand=fraction|(uint64_t(1)<<52);
    if(e>127)return sign|0x7f80;
    if(e< -134)return sign;
    if(e< -126)return sign|uint16_t(rounded(significand,unsigned(-81-e)));
    uint64_t q=rounded(significand,45);
    if(q==256){q=128;++e;}
    if(e>127)return sign|0x7f80;
    return sign|uint16_t((e+127)<<7)|uint16_t(q-128);
  }
  BFloat16():bits(0){}
  BFloat16(int v):bits(encode(v)){}
  BFloat16(float v):bits(encode(v)){}
  BFloat16(double v):bits(encode(v)){}
  operator float() const {
    uint32_t raw=uint32_t(bits)<<16;float result;std::memcpy(&result,&raw,sizeof(result));return result;
  }
  BFloat16 &operator+=(BFloat16 b){bits=encode(double(float(*this))+double(float(b)));return *this;}
};
inline BFloat16 operator+(BFloat16 a,BFloat16 b){a+=b;return a;}
inline BFloat16 operator*(BFloat16 a,BFloat16 b){return BFloat16(double(float(a))*double(float(b)));}
static_assert(sizeof(Half)==2&&sizeof(BFloat16)==2,"FP16/BF16 require 16-bit storage");
#endif
