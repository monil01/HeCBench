#pragma once
// Modified: defined uint32 bit semantics and ordinary TEA round API; source GPLv3 LICENSE.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <stdexcept>
typedef float r32;
typedef double r64;
typedef int i32;

typedef struct __attribute__((__aligned__(16)))
{
  float x;
  float y;
  float z;
  float w;
} float4;

typedef struct __attribute__((__aligned__(16)))
{
  float x;
  float y;
  float z;
} float3;

typedef struct __attribute__((__aligned__(8)))
{
  int x;
  int y;
} int2;

inline float minimum_image( float dr, float p )
{
  float p_half = p * 0.5f;
  return dr + ( dr > -p_half ? ( dr < p_half ? 0.f : -p ) : p );
}

#define _LN_2           6.9314718055994528623E-1
#define _2_TO_MINUS_31  4.6566128730773925781E-10
#define _2_TO_MINUS_32  2.3283064365386962891E-10
#define _TEA_K0      0xA341316C
#define _TEA_K1      0xC8013EA4
#define _TEA_K2      0xAD90777D
#define _TEA_K3      0x7E95761E
#define _TEA_DT      0x9E3779B9

inline float bound( float x, float lower, float upper )
{
  return fmaxf( lower, fminf( x, upper ) );
}

inline int wlcpow_signed_word(uint32_t bits){int value;std::memcpy(&value,&bits,4);return value;}
inline int wlcpow_velocity_key(float value){int bits;std::memcpy(&bits,&value,4);return bits;}
inline void tea_core(int rounds,uint32_t &v0,uint32_t &v1,uint32_t sum=0){
  if(rounds<0)throw std::invalid_argument("Negative TEA rounds");
  for(int round=0;round<rounds;++round){
    sum += _TEA_DT;
    v0 += ((v1<<4)+_TEA_K0)^(v1+sum)^((v1>>5)+_TEA_K1);
    v1 += ((v0<<4)+_TEA_K2)^(v0+sum)^((v0>>5)+_TEA_K3);
  }
}
inline float gaussian_TEA_fast(int rounds,bool pred,int u,int v){
  uint32_t v0=pred?u:v,v1=!pred?u:v;tea_core(rounds,v0,v1);
  float f=sinf(M_PI*wlcpow_signed_word(v0)*float(_2_TO_MINUS_31));
  float r=sqrtf(-2.0f*float(_LN_2)*log2f(v1*float(_2_TO_MINUS_32)));
  return bound(r*f,-4.0f,4.0f);
}
static_assert(sizeof(r32)==4&&sizeof(r64)==8&&sizeof(i32)==4&&sizeof(uint32_t)==4,"Original32/64bit WLCPOW precision required");
static_assert(sizeof(float4)==16&&sizeof(float3)==16&&sizeof(int2)==8,"Original aligned source layout required");
