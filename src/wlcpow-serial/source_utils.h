#pragma once
#include "utils.h"
// Separate original OMP helper formulas; source GPLv3 LICENSE. Defined bit casts
// replace source aliasing/implementation-defined signed-word conversions only.
inline float SourceMinimum( float dr, float p )
{
  float p_half = p * 0.5f;
  return dr + ( dr > -p_half ? ( dr < p_half ? 0.f : -p ) : p );
}

#define SOURCE_LN_2           6.9314718055994528623E-1
#define SOURCE_2_TO_MINUS_31  4.6566128730773925781E-10
#define SOURCE_2_TO_MINUS_32  2.3283064365386962891E-10
#define SOURCE_TEA_K0      0xA341316C
#define SOURCE_TEA_K1      0xC8013EA4
#define SOURCE_TEA_K2      0xAD90777D
#define SOURCE_TEA_K3      0x7E95761E
#define SOURCE_TEA_DT      0x9E3779B9

inline float SourceBound( float x, float lower, float upper )
{
  return fmaxf( lower, fminf( x, upper ) );
}

inline int SourceKey(float x){int i;std::memcpy(&i,&x,4);return i;}
inline int SourceSigned(uint32_t x){int i;std::memcpy(&i,&x,4);return i;}
inline void SourceTea(int rounds,uint32_t &v0,uint32_t &v1){
  uint32_t sum=0;
  for(int j=0;j<rounds;++j){
    sum+=SOURCE_TEA_DT;
    v0+=((v1<<4)+SOURCE_TEA_K0)^(v1+sum)^((v1>>5)+SOURCE_TEA_K1);
    v1+=((v0<<4)+SOURCE_TEA_K2)^(v0+sum)^((v0>>5)+SOURCE_TEA_K3);
  }
}
inline float SourceGaussian(int rounds,bool pred,int u,int v){
  uint32_t v0=pred?u:v,v1=!pred?u:v;SourceTea(rounds,v0,v1);
  float f=sinf(M_PI*SourceSigned(v0)*float(SOURCE_2_TO_MINUS_31));
  float r=sqrtf(-2.0f*float(SOURCE_LN_2)*log2f(v1*float(SOURCE_2_TO_MINUS_32)));
  return SourceBound(r*f,-4.0f,4.0f);
}
