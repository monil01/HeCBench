#ifndef ZEROPOINT_MATH_ORACLE_H
#define ZEROPOINT_MATH_ORACLE_H
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
struct Math {float scale;int32_t zp;long double real_scale;int32_t real_zp;};
inline uint32_t word(float x){uint32_t w;std::memcpy(&w,&x,4);return w;}
inline float from_word(uint32_t w){float x;std::memcpy(&x,&w,4);return x;}
inline long double r32(long double x){return static_cast<float>(x);}
inline long double r64(long double x){return static_cast<double>(x);}
inline int32_t even_integer(long double x){
 long double a=std::floor(x),d=x-a;
 if(d>0.5L||(d==0.5L&&std::fmod(a,2.L)!=0))++a;
 return int32_t(a);
}
// Independent real-range model and a prescribed IEEE rounding model. Long
// double is ORACLE ONLY, never a production precision change. Each r32/r64 is
// an explicit original expression's rounding site, not a copied production call.
inline Math mathematical(float input_lo,float input_hi,int32_t qlo,int32_t qhi,bool sparse){
 long double lo=input_lo,hi=input_hi,ideal_lo=lo,ideal_hi=hi;
 int32_t width=qhi-qlo;
 if(lo<0&&hi>0&&sparse){
  const int lower=-(width/2+1),upper=width/2;
  long double a=std::fabs(lo/lower),b=std::fabs(hi/upper);
  long double wide=a>b?a:b;
  ideal_lo=wide*lower;ideal_hi=wide*upper;
  a=std::fabs(r32(lo/lower));b=std::fabs(r32(hi/upper));
  long double rounded=a>b?a:b;
  lo=r32(r64(rounded*lower));hi=r32(r64(rounded*upper));
 }
 if(lo>0)lo=0;if(hi<0)hi=0;
 if(ideal_lo>0)ideal_lo=0;if(ideal_hi<0)ideal_hi=0;
 long double scale=r32(r64(r64(hi-lo)/width));
 if(scale==0||std::isinf(float(1.0f/float(scale))))scale=r32(0.1L);
 long double left=r64(qlo-r64(lo/scale)),right=r64(qhi-r64(hi/scale));
 long double le=r64(std::abs(qlo)+std::fabs(r64(lo/scale)));
 long double re=r64(std::abs(qhi)+std::fabs(r64(hi/scale)));
 long double z=le<re?left:right;
 if(lo<0&&hi>0&&sparse)z=r64(static_cast<long double>(qlo+qhi)/2);
 int32_t zp=z<qlo?qlo:z>qhi?qhi:even_integer(z);
 long double ideal_scale=(ideal_hi-ideal_lo)/width;
 if(ideal_scale==0||std::fabs(ideal_scale)<1.L/std::numeric_limits<float>::max())ideal_scale=0.1L;
 // Exact-real endpoint selection: compare absolute contributions before adding
 // q magnitudes, so a tiny positive term is not swallowed by +127 rounding.
 long double err_delta=(std::abs(qlo)-std::abs(qhi))+(std::fabs(ideal_lo)-std::fabs(ideal_hi))/ideal_scale;
 long double iz=err_delta<0?qlo-ideal_lo/ideal_scale:qhi-ideal_hi/ideal_scale;
 if(ideal_lo<0&&ideal_hi>0&&sparse)iz=static_cast<long double>(qlo+qhi)/2;
 int32_t ideal_zp=iz<qlo?qlo:iz>qhi?qhi:even_integer(iz);
 return {float(scale),zp,ideal_scale,ideal_zp};
}
#endif
