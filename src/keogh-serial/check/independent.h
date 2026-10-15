#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>

inline void require(bool ok,const char *why) {
  if(!ok) { std::fprintf(stderr,"Independent FAIL: %s\n",why); std::exit(1); }
}
struct OracleRng {
  uint32_t words[31]; int front=3,rear=0;
  explicit OracleRng(unsigned seed) {
    words[0]=seed?seed:1;
    for(int i=1;i<31;++i) words[i]=static_cast<uint32_t>(16807LL*words[i-1]%2147483647);
    for(int i=0;i<310;++i) next();
  }
  unsigned next() {
    uint32_t sum=words[front]+words[rear]; words[front]=sum;
    if(++front==31) front=0;
    if(++rear==31) rear=0;
    return (sum>>1)&0x7FFFFFFFu;
  }
};
inline uint32_t floatBits(float f) { uint32_t u; std::memcpy(&u,&f,4); return u; }
// Independent bit construction for source (float)rand()/(float)RAND_MAX.
// RAND_MAX=2^31-1 rounds UP to2^31; do NOT incorrectly use exact raw/RAND_MAX.
inline uint32_t normalizedBits(uint32_t raw) {
  if(!raw) return 0;
  int p=0; for(uint32_t v=raw;v>>=1;) ++p;
  uint32_t significand;
  if(p<=23) significand=raw<<(23-p);
  else {
    int shift=p-23; significand=raw>>shift;
    uint32_t remainder=raw&((1u<<shift)-1),half=1u<<(shift-1);
    if(remainder>half || (remainder==half && (significand&1))) ++significand;
    if(significand==(1u<<24)) { significand>>=1; ++p; }
  }
  return static_cast<uint32_t>(p-31+127)<<23 | (significand&0x7FFFFFu);
}
struct MathematicalCost { long double truth,errorBound; };
// Re-derived real double-hinge distance, not the production float loop.
// For ordered bounds this equals squared distance to an interval. Inverted
// bounds intentionally retain BOTH hinges, as prescribed by actual source.
inline MathematicalCost mathematicalCost(const float *subject,float avg,float scale,
                                        const float *lower,const float *upper,int m) {
  const long double u=0x1p-24L,gamma3=3*u/(1-3*u);
  const long double magnitude=std::fabs(static_cast<long double>(scale));
  const long double sign=scale<0?-1.0L:1.0L;
  long double numerator=0,stageError=0;
  for(int i=0;i<m;++i) {
    // Independently clear the common denominator: evaluate positive residual
    // NUMERATORS and divide total quadratic once, rather than reproducing the
    // production normalized-per-term FP32 arithmetic/order.
    long double delta=sign*(static_cast<long double>(subject[i])-avg);
    long double a=std::max(0.0L,delta-magnitude*upper[i]);
    long double b=std::max(0.0L,magnitude*lower[i]-delta);
    numerator+=a*a+b*b;
    long double ea=gamma3*(std::fabs(delta)+magnitude*std::fabs(static_cast<long double>(upper[i])))+magnitude*0x1p-147L;
    long double eb=gamma3*(std::fabs(delta)+magnitude*std::fabs(static_cast<long double>(lower[i])))+magnitude*0x1p-147L;
    stageError+=(2*a+ea)*ea+(2*b+eb)*eb+u*((a+ea)*(a+ea)+(b+eb)*(b+eb));
  }
  long double k=static_cast<long double>(m)+3;
  long double gamma=k*u/(1-k*u);
  stageError+=64*std::numeric_limits<long double>::epsilon()*k*(numerator+stageError);
  // This is a forward-rounding theorem, NOT a changed native tolerance.
  long double denominator=magnitude*magnitude;
  return {numerator/denominator,(stageError+gamma*(numerator+stageError))/denominator+k*0x1p-147L};
}
