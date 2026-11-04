#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

inline void require(bool ok,const char *why) {
  if(!ok) { std::fprintf(stderr,"Independent FAIL: %s\n",why); std::exit(1); }
}
inline uint32_t bits(float x) { uint32_t b; std::memcpy(&b,&x,4); return b; }
inline float fromBits(uint32_t b) { float x; std::memcpy(&x,&b,4); return x; }
struct Rng {
  uint32_t state[31]; int f=3,r=0;
  explicit Rng(unsigned seed) {
    state[0]=seed?seed:1;
    for(int i=1;i<31;++i) state[i]=static_cast<uint32_t>(16807LL*state[i-1]%2147483647);
    for(int i=0;i<310;++i) next();
  }
  unsigned next() {
    uint32_t sum=state[f]+state[r]; state[f]=sum;
    if(++f==31) f=0;
    if(++r==31) r=0;
    return (sum>>1)&0x7FFFFFFFu;
  }
};
// Independent integer-to-IEEE rounding; source RAND_MAX rounds to2^31.
inline float unit(unsigned raw) {
  if(!raw) return 0;
  int p=0; for(unsigned v=raw;v>>=1;) ++p;
  unsigned sig;
  if(p<=23) sig=raw<<(23-p);
  else {
    int shift=p-23; sig=raw>>shift;
    unsigned rem=raw&((1u<<shift)-1),half=1u<<(shift-1);
    if(rem>half || (rem==half && (sig&1))) ++sig;
    if(sig==(1u<<24)) { sig>>=1; ++p; }
  }
  return fromBits(static_cast<uint32_t>(p-31+127)<<23 | (sig&0x7FFFFFu));
}
inline float round32(double x) { return static_cast<float>(x); }
struct State32 { float v,r,spike; };
// Exact-operation prescribed-FP32 interpreter: source-fidelity tier only,
// explicitly NOT claimed as the genuinely independent real-math oracle.
// Uses wide primitive operations + separate binary32 rounding and wide expm1,
// never calls production/reference/expm1f. No production state is reused.
struct Prescribed32 {
  float dt,tauRef,coefficient,inverse,negativeInverse;
  Prescribed32(float h,float rc,float ref):dt(h),tauRef(ref) {
    float arg=round32(-static_cast<double>(h)/rc);
    coefficient=static_cast<float>(-std::expm1(static_cast<long double>(arg)));
    inverse=round32(1.0/h); negativeInverse=round32(-1.0/h);
  }
  static float current(float bias,float gain,float encode) {
    return round32(static_cast<double>(bias)+round32(static_cast<double>(gain)*encode));
  }
  State32 advance(State32 old,float current) const {
    float delta=round32(static_cast<double>(coefficient)*round32(static_cast<double>(current)-old.v));
    float pre=round32(static_cast<double>(old.v)+delta);
    if(std::isnan(pre) || pre<0) pre=0; // source fmax(NaN,0) behavior
    float clock=round32(static_cast<double>(old.r)-dt);
    float gate=round32(static_cast<double>(clock)*negativeInverse);
    gate=round32(static_cast<double>(gate)+1);
    gate=std::isnan(gate)?1:std::max(0.f,std::min(1.f,gate));
    float v=round32(static_cast<double>(pre)*gate);
    if(v<=1 || std::isnan(v)) return {v,clock,0};
    float over=round32(static_cast<double>(v)-1);
    float fraction=round32(static_cast<double>(over)/delta);
    float remain=round32(1.0-static_cast<double>(fraction));
    float correction=round32(static_cast<double>(dt)*remain);
    return {0,round32(static_cast<double>(tauRef)+correction),inverse};
  }
};
struct RealState { long double v,r; bool spike; };
// Independent analytic flow: J+(v-J) exp(-h/tau), then piecewise refractory
// gate and event-time interpolation. Different arithmetic and representation;
// describes exact-real source MODEL, not a new production solver/tolerance.
struct RealModel {
  long double dt,tauRef,q;
  RealModel(float h,float rc,float ref):dt(h),tauRef(ref),q(std::exp(-static_cast<long double>(h)/rc)) {}
  RealState advance(RealState old,long double current) const {
    long double flow=current+(old.v-current)*q;
    long double gate=std::max(0.0L,std::min(1.0L,2-old.r/dt));
    long double v=std::max(0.0L,flow)*gate;
    long double clock=old.r-dt;
    if(v<=1) return {v,clock,false};
    long double delta=(1-q)*(current-old.v);
    return {0,tauRef+dt*(1-(v-1)/delta),true};
  }
};
