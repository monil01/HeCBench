// CPU projection of cuRAND10.3.9.90 XORWOW(123,row,0), HOST normal branch.
// Integer recurrence/seed mix and cached Box-Muller are the declared API target.
// No historical GPU transcendental, FMA, or binary-layout identity is claimed.
#ifndef GIBBS_XORWOW_H
#define GIBBS_XORWOW_H
#include <array>
#include <cstdint>
#include <cmath>
#include <vector>
namespace gibbs_rng {
using Words=std::array<uint32_t,5>;
using Matrix=std::array<Words,160>;
inline void transition(Words&v){
 uint32_t t=v[0]^(v[0]>>2);v[0]=v[1];v[1]=v[2];v[2]=v[3];v[3]=v[4];
 v[4]=(v[4]^(v[4]<<4))^(t^(t<<1));
}
inline Words apply(const Matrix&m,const Words&v){
 Words result{};
 for(unsigned word=0;word<5;++word)for(unsigned bit=0;bit<32;++bit)
  if(v[word]&(uint32_t(1)<<bit))for(unsigned k=0;k<5;++k)result[k]^=m[word*32+bit][k];
 return result;
}
inline const Matrix& subsequence_jump(){
 static const Matrix jump=[](){
  Matrix m{};
  for(unsigned bit=0;bit<160;++bit){m[bit][bit/32]=uint32_t(1)<<(bit%32);transition(m[bit]);}
  // T starts at the one-word transition.67 squarings give T^(2^67).
  for(unsigned i=0;i<67;++i){Matrix squared{};for(unsigned bit=0;bit<160;++bit)squared[bit]=gibbs_rng::apply(m,m[bit]);m=squared;}
  return m;
 }();return jump;
}
struct State {
 uint32_t d=0;Words v{};
 int boxmuller_flag=0,boxmuller_flag_double=0;
 float boxmuller_extra=0;double boxmuller_extra_double=0;
 uint32_t word(){transition(v);d+=362437u;return v[4]+d;}
 float uniform(){const float q=2.3283064e-10f;return word()*q+(q/2.0f);}
 float normal(){
  if(boxmuller_flag!=1){
   uint32_t x=word(),y=word();const float q=2.3283064e-10f,a=q*6.2831855f;
   float u=x*q+(q/2),phase=y*a+(a/2),radius=sqrtf(-2.0f*logf(u));
   float first=sinf(phase),second=cosf(phase);first*=radius;second*=radius;
   boxmuller_extra=second;boxmuller_flag=1;return first;
  }
  boxmuller_flag=0;return boxmuller_extra;
 }
};
inline std::vector<State> initialize(unsigned count,uint64_t seed){
 uint32_t s0=uint32_t(seed)^0xaad26b49u,s1=uint32_t(seed>>32)^0xf7dcefddu;
 uint32_t t0=1099087573u*s0,t1=2591861531u*s1;
 State current;current.d=6615241u+t1+t0;
 current.v={123456789u+t0,362436069u^t0,521288629u+t1,88675123u^t1,5783321u+t0};
 std::vector<State> states;states.reserve(count);
 for(unsigned id=0;id<count;++id){states.push_back(current);if(id+1<count)current.v=gibbs_rng::apply(subsequence_jump(),current.v);}
 return states;
}
}
#endif
