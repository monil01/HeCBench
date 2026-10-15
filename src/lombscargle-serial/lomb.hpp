#pragma once
#include <cstdint>
struct Config{uint32_t nx,nf,repeat;float y_dot;};
struct State{float xc,xs,cc,ss,cs,tau,c_tau,s_tau,value;};
static_assert(sizeof(State)==36,"nine source FP32 fields");
struct Work{uint64_t calls=0,blocks=0,lanes=0,active=0,pairs=0,trig=0;};
struct Header{uint32_t magic,version;Config config;};
struct OracleStats{double max_math=0,max_condition=0;uint64_t frequencies=0,pairs=0;};
extern Work work;
void lombscargle_kernel(int,int,const float*,const float*,const float*,float*,float,State*);
bool native_verify(const float*,const float*,int);
State* observe_begin(Config,const float*,const float*,const float*);
void observe_call(const float*,unsigned);
void observe_end(const float*,bool);
extern int64_t observer_ns;
