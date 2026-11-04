#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sstream>
#include <random>
#include "utils.h"
// Actual persistent state ONLY, OUTSIDE original native timer. No extra RNGdraws.
static void wlcpow_dump(unsigned phase,unsigned repeat,int n,int padding,float3 period,
 const float4 *coords,const float4 *vel,const int *nbond,const int2 *bonds,
 const double *rest,const float *r0,const float *temp,const float *mu,const float *q,
 const float *gc,const float *gt,const float *sc,const float *st,
 const double *fx,const double *fy,const double *fz,const std::mt19937 &g,
 const std::uniform_real_distribution<double>&d64,const std::uniform_real_distribution<float>&d32,
 const std::uniform_int_distribution<int>&di){
  const char*prefix=std::getenv("WLCPOW_STATE_DUMP");if(!prefix)return;
  std::string base=std::string(prefix)+"."+std::to_string(phase);
  FILE*f=std::fopen((base+".state").c_str(),"wb");if(!f)throw std::runtime_error("Cannot open WLCPOW state");
  uint64_t h[8]={phase,repeat,19937,uint64_t(n),uint64_t(padding),32,uint64_t((n+127)/128),128};
  float p[3]={period.x,period.y,period.z};size_t nodes=size_t(n)+1,edges=2*size_t(n)+1;
  bool ok=std::fwrite(h,sizeof(h),1,f)==1&&std::fwrite(p,sizeof(p),1,f)==1;
  ok=ok&&std::fwrite(coords,sizeof(float4),nodes,f)==nodes&&std::fwrite(vel,sizeof(float4),nodes,f)==nodes;
  ok=ok&&std::fwrite(nbond,4,nodes,f)==nodes&&std::fwrite(bonds,sizeof(int2),edges,f)==edges;
  ok=ok&&std::fwrite(rest,8,edges,f)==edges;
  const float *params[8]={r0,temp,mu,q,gc,gt,sc,st};
  for(const float*a:params)ok=ok&&std::fwrite(a,4,nodes,f)==nodes;
  ok=ok&&std::fwrite(fx,8,nodes,f)==nodes&&std::fwrite(fy,8,nodes,f)==nodes&&std::fwrite(fz,8,nodes,f)==nodes;
  int closed=std::fclose(f);if(!ok||closed)throw std::runtime_error("WLCPOW state write failure");
  std::ostringstream rng;rng<<g<<'\n'<<d64<<'\n'<<d32<<'\n'<<di<<'\n';std::string data=rng.str();
  f=std::fopen((base+".rng").c_str(),"wb");if(!f)throw std::runtime_error("Cannot open WLCPOW RNG state");
  ok=std::fwrite(data.data(),1,data.size(),f)==data.size();closed=std::fclose(f);if(!ok||closed)throw std::runtime_error("WLCPOW RNG state write failure");
}
