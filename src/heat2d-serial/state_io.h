#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>
#include <stdexcept>
// Optional exact persistent arrays/actual random draws, outside native timer.
inline void heat2d_dump(unsigned phase,int nx,int ny,int steps,float delta,float norm,
 const std::vector<int>&draws,const float*initial,const float*host,const float*hostprev,
 const float*actual,const float*actualprev){
  const char*prefix=std::getenv("HEAT2D_STATE_DUMP");if(!prefix)return;
  std::string name=std::string(prefix)+"."+std::to_string(phase)+".state";
  FILE*f=std::fopen(name.c_str(),"wb");if(!f)throw std::runtime_error("Cannot open Heat2D state");
  uint64_t header[8]={0x484541543244ULL,phase,uint64_t(nx),uint64_t(ny),uint64_t(steps),draws.size(),123,32};
  float coefficients[2]={delta,norm};size_t count=size_t(nx)*ny;
  bool ok=std::fwrite(header,sizeof(header),1,f)==1&&std::fwrite(coefficients,sizeof(coefficients),1,f)==1;
  ok=ok&&std::fwrite(draws.data(),sizeof(int),draws.size(),f)==draws.size();
  ok=ok&&std::fwrite(initial,sizeof(float),count,f)==count;
  if(phase)for(const float*p:{host,hostprev,actual,actualprev})ok=ok&&std::fwrite(p,sizeof(float),count,f)==count;
  int close_status=std::fclose(f);if(!ok||close_status)throw std::runtime_error("Heat2D state write failure");
}
