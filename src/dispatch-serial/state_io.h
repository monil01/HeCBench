#ifndef DISPATCH_SERIAL_STATE_IO_H
#define DISPATCH_SERIAL_STATE_IO_H
#include "stats.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
inline bool dispatch_state(const std::array<float,TOTAL_RUN_COUNT>& values,
                           TimingStats stats,unsigned stage,unsigned batch){
  const char* dir=std::getenv("DISPATCH_STATE_DIR");if(!dir)return true;
  char path[4096];int len=std::snprintf(path,sizeof(path),"%s/stage%u.bin",dir,stage);
  if(len<0||std::size_t(len)>=sizeof(path))return false;
  FILE* f=std::fopen(path,"wb");if(!f){std::perror("dispatch capture open");return false;}
  std::uint32_t h[6]={0x44535031,1,stage,WARMUP_RUN_COUNT,TIMING_RUN_COUNT,batch};
  float recorded[2]={stats.mean_us,stats.stddev_us};
  bool ok=std::fwrite(h,sizeof(h),1,f)==1&&
    std::fwrite(values.data(),sizeof(float),values.size(),f)==values.size()&&
    std::fwrite(recorded,sizeof(recorded),1,f)==1;
  if(std::fclose(f))ok=false;
  if(!ok)std::fprintf(stderr,"dispatch capture write failed\n");
  return ok;
}
#endif
