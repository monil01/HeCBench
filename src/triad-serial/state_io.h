#ifndef TRIAD_SERIAL_STATE_IO_H
#define TRIAD_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
inline bool triad_state(int index,int passes,int count,int tile,const float* A0,const float* B0,const float* C0,const float* A1,const float* B1,const float* C1,const float* result){
  const char* dir=std::getenv("TRIAD_STATE_DIR");if(!dir)return true;
  char path[4096];int len=std::snprintf(path,sizeof(path),"%s/case%d.bin",dir,index);
  if(len<0||std::size_t(len)>=sizeof(path))return false;
  FILE* f=std::fopen(path,"wb");if(!f){std::perror("Triad capture open");return false;}
  std::uint32_t h[7]={0x54524431,1,(unsigned)index,(unsigned)passes,(unsigned)count,(unsigned)tile,4};
  bool ok=std::fwrite(h,sizeof(h),1,f)==1;
  const float* arrays[]={A0,B0,C0,A1,B1,C1,result};
  for(const float* array:arrays)if(ok)ok=std::fwrite(array,sizeof(float),count,f)==std::size_t(count);
  if(std::fclose(f))ok=false;
  if(!ok)std::fprintf(stderr,"Triad capture write failed\n");
  return ok;
}
#endif
