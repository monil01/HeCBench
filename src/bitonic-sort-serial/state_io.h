#ifndef BITONIC_SORT_SERIAL_STATE_IO_H
#define BITONIC_SORT_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
inline bool bitonic_state(const int* data,int exponent,int seed,unsigned phase){
  const char* dir=std::getenv("BITONIC_STATE_DIR");if(!dir)return true;
  char path[4096];int len=std::snprintf(path,sizeof(path),"%s/phase%u.bin",dir,phase);
  if(len<0||std::size_t(len)>=sizeof(path))return false;
  FILE* f=std::fopen(path,"wb");if(!f){std::perror("bitonic state open");return false;}
  std::uint32_t n=1U<<exponent;
  std::uint32_t h[6]={0x42545331,1,(unsigned)exponent,(unsigned)seed,phase,n};
  bool ok=std::fwrite(h,sizeof(h),1,f)==1&&std::fwrite(data,sizeof(int),n,f)==n;
  if(std::fclose(f))ok=false;
  if(!ok)std::fprintf(stderr,"bitonic state write failed\n");
  return ok;
}
#endif
