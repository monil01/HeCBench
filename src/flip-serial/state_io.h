#ifndef FLIP_SERIAL_STATE_IO_H
#define FLIP_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
inline bool flip_state(const void* data,std::int64_t n,unsigned width,unsigned dims,
                       unsigned side,unsigned flips,unsigned repeat,unsigned phase) {
  const char* dir=std::getenv("FLIP_STATE_DIR");if(!dir)return true;
  char path[4096];int len=std::snprintf(path,sizeof(path),"%s/w%u-p%u.bin",dir,width,phase);
  if(len<0||std::size_t(len)>=sizeof(path))return false;
  FILE* f=std::fopen(path,"wb");if(!f){std::perror("flip state open");return false;}
  std::uint32_t h[10]={0x464c5031,1,width,dims,side,flips,repeat,phase,
                       (unsigned)std::uint64_t(n),(unsigned)(std::uint64_t(n)>>32)};
  bool ok=std::fwrite(h,sizeof(h),1,f)==1;
  if(ok)ok=std::fwrite(data,width,std::size_t(n),f)==std::size_t(n);
  if(std::fclose(f))ok=false;
  if(!ok)std::fprintf(stderr,"flip capture write failed\n");
  return ok;
}
#endif
