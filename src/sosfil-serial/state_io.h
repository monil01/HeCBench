#ifndef SOSFIL_STATE_IO_H
#define SOSFIL_STATE_IO_H
#include <cstdio>
#include <cstdlib>
#include <cstdint>
// Raw observed arrays, only before/after original timed regions.
inline bool sos_save_state(unsigned width,unsigned steps,unsigned repeats,
    unsigned signals,unsigned samples,unsigned sections,unsigned zi_width,
    const void *sos,const void *zi,const void *actual,const void *warm_reference) {
  const char *dir=std::getenv("SOSFIL_STATE_DIR");if(!dir||!*dir)return true;
  char path[4096];int n=std::snprintf(path,sizeof(path),"%s/state-%u-%u.bin",dir,width,steps);
  if(n<0||n>=(int)sizeof(path))return false;
  FILE *f=std::fopen(path,"wb");if(!f){std::perror(path);return false;}
  uint32_t h[8]={0x534f5331,width,steps,repeats,signals,samples,sections,zi_width};
  bool ok=std::fwrite(h,sizeof(h),1,f)==1;
  size_t sc=sections*6,zc=(size_t)signals*sections*zi_width,xc=(size_t)signals*samples;
  ok=(std::fwrite(sos,width,sc,f)==sc)&&ok;
  ok=(std::fwrite(zi,width,zc,f)==zc)&&ok;
  ok=(std::fwrite(actual,width,xc,f)==xc)&&ok;
  ok=(std::fwrite(warm_reference,width,xc,f)==xc)&&ok;
  ok=(std::fclose(f)==0)&&ok;
  return ok;
}
#endif
