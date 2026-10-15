#ifndef ATAN2_SERIAL_STATE_IO_H
#define ATAN2_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
static bool atan2_save(unsigned n,unsigned repeat,const float *x,const float *y,
    const float *hf,const int *hi,const short *hs,const float *rf,const int *ri,const short *rs) {
  const char *dir=std::getenv("ATAN2_STATE_DIR");if(!dir||!*dir)return true;
  char path[4096];int len=std::snprintf(path,sizeof path,"%s/state.bin",dir);
  if(len<0||len>=(int)sizeof path)return false;
  FILE *f=std::fopen(path,"wb");if(!f){std::perror(path);return false;}
  uint32_t header[6]={0x41543231,1,n,repeat,4,2};
  const void *field[8]={x,y,hf,hi,hs,rf,ri,rs};
  size_t bytes[8]={4,4,4,4,2,4,4,2};
  bool ok=std::fwrite(header,sizeof header,1,f)==1;
  for(int k=0;k<8;++k)ok=(std::fwrite(field[k],bytes[k],n,f)==n)&&ok;
  return (std::fclose(f)==0)&&ok;
}
#endif
