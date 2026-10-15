#ifndef BSEARCH_SERIAL_STATE_IO_H
#define BSEARCH_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
static bool bsearch_save(unsigned phase,size_t aSize,size_t zSize,unsigned repeat,size_t width,const void *a,const void *z,const size_t *r) {
  const char *dir=std::getenv("BSEARCH_STATE_DIR");if(!dir||!*dir)return true;
  char path[4096];int len=std::snprintf(path,sizeof path,"%s/state-%u.bin",dir,phase);
  if(len<0||len>=(int)sizeof path)return false;
  FILE *f=std::fopen(path,"wb");if(!f){std::perror(path);return false;}
  uint64_t h[8]={0x42533131,1,phase,aSize,zSize,repeat,width,sizeof(size_t)};
  bool ok=std::fwrite(h,sizeof h,1,f)==1;
  if(!phase) {
    ok=(std::fwrite(a,width,aSize,f)==aSize)&&ok;
    ok=(std::fwrite(z,width,zSize,f)==zSize)&&ok;
  } else ok=(std::fwrite(r,sizeof(size_t),zSize,f)==zSize)&&ok;
  return (std::fclose(f)==0)&&ok;
}
#endif
