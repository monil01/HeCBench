#ifndef PHMM_STATE_IO_H
#define PHMM_STATE_IO_H
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include "constants_types.h"
inline bool phmm_save(unsigned phase,unsigned repeat,unsigned current,
    const void *a,const void *b,const void *emission,const void *transition,
    const void *like,const void *start) {
  const char *dir=std::getenv("PHMM_STATE_DIR");if(!dir||!*dir)return true;
  char path[4096];int len=std::snprintf(path,sizeof(path),"%s/state-%u.bin",dir,phase);
  if(len<0||len>=(int)sizeof(path))return false;
  FILE *f=std::fopen(path,"wb");if(!f){std::perror(path);return false;}
  uint32_t header[10]={0x50484d31,1,phase,repeat,x_dim,y_dim,batch,states,8,current};
  size_t matrix=(size_t)(x_dim+1)*sizeof(fArray);
  const void *fields[6]={a,b,emission,transition,like,start};
  const size_t bytes[6]={matrix,matrix,matrix,(x_dim+1)*sizeof(tArray),2*sizeof(lArray),batch*sizeof(sArray)};
  bool ok=std::fwrite(header,sizeof(header),1,f)==1;
  for(int i=0;i<6;++i)ok=(std::fwrite(fields[i],1,bytes[i],f)==bytes[i])&&ok;
  ok=(std::fclose(f)==0)&&ok;return ok;
}
#endif
