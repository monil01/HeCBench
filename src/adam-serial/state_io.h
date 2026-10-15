// Modified serial driver evidence support; outside the original timed region.
#ifndef ADAM_SERIAL_STATE_IO_H
#define ADAM_SERIAL_STATE_IO_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static bool adam_save(unsigned phase,unsigned n,unsigned steps,unsigned repeat,
                      const float *m,const float *v,const float *g,const float *p,const float *r) {
  const char *dir=getenv("ADAM_STATE_DIR");if(!dir||!*dir)return true;
  char path[4096];int length=snprintf(path,sizeof path,"%s/state-%u.bin",dir,phase);
  if(length<0||length>=(int)sizeof path)return false;
  FILE *f=fopen(path,"wb");if(!f){perror(path);return false;}
  uint32_t header[7]={0x41444131,1,phase,n,steps,repeat,0};
  const float *fields[5]={m,v,g,p,r};
  bool ok=fwrite(header,sizeof header,1,f)==1;
  for(int i=0;i<5;++i)ok=(fwrite(fields[i],sizeof(float),n,f)==n)&&ok;
  return (fclose(f)==0)&&ok;
}
#endif
