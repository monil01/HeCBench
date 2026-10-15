#ifndef MERGE_STATE_IO_H
#define MERGE_STATE_IO_H
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static inline uint64_t state_type(const uint32_t*) {return 1;}
static inline uint64_t state_type(const float*) {return 2;}
static inline uint64_t state_type(const uint64_t*) {return 3;}
static inline uint64_t state_type(const double*) {return 4;}
// Optional actual arrays, outside source kernel timers, no production oracle.
static inline void dump_merge(uint64_t type,size_t width,const void *a,
    const void *b,const void *c,uint64_t size,const uint32_t *part,
    uint64_t blocks,uint64_t threads,uint64_t run,bool timing)
{
  const char *path=getenv("MERGE_STATE_DUMP");
  if(!path)return;
  FILE *f=fopen(path,"ab");if(!f){perror("Merge state");exit(1);}
  const uint64_t header[]={type,size,run,(uint64_t)timing,blocks,threads};
  if(fwrite(header,sizeof(uint64_t),6,f)!=6 ||
     fwrite(a,width,size,f)!=size || fwrite(b,width,size,f)!=size ||
     fwrite(c,width,size*2,f)!=size*2 ||
     fwrite(part,sizeof(uint32_t),2*(blocks+1),f)!=2*(blocks+1) || fclose(f)) {
    fprintf(stderr,"Merge state write failed\n");exit(1);
  }
}
#endif
