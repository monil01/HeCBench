#ifndef WALLACE_STATE_IO_H
#define WALLACE_STATE_IO_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static inline void *wallace_alloc(size_t n) {
  void*p=malloc(n);if(!p){perror("Wallace allocation");exit(1);}return p;
}
static inline void wallace_write(FILE*f,const void*p,size_t width,size_t n) {
  if(n&&fwrite(p,width,n,f)!=n){fprintf(stderr,"Wallace state write failed\n");exit(1);}
}
// Called only OUTSIDE all original timed kernel intervals. Header includes
// actual host KISS/BM state and m_seed, not fabricated persistent kernel seeds
// (original m_seed/t_seed is local and resets each call).
static inline void wallace_dump(unsigned phase,unsigned repeat,unsigned seed,
 const float *pool,const float *output,const float *scales,
 const float *refpool,const float *refoutput) {
  const char*prefix=getenv("WALLACE_STATE_DUMP");if(!prefix)return;
  char path[4096];int n=snprintf(path,sizeof(path),"%s.%u.state",prefix,phase);
  if(n<0||(size_t)n>=sizeof(path)){fprintf(stderr,"Wallace state path too long\n");exit(1);}
  FILE*f=fopen(path,"wb");if(!f){perror("Wallace state");exit(1);}
  uint64_t h[8]={phase,repeat,seed,WALLACE_NUM_BLOCKS,WALLACE_NUM_THREADS,
    WALLACE_TOTAL_POOL_SIZE,WALLACE_OUTPUT_SIZE,WALLACE_CHI2_COUNT};
  uint32_t host[5]={wallace_kiss_z,wallace_kiss_w,wallace_kiss_jsr,
    wallace_kiss_jcong,(uint32_t)wallace_normal_cached};
  wallace_write(f,h,sizeof(uint64_t),8);wallace_write(f,host,sizeof(uint32_t),5);
  wallace_write(f,&wallace_normal_cn,sizeof(double),1);
  wallace_write(f,pool,sizeof(float),WALLACE_TOTAL_POOL_SIZE);
  wallace_write(f,scales,sizeof(float),WALLACE_CHI2_COUNT);
  if(phase){wallace_write(f,output,sizeof(float),WALLACE_OUTPUT_SIZE);}
  if(phase==1){
    wallace_write(f,refpool,sizeof(float),WALLACE_TOTAL_POOL_SIZE);
    wallace_write(f,refoutput,sizeof(float),WALLACE_OUTPUT_SIZE);
  }
  if(fclose(f)){perror("Wallace state close");exit(1);}
}
#endif
