#ifndef VMC_STATE_IO_H
#define VMC_STATE_IO_H
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
// Optional diagnostic snapshots occur only outside original timed computation.
// Native stdout and the original sampling workload do not depend on evidence.
inline bool vmc_write_state(int stage, int n, const float *x1,const float *y1,
    const float *z1,const float *x2,const float *y2,const float *z2,
    const float *psi,const float *stats,const unsigned int *rng,
    const float *sums) {
  const char *dir=std::getenv("VMC_STATE_DIR");
  if (!dir || !*dir) return true;
  char path[4096];
  int len=std::snprintf(path,sizeof(path),"%s/state-%03d.bin",dir,stage);
  if (len<0 || len>=(int)sizeof(path)) return false;
  FILE *f=std::fopen(path,"wb");
  if (!f) { std::perror(path); return false; }
  uint32_t header[4]={0x564d4331u,(uint32_t)n,(uint32_t)stage,4};
  bool ok=std::fwrite(header,sizeof(header),1,f)==1;
  const float *arrays[7]={x1,y1,z1,x2,y2,z2,psi};
  for (int k=0;k<7;++k) ok=(std::fwrite(arrays[k],sizeof(float),n,f)==(size_t)n) && ok;
  ok=(std::fwrite(stats,sizeof(float),4*(size_t)n,f)==4*(size_t)n) && ok;
  ok=(std::fwrite(rng,sizeof(unsigned int),n,f)==(size_t)n) && ok;
  const float zeros[4]={0,0,0,0};
  ok=(std::fwrite(sums?sums:zeros,sizeof(float),4,f)==4) && ok;
  ok=(std::fclose(f)==0) && ok;
  if (!ok) std::fprintf(stderr,"State snapshot write failed: %s\n",path);
  return ok;
}
#endif
