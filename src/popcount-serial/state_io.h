#ifndef POPCOUNT_SERIAL_STATE_IO_H
#define POPCOUNT_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
inline bool popcount_state(const unsigned long* input,const int* output,int n,int repeat,int kind) {
  const char* dir=std::getenv("POPCOUNT_STATE_DIR");
  if (!dir) return true;
  char path[4096];int len=std::snprintf(path,sizeof(path),"%s/pc%d.bin",dir,kind);
  if (len<0 || std::size_t(len)>=sizeof(path)) return false;
  FILE* f=std::fopen(path,"wb");
  if (!f) { std::perror("popcount state open"); return false; }
  std::uint32_t h[5]={0x504f5031,1,(unsigned)n,(unsigned)repeat,(unsigned)kind};
  bool ok=std::fwrite(h,sizeof(h),1,f)==1;
  if (ok) ok=kind ? std::fwrite(output,sizeof(int),n,f)==std::size_t(n) :
                   std::fwrite(input,sizeof(unsigned long),n,f)==std::size_t(n);
  if (std::fclose(f)) ok=false;
  if (!ok) std::fprintf(stderr,"popcount state write failed\n");
  return ok;
}
#endif
