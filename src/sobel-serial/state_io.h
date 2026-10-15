#ifndef SOBEL_SERIAL_STATE_IO_H
#define SOBEL_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
inline bool sobel_state(unsigned width,unsigned height,unsigned repeat,const uchar4* input,const uchar4* output,const uchar4* cpu,const float* outfloat,const float* cpufloat){
  const char* path=std::getenv("SOBEL_STATE_FILE");if(!path)return true;
  FILE* f=std::fopen(path,"wbx");if(!f){std::perror("Sobel state open");return false;}
  std::uint32_t n=width*height,h[6]={0x53424c31,1,width,height,repeat,n};
  bool ok=std::fwrite(h,sizeof h,1,f)==1&&std::fwrite(input,4,n,f)==n&&std::fwrite(output,4,n,f)==n&&std::fwrite(cpu,4,n,f)==n&&std::fwrite(outfloat,4,4*n,f)==4*n&&std::fwrite(cpufloat,4,4*n,f)==4*n;
  if(std::fclose(f))ok=false;
  if(!ok)std::fprintf(stderr,"Sobel state write failed\n");
  return ok;
}
#endif
