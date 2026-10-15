#ifndef SOFTMAX_BASIC_SERIAL_STATE_IO_H
#define SOFTMAX_BASIC_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
inline bool softmax_state(const float* input,const float* output,const float* reference,int rows,int cols,int repeat){
  const char* path=std::getenv("SOFTMAX_STATE_FILE");if(!path)return true;
  FILE* f=std::fopen(path,"wb");if(!f){std::perror("softmax capture open");return false;}
  std::uint32_t h[6]={0x534d4231,1,(unsigned)rows,(unsigned)cols,(unsigned)repeat,4};
  bool ok=std::fwrite(h,sizeof(h),1,f)==1;
  std::size_t n=std::size_t(rows)*cols;
  const float* fields[3]={input,output,reference};
  for(int k=0;k<3&&ok;++k)ok=std::fwrite(fields[k],sizeof(float),n,f)==n;
  if(std::fclose(f))ok=false;
  if(!ok)std::fprintf(stderr,"softmax capture write failed\n");
  return ok;
}
#endif
