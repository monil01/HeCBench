#ifndef CHANNEL_SUM_CAPTURE_H
#define CHANNEL_SUM_CAPTURE_H
#include <cstdio>
#include <cstdint>
inline bool capture_path(char* path,size_t cap,const char* dir,int N,int C,const char* suffix) {
  int size=std::snprintf(path,cap,"%s/N%d-C%d.%s",dir,N,C,suffix);
  return size>=0 && size_t(size)<cap;
}
inline bool capture_input(const char* dir,int N,int C,int W,int H,int repeat,const int* x,int numel) {
  char path[4096];if(!capture_path(path,sizeof path,dir,N,C,"input"))return false;
  FILE* f=std::fopen(path,"wb");if(!f){std::perror(path);return false;}
  uint32_t header[]={UINT32_C(0x31495343),uint32_t(N),uint32_t(C),uint32_t(W),uint32_t(H),uint32_t(repeat),uint32_t(numel)};
  bool ok=std::fwrite(header,sizeof header,1,f)==1;
  unsigned char bytes[65536];
  for(int offset=0;ok && offset<numel;) {
    int count=numel-offset;if(count>65536)count=65536;
    for(int i=0;i<count;++i) {
      int value=x[offset+i];if(value<0 || value>255){ok=false;break;}
      bytes[i]=static_cast<unsigned char>(value);
    }
    if(ok)ok=std::fwrite(bytes,size_t(count),1,f)==1;
    offset+=count;
  }
  if(std::fclose(f)!=0)ok=false;
  return ok;
}
inline bool capture_output(const char* dir,int N,int C,int W,int H,int repeat,const char* layout,const int* sum,const int* sq) {
  char path[4096];if(!capture_path(path,sizeof path,dir,N,C,layout))return false;
  FILE* f=std::fopen(path,"wb");if(!f){std::perror(path);return false;}
  uint32_t h[]={UINT32_C(0x314f5343),uint32_t(N),uint32_t(C),uint32_t(W),uint32_t(H),uint32_t(repeat)};
  bool ok=std::fwrite(h,sizeof h,1,f)==1 && std::fwrite(sum,sizeof(int)*C,1,f)==1 && std::fwrite(sq,sizeof(int)*C,1,f)==1;
  if(std::fclose(f)!=0)ok=false;
  return ok;
}
#endif
