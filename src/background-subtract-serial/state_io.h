#ifndef BACKGROUND_SUBTRACT_STATE_IO_H
#define BACKGROUND_SUBTRACT_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
static FILE* background_file = nullptr;
inline bool background_initial(int w,int h,int merged,int repeat,
                               const unsigned char* b,const unsigned char* t) {
  const char* dir=std::getenv("BACKGROUND_SUBTRACT_STATE_DIR");
  if (!dir) return true;
  char path[4096];
  int len=std::snprintf(path,sizeof(path),"%s/merged-%d.bin",dir,merged);
  if (len<0 || std::size_t(len)>=sizeof(path)) return false;
  background_file=std::fopen(path,"wb");
  if (!background_file) { std::perror("background capture open"); return false; }
  std::uint32_t header[6]={0x42475331,1,(unsigned)w,(unsigned)h,(unsigned)merged,(unsigned)repeat};
  std::size_t n=std::size_t(w)*h;
  return std::fwrite(header,sizeof(header),1,background_file)==1 &&
         std::fwrite(b,1,n,background_file)==n && std::fwrite(t,1,n,background_file)==n;
}
inline bool background_frame(std::size_t n,int merged,int step,
  const unsigned char* x,const unsigned char* x1,const unsigned char* x2,
  const unsigned char* b,const unsigned char* t,const unsigned char* br,
  const unsigned char* tr,const unsigned char* m) {
  if (!background_file) return true;
  std::uint32_t frame=step;
  if (std::fwrite(&frame,sizeof(frame),1,background_file)!=1) return false;
  const unsigned char* fields[8]={x,x1,x2,b,t,br,tr,m};
  for (int k=0;k<(merged ? 7 : 8);++k)
    if (std::fwrite(fields[k],1,n,background_file)!=n) return false;
  return true;
}
inline bool background_close() {
  if (!background_file) return true;
  bool ok=std::fclose(background_file)==0;
  background_file=nullptr;
  if (!ok) std::perror("background capture close");
  return ok;
}
#endif
