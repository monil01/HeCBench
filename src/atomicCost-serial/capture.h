#ifndef ATOMIC_COST_CAPTURE_H
#define ATOMIC_COST_CAPTURE_H
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <limits>
static_assert(sizeof(int)==4 && sizeof(float)==4 && sizeof(double)==8 &&
              std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,
              "Source types require int32 and binary32/64");
// Lossless RLE of adjacent *actual* pairs. Every actual byte is compared;
// no value is synthesized from expected math and no output is sampled.
inline bool save_pairs(FILE* file,const void* data,uint64_t n,uint32_t width) {
  if(n==0 || n%2 || (width!=4 && width!=8)) return false;
  auto bytes=static_cast<const unsigned char*>(data);
  uint64_t run=1;
  const unsigned char* first=bytes;
  const size_t pair=2*width;
  for(uint64_t i=1;i<n/2;++i) {
    const unsigned char* next=bytes+i*pair;
    if(std::memcmp(first,next,pair)==0) ++run;
    else {
      if(std::fwrite(&run,sizeof run,1,file)!=1 || std::fwrite(first,pair,1,file)!=1) return false;
      first=next;run=1;
    }
  }
  uint64_t end=0;
  return std::fwrite(&run,sizeof run,1,file)==1 && std::fwrite(first,pair,1,file)==1 &&
         std::fwrite(&end,sizeof end,1,file)==1;
}
inline bool save_capture(const char* dir,int size,int repeat,uint32_t family,
                         const void* wi,const void* wo,uint64_t n,uint32_t width) {
  char path[4096];
  int k=std::snprintf(path,sizeof path,"%s/shape-%d-family-%u.rle",dir,size,family);
  if(k<0 || size_t(k)>=sizeof path) return false;
  FILE* file=std::fopen(path,"wb");
  if(!file) {std::perror(path);return false;}
  const char magic[8]={'A','C','P','A','I','R','1',0};
  uint32_t header[]={width,uint32_t(size),uint32_t(repeat),family};
  bool ok=std::fwrite(magic,sizeof magic,1,file)==1 &&
          std::fwrite(header,sizeof header,1,file)==1 && std::fwrite(&n,sizeof n,1,file)==1 &&
          save_pairs(file,wi,n,width) && save_pairs(file,wo,n,width);
  if(std::fclose(file)!=0)ok=false;
  return ok;
}
#endif
