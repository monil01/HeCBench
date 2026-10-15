#include "pool.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
static_assert(sizeof(float)==4,"binary32 words required");
static bool bytes(FILE *f,bool compare,const void *p,size_t n) {
  if(!compare)return std::fwrite(p,1,n,f)==n;
  unsigned char b[65536];const unsigned char *q=static_cast<const unsigned char *>(p);
  while(n) {size_t k=n<sizeof(b)?n:sizeof(b);if(std::fread(b,1,k,f)!=k||std::memcmp(b,q,k))return false;n-=k;q+=k;}
  return true;
}
static bool array(FILE *f,bool compare,const float *a,size_t n) {
  unsigned char codes[65536];
  for(size_t base=0;base<n;) {
    size_t k=n-base<65536?n-base:65536;
    for(size_t j=0;j<k;j++) {
      float actual=a[base+j];
      if(!std::isfinite(actual)||actual<0||actual>1)return false;
      unsigned code=static_cast<unsigned>(actual*255.0f+0.5f);
      if(code>255)return false;
      float decoded=float(code)/255.0f;
      if(std::memcmp(&decoded,&actual,4))return false;
      codes[j]=static_cast<unsigned char>(code);
    }
    if(!bytes(f,compare,codes,k))return false;
    base+=k;
  }
  return true;
}
bool pool_capture(const float *input,const float *gold,const float *output,int w,int h,int c,int repeat) {
  const char *write=std::getenv("POOL_CAPTURE"),*read=std::getenv("POOL_COMPARE");
  if(write&&read)return false;
  if(!write&&!read)return true;
  FILE *f=std::fopen(read?read:write,read?"rb":"wb");if(!f)return false;
  uint32_t header[6]={0x504f4f4c,1,unsigned(w),unsigned(h),unsigned(c),unsigned(repeat)};
  size_t ni=size_t(w)*h*c,no=size_t(w/2)*(h/2)*c;
  bool ok=bytes(f,read!=nullptr,header,sizeof(header))&&array(f,read!=nullptr,input,ni)&&array(f,read!=nullptr,gold,no)&&array(f,read!=nullptr,output,no);
  if(read && std::fgetc(f)!=EOF)ok=false;
  if(std::ferror(f))ok=false;
  if(std::fclose(f))ok=false;
  return ok;
}
