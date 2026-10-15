#include "pool.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
static_assert(sizeof(Shape)==28&&sizeof(float)==4,"host capture layout");
static bool bytes(FILE *f,bool compare,const void *p,size_t n) {
  if(!compare)return std::fwrite(p,1,n,f)==n;
  const unsigned char *q=static_cast<const unsigned char *>(p);unsigned char b[65536];
  while(n){size_t k=n<sizeof(b)?n:sizeof(b);if(std::fread(b,1,k,f)!=k||std::memcmp(b,q,k))return false;q+=k;n-=k;}
  return true;
}
bool pool_capture(const float *input,const float *output,const float *dy,const float *dx,const float *gold,const Shape &s) {
  const char *write=std::getenv("POOL_GRAD_CAPTURE"),*read=std::getenv("POOL_GRAD_COMPARE");
  if(write&&read)return false;
  if(!write&&!read)return true;
  FILE *f=std::fopen(read?read:write,read?"rb":"wb");if(!f)return false;
  uint64_t magic=0x504f4f4c47524131ULL;
  size_t ni=input_count(s),no=output_count(s);
  bool ok=bytes(f,read!=nullptr,&magic,8)&&bytes(f,read!=nullptr,&s,28)&&
    bytes(f,read!=nullptr,input,ni*4)&&bytes(f,read!=nullptr,output,no*4)&&
    bytes(f,read!=nullptr,dy,no*4)&&bytes(f,read!=nullptr,dx,ni*4)&&bytes(f,read!=nullptr,gold,ni*4);
  if(read&&std::fgetc(f)!=EOF)ok=false;
  if(std::ferror(f))ok=false;
  if(std::fclose(f))ok=false;
  return ok;
}
