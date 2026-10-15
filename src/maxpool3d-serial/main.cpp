#include "pool.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>
#include <cstdint>
static bool integer(const char *text,int &out) {
  errno=0;char *end=nullptr;long x=std::strtol(text,&end,10);
  if(errno||end==text||*end||x<1||x>INT_MAX)return false;
  out=int(x);return true;
}
int main(int argc,char **argv) {
  if(argc!=5) {std::printf("Usage: %s <image width> <image height> <image count> <repeat>\n",argv[0]);return 1;}
  int w,h,c,repeat;
  if(!integer(argv[1],w)||!integer(argv[2],h)||!integer(argv[3],c)||!integer(argv[4],repeat)) {std::fprintf(stderr,"Invalid positive integer\n");return 1;}
  uint64_t plane=uint64_t(w)*h;
  if(plane>INT_MAX||plane*c>INT_MAX) {std::fprintf(stderr,"Source signed image index overflow\n");return 1;}
  size_t ni=size_t(w)*h*c,no=size_t(w/2)*(h/2)*c;
  std::printf("input image width %d Hstride 2\ninput image height %d Vstride 2\noutput image width %d\noutput image height %d\n",w,h,w/2,h/2);
  float *input=static_cast<float *>(std::malloc(ni*4));
  float *gold=static_cast<float *>(std::malloc(no?no*4:1));
  float *output=static_cast<float *>(std::malloc(no?no*4:1));
  if(!input||!gold||!output) {std::free(input);std::free(gold);std::free(output);std::fprintf(stderr,"Allocation failed\n");return 1;}
  std::srand(2);
  for(size_t i=0;i<ni;i++)input[i]=std::rand()%256/float(255);
  auto start=std::chrono::steady_clock::now();
  for(int n=0;n<repeat;n++)pool_kernel(input,output,w,h,c);
  auto end=std::chrono::steady_clock::now();
  auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Average kernel execution time: %f (s)\n",(ns*1e-9f)/repeat);
  pool_source(input,gold,w,h,c);
  bool ok=std::memcmp(gold,output,no*4)==0;
  for(size_t i=0;i<no;i++)if(!std::isfinite(output[i]))ok=false;
  if(!pool_capture(input,gold,output,w,h,c,repeat)) {std::fprintf(stderr,"Actual-state capture/comparison failed\n");ok=false;}
  std::printf("%s\n",ok?"PASS":"FAIL");
  std::free(input);std::free(gold);std::free(output);return ok?0:1;
}
