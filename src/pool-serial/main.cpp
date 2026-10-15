#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <initializer_list>
#include "pool.h"
static bool positive(const char *p,int &value) {
  char *end=nullptr;errno=0;long x=std::strtol(p,&end,10);
  if(errno||end==p||*end||x<1||x>INT_MAX)return false;
  value=int(x);return true;
}
static bool product(int a,int b,int c,int d) {
  uint64_t v=a;
  for(int x:{b,c,d}) {if(v>uint64_t(INT_MAX)/x)return false;v*=x;}
  return true;
}
int main(int argc,char **argv) {
  if(argc!=8) {
    std::printf("Usage: %s <batch> <input channels> <input height> <input width> <output height> <output width> <repeat>\n",argv[0]);return 1;
  }
  Shape s{};int *fields[]={&s.batch,&s.channels,&s.ih,&s.iw,&s.oh,&s.ow,&s.repeat};
  for(int i=0;i<7;i++)if(!positive(argv[i+1],*fields[i])) {std::fprintf(stderr,"Invalid positive integer\n");return 1;}
  if(!product(s.batch,s.channels,s.ih,s.iw)||!product(s.batch,s.channels,s.oh,s.ow)||s.ih>INT_MAX-16||s.iw>INT_MAX-16) {std::fprintf(stderr,"Source signed index overflow\n");return 1;}
  size_t ni=input_count(s),no=output_count(s);
  float *input=static_cast<float *>(std::malloc(ni*4));
  float *output=static_cast<float *>(std::malloc(no*4));
  float *dy=static_cast<float *>(std::malloc(no*4));
  float *dx=static_cast<float *>(std::malloc(ni*4));
  float *gold=static_cast<float *>(std::malloc(ni*4));
  if(!input||!output||!dy||!dx||!gold) {
    std::free(input);std::free(output);std::free(dy);std::free(dx);std::free(gold);std::fprintf(stderr,"Allocation failed\n");return 1;
  }
  std::srand(123);
  for(size_t i=0;i<ni;i++) {input[i]=float(std::rand())/float(RAND_MAX);dx[i]=0;}
  for(size_t i=0;i<no;i++) {output[i]=float(std::rand())/float(RAND_MAX);dy[i]=s.iw*s.ih;}
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<s.repeat;i++)pool_kernel(input,output,dy,dx,s);
  auto end=std::chrono::steady_clock::now();
  auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Average kernel execution time: %f (s)\n",(ns*1e-9f)/s.repeat);
  pool_source(input,output,dy,gold,s);
  bool ok=true;
  for(size_t i=0;i<ni;i++)if(!std::isfinite(dx[i])||!std::isfinite(gold[i])||std::fabs(dx[i]-gold[i])>1e-3) {ok=false;break;}
  if(!pool_capture(input,output,dy,dx,gold,s)) {std::fprintf(stderr,"Capture/comparison failed\n");ok=false;}
  std::printf("%s\n",ok?"PASS":"FAIL");
  std::free(input);std::free(output);std::free(dy);std::free(dx);std::free(gold);return ok?0:1;
}
