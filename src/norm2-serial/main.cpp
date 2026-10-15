#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include "kernel.h"
#include "capture.h"
#ifndef NORM2_FIRST
#define NORM2_FIRST (512*1024)
#endif
#ifndef NORM2_LAST
#define NORM2_LAST (1024*1024*512)
#endif
int main(int argc, char **argv) {
  if(argc!=2) { std::printf("Usage: %s <repeat>\n",argv[0]); return 1; }
  char *end=nullptr; errno=0;
  long parsed=std::strtol(argv[1],&end,10);
  if(errno || end==argv[1] || *end || parsed<INT_MIN || parsed>INT_MAX) {
    std::fprintf(stderr,"Invalid repeat\n"); return 1;
  }
  // Source intentionally clamps all nonpositive valid integers to one.
  const int repeat=parsed<1?1:static_cast<int>(parsed);
  float *result=static_cast<float *>(std::malloc(size_t(repeat)*sizeof(float)));
  double *sums=static_cast<double *>(std::malloc(size_t(repeat)*sizeof(double)));
  if(!result || !sums) { std::free(result); std::free(sums); std::fprintf(stderr,"output allocation failed\n"); return 1; }
  Capture cap{};
  bool ok=capture_open(cap,repeat,NORM2_FIRST,NORM2_LAST);
  for(int n=NORM2_FIRST;ok && n<=NORM2_LAST;n*=2) {
    float *a=static_cast<float *>(std::malloc(size_t(n)*sizeof(float)));
    if(!a) { std::fprintf(stderr,"input allocation failed\n");ok=false;break; }
    double gold=0;
    for(int i=0;i<n;i++) { a[i]=float((i+1)%7); gold+=a[i]*a[i]; }
    gold=std::sqrt(gold);
    ok=capture_bytes(cap,&n,4) && capture_bytes(cap,&gold,8) && capture_input(cap,a,n);
    if(ok) {
      auto start=std::chrono::steady_clock::now();
      for(int j=0;j<repeat;j++) { sums[j]=norm2_sum(a,n); result[j]=std::sqrt(sums[j]); }
      auto stop=std::chrono::steady_clock::now();
      auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
      std::printf("#elements = %.2f M: average serial nrm2 execution time = %f (us), performance = %f (Gop/s)\n",n/(1024.f*1024.f),(ns*1e-3f)/repeat,1.f*(2*n+1)*repeat/ns);
      for(int j=0;j<repeat;j++) {
        if(!std::isfinite(result[j]) || !std::isfinite(gold) || std::fabs(float(gold)-result[j])>1e-3f) {
          std::printf("FAIL at iteration %d: gold=%f actual=%f for %d elements\n",j,float(gold),result[j],n);ok=false;
        }
        if(!capture_bytes(cap,&sums[j],8) || !capture_bytes(cap,&result[j],4)) ok=false;
      }
    }
    std::free(a);
  }
  if(!capture_close(cap)) ok=false;
  std::free(result);std::free(sums);
  std::printf("%s\n",ok?"PASS":"FAIL");return ok?0:1;
}
