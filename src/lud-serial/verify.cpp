// Original common.cpp reconstruction arithmetic, with fail-closed diagnostics.
#include "lud.h"
#include <cstdio>
#include <cmath>
#include <stdexcept>
#include <cstddef>

bool lud_reconstruct(const float *a,const float *lu,int n,bool report) {
  size_t failures=0;
  double maxError=0;
  for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
    float sum=0;
    int end=i<j?i:j;
    for(int k=0;k<=end;++k) {
      float l=i==k?1.f:lu[i*(size_t)n+k];
      sum+=l*lu[k*(size_t)n+j];
    }
    float diff=a[i*(size_t)n+j]-sum;
    double error=std::fabs(diff);
    if(!std::isfinite(sum) || !std::isfinite(diff) || error>0.0001) {
      if(report && failures<8) std::printf("mismatch at (%d, %d): (o)%f (n)%f\n",i,j,a[i*(size_t)n+j],sum);
      ++failures;
    }
    if(error>maxError) maxError=error;
  }
  if(report) std::printf("Source reconstruction abs threshold=0.0001 failures=%zu max_error=%.9g %s\n",
                         failures,maxError,failures?"FAIL":"PASS");
  return failures==0;
}
void write_lud_matrix(const char *path,const float *m,int n) {
  FILE *file=std::fopen(path,"wb");
  if(!file) throw std::runtime_error("Cannot open matrix dump");
  size_t count=(size_t)n*n;
  bool ok=std::fwrite(m,sizeof(float),count,file)==count;
  if(std::fclose(file) || !ok) throw std::runtime_error("Matrix dump write failed");
}
