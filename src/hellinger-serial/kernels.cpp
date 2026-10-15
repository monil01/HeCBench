// Original OMP i-j-k loop body, all rows on EVERY physical invocation.
#include "types.h"
void hellinger(const FP* a,const FP* b,FP* c,int m,int n,int p) {
  for(int i=0;i<m;++i) {
    for(int j=0;j<p;++j) {
      FP sum=(FP)0.0;
      for(int k=0;k<n;++k) {
        sum+=SQRT(a[i*n+k]*b[k*p+j]);
      }
      const FP value=(FP)1.0-sum;
      const FP gate=(!std::signbit(value));
      c[i*p+j]=SQRT(gate*value);
    }
  }
}
