// Canonical scalar implementation of the source's opaque FP32 potrf/reduce APIs.
// The vendor does not specify its internal FP32 accumulation/reduction order.
#include "types.h"
#include <cmath>
#if defined(__GNUC__)
__attribute__((noinline,noipa))
#endif
int factor_lower(float* a,int n) {
  for(int j=0;j<n;++j) {
    float d=a[j+j*n];
    for(int k=0;k<j;++k) d-=a[j+k*n]*a[j+k*n];
    if(!(d>0) || !std::isfinite(d)) return j+1;
    a[j+j*n]=std::sqrt(d);
    for(int i=j+1;i<n;++i) {
      float v=a[i+j*n];
      for(int k=0;k<j;++k) v-=a[i+k*n]*a[j+k*n];
      a[i+j*n]=v/a[j+j*n];
    }
  }
  return 0;
}
#if defined(__GNUC__)
__attribute__((noinline,noipa))
#endif
float diagonal_product(const float* a,int n,float* diagonal) {
  float product=1.f;
  for(int j=0;j<n;++j) {diagonal[j]=a[j*(n+1)]; product*=diagonal[j];}
  return product;
}
