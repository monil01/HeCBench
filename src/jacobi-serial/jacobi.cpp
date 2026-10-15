// Literal OMP source stencil/reduction/copy, parameterized only for unit tests.
// Production always passes the original N2048. No LTO or precision changes.
#include "jacobi.hpp"
#include <cmath>
uint64_t work_updates=0,work_copies=0;
float jacobi_step(float* f,const float* f_old,int n) {
  float error=0.f;
  for(int i=1;i<=n-2;++i) {
    for(int j=1;j<=n-2;++j) {
      float t=0.25f*(f_old[(i-1)+j*n]+
                     f_old[(i+1)+j*n]+
                     f_old[i+(j-1)*n]+
                     f_old[i+(j+1)*n]);
      float df=t-f_old[i+j*n];
      f[i+j*n]=t;
      error+=df*df;
      ++work_updates;
    }
  }
  return error;
}
void jacobi_copy(const float* f,float* f_old,int n) {
  for(int j=0;j<n;++j)
    for(int i=0;i<n;++i)
      if(j>=1&&j<=n-2&&i>=1&&i<=n-2) {
        f_old[i+j*n]=f[i+j*n];++work_copies;
      }
}
bool converged(float error,int iterations,int cap,float tolerance) {
  return error<=tolerance&&iterations<cap;
}
