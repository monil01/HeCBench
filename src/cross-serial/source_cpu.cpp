#include "cross.h"
// Independent CPU traversal derived from original CUDA/OMP component formulas.
// Component-major cyclic indexing, typed products then subtraction. Not a
// production kernel call/copy; no original separate CPU helper exists.
void source_cpu(int dtype,int n,void *o,const void *a,const void *b,int os,int as,int bs) {
  if (dtype==0) {
    float *out=(float*)o;
    const float *x=(const float*)a,*y=(const float*)b;
    for (int c=0;c<3;++c) {
      int j=(c+1)%3,k=(c+2)%3;
      for (int row=0;row<n;++row) {
        float left=x[3*row+j*as]*y[3*row+k*bs];
        float right=x[3*row+k*as]*y[3*row+j*bs];
        out[3*row+c*os]=left-right;
      }
    }
  }
  else {
    double *out=(double*)o;
    const double *x=(const double*)a,*y=(const double*)b;
    for (int c=0;c<3;++c) {
      int j=(c+1)%3,k=(c+2)%3;
      for (int row=0;row<n;++row) {
        double left=x[3*row+j*as]*y[3*row+k*bs];
        double right=x[3*row+k*as]*y[3*row+j*bs];
        out[3*row+c*os]=left-right;
      }
    }
  }
}
