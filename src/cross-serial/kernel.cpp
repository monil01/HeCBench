#include "cross.h"
#include <random>
#include <stdexcept>
// Literal cross-omp authored kernels, OpenMP pragmas removed only.
template <typename T, typename StrideType>
void cross_kernel(
    int numel,
          T* out,
    const T* x1,
    const T* x2,
    StrideType ostride,
    StrideType x1stride,
    StrideType x2stride)
{
  for (int i = 0; i < numel; i++) {
    auto* out_row = out + 3*i;
    const auto* x1_row = x1 + 3*i;
    const auto* x2_row = x2 + 3*i;

    const T val0 = (x1_row[1 * x1stride] * x2_row[2 * x2stride] -
                    x1_row[2 * x1stride] * x2_row[1 * x2stride]);

    const T val1 = (x1_row[2 * x1stride] * x2_row[0 * x2stride] -
                    x1_row[0 * x1stride] * x2_row[2 * x2stride]);

    const T val2 = (x1_row[0 * x1stride] * x2_row[1 * x2stride] -
                    x1_row[1 * x1stride] * x2_row[0 * x2stride]);

    out_row[0 * ostride] = val0;
    out_row[1 * ostride] = val1;
    out_row[2 * ostride] = val2;
  }
}

template <typename T, typename StrideType>
void cross2_kernel(
    int numel,
          T* out,
    const T* x1,
    const T* x2,
    StrideType ostride,
    StrideType x1stride,
    StrideType x2stride)
{
  for (int i = 0; i < numel; i++) {
    auto* out_row = out + 3*i;
    const auto* x1_row = x1 + 3*i;
    const auto* x2_row = x2 + 3*i;

    const T x1_c0 = x1_row[0 * x1stride];
    const T x1_c1 = x1_row[1 * x1stride];
    const T x1_c2 = x1_row[2 * x1stride];
    const T x2_c0 = x2_row[0 * x2stride];
    const T x2_c1 = x2_row[1 * x2stride];
    const T x2_c2 = x2_row[2 * x2stride];

    const T val0 = x1_c1 * x2_c2 - x1_c2 * x2_c1 ;

    const T val1 = x1_c2 * x2_c0 - x1_c0 * x2_c2 ;

    const T val2 = x1_c0 * x2_c1 - x1_c1 * x2_c0 ;

    out_row[0 * ostride] = val0;
    out_row[1 * ostride] = val1;
    out_row[2 * ostride] = val2;
  }
}

template <typename T>
void cross3_kernel(
    int numel,
          T* out,
    const T* x1,
    const T* x2)
{
  for (int i = 0; i < numel; i++) {
    auto* out_row = out + 3*i;
    const auto* x1_row = x1 + 3*i;
    const auto* x2_row = x2 + 3*i;

    const T x1_c0 = x1_row[0];
    const T x1_c1 = x1_row[1];
    const T x1_c2 = x1_row[2];
    const T x2_c0 = x2_row[0];
    const T x2_c1 = x2_row[1];
    const T x2_c2 = x2_row[2];

    const T val0 = x1_c1 * x2_c2 - x1_c2 * x2_c1 ;

    const T val1 = x1_c2 * x2_c0 - x1_c0 * x2_c2 ;

    const T val2 = x1_c0 * x2_c1 - x1_c1 * x2_c0 ;

    out_row[0] = val0;
    out_row[1] = val1;
    out_row[2] = val2;
  }
}



static uint64_t calls[2][3]={};
uint64_t call_count(int dtype,int variant) { return calls[dtype][variant]; }
size_t scalar_size(int dtype) { return dtype ? sizeof(double) : sizeof(float); }
long double read_value(const void *p,size_t i,int dtype) {
  return dtype ? (long double)((const double*)p)[i] : (long double)((const float*)p)[i];
}
void initialize(int dtype,int n,void *pa,void *pb) {
  if (dtype==0) {
    float *a=(float*)pa,*b=(float*)pb;
    std::default_random_engine g (123);
    std::uniform_real_distribution<float> distr (-2.f, 2.f);
    for (int i=0;i<3*n;++i) { a[i]=distr(g); b[i]=distr(g); }
  } else {
    double *a=(double*)pa,*b=(double*)pb;
    std::default_random_engine g (123);
    std::uniform_real_distribution<double> distr (-2.f, 2.f);
    for (int i=0;i<3*n;++i) { a[i]=distr(g); b[i]=distr(g); }
  }
}
void execute(int dtype,int variant,int n,void *o,const void *a,const void *b,int os,int as,int bs) {
  if (dtype<0 || dtype>1 || variant<0 || variant>2) throw std::runtime_error("invalid family");
  ++calls[dtype][variant];
  if (dtype==0) {
    if (variant==0) cross_kernel(n,(float*)o,(const float*)a,(const float*)b,os,as,bs);
    else if (variant==1) cross2_kernel(n,(float*)o,(const float*)a,(const float*)b,os,as,bs);
    else cross3_kernel(n,(float*)o,(const float*)a,(const float*)b);
  } else {
    if (variant==0) cross_kernel(n,(double*)o,(const double*)a,(const double*)b,os,as,bs);
    else if (variant==1) cross2_kernel(n,(double*)o,(const double*)a,(const double*)b,os,as,bs);
    else cross3_kernel(n,(double*)o,(const double*)a,(const double*)b);
  }
}
