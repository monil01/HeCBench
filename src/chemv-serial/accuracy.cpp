#define main benchmark_main
#include "main.cpp"
#undef main
#include <vector>
#include <cstring>
#include <algorithm>

// Expected IEEE primitive equations never call production kernels.
static float rounded(double x) { volatile float v=(float)x; return v; }
static ComplexFloat multiply(ComplexFloat a,ComplexFloat b)
{
  return {rounded(double(rounded(double(a.Re)*b.Re))-rounded(double(a.Im)*b.Im)),
          rounded(double(rounded(double(a.Im)*b.Re))+rounded(double(a.Re)*b.Im))};
}
static ComplexFloat add(ComplexFloat a,ComplexFloat b)
{
  return {rounded(double(a.Re)+b.Re),rounded(double(a.Im)+b.Im)};
}
static void expected_step(const ComplexFloat *matrix,const ComplexFloat *x,
                          ComplexFloat *y,ComplexFloat alpha,ComplexFloat beta)
{
  for(int row=0;row<N;++row) {
    ComplexFloat total=multiply(y[row],beta);
    ComplexFloat diagonal={rounded(double(alpha.Re)*matrix[row*N+row].Re),
                           rounded(double(alpha.Im)*matrix[row*N+row].Re)};
    total=add(total,multiply(diagonal,x[row]));
    for(int column=0;column<N;++column) if(column!=row) {
      ComplexFloat coefficient=matrix[std::min(row,column)*N+std::max(row,column)];
      if(column>row) coefficient.Im=-coefficient.Im;
      total=add(total,multiply(multiply(alpha,coefficient),x[column]));
    }
    y[row]=total;
  }
}
static bool equal(float a,float b)
{
  if(std::isnan(a)||std::isnan(b)) return std::isnan(a)&&std::isnan(b);
  return std::memcmp(&a,&b,sizeof(float))==0;
}

int main()
{
  std::vector<ComplexFloat> matrix(AT_SIZE),x(N),actual(N),oracle(N),source(N);
  for(int i=0;i<N;++i) {
    x[i]={float(i+5),float(i*2)};
    actual[i]=oracle[i]=source[i]={float(i*3),float(i+7)};
    for(int j=0;j<N;++j) matrix[i*N+j]={float(i+j),float(i+3)};
  }
  size_t fields=0,finite=0,nan=0;
  for(int iteration=0;iteration<1000;++iteration) {
    chemv_kernel0(matrix.data(),x.data(),actual.data(),1.59f,3.14f,8.28f,2.71f);
    chemv_kernel1(matrix.data(),x.data(),actual.data(),1.59f,3.14f);
    expected_step(matrix.data(),x.data(),oracle.data(),{3.14f,1.59f},{2.71f,8.28f});
    chemv_cpu(3.14f,1.59f,2.71f,8.28f,matrix.data(),x.data(),source.data());
    for(int i=0;i<N;++i) for(int c=0;c<2;++c) {
      float a=c?actual[i].Im:actual[i].Re,b=c?oracle[i].Im:oracle[i].Re,s=c?source[i].Im:source[i].Re;
      if(!equal(a,b)||!equal(a,s)) {printf("FAIL iteration%d row%d component%d actual%.9g oracle%.9g source%.9g\n",iteration,i,c,a,b,s);return 1;}
      ++fields; finite+=std::isfinite(a); nan+=std::isnan(a);
    }
  }
  // Finite independent ideal complex arithmetic on the full source dimension.
  for(int i=0;i<N;++i) {
    x[i].Re/=65536; x[i].Im/=65536;
    actual[i]={float(i*3)/65536,float(i+7)/65536}; oracle[i]=actual[i];
  }
  for(auto &a:matrix) { a.Re/=65536; a.Im/=65536; }
  chemv_kernel0(matrix.data(),x.data(),actual.data(),1.59f,3.14f,8.28f,2.71f);
  chemv_kernel1(matrix.data(),x.data(),actual.data(),1.59f,3.14f);
  long double max_error=0;
  for(int r=0;r<N;++r) {
    long double sum_re=0,sum_im=0;
    for(int c=0;c<N;++c) {
      auto coefficient=matrix[std::min(r,c)*N+std::max(r,c)];
      long double im=r==c?0:c>r?-coefficient.Im:coefficient.Im;
      sum_re+=(long double)coefficient.Re*x[c].Re-im*x[c].Im;
      sum_im+=im*x[c].Re+(long double)coefficient.Re*x[c].Im;
    }
    long double er=(long double)2.71f*oracle[r].Re-(long double)8.28f*oracle[r].Im+(long double)3.14f*sum_re-(long double)1.59f*sum_im;
    long double ei=(long double)8.28f*oracle[r].Re+(long double)2.71f*oracle[r].Im+(long double)1.59f*sum_re+(long double)3.14f*sum_im;
    long double drift=fmaxl(fabsl(actual[r].Re-er),fabsl(actual[r].Im-ei));
    if(!std::isfinite(actual[r].Re)||!std::isfinite(actual[r].Im)||drift>1e-3L) return 1;
    max_error=fmaxl(max_error,drift);
  }
  printf("PASS: %zu original1000-sweep source/independentIEEE fields (%zu finite/%zu NaN, remaininginf); full370 finite complex math max_abs%.12Lg <=source1e-3\n",fields,finite,nan,max_error);
}
