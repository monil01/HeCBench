#include "lud.h"
#include "common.h"
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <cstdlib>
#include <limits>

static unsigned long long entries=0;
static void equal(const std::vector<float> &a,const std::vector<float> &b) {
  for(size_t i=0;i<a.size();++i) {
    ++entries;
    if(!std::isfinite(a[i]) || std::memcmp(&a[i],&b[i],4))
      throw std::runtime_error("stage FP32 bit mismatch at "+std::to_string(i));
  }
}
// Independent global-index Doolittle / triangular solves; no lanes/sharedarrays.
static void oracleDiagonal(std::vector<float> &a,int n,int off) {
  for(int i=off;i<off+16;++i) {
    for(int j=i;j<off+16;++j)
      for(int k=off;k<i;++k) a[(size_t)i*n+j]-=a[(size_t)i*n+k]*a[(size_t)k*n+j];
    for(int j=i+1;j<off+16;++j) {
      for(int k=off;k<i;++k) a[(size_t)j*n+i]-=a[(size_t)j*n+k]*a[(size_t)k*n+i];
      a[(size_t)j*n+i]/=a[(size_t)i*n+i];
    }
  }
}
static void oraclePerimeter(std::vector<float> &a,int n,int off) {
  for(int r=off+16;r<n;++r) for(int c=off;c<off+16;++c) {
    for(int k=off;k<c;++k) a[(size_t)r*n+c]-=a[(size_t)r*n+k]*a[(size_t)k*n+c];
    a[(size_t)r*n+c]/=a[(size_t)c*n+c];
  }
  for(int r=off;r<off+16;++r) for(int c=off+16;c<n;++c)
    for(int k=off;k<r;++k) a[(size_t)r*n+c]-=a[(size_t)r*n+k]*a[(size_t)k*n+c];
}
static void oracleInternal(std::vector<float> &a,int n,int off) {
  for(int r=off+16;r<n;++r) for(int c=off+16;c<n;++c) {
    float dot=0;
    for(int k=off;k<off+16;++k) dot+=a[(size_t)r*n+k]*a[(size_t)k*n+c];
    a[(size_t)r*n+c]-=dot;
  }
}
static void runCase(const std::vector<float> &input,int n,bool known) {
  auto actual=input,expected=input;
  for(int off=0;off<n;off+=16) {
    lud_diagonal(actual.data(),n,off); oracleDiagonal(expected,n,off); equal(actual,expected);
    if(off+16<n) {
      lud_perimeter(actual.data(),n,off); oraclePerimeter(expected,n,off); equal(actual,expected);
      lud_internal(actual.data(),n,off); oracleInternal(expected,n,off); equal(actual,expected);
    }
  }
  auto full=input; lud_serial(full.data(),n); equal(full,expected);
  bool sourcePass=lud_reconstruct(input.data(),actual.data(),n,false);
  if(!sourcePass) throw std::runtime_error("source .0001 reconstruction FAIL n="+std::to_string(n));
  // Independent real-valued product of the returned factors, not helper.
  double maxError=0;
  for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
    double value=0;
    for(int k=0;k<=i && k<=j;++k)
      value+=(i==k?1.0:static_cast<double>(actual[(size_t)i*n+k]))*actual[(size_t)k*n+j];
    double error=std::fabs(value-input[(size_t)i*n+j]);
    if(error>maxError) maxError=error;
    if(error>0.0001) throw std::runtime_error("independent .0001 residual FAIL");
    if(known) {
      float factor=i>j?static_cast<float>((i+3*j)%4)/16:
        i==j?4.f:static_cast<float>((i+j)%4)/32;
      if(actual[(size_t)i*n+j]!=factor) throw std::runtime_error("closed-form LU factor");
    }
  }
  std::printf("n=%d known=%d stages exact source/independent residual PASS max=%.9g\n",n,known,maxError);
}
int main() {
  try {
    for(int n:{16,32,48,64,128,256}) {
      float *source=nullptr;
      if(create_matrix(&source,n)!=RET_SUCCESS) throw std::runtime_error("generator");
      std::vector<float> input(source,source+(size_t)n*n); std::free(source);
      runCase(input,n,false);
      for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        double value=0;
        for(int k=0;k<=i && k<=j;++k) {
          double l=i==k?1.0:((i+3*k)%4)/16.0;
          double u=k==j?4.0:((k+j)%4)/32.0;
          value+=l*u;
        }
        input[(size_t)i*n+j]=static_cast<float>(value);
      }
      runCase(input,n,true);
    }
    std::vector<float> zero(256),invalid(256);
    unsigned rejects=0;
    try { lud_serial(zero.data(),16); } catch(const std::exception &) { ++rejects; }
    invalid[0]=std::numeric_limits<float>::quiet_NaN();
    try { lud_serial(invalid.data(),16); } catch(const std::exception &) { ++rejects; }
    try { lud_serial(zero.data(),15); } catch(const std::exception &) { ++rejects; }
    if(rejects!=3) throw std::runtime_error("pivot/size failure semantics");
    float identity[256]={0},nan[256]={0};
    for(int i=0;i<16;++i) identity[i*16+i]=1;
    std::memcpy(nan,identity,sizeof(nan)); nan[3]=std::numeric_limits<float>::quiet_NaN();
    if(lud_reconstruct(identity,nan,16,false)) throw std::runtime_error("NaN verification passed");
    std::printf("PASS independent stages/known LU entries=%llu\n",entries);
  } catch(const std::exception &e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
}
