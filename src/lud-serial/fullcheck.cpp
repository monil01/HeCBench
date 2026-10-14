// Independent full-output reference and reconstruction; never refactors production.
#include "lud.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>

static std::vector<float> read(const char *name,size_t n) {
  FILE *f=std::fopen(name,"rb");
  if(!f) throw std::runtime_error("Cannot read genuine matrix dump");
  std::vector<float> v(n);
  bool good=std::fread(v.data(),sizeof(float),n,f)==n && std::fgetc(f)==EOF;
  std::fclose(f);
  if(!good) throw std::runtime_error("Dump dimensions/truncation");
  return v;
}
static void reference(std::vector<float> &a,int n) {
  // Global-index Doolittle + panel solves + 16-term Schur products.
  // No shared tiles/lanes, no calls to production or production-as-oracle.
  for(int o=0;o<n;o+=16) {
    for(int r=o;r<o+16;++r) {
      for(int c=r;c<o+16;++c)
        for(int k=o;k<r;++k) a[(size_t)r*n+c]-=a[(size_t)r*n+k]*a[(size_t)k*n+c];
      for(int c=r+1;c<o+16;++c) {
        for(int k=o;k<r;++k) a[(size_t)c*n+r]-=a[(size_t)c*n+k]*a[(size_t)k*n+r];
        a[(size_t)c*n+r]/=a[(size_t)r*n+r];
      }
    }
    for(int r=o+16;r<n;++r) for(int c=o;c<o+16;++c) {
      for(int k=o;k<c;++k) a[(size_t)r*n+c]-=a[(size_t)r*n+k]*a[(size_t)k*n+c];
      a[(size_t)r*n+c]/=a[(size_t)c*n+c];
    }
    for(int r=o;r<o+16;++r) for(int c=o+16;c<n;++c)
      for(int k=o;k<r;++k) a[(size_t)r*n+c]-=a[(size_t)r*n+k]*a[(size_t)k*n+c];
    for(int r=o+16;r<n;++r) for(int c=o+16;c<n;++c) {
      float sum=0;
      for(int k=o;k<o+16;++k) sum+=a[(size_t)r*n+k]*a[(size_t)k*n+c];
      a[(size_t)r*n+c]-=sum;
    }
    if(o%1024==0) { std::printf("independent full LU block %d/%d\n",o/16,n/16); std::fflush(stdout); }
  }
}
int main(int argc,char **argv) {
  try {
    if(argc!=4) throw std::runtime_error("fullcheck <size> <genuine input> <genuine LU>");
    int n=std::atoi(argv[1]);
    if(n<16 || n%16) throw std::runtime_error("fullcheck size");
    auto input=read(argv[2],(size_t)n*n),lu=read(argv[3],(size_t)n*n);
    for(float f:input) if(!std::isfinite(f)) throw std::runtime_error("nonfinite input");
    auto expected=input;
    reference(expected,n);
    size_t bitErrors=0;
    for(size_t i=0;i<lu.size();++i)
      if(!std::isfinite(lu[i]) || std::memcmp(&lu[i],&expected[i],4)) ++bitErrors;
    std::printf("FULL source-order independent LU entries=%zu bit_errors=%zu\n",lu.size(),bitErrors);
    std::fflush(stdout);
    if(bitErrors) return 1;
    // Free reference before allocating transposed U: only a data-layout change.
    std::vector<float>().swap(expected);
    std::vector<float> transposed(lu.size());
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) transposed[(size_t)j*n+i]=lu[(size_t)i*n+j];
    size_t sourceFailures=0,realFailures=0;
    double maxSource=0,maxReal=0;
    for(int i=0;i<n;++i) {
      for(int j=0;j<n;++j) {
        float source=0;
        double real=0;
        const float *lower=lu.data()+(size_t)i*n,*upper=transposed.data()+(size_t)j*n;
        for(int k=0;k<=i && k<=j;++k) {
          float l=i==k?1.f:lower[k],u=upper[k];
          source+=l*u; // same FP32 k-order as original common.cpp lud_verify
          real+=static_cast<double>(l)*u; // independent real-valued product
        }
        float diff=input[(size_t)i*n+j]-source;
        double se=std::fabs(diff),re=std::fabs(static_cast<double>(input[(size_t)i*n+j])-real);
        if(!std::isfinite(diff) || se>0.0001) ++sourceFailures;
        if(!std::isfinite(real) || re>0.0001) ++realFailures;
        if(se>maxSource) maxSource=se;
        if(re>maxReal) maxReal=re;
      }
      if(i%1024==0) { std::printf("full reconstruction row %d/%d\n",i,n); std::fflush(stdout); }
    }
    std::printf("FULL source common FP32 abs .0001 entries=%zu failures=%zu max_error=%.12g\n",
                lu.size(),sourceFailures,maxSource);
    std::printf("FULL independent real LU abs .0001 entries=%zu failures=%zu max_error=%.12g\n",
                lu.size(),realFailures,maxReal);
    bool ok=!sourceFailures && !realFailures;
    std::printf("%s full genuine output verification\n",ok?"PASS":"FAIL");
    return ok?0:1;
  } catch(const std::exception &e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
}
