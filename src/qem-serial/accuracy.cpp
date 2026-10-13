// Separate source CPU oracle and independent double bisection/analytic checks.
#include "solver.h"
#include "reference.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
static void require(bool yes,const char* message) {
  if(!yes) {std::fprintf(stderr,"FAIL: %s\n",message);std::exit(1);}
}
static double single_root(double b,double q,double r) {
  // Monotone depressed cubic for q>=0; no production Cardano/trig routines.
  double lo=-10000,hi=10000;
  for(int i=0;i<100;++i) {
    double mid=(lo+hi)/2;
    if(mid*mid*mid+3*q*mid-2*r>0)hi=mid;else lo=mid;
  }
  return (lo+hi)/2-b/3;
}
int main() {
  const int n=4099;
  std::vector<float>a(n),b(n),c(n),d(n),e(n),expected(n),plain(n),partition(n);
  std::mt19937_64 gen(1993764);std::uniform_int_distribution<> dist(-100,100);
  for(int i=0;i<n;++i){float v=dist(gen);a[i]=v==0?1:v;b[i]=c[i]=d[i]=e[i]=v;}
  // Additional finite three-root and monotone one-root cases.
  for(int i=0;i<128;++i) {a[i]=1;b[i]=0;c[i]=(i%2?2.f:-2.f);d[i]=(i%2?float(i+1)/8:0);}
  QuarticMinimumCPU(n,a.data(),b.data(),c.data(),d.data(),e.data(),expected.data());
  quartic_serial(n,a.data(),b.data(),c.data(),d.data(),plain.data(),false);
  quartic_serial(n,a.data(),b.data(),c.data(),d.data(),partition.data(),true);
  size_t nan=0;
  for(int i=0;i<n;++i) {
    if(std::isnan(expected[i])) {
      require(std::isnan(plain[i])&&std::isnan(partition[i]),"source exceptional classification");++nan;
    } else {
      require(std::isfinite(plain[i])&&std::abs(plain[i]-expected[i])<=1e-3f,"independent original CPU comparison");
      require(plain[i]==partition[i],"all four stream partitions and remainder");
    }
    if(i<128&&i%2) {
      double q=std::round((double(c[i])*.5/3)*1e5)/1e5;
      double r=std::round((-double(d[i])*.125)*1e5)/1e5;
      require(std::abs(double(plain[i])-single_root(0,q,r))<=1e-3,"independent depressed-cubic bisection");
    }
    if(i<128&&!(i%2)) require(std::abs(std::abs(plain[i])-1.f)<1e-3,"analytic three-root symmetric minima");
  }
  // Exact hand calculations: x^4+4x has root -1; x^4+2x^2 has root0.
  float aa=1,bb=0,cc=0,dd=4,out=0;
  quartic_serial(1,&aa,&bb,&cc,&dd,&out,true);require(std::abs(out+1)<1e-6,"analytic -1");
  cc=2;dd=0;quartic_serial(1,&aa,&bb,&cc,&dd,&out,false);require(out==0,"analytic zero");
  // Original zero-discriminant formula is deliberately not repaired.
  cc=0;quartic_serial(1,&aa,&bb,&cc,&dd,&out,false);require(std::isnan(out),"source triple-root NaN retained");
  for(int size=1;size<17;++size) {
    quartic_serial(size,a.data(),b.data(),c.data(),d.data(),plain.data(),true);
    for(int i=0;i<size;++i)require(std::abs(plain[i]-expected[i])<=1e-3,"tiny partition remainder");
  }
  std::printf("PASS: %d original-CPU cases, %zu matching source NaNs, 64 independent bisection roots, analytical roots and16 partition sizes; finite absolute tolerance1e-3\n",n,nan);
}
