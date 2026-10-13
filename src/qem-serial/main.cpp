// Serial reference for qem-cuda, copyright Zawar Qureshi, MIT (LICENSE).
#include "solver.h"
#include "reference.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cstring>
#include <random>
#include <vector>
static void generate(int n,float *data) {
  std::mt19937_64 generator{1993764};
  std::uniform_int_distribution<> dist{-100,100};
  for(int i=0;i<n;++i) data[i]=dist(generator);
}
static bool compare(const std::vector<float>&a,const std::vector<float>&b) {
  size_t degeneracies=0;
  for(size_t i=0;i<a.size();++i)
    if(std::isnan(a[i])&&std::isnan(b[i])) {++degeneracies;}
    else if(!std::isfinite(a[i])||!std::isfinite(b[i])||fabsf(a[i]-b[i])>1e-3f) {
      std::fprintf(stderr,"Mismatch %zu: %.9g versus %.9g\n",i,a[i],b[i]);return false;
    }
  if(degeneracies) std::fprintf(stderr,"Source degeneracies: %zu matching NaNs; %zu finite outputs checked\n",degeneracies,a.size()-degeneracies);
  return true;
}
int main(int argc,char **argv) {
  bool smoke=argc==3&&!std::strcmp(argv[2],"--smoke");
  if(argc!=2&&!smoke) {std::printf("Usage: %s <repeat> [--smoke]\n",argv[0]);return 1;}
  char *end=nullptr;errno=0;long count=std::strtol(argv[1],&end,10);
  if(errno||end==argv[1]||*end||count<=0||count>INT_MAX) return 1;
  int n=smoke?1003:1999999;
  std::printf("N = %d\ngenerating data...\n",n);
  std::vector<float>A(n),B(n),C(n),D(n),E(n),reference(n),result(n);
  generate(n,A.data());generate(n,B.data());generate(n,C.data());generate(n,D.data());generate(n,E.data());
  for(float &a:A)if(a==0)a=1;
  const char* labels[]={"####################### Reference #############",
    "####################### Serial (no streams) #############",
    "####################### Serial (stream partitions) #############"};
  bool ok=true;
  for(int mode=0;mode<3;++mode) {
    std::puts(labels[mode]);float total=0;
    for(long k=0;k<count;++k) {
      auto start=std::chrono::steady_clock::now();
      if(mode==0) QuarticMinimumCPU(n,A.data(),B.data(),C.data(),D.data(),E.data(),reference.data());
      else quartic_serial(n,A.data(),B.data(),C.data(),D.data(),result.data(),mode==2);
      auto end_time=std::chrono::steady_clock::now();
      std::chrono::duration<float> elapsed=end_time-start;total+=elapsed.count()*1000;
    }
    std::printf("Execution time (ms): %f\n",total/count);
    if(mode) {bool pass=compare(result,reference);std::puts(pass?"PASS":"FAIL");ok&=pass;}
  }
  return ok?0:2;
}
