#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <exception>
#include <vector>
// Original CUDA headers provide floating abs overloads. Preserve that FP64
// reference meaning on a host-only GCC build instead of selecting C abs(int).
using std::abs;
#include "reference.h"
#include "kernel.h"
#include "state_io.h"
static int positive(const char*s){
  if(!*s)return 0;
  for(const char*p=s;*p;++p)if(*p<'0'||*p>'9')return 0;
  errno=0;char*end;long value=std::strtol(s,&end,10);
  return errno||*end||value<=0||value>INT_MAX?0:static_cast<int>(value);
}
int main(int argc,char**argv)try{
  if(argc!=5){std::printf("Usage: ./%s <dimX> <dimY> <dimZ> <repeat>\n",argv[0]);return 1;}
  int dims[3]={positive(argv[1]),positive(argv[2]),positive(argv[3])},repeat=positive(argv[4]);
  int size=1;
  for(int dim:dims){if(!dim||size>INT_MAX/dim){std::fprintf(stderr,"Invalid/overflowing dimensions\n");return 1;}size*=dim;}
  if(!repeat){std::fprintf(stderr,"Positive repeat required\n");return 1;}
  std::vector<double> storage[8];
  for(auto&field:storage)field.resize(size);
  double*Ksat=storage[0].data(),*psi=storage[1].data(),*C=storage[2].data(),*theta=storage[3].data(),*K=storage[4].data();
  double*C_ref=storage[5].data(),*theta_ref=storage[6].data(),*K_ref=storage[7].data();
  for(int i=0;i<size;++i){Ksat[i]=1e-6+(1.0-1e-6)*i/size;psi[i]=-100.0+101.0*i/size;}
  reference(Ksat,psi,C_ref,theta_ref,K_ref,size);
  auto start=std::chrono::steady_clock::now();
  for(int r=0;r<repeat;++r)vanGenuchten(Ksat,psi,C,theta,K,size);
  auto end=std::chrono::steady_clock::now();
  auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Average kernel execution time: %f (s)\n",(time*1e-9f)/repeat);
  bool ok=true;
  for(int i=0;i<size;++i)
    if(!std::isfinite(C[i])||!std::isfinite(theta[i])||!std::isfinite(K[i])||
       !std::isfinite(C_ref[i])||!std::isfinite(theta_ref[i])||!std::isfinite(K_ref[i])||
       std::fabs(C[i]-C_ref[i])>1e-3||std::fabs(theta[i]-theta_ref[i])>1e-3||std::fabs(K[i]-K_ref[i])>1e-3)ok=false;
  std::puts(ok?"PASS":"FAIL");
  double*fields[8];for(int i=0;i<8;++i)fields[i]=storage[i].data();
  return vg_state(fields,dims,repeat,size)&&ok?0:1;
}catch(const std::exception&e){std::fprintf(stderr,"vanGenuchten error: %s\n",e.what());return 1;}
