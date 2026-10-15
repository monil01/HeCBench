#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <new>
#include <cerrno>
#include <climits>
#include "types.h"
#include "capture.h"
int main(int argc,char**argv) {
  if(argc!=2){std::printf("Usage: %s <repeat>\n",argv[0]);return 1;}
  errno=0;char* end=nullptr;long parsed=std::strtol(argv[1],&end,10);
  if(errno || !*argv[1] || *end || parsed<1 || parsed>INT_MAX)return 1;
  int repeat=int(parsed);
  FP(*a_host)[N]=new(std::nothrow) FP[M][N];
  FP(*b_host)[P]=new(std::nothrow) FP[N][P];
  FP(*c_host)[P]=new(std::nothrow) FP[M][P];
  FP(*c_back)[P]=new(std::nothrow) FP[M][P];
  if(!a_host || !b_host || !c_host || !c_back) {
    delete[] a_host;delete[] b_host;delete[] c_host;delete[] c_back;
    std::fprintf(stderr,"allocation failed\n");return 1;
  }
  for(int i=0;i<M;++i)for(int j=0;j<N;++j)a_host[i][j]=(FP)1.0/N;
  std::srand(123);
  for(int i=0;i<N;++i)for(int j=0;j<P;++j)b_host[i][j]=std::rand()%256;
  for(int j=0;j<P;++j) {
    FP sum=0;
    for(int i=0;i<N;++i)sum+=b_host[i][j];
    for(int i=0;i<N;++i)b_host[i][j]/=sum;
  }
  std::cout<<"Problem size: c("<<M<<","<<P<<") = a("<<M<<","<<N<<") * b("<<N<<","<<P<<")\n"<<std::flush;
  auto start=std::chrono::steady_clock::now();
  for(int r=0;r<repeat;++r)hellinger(&a_host[0][0],&b_host[0][0],&c_back[0][0],M,N,P);
  auto stop=std::chrono::steady_clock::now();
  auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
  std::cout<<"Average kernel execution time "<<(elapsed*1e-9f)/repeat<<" (s)\n"<<std::flush;
  bool ok=source_verify(&a_host[0][0],&b_host[0][0],&c_host[0][0],&c_back[0][0]);
  if(const char* dir=std::getenv("HELLINGER_CAPTURE_DIR")) {
    bool saved=save_array(dir,"a.bin",&a_host[0][0],size_t(M)*N);
    saved=save_array(dir,"b.bin",&b_host[0][0],size_t(N)*P)&&saved;
    saved=save_array(dir,"c_back.bin",&c_back[0][0],size_t(M)*P)&&saved;
#ifdef VERIFY
    saved=save_array(dir,"c_host.bin",&c_host[0][0],size_t(M)*P)&&saved;
#endif
    if(!saved){std::fprintf(stderr,"capture failed\n");ok=false;}
  }
  delete[] a_host;delete[] b_host;delete[] c_host;delete[] c_back;
  return ok?0:1;
}
