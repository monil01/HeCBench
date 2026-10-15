#include "types.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>
#include <cmath>
#include <chrono>
static bool integer(const char* x,int& value) {
  errno=0;char* end=nullptr;long n=std::strtol(x,&end,10);
  if(errno||!*x||*end||n<1||n>INT_MAX)return false;
  value=static_cast<int>(n);return true;
}
int main(int argc,char** argv) {
  Shape p{0,4,16,256,9,0};
  if((argc!=2&&argc!=6)||!integer(argv[1],p.repeat)) {std::fprintf(stderr,"Usage: %s <repeat> [beam_size nhead dim_per_head n_steps]\n",argv[0]);return 1;}
  if(argc==6&&(!integer(argv[2],p.beams)||!integer(argv[3],p.heads)||!integer(argv[4],p.dim)||!integer(argv[5],p.steps)))return 1;
  if(p.dim>511||p.steps>512-p.dim)return 1;
  long long q64=1LL*p.beams*p.heads;
  if(q64>INT_MAX/p.dim)return 1;
  q64*=p.dim;
  if(q64>INT_MAX/p.steps)return 1;
  const int qn=static_cast<int>(q64),kn=qn*p.steps,features=p.heads*p.dim;
  p.scale=std::sqrt(p.heads*1.f/features);
  const char* capture=std::getenv("MHA_CAPTURE");
  const std::uint64_t bytes=sizeof(p)+8+(std::uint64_t(qn)*3+std::uint64_t(kn)*2)*4;
  if(capture && bytes>100000000){std::fprintf(stderr,"capture budget exceeded\n");return 2;}
  float* q=(float*)std::malloc(std::size_t(qn)*4);float* k=(float*)std::malloc(std::size_t(kn)*4);
  float* v=(float*)std::malloc(std::size_t(kn)*4);float* out=(float*)std::malloc(std::size_t(qn)*4);
  float* ref=(float*)std::malloc(std::size_t(qn)*4);
  if(!q||!k||!v||!out||!ref){std::free(q);std::free(k);std::free(v);std::free(out);std::free(ref);return 2;}
  std::srand(123);
  for(int i=0;i<qn;++i)q[i]=std::rand()/(float)RAND_MAX;
  for(int i=0;i<kn;++i)k[i]=std::rand()/(float)RAND_MAX;
  for(int i=0;i<kn;++i)v[i]=std::rand()/(float)RAND_MAX;
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<p.repeat;++i)mha_serial(q,k,v,p.beams,p.steps,features,features,p.heads,p.scale,64,out,p.dim);
  auto stop=std::chrono::steady_clock::now();
  auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
  std::printf("Average kernel execution time: %f (us)\n",(ns*1e-3f)/p.repeat);
  mha_reference(q,k,v,p.beams,p.steps,features,features,p.heads,p.scale,64,ref);
  bool ok=production_calls==static_cast<std::uint64_t>(p.repeat);
  for(int i=0;i<qn;++i)if(!std::isfinite(out[i])||!std::isfinite(ref[i])||std::fabs(out[i]-ref[i])>1e-3f)ok=false;
  if(capture) {
    FILE* f=std::fopen(capture,"wbx");
    if(!f)ok=false;
    else {
      bool io=std::fwrite(&p,sizeof(p),1,f)==1&&std::fwrite(&production_calls,8,1,f)==1;
      if(std::fwrite(q,4,qn,f)!=std::size_t(qn))io=false;
      if(std::fwrite(k,4,kn,f)!=std::size_t(kn))io=false;
      if(std::fwrite(v,4,kn,f)!=std::size_t(kn))io=false;
      if(std::fwrite(out,4,qn,f)!=std::size_t(qn))io=false;
      if(std::fwrite(ref,4,qn,f)!=std::size_t(qn))io=false;
      if(std::fclose(f)!=0)io=false;
      ok=ok&&io;
    }
  }
  std::printf("%s\n",ok?"PASS":"FAIL");
  std::free(q);std::free(k);std::free(v);std::free(out);std::free(ref);
  return ok?0:2;
}
