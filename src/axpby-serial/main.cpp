#include "axpby.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <vector>
#include <exception>
struct Storage {
  std::vector<Tensor> tensors;std::vector<float *> gold;
  ~Storage(){for(auto &t:tensors){std::free(t.x);std::free(t.y);std::free(t.out);}for(float *p:gold)std::free(p);}
};
static int run(int argc,char **argv){
  if(argc!=2){std::printf("Usage: %s <number of tensors\n",argv[0]);return 1;}
  errno=0;char *end=nullptr;long count=std::strtol(argv[1],&end,10);
  if(errno||end==argv[1]||*end||count<0||count>INT_MAX){std::fprintf(stderr,"number of tensors must be nonnegative source-range integer\n");return 1;}
  int ntensors=int(count);Storage s;s.tensors.resize(ntensors);s.gold.resize(ntensors,nullptr);
  std::srand(123);uint64_t words=0;
  for(int n=0;n<ntensors;n++){
    Tensor &t=s.tensors[n];t.length=std::rand()%(1024*1024)+1024;words+=t.length;
    t.x=static_cast<float *>(std::malloc(size_t(t.length)*4));t.y=static_cast<float *>(std::malloc(size_t(t.length)*4));t.out=static_cast<float *>(std::malloc(size_t(t.length)*4));s.gold[n]=static_cast<float *>(std::malloc(size_t(t.length)*4));
    if(!t.x||!t.y||!t.out||!s.gold[n]){std::fprintf(stderr,"Allocation failed\n");return 1;}
    // Source draws ALL x values, then ALL y values, never interleaves them.
    for(int64_t i=0;i<t.length;i++)t.x[i]=std::rand()%t.length;
    for(int64_t i=0;i<t.length;i++)t.y[i]=std::rand()%t.length;
  }
  Capture *capture=capture_open(s.tensors.data(),ntensors);
  if(!capture){std::fprintf(stderr,"Capture open/input comparison failed\n");return 1;}
  int noop=0;bool all_ok=true; // Defined diagnostic initialization, not source uninitialized-noop parity.
  for(int chunk=256;chunk<=1024*1024;chunk*=2){
    auto start=std::chrono::steady_clock::now();
    Work work=axpby_kernel(s.tensors.data(),ntensors,chunk,1.f,1.f,-1,noop);
    auto stop=std::chrono::steady_clock::now();
    auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
    std::printf("Chunk size %8d | Total execution time of multi_tensor_axpby: %f (us)\n",chunk,ns*1e-3f);
    axpby_source(s.tensors.data(),ntensors,1.f,1.f,s.gold.data());
    bool ok=noop==0 && work.valid==words;
    for(int n=0;n<ntensors&&ok;n++)for(int64_t i=0;i<s.tensors[n].length;i++)if(!std::isfinite(s.tensors[n].out[i])||std::fabs(s.tensors[n].out[i]-s.gold[n][i])>1e-3f){ok=false;break;}
    if(!capture_outputs(capture,s.tensors.data(),ntensors,chunk,work,noop,ok))ok=false;
    std::printf("%s\n",ok?"PASS":"FAIL");all_ok=all_ok&&ok;
  }
  if(!capture_close(capture))all_ok=false;
  return all_ok?0:1;
}
int main(int argc,char **argv){try{return run(argc,argv);}catch(const std::exception &e){std::fprintf(stderr,"axpby failed: %s\n",e.what());return 1;}}
