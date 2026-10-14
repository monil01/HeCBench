/***************************************************************************
 * (C) Copyright 2007 The Board of Trustees of the University of Illinois.
 * All Rights Reserved. See LICENSE.
 ***************************************************************************/
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <stdexcept>
#include <vector>
#include "rand_gen.cpp"
#include "petri_kernel.cpp"

void compute_statistics(const float* vars,const int* maxs,int trajectories,
                        float* results) {
  float sum=0,sum_vars=0,sum_max=0,sum_max_vars=0;
  for(int i=0;i<trajectories;++i) {
    sum+=vars[i]; sum_vars+=vars[i]*vars[i];
    sum_max+=maxs[i]; sum_max_vars+=maxs[i]*maxs[i];
  }
  results[0]=sum/trajectories;
  results[1]=sum_vars/trajectories-results[0]*results[0];
  results[2]=sum_max/trajectories;
  results[3]=sum_max_vars/trajectories-results[2]*results[2];
}

static int positive_int(const char* text) {
  char* end=nullptr; errno=0;
  long v=std::strtol(text,&end,10);
  if(errno||end==text||*end||v<1||v>INT_MAX)
    throw std::runtime_error("expected positive int32 parameter");
  return int(v);
}

void PetrinetOnDevice(int n,int steps,int trajectories,float* vars,int* maxs,
                      long long& kernel_time) {
  int count=2*n*n;
  int unit_size=count*5+8;
  int block_num=MAX_DEVICE_MEM/unit_size;
  std::printf("Number of thread blocks: %d\n",block_num);
  std::fflush(stdout);
  int teams=trajectories<block_num?trajectories:block_num;
  // Original CUDA-sized workspace, with one independent slice per logical team.
  // Conflict stamps survive subsequent batches for the same local team ID.
  // Define only the initially uninitialized allocation as zero (documented P1).
  std::vector<unsigned char> places(size_t(count)*teams);
  std::vector<int> conflict(size_t(count)*teams);
  const char* progress_path=std::getenv("PNS_PROGRESS");
  FILE* progress=progress_path?std::fopen(progress_path,"a"):nullptr;
  if(progress_path&&!progress)throw std::runtime_error("cannot open progress log");
  int offset=0;
  while(offset<trajectories) {
    int batch=trajectories-offset<block_num?trajectories-offset:block_num;
    // Original signed expression overflows on later standard batches. Preserve
    // the CUDA/host uint32 bit pattern with explicitly defined modulo arithmetic.
    uint32 seed=uint32(5489)*uint32(offset+1);
    auto begin=std::chrono::steady_clock::now();
    for(int team=0;team<batch;++team)
      PetrinetKernel(places.data()+size_t(team)*count,conflict.data()+size_t(team)*count,vars[offset+team],
                     maxs[offset+team],n,steps,seed+uint32(team));
    auto end=std::chrono::steady_clock::now();
    kernel_time+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count();
    offset+=batch;
    if(progress) {
      std::fprintf(progress,"completed_trajectories=%d total=%d kernel_ns=%lld\n",
                   offset,trajectories,kernel_time);
      std::fflush(progress);
    }
  }
  if(progress)std::fclose(progress);
}

#ifndef PNS_NO_MAIN
int main(int argc,char** argv) try {
  if(argc!=4) {
    std::fprintf(stderr,"Usage: %s N S T\nN: the place-transition grid is 2nX2n\n"
      "S: the maximum steps in a trajectory\nT: number of trajectories\n",argv[0]);
    return 1;
  }
  int n=positive_int(argv[1]),steps=positive_int(argv[2]),t=positive_int(argv[3]);
  // Packed source initializes only full four-byte words: even N is its stated
  // precondition. Do not silently simulate a different odd-grid algorithm.
  long long count=2LL*n*n;
  if((n&1)||count>(MAX_DEVICE_MEM-8)/5||steps>INT_MAX-324)
    throw std::runtime_error("unsupported packed even grid or int32 step/workspace bounds");
  std::vector<float> vars(t);
  std::vector<int> maxs(t);
  long long kernel=0;
  auto begin=std::chrono::steady_clock::now();
  PetrinetOnDevice(n,steps,t,vars.data(),maxs.data(),kernel);
  auto end=std::chrono::steady_clock::now();
  long long elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count();
  std::printf("Total kernel execution time: %.2f s\n",kernel*1e-9);
  std::printf("Total device execution time: %.2f s\n",elapsed*1e-9);
  float results[4]; compute_statistics(vars.data(),maxs.data(),t,results);
  for(float r:results)if(!std::isfinite(r))throw std::runtime_error("nonfinite statistics");
  std::printf("petri N=%d S=%d T=%d\n",n,steps,t);
  std::printf("mean_vars: %f    var_vars: %f\n",results[0],results[1]);
  std::printf("mean_maxs: %f    var_maxs: %f\n",results[2],results[3]);
  const char* output=std::getenv("PNS_RESULTS");
  if(output) {
    FILE* f=std::fopen(output,"wb");
    if(!f)throw std::runtime_error("cannot open result export");
    bool ok=std::fwrite(vars.data(),sizeof(float),t,f)==size_t(t);
    ok=std::fwrite(maxs.data(),sizeof(int),t,f)==size_t(t)&&ok;
    if(std::fclose(f)||!ok)throw std::runtime_error("cannot write result export");
  }
  return 0;
} catch(const std::exception& e) {
  std::fprintf(stderr,"PNS error: %s\n",e.what());return 1;
}
#endif
