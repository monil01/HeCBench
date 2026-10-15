// Modified 2026-10-15 from vote-cuda; original NVIDIA terms in LICENSE.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <climits>
#include <cerrno>
#include "reference.h"
#include "kernels.h"
#include "evidence.h"

static_assert(sizeof(unsigned int)==4 && sizeof(int)==4 && sizeof(bool)==1,
              "validated source representation context");

// Exactly the 224 source-written warm fields. Never read/capture the 64
// uninitialized-in-CUDA first-two-warps offset+2 slots.
static void pack_defined_warm(const bool *info,unsigned char *packed) {
  int cursor=0;
  for(int tx=0;tx<96;++tx) {
    packed[cursor++]=info[tx*3];
    packed[cursor++]=info[tx*3+1];
    if(tx>=64)packed[cursor++]=info[tx*3+2];
  }
}

static long long run_phase(int kind,int phase,int repeat,const unsigned int *input,
                           unsigned int *result,bool *info,Evidence &evidence) {
  const bool timed=phase==1;
  evidence.begin(kind,phase,repeat);
  std::chrono::steady_clock::time_point outer{},start{};
  if(timed && !evidence.file)outer=std::chrono::steady_clock::now();
  long long elapsed=0;
  for(int iteration=0;iteration<repeat;++iteration) {
    if(timed && evidence.file)start=std::chrono::steady_clock::now();
    if(kind==0)vote_any_step(input,result);
    else if(kind==1)vote_all_step(input,result);
    else vote_mixed_step(info);
    if(timed && evidence.file)
      elapsed+=std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now()-start).count();
    if(evidence.file) {
      if(kind<2)evidence.observe(result);
      else if(phase==0) {
        unsigned char packed[224];pack_defined_warm(info,packed);evidence.observe(packed);
      } else evidence.observe(info);
    }
  }
  if(timed && !evidence.file)
    elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-outer).count();
  evidence.end();
  return elapsed;
}

int main(int argc,char **argv) {
  if(argc!=2) {std::printf("Usage: %s <repeat>\n",argv[0]);return 1;}
  char *end=nullptr;errno=0;long parsed=std::strtol(argv[1],&end,10);
  if(errno || !*argv[1] || *end || parsed<=0 || parsed>INT_MAX) {
    std::fprintf(stderr,"repeat must be a positive signed int\n");return 1;
  }
  const int repeat=int(parsed),warp_size=32;
  unsigned int input[VOTE_DATA_GROUP*warp_size],result[VOTE_DATA_GROUP*warp_size];
  genVoteTestPattern(input,VOTE_DATA_GROUP*warp_size);
  Evidence evidence(repeat,input);
  int error_count[3]={0,0,0};
  std::printf("\tRunning <<Vote.Any>> kernel1 ...\n");std::fflush(stdout);
  run_phase(0,0,repeat,input,result,nullptr,evidence);
  auto time=run_phase(0,1,repeat,input,result,nullptr,evidence);
  std::printf("\tkernel execution time: %f (s)\n",time*1e-9f);
  error_count[0]+=checkResultsVoteAnyKernel1(result,VOTE_DATA_GROUP*warp_size,warp_size);
  std::fflush(stdout);

  std::printf("\tRunning <<Vote.All>> kernel2 ...\n");std::fflush(stdout);
  run_phase(1,0,repeat,input,result,nullptr,evidence);
  time=run_phase(1,1,repeat,input,result,nullptr,evidence);
  std::printf("\tkernel execution time: %f (s)\n",time*1e-9f);
  error_count[1]+=checkResultsVoteAllKernel2(result,VOTE_DATA_GROUP*warp_size,warp_size);
  std::fflush(stdout);

  // P1: hidden, unobservable warm-storage initialization only. The observer
  // excludes the 64 source-unwritten warm slots despite their defined CPU zero.
  bool info[288]={};
  run_phase(2,0,repeat,input,result,info,evidence);
  std::memset(info,0,sizeof(info)); // original reset BEFORE timed mixed phase
  evidence.reset(info);
  std::printf("\tRunning <<Vote.Any>> kernel3 ...\n");std::fflush(stdout);
  time=run_phase(2,1,repeat,input,result,info,evidence);
  std::printf("\tkernel execution time: %f (s)\n",time*1e-9f);
  error_count[2]=checkResultsVoteAnyKernel3(info,warp_size*3);
  std::fflush(stdout);
  evidence.finish(error_count);
  return (error_count[0]==0 && error_count[1]==0 && error_count[2]==0)?EXIT_SUCCESS:EXIT_FAILURE;
}
