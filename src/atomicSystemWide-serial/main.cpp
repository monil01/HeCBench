/* Copyright 1993-2016 NVIDIA Corporation. All rights reserved.
 * Upstream source notice refers to the associated NVIDIA EULA; see NOTICE. */
#include "kernels.h"
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
int main(int argc,char**argv){
  if(argc!=2){std::printf("Usage: %s <loop count within the kernel>\n",argv[0]);return 1;}
  errno=0;char*end=nullptr;long parsed=std::strtol(argv[1],&end,10);
  if(errno||end==argv[1]||*end||parsed<=0||parsed>INT_MAX){std::fprintf(stderr,"Invalid positive loop count\n");return 1;}
  const int loops=static_cast<int>(parsed);
  Word state[10],initial[10],gpu[10];initial_state(state);std::memcpy(initial,state,40);
  Counters g,c;
  std::printf("Serial canonical projection: GPU logical phase then CPU; no system-memory/concurrency test\n");
  const auto start=std::chrono::steady_clock::now();
  gpu_phase(state,number_of_blocks,threads_per_block,loops,g);
  std::memcpy(gpu,state,40);
  cpu_phase(state,number_of_blocks*threads_per_block,loops,c);
  const auto endtime=std::chrono::steady_clock::now();
  const double elapsed=std::chrono::duration<double>(endtime-start).count();
  std::printf("Execution time of serial canonical kernels: %.9f (s)\n",elapsed);
  bool ok=verify(state,2*number_of_blocks*threads_per_block,loops);
  if(!state_io(initial,gpu,state,loops,g,c))ok=false;
  std::printf("systemWideAtomics completed, returned %s \n",ok?"OK":"ERROR!");
  return ok?0:1;
}
