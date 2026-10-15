/* Copyright (c) 2020 Advanced Micro Devices, Inc. See LICENSE. */
#include "stats.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
TimingStats timing_stats(const std::array<float,TOTAL_RUN_COUNT>& results,int batch){
  if(batch<=0){std::fprintf(stderr,"Invalid timing batch\n");std::exit(EXIT_FAILURE);}
  float total_us=0.0f,mean_us=0.0f,stddev_us=0.0f;
  for(int i=WARMUP_RUN_COUNT;i<TOTAL_RUN_COUNT;++i)
    total_us+=(results[i]*1000.0f)/(float)batch;
  mean_us=total_us/(float)TIMING_RUN_COUNT;
  total_us=0.0f;
  for(int i=WARMUP_RUN_COUNT;i<TOTAL_RUN_COUNT;++i){
    float dev_us=((results[i]*1000.0f)/(float)batch)-mean_us;
    total_us+=dev_us*dev_us;
  }
  stddev_us=std::sqrt(total_us/(float)TIMING_RUN_COUNT);
  return {mean_us,stddev_us};
}
