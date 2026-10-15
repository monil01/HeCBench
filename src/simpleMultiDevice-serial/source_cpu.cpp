/*
 * Copyright 1993-2015 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */
// Mechanically equivalent original CUDA kernel on host, flattened logical tids.
// Independent exact integer data-sum oracle is separate in accuracy.cpp.
#include "functions.h"
void source_partials(float* out,const float* input,int n) {
  for(int tid=0;tid<ACCUM_N;++tid) {
    float sum=0;
    for(int pos=tid;pos<n;pos+=ACCUM_N)sum+=input[pos];
    out[tid]=sum;
  }
}
