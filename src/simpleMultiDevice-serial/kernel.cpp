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
#include "functions.h"
#include <cstring>
std::uint64_t kernel_calls=0,transfer_calls=0;
#if defined(__GNUC__)
__attribute__((noinline,noipa))
#endif
void copy_buffer(float* out,const float* input,int n) {
  ++transfer_calls;std::memcpy(out,input,std::size_t(n)*sizeof(float));
}
#if defined(__GNUC__)
__attribute__((noinline,noipa))
#endif
void reduce_kernel(float* out,const float* input,int n) {
  ++kernel_calls;
  for(int block=0;block<32;++block)for(int lane=0;lane<256;++lane) {
    const int tid=block*256+lane,threadN=32*256;
    float sum=0;
    for(int pos=tid;pos<n;pos+=threadN)sum+=input[pos];
    out[tid]=sum;
  }
}
