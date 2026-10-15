/*
 * Copyright 1993-2015 NVIDIA Corporation. All rights reserved.
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 */
// Scalar adaptation of ../atomicIntrinsics-cuda/kernel.h; see README provenance.
#include "kernels.h"
#include "word.h"
template <class T>
void testKernelSerial(T *data, size_t len)
{
  // CUDA block*256+lane in canonical ascending order; padded lanes return.
  for (size_t tid = 0; tid < len; ++tid) {
    data[0] = word(uint32_t(data[0]) + UINT32_C(10), data);
    data[1] = word(uint32_t(data[1]) - UINT32_C(10), data);
    T index = word(uint32_t(tid), data);
    data[2] = data[2] > index ? data[2] : index;
    data[3] = data[3] < index ? data[3] : index;
    data[4] = word(uint32_t(data[4]) & uint32_t(2*tid+7), data);
    data[5] = word(uint32_t(data[5]) | source_shift(tid), data);
    data[6] = word(uint32_t(data[6]) ^ uint32_t(tid), data);
    unsigned int inc = (unsigned int)data[7];
    data[7] = word((inc >= 17U) ? 0U : inc+1U, data);
    unsigned int dec = (unsigned int)data[8];
    data[8] = word(((dec==0U)||(dec>137U)) ? 137U : dec-1U, data);
  }
}
template void testKernelSerial<int>(int*, size_t);
template void testKernelSerial<unsigned int>(unsigned int*, size_t);
