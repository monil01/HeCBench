/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include "DCT8x8.h"

void DCT8x8(
    float* d_Dst,
    const float* d_Src,
    unsigned int stride,
    unsigned int imageH,
    unsigned int imageW,
    int dir
);

bool Verify(const float* h_OutputGPU,
                  float* h_OutputCPU, 
            const float* h_Input, 
            const unsigned int stride,
            const unsigned int imageH,
            const unsigned int imageW,
            const int dir )
{
  printf("Comparing against Host/C++ computation...\n"); 
  DCT8x8CPU(h_OutputCPU, h_Input, stride, imageH, imageW, dir);
  double sum = 0, delta = 0;
  double L2norm;
  for(unsigned int i = 0; i < imageH; i++)
    for(unsigned int j = 0; j < imageW; j++){
      sum += h_OutputCPU[i * stride + j] * h_OutputCPU[i * stride + j];
      delta += (h_OutputGPU[i * stride + j] - h_OutputCPU[i * stride + j]) * 
               (h_OutputGPU[i * stride + j] - h_OutputCPU[i * stride + j]);
    }
  L2norm = sqrt(delta / sum);
  printf("Relative L2 norm: %.3e\n\n", L2norm);
  if (L2norm < 1E-6) 
    printf("PASS\n"); 
  else
    printf("FAIL\n");
  return L2norm < 1E-6;
}

////////////////////////////////////////////////////////////////////////////////
// Main program
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv)
{
  if (argc != 4) {
    printf("Usage: %s <image width> <image height> <repeat>\n", argv[0]);
    return 1;
  }
  unsigned long values[3];
  for (int i = 0; i < 3; ++i) {
    char *end;
    errno = 0;
    values[i] = strtoul(argv[i + 1], &end, 10);
    if (errno || !argv[i + 1][0] || *end || argv[i + 1][0] == '-' ||
        values[i] == 0 || values[i] > INT_MAX) {
      fprintf(stderr, "Arguments must be positive integers no larger than INT_MAX.\n");
      return 1;
    }
  }
  const unsigned int imageW = values[0];
  const unsigned int imageH = values[1];
  const int numIterations = values[2];
  if (imageW % BLOCK_SIZE || imageH % BLOCK_SIZE ||
      (size_t)imageH * imageW > UINT_MAX) {
    fprintf(stderr, "Image dimensions must be multiples of eight with at most UINT_MAX pixels.\n");
    return 1;
  }
  const unsigned int stride = imageW;

  printf("Allocating and initializing host memory...\n");
  float *h_Input, *h_OutputCPU, *h_OutputGPU;
  h_Input     = (float *)malloc(imageH * stride * sizeof(float));
  h_OutputCPU = (float *)malloc(imageH * stride * sizeof(float));
  h_OutputGPU = (float *)malloc(imageH * stride * sizeof(float));
  if (!h_Input || !h_OutputCPU || !h_OutputGPU) {
    fprintf(stderr, "Host allocation failed.\n");
    free(h_Input); free(h_OutputCPU); free(h_OutputGPU);
    return 1;
  }
  bool passed = true;

  srand(2009);
  for(unsigned int i = 0; i < imageH; i++)
    for(unsigned int j = 0; j < imageW; j++)
      h_Input[i * stride + j] = (float)rand() / (float)RAND_MAX;

{
  printf("Performing Forward DCT8x8 of %u x %u image on the CPU\n\n", imageH, imageW);

  int dir = DCT_FORWARD;

  auto start = std::chrono::steady_clock::now();

  for(int iter = 0; iter < numIterations; iter++)
    DCT8x8(
        h_OutputGPU,
        h_Input,
        stride,
        imageH,
        imageW,
        dir );

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average DCT8x8 kernel execution time %f (s)\n", (time * 1e-9f) / numIterations);


  passed &= Verify(h_OutputGPU, h_OutputCPU, h_Input, stride, imageH, imageW, dir);

  printf("Performing Inverse DCT8x8 of %u x %u image on the CPU\n\n", imageH, imageW);

  dir = DCT_INVERSE;

  start = std::chrono::steady_clock::now();

  for(int iter = 0; iter < numIterations; iter++)
    DCT8x8(
        h_OutputGPU,
        h_Input,
        stride,
        imageH,
        imageW,
        dir );

  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average IDCT8x8 kernel execution time %f (s)\n", (time * 1e-9f) / numIterations);


  passed &= Verify(h_OutputGPU, h_OutputCPU, h_Input, stride, imageH, imageW, dir);

}

  free(h_OutputGPU);
  free(h_OutputCPU);
  free(h_Input);

  return passed ? 0 : 1;
}
