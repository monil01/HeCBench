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
#include "conv.h"
#include <cerrno>
#include <climits>
#include <cstdint>

static bool dump_array(const char*prefix,const char*suffix,const float*data,size_t n){
  char path[4096];int count=snprintf(path,sizeof(path),"%s.%s.bin",prefix,suffix);
  if(count<0||count>=int(sizeof(path)))return false;
  FILE*f=fopen(path,"wb");if(!f)return false;
  bool ok=fwrite(data,sizeof(float),n,f)==n;if(fclose(f))ok=false;return ok;
}


int main(int argc, char **argv)
{
  if (argc != 4) {
    printf("Usage: %s <image width> <image height> <repeat>\n", argv[0]); 
    return 1;
  }
  long args[3];
  for(int j=0;j<3;++j){char *end=nullptr;errno=0;args[j]=strtol(argv[j+1],&end,10);
    if(errno||!argv[j+1][0]||*end||args[j]<=0||args[j]>INT_MAX){fprintf(stderr,"Invalid positive integer\n");return 1;}}
  if(args[0]%128||args[1]%64||args[0]>INT_MAX/args[1]){fprintf(stderr,"Unsupported tile/index dimensions\n");return 1;}
  const unsigned int imageW=args[0],imageH=args[1];
  const int numIterations=args[2];
  const size_t pixels=size_t(imageW)*imageH;

  float* h_Kernel    = (float*)malloc(KERNEL_LENGTH * sizeof(float));
  float* h_Input     = (float*)malloc(pixels * sizeof(float));
  float* h_Buffer    = (float*)malloc(pixels * sizeof(float));
  float* h_OutputCPU = (float*)malloc(pixels * sizeof(float));
  float* h_OutputGPU = (float*)malloc(pixels * sizeof(float));

  if(!h_Kernel||!h_Input||!h_Buffer||!h_OutputCPU||!h_OutputGPU){
    free(h_Kernel);free(h_Input);free(h_Buffer);free(h_OutputCPU);free(h_OutputGPU);
    fprintf(stderr,"Allocation failed\n");return 1;
  }
  srand(2009);
  for(unsigned int i = 0; i < KERNEL_LENGTH; i++)
    h_Kernel[i] = (float)(rand() % 16);

  for(unsigned int i = 0; i < imageW * imageH; i++)
    h_Input[i] = (float)(rand() % 16);

  {
    //Just a single run or a warmup iteration
    convolutionRows(
        h_Buffer,
        h_Input,
        h_Kernel,
        imageW,
        imageH,
        imageW);

    convolutionColumns(
        h_OutputGPU,
        h_Buffer,
        h_Kernel,
        imageW,
        imageH,
        imageW);

    auto start = std::chrono::steady_clock::now();

    for(int iter = 0; iter < numIterations; iter++) {
      convolutionRows(
          h_Buffer,
          h_Input,
          h_Kernel,
          imageW,
          imageH,
          imageW);

      convolutionColumns(
          h_OutputGPU,
          h_Buffer,
          h_Kernel,
          imageW,
          imageH,
          imageW);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time %f (s)\n", (time * 1e-9f) / numIterations);
  }

  const char*dump=getenv("CONVOLUTION_SERIAL_DUMP");
  bool dump_ok=true;
  if(dump)dump_ok=dump_array(dump,"kernel",h_Kernel,KERNEL_LENGTH)&&
      dump_array(dump,"input",h_Input,pixels)&&dump_array(dump,"row",h_Buffer,pixels)&&dump_array(dump,"out",h_OutputGPU,pixels);
  printf("Comparing against Host/C++ computation...\n"); 
  convolutionRowHost(h_Buffer, h_Input, h_Kernel, imageW, imageH, KERNEL_RADIUS);
  convolutionColumnHost(h_OutputCPU, h_Buffer, h_Kernel, imageW, imageH, KERNEL_RADIUS);
  double sum = 0, delta = 0;
  double L2norm;
  for(unsigned int i = 0; i < imageW * imageH; i++){
    delta += (h_OutputCPU[i] - h_OutputGPU[i]) * (h_OutputCPU[i] - h_OutputGPU[i]);
    sum += h_OutputCPU[i] * h_OutputCPU[i];
  }
  L2norm = sqrt(delta / sum);
  if(dump)dump_ok=dump_array(dump,"gold",h_OutputCPU,pixels)&&dump_ok;
  printf("Relative L2 norm: %.3e\n\n", L2norm);

  free(h_OutputGPU);
  free(h_OutputCPU);
  free(h_Buffer);
  free(h_Input);
  free(h_Kernel);

  printf("%s\n", L2norm < 1e-6 ? "PASS" : "FAIL");
  if(!dump_ok){fprintf(stderr,"Output dump failed\n");return 1;}
  return 0;
}
