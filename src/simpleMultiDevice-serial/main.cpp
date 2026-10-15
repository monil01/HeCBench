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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <exception>
#include <cerrno>
#include <climits>
#include <cmath>
#include <chrono>
#ifndef MAX_GPU_COUNT
#define MAX_GPU_COUNT 8
#endif
static_assert(MAX_GPU_COUNT>=1 && MAX_GPU_COUNT<=8,"source default maximum8 logical plans");
struct Plan {int n;std::vector<float> host,device,partial_device,partial_host;float sum;};
static bool parse(const char* x,int& result) {
  errno=0;char* end;long value=std::strtol(x,&end,10);
  if(errno||!*x||*end||value<1||value>INT_MAX)return false;
  result=static_cast<int>(value);return true;
}
static bool field(FILE* f,const void* data,std::size_t n,bool compare) {
  if(!compare)return std::fwrite(data,1,n,f)==n;
  const unsigned char* p=(const unsigned char*)data;unsigned char buffer[65536];
  while(n){std::size_t k=n<sizeof(buffer)?n:sizeof(buffer);if(std::fread(buffer,1,k,f)!=k||std::memcmp(buffer,p,k))return false;p+=k;n-=k;}return true;
}
int main(int argc,char** argv) {
  int repeat,slots=MAX_GPU_COUNT<4?MAX_GPU_COUNT:4;
  if(argc!=2||!parse(argv[1],repeat)){std::printf("Usage: %s <repeat>\n",argv[0]);return 1;}
  if(const char* env=std::getenv("SMD_DEVICES"))if(!parse(env,slots)||slots>MAX_GPU_COUNT)return 1;
  const char* capture=std::getenv("SMD_CAPTURE");const char* compare=std::getenv("SMD_COMPARE");
  if(capture&&compare)return 2;
  std::uint64_t forecast=40+8*slots+std::uint64_t(DATA_N)*4+std::uint64_t(repeat)*(4+std::uint64_t(slots)*ACCUM_N*4)+4*slots+4+8+8+16;
  if((capture||compare)&&forecast>500000000){std::fprintf(stderr,"capture budget exceeded\n");return 2;}
  FILE* file=nullptr;bool read=compare!=nullptr;
  if(capture||compare){file=std::fopen(read?compare:capture,read?"rb":"wbx");if(!file)return 2;}
  try {
    Plan plan[8];
    std::printf("Starting simpleMultiDevice\nSerial CPU reference, logical GPU slots only\nGPU device count: %i\nGenerating input data of size %d ...\n\n",slots,DATA_N);
    if(file){std::uint64_t h[5]={UINT64_C(0x534d443030303031),DATA_N,(unsigned)repeat,(unsigned)slots,ACCUM_N};if(!field(file,h,sizeof(h),read)){std::fclose(file);return 2;}}
    // Source has no srand: explicit fresh-process standard seed1 preserves it.
    std::srand(1);
    for(int p=0;p<slots;++p) {
      plan[p].n=DATA_N/slots+(p<DATA_N%slots);
      plan[p].host.resize(plan[p].n);plan[p].device.resize(plan[p].n);
      plan[p].partial_device.resize(ACCUM_N);plan[p].partial_host.resize(ACCUM_N);
      for(int j=0;j<plan[p].n;++j)plan[p].host[j]=(float)std::rand()/(float)RAND_MAX;
      if(file){std::uint64_t n=plan[p].n;if(!field(file,&n,8,read)||!field(file,plan[p].host.data(),std::size_t(n)*4,read)){std::fclose(file);return 2;}}
    }
    std::printf("Computing with %d GPUs...\n",slots);
    std::int64_t elapsed=0;
    for(int k=0;k<repeat;++k) {
      auto start=std::chrono::steady_clock::now();
      for(int p=0;p<slots;++p) {
        // Same H2D-input -> kernel -> D2H-partials source stream order, EACH iteration.
        copy_buffer(plan[p].device.data(),plan[p].host.data(),plan[p].n);
        reduce_kernel(plan[p].partial_device.data(),plan[p].device.data(),plan[p].n);
        copy_buffer(plan[p].partial_host.data(),plan[p].partial_device.data(),ACCUM_N);
      }
      // All logical streams complete under this sequential serialization.
      auto stop=std::chrono::steady_clock::now();
      elapsed+=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
      if(file) {
        std::uint32_t call=k;if(!field(file,&call,4,read)){std::fclose(file);return 2;}
        for(int p=0;p<slots;++p) {
          if(std::memcmp(plan[p].host.data(),plan[p].device.data(),std::size_t(plan[p].n)*4)||std::memcmp(plan[p].partial_host.data(),plan[p].partial_device.data(),ACCUM_N*4)||!field(file,plan[p].partial_host.data(),ACCUM_N*4,read)){std::fclose(file);return 2;}
        }
      }
    }
    std::printf("  Average GPU Processing time: %f (us)\n\n",elapsed*1e-3f/repeat);
    float sumGPU=0;
    for(int p=0;p<slots;++p) {
      float sum=0;for(int j=0;j<ACCUM_N;++j)sum+=plan[p].partial_host[j];
      plan[p].sum=sum;sumGPU+=sum;
    }
    std::printf("Computing with Host CPU...\n\n");
    double sumCPU=0;for(int p=0;p<slots;++p)for(int j=0;j<plan[p].n;++j)sumCPU+=plan[p].host[j];
    double diff=std::fabs(sumCPU-sumGPU)/std::fabs(sumCPU);
    std::printf("Comparing GPU and Host CPU results...\n  GPU sum: %f\n  CPU sum: %f\n  Relative difference: %E \n\n",sumGPU,sumCPU,diff);
    bool ok=std::isfinite(sumGPU)&&std::isfinite(sumCPU)&&std::isfinite(diff)&&diff<1e-5&&kernel_calls==std::uint64_t(repeat)*slots&&transfer_calls==2*kernel_calls;
    if(file) {
      for(int p=0;p<slots;++p)if(!field(file,&plan[p].sum,4,read))ok=false;
      if(!field(file,&sumGPU,4,read)||!field(file,&sumCPU,8,read)||!field(file,&diff,8,read)||!field(file,&kernel_calls,8,read)||!field(file,&transfer_calls,8,read))ok=false;
      if(read&&(std::fgetc(file)!=EOF||std::ferror(file)))ok=false;
      if(std::fclose(file)!=0)ok=false;
    }
    std::fprintf(stderr,"SMD_LEDGER slots=%d repeat=%d kernels=%llu transfers=%llu logical_inputs=%llu input_alias_wholecompared=%d partial_alias_wholecompared=%d\n",slots,repeat,(unsigned long long)kernel_calls,(unsigned long long)transfer_calls,(unsigned long long)(std::uint64_t(DATA_N)*repeat),file?1:0,file?1:0);
    return ok?0:2;
  }catch(const std::exception& e){std::fprintf(stderr,"allocation/runtime: %s\n",e.what());if(file)std::fclose(file);return 2;}
}
