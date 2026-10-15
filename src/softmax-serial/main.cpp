#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cmath>

#include <cerrno>
#include <climits>
#include <cstdint>
#include "kernel.h"
#include "state_io.h"

int main(int argc, char* argv[]) {
  if (argc != 4 && argc != 5) {
    printf("Usage: %s <number of slices> <slice size> [<impl>] <repeat>\n", argv[0]);
    return 1;
  }

  setvbuf(stdout,nullptr,_IOLBF,0);
  int args[4]={};
  for(int k=1;k<argc;++k){
    errno=0;char* tail=nullptr;long value=strtol(argv[k],&tail,10);
    bool selector=argc==5&&k==3;
    if(errno||tail==argv[k]||*tail||value<0||(!selector&&value==0)||value>INT_MAX||
       (selector&&value>1)||argv[k][0]<'0'||argv[k][0]>'9'){
      fprintf(stderr,"Invalid softmax dimensions, selector or repeat\n");return 1;
    }
    args[k-1]=int(value);
  }
  int numSlice=args[0],sliceSize=args[1],repeat=argc==5?args[3]:args[2];
  if(numSlice>INT_MAX/sliceSize){fprintf(stderr,"Softmax shape overflow\n");return 1;}
  int numElem=numSlice*sliceSize;
  if(std::size_t(numElem)>(SIZE_MAX-1023)/sizeof(float)){
    fprintf(stderr,"Softmax allocation size overflow\n");return 1;
  }
  // Round allocation capacity ONLY; no input/RNG/iteration padding is added.
  std::size_t bytes=std::size_t(numElem)*sizeof(float);
  std::size_t aligned_bytes=(bytes+1023)/1024*1024;

  float* input = (float*) aligned_alloc(1024, aligned_bytes);
  float* output_gpu = (float*) aligned_alloc(1024, aligned_bytes);
  float* output_cpu = (float*) aligned_alloc(1024, aligned_bytes);

  if(!input||!output_gpu||!output_cpu){
    fprintf(stderr,"Softmax allocation failed\n");free(input);free(output_gpu);free(output_cpu);return 1;
  }
  int status=0;
  srand(2);
  for (int i = 0; i < numSlice; i++)
    for (int j = 0; j < sliceSize; j++)
      input[i*sliceSize+j] = rand() % 13; 

  {
    auto start = std::chrono::steady_clock::now();
  
    for (int n = 0; n < repeat; n++) {
      softMax(numSlice,sliceSize,input,output_gpu);
    }
  
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time: %f (ms)\n", (time * 1e-6f) / repeat);
  }

  // verification
  bool ok = true;
  softMax_cpu(numSlice, sliceSize, input, output_cpu);
  for (int i = 0; i < numElem; i++) {
    if (!std::isfinite(output_cpu[i]) || !std::isfinite(output_gpu[i]) || fabsf(output_cpu[i] - output_gpu[i]) > 1e-3) {
      printf("@index %d host: %f device: %f\n", i, output_cpu[i], output_gpu[i]);
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
  if(!ok)status=1;
  if(!softmax_state(input,output_gpu,output_cpu,numSlice,sliceSize,repeat))status=1;

  free(input);
  free(output_cpu);
  free(output_gpu);
  return status;
}
