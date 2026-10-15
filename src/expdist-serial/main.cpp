#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <cstdint>
#include <cerrno>
#include <climits>
#include <limits>
#include <cstring>
#include <string>
#include "kernel.h"

template <typename FP, int dim>
FP host_cost (FP *A, FP *B, FP *scale_A, FP *scale_B, int m, int n) {
  double sum = 0;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      FP dist = 0;
      for (int d = 0; d < dim; d++) {
        dist += (A[i + d * m] - B[j + d * n]) *
                (A[i + d * m] - B[j + d * n]);
      }
      sum += exp(-dist/(scale_A[i] + scale_B[j]));
    }
  }
  return sum;
}

template <typename FP>
void test(const int size, const int repeat) {

  const int nblocks = ((size + block_size_x * tile_size_x - 1) / (block_size_x * tile_size_x)) *
                      ((size + block_size_y * tile_size_y - 1) / (block_size_y * tile_size_y));

  size_t point_size_bytes = sizeof(FP) * size * 2;
  size_t scale_size_bytes = sizeof(FP) * size * 2;
  size_t cost_size_bytes = sizeof(FP) * nblocks;

  FP *A = (FP*) malloc (point_size_bytes);
  FP *B = (FP*) malloc (point_size_bytes);
  if(!A||!B){free(A);free(B);fprintf(stderr,"Allocation failed\n");exit(1);}
  for (int i = 0; i < size * 2; i++) {
    A[i] = 1;
    B[i] = 0;
  }

  FP *scaleA = (FP*) malloc (scale_size_bytes);
  FP *scaleB = (FP*) malloc (scale_size_bytes);
  if(!scaleA||!scaleB){free(A);free(B);free(scaleA);free(scaleB);fprintf(stderr,"Allocation failed\n");exit(1);}
  for (int i = 0; i < size; i++) {
    scaleA[i] = 1;
    scaleB[i] = 1;
  }

  FP *cost = (FP*) malloc (cost_size_bytes);
  if(!scaleA||!scaleB||!cost){free(A);free(B);free(scaleA);free(scaleB);free(cost);fprintf(stderr,"Allocation failed\n");exit(1);}

  {
    const int nblocks = ((size + block_size_x * tile_size_x - 1) / (block_size_x * tile_size_x)) *
                        ((size + block_size_y * tile_size_y - 1) / (block_size_y * tile_size_y));

    FP output;

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      distance<FP>(A, B, size, size, scaleA, scaleB, cost);  
      output = reduce_cross_term<FP>(cost, size, size, nblocks);  
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time %f (s)\n", (time * 1e-9f) / repeat);

    printf("    device result: %lf\n", (double)output);

    if(const char*prefix=getenv("EXPDIST_DUMP")){
      std::string path=std::string(prefix)+"."+std::to_string(sizeof(FP))+".bin";
      FILE*f=fopen(path.c_str(),"wb");if(!f){perror("dump");exit(1);}
      uint32_t h[5]={0x45585031u,uint32_t(size),uint32_t(nblocks),uint32_t(sizeof(FP)),uint32_t(repeat)};
      bool ok=fwrite(h,sizeof(h),1,f)==1&&fwrite(&output,sizeof(FP),1,f)==1&&
        fwrite(A,sizeof(FP),size*2,f)==size_t(size*2)&&fwrite(B,sizeof(FP),size*2,f)==size_t(size*2)&&
        fwrite(scaleA,sizeof(FP),size,f)==size_t(size)&&fwrite(scaleB,sizeof(FP),size,f)==size_t(size)&&
        fwrite(cost,sizeof(FP),nblocks,f)==size_t(nblocks);
      if(fclose(f))ok=false;
      if(!ok){fprintf(stderr,"Dump failed\n");exit(1);}
    }

    output = host_cost<FP, 2>(A, B, scaleA, scaleB, size, size);
    printf("      host result: %lf\n", (double)output);

    printf("analytical result: %lf\n\n", double(size) * size * exp(-1.0));
  }

  free(A);
  free(B);
  free(cost);
  free(scaleA);
  free(scaleB);
} 

int main(int argc, char* argv[]) {
  if (argc != 3) {
    printf("Usage ./%s <size> <repeat>\n", argv[0]);
    return 1;
  }

  int args[2];
  for(int i=0;i<2;++i){char*end=nullptr;errno=0;long v=strtol(argv[i+1],&end,10);
    if(errno||!argv[i+1][0]||*end||v<1||v>INT_MAX/2){fprintf(stderr,"Positive bounded integer required\n");return 1;}args[i]=int(v);}
  const int size=args[0],repeat=args[1];
  uint64_t groups=((uint64_t(size)+127)/128)*((uint64_t(size)+31)/32);
  if(groups>INT_MAX||uint64_t(size)*2>SIZE_MAX/sizeof(double)){fprintf(stderr,"Unsupported dimensions\n");return 1;}

  printf("Test single precision\n");
  test<float>(size, repeat);

  printf("Test double precision\n");
  test<double>(size, repeat);

  return 0;
}
