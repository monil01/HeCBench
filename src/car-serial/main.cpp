// Modified 2026-10-15 from car-omp: serial driver; GPLv3, see LICENSE.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>
#include "kernels.h"
#include "evidence.h"

static int positive(const char *text) {
  char *end=nullptr;errno=0;long value=std::strtol(text,&end,10);
  if(errno||!*text||*end||value<=0||value>INT_MAX)return 0;
  return int(value);
}
int main(int argc,char **argv) {
  if(argc!=2&&argc!=8) {std::printf("Usage: %s <repeat> [B C H W image_w image_h]\n",argv[0]);return 1;}
  const int repeat=positive(argv[1]);if(!repeat)return 1;
  params p={128,3,480,640,9,1024,1024};
  if(argc==8) {
    p.output_dim_b=positive(argv[2]);p.output_dim_c=positive(argv[3]);
    p.output_dim_h=positive(argv[4]);p.output_dim_w=positive(argv[5]);
    p.image_w=positive(argv[6]);p.image_h=positive(argv[7]);
  }
  const int dim_b=p.output_dim_b,dim_c=p.output_dim_c;
  const int dim_h=p.output_dim_h,dim_w=p.output_dim_w;
  const int kernels_size=p.kernel_size,img_w=p.image_w,img_h=p.image_h,padding=1;
  if(!dim_b||!dim_c||!dim_h||!dim_w||img_w<3||img_h<3)return 1;
  // Preserve all source int-index arithmetic within its defined domain.
  long double image_forecast=(long double)dim_b*dim_c*(img_w+1.L)*(img_h+1.L);
  long double offset_forecast=(long double)dim_b*kernels_size*dim_w*dim_h;
  long double output_forecast=(long double)dim_b*dim_c*dim_w*dim_h;
  if(image_forecast>INT_MAX||offset_forecast>INT_MAX||output_forecast>INT_MAX)return 1;
  size_t image_size=dim_b*dim_c*(img_w+padding)*(img_h+padding);
  size_t offset_size=dim_b*kernels_size*dim_w*dim_h;
  size_t kernel_size=dim_b*kernels_size*dim_w*dim_h;
  size_t output_size=dim_b*dim_c*dim_w*dim_h;
  float *img=(float*)std::malloc(sizeof(float)*image_size);
  float *offsets_h=(float*)std::malloc(sizeof(float)*offset_size);
  float *offsets_v=(float*)std::malloc(sizeof(float)*offset_size);
  float *kernel=(float*)std::malloc(sizeof(float)*kernel_size);
  float *output=(float*)std::malloc(sizeof(float)*output_size);
  float *output_ref=(float*)std::malloc(sizeof(float)*output_size);
  if(!img||!offsets_h||!offsets_v||!kernel||!output||!output_ref) {
    std::fprintf(stderr,"allocation failure\n");return 2;
  }
  unsigned long long seed=123;
  for(size_t i=0;i<image_size;++i)img[i]=(unsigned char)(256*LCG_random_double(&seed));
  for(size_t i=0;i<kernel_size;++i)kernel[i]=(unsigned char)(256*LCG_random_double(&seed));
  for(size_t i=0;i<offset_size;++i) {
    offsets_h[i]=LCG_random_double(&seed);
    offsets_v[i]=LCG_random_double(&seed);
  }
  Evidence evidence(repeat,p,image_size,offset_size,output_size,seed);
  evidence.observe(1,0,img,image_size);evidence.observe(2,0,kernel,kernel_size);
  evidence.observe(3,0,offsets_h,offset_size);evidence.observe(4,0,offsets_v,offset_size);
  long long time=0;
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<repeat;++i) {
    auto call_start=evidence.ledger?std::chrono::steady_clock::now():start;
    car(img,kernel,offsets_h,offsets_v,output,p,1,padding,output_size);
    if(evidence.ledger) {
      time+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-call_start).count();
      evidence.observe(5,i,output,output_size);
    }
  }
  auto end=std::chrono::steady_clock::now();
  if(!evidence.ledger)time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  printf("Average kernel execution time %f (s)\n",time*1e-9f/repeat);
  reference(img,kernel,offsets_h,offsets_v,output_ref,p,1,padding);
  evidence.observe(6,0,output_ref,output_size);
  float rmse=0;
  for(size_t i=0;i<output_size;++i)
    rmse+=(output_ref[i]-output[i])*(output_ref[i]-output[i]);
  printf("RMSE: %f\n",sqrtf(rmse/output_size));std::fflush(stdout);
  evidence.finish(sqrtf(rmse/output_size));
  std::free(img);std::free(offsets_h);std::free(offsets_v);
  std::free(kernel);std::free(output);std::free(output_ref);
  return 0; // Original has no numerical PASS threshold/return criterion.
}
