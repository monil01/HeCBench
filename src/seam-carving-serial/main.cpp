#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include "carver.h"
#define STBI_NO_SIMD
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

int main(int argc,char **argv) {
  if(argc<3) {
    std::printf("Usage: %s <file> <number of seams to remove> [options]\nvalid options:\n-u\tupdate costs instead of recomputing them\n-a\tapproximate computation\n",argv[0]);
    return 1;
  }
  char *check;
  long count=std::strtol(argv[2],&check,10);
  if(check==argv[2]) {std::puts("ERROR: can't convert string to number, exiting."); return 1;}
  int w,h,components;
  unsigned char *image=stbi_load(argv[1],&w,&h,&components,0);
  if(!image) {
    std::printf("ERROR: can't load image \"%s\", exiting.\nReason: %s\n",argv[1],stbi_failure_reason()); return 1;
  }
  if(components!=3) {
    std::puts("ERROR: image does not have 3 components (RGB), exiting."); stbi_image_free(image); return 1;
  }
  if(count<0 || count>=w) {
    std::puts("ERROR: number of seams to remove is invalid, exiting."); stbi_image_free(image); return 1;
  }
  Mode mode=STANDARD;
  if(argc>=4) {
    if(std::strcmp(argv[3],"-u")==0) {mode=UPDATE; std::puts("update mode selected.");}
    else if(std::strcmp(argv[3],"-a")==0) {mode=APPROX; std::puts("approximation mode selected.");}
    else std::puts("an invalid option was specified and will be ignored. Valid options are: -u, -a.");
  }
  std::puts("Image loaded. Resizing...");
  std::vector<Pixel> input((size_t)w*h);
  for(size_t i=0;i<input.size();++i) input[i]={image[3*i],image[3*i+1],image[3*i+2]};
  stbi_image_free(image);
  Carver carver(w,h,input);
  if(mode==UPDATE) carver.compute_costs();
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<count;++i) carver.iteration(mode);
  auto end=std::chrono::steady_clock::now();
  float time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Execution time of seam carver kernels: %f (ms)\n",time*1e-6f);
  std::vector<unsigned char> output((size_t)3*carver.current_w*h);
  for(int r=0;r<h;++r) for(int c=0;c<carver.current_w;++c) {
    Pixel p=carver.pixels[(size_t)r*w+c]; size_t i=3*((size_t)r*carver.current_w+c);
    output[i]=p.r; output[i+1]=p.g; output[i+2]=p.b;
  }
  std::puts("Image resized\nSaving in resized.bmp...");
  int success=stbi_write_bmp("resized.bmp",carver.current_w,h,3,output.data());
  std::puts(success ? "Success\nPASS" : "Failed\nFAIL");
  return success ? 0 : 1;
}
