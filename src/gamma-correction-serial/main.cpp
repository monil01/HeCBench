// Copyright © 2019 Intel Corporation
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include "ImgPixel.hpp"

// Literal original ImgFractal arithmetic, without the unused BMP container.
static double fractal_pixel(int width,int height,int x,int y) {
  const double cx=-0.7436,cy=0.1319,magn=2000000.0;
  const int max_iterations=1000;
  double fx=(double(x)-double(width)/2)*(1/magn)+cx;
  double fy=(double(y)-double(height)/2)*(1/magn)+cy;
  double res=0,nx=0,ny=0,val=0;
  for(int i=0;nx*nx+ny*ny<=4 && i<max_iterations;++i) {
    val=nx*nx-ny*ny+fx;
    ny=2*nx*ny+fy;nx=val;
    res+=std::exp(-std::sqrt(nx*nx+ny*ny));
  }
  return res;
}

static void gamma_pixel(ImgPixel &pixel) {
  const float v=(0.3f*pixel.r+0.59f*pixel.g+0.11f*pixel.b)/255.f;
  std::uint8_t gamma_pixel=static_cast<std::uint8_t>(255.f*v*v);
  if(gamma_pixel>255) gamma_pixel=255; // Original post-cast guard, retained.
  pixel.set(gamma_pixel,gamma_pixel,gamma_pixel,gamma_pixel);
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline,noipa))
#endif
static void apply_gamma(ImgPixel *pixel,int image_size) {
  for(int i=0;i<image_size;++i) gamma_pixel(pixel[i]);
}
static void write_actual(FILE *f,const void *p,size_t bytes) {
  if(f && fwrite(p,1,bytes,f)!=bytes) {perror("gamma capture write");std::exit(2);}
}

int main(int argc,char *argv[]) {
  if(argc!=5) {
    printf("Usage: %s <image width> <image height> <block size> <repeat>\n",argv[0]);
    return 1;
  }
  const int width=atoi(argv[1]),height=atoi(argv[2]);
  const int block_size=atoi(argv[3]),repeat=atoi(argv[4]);
  if(width<=0 || height<=0 || width>std::numeric_limits<int>::max()/height ||
     block_size<=0 || repeat<=0) return 1;
  const int image_size=width*height;
  const size_t bytes=(size_t)image_size*sizeof(ImgPixel);
  static_assert(sizeof(ImgPixel)==4,"original BGRA byte layout");
  FILE *capture=nullptr;
  if(const char *path=getenv("GAMMA_CAPTURE")) {
    capture=fopen(path,"wbx");
    if(!capture) {perror("gamma capture exclusive open");return 2;}
  }
  std::vector<ImgPixel> image(image_size);
  std::vector<double> raw(capture?image_size:0);
  for(int i=0;i<image_size;++i) {
    double fractal=fractal_pixel(width,height,i%width,i/width);
    if(capture) raw[i]=fractal;
    if(fractal<0) fractal=0;
    if(fractal>255) fractal=255;
    image[i].set(fractal,fractal,fractal,fractal);
  }
  std::vector<ImgPixel> reference=image,image2=image,first(capture?image_size:0);
  // Original native source lambda, separate from the production routine.
  for(auto &pixel:reference) {
    float v=(0.3f*pixel.r+0.59f*pixel.g+0.11f*pixel.b)/255.f;
    std::uint8_t gamma_pixel=static_cast<std::uint8_t>(255.f*v*v);
    if(gamma_pixel>255) gamma_pixel=255;
    pixel.set(gamma_pixel,gamma_pixel,gamma_pixel,gamma_pixel);
  }
  const uint64_t header[]={0x47414d4d41303031ULL,(uint64_t)width,(uint64_t)height,
                           (uint64_t)block_size,(uint64_t)repeat};
  write_actual(capture,header,sizeof(header));
  write_actual(capture,raw.data(),raw.size()*sizeof(double));
  write_actual(capture,image.data(),bytes);
  write_actual(capture,reference.data(),bytes);
  float total_time=0.f;
  for(int rep=0;rep<repeat;++rep) {
    // Every source host-to-device transfer becomes an actual full host copy,
    // outside the kernel timer. Never transform the previous output in place.
    std::copy(image.begin(),image.end(),image2.begin());
    if(capture && memcmp(image2.data(),image.data(),bytes)!=0) {
      fprintf(stderr,"gamma capture input comparison failed rep%d\n",rep);return 2;
    }
    auto start=std::chrono::steady_clock::now();
    apply_gamma(image2.data(),image_size);
    auto end=std::chrono::steady_clock::now();
    auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    total_time+=time;
    if(capture) {
      if(rep==0) {
        first=image2;
        write_actual(capture,image2.data(),bytes); // ACTUAL first output, not expected data.
      }
      if(memcmp(image2.data(),first.data(),bytes)!=0) {
        fprintf(stderr,"gamma capture full output comparison failed rep%d\n",rep);return 2;
      }
      const uint64_t ledger[]={(uint64_t)rep,(uint64_t)bytes,(uint64_t)bytes,0};
      write_actual(capture,ledger,sizeof(ledger));
    }
  }
  printf("Average kernel execution time %f (s)\n",(total_time*1e-9f)/repeat);
  bool ok=std::equal(reference.begin(),reference.end(),image2.begin());
  printf("%s\n",ok?"PASS":"FAIL");
  const uint64_t native=ok;
  write_actual(capture,&native,sizeof(native));
  if(capture && fclose(capture)) {perror("gamma capture close");return 2;}
  return 0; // Original native FAIL is stdout-only.
}
