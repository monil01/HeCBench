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

#include "boxfilter.h"
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <stdexcept>

int main(int argc,char **argv) {
  if(argc!=3) { std::printf("Usage %s <PPM image> <repeat>\n",argv[0]); return 1; }
  try {
    char *end=nullptr; errno=0; long cycles=std::strtol(argv[2],&end,10);
    if(errno || end==argv[2] || *end || cycles<1 || cycles>INT_MAX)
      throw std::runtime_error("Repeat must be a positive integer");
    const unsigned radius=10; const float scale=1.0f/(2.0f*radius+1.0f);
    unsigned width=0,height=0; auto input=loadImage(argv[1],width,height);
    if(height<2*radius+1) throw std::runtime_error("Image height too small for radius10");
    std::printf("Image Width = %u, Height = %u, bpp = %u, Mask Radius = %u\n",
                width,height,unsigned(sizeof(unsigned)*8),radius);
    std::printf("Using Local Memory for Row Processing\n\n");
    std::vector<unsigned> tmp(input.size()),output(input.size()),golden(input.size());
    std::printf("Warmup..\n");
    BoxFilterSerial(input.data(),tmp.data(),output.data(),width,height,radius,scale,cycles);
    std::printf("\nRunning BoxFilterSerial for %ld cycles...\n\n",cycles);
    BoxFilterSerial(input.data(),tmp.data(),output.data(),width,height,radius,scale,cycles);
    BoxFilterHost(input.data(),tmp.data(),golden.data(),width,height,radius,scale);
    size_t start=radius*width,stop=input.size()-start;
    for(size_t i=start;i<stop;++i) {
      if(output[i]!=golden[i]) {
        std::printf("%zu %08x %08x\nFAIL\n",i,output[i],golden[i]); return 1;
      }
    }
    std::printf("PASS\n"); return 0;
  } catch(const std::exception &e) { std::fprintf(stderr,"Error: %s\n",e.what()); return 1; }
}
