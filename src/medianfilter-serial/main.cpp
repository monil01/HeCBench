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

#include "medianfilter.h"
#include "shrUtils.h"
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
int main(int argc,char **argv) {
  if(argc!=3) { std::printf("Usage: %s <image file> <repeat>\n",argv[0]); return 1; }
  try {
    char *end=nullptr; errno=0;
    long cycles=std::strtol(argv[2],&end,10);
    if(errno || end==argv[2] || *end || cycles<1 || cycles>INT_MAX)
      throw std::runtime_error("Repeat must be a positive integer");
    unsigned width=0,height=0;
    auto input=loadImage(argv[1],width,height);
    std::printf("Image File\t = %s\nImage Dimensions = %u w x %u h x %lu bpp\n\n",
                argv[1],width,height,sizeof(unsigned int)<<3);
    std::vector<unsigned int> output(input.size()),golden(input.size());
    MedianFilterSerial(input.data(),output.data(),width,height); // warmup
    double time=0;
    std::printf("\nRunning MedianFilterSerial for %ld cycles...\n\n",cycles);
    for(long i=0;i<cycles;++i)
      time+=MedianFilterSerial(input.data(),output.data(),width,height);
    std::printf("Average kernel execution time: %f (s)\n\n",(time*1e-9f)/cycles);
    MedianFilterHost(input.data(),golden.data(),width,height);
    std::printf("Comparing Serial Result to CPU Result...\n");
    bool match=shrCompareuit(golden.data(),output.data(),input.size(),1.f,.0001f)==shrTRUE;
    std::printf("\nSerial Result %s CPU Result within tolerance...\n",match?"matches":"DOESN'T match");
    std::printf("%s\n",match?"PASS":"FAIL");
    return match?0:1;
  } catch(const std::exception &e) { std::fprintf(stderr,"Error: %s\n",e.what()); return 1; }
}
