/*
Copyright (c) 2015-2016 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include "kernel.h"
#include "state_io.h"

int main(int argc, char** argv)
{
  int arrayLength = 52428800;
  int block_sizes[] = {128, 256, 512, 1024};
  int N = 100;

  if (argc == 3) {
    try{std::size_t used=0;arrayLength=std::stoi(argv[1],&used);if(used!=std::strlen(argv[1]))return 1;
      used=0;N=std::stoi(argv[2],&used);if(used!=std::strlen(argv[2]))return 1;}catch(...){return 1;}
  }

  if((argc!=1&&argc!=3)||arrayLength<=0||N<=0){std::fprintf(stderr,"Usage: %s [positive-length positive-repeat]\n",argv[0]);return 1;}
  bool all_ok=true;int results[21]={};

  std::cout << "Array size: " << arrayLength*sizeof(int)/1024.0/1024.0 << " MB"<<std::endl;
  std::cout << "Repeat the kernel execution: " << N << " times" << std::endl;

  int* array=(int*)malloc(arrayLength*sizeof(int));
  if(!array){std::fprintf(stderr,"Reduction allocation failed\n");return 1;}
  int checksum =0;
  for(int i=0;i<arrayLength;i++) {
    array[i]=rand()%2;
    checksum+=array[i];
  }

  // Declare timers
  std::chrono::high_resolution_clock::time_point t1, t2;

  float GB=(float)arrayLength*sizeof(int)*N;
  int sum = 0;

  {
    // warmup
    for(int n=0;n<N;n++) {
      sum = 0;
      sum=reduction1(array,arrayLength);
    }

    results[0]=sum;
    for (size_t k = 0; k < sizeof(block_sizes) / sizeof(int); k++) {
      int threads = block_sizes[k];
      // start timing
      t1 = std::chrono::high_resolution_clock::now();
      for(int n=0;n<N;n++) {
        sum = 0;
        sum=reduction1(array,arrayLength);
      }
      t2 = std::chrono::high_resolution_clock::now();
      results[1+5*k+0]=sum;
      all_ok=all_ok&&(sum==checksum);
      double times =  std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
      std::cout << "Thread block size: " << threads << ", ";
      std::cout << "The average performance of reduction is "<< 1.0E-09 * GB/times<<" GBytes/sec"<<std::endl;


      printf("%d %d\n", sum, checksum);
      if(sum==checksum)
        std::cout<<"VERIFICATION: PASS"<<std::endl<<std::endl;
      else
        std::cout<<"VERIFICATION: FAIL!!"<<std::endl<<std::endl;

      t1 = std::chrono::high_resolution_clock::now();
      for(int n=0;n<N;n++) {
        sum = 0;
        sum=reduction2(array,arrayLength);
      }
      t2 = std::chrono::high_resolution_clock::now();
      results[1+5*k+1]=sum;
      all_ok=all_ok&&(sum==checksum);
      times =  std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
      std::cout << "Thread block size: " << threads << ", ";
      std::cout << "The average performance of reduction is "<< 1.0E-09 * GB/times<<" GBytes/sec"<<std::endl;

      if(sum==checksum)
        std::cout<<"VERIFICATION: PASS"<<std::endl<<std::endl;
      else
        std::cout<<"VERIFICATION: FAIL!!"<<std::endl<<std::endl;

      t1 = std::chrono::high_resolution_clock::now();
      for(int n=0;n<N;n++) {
        sum = 0;
        sum=reduction4(array,arrayLength);
      }
      t2 = std::chrono::high_resolution_clock::now();
      results[1+5*k+2]=sum;
      all_ok=all_ok&&(sum==checksum);
      times =  std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
      std::cout << "Thread block size: " << threads << ", ";
      std::cout << "The average performance of reduction is "<< 1.0E-09 * GB/times<<" GBytes/sec"<<std::endl;

      if(sum==checksum)
        std::cout<<"VERIFICATION: PASS"<<std::endl<<std::endl;
      else
        std::cout<<"VERIFICATION: FAIL!!"<<std::endl<<std::endl;

      t1 = std::chrono::high_resolution_clock::now();
      for(int n=0;n<N;n++) {
        sum = 0;
        sum=reduction8(array,arrayLength);
      }
      t2 = std::chrono::high_resolution_clock::now();
      results[1+5*k+3]=sum;
      all_ok=all_ok&&(sum==checksum);
      times =  std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
      std::cout << "Thread block size: " << threads << ", ";
      std::cout << "The average performance of reduction is "<< 1.0E-09 * GB/times<<" GBytes/sec"<<std::endl;

      if(sum==checksum)
        std::cout<<"VERIFICATION: PASS"<<std::endl<<std::endl;
      else
        std::cout<<"VERIFICATION: FAIL!!"<<std::endl<<std::endl;

      t1 = std::chrono::high_resolution_clock::now();
      for(int n=0;n<N;n++) {
        sum = 0;
        sum=reduction16(array,arrayLength);
      }
      t2 = std::chrono::high_resolution_clock::now();
      results[1+5*k+4]=sum;
      all_ok=all_ok&&(sum==checksum);
      times =  std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
      std::cout << "Thread block size: " << threads << ", ";
      std::cout << "The average performance of reduction is "<< 1.0E-09 * GB/times<<" GBytes/sec"<<std::endl;

      if(sum==checksum)
        std::cout<<"VERIFICATION: PASS"<<std::endl<<std::endl;
      else
        std::cout<<"VERIFICATION: FAIL!!"<<std::endl<<std::endl;
    }
  }
  bool captured=reduction_state(array,arrayLength,N,checksum,results);
  free(array);
  return all_ok&&captured?0:1;
}
