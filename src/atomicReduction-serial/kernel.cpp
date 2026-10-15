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

#include "kernel.h"
#include <cstdio>
#include <cstdlib>
int reduction1(const int* array,int arrayLength){
  if(arrayLength<0||(!array&&arrayLength)){std::fprintf(stderr,"Invalid reduction input\n");std::exit(1);}
  int sum=0;
  for (int i = 0; i < arrayLength; i++) {
          sum += array[i];
        }
  return sum;
}
int reduction2(const int* array,int arrayLength){
  if(arrayLength<0||(!array&&arrayLength)){std::fprintf(stderr,"Invalid reduction input\n");std::exit(1);}
  int sum=0;
  for (int i = 0; i < arrayLength/2; i++) { 
          sum += array[i*2] + array[i*2+1];
        }
  return sum;
}
int reduction4(const int* array,int arrayLength){
  if(arrayLength<0||(!array&&arrayLength)){std::fprintf(stderr,"Invalid reduction input\n");std::exit(1);}
  int sum=0;
  for (int i = 0; i < arrayLength/4; i++) { 
          sum += array[i*4] + array[i*4+1] + array[i*4+2] + array[i*4+3];
        }
  return sum;
}
int reduction8(const int* array,int arrayLength){
  if(arrayLength<0||(!array&&arrayLength)){std::fprintf(stderr,"Invalid reduction input\n");std::exit(1);}
  int sum=0;
  for (int i = 0; i < arrayLength/8; i++) { 
          sum += array[i*8] + array[i*8+1] + array[i*8+2] + array[i*8+3] + 
                 array[i*8+4] + array[i*8+5] + array[i*8+6] + array[i*8+7];
        }
  return sum;
}
int reduction16(const int* array,int arrayLength){
  if(arrayLength<0||(!array&&arrayLength)){std::fprintf(stderr,"Invalid reduction input\n");std::exit(1);}
  int sum=0;
  for (int i = 0; i < arrayLength/16; i++) { 
          sum += array[i*16] + array[i*16+1] + array[i*16+2] + array[i*16+3] + 
                 array[i*16+4] + array[i*16+5] + array[i*16+6] + array[i*16+7] +
                 array[i*16+8] + array[i*16+9] + array[i*16+10] + array[i*16+11] +
                 array[i*16+12] + array[i*16+13] + array[i*16+14] + array[i*16+15];
        }
  return sum;
}
