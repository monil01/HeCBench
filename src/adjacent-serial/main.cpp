/******************************************************************************
 * Copyright (c) 2011-2021, NVIDIA CORPORATION.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the NVIDIA CORPORATION nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ******************************************************************************/

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <cstdlib>
#include "kernels.h"

#ifndef ADJACENT_DRIVER_ONLY

/**
 * Simple kernel for performing a block-wide adjacent difference.
 */
template <int BLOCK_THREADS>
void BlockAdjDiffKernel(const int* d_in, int* d_out, bool subtract_left, const int num_items)
{
   const int items_per_block = BLOCK_THREADS * 4;

   if(num_items<0 || (num_items && (!d_in||!d_out))) {
     std::fprintf(stderr,"Invalid adjacent launch\n");std::exit(1);
   }
   // Modified: scalar translation of CUDA's four-item blocked load and CUB
   // first/last-item publication. OMP's in-place parallel loop is racy.
   for (int b = 0; b < num_items / items_per_block; b++) {
     const int *in=d_in+b*items_per_block;
     int *out=d_out+b*items_per_block;
     int thread_data[BLOCK_THREADS][4],first[BLOCK_THREADS],last[BLOCK_THREADS];
     for(int lane=0;lane<BLOCK_THREADS;++lane)
       for(int item=0;item<4;++item)thread_data[lane][item]=in[4*lane+item];
     for(int lane=0;lane<BLOCK_THREADS;++lane) {
       first[lane]=thread_data[lane][0];last[lane]=thread_data[lane][3];
     } // CUB CTA_SYNC: all input lanes and shared endpoints published
     for(int lane=0;lane<BLOCK_THREADS;++lane) {
       if(subtract_left) {
         for(int item=3;item>0;--item)
           thread_data[lane][item]-=thread_data[lane][item-1];
         if(lane>0)thread_data[lane][0]-=last[lane-1];
       } else {
         for(int item=0;item<3;++item)
           thread_data[lane][item]-=thread_data[lane][item+1];
         if(lane+1<BLOCK_THREADS)thread_data[lane][3]-=first[lane+1];
       }
     }
     for(int lane=0;lane<BLOCK_THREADS;++lane)
       for(int item=0;item<4;++item)out[4*lane+item]=thread_data[lane][item];
   }
}

// Existing benchmark specializations only, not a new template framework.
template void BlockAdjDiffKernel<64>(const int*,int*,bool,int);
template void BlockAdjDiffKernel<128>(const int*,int*,bool,int);
template void BlockAdjDiffKernel<256>(const int*,int*,bool,int);
template void BlockAdjDiffKernel<512>(const int*,int*,bool,int);
template void BlockAdjDiffKernel<1024>(const int*,int*,bool,int);
#endif // ADJACENT_DRIVER_ONLY

#ifndef ADJACENT_KERNEL_ONLY
#include <new>
#include <cerrno>
#include <climits>
#include "state_io.h"
static bool checks_ok=true;

//---------------------------------------------------------------------
// Host utilities
//---------------------------------------------------------------------

/**
 * Initialize reduction problem (and solution).
 */
void Initialize(int* h_in, int num_items)
{
  for (int i = 0; i < num_items; ++i)
  {
    h_in[i] = i % 17;
  }
}

template <int BLOCK_THREADS>
void Test(int num_items, int repeat)
{
  const int ITEMS_PER_THREAD = 4;
  const int items_per_block = BLOCK_THREADS * ITEMS_PER_THREAD;
  num_items = (num_items + items_per_block - 1) / items_per_block * items_per_block;
  const int grid_size = num_items / items_per_block;

  int* h_in = new (std::nothrow) int[num_items];
  int* h_out = new (std::nothrow) int[num_items];
  int* r_out = new (std::nothrow) int[num_items];
  if(!h_in||!h_out||!r_out) {
    std::fprintf(stderr,"Allocation failed\n");checks_ok=false;
    delete[] h_in;delete[] h_out;delete[] r_out;return;
  }

  Initialize(h_in, num_items);
  checks_ok=adjacent_input(BLOCK_THREADS,num_items,repeat,h_in)&&checks_ok;

  {
    for (int i = 0; i < repeat; i++) {
      BlockAdjDiffKernel<BLOCK_THREADS>(h_in, h_out, true, num_items);
    }

    for (int b = 0; b < grid_size; b++) {
      auto in = h_in + b * items_per_block;
      auto out = r_out + b * items_per_block;
      for (int i = 0; i < items_per_block; i++) {
        out[i] = (i - 1) < 0 ? in[i] : in[i] - in[i-1];
      }
    }

    int compare = memcmp(r_out, h_out, sizeof(int) * num_items);
    printf("%s\n", compare ? "FAIL" : "PASS");
    checks_ok=(!compare)&&checks_ok;
    checks_ok=adjacent_save(1,BLOCK_THREADS,num_items,repeat,h_out)&&checks_ok;
    if(compare)adjacent_save(11,BLOCK_THREADS,num_items,repeat,r_out);

    for (int i = 0; i < repeat; i++) {
      BlockAdjDiffKernel<BLOCK_THREADS>(h_in, h_out, false, num_items);
    }

    for (int b = 0; b < grid_size; b++) {
      auto in = h_in + b * items_per_block;
      auto out = r_out + b * items_per_block;
      for (int i = 0; i < items_per_block; i++) {
        out[i] = (i + 1) >= items_per_block ? in[i] : in[i] - in[i+1];
      }
    }

    compare = memcmp(r_out, h_out, sizeof(int) * num_items);
    printf("%s\n", compare ? "FAIL" : "PASS");
    checks_ok=(!compare)&&checks_ok;
    checks_ok=adjacent_save(2,BLOCK_THREADS,num_items,repeat,h_out)&&checks_ok;
    if(compare)adjacent_save(12,BLOCK_THREADS,num_items,repeat,r_out);

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      BlockAdjDiffKernel<BLOCK_THREADS>(h_in, h_out, true, num_items);
      BlockAdjDiffKernel<BLOCK_THREADS>(h_out, h_out, false, num_items);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of the kernels (thread block size = %4d): %f (us)\n",
           BLOCK_THREADS, (time * 1e-3f) / repeat);
    checks_ok=adjacent_save(3,BLOCK_THREADS,num_items,repeat,h_out)&&checks_ok;
  }
  if (h_in) delete[] h_in;
  if (h_out) delete[] h_out;
  if (r_out) delete[] r_out;
}

static int positive(const char *s) {
  if(!*s)return 0;
  for(const char *p=s;*p;++p)if(*p<'0'||*p>'9')return 0;
  errno=0;char *end;long value=strtol(s,&end,10);
  return errno||*end||value<1||value>INT_MAX?0:(int)value;
}
int main(int argc, char** argv)
{
  if (argc != 3) {
    printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }
  const int nelems = positive(argv[1]);
  const int repeat = positive(argv[2]);
  if(!nelems||nelems>INT_MAX-4095||!repeat)return 1;
  adjacent_requested=nelems;

  Test<  64>(nelems, repeat);
  Test< 128>(nelems, repeat);
  Test< 256>(nelems, repeat);
  Test< 512>(nelems, repeat);
  Test<1024>(nelems, repeat);

  return checks_ok?0:1;
}
#endif // ADJACENT_KERNEL_ONLY
