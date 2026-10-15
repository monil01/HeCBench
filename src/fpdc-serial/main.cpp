#include "kernels.h"
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
/*
GFC code: A GPU-based compressor for arrays of double-precision
floating-point values.

Copyright (c) 2011-2020, Texas State University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

   * Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.
   * Neither the name of Texas State University nor the names of its
     contributors may be used to endorse or promote products derived from
     this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL TEXAS STATE UNIVERSITY BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Authors: Molly A. O'Neil and Martin Burtscher

URL: The latest version of this code is available at
https://userweb.cs.txstate.edu/~burtscher/research/GFC/.

Publication: This work is described in detail in the following paper.
Molly A. O'Neil and Martin Burtscher. Floating-Point Data Compression at 75
Gb/s on a GPU. Proceedings of the Fourth Workshop on General Purpose Processing
Using GPUs, pp. 7:1-7:7. March 2011.
*/


#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <chrono>

#define MAX (64*1024*1024)
#define WARPSIZE 32
#define min(a,b) (a) < (b) ? (a) : (b)


static bool Compress(int blocks, int warpsperblock, int repeat, int dimensionality)
{
  // generate a test file with fixed values
  FILE *fp = fopen("input.bin", "wb");
  if (fp == NULL) {
    fprintf(stderr, "Failed to open input file input.bin for write.\n");
    return false;
  }
  for (int i = 0; i < MAX; i++) {
    double t = i;
    if(fwrite(&t,8,1,fp)!=1) {fclose(fp);return false;}
  }
  if(fclose(fp)!=0)return false;

  fp = fopen("input.bin", "rb");
  if (fp == NULL) {
    fprintf(stderr, "Failed to open input file input.bin for read.\n");
    return false;
  }

  // allocate CPU buffers
  ull *cbuf = (ull *)malloc(sizeof(ull) * MAX); // uncompressed data
  if (cbuf == NULL) {
    fprintf(stderr, "cannot allocate cbuf\n");fclose(fp);return false;
  }

  int doubles = fread(cbuf, 8, MAX, fp);
  if (doubles != MAX) {
    fprintf(stderr, "Error in reading input.bin. Exit\n");
    if (cbuf != NULL) free(cbuf);
    fclose(fp);
    return false;
  }
  fclose(fp);

  const int num_warps = blocks * warpsperblock;

  char *dbuf = (char *)malloc(sizeof(char) * ((MAX+1)/2*17)); // compressed data
  if (dbuf == NULL) {
    fprintf(stderr, "cannot allocate dbuf\n");free(cbuf);return false;
  }
  int *cut = (int *)malloc(sizeof(int) * num_warps); // chunk boundaries
  if (cut == NULL) {
    fprintf(stderr, "cannot allocate cut\n");free(cbuf);free(dbuf);return false;
  }
  int *off = (int *)malloc(sizeof(int) * num_warps); // offset table
  if (off == NULL) {
    fprintf(stderr, "cannot allocate off\n");free(cbuf);free(dbuf);free(cut);return false;
  }

  // calculate required padding for last chunk
  int padding = ((doubles + WARPSIZE - 1) & -WARPSIZE) - doubles;
  doubles += padding;

  // determine chunk assignments per warp
  int per = (doubles + num_warps - 1) / (num_warps);
  if (per < WARPSIZE) per = WARPSIZE;
  per = (per + WARPSIZE - 1) & -WARPSIZE;
  int curr = 0, before = 0, d = 0;
  for (int i = 0; i < num_warps; i++) {
    curr += per;
    cut[i] = min(curr, doubles);
    if (cut[i] - before > 0) {
      d = cut[i] - before;
    }
    before = cut[i];
  }

  // set the pad values to ensure correct prediction
  if (d <= WARPSIZE) {
    for (int i = doubles - padding; i < doubles; i++) {
      cbuf[i] = 0;
    }
  } else {
    for (int i = doubles - padding; i < doubles; i++) {
      cbuf[i] = cbuf[(i & -WARPSIZE) - (dimensionality - i % dimensionality)];
    }
  }

  {
    auto start = std::chrono::steady_clock::now();
 
    for (int i = 0; i < repeat; i++)
      CompressionKernel(blocks, WARPSIZE*warpsperblock,
        dimensionality, cbuf, dbuf, cut, off);

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    fprintf(stderr, "Average compression kernel execution time %f (s)\n", (time * 1e-9f) / repeat);

    // transfer offsets back to CPU

    // output header
    fp = fopen("output.bin", "wb");
    if (fp == NULL) {
      fprintf(stderr, "Failed to open output file output.bin.\n");
      free(cbuf);free(dbuf);free(cut);free(off);return false;
    }

    int num;
    bool write_ok=true;
    int doublecnt = doubles-padding;
    num = fwrite(&blocks, 1, 1, fp);
    if(num!=1)write_ok=false;
    num = fwrite(&warpsperblock, 1, 1, fp);
    if(num!=1)write_ok=false;
    num = fwrite(&dimensionality, 1, 1, fp);
    if(num!=1)write_ok=false;
    num = fwrite(&doublecnt, 4, 1, fp);
    if(num!=1)write_ok=false;
    // output offset table
    for(int i = 0; i < num_warps; i++) {
      int start = 0;
      if(i > 0) start = cut[i-1];
      off[i] -= ((start+1)/2*17);
      num = fwrite(&off[i], 4, 1, fp); // chunk's compressed size in bytes
      if(num!=1)write_ok=false;
    }
    // output compressed data by chunk
    for(int i = 0; i < num_warps; i++) {
      int offset, start = 0;
      if(i > 0) start = cut[i-1];
      offset = ((start+1)/2*17);
      // transfer compressed data back to CPU by chunk
      num = fwrite(&dbuf[offset], 1, off[i], fp);
      if(off[i]!=num)write_ok=false;
    }
    if(fclose(fp)!=0)write_ok=false;
    if(!write_ok) {
      fprintf(stderr,"Compressed output write failed\n");
      free(cbuf);free(dbuf);free(cut);free(off);return false;
    }

    // compression ratio
    fp = fopen("input.bin", "rb");
    if(!fp) {free(cbuf);free(dbuf);free(cut);free(off);return false;}
    fseek (fp, 0, SEEK_END);
    long input_size = ftell (fp);
    fclose(fp);

    fp = fopen("output.bin", "rb");
    if(!fp) {free(cbuf);free(dbuf);free(cut);free(off);return false;}
    fseek (fp, 0, SEEK_END);
    long output_size = ftell (fp);
    fclose(fp);

    fprintf(stderr, "Compression ratio = %lf\n", 1.0 * input_size / output_size);

    free(cbuf);
    free(dbuf);
    free(cut);
    free(off);
  }
  return true;
}

/************************************************************************************/

static void VerifySystemParameters()
{
  assert(1 == sizeof(char));
  assert(4 == sizeof(int));
  assert(8 == sizeof(ull));

  int val = 1;
  assert(1 == *((char *)&val));
  if(sizeof(int)!=4 || sizeof(ull)!=8 || sizeof(double)!=8 ||
      !std::numeric_limits<double>::is_iec559 || *((char *)&val)!=1) {
    fprintf(stderr,"GFC format requires little-endian32-bit int/64-bit IEEE double\n");
    exit(1);
  }
   
  if ((WARPSIZE <= 0) || ((WARPSIZE & (WARPSIZE-1)) != 0)) {
    fprintf(stderr, "Warp size must be greater than zero and a power of two\n");
    exit(-1);
  }
}

/************************************************************************************/

static bool positive(const char *text,int *out) {
  if(!*text)return false;
  for(const char *p=text;*p;++p)if(*p<'0'||*p>'9')return false;
  errno=0;char *end;long v=strtol(text,&end,10);
  if(errno||*end||v<1||v>INT_MAX)return false;
  *out=(int)v;return true;
}
int main(int argc,char *argv[]) {
  fprintf(stderr,"Serial FP Compressor v2.2\n");
  fprintf(stderr,"Copyright 2011-2020 Texas State University\n");
  VerifySystemParameters();
  int blocks,warps,repeat,dimensionality=1;
  if((argc!=4 && argc!=5) || !positive(argv[1],&blocks) ||
      !positive(argv[2],&warps) || !positive(argv[3],&repeat) ||
      (argc==5 && !positive(argv[4],&dimensionality)) ||
      blocks>255 || warps>32 || dimensionality>32) {
    fprintf(stderr,"usage: %s <blocks1..255> <warps/block1..32> <repeat> [dimensionality1..32]\n",argv[0]);
    return 1;
  }
  return Compress(blocks,warps,repeat,dimensionality)?0:1;
}
