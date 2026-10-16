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

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>
#include <chrono>
#include "verify.cpp"
#include "split.h"

static int positive(const char *text)
{
  char *end = nullptr; errno = 0;
  long value = std::strtol(text,&end,10);
  if (errno || end==text || *end || value<=0 || value>INT_MAX) return 0;
  return int(value);
}

int main(int argc, char **argv)
{
  if (argc != 3) { printf("Usage: %s <number of keys> <repeat>\n",argv[0]); return 1; }
  const int n = positive(argv[1]), repeat = positive(argv[2]);
  if (!n || !repeat || n%512) {
    fprintf(stderr,"Keys must be a positive multiple of512 and repeat positive\n"); return 1;
  }
  unsigned int *keys = static_cast<unsigned int*>(malloc(size_t(n)*sizeof(unsigned)));
  unsigned int *out = static_cast<unsigned int*>(malloc(size_t(n)*sizeof(unsigned)));
  if (!keys || !out) { free(keys); free(out); return 1; }
  srand(512);
  for (int i=0;i<n;++i) keys[i]=rand()%16;
  memcpy(out,keys,size_t(n)*sizeof(unsigned));
  auto start=std::chrono::steady_clock::now();
  for (int r=0;r<repeat;++r) split_blocks(out,n);
  auto end=std::chrono::steady_clock::now();
  auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  printf("Average kernel execution time: %f (us)\n",(ns*1e-3f)/repeat);
  // Original verifier checks blockwise sorted order and every input frequency.
  bool check=verify(out,keys,128,n);
  printf("%s\n",check?"PASS":"FAIL");
  bool capture_ok=true;
  if(const char* path=std::getenv("SPLIT_CAPTURE")) {
    FILE*f=std::fopen(path,"wbx");
    if(!f)capture_ok=false;
    else {
      const std::uint64_t h[8]={0x53504c31,1,unsigned(n),unsigned(repeat),512,4,split_calls(),4};
      capture_ok=std::fwrite(h,sizeof(h),1,f)==1 &&
        std::fwrite(keys,4,n,f)==unsigned(n) && std::fwrite(out,4,n,f)==unsigned(n);
      if(std::fclose(f))capture_ok=false;
    }
    if(!capture_ok)std::fprintf(stderr,"SPLIT_CAPTURE exclusive open/write/close failed\n");
  }
  free(keys); free(out);
  return capture_ok?0:2; // Preserve original valid-input verification failure status.
}
