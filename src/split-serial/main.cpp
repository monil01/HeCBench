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

// Exact integer equivalent of source warp/CTA predicate prefix scans, ranks,
// bank-strided scatter and gather. Each of the four radix stages remains.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void split_blocks(unsigned int *out, int n)
{
  for (int base = 0; base < n; base += 512) {
    unsigned int scratch[512];
    for (unsigned shift = 0; shift < 4; ++shift) {
      unsigned zeros = 0;
      for (unsigned j = 0; j < 512; ++j)
        zeros += !((out[base+j] >> shift) & 1u);
      unsigned true_prefix = 0;
      for (unsigned j = 0; j < 512; ++j) {
        unsigned key = out[base+j];
        bool predicate = !((key >> shift) & 1u);
        unsigned rank = predicate ? true_prefix : zeros+j-true_prefix;
        scratch[rank] = key;
        true_prefix += predicate;
      }
      for (unsigned j = 0; j < 512; ++j) out[base+j] = scratch[j];
    }
  }
}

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
  free(keys); free(out);
  return 0; // Preserve original valid-input verification failure status.
}
