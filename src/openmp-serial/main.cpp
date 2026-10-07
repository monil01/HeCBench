/* Copyright (c) 2019, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
 * THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "reference.h"

static void run_chunk(int *a, unsigned int offset, unsigned int nwords_per_kernel,
                      int b, int repeat)
{
  int *sub_a = a + offset;
  for (unsigned int n = 0; n < nwords_per_kernel; n++)
    sub_a[n] = static_cast<int>(n + offset);

  for (unsigned int idx = 0; idx < nwords_per_kernel; idx++) {
    for (int i = 0; i < repeat; i++)
      sub_a[idx] += i % b;
  }
}

int main(int argc, char *argv[]) {

  printf("%s Starting...\n\n", argv[0]);
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  int num_gpus = 1;

  printf("number of host CPUs:\t%d\n", 1);
  printf("number of devices:\t%d\n", num_gpus);

  unsigned int nwords = num_gpus * 33554432;
  unsigned int nbytes = nwords * sizeof(int);
  int b = 3;
  int *a = (int *)malloc(nbytes);

  if (NULL == a) {
    printf("couldn't allocate CPU memory\n");
    return 1;
  }
  double overhead = 0.0;

  for (int iter = 0; iter < 2; iter++) {
    for (int f = 1; f <= 32; f = f * 2) {
      auto start = std::chrono::steady_clock::now();
      unsigned int num_cpu_threads = static_cast<unsigned int>(f * num_gpus);
      unsigned int nwords_per_kernel = nwords / num_cpu_threads;

      for (unsigned int cpu_thread_id = 0; cpu_thread_id < num_cpu_threads; cpu_thread_id++) {
        unsigned int offset = cpu_thread_id * nwords_per_kernel;
        run_chunk(a, offset, nwords_per_kernel, b, repeat);
      }

      auto end = std::chrono::steady_clock::now();
      double elapsed = std::chrono::duration<double>(end - start).count();
      printf("Work took %f seconds with %d CPU threads\n", elapsed, f * num_gpus);

      if (f == 1) {
        if (iter == 0)
          overhead = elapsed;
        else
          overhead = overhead - elapsed;
      }

      bool bResult = correctResult(a, nwords, b, repeat);
      printf("%s\n", bResult ? "PASS" : "FAIL");
    }
  }
  printf("Runtime overhead of first run is %f seconds\n", overhead);

  free(a);
  return 0;
}
