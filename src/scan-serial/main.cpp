#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <cstdint>
#include <climits>
#include <cerrno>
#include <limits>
#include "scan_kernels.h"

template<typename T>
void verify(const T* ref_out, const T* out, int64_t n)
{
  int error = memcmp(ref_out, out, n * sizeof(T));
  if (error) {
    for (int64_t i = 0; i < n; i++) {
      if (ref_out[i] != out[i]) {
        printf("@%zu: %lf != %lf\n", i, (double)ref_out[i], (double)out[i]);
        break;
      }
    }
  }
  printf("%s\n", error ? "FAIL" : "PASS");
}

// bank conflict aware optimization
#define LOG_MEM_BANKS 5
#define OFFSET(n) ((n) >> LOG_MEM_BANKS)

template<typename T, int N>
void runTest (const int64_t n, const int repeat, bool timing = false)
{
  int64_t num_blocks = (n + N - 1) / N;

  int64_t nelems = num_blocks * N; // actual total number of elements

  int64_t bytes = nelems * sizeof(T);

  if(n<=0||repeat<=0||uint64_t(nelems)>SIZE_MAX/sizeof(T)){fprintf(stderr,"Invalid scan dimensions\n");exit(1);}
  T *in = (T*) malloc (bytes);
  T *out = (T*) malloc (bytes);
  T *ref_out = (T*) malloc (bytes);
  if(!in||!out||!ref_out){free(in);free(out);free(ref_out);fprintf(stderr,"Allocation failed\n");exit(1);}

  srand(123);
  for (int64_t n = 0; n < nelems; n++) in[n] = rand() % 5 + 1;

  T *t_in = in;
  T *t_out = ref_out;
  for (int64_t n = 0; n < num_blocks; n++) {
    t_out[0] = 0;
    for (int i = 1; i < N; i++)
      t_out[i] = t_out[i-1] + t_in[i-1];
    t_out += N;
    t_in += N;
  }

  {
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      scanBlocks(in,out,num_blocks,N,false);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    if (timing) {
      printf("Element size in bytes is %zu. Average execution time of scan (w/  bank conflicts): %f (us)\n",
             sizeof(T), (time * 1e-3f) / repeat);
    }
    if (!timing) verify(ref_out, out, nelems);
    if(getenv("SCAN_AUDIT")&&!scanAudit(in,out,ref_out,num_blocks,N,repeat,timing,false)){fprintf(stderr,"AUDIT FAIL\n");exit(1);}

    // bcao
    start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++) {
      scanBlocks(in,out,num_blocks,N,true);
    }

    end = std::chrono::steady_clock::now();
    auto bcao_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    if (timing) {
      printf("Element size in bytes is %zu. Average execution time of scan (w/o bank conflicts): %f (us). ",
             sizeof(T), (bcao_time * 1e-3f) / repeat);
      printf("Reduce the time by %.1f%%\n", (time - bcao_time) * 1.0 / time * 100);
    }

    if (!timing) verify(ref_out, out, nelems);
    if(getenv("SCAN_AUDIT")&&!scanAudit(in,out,ref_out,num_blocks,N,repeat,timing,true)){fprintf(stderr,"AUDIT FAIL\n");exit(1);}
  }
  free(in);free(out);free(ref_out);
}

template<int N>
void run (const int n, const int repeat) {
  for (int i = 0; i < 2; i++) {
    bool report_timing = i > 0;
    printf("\nThe number of elements to scan in a thread block: %d\n", N);
    runTest< char, N>(n, repeat, report_timing);
    runTest<short, N>(n, repeat, report_timing);
    runTest<  int, N>(n, repeat, report_timing);
    runTest< long, N>(n, repeat, report_timing);
  }
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }
  int values[2];
  for(int i=0;i<2;++i){char*end=nullptr;errno=0;long v=strtol(argv[i+1],&end,10);
    if(errno||!argv[i+1][0]||*end||v<1||v>INT_MAX){fprintf(stderr,"Arguments must be positive int\n");return 1;}values[i]=int(v);}
  const int n=values[0],repeat=values[1];
  static_assert(CHAR_BIT==8&&sizeof(long)==8,"Original host LP64 byte layout required");

  run< 128>(n, repeat);
  run< 256>(n, repeat);
  run< 512>(n, repeat);
  run<1024>(n, repeat);
  run<2048>(n, repeat);

  return 0;
}
