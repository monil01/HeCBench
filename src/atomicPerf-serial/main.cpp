#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <errno.h>
#include <limits.h>

// Test hooks compile away in production, never substitute for updates.
#ifndef ATOMIC_EVENT
#define ATOMIC_EVENT(family, team, lane, index, slot) ((void)0)
#endif
#ifndef ATOMIC_SHARED_RESULT
#define ATOMIC_SHARED_RESULT(family, team, ptr, count) ((void)0)
#endif
#ifndef ATOMIC_RESULT
#define ATOMIC_RESULT(family, ptr, bytes) atomic_result(family, ptr, bytes)
#endif
static bool atomic_failure = false;
// Actual outputs only; outside every timed region, never read by computation.
static void atomic_result(int family, const void *data, size_t bytes) {
  const char *path = getenv("ATOMIC_STATE_FILE");
  if (!path) return;
  static unsigned int records = 0;
  FILE *f = fopen(path, records == 0 ? "wb" : "ab");
  if (!f) { perror(path); atomic_failure = true; return; }
  unsigned int header[3] = {records / 6, (unsigned int)family, (unsigned int)bytes};
  bool bad = fwrite(header, sizeof(header), 1, f) != 1 || fwrite(data, bytes, 1, f) != 1;
  if (fclose(f)) bad = true;
  if (bad) { fprintf(stderr, "ERROR: result output failed\n"); atomic_failure = true; }
  ++records;
}

#define BLOCK_SIZE 256
#include "reference.h"

template <typename T>
void BlockRangeAtomicOnGlobalMem(T* data, int n)
{
  volatile T *atomic_data = data;
  for ( unsigned int i = 0; i < n; i++) {
    atomic_data[i % BLOCK_SIZE]++;
    ATOMIC_EVENT(0, 0, 0, i, i % BLOCK_SIZE);  //arbitrary number to add
  }
}

template <typename T>
void WarpRangeAtomicOnGlobalMem(T* data, int n)
{
  volatile T *atomic_data = data;
  for ( unsigned int i = 0; i < n; i++) {
    atomic_data[i & 0x1F]++;
    ATOMIC_EVENT(1, 0, 0, i, i & 0x1F); //arbitrary number to add
  }
}

template <typename T>
void SingleRangeAtomicOnGlobalMem(T* data, int offset, int n)
{
  volatile T *atomic_data = data;
  for ( unsigned int i = 0; i < n; i++) {
    atomic_data[offset]++;
    ATOMIC_EVENT(2, 0, 0, i, offset);    //arbitrary number to add
  }
}

template <typename T>
void BlockRangeAtomicOnSharedMem(T* data, int n)
{
  if (n <= 0) return;
  // CUDA source launch is floor(n/256) teams, each with 256 lanes.
  // n<256 is a diagnostic-only extension; the fixed standard is divisible.
  const unsigned int gridDim_x = n < BLOCK_SIZE ? 1u : n / BLOCK_SIZE;
  const unsigned int blockDim_x = BLOCK_SIZE;
  for (unsigned int blockIdx_x = 0; blockIdx_x < gridDim_x; ++blockIdx_x) {
    // Source private scratch is uninitialized and never exported. Define it
    // deterministically; volatile preserves every otherwise-unobservable update.
    volatile T smem_data[BLOCK_SIZE];
    for (unsigned int slot = 0; slot < BLOCK_SIZE; ++slot) smem_data[slot] = (T)0;
    // Initialization phase completes before any logical lane increments.
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x) {
      unsigned int tid = blockIdx_x * blockDim_x + threadIdx_x;
      for (unsigned int i = tid; i < (unsigned int)n; i += blockDim_x * gridDim_x) {
        smem_data[threadIdx_x]++;
        ATOMIC_EVENT(3, blockIdx_x, threadIdx_x, i, threadIdx_x);
      }
    }
    ATOMIC_SHARED_RESULT(3, blockIdx_x, smem_data, BLOCK_SIZE);
    // Preserve original impossible export predicate, after all update work.
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x)
      if (blockIdx_x == gridDim_x)
        data[threadIdx_x] = smem_data[threadIdx_x];
  }
}

template <typename T>
void WarpRangeAtomicOnSharedMem(T* data, int n)
{
  if (n <= 0) return;
  // CUDA source launch is floor(n/256) teams, each with 256 lanes.
  // n<256 is a diagnostic-only extension; the fixed standard is divisible.
  const unsigned int gridDim_x = n < BLOCK_SIZE ? 1u : n / BLOCK_SIZE;
  const unsigned int blockDim_x = BLOCK_SIZE;
  for (unsigned int blockIdx_x = 0; blockIdx_x < gridDim_x; ++blockIdx_x) {
    // Source private scratch is uninitialized and never exported. Define it
    // deterministically; volatile preserves every otherwise-unobservable update.
    volatile T smem_data[32];
    for (unsigned int slot = 0; slot < 32; ++slot) smem_data[slot] = (T)0;
    // Initialization phase completes before any logical lane increments.
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x) {
      unsigned int tid = blockIdx_x * blockDim_x + threadIdx_x;
      for (unsigned int i = tid; i < (unsigned int)n; i += blockDim_x * gridDim_x) {
        smem_data[i & 0x1F]++;
        ATOMIC_EVENT(4, blockIdx_x, threadIdx_x, i, i & 0x1F);
      }
    }
    ATOMIC_SHARED_RESULT(4, blockIdx_x, smem_data, 32);
    // Preserve original impossible export predicate, after all update work.
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x)
      if (blockIdx_x == gridDim_x && threadIdx_x < 0x1F)
        data[threadIdx_x] = smem_data[threadIdx_x];
  }
}

template <typename T>
void SingleRangeAtomicOnSharedMem(T* data, int offset, int n)
{
  if (n <= 0) return;
  // CUDA source launch is floor(n/256) teams, each with 256 lanes.
  // n<256 is a diagnostic-only extension; the fixed standard is divisible.
  const unsigned int gridDim_x = n < BLOCK_SIZE ? 1u : n / BLOCK_SIZE;
  const unsigned int blockDim_x = BLOCK_SIZE;
  for (unsigned int blockIdx_x = 0; blockIdx_x < gridDim_x; ++blockIdx_x) {
    // Source private scratch is uninitialized and never exported. Define it
    // deterministically; volatile preserves every otherwise-unobservable update.
    volatile T smem_data[BLOCK_SIZE];
    for (unsigned int slot = 0; slot < BLOCK_SIZE; ++slot) smem_data[slot] = (T)0;
    // Initialization phase completes before any logical lane increments.
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x) {
      unsigned int tid = blockIdx_x * blockDim_x + threadIdx_x;
      for (unsigned int i = tid; i < (unsigned int)n; i += blockDim_x * gridDim_x) {
        smem_data[offset]++;
        ATOMIC_EVENT(5, blockIdx_x, threadIdx_x, i, offset);
      }
    }
    ATOMIC_SHARED_RESULT(5, blockIdx_x, smem_data, BLOCK_SIZE);
    // Preserve original impossible export predicate, after all update work.
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x)
      if (blockIdx_x == gridDim_x && threadIdx_x == 0)
        data[threadIdx_x] = smem_data[threadIdx_x];
  }
}

template <typename T>
void atomicPerf (int n, int t, int repeat)
{
  size_t data_size = sizeof(T) * t;

  T* data = (T*) malloc (data_size);
  T* h_data = (T*) malloc (data_size);
  T* r_data = (T*) malloc (data_size);
  int fail;
  if (!data || !h_data || !r_data) {
    fprintf(stderr, "ERROR: allocation failed\n");
    free(data); free(h_data); free(r_data); atomic_failure = true; return;
  }

  for(int i=0; i<t; i++) {
    data[i] = h_data[i] = i%1024+1;
  }

  {
    auto start = std::chrono::steady_clock::now();
    for(int i=0; i<repeat; i++)
    {
      BlockRangeAtomicOnGlobalMem<T>(data, n);
    }
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of BlockRangeAtomicOnGlobalMem: %f (us)\n",
            time * 1e-3f / repeat);

    memcpy(r_data, h_data, data_size);
    for(int i=0; i<repeat; i++)
      BlockRangeAtomicOnGlobalMem_ref<T>(r_data, n);
    fail = memcmp(data, r_data, data_size);
    atomic_failure = atomic_failure || fail != 0;
    ATOMIC_RESULT(0, data, data_size);
    printf("%s\n", fail ? "FAIL" : "PASS");

    memcpy(data, h_data, data_size);
    start = std::chrono::steady_clock::now();
    for(int i=0; i<repeat; i++)
    {
      WarpRangeAtomicOnGlobalMem<T>(data, n);
    }
    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of WarpRangeAtomicOnGlobalMem: %f (us)\n",
            time * 1e-3f / repeat);

    memcpy(r_data, h_data, data_size);
    for(int i=0; i<repeat; i++)
      WarpRangeAtomicOnGlobalMem_ref<T>(r_data, n);
    fail = memcmp(data, r_data, data_size);
    atomic_failure = atomic_failure || fail != 0;
    ATOMIC_RESULT(1, data, data_size);
    printf("%s\n", fail ? "FAIL" : "PASS");

    memcpy(data, h_data, data_size);
    start = std::chrono::steady_clock::now();
    for(int i=0; i<repeat; i++)
    {
      SingleRangeAtomicOnGlobalMem<T>(data, i % BLOCK_SIZE, n);
    }
    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of SingleRangeAtomicOnGlobalMem: %f (us)\n",
            time * 1e-3f / repeat);

    memcpy(r_data, h_data, data_size);
    for(int i=0; i<repeat; i++)
      SingleRangeAtomicOnGlobalMem_ref<T>(r_data, i % BLOCK_SIZE, n);
    fail = memcmp(data, r_data, data_size);
    atomic_failure = atomic_failure || fail != 0;
    ATOMIC_RESULT(2, data, data_size);
    printf("%s\n", fail ? "FAIL" : "PASS");

    memcpy(data, h_data, data_size);
    start = std::chrono::steady_clock::now();
    for(int i=0; i<repeat; i++)
    {
      BlockRangeAtomicOnSharedMem<T>(data, n);
    }
    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of BlockRangeAtomicOnSharedMem: %f (us)\n",
            time * 1e-3f / repeat);

    fail = memcmp(h_data, data, data_size);
    atomic_failure = atomic_failure || fail != 0;
    ATOMIC_RESULT(3, data, data_size);
    printf("%s\n", fail ? "FAIL" : "PASS");

    memcpy(data, h_data, data_size);
    start = std::chrono::steady_clock::now();
    for(int i=0; i<repeat; i++)
    {
      WarpRangeAtomicOnSharedMem<T>(data, n);
    }
    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of WarpRangeAtomicOnSharedMem: %f (us)\n",
            time * 1e-3f / repeat);

    fail = memcmp(h_data, data, data_size);
    atomic_failure = atomic_failure || fail != 0;
    ATOMIC_RESULT(4, data, data_size);
    printf("%s\n", fail ? "FAIL" : "PASS");

    memcpy(data, h_data, data_size);
    start = std::chrono::steady_clock::now();
    for(int i=0; i<repeat; i++)
    {
      SingleRangeAtomicOnSharedMem<T>(data, i % BLOCK_SIZE, n);
    }
    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of SingleRangeAtomicOnSharedMem: %f (us)\n",
            time * 1e-3f / repeat);

    fail = memcmp(h_data, data, data_size);
    atomic_failure = atomic_failure || fail != 0;
    ATOMIC_RESULT(5, data, data_size);
    printf("%s\n", fail ? "FAIL" : "PASS");

  }
  free(data);
  free(h_data);
  free(r_data);
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  errno = 0;
  char *end = nullptr;
  long parsed = strtol(argv[1], &end, 10);
  if (errno || !end || end == argv[1] || *end || parsed < 1 || parsed > INT_MAX) {
    fprintf(stderr, "ERROR: repeat must be an integer in [1, INT_MAX]\n");
    return 1;
  }
  const int repeat = (int)parsed;

  const int n = 3*4*7*8*9*256; // number of threads
  const int len = 1024; // data array length
  
  printf("\nFP64 atomic add\n");
  atomicPerf<double>(n, len, repeat); 

  printf("\nINT32 atomic add\n");
  atomicPerf<int>(n, len, repeat); 

  printf("\nFP32 atomic add\n");
  atomicPerf<float>(n, len, repeat); 

  return atomic_failure ? 1 : 0;
}
