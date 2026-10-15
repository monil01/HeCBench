#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>
#include "kernels.h"
#include "capture.h"

#define BLOCK_SIZE 256

template <typename T>
static bool atomicCost(int length, int size, int repeat, uint32_t family)
{
  std::printf("\n\n");
  std::printf("Each thread sums up %d elements\n", size);

  if (length<=0 || size<1 || size>16 || repeat<=0 || length%size!=0) return false;
  const int num_threads = length / size;
  if (num_threads % BLOCK_SIZE != 0) {
    std::printf("FAIL\n");
    return false;
  }

  const size_t bytes=sizeof(T)*size_t(num_threads);
  T* result_wi=static_cast<T*>(std::malloc(bytes));
  T* result_wo=static_cast<T*>(std::malloc(bytes));
  if(!result_wi || !result_wo) {
    std::fprintf(stderr,"allocation failed: two %zu-byte arrays\n",bytes);
    std::free(result_wi);std::free(result_wo);return false;
  }
  // CUDA explicitly zeroes both device arrays; OMP map(alloc) omits this copy.
  std::memset(result_wi,0,bytes);std::memset(result_wo,0,bytes);

  auto start = std::chrono::steady_clock::now();
  for(int i=0;i<repeat;++i) wiAtomicOnGlobalMem<T>(result_wi,size,num_threads);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of WithAtomicOnGlobalMem: %f (us)\n",
              time * 1e-3f / repeat);

  start = std::chrono::steady_clock::now();
  for(int i=0;i<repeat;++i) woAtomicOnGlobalMem<T>(result_wo,size,num_threads);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of WithoutAtomicOnGlobalMem: %f (us)\n",
              time * 1e-3f / repeat);

  const int diff = std::memcmp(result_wi,result_wo,bytes);
  std::printf("%s\n", diff ? "FAIL" : "PASS");
  bool ok=diff==0;
  const char* capture=std::getenv("ATOMIC_COST_CAPTURE_DIR");
  if(capture && !save_capture(capture,size,repeat,family,result_wi,result_wo,num_threads,sizeof(T))) {
    std::fprintf(stderr,"capture write failed\n");ok=false;
  }
  std::free(result_wi);std::free(result_wo);
  return ok;
}

int main(int argc, char *argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <N> <repeat>\n", argv[0]);
    std::printf("N: the number of elements to sum per thread (1 - 16)\n");
    return 1;
  }

  char* end=nullptr;errno=0;
  long nelems=std::strtol(argv[1],&end,10);
  if(errno || !*argv[1] || *end || nelems<1 || nelems>16) return 1;
  errno=0;
  long repeat=std::strtol(argv[2],&end,10);
  if(errno || !*argv[2] || *end || repeat<1 || repeat>INT_MAX) return 1;
  const int length = 922521600;
  if (length % nelems !=0 || (length/nelems)%BLOCK_SIZE!=0) {
    return 1;
  }

  std::printf("\nFP64 atomic add\n");
  if(!atomicCost<double>(length, int(nelems), int(repeat),1)) return 1;

  std::printf("\nINT32 atomic add\n");
  if(!atomicCost<int>(length, int(nelems), int(repeat),2)) return 1;

  std::printf("\nFP32 atomic add\n");
  if(!atomicCost<float>(length, int(nelems), int(repeat),3)) return 1;

  return 0;
}
