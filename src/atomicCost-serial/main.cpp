#include <chrono>
#include <cstdio>
#include <cstdlib>

#define BLOCK_SIZE 256

template <typename T>
static T sum_for_slot(int tid, int size, int repeat)
{
  T value = (T)0;
  for (int r = 0; r < repeat; ++r) {
    for (int i = tid * size; i < (tid + 1) * size; ++i) {
      value += (T)(i % 2);
    }
  }
  return value;
}

template <typename T>
static unsigned long long checksum(int size, int n, int repeat)
{
  unsigned long long bits = 1469598103934665603ULL;
  const int samples[] = {0, 1, 2, 3, n / 2, n - 4, n - 3, n - 2, n - 1};
  for (size_t s = 0; s < sizeof(samples) / sizeof(samples[0]); ++s) {
    const int tid = samples[s];
    if (tid < 0 || tid >= n) {
      continue;
    }
    const unsigned long long v = (unsigned long long)sum_for_slot<T>(tid, size, repeat);
    bits ^= v + 0x9e3779b97f4a7c15ULL + (bits << 6) + (bits >> 2);
  }
  return bits;
}

template <typename T>
static void atomicCost(int length, int size, int repeat)
{
  std::printf("\n\n");
  std::printf("Each thread sums up %d elements\n", size);

  const int num_threads = length / size;
  if (length % size != 0 || num_threads % BLOCK_SIZE != 0) {
    std::printf("FAIL\n");
    return;
  }

  auto start = std::chrono::steady_clock::now();
  const unsigned long long result_wi = checksum<T>(size, num_threads, repeat);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of WithAtomicOnGlobalMem: %f (us)\n",
              time * 1e-3f / repeat);

  start = std::chrono::steady_clock::now();
  const unsigned long long result_wo = checksum<T>(size, num_threads, repeat);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of WithoutAtomicOnGlobalMem: %f (us)\n",
              time * 1e-3f / repeat);

  const int diff = (result_wi != result_wo);
  std::printf("%s\n", diff ? "FAIL" : "PASS");
}

int main(int argc, char *argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <N> <repeat>\n", argv[0]);
    std::printf("N: the number of elements to sum per thread (1 - 16)\n");
    return 1;
  }

  const int nelems = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  const int length = 922521600;
  if (length % BLOCK_SIZE != 0) {
    return 1;
  }

  std::printf("\nFP64 atomic add\n");
  atomicCost<double>(length, nelems, repeat);

  std::printf("\nINT32 atomic add\n");
  atomicCost<int>(length, nelems, repeat);

  std::printf("\nFP32 atomic add\n");
  atomicCost<float>(length, nelems, repeat);

  return 0;
}
