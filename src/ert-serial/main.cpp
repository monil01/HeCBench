#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "half.hpp"

constexpr uint64_t ERT_ALIGN = 256;
constexpr uint64_t ERT_MEMORY_MAX = 33554432;
constexpr uint64_t ERT_WORKING_SET_MIN = 128;
constexpr uint64_t ERT_TRIALS_MIN = 1;
constexpr double ERT_WSS_MULT = 1.3;

struct Half2 {
  uint16_t x;
  uint16_t y;
};

static_assert(sizeof(Half2) == 4, "Half2 must match CUDA half2 byte size");

template <typename T>
void initialize(uint64_t nsize, std::vector<T> &buffer, T value) {
  for (uint64_t i = 0; i < nsize; i++) buffer[i] = value;
}

template <>
void initialize<Half2>(uint64_t nsize, std::vector<Half2> &buffer,
                       Half2 value) {
  for (uint64_t i = 0; i < nsize; i++) buffer[i] = value;
}

template <typename T>
void serial_kernel(uint32_t nsize, uint32_t ntrials, std::vector<T> &buffer,
                   int *bytes_per_elem, int *mem_accesses_per_elem) {
  *bytes_per_elem = sizeof(T);
  *mem_accesses_per_elem = 2;
  for (uint32_t trial = 0; trial < ntrials; trial++) {
    for (uint32_t i = 0; i < nsize; i++) {
      const T alpha = static_cast<T>(2.0);
      T beta = buffer[i] + alpha;
      for (unsigned operation = 0; operation < 1023; operation++)
        beta = beta * buffer[i] + alpha;
      buffer[i] = -beta;
    }
  }
}

template <>
void serial_kernel<Half2>(uint32_t nsize, uint32_t ntrials,
                          std::vector<Half2> &buffer, int *bytes_per_elem,
                          int *mem_accesses_per_elem) {
  *bytes_per_elem = sizeof(Half2);
  *mem_accesses_per_elem = 2;
  const Half2 alpha{0x4000u,0x4000u};
  for (uint32_t trial = 0; trial < ntrials; trial++) {
    for (uint32_t i = 0; i < nsize; i++) {
      Half2 beta{ert_half_add(buffer[i].x,alpha.x),ert_half_add(buffer[i].y,alpha.y)};
      for (unsigned operation = 0; operation < 511; operation++) {
        beta.x=ert_half_fma(beta.x,buffer[i].x,alpha.x);
        beta.y=ert_half_fma(beta.y,buffer[i].y,alpha.y);
      }
      buffer[i]={uint16_t(beta.x^0x8000u),uint16_t(beta.y^0x8000u)};
    }
  }
}

template <typename T>
void run(uint64_t psize, std::vector<T> &buffer) {
  uint64_t nsize = psize;
  nsize = nsize & (~(ERT_ALIGN - 1));
  nsize = nsize / sizeof(T);

  int bytes_per_elem = 0;
  int mem_accesses_per_elem = 0;

  uint64_t n = ERT_WORKING_SET_MIN;
  while (n <= nsize) {
    uint64_t ntrials = nsize / n;
    if (ntrials < ERT_TRIALS_MIN) ntrials = ERT_TRIALS_MIN;

    initialize<T>(nsize, buffer, static_cast<T>(-1.0));
    for (uint64_t t = 1; t <= ntrials; t *= 2)
      serial_kernel<T>(static_cast<uint32_t>(n), static_cast<uint32_t>(t),
                       buffer, &bytes_per_elem, &mem_accesses_per_elem);

    uint64_t nnew = static_cast<uint64_t>(ERT_WSS_MULT * n);
    if (nnew == n) nnew = n + 1;
    n = nnew;
  }
}

template <>
void run<Half2>(uint64_t psize, std::vector<Half2> &buffer) {
  uint64_t nsize = psize;
  nsize = nsize & (~(ERT_ALIGN - 1));
  nsize = nsize / sizeof(Half2);

  int bytes_per_elem = 0;
  int mem_accesses_per_elem = 0;
  const Half2 neg_one{0xbc00u, 0xbc00u};

  uint64_t n = ERT_WORKING_SET_MIN;
  while (n <= nsize) {
    uint64_t ntrials = nsize / n;
    if (ntrials < ERT_TRIALS_MIN) ntrials = ERT_TRIALS_MIN;

    initialize<Half2>(nsize, buffer, neg_one);
    for (uint64_t t = 1; t <= ntrials; t *= 2)
      serial_kernel<Half2>(static_cast<uint32_t>(n),
                           static_cast<uint32_t>(t), buffer,
                           &bytes_per_elem, &mem_accesses_per_elem);

    uint64_t nnew = static_cast<uint64_t>(ERT_WSS_MULT * n);
    if (nnew == n) nnew = n + 1;
    n = nnew;
  }
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::fprintf(stderr, "Usage: %s gpu_blocks gpu_threads\n", argv[0]);
    return 1;
  }

  const int gpu_blocks = std::atoi(argv[1]);
  const int gpu_threads = std::atoi(argv[2]);
  std::printf("\n");
  std::printf("GPU_BLOCKS     %d\n", gpu_blocks);
  std::printf("GPU_THREADS    %d\n", gpu_threads);

  const uint64_t psize = ERT_MEMORY_MAX;

  std::vector<Half2> hlfbuf(psize / sizeof(Half2));
  auto start = std::chrono::steady_clock::now();
  run<Half2>(psize, hlfbuf);
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  double checksum = 0.0;
  for (uint64_t i = 0; i < hlfbuf.size(); i++)
    checksum += ert_float(hlfbuf[i].x) + ert_float(hlfbuf[i].y);
  std::printf("runtime (half2): %lf (s)\n", time * 1e-9);
  std::printf("checksum: %lf\n", checksum);

  std::vector<float> sglbuf(psize / sizeof(float));
  start = std::chrono::steady_clock::now();
  run<float>(psize, sglbuf);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
             .count();
  checksum = 0.0;
  for (uint64_t i = 0; i < sglbuf.size(); i++) checksum += sglbuf[i];
  std::printf("runtime (float): %lf (s)\n", time * 1e-9);
  std::printf("checksum: %lf\n", checksum);

  std::vector<double> dblbuf(psize / sizeof(double));
  start = std::chrono::steady_clock::now();
  run<double>(psize, dblbuf);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
             .count();
  checksum = 0.0;
  for (uint64_t i = 0; i < dblbuf.size(); i++) checksum += dblbuf[i];
  std::printf("runtime (double): %lf (s)\n", time * 1e-9);
  std::printf("checksum: %lf\n", checksum);

  return 0;
}
