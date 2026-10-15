/*
  Reference: Chapter 7, Programming massively parallel processors,
  A hands-on approach (D. Kirk and W. Hwu).
  Restored literal source driver/basic + faithful tiled OMP scalarization.
*/
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <climits>
#include <cerrno>
#include <new>
#include <stdexcept>
#include "kernels.h"
#include "source_cpu.h"
#include "capture.h"

static int positive(const char* text) {
  errno = 0; char* end = nullptr;
  long n = std::strtol(text, &end, 10);
  if (errno || !*text || *end || n <= 0 || n > INT_MAX)
    throw std::invalid_argument("positive integer <= INT_MAX required");
  return static_cast<int>(n);
}
template <typename T>
void conv1D(const int input_width, const int mask_width, const int repeat)
{
  size_t size_bytes = input_width * sizeof(T);

  T *a, *b;
  a = (T *)malloc(size_bytes); // input
  b = (T *)malloc(size_bytes); // output

  if (!a || !b) {free(a); free(b); throw std::bad_alloc();}
  T mask[MAX_MASK_WIDTH];

  for (int i = 0; i < MAX_MASK_WIDTH; i++) mask[i] = 1;

  srand(123);
  for (int i = 0; i < input_width; i++) {
    a[i] = rand() % 256;
  }

  {
    const int kind = sizeof(T);
    observe_input(std::getenv("CONV1D_CAPTURE"), a, kind, input_width, mask_width);
    observe_mask(std::getenv("CONV1D_CAPTURE"), mask, kind, MAX_MASK_WIDTH, mask_width);
    // conv1D basic
    for (int bs = 64; bs <= MAX_BLOCK_SIZE; bs = bs * 2) {
      unsigned long long before_calls = physical_calls[0];
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) {
        switch(bs) {
          case   64: {conv1d<T, 64>(mask, a, b, input_width, mask_width); break;}
          case  128: {conv1d<T, 128>(mask, a, b, input_width, mask_width); break;}
          case  256: {conv1d<T, 256>(mask, a, b, input_width, mask_width); break;}
          case  512: {conv1d<T, 512>(mask, a, b, input_width, mask_width); break;}
          case 1024: {conv1d<T, 1024>(mask, a, b, input_width, mask_width); break;}
        }
      }
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      printf("Average kernel execution time of conv1d kernel: %f (us)\n",
             (time * 1e-3f) / repeat);
      unsigned long long completed = physical_calls[0] - before_calls;
      if (completed != static_cast<unsigned long long>(repeat))
        throw std::runtime_error("physical call count mismatch");
      std::printf("physical family=0 block=%d calls=%llu\n", bs, completed);
      reference(a, b, mask, input_width, mask_width);
      observe_output(std::getenv("CONV1D_CAPTURE"), b, kind, input_width, mask_width, 0, bs, repeat);
    }

    // conv1D tiling
    for (int bs = 64; bs <= MAX_BLOCK_SIZE; bs = bs * 2) {
      unsigned long long before_calls = physical_calls[1];
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) {
        switch(bs) {
          case   64: {conv1d_tiled<T, 64>(mask, a, b, input_width, mask_width); break;}
          case  128: {conv1d_tiled<T, 128>(mask, a, b, input_width, mask_width); break;}
          case  256: {conv1d_tiled<T, 256>(mask, a, b, input_width, mask_width); break;}
          case  512: {conv1d_tiled<T, 512>(mask, a, b, input_width, mask_width); break;}
          case 1024: {conv1d_tiled<T, 1024>(mask, a, b, input_width, mask_width); break;}
        }
      }
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      printf("Average kernel execution time of conv1d-tiled kernel: %f (us)\n",
             (time * 1e-3f) / repeat);
      unsigned long long completed = physical_calls[1] - before_calls;
      if (completed != static_cast<unsigned long long>(repeat))
        throw std::runtime_error("physical call count mismatch");
      std::printf("physical family=1 block=%d calls=%llu\n", bs, completed);
      reference(a, b, mask, input_width, mask_width);
      observe_output(std::getenv("CONV1D_CAPTURE"), b, kind, input_width, mask_width, 1, bs, repeat);
    }

    // conv1D tiling and caching
    for (int bs = 64; bs <= MAX_BLOCK_SIZE; bs = bs * 2) {
      unsigned long long before_calls = physical_calls[2];
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) {
        switch(bs) {
          case   64: {conv1d_tiled_caching<T, 64>(mask, a, b, input_width, mask_width); break;}
          case  128: {conv1d_tiled_caching<T, 128>(mask, a, b, input_width, mask_width); break;}
          case  256: {conv1d_tiled_caching<T, 256>(mask, a, b, input_width, mask_width); break;}
          case  512: {conv1d_tiled_caching<T, 512>(mask, a, b, input_width, mask_width); break;}
          case 1024: {conv1d_tiled_caching<T, 1024>(mask, a, b, input_width, mask_width); break;}
        }
      }
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      printf("Average kernel execution time of conv1d-tiled-caching kernel: %f (us)\n",
             (time * 1e-3f) / repeat);
      unsigned long long completed = physical_calls[2] - before_calls;
      if (completed != static_cast<unsigned long long>(repeat))
        throw std::runtime_error("physical call count mismatch");
      std::printf("physical family=2 block=%d calls=%llu\n", bs, completed);
      reference(a, b, mask, input_width, mask_width);
      observe_output(std::getenv("CONV1D_CAPTURE"), b, kind, input_width, mask_width, 2, bs, repeat);
    }
  }

  free(a);
  free(b);
}

int run_main(int argc, char* argv[]) {
  if (argc != 3) {
    printf("Usage: %s <input_width> <repeat>\n", argv[0]);
    return 1;
  }

  int input_width = positive(argv[1]);
  if (input_width > INT_MAX - (MAX_BLOCK_SIZE - 1))
    throw std::invalid_argument("input_width exceeds source safe round-up domain");
  // a multiple of BLOCK_SIZE
  input_width = (input_width + MAX_BLOCK_SIZE - 1) / MAX_BLOCK_SIZE * MAX_BLOCK_SIZE;

  const int repeat = positive(argv[2]);

  for (int mask_width = 3; mask_width < MAX_MASK_WIDTH; mask_width += 2) {
    printf("\n---------------------\n");
    printf("Mask width: %d\n", mask_width);

    printf("1D convolution (FP64)\n");
    conv1D<double>(input_width, mask_width, repeat);

    printf("1D convolution (FP32)\n");
    conv1D<float>(input_width, mask_width, repeat);

    printf("1D convolution (INT16)\n");
    conv1D<int16_t>(input_width, mask_width, repeat);
  }

  return 0;
}

int main(int argc, char** argv) {
  try { return run_main(argc, argv); }
  catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 2;
  }
}
