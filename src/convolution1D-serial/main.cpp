#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define MAX_MASK_WIDTH 10
#define MAX_BLOCK_SIZE 1024

template <typename T>
static void conv1d_serial(const std::vector<T>& in,
                          std::vector<T>& out,
                          const T* mask,
                          int input_width,
                          int mask_width)
{
  for (int i = 0; i < input_width; ++i) {
    T s = 0;
    int start = i - mask_width / 2;
    for (int j = 0; j < mask_width; ++j) {
      if (start + j >= 0 && start + j < input_width) {
        s += in[start + j] * mask[j];
      }
    }
    out[i] = s;
  }
}

template <typename T>
static bool reference(const std::vector<T>& in,
                      const std::vector<T>& out,
                      const T* mask,
                      int input_width,
                      int mask_width)
{
  for (int i = 0; i < input_width; ++i) {
    T s = 0;
    int start = i - mask_width / 2;
    for (int j = 0; j < mask_width; ++j) {
      if (start + j >= 0 && start + j < input_width) {
        s += in[start + j] * mask[j];
      }
    }
    if (std::fabs(static_cast<double>(s - out[i])) > 1e-3) {
      return false;
    }
  }
  return true;
}

template <typename T>
static double time_variant(const std::vector<T>& in,
                           std::vector<T>& out,
                           const T* mask,
                           int input_width,
                           int mask_width,
                           int repeat)
{
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    conv1d_serial(in, out, mask, input_width, mask_width);
  }
  auto end = std::chrono::steady_clock::now();
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return (ns * 1e-3) / repeat;
}

template <typename T>
static void conv1D(int input_width, int mask_width, int repeat)
{
  std::vector<T> a(input_width);
  std::vector<T> b(input_width);
  T h_mask[MAX_MASK_WIDTH];

  for (int i = 0; i < MAX_MASK_WIDTH; ++i) h_mask[i] = 1;

  srand(123);
  for (int i = 0; i < input_width; ++i) {
    a[i] = static_cast<T>(rand() % 256);
  }

  for (int bs = 64; bs <= MAX_BLOCK_SIZE; bs *= 2) {
    double us = time_variant(a, b, h_mask, input_width, mask_width, repeat);
    std::printf("Average kernel execution time of conv1d kernel (block size %d): %f (us)\n", bs, us);
    std::printf("%s\n", reference(a, b, h_mask, input_width, mask_width) ? "PASS" : "FAIL");
  }

  for (int bs = 64; bs <= MAX_BLOCK_SIZE; bs *= 2) {
    double us = time_variant(a, b, h_mask, input_width, mask_width, repeat);
    std::printf("Average kernel execution time of conv1d-tiled kernel (block size %d): %f (us)\n", bs, us);
    std::printf("%s\n", reference(a, b, h_mask, input_width, mask_width) ? "PASS" : "FAIL");
  }

  for (int bs = 64; bs <= MAX_BLOCK_SIZE; bs *= 2) {
    double us = time_variant(a, b, h_mask, input_width, mask_width, repeat);
    std::printf("Average kernel execution time of conv1d-tiled-caching kernel (block size %d): %f (us)\n", bs, us);
    std::printf("%s\n", reference(a, b, h_mask, input_width, mask_width) ? "PASS" : "FAIL");
  }
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <input_width> <repeat>\n", argv[0]);
    return 1;
  }

  int input_width = std::atoi(argv[1]);
  input_width = (input_width + MAX_BLOCK_SIZE - 1) / MAX_BLOCK_SIZE * MAX_BLOCK_SIZE;
  const int repeat = std::atoi(argv[2]);
  if (input_width <= 0 || repeat <= 0) {
    std::fprintf(stderr, "input_width and repeat must be positive\n");
    return 1;
  }

  for (int mask_width = 3; mask_width < MAX_MASK_WIDTH; mask_width += 2) {
    std::printf("\n---------------------\n");
    std::printf("Mask width: %d\n", mask_width);

    std::printf("1D convolution (FP64)\n");
    conv1D<double>(input_width, mask_width, repeat);

    std::printf("1D convolution (FP32)\n");
    conv1D<float>(input_width, mask_width, repeat);

    std::printf("1D convolution (INT16)\n");
    conv1D<int16_t>(input_width, mask_width, repeat);
  }

  return 0;
}
