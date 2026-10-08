#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

static size_t round_up(int group_size, size_t global_size)
{
  if (global_size == 0) return group_size;
  size_t r = global_size % group_size;
  return (r == 0) ? global_size : global_size + group_size - r;
}

static uint32_t add_wrap(uint32_t acc, int value)
{
  return acc + static_cast<uint32_t>(value);
}

template <typename T>
static int lane_value(T packed, int lane)
{
  uint32_t v = static_cast<uint32_t>(packed);
  uint8_t byte = static_cast<uint8_t>((v >> (8 * lane)) & 0xffu);
  if constexpr (std::is_same_v<T, int>) {
    return static_cast<int8_t>(byte);
  } else {
    return byte;
  }
}

template <typename T>
static uint32_t dot_product_serial(const std::vector<T>& a, const std::vector<T>& b, size_t n)
{
  uint32_t sum = 0;
  const int m = 1;
  for (size_t idx = 0; idx < n; ++idx) {
    size_t offset = idx * 4;
    for (int i = 0; i < 4; ++i) {
      for (int k = 0; k < m; ++k) {
        for (int lane = 0; lane < 4; ++lane) {
          int av = lane_value<T>(a[offset + i], lane);
          int bv = lane_value<T>(b[offset + i], lane);
          sum = add_wrap(sum, av * bv);
        }
      }
    }
  }
  return sum;
}

template <typename T>
static void dot(size_t num_elements, int iterations)
{
  const int local_work_size = 1024;
  size_t global_work_size = round_up(local_work_size, num_elements);

  std::printf("Global Work Size \t\t= %zu\nLocal Work Size \t\t= %d\n",
              global_work_size, local_work_size);

  const size_t src_size = global_work_size;
  const size_t grid_size = round_up(1, global_work_size / (local_work_size * 4));

  std::vector<T> src_a(src_size);
  std::vector<T> src_b(src_size);
  std::vector<uint32_t> dst(grid_size);

  std::mt19937 engine(19937);
  std::uniform_int_distribution<int> dis(0, 255);

  uint32_t dst_ref = 0;
  for (size_t i = 0; i < num_elements; ++i) {
    int s[4];
    for (int k = 0; k < 4; ++k) s[k] = dis(engine);
    uint32_t packed = static_cast<uint32_t>(s[0]) |
                      (static_cast<uint32_t>(s[1]) << 8) |
                      (static_cast<uint32_t>(s[2]) << 16) |
                      (static_cast<uint32_t>(s[3]) << 24);
    src_a[i] = static_cast<T>(packed);
    src_b[i] = static_cast<T>(packed);
    if constexpr (std::is_same_v<T, int>) {
      for (int k = 0; k < 4; ++k) {
        if (s[k] >= 128) s[k] -= 256;
      }
    }
    for (int k = 0; k < 4; ++k) {
      dst_ref = add_wrap(dst_ref, s[k] * s[k]);
    }
  }
  for (size_t i = num_elements; i < src_size; ++i) {
    src_a[i] = 0;
    src_b[i] = 0;
  }

  const size_t n = src_size / 4;
  uint32_t result = 0;

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) {
    result = dot_product_serial(src_a, src_b, n);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time %f (ms)\n", (time * 1e-6f) / iterations);
  std::printf("%s\n\n", result == dst_ref ? "PASS" : "FAIL");

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) {
    result = dot_product_serial(src_a, src_b, n);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time %f (ms)\n", (time * 1e-6f) / iterations);
  std::printf("%s\n\n", result == dst_ref ? "PASS" : "FAIL");
}

int main(int argc, char** argv)
{
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const size_t num_elements = std::strtoull(argv[1], nullptr, 10);
  const int iterations = std::atoi(argv[2]);
  if (num_elements == 0 || iterations <= 0) {
    std::fprintf(stderr, "number of elements and repeat must be positive\n");
    return 1;
  }

  std::printf("------------- Data type is int32 ---------------\n");
  dot<int>(num_elements, iterations);
  std::printf("------------- Data type is uint32 ---------------\n");
  dot<unsigned>(num_elements, iterations);

  return 0;
}
