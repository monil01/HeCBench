#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

class Float16Like {
public:
  Float16Like() : value_(0.0f) {}
  Float16Like(double value) : value_(static_cast<float>(value)) {}
  operator float() const { return value_; }
  operator double() const { return value_; }

private:
  float value_;
};

class BFloat16Like {
public:
  BFloat16Like() : value_(0.0f) {}
  BFloat16Like(double value) : value_(round_to_bfloat16(static_cast<float>(value))) {}
  operator float() const { return value_; }
  operator double() const { return value_; }

private:
  static float round_to_bfloat16(float value)
  {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t rounding_bias = ((bits >> 16) & 1u) + 0x7fffu;
    bits += rounding_bias;
    bits &= 0xffff0000u;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  float value_;
};

template <typename T>
static double to_double(T value)
{
  return static_cast<double>(value);
}

template <typename T>
static void dot(const size_t num_elements, const int iterations)
{
  const T fill_value = static_cast<T>(std::sqrt(65504.0 / num_elements));
  std::vector<T> src_a(num_elements, fill_value);
  std::vector<T> src_b(num_elements, fill_value);

  double sum = 0.0;
  for (size_t i = 0; i < num_elements; ++i) {
    sum += static_cast<float>(src_a[i]) * static_cast<float>(src_b[i]);
  }

  T dst{};
  auto start = std::chrono::steady_clock::now();
  for (int iter = 0; iter < iterations; iter++) {
    double acc = 0.0;
    for (size_t i = 0; i < num_elements; ++i) {
      acc += static_cast<float>(src_a[i]) * static_cast<float>(src_b[i]);
    }
    dst = static_cast<T>(acc);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  std::printf("Average cublasDotEx execution time %f (ms)\n",
              (time * 1e-6f) / iterations);
  std::printf("Host: %lf  Device: %lf\n", sum, to_double(dst));
  std::printf("%s\n\n", (std::fabs(to_double(dst) - sum) < 1e-1) ? "PASS" : "FAIL");
}

int main(int argc, char** argv)
{
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const long long parsed_elements = std::atoll(argv[1]);
  const int iterations = std::atoi(argv[2]);
  if (parsed_elements < 1 || iterations < 1) {
    return 1;
  }
  const size_t num_elements = static_cast<size_t>(parsed_elements);

  std::printf("\nFP64 Dot\n");
  dot<double>(num_elements, iterations);
  std::printf("\nFP32 Dot\n");
  dot<float>(num_elements, iterations);
  std::printf("\nFP16 Dot\n");
  dot<Float16Like>(num_elements, iterations);
  std::printf("\nBF16 Dot\n");
  dot<BFloat16Like>(num_elements, iterations);

  return EXIT_SUCCESS;
}
