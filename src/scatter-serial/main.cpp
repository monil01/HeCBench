#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

enum class Reduction { Mul, Div, Sum, Min, Max };

template <typename T, Reduction R> constexpr T initial_value()
{
  if constexpr (R == Reduction::Mul || R == Reduction::Div) return T{1};
  if constexpr (R == Reduction::Sum) return T{0};
  if constexpr (R == Reduction::Min) return std::numeric_limits<T>::max();
  return std::numeric_limits<T>::lowest();
}

template <typename T, Reduction R> void update(T &dst, T value)
{
  if constexpr (R == Reduction::Mul) dst *= value;
  else if constexpr (R == Reduction::Div) dst /= value;
  else if constexpr (R == Reduction::Sum) dst += value;
  else if constexpr (R == Reduction::Min) dst = std::min(dst, value);
  else dst = std::max(dst, value);
}

template <typename T, Reduction R>
static bool scatter(int64_t num_elems, int repeat)
{
  const int64_t out_size = num_elems / 2;
  std::vector<int64_t> index(static_cast<size_t>(num_elems));
  std::vector<T> source(static_cast<size_t>(num_elems));
  std::vector<T> output(static_cast<size_t>(out_size));
  std::vector<T> reference(static_cast<size_t>(out_size));

  std::srand(123);
  for (int64_t i = 0; i < num_elems; ++i) {
    index[static_cast<size_t>(i)] = std::rand() % out_size;
    source[static_cast<size_t>(i)] = std::rand() % 2 ? T{1} : T{-1};
  }

  int64_t elapsed = 0;
  for (int r = 0; r < repeat; ++r) {
    std::fill(output.begin(), output.end(), initial_value<T, R>());
    const auto start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < num_elems; ++i)
      update<T, R>(output[static_cast<size_t>(index[static_cast<size_t>(i)])],
                   source[static_cast<size_t>(i)]);
    const auto end = std::chrono::steady_clock::now();
    elapsed += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }
  std::printf("Average execution time of kernel: %f (us)\n",
              (elapsed * 1e-3f) / repeat);

  std::fill(reference.begin(), reference.end(), initial_value<T, R>());
  for (int64_t i = 0; i < num_elems; ++i)
    update<T, R>(reference[static_cast<size_t>(index[static_cast<size_t>(i)])],
                 source[static_cast<size_t>(i)]);

  for (int64_t i = 0; i < out_size; ++i) {
    if (std::abs(static_cast<double>(output[static_cast<size_t>(i)]) -
                 static_cast<double>(reference[static_cast<size_t>(i)])) > 1e-3)
      return false;
  }
  std::printf("%s\n\n", "PASS");
  return true;
}

#define RUN(T, R) ok = scatter<T, Reduction::R>(num_elements, repeat) && ok

int main(int argc, char **argv)
{
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }
  const int64_t num_elements = std::atoll(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (num_elements < 2 || repeat < 1) return 1;

  bool ok = true;
  std::printf("INT32 scatter (mul, div, sum, min, max)\n");
  RUN(int32_t, Mul); RUN(int32_t, Div); RUN(int32_t, Sum); RUN(int32_t, Min); RUN(int32_t, Max);
  std::printf("INT64 scatter (mul, div, sum, min, max)\n");
  RUN(int64_t, Mul); RUN(int64_t, Div); RUN(int64_t, Sum); RUN(int64_t, Min); RUN(int64_t, Max);
  std::printf("FP32 scatter (mul, div, sum, min, max)\n");
  RUN(float, Mul); RUN(float, Div); RUN(float, Sum); RUN(float, Min); RUN(float, Max);
  std::printf("FP64 scatter (mul, div, sum, min, max)\n");
  RUN(double, Mul); RUN(double, Div); RUN(double, Sum); RUN(double, Min); RUN(double, Max);
  return ok ? 0 : 1;
}
