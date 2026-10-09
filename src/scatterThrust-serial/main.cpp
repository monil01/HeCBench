#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

template <typename scalar_t>
static void scatter(int64_t num_elems, int repeat)
{
  std::vector<int64_t> idx(static_cast<size_t>(num_elems));
  std::vector<scalar_t> src(static_cast<size_t>(num_elems));
  std::vector<scalar_t> out(static_cast<size_t>(num_elems));

  srand(123);
  for (int64_t i = 0; i < num_elems; i++) {
    idx[static_cast<size_t>(i)] = num_elems - 1 - i;
    src[static_cast<size_t>(i)] = static_cast<scalar_t>(i);
  }

  int64_t time = 0;
  for (int r = 0; r < repeat; r++) {
    std::fill(out.begin(), out.end(), scalar_t{});
    auto start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < num_elems; i++) {
      out[static_cast<size_t>(idx[static_cast<size_t>(i)])] =
          src[static_cast<size_t>(i)];
    }
    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }

  std::printf("Average execution time of thrust::scatter: %f (us)\n",
              (time * 1e-3f) / repeat);

  bool ok = true;
  for (int64_t i = 0; i < num_elems; i++) {
    if (out[static_cast<size_t>(i)] != static_cast<scalar_t>(num_elems - 1 - i)) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n\n", ok ? "PASS" : "FAIL");
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const int64_t num_elements = std::atoll(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (num_elements < 1 || repeat < 1) {
    return 1;
  }

  std::printf("INT8 scatter\n");
  scatter<int8_t>(num_elements, repeat);
  std::printf("INT16 scatter\n");
  scatter<int16_t>(num_elements, repeat);
  std::printf("INT32 scatter\n");
  scatter<int32_t>(num_elements, repeat);
  std::printf("INT64 scatter\n");
  scatter<int64_t>(num_elements, repeat);
  std::printf("FP32 scatter\n");
  scatter<float>(num_elements, repeat);
  std::printf("FP64 scatter\n");
  scatter<double>(num_elements, repeat);
  return 0;
}
