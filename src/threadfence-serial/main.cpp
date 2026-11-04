#include <chrono>
#include <cstdio>
#include <cstdlib>

static float sum_serial(const float *array, int n, float *partials)
{
  const int block_size = 256;
  const int grids = (n - 1) / block_size + 1;
  for (int block = 0; block < grids; ++block) {
    float partial = 0.0f;
    const int start = block * block_size;
    const int count = n - start < block_size ? n - start : block_size;
    for (int lane = 0; lane < count; ++lane) partial += array[start + lane];
    partials[block] = partial;
  }
  // Preserve a legal ascending-lane schedule of the original final block.
  float total = 0.0f;
  for (int lane = 0; lane < block_size; ++lane)
    for (int block = lane; block < grids; block += block_size)
      total += partials[block];
  return total;
}

int main(int argc, char **argv)
{
  if (argc != 3) {
    std::printf("Usage: %s <repeat> <array length>\n", argv[0]);
    return 1;
  }
  int repeat = std::atoi(argv[1]);
  int n = std::atoi(argv[2]);
  if (repeat <= 0 || n <= 0) return 1;
  float *array = (float *)std::malloc((size_t)n * sizeof(float));
  if (!array) return 1;
  const int grids = (n - 1) / 256 + 1;
  float *partials = (float *)std::malloc((size_t)grids * sizeof(float));
  if (!partials) { std::free(array); return 1; }
  for (int i = 0; i < n; i++) array[i] = -1.0f;

  bool ok = true;
  double time = 0.0;
  for (int r = 0; r < repeat; r++) {
    auto start = std::chrono::steady_clock::now();
    float result = sum_serial(array, n, partials);
    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    if (result != -1.0f * n) {
      ok = false;
      break;
    }
  }
  if (ok) std::printf("Average kernel execution time: %f (ms)\n", time * 1e-6 / repeat);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(array);
  std::free(partials);
  return ok ? 0 : 1;
}
