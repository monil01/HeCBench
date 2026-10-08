#include <chrono>
#include <cstdio>
#include <cstdlib>

static float sum_serial(const float *array, int n)
{
  float total = 0.0f;
  for (int i = 0; i < n; i++) total += array[i];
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
  for (int i = 0; i < n; i++) array[i] = -1.0f;

  bool ok = true;
  double time = 0.0;
  for (int r = 0; r < repeat; r++) {
    auto start = std::chrono::steady_clock::now();
    float result = sum_serial(array, n);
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
  return ok ? 0 : 1;
}
