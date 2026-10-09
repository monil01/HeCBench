#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static constexpr int THREADS_PER_BLOCK = 256;
static constexpr int LAUNCH_ITERATIONS = 3;

static void init_input(std::vector<float>& values) {
  std::srand(123);
  for (float& value : values) value = (std::rand() & 0xFF) / static_cast<float>(RAND_MAX);
}

static double reduce_once(const std::vector<float>& input, size_t num_blocks) {
  std::vector<double> partial(num_blocks, 0.0);
  for (size_t i = 0; i < input.size(); ++i) {
    partial[i % num_blocks] += static_cast<double>(input[i]);
  }

  double result = 0.0;
  for (double value : partial) result += value;
  return result;
}

static void usingGraph(const std::vector<float>& input, size_t num_blocks) {
  double reference = 0.0;
  for (float value : input) reference += value;

  double result = 0.0;
  for (int launch = 0; launch < LAUNCH_ITERATIONS; ++launch) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) result = reduce_once(input, num_blocks);
    const auto end = std::chrono::steady_clock::now();
    const auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    std::printf("%s\n", (std::fabs(result - reference) < 1e-6) ? "PASS" : "FAIL");
    std::printf("Execution time of using Graph: %f (us)\n\n", time * 1e-3);
  }
}

static void usingStream(const std::vector<float>& input, size_t num_blocks) {
  double reference = 0.0;
  for (float value : input) reference += value;

  double result = 0.0;
  for (int launch = 0; launch < LAUNCH_ITERATIONS; ++launch) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) result = reduce_once(input, num_blocks);
    const auto end = std::chrono::steady_clock::now();
    const auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    std::printf("%s\n", (std::fabs(result - reference) < 1e-6) ? "PASS" : "FAIL");
    std::printf("Execution time of using Stream: %f (us)\n\n", time * 1e-3);
  }
}

int main() {
  const size_t max_blocks = 512;
  const size_t sizes[] = {512, 512 * 512};

  for (size_t size : sizes) {
    std::printf("\n-----------------------------\n");
    std::printf("%zu elements\n", size);
    std::printf("Threads per block  = %d\n", THREADS_PER_BLOCK);
    std::printf("Launch iterations = %d\n", LAUNCH_ITERATIONS);

    std::vector<float> input(size);
    init_input(input);

    usingGraph(input, max_blocks);
    usingStream(input, max_blocks);
  }

  return EXIT_SUCCESS;
}
