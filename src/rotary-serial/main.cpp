#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

static const int NUM_THREADS = 128;
static const int THREAD_WORK_SIZE = 4;
static const int BLOCK_WORK_SIZE = THREAD_WORK_SIZE * NUM_THREADS;

static void launch_kernel(size_t numel, float *o1, float *o2,
                          const float *x1, const float *x2,
                          const float *cosines, const float *sines)
{
  for (size_t i = 0; i < numel; ++i) {
    o1[i] = x1[i] * cosines[i] - x2[i] * sines[i];
    o2[i] = x1[i] * sines[i] + x2[i] * cosines[i];
  }
}

static bool run_rotary(int repeat)
{
  if (repeat < 1) return false;
  const int rotary_dim = 128;
  const int rotary_pairs = rotary_dim / 2;
  const int num_tokens = BLOCK_WORK_SIZE * 10000;
  const size_t numel = (size_t)num_tokens * (size_t)rotary_pairs;

  std::printf("Number of tokens: %d\n", num_tokens);
  std::printf("Rotary dimensions per token: %d\n", rotary_dim);
  std::printf("Number of OpenMP teams (blocks): %zu, threads per team: %d\n",
              (numel + BLOCK_WORK_SIZE - 1) / BLOCK_WORK_SIZE, NUM_THREADS);

  // Preserve the original four input arrays and two output arrays. Input and
  // phase generation occur once, outside the original kernel-only timer.
  const size_t bytes = numel * sizeof(float);
  float *h_x1 = static_cast<float*>(std::malloc(bytes));
  float *h_x2 = static_cast<float*>(std::malloc(bytes));
  float *h_cos = static_cast<float*>(std::malloc(bytes));
  float *h_sin = static_cast<float*>(std::malloc(bytes));
  float *h_o1 = static_cast<float*>(std::malloc(bytes));
  float *h_o2 = static_cast<float*>(std::malloc(bytes));
  if (!h_x1 || !h_x2 || !h_cos || !h_sin || !h_o1 || !h_o2) {
    std::free(h_x1); std::free(h_x2); std::free(h_cos);
    std::free(h_sin); std::free(h_o1); std::free(h_o2);
    std::fprintf(stderr, "Allocation failed\n");
    return false;
  }
  std::mt19937 rng(12345);
  std::normal_distribution<float> input_dist(0.0f, 1.0f);
  for (size_t i = 0; i < numel; ++i) {
    const float position = (float)(i / rotary_pairs);
    const float pair_index = (float)(i % rotary_pairs);
    const float angle = position / std::pow(10000.0f, 2.0f * pair_index / rotary_dim);
    h_x1[i] = input_dist(rng);
    h_x2[i] = input_dist(rng);
    h_cos[i] = std::cos(angle);
    h_sin[i] = std::sin(angle);
  }
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) {
    launch_kernel(numel, h_o1, h_o2, h_x1, h_x2, h_cos, h_sin);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time: %f (us)\n", (time * 1e-3) / repeat);

  bool ok = true;
  for (size_t i = 0; i < numel; ++i) {
    const float r1 = h_x1[i] * h_cos[i] - h_x2[i] * h_sin[i];
    const float r2 = h_x1[i] * h_sin[i] + h_x2[i] * h_cos[i];
    if (!std::isfinite(h_o1[i]) || !std::isfinite(h_o2[i]) ||
        std::fabs(r1 - h_o1[i]) > 1e-3f || std::fabs(r2 - h_o2[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(h_x1); std::free(h_x2); std::free(h_cos);
  std::free(h_sin); std::free(h_o1); std::free(h_o2);
  return ok;
}

int main(int argc, char *argv[])
{
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  return run_rotary(std::atoi(argv[1])) ? 0 : 1;
}
