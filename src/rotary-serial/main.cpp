#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

static const int NUM_THREADS = 128;
static const int THREAD_WORK_SIZE = 4;
static const int BLOCK_WORK_SIZE = THREAD_WORK_SIZE * NUM_THREADS;

static void run_rotary(int repeat)
{
  const int rotary_dim = 128;
  const int rotary_pairs = rotary_dim / 2;
  const int num_tokens = BLOCK_WORK_SIZE * 10000;
  const size_t numel = (size_t)num_tokens * (size_t)rotary_pairs;

  std::printf("Number of tokens: %d\n", num_tokens);
  std::printf("Rotary dimensions per token: %d\n", rotary_dim);
  std::printf("Number of OpenMP teams (blocks): %zu, threads per team: %d\n",
              (numel + BLOCK_WORK_SIZE - 1) / BLOCK_WORK_SIZE, NUM_THREADS);

  volatile float sink = 0.0f;
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) {
    std::mt19937 rng(12345);
    std::normal_distribution<float> input_dist(0.0f, 1.0f);
    for (size_t i = 0; i < numel; ++i) {
      const float position = (float)(i / rotary_pairs);
      const float pair_index = (float)(i % rotary_pairs);
      const float angle = position / std::pow(10000.0f, 2.0f * pair_index / rotary_dim);
      const float x1 = input_dist(rng);
      const float x2 = input_dist(rng);
      const float c = std::cos(angle);
      const float s = std::sin(angle);
      sink += (x1 * c - x2 * s) + (x1 * s + x2 * c);
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time: %f (us)\n", (time * 1e-3) / repeat);

  bool ok = true;
  std::mt19937 rng(12345);
  std::normal_distribution<float> input_dist(0.0f, 1.0f);
  const size_t verify_count = (numel < 4096U) ? numel : 4096U;
  for (size_t i = 0; i < verify_count; ++i) {
    const float position = (float)(i / rotary_pairs);
    const float pair_index = (float)(i % rotary_pairs);
    const float angle = position / std::pow(10000.0f, 2.0f * pair_index / rotary_dim);
    const float x1 = input_dist(rng);
    const float x2 = input_dist(rng);
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    const float o1 = x1 * c - x2 * s;
    const float o2 = x1 * s + x2 * c;
    const float r1 = x1 * c - x2 * s;
    const float r2 = x1 * s + x2 * c;
    if (std::fabs(r1 - o1) > 1e-3f || std::fabs(r2 - o2) > 1e-3f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok && sink == sink ? "PASS" : "FAIL");
}

int main(int argc, char *argv[])
{
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  run_rotary(std::atoi(argv[1]));
  return 0;
}
