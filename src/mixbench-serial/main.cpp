#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define VECTOR_SIZE (8 * 1024 * 1024)
#define granularity (8)
#define fusion_degree (4)
#define seed 0.1f

static void benchmark_func(float *cd, int grid_dim, int block_dim, int compute_iterations) {
  const unsigned int blockSize = block_dim;
  const int stride = blockSize;
  const int big_stride = grid_dim * blockSize * granularity;

  for (int team = 0; team < grid_dim; team++) {
    for (int thread = 0; thread < block_dim; thread++) {
      int idx = team * block_dim * granularity + thread;
      float tmps[granularity];
      for (int k = 0; k < fusion_degree; k++) {
        for (int j = 0; j < granularity; j++) {
          tmps[j] = cd[idx + j * stride + k * big_stride];
          for (int i = 0; i < compute_iterations; i++)
            tmps[j] = tmps[j] * tmps[j] + (float)seed;
        }

        float sum = 0.0f;
        for (int j = 0; j < granularity; j += 2)
          sum += tmps[j] * tmps[j + 1];

        for (int j = 0; j < granularity; j++)
          cd[idx + k * big_stride] = sum;
      }
    }
  }
}

// Finite recurrence for the original all-zero input. Only the first lane
// of each eight-lane group is written; the other seven inputs stay zero.
static float expected_active_value(int compute_iterations, int repeat) {
  float zero = 0.0f;
  for (int i = 0; i < compute_iterations; ++i)
    zero = zero * zero + (float)seed;
  float active = 0.0f;
  for (int phase = 0; phase < 2; ++phase) {
    for (int call = 0; call < repeat; ++call) {
      float evolved = active;
      for (int i = 0; i < compute_iterations; ++i)
        evolved = evolved * evolved + (float)seed;
      float sum = evolved * zero;
      for (int pair = 1; pair < granularity / 2; ++pair)
        sum += zero * zero;
      active = sum;
    }
  }
  return active;
}

static bool mixbenchCPU(long size, int compute_iterations, int repeat) {
  const char *benchtype = "compute with global memory (block strided)";
  printf("Trade-off type:%s\n", benchtype);
  float *cd = (float*) malloc(size * sizeof(float));
  for (int i = 0; i < size; i++) cd[i] = 0.0f;

  const long reduced_grid_size = size / granularity / 128;
  const int block_dim = 256;
  const int grid_dim = (int)(reduced_grid_size / block_dim);
  assert(grid_dim > 0);

  for (int i = 0; i < repeat; i++)
    benchmark_func(cd, grid_dim, block_dim, compute_iterations);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++)
    benchmark_func(cd, grid_dim, block_dim, compute_iterations);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Total kernel execution time: %f (s)\n", time * 1e-9f);

  bool ok = true;
  const float active_expected = expected_active_value(compute_iterations, repeat);
  const long active_end = (long)grid_dim * block_dim * granularity * fusion_degree;
  for (int i = 0; i < size; i++) {
    const bool written = i < active_end && i % (block_dim * granularity) < block_dim;
    const float expected = written ? active_expected : 0.0f;
    if (!std::isfinite(cd[i]) || fabsf(cd[i] - expected) > 1e-6f) {
      ok = false;
      printf("Verification failed at index %d: %f\n", i, cd[i]);
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  free(cd);
  return ok;
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    printf("Usage: %s <compute iterations> <repeat>\n", argv[0]);
    return 1;
  }
  const int compute_iterations = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  unsigned int datasize = VECTOR_SIZE * sizeof(float);
  printf("Buffer size: %dMB\n", datasize / (1024 * 1024));
  return mixbenchCPU(VECTOR_SIZE, compute_iterations, repeat) ? 0 : 1;
}
