#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "xorwow.h"

#define PI 3.14159265359f

namespace {

float rnorm() {
  float U1 = rand() / float(RAND_MAX);
  float U2 = rand() / float(RAND_MAX);
  return sqrtf(-2 * logf(U1)) * cosf(2 * PI * U2);
}

float rgamma(float a, float b) {
  float x;
  if (a > 1) {
    float d = a - 1.f / 3.f;
    float c = 1.f / sqrtf(9.f * d);
    bool flag = true;
    float V = 0.0f;
    while (flag) {
      float Z = rnorm();
      if (Z > -1.f / c) {
        V = powf(1.f + c * Z, 3.f);
        float U = rand() / (float)RAND_MAX;
        flag = logf(U) > (0.5f * Z * Z + d - d * V + d * logf(V));
      }
    }
    x = d * V / b;
  } else {
    x = rgamma(a + 1.f, b);
    float U = rand() / (float)RAND_MAX;
    x = x * powf(U, 1.f / a);
  }
  return x;
}

float sample_a(float a, float b, int N, float log_sum) {
  static float sigma = 2;
  float proposal = rnorm() * sigma + a;
  if (proposal <= 0) return a;

  float log_acceptance_ratio = (proposal - a) * log_sum +
                               N * (proposal - a) * logf(b) -
                               N * (lgamma(proposal) - lgamma(a));
  float U = rand() / float(RAND_MAX);

  if (logf(U) < log_acceptance_ratio) {
    sigma *= 1.1;
    return proposal;
  }
  sigma /= 1.1;
  return a;
}

float sample_b(float a, int N, float flat_sum) {
  float hyperA = N * a + 1;
  float hyperB = flat_sum;
  return rgamma(hyperA, hyperB);
}

// Literal original theta gamma sampler with the per-row cuRAND HOST API state.
float rgamma(gibbs_rng::State& state, float a, float b) {
  float d = a - 1.f / 3.f;
  float c = 1.f / sqrtf(9.f * d);
  bool flag = true;
  float V;
  while (flag) {
    float Z = state.normal();
    if (Z > -1.f / c) {
      V = powf(1.f + c * Z, 3.f);
      float U = state.uniform();
      flag = logf(U) > (0.5f * Z * Z + d - d * V + d * logf(V));
    }
  }
  return d * V / b;
}

}  // namespace

int main(int argc, char *argv[]) {
  const int seed = 123;
  srand(seed);

  int trials = 1000;
  if (argc > 2) trials = atoi(argv[2]);

  FILE *fp = nullptr;
  if (argc > 1) {
    fp = fopen(argv[1], "r");
  } else {
    printf("Please provide input filename\n");
    return 1;
  }

  if (fp == nullptr) {
    printf("Cannot read file \n");
    return 1;
  }

  int N = 0;
  char line[128];
  while (fgets(line, sizeof line, fp) != nullptr) N++;
  rewind(fp);

  std::vector<int> y(N);
  std::vector<float> n(N);
  std::vector<float> theta(N);

  for (int i = 0; i < N; i++) {
    fscanf(fp, "%d %f", &y[i], &n[i]);
  }
  fclose(fp);

  auto rng = gibbs_rng::initialize(N, seed);
  const int nSumBlocks = (N + 255) / 256;
  std::vector<float> host_fpsum(nSumBlocks), host_lpsum(nSumBlocks);

  float a = 20;
  float b = 1;
  double mean_a = 0.0;
  double mean_b = 0.0;
  double total_time = 0.0;

  for (int i = 0; i < trials; i++) {
    auto start = std::chrono::steady_clock::now();
    for (int id = 0; id < N; ++id) {
      const float hyperA = a + y[id];
      const float hyperB = b + n[id];
      theta[id] = (hyperA < 1.f)
                      ? rgamma(rng[id], hyperA + 1.f, hyperB) *
                            powf(rng[id].uniform(), 1.f / hyperA)
                      : rgamma(rng[id], hyperA, hyperB);
    }
    // Original sum_blocks:256 lanes, zero padding, then the fixed halving tree.
    for (int block = 0; block < nSumBlocks; ++block) {
      std::array<float,256> flats{}, logs{};
      for (int lane = 0; lane < 256; ++lane) {
        int id = block * 256 + lane;
        if (id < N) { flats[lane] = theta[id]; logs[lane] = logf(theta[id]); }
      }
      for (int offset = 128; offset; offset /= 2)
        for (int lane = 0; lane < offset; ++lane) {
          flats[lane] += flats[lane + offset];
          logs[lane] += logs[lane + offset];
        }
      host_fpsum[block] = flats[0]; host_lpsum[block] = logs[0];
    }
    auto end = std::chrono::steady_clock::now();
    auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    total_time += time;

    float flat_sum = 0.0f, log_sum = 0.0f;
    for (int block = 0; block < nSumBlocks; ++block) {
      flat_sum += host_fpsum[block]; log_sum += host_lpsum[block];
    }

    a = sample_a(a, b, N, log_sum);
    mean_a += a;
    b = sample_b(a, N, flat_sum);
    mean_b += b;
  }

  printf("Average execution time of kernels: %f (us)\n",
         (total_time * 1e-3f) / trials);
  printf("a = %lf (avg), b = %lf (avg)\n", mean_a / trials, mean_b / trials);
  return EXIT_SUCCESS;
}
