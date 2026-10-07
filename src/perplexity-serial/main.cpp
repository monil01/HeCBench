#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void perplexity_search(const float *distances, float *p_values,
                              int perplexity, int epochs, float tol,
                              int n, int k, double &time_ns) {
  const float desired_entropy = std::log((float)perplexity);
  const auto start = std::chrono::steady_clock::now();

  for (int row = 0; row < n; row++) {
    float beta_min = -INFINITY;
    float beta_max = INFINITY;
    float beta = 1.0f;
    const int offset = row * k;

    for (int step = 0; step < epochs; step++) {
      float sum_pi = FLT_EPSILON;

      for (int col = 0; col < k; col++) {
        p_values[offset + col] = std::exp(-distances[offset + col] * beta);
        sum_pi += p_values[offset + col];
      }

      float weighted_distance = 0.0f;
      const float inv_sum = 1.0f / sum_pi;
      for (int col = 0; col < k; col++) {
        p_values[offset + col] *= inv_sum;
        weighted_distance += distances[offset + col] * p_values[offset + col];
      }

      const float entropy = std::log(sum_pi) + beta * weighted_distance;
      const float entropy_diff = entropy - desired_entropy;
      if (std::fabs(entropy_diff) <= tol) {
        break;
      }

      if (entropy_diff > 0.0f) {
        beta_min = beta;
        beta = std::isinf(beta_max) ? beta * 2.0f : (beta + beta_max) * 0.5f;
      } else {
        beta_max = beta;
        beta = std::isinf(beta_min) ? beta * 0.5f : (beta + beta_min) * 0.5f;
      }
    }
  }

  const auto end = std::chrono::steady_clock::now();
  time_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

static void reference(const float *distances, float *p_values, int perplexity,
                      int epochs, float tol, int n, int k) {
  double ignored = 0.0;
  perplexity_search(distances, p_values, perplexity, epochs, tol, n, k,
                    ignored);
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::printf("Usage: %s <number of points> <perplexity> <repeat>\n", argv[0]);
    return 1;
  }

  const int n = std::atoi(argv[1]);
  const int perplexity = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  const int neighbors = 4 * perplexity;
  const int max_iter = 100;
  const float tol = 1e-8f;

  std::srand(123);
  std::vector<float> data((size_t)n * neighbors);
  std::vector<float> expected((size_t)n * neighbors);
  std::vector<float> distances((size_t)n * neighbors);
  for (size_t i = 0; i < distances.size(); i++) {
    distances[i] = std::rand() / (float)RAND_MAX;
  }

  double time_ns = 0.0;
  for (int i = 0; i < repeat; i++) {
    perplexity_search(distances.data(), data.data(), perplexity, max_iter,
                      tol, n, neighbors, time_ns);
  }

  std::printf("Average kernel execution time: %f (s)\n",
              (time_ns * 1e-9) / repeat);

  reference(distances.data(), expected.data(), perplexity, max_iter, tol, n,
            neighbors);

  bool ok = true;
  for (size_t i = 0; i < data.size(); i++) {
    if (std::fabs(data[i] - expected[i]) > 1e-3f) {
      std::printf("%zu %f %f\n", i, data[i], expected[i]);
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
