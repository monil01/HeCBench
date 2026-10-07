#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "reference.h"

static float* attention_serial(const float* key, const float* value, const float* query,
                               const int n, const int d, const int repeat)
{
  float* dot_product = (float*) malloc(n * sizeof(float));
  float* score = (float*) malloc(n * sizeof(float));
  float* output = (float*) malloc(d * sizeof(float));

  auto start = std::chrono::steady_clock::now();
  for (int k = 0; k < repeat; k++) {
    float exp_sum = 0.0f;
    for (int i = 0; i < n; i++) {
      float sum = 0.0f;
      for (int j = 0; j < d; j++)
        sum += key[i * d + j] * query[j];
      dot_product[i] = sum;
      exp_sum += expf(sum);
    }

    for (int i = 0; i < n; i++)
      score[i] = expf(dot_product[i]) / exp_sum;

    for (int j = 0; j < d; j++) {
      float sum = 0.0f;
      for (int i = 0; i < n; i++)
        sum += score[i] * value[i * d + j];
      output[j] = sum;
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of kernels %f (ms)\n", time * 1e-6f / repeat);

  free(dot_product);
  free(score);
  return output;
}

int main(int argc, char* argv[]) {
  if (argc != 4) {
    printf("Usage: %s <rows> <columns> <repeat>\n", argv[0]);
    return 1;
  }
  const int n = atoi(argv[1]);
  const int d = atoi(argv[2]);
  const int r = atoi(argv[3]);

  size_t q_size = (size_t)d;
  size_t kv_size = (size_t)d * n;
  float* key = (float*) malloc(kv_size * sizeof(float));
  float* value = (float*) malloc(kv_size * sizeof(float));
  float* query = (float*) malloc(q_size * sizeof(float));

  std::mt19937 gen(19937);
  std::uniform_real_distribution<float> dist(-0.01f, 0.01f);

  for (size_t i = 0; i < kv_size; i++) {
    key[i] = dist(gen);
    value[i] = dist(gen);
    query[i % d] = dist(gen);
  }

  float* hout = attention_host(key, value, query, n, d);
  float* dout = attention_serial(key, value, query, n, d, r);

  bool ok = true;
  for (int i = 0; i < d; i++) {
    if (fabsf(hout[i] - dout[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  free(key);
  free(value);
  free(query);
  free(dout);
  free(hout);
  return 0;
}
