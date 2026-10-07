#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#define min(a, b) (a) < (b) ? (a) : (b)

static float michalewicz(const float *xValues, const int dim) {
  float result = 0;
  for (int i = 0; i < dim; ++i) {
    float a = sinf(xValues[i]);
    float b = sinf(((i + 1) * xValues[i] * xValues[i]) / (float)M_PI);
    float c = powf(b, 20);
    result += a * c;
  }
  return -1.0f * result;
}

static void Error(float value, int dim) {
  std::printf("Global minima = %f\n", value);
  float trueMin = 0.0;
  if (dim == 2) {
    trueMin = -1.8013f;
  } else if (dim == 5) {
    trueMin = -4.687658f;
  } else if (dim == 10) {
    trueMin = -9.66015f;
  }
  std::printf("Error = %f\n", std::fabs(trueMin - value));
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of vectors> <repeat>\n", argv[0]);
    return 1;
  }

  const size_t n = std::atol(argv[1]);
  const int repeat = std::atoi(argv[2]);

  std::mt19937 gen(19937);
  std::uniform_real_distribution<float> dis(0.0, 4.0);

  const int dims[] = {2, 5, 10};

  for (int d = 0; d < 3; d++) {
    const int dim = dims[d];
    const size_t size = n * dim;
    const size_t size_bytes = size * sizeof(float);

    float *values = (float *)std::malloc(size_bytes);
    if (values == nullptr) {
      std::printf("input allocation failed\n");
      return 1;
    }

    for (size_t i = 0; i < size; i++) {
      values[i] = dis(gen);
    }

    float minValue = 0;

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      for (size_t j = 0; j < n; j++) {
        minValue = min(minValue, michalewicz(values + j * dim, dim));
      }
    }

    auto end = std::chrono::steady_clock::now();
    auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    std::printf("Average execution time of kernel (dim = %d): %f (us)\n", dim,
                (time * 1e-3f) / repeat);

    Error(minValue, dim);
    std::free(values);
  }

  return 0;
}
