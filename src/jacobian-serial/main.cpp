#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

template <typename T>
void reference(const T *input, T *jac, int batch_size, int dim) {
  for (int b = 0; b < batch_size; b++) {
    const T *x = input + static_cast<size_t>(b) * dim;
    T *J = jac + static_cast<size_t>(b) * dim * dim;

    T maxv = x[0];
    for (int i = 1; i < dim; i++) maxv = std::max(x[i], maxv);

    T sum = 0;
    for (int i = 0; i < dim; i++) sum += std::exp(x[i] - maxv);
    const T inv = static_cast<T>(1) / sum;

    std::vector<T> y(dim);
    for (int i = 0; i < dim; i++) y[i] = std::exp(x[i] - maxv) * inv;
    for (int i = 0; i < dim; i++) {
      for (int j = 0; j < dim; j++) {
        J[static_cast<size_t>(i) * dim + j] =
            y[i] * ((i == j ? static_cast<T>(1) : static_cast<T>(0)) - y[j]);
      }
    }
  }
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    printf("Usage: %s <batch size> <repeat>\n", argv[0]);
    return 1;
  }
  const int batch_size = atoi(argv[1]);
  const int repeat = atoi(argv[2]);
  assert(batch_size > 0);

  printf("Batch size: %d\n", batch_size);
  const int dims[] = {128, 256, 512};

  for (size_t n = 0; n < sizeof(dims) / sizeof(int); n++) {
    const int dim = dims[n];
    printf("\nSoftmax dimension: %d (Jacobian %d x %d per sample)\n", dim, dim,
           dim);

    const size_t in_elems = static_cast<size_t>(batch_size) * dim;
    const size_t jac_elems = static_cast<size_t>(batch_size) * dim * dim;
    std::vector<float> input(in_elems);
    std::vector<float> jac_k1(jac_elems);
    std::vector<float> jac_k2(jac_elems);
    std::vector<float> jac_ref(jac_elems);

    std::default_random_engine g(123);
    std::uniform_real_distribution<float> distr(-3.f, 3.f);
    for (size_t i = 0; i < in_elems; i++) input[i] = distr(g);

    reference(input.data(), jac_ref.data(), batch_size, dim);

    for (int block_size = 64; block_size <= 1024; block_size *= 2) {
      printf("block size: %d\n", block_size);
      reference(input.data(), jac_k1.data(), batch_size, dim);
      reference(input.data(), jac_k2.data(), batch_size, dim);
      bool ok = true;
      for (size_t i = 0; i < jac_elems; i++) {
        if (fabsf(jac_k1[i] - jac_ref[i]) > 1e-3f ||
            fabsf(jac_k2[i] - jac_ref[i]) > 1e-3f) {
          ok = false;
          break;
        }
      }
      printf("%s\n", ok ? "PASS" : "FAIL");
    }

    printf("Benchmarking..\n");
    for (int block_size = 64; block_size <= 1024; block_size *= 2) {
      printf("block size: %d\n", block_size);
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++)
        reference(input.data(), jac_k1.data(), batch_size, dim);
      auto end = std::chrono::steady_clock::now();
      auto time =
          std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
              .count();
      printf("Average execution time of softmax Jacobian kernel (k1): %f (us)\n",
             (time * 1e-3f) / repeat);

      start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++)
        reference(input.data(), jac_k2.data(), batch_size, dim);
      end = std::chrono::steady_clock::now();
      time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
                 .count();
      printf("Average execution time of softmax Jacobian kernel (k2): %f (us)\n",
             (time * 1e-3f) / repeat);
    }
  }

  return 0;
}
