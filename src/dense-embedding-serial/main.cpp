#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

template <typename T>
static void reference(const T* input, const T* dense, T* output,
                      int embedding_dim, int batch_size, const int* offset) {
  for (int batch_idx = 0; batch_idx < batch_size; batch_idx++) {
    const int range = offset[batch_idx + 1] - offset[batch_idx];
    for (int idx = 0; idx < embedding_dim; idx++) {
      const T dense_elem = dense[batch_idx * embedding_dim + idx];
      for (int nested_idx = idx; nested_idx < range; nested_idx += embedding_dim) {
        output[offset[batch_idx] + nested_idx] =
            input[offset[batch_idx] + nested_idx] + dense_elem;
      }
    }
  }
}

static void kernel1(const float* input, const float* dense, float* output,
                    int ncols, int batch_size, const int* offset, int block_size) {
  for (int batch_idx = 0; batch_idx < batch_size; batch_idx++) {
    const int range = offset[batch_idx + 1] - offset[batch_idx];
    for (int tid = 0; tid < block_size; tid++) {
      for (int idx = tid; idx < ncols; idx += block_size) {
        float dense_elem = dense[batch_idx * ncols + idx];
        for (int nested_idx = idx; nested_idx < range; nested_idx += ncols) {
          output[offset[batch_idx] + nested_idx] =
              input[offset[batch_idx] + nested_idx] + dense_elem;
        }
      }
    }
  }
}

static void kernel2(const float* input, const float* dense, float* output,
                    int ncols, int batch_size, const int* offset, int block_size) {
  for (int batch_idx = 0; batch_idx < batch_size; batch_idx++) {
    const int start = offset[batch_idx];
    const int range = offset[batch_idx + 1] - start;
    for (int tid = 0; tid < block_size; tid++) {
      for (int idx = tid; idx < ncols; idx += block_size) {
        float dense_elem = dense[batch_idx * ncols + idx];
        for (int nested_idx = idx; nested_idx < range; nested_idx += ncols) {
          output[start + nested_idx] = input[start + nested_idx] + dense_elem;
        }
      }
    }
  }
}

static void kernel3(const float* input, const float* dense, float* output,
                    int ncols, int batch_size, const int* offset) {
  for (int batch_idx = 0; batch_idx < batch_size; batch_idx++) {
    const int start = offset[batch_idx];
    const int range = offset[batch_idx + 1] - start;
    for (int idx = 0; idx < range; idx++) {
      output[start + idx] = input[start + idx] + dense[batch_idx * ncols + idx % ncols];
    }
  }
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::printf("Usage: %s <number of rows> <batch size> <repeat>\n", argv[0]);
    return 1;
  }
  const int nrows = std::atoi(argv[1]);
  const int batch_size = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  assert(nrows > batch_size * batch_size);

  std::printf("Number of rows in the embedding table: %d\n", nrows);
  std::printf("Batch size: %d\n", batch_size);
  const int embed_dims[] = {768, 2048, 12288};

  for (size_t n = 0; n < sizeof(embed_dims) / sizeof(int); n++) {
    int ncols = embed_dims[n];
    std::printf("\nEmbedding dimension: %d\n", ncols);
    int input_size = nrows * ncols;
    int dense_size = batch_size * ncols;
    float* input = (float*)std::malloc((size_t)input_size * sizeof(float));
    float* dense = (float*)std::malloc((size_t)dense_size * sizeof(float));
    float* output_k1 = (float*)std::malloc((size_t)input_size * sizeof(float));
    float* output_k2 = (float*)std::malloc((size_t)input_size * sizeof(float));
    float* output_k3 = (float*)std::malloc((size_t)input_size * sizeof(float));
    float* output_ref = (float*)std::malloc((size_t)input_size * sizeof(float));
    int* offset = (int*)std::malloc((size_t)(batch_size + 1) * sizeof(int));
    if (!input || !dense || !output_k1 || !output_k2 || !output_k3 || !output_ref || !offset) return 1;

    std::srand(123);
    offset[0] = 0;
    for (int i = 1; i <= batch_size; i++) {
      offset[i] = offset[i - 1] + (std::rand() % batch_size + 1) * ncols;
    }

    std::default_random_engine g(123);
    std::uniform_real_distribution<float> distr(-1.0f, 1.0f);
    for (int i = 0; i < dense_size; i++) dense[i] = distr(g);
    for (int i = 0; i < input_size; i++) {
      input[i] = distr(g);
      output_k1[i] = output_k2[i] = output_k3[i] = output_ref[i] = 0.0f;
    }

    reference(input, dense, output_ref, ncols, batch_size, offset);
    for (int block_size = 128; block_size <= 1024; block_size *= 2) {
      std::printf("block size: %d\n", block_size);
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) kernel1(input, dense, output_k1, ncols, batch_size, offset, block_size);
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      std::printf("Average execution time of dense embedding kernel (k1): %f (us)\n", (time * 1e-3f) / repeat);

      start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) kernel2(input, dense, output_k2, ncols, batch_size, offset, block_size);
      end = std::chrono::steady_clock::now();
      time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      std::printf("Average execution time of dense embedding kernel (k2): %f (us)\n", (time * 1e-3f) / repeat);

      start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) kernel3(input, dense, output_k3, ncols, batch_size, offset);
      end = std::chrono::steady_clock::now();
      time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      std::printf("Average execution time of dense embedding kernel (k3): %f (us)\n", (time * 1e-3f) / repeat);

      bool ok = true;
      for (int i = 0; i < input_size; i++) {
        if (std::fabs(output_k1[i] - output_ref[i]) > 1e-3f ||
            std::fabs(output_k2[i] - output_ref[i]) > 1e-3f ||
            std::fabs(output_k3[i] - output_ref[i]) > 1e-3f) {
          ok = false;
          break;
        }
      }
      std::printf("%s\n", ok ? "PASS" : "FAIL");
    }
    std::free(input); std::free(dense); std::free(output_k1); std::free(output_k2);
    std::free(output_k3); std::free(output_ref); std::free(offset);
  }
  return 0;
}
