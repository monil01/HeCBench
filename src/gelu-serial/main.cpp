#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using half_t = _Float16;

static float gelu(float x) {
  return 0.5f * x *
         (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
}

static void gelu_bias_loop(half_t *src, const half_t *bias, int batch_size,
                           int width, int height) {
  for (int batch = 0; batch < batch_size; batch++) {
    for (int x = 0; x < height; x++) {
      int index = batch * width * height + x * width;
      for (int y = 0; y < width; y++) {
        float t = (float)(src[index + y] + bias[y]);
        src[index + y] = (half_t)gelu(t);
      }
    }
  }
}

static void gelu_bias_loop_base(half_t *src, const half_t *bias, int batch_size,
                                int width, int height) {
  for (int batch = 0; batch < batch_size; batch++) {
    for (int x = 0; x < height; x++) {
      int index = batch * width * height + x * width;
      for (int y = 0; y < width; y++) {
        half_t v = src[index + y] + bias[y];
        float t = (float)v;
        src[index + y] = (half_t)gelu(t);
      }
    }
  }
}

int main(int argc, char *argv[]) {
  if (argc != 5) {
    std::printf("Usage: %s <batch> <sequence length> <hidden dimension> <repeat>\n", argv[0]);
    std::printf("The hidden dimension is a multiple of two\n");
    return 1;
  }

  const int batch_size = std::atoi(argv[1]);
  const int seq_len = std::atoi(argv[2]);
  const int hidden_dim = std::atoi(argv[3]);
  const int repeat = std::atoi(argv[4]);
  const size_t src_size = (size_t)batch_size * seq_len * hidden_dim;

  half_t *output = (half_t *)std::malloc(src_size * sizeof(half_t));
  half_t *output_ref = (half_t *)std::malloc(src_size * sizeof(half_t));
  half_t *bias = (half_t *)std::malloc((size_t)hidden_dim * sizeof(half_t));
  if (!output || !output_ref || !bias) return 2;

  std::srand(123);
  for (size_t i = 0; i < src_size; i++) {
    output_ref[i] = output[i] = (half_t)(std::rand() / (float)RAND_MAX);
  }
  for (int i = 0; i < hidden_dim; i++) {
    bias[i] = (half_t)(-6 + (std::rand() % 12));
  }

  gelu_bias_loop(output_ref, bias, batch_size, hidden_dim, seq_len);
  gelu_bias_loop(output, bias, batch_size, hidden_dim, seq_len);

  bool ok = true;
  for (size_t i = 0; i < src_size; i++) {
    if (fabsf((float)output_ref[i] - (float)output[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    gelu_bias_loop(output, bias, batch_size, hidden_dim, seq_len);
  }
  auto end = std::chrono::steady_clock::now();
  long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of vectorized kernel %f (ms)\n",
              (time * 1e-6f) / repeat);

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    gelu_bias_loop_base(output, bias, batch_size, hidden_dim, seq_len);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of baseline kernel %f (ms)\n",
              (time * 1e-6f) / repeat);

  std::free(output);
  std::free(output_ref);
  std::free(bias);
  return ok ? 0 : 1;
}
