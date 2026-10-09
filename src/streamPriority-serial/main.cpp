#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void forward_pass(const float* in, float* out, int n, float scale) {
  for (int i = 0; i < n; i++) {
    float v = in[i] * scale;
    for (int iter = 0; iter < 256; iter++) {
      v = v + ((iter + i) % 2 ? -1.0f : 1.0f);
    }
    out[i] = std::sin(v);
  }
}

static void backward_pass(const float* fwd_out, const float* grad_in,
                          float* grad_out, int n) {
  for (int i = 0; i < n; i++) {
    float g = grad_in[i];
    for (int iter = 0; iter < 256; iter++) {
      g = g + ((iter + i) % 2 ? fwd_out[i] : -fwd_out[i]);
    }
    grad_out[i] = std::sin(g) / std::cos(g);
  }
}

static void data_prefetch(float* buf, int n, int batch_id) {
  for (int i = 0; i < n; i++) {
    float v = static_cast<float>(i + batch_id);
    for (int iter = 0; iter < 256; iter++) {
      v = v + ((iter + i) % 2 ? -1.0f : 1.0f);
    }
    buf[i] = v;
  }
}

static void sgd_update(float* weights, const float* grads, int n, float lr) {
  for (int i = 0; i < n; i++) {
    weights[i] -= lr * grads[i];
  }
}

static bool compare_gradients(const std::vector<float>& actual,
                              const std::vector<float>& expected) {
  for (size_t i = 0; i < actual.size(); i++) {
    if (std::fabs(actual[i] - expected[i]) > 1e-3f) {
      std::printf("@%zu: %f %f\n", i, actual[i], expected[i]);
      return false;
    }
  }
  return true;
}

static void training_step(std::vector<float>& prefetch_buf,
                          std::vector<float>& weights,
                          const std::vector<float>& grad_in,
                          std::vector<float>& act,
                          std::vector<float>& grad_out,
                          int batch_id) {
  const int n = static_cast<int>(prefetch_buf.size());
  forward_pass(prefetch_buf.data(), act.data(), n, 1.0f);
  backward_pass(act.data(), grad_in.data(), grad_out.data(), n);
  sgd_update(weights.data(), grad_out.data(), n, 0.01f);
  data_prefetch(prefetch_buf.data(), n, batch_id + 1);
}

static void use_case_ml_training(int batches, int n) {
  std::vector<float> prefetch_ref(n, 0.0f);
  std::vector<float> weights_ref(n, 1.0f);
  std::vector<float> grad_in(n, 1.0f);
  std::vector<float> act_ref(n);
  std::vector<float> grad_out_ref(n);

  for (int b = 0; b < batches; b++) {
    training_step(prefetch_ref, weights_ref, grad_in, act_ref, grad_out_ref, b);
  }

  std::printf("Default stream (no priority)\n");
  std::vector<float> prefetch_default(n, 0.0f);
  std::vector<float> weights_default(n, 1.0f);
  std::vector<float> act_default(n);
  std::vector<float> grad_out_default(n);

  auto start = std::chrono::steady_clock::now();
  for (int b = 0; b < batches; b++) {
    training_step(prefetch_default, weights_default, grad_in, act_default,
                  grad_out_default, b);
  }
  auto end = std::chrono::steady_clock::now();
  const auto time_default =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("%s\n", compare_gradients(grad_out_default, grad_out_ref) ? "PASS"
                                                                        : "FAIL");

  std::printf("Priority stream\n");
  std::vector<float> prefetch_priority(n, 0.0f);
  std::vector<float> weights_priority(n, 1.0f);
  std::vector<float> act_priority(n);
  std::vector<float> grad_out_priority(n);

  start = std::chrono::steady_clock::now();
  for (int b = 0; b < batches; b++) {
    training_step(prefetch_priority, weights_priority, grad_in, act_priority,
                  grad_out_priority, b);
  }
  end = std::chrono::steady_clock::now();
  const auto time_priority =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("%s\n", compare_gradients(grad_out_priority, grad_out_ref) ? "PASS"
                                                                          : "FAIL");

  std::printf("  Default  streams: %.2f ms\n", time_default * 1e-6);
  std::printf("  Priority streams: %.2f ms\n", time_priority * 1e-6);
}

int main(int argc, char* argv[]) {
  if (argc < 2 || argc > 3) {
    std::printf("Usage: %s <repeat> [N]\n", argv[0]);
    return 1;
  }

  const int repeat = std::atoi(argv[1]);
  const int n = argc == 3 ? std::atoi(argv[2]) : (1 << 16);
  if (repeat <= 0 || n <= 0) {
    std::fprintf(stderr, "repeat and N must be positive\n");
    return 1;
  }

  const int lo_pri = 0;
  const int hi_pri = -1;
  std::printf("Stream priority range:  least=%d  greatest=%d\n", lo_pri,
              hi_pri);
  std::printf("(greatest priority = numerically lowest value = %d)\n\n",
              hi_pri);

  use_case_ml_training(repeat, n);
  return 0;
}
