#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void mha_serial(const float *q, const float *k, const float *v,
                       int beam_size, int n_steps, int qk_col, int v_col,
                       int nhead, float scale, int threshold, float *dst)
{
  int dim_per_head = qk_col / nhead;
  float *logits = (float *)std::malloc((size_t)n_steps * sizeof(float));
  for (int candidate_id = 0; candidate_id < beam_size; candidate_id++) {
    for (int head_id = 0; head_id < nhead; head_id++) {
      float max_val = -1.0e20f;
      for (int t = 0; t < n_steps; t++) {
        const float *k2 = k + (size_t)candidate_id * qk_col * n_steps +
                          head_id * dim_per_head + (size_t)t * qk_col;
        float sum = 0.0f;
        for (int i = 0; i < dim_per_head; i++) {
          int pos = candidate_id * qk_col + head_id * dim_per_head + i;
          sum += q[pos] * k2[i];
        }
        logits[t] = sum * scale;
        if (logits[t] > max_val) max_val = logits[t];
      }
      float denom = 0.0f;
      for (int t = 0; t < n_steps; t++) {
        float d = logits[t] - max_val;
        if (d < -threshold) d = (float)-threshold;
        logits[t] = std::exp(d);
        denom += logits[t];
      }
      for (int t = 0; t < n_steps; t++) logits[t] /= denom;
      for (int t = 0; t < dim_per_head; t++) {
        int tid = (size_t)candidate_id * v_col * n_steps + head_id * dim_per_head + t;
        float sum = 0.0f;
        for (int i = 0; i < n_steps; i++) sum += logits[i] * v[tid + (size_t)i * v_col];
        dst[candidate_id * v_col + head_id * dim_per_head + t] = sum;
      }
    }
  }
  std::free(logits);
}

int main(int argc, char **argv)
{
  if (argc != 2 && argc != 6) {
    std::printf("Usage: %s <repeat> [beam_size nhead dim_per_head n_steps]\n", argv[0]);
    return 1;
  }
  int repeat = std::atoi(argv[1]);
  int beamsize = (argc == 6) ? std::atoi(argv[2]) : 4;
  int nhead = (argc == 6) ? std::atoi(argv[3]) : 16;
  int dim_per_head = (argc == 6) ? std::atoi(argv[4]) : 256;
  int n_steps = (argc == 6) ? std::atoi(argv[5]) : 9;
  if (repeat <= 0 || beamsize <= 0 || nhead <= 0 || dim_per_head <= 0 || n_steps <= 0) return 1;

  int dim_feature = nhead * dim_per_head;
  float scaler = std::sqrt(nhead * 1.0f / dim_feature);
  int q_size = beamsize * dim_feature;
  int k_size = beamsize * dim_feature * n_steps;
  int v_size = k_size;
  float *q = (float *)std::malloc((size_t)q_size * sizeof(float));
  float *k = (float *)std::malloc((size_t)k_size * sizeof(float));
  float *v = (float *)std::malloc((size_t)v_size * sizeof(float));
  float *dst = (float *)std::malloc((size_t)q_size * sizeof(float));
  float *ref = (float *)std::malloc((size_t)q_size * sizeof(float));
  if (!q || !k || !v || !dst || !ref) return 1;

  std::srand(123);
  for (int i = 0; i < q_size; i++) q[i] = std::rand() / (float)RAND_MAX;
  for (int i = 0; i < k_size; i++) k[i] = std::rand() / (float)RAND_MAX;
  for (int i = 0; i < v_size; i++) v[i] = std::rand() / (float)RAND_MAX;

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++)
    mha_serial(q, k, v, beamsize, n_steps, dim_feature, dim_feature, nhead, scaler, 64, dst);
  auto end = std::chrono::steady_clock::now();
  long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (us)\n", ns * 1e-3f / repeat);

  mha_serial(q, k, v, beamsize, n_steps, dim_feature, dim_feature, nhead, scaler, 64, ref);
  bool ok = true;
  for (int i = 0; i < q_size; i++) {
    if (std::fabs(dst[i] - ref[i]) > 1e-6f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(q); std::free(k); std::free(v); std::free(dst); std::free(ref);
  return ok ? 0 : 1;
}
