// Serial reference for grouped GEMM.
//
// Mirrors src/blas-groupgemm-cuda/main.cu without CUDA/cuBLAS. Matrices are
// column-major and each expert/group computes:
//   C[g] = A[g] * B[g]

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

static inline void groupedGemm_ref(const std::vector<int> &m,
                                   const std::vector<int> &n,
                                   const std::vector<int> &k,
                                   float alpha, float beta,
                                   const std::vector<std::vector<float>> &A,
                                   const std::vector<std::vector<float>> &B,
                                   std::vector<std::vector<float>> &C)
{
  const int groups = (int)m.size();
  for (int g = 0; g < groups; g++) {
    const int M = m[g], N = n[g], K = k[g];
    const float *Ag = A[g].data();
    const float *Bg = B[g].data();
    float *Cg = C[g].data();
    for (int j = 0; j < N; j++) {
      for (int i = 0; i < M; i++) {
        float acc = 0.0f;
        for (int p = 0; p < K; p++)
          acc += Ag[i + (size_t)p * M] * Bg[p + (size_t)j * K];
        Cg[i + (size_t)j * M] = alpha * acc + beta * Cg[i + (size_t)j * M];
      }
    }
  }
}

static inline bool verify(const std::vector<std::vector<float>> &test,
                          const std::vector<std::vector<float>> &ref,
                          double tol)
{
  double max_err = 0.0;
  for (size_t g = 0; g < ref.size(); g++)
    for (size_t i = 0; i < ref[g].size(); i++)
      max_err = std::fmax(max_err, std::fabs((double)test[g][i] - (double)ref[g][i]));
  bool ok = max_err <= tol;
  std::printf("Maximum absolute error: %e (tolerance %e) -> %s\n",
              max_err, tol, ok ? "PASS" : "FAIL");
  return ok;
}

static inline void performance(const std::vector<int> &m,
                               const std::vector<int> &n,
                               const std::vector<int> &k,
                               double avg_time_us)
{
  double total_ops = 0.0;
  for (size_t g = 0; g < m.size(); g++)
    total_ops += 2.0 * m[g] * n[g] * k[g];
  double perf = total_ops / (avg_time_us * 1e3);
  const char *scale = "G";
  if (perf >= 1000.0) {
    perf /= 1000.0;
    scale = "T";
  }
  std::printf("Average execution time: %.3f (us) | performance: %.2f %sFLOP/s\n",
              avg_time_us, perf, scale);
}

static void groupedGemm(const char *name,
                        const std::vector<int> &m,
                        const std::vector<int> &n,
                        const std::vector<int> &k,
                        int repeat)
{
  std::printf(">>>>>>>>>>>>>>> %s grouped GEMM >>>>>>>>>>>>>>>\n", name);

  const int groups = (int)m.size();
  std::vector<std::vector<float>> hA(groups), hB(groups), hC(groups), hRef(groups);

  srand48(123);
  for (int g = 0; g < groups; g++) {
    hA[g].resize((size_t)m[g] * k[g]);
    hB[g].resize((size_t)k[g] * n[g]);
    hC[g].assign((size_t)m[g] * n[g], 0.0f);
    hRef[g].assign((size_t)m[g] * n[g], 0.0f);
    for (size_t i = 0; i < hA[g].size(); i++) hA[g][i] = (float)drand48();
    for (size_t i = 0; i < hB[g].size(); i++) hB[g][i] = (float)drand48();
  }

  groupedGemm_ref(m, n, k, 1.0f, 0.0f, hA, hB, hC);
  groupedGemm_ref(m, n, k, 1.0f, 0.0f, hA, hB, hRef);
  verify(hC, hRef, 1e-3);

  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    for (int g = 0; g < groups; g++)
      std::fill(hC[g].begin(), hC[g].end(), 0.0f);
    groupedGemm_ref(m, n, k, 1.0f, 0.0f, hA, hB, hC);
  }
  auto end = std::chrono::steady_clock::now();
  double avg_us = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()
                  * 1e-3 / repeat;
  performance(m, n, k, avg_us);
}

int main(int argc, char *argv[])
{
  const int repeat = (argc > 1) ? std::atoi(argv[1]) : 100;
  const int num_experts = (argc > 2) ? std::atoi(argv[2]) : 64;
  const int hidden      = (argc > 3) ? std::atoi(argv[3]) : 2048;
  const int inter       = (argc > 4) ? std::atoi(argv[4]) : 2048;
  const int avg_tokens  = (argc > 5) ? std::atoi(argv[5]) : 16;

  const long num_tokens = (long)num_experts * avg_tokens;
  srand48(123);
  std::vector<double> cdf(num_experts);
  double wsum = 0.0;
  for (int e = 0; e < num_experts; e++) {
    wsum += 0.2 + drand48();
    cdf[e] = wsum;
  }

  std::vector<int> m(num_experts, 0), n(num_experts, inter), k(num_experts, hidden);
  for (long t = 0; t < num_tokens; t++) {
    double r = drand48() * wsum;
    int e = 0;
    while (e < num_experts - 1 && r > cdf[e]) e++;
    m[e]++;
  }
  for (int e = 0; e < num_experts; e++)
    if (m[e] == 0) m[e] = 1;

  std::printf("MoE FFN grouped GEMM: %d experts, hidden(K)=%d, intermediate(N)=%d, repeat=%d\n",
              num_experts, hidden, inter, repeat);
#ifdef DEBUG
  int total_tokens = 0;
  for (int e = 0; e < num_experts; e++) {
    std::printf("  expert %d: tokens(M)=%d\n", e, m[e]);
    total_tokens += m[e];
  }
  std::printf("  total routed tokens = %d\n", total_tokens);
#endif

  groupedGemm("Serial reference", m, n, k, repeat);

  return 0;
}
