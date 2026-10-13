#include <chrono>
#include <cmath>
#include <vector>
#include "driver.c"

// cuBLAS SGEMV replaced by scalar host loops. Keep the original float
// input, float products/accumulation, double norms and exponential.
void cal_km(struct svm_problem *pecm)
{
  const int len_tv = prob.x[0].dim;
  const int ntv = prob.l;
  const size_t count = static_cast<size_t>(len_tv) * ntv;
  std::vector<float> tva(count), tr_ar(count), vtm(len_tv), dp(ntv);
  std::vector<double> tv_sq(ntv, 0.0), v_f_g(ntv);
  const float gamma = param.gamma;
  const double g_val = gamma;

  for (int r = 0; r < ntv; ++r)
    for (int c = 0; c < len_tv; ++c)
      tva[static_cast<size_t>(r)*len_tv+c] =
          c < prob.x[r].dim ? static_cast<float>(prob.x[r].values[c]) : 0.0f;
  for (int r = 0; r < ntv; ++r)
    for (int c = 0; c < len_tv; ++c)
      tr_ar[static_cast<size_t>(c)*ntv+r] = tva[static_cast<size_t>(r)*len_tv+c];
  for (int r = 0; r < ntv; ++r)
    for (int c = 0; c < len_tv; ++c)
      tv_sq[r] += pow(tva[static_cast<size_t>(r)*len_tv+c], 2.0f);

  const auto start_execution = std::chrono::steady_clock::now();
  double time = 0.0;
  for (int trvei = 0; trvei < ntv; ++trvei)
  {
    const auto start = std::chrono::steady_clock::now();
    for (int c = 0; c < len_tv; ++c)
      vtm[c] = tva[static_cast<size_t>(trvei)*len_tv+c];
    for (int r = 0; r < ntv; ++r) dp[r] = 0.0f;
    // The transposed column-major matrix has leading dimension ntv.
    for (int c = 0; c < len_tv; ++c)
      for (int r = 0; r < ntv; ++r)
        dp[r] += tr_ar[static_cast<size_t>(c)*ntv+r] * vtm[c];
    const auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration<double, std::nano>(end-start).count();
    for (int r = 0; r < ntv; ++r)
      v_f_g[r] = exp(-g_val * (tv_sq[trvei]+tv_sq[r]-2.0*static_cast<double>(dp[r])));
    pecm->x[trvei].values[0] = trvei+1;
    for (int r = 0; r < ntv; ++r)
      pecm->x[trvei].values[r+1] = v_f_g[r];
  }
  printf("Average kernel matrix execution time: %lf (us)\n", time*1e-3/ntv);
  const auto end_execution = std::chrono::steady_clock::now();
  printf("Total kernel matrix execution time: %lf (us)\n",
         std::chrono::duration<double, std::micro>(end_execution-start_execution).count());

  // Optional independent accuracy audit: direct squared distance, evaluated
  // in long double rather than the norm/dot decomposition above. Outside timing.
  if (getenv("KMC_VERIFY"))
  {
    const int checks = ntv <= 64 ? ntv*ntv : 256;
    double max_error = 0.0;
    for (int k = 0; k < checks; ++k)
    {
      const int a = ntv <= 64 ? k/ntv : (k*23)%ntv;
      const int b = ntv <= 64 ? k%ntv : (k%4 == 0 ? a : (k*7919+17)%ntv);
      long double distance = 0;
      for (int c = 0; c < len_tv; ++c)
      {
        const long double d = static_cast<long double>(tva[static_cast<size_t>(a)*len_tv+c])
                            - static_cast<long double>(tva[static_cast<size_t>(b)*len_tv+c]);
        distance += d*d;
      }
      const double expected = static_cast<double>(expl(-static_cast<long double>(g_val)*distance));
      const double actual = pecm->x[a].values[b+1];
      const double error = fabs(actual-expected);
      if (!std::isfinite(actual) || error > 1e-3*fmax(1.0,fabs(expected))
          || pecm->x[a].values[0] != a+1)
      {
        fprintf(stderr,"Independent kernel accuracy FAIL (%d,%d): %.17g vs %.17g\n",a,b,actual,expected);
        exit(1);
      }
      if (error > max_error) max_error = error;
    }
    fprintf(stderr,"Independent kernel accuracy PASS: %d pairs, max absolute error %.9g\n",checks,max_error);
  }
}
