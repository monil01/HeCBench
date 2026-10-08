#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "neuron_update_host.h"

static int allocate_float(float **ptr, int n)
{
  *ptr = (float*)std::malloc((size_t)n * sizeof(float));
  return *ptr ? 0 : 1;
}

int main(int argc, char *argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <neurons> <repeat>\n", argv[0]);
    return 1;
  }

  int n = std::atoi(argv[1]);
  int iteration = std::atoi(argv[2]);
  if (n <= 0 || iteration <= 0) return 1;
  std::srand(2);

  float *ge = 0, *gi = 0, *h = 0, *m = 0, *nn = 0, *v = 0;
  float *lastspike = 0, *dt = 0, *t = 0;
  float *ref_ge = 0, *ref_gi = 0, *ref_h = 0, *ref_m = 0, *ref_n = 0, *ref_v = 0;
  char *not_refract = (char*)std::malloc((size_t)n);
  char *ref_not_refract = (char*)std::malloc((size_t)n);
  if (allocate_float(&ge, n) || allocate_float(&gi, n) || allocate_float(&h, n) ||
      allocate_float(&m, n) || allocate_float(&nn, n) || allocate_float(&v, n) ||
      allocate_float(&lastspike, n) || allocate_float(&dt, 1) || allocate_float(&t, 1) ||
      allocate_float(&ref_ge, n) || allocate_float(&ref_gi, n) || allocate_float(&ref_h, n) ||
      allocate_float(&ref_m, n) || allocate_float(&ref_n, n) || allocate_float(&ref_v, n) ||
      !not_refract || !ref_not_refract) {
    return 2;
  }

  std::printf("initializing ... ");
  for (int i = 0; i < n; ++i) {
    ge[i] = ref_ge[i] = 0.15f + ((std::rand() % 2 == 0) ? 0.1f : -0.1f);
    gi[i] = ref_gi[i] = 0.25f + ((std::rand() % 2 == 0) ? 0.2f : -0.2f);
    h[i] = ref_h[i] = 0.35f + ((std::rand() % 2 == 0) ? 0.3f : -0.3f);
    m[i] = ref_m[i] = 0.45f + ((std::rand() % 2 == 0) ? 0.4f : -0.4f);
    nn[i] = ref_n[i] = 0.55f + ((std::rand() % 2 == 0) ? 0.5f : -0.5f);
    v[i] = ref_v[i] = 0.65f + ((std::rand() % 2 == 0) ? 0.6f : -0.6f);
    lastspike[i] = 1.0f / (std::rand() % 1000 + 1);
    not_refract[i] = ref_not_refract[i] = 0;
  }
  dt[0] = 0.0001f;
  t[0] = 0.01f;
  std::printf("done.\n");

  neurongroup_stateupdater_host(ref_ge, ref_gi, ref_h, ref_m, ref_n, ref_v,
                                lastspike, dt, t, ref_not_refract, n, iteration);
  neurongroup_stateupdater_host(ge, gi, h, m, nn, v,
                                lastspike, dt, t, not_refract, n, iteration);

  double rmse = 0.0;
  for (int i = 0; i < n; ++i) {
    rmse += (ge[i] - ref_ge[i]) * (ge[i] - ref_ge[i]);
    rmse += (gi[i] - ref_gi[i]) * (gi[i] - ref_gi[i]);
    rmse += (h[i] - ref_h[i]) * (h[i] - ref_h[i]);
    rmse += (m[i] - ref_m[i]) * (m[i] - ref_m[i]);
    rmse += (nn[i] - ref_n[i]) * (nn[i] - ref_n[i]);
    rmse += (v[i] - ref_v[i]) * (v[i] - ref_v[i]);
    rmse += (not_refract[i] - ref_not_refract[i]) * (not_refract[i] - ref_not_refract[i]);
  }
  rmse = std::sqrt(rmse / n);
  std::printf("RSME = %lf\n", rmse);
  std::printf("%s\n", rmse == 0.0 ? "PASS" : "FAIL");

  std::free(ge); std::free(ref_ge); std::free(gi); std::free(ref_gi);
  std::free(h); std::free(ref_h); std::free(m); std::free(ref_m);
  std::free(nn); std::free(ref_n); std::free(v); std::free(ref_v);
  std::free(lastspike); std::free(dt); std::free(t);
  std::free(not_refract); std::free(ref_not_refract);
  return rmse == 0.0 ? 0 : 3;
}
