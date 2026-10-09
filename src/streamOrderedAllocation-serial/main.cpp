#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int repeat = 100;

void vectorAddCPU(const float *a, const float *b, float *c, int n) {
  for (int idx = 0; idx < n; ++idx) {
    c[idx] = a[idx] + b[idx];
  }
}

int check_result(const char *name, int nelem, const float *a, const float *b,
                 const float *c, bool timing) {
  if (timing) return EXIT_SUCCESS;

  printf("> Checking the results from vectorAddGPU() ...\n");
  float errorNorm = 0.0f;
  float refNorm = 0.0f;
  for (int n = 0; n < nelem; n++) {
    const float ref = a[n] + b[n];
    const float diff = c[n] - ref;
    errorNorm += diff * diff;
    refNorm += ref * ref;
  }

  errorNorm = static_cast<float>(sqrt(static_cast<double>(errorNorm)));
  refNorm = static_cast<float>(sqrt(static_cast<double>(refNorm)));
  const bool pass = refNorm == 0.0f || errorNorm / refNorm < 1.e-6f;
  if (pass) printf("%s PASSED\n", name);
  return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}

int run_allocation_mode(const char *name, int nelem, const float *a,
                        const float *b, float *c, bool timing) {
  const size_t bytes = static_cast<size_t>(nelem) * sizeof(float);
  printf("Starting %s()\n", name);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    std::vector<float> d_a(nelem);
    std::vector<float> d_b(nelem);
    std::vector<float> d_c(nelem);
    std::memcpy(d_a.data(), a, bytes);
    std::memcpy(d_b.data(), b, bytes);
    vectorAddCPU(d_a.data(), d_b.data(), d_c.data(), nelem);
    std::memcpy(c, d_c.data(), bytes);
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();

  if (timing) {
    printf("Total elapsed time: %f (us) over %d iterations\n",
           (time * 1e-3f), repeat);
  }
  return check_result(name, nelem, a, b, c, timing);
}

}  // namespace

int main(int argc, char **argv) {
  int nelem = argc > 1 ? atoi(argv[1]) : 1048576;
  if (nelem <= 0) nelem = 1048576;

  std::vector<float> a(nelem);
  std::vector<float> b(nelem);
  std::vector<float> c(nelem);

  srand(123);
  for (int n = 0; n < nelem; n++) {
    a[n] = rand() / static_cast<float>(RAND_MAX);
    b[n] = rand() / static_cast<float>(RAND_MAX);
  }

  int ret0 = run_allocation_mode("basicAllocation", nelem, a.data(), b.data(),
                                 c.data(), false);
  int ret1 = run_allocation_mode("basicStreamOrderedAllocation", nelem,
                                 a.data(), b.data(), c.data(), false);
  int ret2 = run_allocation_mode("streamOrderedAllocationPostSync", nelem,
                                 a.data(), b.data(), c.data(), false);

  int r = (ret0 == EXIT_SUCCESS && ret1 == EXIT_SUCCESS &&
           ret2 == EXIT_SUCCESS)
              ? EXIT_SUCCESS
              : EXIT_FAILURE;

  run_allocation_mode("basicAllocation", nelem, a.data(), b.data(), c.data(),
                      true);
  run_allocation_mode("basicStreamOrderedAllocation", nelem, a.data(), b.data(),
                      c.data(), true);
  run_allocation_mode("streamOrderedAllocationPostSync", nelem, a.data(),
                      b.data(), c.data(), true);

  return r;
}
