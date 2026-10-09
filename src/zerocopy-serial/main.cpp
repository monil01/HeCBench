#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void vectorAddCPU(const float* a, const float* b, float* c, int n) {
  for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

static void eval(bool warmup, bool generic_memory, int repeat) {
  if (generic_memory) {
    std::printf("> Using Generic System Paged Memory (malloc)\n");
  } else {
    std::printf("> Using Host Allocated (cudaHostAlloc)\n");
  }

  if (warmup) std::printf("Warmup...\n");

  for (int nelem = 1024 * 1024; nelem <= 1024 * 1024 * 4; nelem *= 2) {
    if (!warmup) std::printf("\nvector length = %d\n", nelem);

    const auto alloc_start = std::chrono::steady_clock::now();
    std::vector<float> a(nelem), b(nelem), c(nelem);
    const auto alloc_end = std::chrono::steady_clock::now();
    auto alloc_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(alloc_end - alloc_start)
            .count();
    if (!warmup) {
      std::printf("Memory allocation (%s): %lf ms\n",
                  generic_memory ? "cudaHostRegister" : "cudaHostAlloc",
                  alloc_time * 1e-6);
    }

    for (int n = 0; n < nelem; ++n) {
      a[n] = std::rand() / static_cast<float>(RAND_MAX);
      b[n] = std::rand() / static_cast<float>(RAND_MAX);
    }

    const auto ptr_start = std::chrono::steady_clock::now();
    const float* d_a = a.data();
    const float* d_b = b.data();
    float* d_c = c.data();
    const auto ptr_end = std::chrono::steady_clock::now();
    auto ptr_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(ptr_end - ptr_start).count();
    if (!warmup) {
      std::printf("cudaHostGetDevicePointer: %lf ms\n", ptr_time * 1e-6);
    }

    const auto start = std::chrono::steady_clock::now();
    for (int n = 0; n < repeat; ++n) vectorAddCPU(d_a, d_b, d_c, nelem);
    const auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    if (!warmup) {
      std::printf("Average kernel execution time: %lf ms\n",
                  time * 1e-6 / repeat);
    }

    if (warmup) {
      float errorNorm = 0.0f;
      float refNorm = 0.0f;
      for (int n = 0; n < nelem; ++n) {
        const float ref = a[n] + b[n];
        const float diff = c[n] - ref;
        errorNorm += diff * diff;
        refNorm += ref * ref;
      }
      errorNorm = std::sqrt(errorNorm);
      refNorm = std::sqrt(refNorm);
      std::printf("%s\n", (errorNorm / refNorm < 1.e-6f) ? "SUCCESS" : "FAILURE");
    }

    const auto free_start = std::chrono::steady_clock::now();
    c.clear();
    b.clear();
    a.clear();
    const auto free_end = std::chrono::steady_clock::now();
    auto free_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(free_end - free_start).count();
    if (!warmup) {
      std::printf("Memory deallocation (%s): %lf ms\n",
                  generic_memory ? "cudaHostUnregister" : "cudaFreeHost",
                  free_time * 1e-6);
    }
  }

  if (warmup) std::printf("Done.\n");
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = std::atoi(argv[1]);
  if (repeat <= 0) return 1;

  eval(true, false, repeat);
  eval(false, false, repeat);
  eval(true, true, repeat);
  eval(false, true, repeat);
  return 0;
}
