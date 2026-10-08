#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static float* make_random_float(size_t n) {
  float* arr = (float*)std::malloc(n * sizeof(float));
  if (!arr) std::exit(1);
  for (size_t i = 0; i < n; i++) {
    arr[i] = ((float)std::rand() / RAND_MAX) * 2.0f - 1.0f;
  }
  return arr;
}

static int ceil_div(int dividend, int divisor) {
  return (dividend + divisor - 1) / divisor;
}

static void validate_result(const float* got, const float* ref, const char* name,
                            size_t n, float tolerance) {
  int faults = 0;
  for (size_t i = 0; i < n; i++) {
    if (!std::isfinite(ref[i])) continue;
    float t_eff = tolerance + std::fabs(ref[i]) * FLT_EPSILON;
    if (std::fabs(ref[i] - got[i]) > t_eff) {
      std::fprintf(stderr, "Mismatch of %s at %zu: CPU_ref: %f vs serial: %f\n",
                   name, i, ref[i], got[i]);
      if (++faults >= 10) std::exit(1);
    }
  }
  if (faults) std::exit(1);
}

static void permuate_cpu(float* inp, float* q, float* k, float* v,
                         int bsz, int tdim, int cdim, int nh) {
  int i = 0;
  for (int b = 0; b < bsz; b++) {
    for (int n = 0; n < nh; n++) {
      for (int t = 0; t < tdim; t++) {
        for (int c = n * (cdim / nh); c < (n + 1) * (cdim / nh); c++) {
          q[i] = inp[b * tdim * 3 * cdim + t * 3 * cdim + c];
          k[i] = inp[b * tdim * 3 * cdim + t * 3 * cdim + cdim + c];
          v[i] = inp[b * tdim * 3 * cdim + t * 3 * cdim + 2 * cdim + c];
          i++;
        }
      }
    }
  }
}

static void permute(float* out, const float* inp, int bsz, int tdim, int cdim,
                    int nh, int block_size) {
  int d = cdim / nh;
  float* q = out;
  float* k = out + bsz * tdim * cdim;
  float* v = out + 2 * bsz * tdim * cdim;
  int total_threads = bsz * tdim * cdim;
  (void)ceil_div(total_threads, block_size);
  for (int idx = 0; idx < total_threads; idx++) {
    int b = idx / (cdim * tdim);
    int rest = idx % (cdim * tdim);
    int nh_ = rest / (tdim * d);
    rest %= (tdim * d);
    int n = rest / d;
    int d_ = rest % d;
    int inp_idx = b * tdim * 3 * cdim + n * 3 * cdim + nh_ * d + d_;
    q[idx] = inp[inp_idx];
    k[idx] = inp[inp_idx + cdim];
    v[idx] = inp[inp_idx + 2 * cdim];
  }
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::printf("Usage: %s <batch size> <repeat>\n", argv[0]);
    return 1;
  }
  const int bsz = std::atoi(argv[1]);
  const int repeat_times = std::atoi(argv[2]);
  const int tdim = 1024;
  const int cdim = 768;
  const int nh = 12;
  size_t s = (size_t)bsz * tdim * cdim;

  float* inp = make_random_float(s * 3);
  float* out = make_random_float(s * 3);
  float* q = make_random_float(s);
  float* k = make_random_float(s);
  float* v = make_random_float(s);
  permuate_cpu(inp, q, k, v, bsz, tdim, cdim, nh);

  int block_sizes[] = {32, 64, 128, 256, 512, 1024};
  for (int block_size : block_sizes) {
    std::printf("Checking block size %d.\n", block_size);
    permute(out, inp, bsz, tdim, cdim, nh, block_size);
    validate_result(out, q, "q", s, 1e-6f);
    validate_result(out + bsz * tdim * cdim, k, "k", s, 1e-6f);
    validate_result(out + 2 * bsz * tdim * cdim, v, "v", s, 1e-6f);
  }
  std::printf("All results match. Starting benchmarks.\n\n");

  for (int block_size : block_sizes) {
    float elapsed = 0.0f;
    for (int i = 0; i < repeat_times; i++) {
      auto start = std::chrono::high_resolution_clock::now();
      permute(out, inp, bsz, tdim, cdim, nh, block_size);
      auto stop = std::chrono::high_resolution_clock::now();
      std::chrono::duration<float, std::milli> duration = stop - start;
      elapsed += duration.count();
    }
    std::printf("block_size %4d | time %f ms\n", block_size, elapsed / repeat_times);
  }

  std::free(inp);
  std::free(q);
  std::free(k);
  std::free(v);
  std::free(out);
  std::printf("PASS\n");
  return 0;
}
