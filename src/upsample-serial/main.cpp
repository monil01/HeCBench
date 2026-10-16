#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <cstdint>
#include <cerrno>
#include <climits>
#include <limits>
#include <cstring>
static FILE* capture;
static void emit(const void* p, size_t n) {
  if (capture && fwrite(p, 1, n, capture) != n) {
    fprintf(stderr, "FAIL capture write\n"); exit(2);
  }
}
static void record(unsigned kind, unsigned block, const float* p, uint64_t n) {
  uint64_t meta[3] = {kind, block, n};
  emit(meta, sizeof meta); emit(p, n * sizeof(float));
}
static int positive(const char* s) {
  char* end; errno = 0; long v = strtol(s, &end, 10);
  if (errno || !*s || *end || v < 1 || v > INT_MAX) {
    fprintf(stderr, "FAIL invalid positive argument\n"); exit(1);
  }
  return static_cast<int>(v);
}
#include "reference.h"
#include "common.h"

template<class Kernel, class... KernelArgs>
float benchmark_kernel(int repeat, Kernel kernel, KernelArgs&&... kernel_args) {
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    kernel(std::forward<KernelArgs>(kernel_args)...);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return (time * 1e-6f) / repeat;
}

template<class D, class T>
void validate_result(D* out_gpu, const T* cpu_reference,
                     const char* name, std::uint64_t num_elements,
                     T tolerance=1e-4, int n_print=5, int check_all=0)
{
  int nfaults = 0;
  for (uint64_t i = 0; i < num_elements; i++) {
    if (!std::isfinite(cpu_reference[i]) || !std::isfinite((T)out_gpu[i]) ||
        std::fabs(cpu_reference[i] - (T)out_gpu[i]) > tolerance) {
      printf("Mismatch of %s at %zu: CPU_ref: %f vs GPU: %f\n", name, i, cpu_reference[i], (T)out_gpu[i]);
      nfaults++;
      if (nfaults >= max_int(10, n_print)) {
        exit(1);
      }
    }
  }
  if (nfaults) exit(1);
}

#include "kernels.h"

int main(int argc, char **argv) {
  if (argc != 6) {
    printf("Usage: %s <batch size> <number of channels> <height> <width> <repeat>\n", argv[0]);
    return 1;
  }
  int B = positive(argv[1]);
  int C = positive(argv[2]);
  int H = positive(argv[3]);
  int W = positive(argv[4]);
  int repeat = positive(argv[5]);

  uint64_t S = 1;
  for (int dim : {B,C,H,W}) {
    if (S > std::numeric_limits<size_t>::max() / 16 / static_cast<unsigned>(dim)) {
      fprintf(stderr, "FAIL shape overflow\n"); return 1;
    }
    S *= dim;
  }
  srand(0);
  float* x = make_random_float(S);
  float* dout = make_random_float(S * 4);
  float* out = (float*)malloc(S * 4 * sizeof(float));
  float* d_out = (float*)malloc(S * 4 * sizeof(float)); // forward device result
  float* dx = (float*)malloc(S * sizeof(float));
  float* d_dx = (float*)malloc(S * sizeof(float)); // backward device result

  if (!x || !dout || !out || !d_out || !dx || !d_dx) {
    fprintf(stderr, "FAIL allocation\n"); return 1;
  }
  const char* path = getenv("UPSAMPLE_CAPTURE");
  if (path) {
    capture = fopen(path, "wbx");
    if (!capture) { fprintf(stderr, "FAIL capture open\n"); return 2; }
    const uint64_t header[7] = {0x315055454348ULL, (uint64_t)B,
      (uint64_t)C, (uint64_t)H, (uint64_t)W, (uint64_t)repeat, S};
    emit(header, sizeof header); emit(x, S*sizeof(float));
    emit(dout, S*4*sizeof(float));
  }
  upsample_forward_reference(x, out, B, C, H, W);

  {
    int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    printf("Checking forward pass\n");
    for (int block_size : block_sizes) {
      printf("Checking block size %d\n", block_size);
      upsample_forward1(d_out, x, B, C, H, W, block_size);
      validate_result(d_out, out, "out", S * 4);
      record(1, block_size, d_out, S*4);
    }
    printf("Forward1 pass: all results match\n\n");

    printf("Forward1 pass benchmarks:\n");
    for (int block_size : block_sizes) {

      auto elapsed_time = benchmark_kernel(repeat, upsample_forward1, d_out, x, B, C, H, W, block_size);
      record(5, block_size, d_out, S*4);

      float gflops = (float)S / elapsed_time * 1e3f / 1e9f;
      printf("block_size %4d | time %.4f ms | gflops %.2f\n", block_size, elapsed_time, gflops);
    }

    printf("\n─────────────────────────────────────────────────────\n");
    int block2D_sizes[] = {8, 16, 32};
    for (int block_size : block2D_sizes) {
      printf("Checking block size %d\n", block_size);
      upsample_forward2(d_out, x, B, C, H, W, block_size, block_size);
      validate_result(d_out, out, "out", S * 4);
      record(2, block_size, d_out, S*4);
    }
    printf("Forward2 pass: all results match\n\n");
    printf("Forward2 pass benchmarks:\n");
    for (int block_size : block2D_sizes) {

      auto elapsed_time = benchmark_kernel(repeat, upsample_forward2, d_out, x, B, C, H, W, block_size, block_size);
      record(6, block_size, d_out, S*4);

      float gflops = (float)S / elapsed_time * 1e3f / 1e9f;
      printf("block2D_size %4d | time %.4f ms | gflops %.2f\n", block_size, elapsed_time, gflops);
    }

    printf("\n─────────────────────────────────────────────────────\n");
    printf("Checking backward pass\n");
    upsample_backward_reference(dout, dx, B, C, H, W);
    for (int block_size : block_sizes) {
      printf("Checking block size %d\n", block_size);
      upsample_backward1(d_dx, dout, B, C, H, W, block_size);
      validate_result(d_dx, dx, "dx", S);
      record(3, block_size, d_dx, S);
    }
    printf("Backward pass: all results match\n\n");
    printf("All results match. Starting benchmarks.\n\n");

    printf("\nBackward pass benchmarks:\n");
    for (int block_size : block_sizes) {

      auto elapsed_time = benchmark_kernel(repeat, upsample_backward1, d_dx, dout, B, C, H, W, block_size);
      record(7, block_size, d_dx, S);

      float gflops = (float)S / elapsed_time * 1e3f / 1e9f;
      printf("block_size %4d | time %.4f ms | gflops %.2f\n", block_size, elapsed_time, gflops);
    }

    printf("\n─────────────────────────────────────────────────────\n");
    printf("Checking backward2 pass\n");
    for (int block_size : block2D_sizes) {
      printf("Checking block size %d\n", block_size);
      upsample_backward2(d_dx, dout, B, C, H, W, block_size, block_size);
      validate_result(d_dx, dx, "dx", S);
      record(4, block_size, d_dx, S);
    }
    printf("Backward2 pass: all results match\n\n");
    printf("All results match. Starting benchmarks.\n\n");

    printf("\nBackward2 pass benchmarks:\n");
    for (int block_size : block2D_sizes) {

      auto elapsed_time = benchmark_kernel(repeat, upsample_backward2, d_dx, dout, B, C, H, W, block_size, block_size);
      record(8, block_size, d_dx, S);

      float gflops = (float)S / elapsed_time * 1e3f / 1e9f;
      printf("block2D_size %4d | time %.4f ms | gflops %.2f\n", block_size, elapsed_time, gflops);
    }
  }

  if (capture) {
    bool bad = ferror(capture); int rc = fclose(capture); capture = nullptr;
    if (bad || rc) { fprintf(stderr, "FAIL capture close\n"); return 2; }
  }
  free(x);
  free(out);
  free(d_out);
  free(dout);
  free(dx);
  free(d_dx);

  return 0;
}
