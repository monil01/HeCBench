// Modified 2026-10-15 from tensorT OMP/CUDA: serial logical lanes/barriers and
// optional outside-timing actual-field observer. LGPLv3; see LICENSE/COPYING.GPL3.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>

#define TILE_SIZE 5900
#define NTHREADS 256

static const int d1 = 41, d2 = 13, d3 = 11, d4 = 9, d5 = 76, d6 = 50;
static const int data_size = d1 * d2 * d3 * d4 * d5 * d6;
static int repeat = 1;

static const int shape_output[] = {d2, d3, d1};
static const int shape_input[] = {d4, d5, d6};
static const float shape_output_r[] = {1.0f / d2, 1.0f / d3, 1.0f / d1};
static const float shape_input_r[] = {1.0f / d4, 1.0f / d5, 1.0f / d6};
static const int stride_output_local[] = {d1, d1 * d2, 1};
static const int stride_output_global[] = {1, d2, d2 * d3 * d4 * d6};
static const int stride_input[] = {d2 * d3, d2 * d3 * d4 * d6 * d1, d2 * d3 * d4};

static bool verify(double *input, double *output) {
  int input_offset = 2 + d1 * (2 + d2 * (2 + d3 * (2 + d4 * (0 + 2 * d5))));
  int output_offset = 2 + d2 * (2 + d3 * (2 + d4 * (2 + d6 * (2 + 0 * d1))));
  for (size_t i = 0; i < d5; i++) {
    if (input[input_offset + i * d1 * d2 * d3 * d4] !=
        output[output_offset + i * d2 * d3 * d4 * d6 * d1]) {
      printf("FAIL\n");
      return false;
    }
  }
  printf("PASS\n");
  return true;
}

static void transpose_block(const double *input, double *output, int block_idx) {
  const int tile_size = d1 * d2 * d3;
  const int dim_output = 3;
  const int dim_input = 3;
  double tile[TILE_SIZE];
  int offsets[NTHREADS];

  for (int lane = 0; lane < NTHREADS; ++lane) {
    int it = block_idx, im = 0, offset1 = 0;
    for (int i = 0; i < dim_input; i++) {
      im = (int)(it * shape_input_r[i]);
      offset1 += stride_input[i] * (it - im * shape_input[i]);
      it = im;
    }
    offsets[lane] = offset1;

    for (int i = lane; i < tile_size; i += NTHREADS) {
      tile[i] = input[i + block_idx * tile_size];
    }
  }

  // Source publication barrier: every lane has loaded before any lane stores.
  for (int lane = 0; lane < NTHREADS; ++lane) {
    for (int i = lane; i < tile_size; i += NTHREADS) {
      int it = i, im;
      int offset2 = 0, local_offset = 0;
      for (int j = 0; j < dim_output; j++) {
        im = (int)(it * shape_output_r[j]);
        int tmp = it - im * shape_output[j];
        offset2 += stride_output_global[j] * tmp;
        local_offset += stride_output_local[j] * tmp;
        it = im;
      }
      output[offsets[lane] + offset2] = tile[local_offset];
    }
  }
  // Source end barrier: all stores finish before the next block reuses scratch.
}

// Preserve physical calls even though the initialized input is immutable.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, noipa))
#endif
static void tensor_transpose_serial(const double *input, double *output) {
  const int nblocks = d4 * d5 * d6;
  for (int team = 0; team < nblocks; ++team)
    for (int block_idx = team; block_idx < nblocks; block_idx += nblocks)
      transpose_block(input, output, block_idx);
}

static void capture_write(FILE *f, const void *p, size_t bytes) {
  if (f && fwrite(p, 1, bytes, f) != bytes) {
    perror("capture write");
    exit(2);
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  char *endarg = nullptr;
  errno = 0;
  long parsed = strtol(argv[1], &endarg, 10);
  if (errno || !*argv[1] || *endarg || parsed <= 0 || parsed > INT_MAX) {
    fprintf(stderr, "repeat must be a positive int\n");
    return 1;
  }
  repeat = (int)parsed;

  FILE *capture = nullptr;
  if (const char *path = getenv("TENSORT_CAPTURE")) {
    capture = fopen(path, "wbx");
    if (!capture) { perror("capture exclusive open"); return 2; }
  }
  const uint64_t header[] = {0x54454e534f525431ULL, (uint64_t)data_size,
                            (uint64_t)repeat, 5863, 34200, NTHREADS};
  capture_write(capture, header, sizeof(header));

  double *input = new double[data_size]();
  double *output = new double[data_size]();

  for (size_t i = 0; i < data_size; i++) {
    input[i] = (double)i;
  }
  const size_t bytes = sizeof(double) * (size_t)data_size;
  capture_write(capture, input, bytes);
  std::vector<double> first;
  if (capture) first.resize(data_size);

  long long time = 0;
  for (int i = 0; i < repeat; ++i) {
    auto start = std::chrono::steady_clock::now();
    tensor_transpose_serial(input, output);
    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    // Observers never feed a production calculation and are outside the timer.
    if (capture) {
      if (i == 0) {
        memcpy(first.data(), output, bytes);
        capture_write(capture, output, bytes);
      }
      bool exact = memcmp(first.data(), output, bytes) == 0;
      const uint64_t record[] = {(uint64_t)i, (uint64_t)data_size, exact ? 0ULL : 1ULL};
      capture_write(capture, record, sizeof(record));
      if (!exact) { fprintf(stderr, "actual output changed at copy %d\n", i); return 2; }
      printf("Observed physical copy %d: %d cells bit-exact\n", i + 1, data_size);
      fflush(stdout);
    }
  }
  printf("Average kernel execution time: %f (ms)\n", (time * 1e-6f) / repeat);

  bool ok = verify(input, output);
  const uint64_t native_ok = ok;
  capture_write(capture, &native_ok, sizeof(native_ok));
  if (capture && fclose(capture)) { perror("capture close"); return 2; }
  delete[] input;
  delete[] output;
  return ok ? 0 : 1;
}
