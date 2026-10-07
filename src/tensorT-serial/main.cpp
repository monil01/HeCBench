#include <chrono>
#include <cstdio>
#include <cstdlib>

#define TILE_SIZE 5900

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

static void tensor_transpose_serial(const double *input, double *output) {
  const int nblocks = d4 * d5 * d6;
  const int tile_size = d1 * d2 * d3;
  const int dim_output = 3;
  const int dim_input = 3;
  double tile[TILE_SIZE];

  for (int block_idx = 0; block_idx < nblocks; block_idx++) {
    int it = block_idx, im = 0, offset1 = 0;
    for (int i = 0; i < dim_input; i++) {
      im = (int)(it * shape_input_r[i]);
      offset1 += stride_input[i] * (it - im * shape_input[i]);
      it = im;
    }

    for (int i = 0; i < tile_size; i++) {
      tile[i] = input[i + block_idx * tile_size];
    }

    for (int i = 0; i < tile_size; i++) {
      it = i;
      int offset2 = 0, local_offset = 0;
      for (int j = 0; j < dim_output; j++) {
        im = (int)(it * shape_output_r[j]);
        int tmp = it - im * shape_output[j];
        offset2 += stride_output_global[j] * tmp;
        local_offset += stride_output_local[j] * tmp;
        it = im;
      }
      output[offset1 + offset2] = tile[local_offset];
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  repeat = atoi(argv[1]);

  double *input = new double[data_size]();
  double *output = new double[data_size]();

  for (size_t i = 0; i < data_size; i++) {
    input[i] = (double)i;
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    tensor_transpose_serial(input, output);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (ms)\n", (time * 1e-6f) / repeat);

  bool ok = verify(input, output);
  delete[] input;
  delete[] output;
  return ok ? 0 : 1;
}
