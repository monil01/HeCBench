#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

constexpr int kMaxDims = 2;

template <typename scalar_t>
void nonzero(int nrows, int ncols, int repeat)
{
  const int in_ndims = kMaxDims;
  const int64_t in_sizes[kMaxDims] = {nrows, ncols};
  const int64_t num_items = in_sizes[0] * in_sizes[1];

  std::mt19937 gen(19937);
  std::uniform_int_distribution<> dist(-1, 1);
  std::vector<scalar_t> input(num_items);

  bool ok = true;
  long long sum_time = 0;
  long long idx_time = 0;

  for (int n = 0; n < repeat; n++) {
    int64_t expected_nzeros = 0;

    do {
      expected_nzeros = 0;
      for (int64_t i = 0; i < num_items; i++) {
        input[i] = static_cast<scalar_t>(dist(gen));
        if (input[i] != static_cast<scalar_t>(0)) {
          expected_nzeros++;
        }
      }
    } while (expected_nzeros == 0);

    auto sum_start = std::chrono::steady_clock::now();
    int64_t observed_nzeros = 0;
    for (int64_t i = 0; i < num_items; i++) {
      if (input[i] != static_cast<scalar_t>(0)) {
        observed_nzeros++;
      }
    }
    auto sum_end = std::chrono::steady_clock::now();
    sum_time += std::chrono::duration_cast<std::chrono::nanoseconds>(sum_end - sum_start).count();

    if (observed_nzeros != expected_nzeros) {
      std::printf("Number of non-zero elements mismatch: %ld != %ld (expected)\n",
                  static_cast<long>(observed_nzeros), static_cast<long>(expected_nzeros));
      ok = false;
    } else {
      std::vector<int64_t> out(observed_nzeros * in_ndims);

      auto idx_start = std::chrono::steady_clock::now();
      int64_t out_index = 0;
      for (int64_t flat = 0; flat < num_items; flat++) {
        if (input[flat] == static_cast<scalar_t>(0)) {
          continue;
        }

        int64_t div = 1;
        for (int dim = kMaxDims; dim >= 0; dim--) {
          if (dim > in_ndims - 1) {
            continue;
          }
          const int64_t dim_size = in_sizes[dim];
          out[out_index + dim * observed_nzeros] = (flat / div) % dim_size;
          div *= dim_size;
        }
        out_index++;
      }
      auto idx_end = std::chrono::steady_clock::now();
      idx_time += std::chrono::duration_cast<std::chrono::nanoseconds>(idx_end - idx_start).count();

      int64_t count_verified = 0;
      for (int64_t i = 0; i < observed_nzeros; i++) {
        if (in_ndims == 1) {
          if (input[out[i]] != static_cast<scalar_t>(0)) {
            count_verified++;
          }
        }
        if (in_ndims == 2) {
          const int64_t row = out[i];
          const int64_t col = out[observed_nzeros + i];
          if (input[in_sizes[1] * row + col] != static_cast<scalar_t>(0)) {
            count_verified++;
          }
        }
      }

      ok = count_verified == observed_nzeros;
    }

    if (!ok) {
      break;
    }
  }

  std::printf("Average time for sum reduction: %lf (us)\n",
              static_cast<double>(sum_time) * 1e-3 / repeat);
  std::printf("Average time for write index operations: %lf (us)\n",
              static_cast<double>(idx_time) * 1e-3 / repeat);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
}

int main(int argc, char* argv[])
{
  if (argc != 4) {
    std::printf("Usage: %s <number of rows> <number of columns> <repeat>\n", argv[0]);
    return 1;
  }

  int nrows = std::atoi(argv[1]);
  int ncols = std::atoi(argv[2]);
  int repeat = std::atoi(argv[3]);

  if (nrows <= 0) {
    nrows = 1;
  }
  if (ncols <= 0) {
    ncols = 1;
  }
  if (repeat <= 0) {
    repeat = 1;
  }

  for (int w = 0; w < 2; w++) {
    std::printf("=========== Data type is I8 ==========\n");
    nonzero<int8_t>(nrows, ncols, repeat);

    std::printf("=========== Data type is I16 ==========\n");
    nonzero<int16_t>(nrows, ncols, repeat);

    std::printf("=========== Data type is I32 ==========\n");
    nonzero<int32_t>(nrows, ncols, repeat);

    std::printf("=========== Data type is FP32 ==========\n");
    nonzero<float>(nrows, ncols, repeat);

    std::printf("=========== Data type is FP64 ==========\n");
    nonzero<double>(nrows, ncols, repeat);
  }

  return 0;
}
