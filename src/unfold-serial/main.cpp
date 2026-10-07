#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void unfold_backward_internal(int *grad_out, const int *grad_in,
                                     int64_t idx_dim, int64_t size,
                                     int64_t step,
                                     int64_t grad_in_dim_stride,
                                     int64_t grad_in_last_dim_stride,
                                     int64_t grad_in_dim_size) {
  for (int64_t i = 0; i < grad_in_dim_size; i++) {
    int *grad_out_data = grad_out + i;
    const int *grad_in_data = grad_in + i;

    int64_t left_fold_idx = (idx_dim > size) ? (idx_dim - size) / step : 0;
    if (!(left_fold_idx * step <= idx_dim &&
          idx_dim < left_fold_idx * step + size)) {
      left_fold_idx++;
    }

    int64_t right_fold_idx = idx_dim / step;
    if (right_fold_idx >= grad_in_dim_size) {
      right_fold_idx = grad_in_dim_size - 1;
    }

    for (int64_t fold_idx = left_fold_idx; fold_idx <= right_fold_idx;
         fold_idx++) {
      const int64_t idx_last_dim = idx_dim - fold_idx * step;
      *grad_out_data +=
          grad_in_data[fold_idx * grad_in_dim_stride +
                       idx_last_dim * grad_in_last_dim_stride];
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const int nelem = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);

  const int64_t size = 2;
  const int64_t step = 1;
  const int64_t grad_in_dim_stride = 1;
  const int64_t grad_in_last_dim_stride = 1;
  const int64_t grad_in_dim_size = nelem;
  const int64_t idx_dim = 0;

  int *grad_in = (int *)std::malloc((size_t)grad_in_dim_size * sizeof(int));
  int *grad_out = (int *)std::malloc((size_t)grad_in_dim_size * sizeof(int));
  if (grad_in == NULL || grad_out == NULL) {
    std::free(grad_in);
    std::free(grad_out);
    return 1;
  }

  std::memset(grad_out, 0, (size_t)grad_in_dim_size * sizeof(int));
  std::srand(123);
  for (int64_t i = 0; i < grad_in_dim_size; i++) {
    grad_in[i] = std::rand() % 256;
  }

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    unfold_backward_internal(grad_out, grad_in, idx_dim, size, step,
                             grad_in_dim_stride, grad_in_last_dim_stride,
                             grad_in_dim_size);
  }
  const auto end = std::chrono::steady_clock::now();
  const double time_ns =
      (double)std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of unfold backward kernel: %f (us)\n",
              (time_ns * 1e-3) / repeat);

  bool ok = true;
  for (int64_t i = 0; i < grad_in_dim_size; i++) {
    if (repeat * grad_in[i] != grad_out[i]) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  std::free(grad_in);
  std::free(grad_out);
  return ok ? 0 : 1;
}
