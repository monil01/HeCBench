#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

template <typename T, typename StrideType>
static void cross_kernel(int numel, T* out, const T* x1, const T* x2,
                         StrideType ostride, StrideType x1stride,
                         StrideType x2stride) {
  for (int i = 0; i < numel; i++) {
    T* out_row = out + 3 * i;
    const T* x1_row = x1 + 3 * i;
    const T* x2_row = x2 + 3 * i;
    out_row[0 * ostride] = x1_row[1 * x1stride] * x2_row[2 * x2stride] -
                           x1_row[2 * x1stride] * x2_row[1 * x2stride];
    out_row[1 * ostride] = x1_row[2 * x1stride] * x2_row[0 * x2stride] -
                           x1_row[0 * x1stride] * x2_row[2 * x2stride];
    out_row[2 * ostride] = x1_row[0 * x1stride] * x2_row[1 * x2stride] -
                           x1_row[1 * x1stride] * x2_row[0 * x2stride];
  }
}

template <typename T>
static void cross3_kernel(int numel, T* out, const T* x1, const T* x2) {
  for (int i = 0; i < numel; i++) {
    T* out_row = out + 3 * i;
    const T* x1_row = x1 + 3 * i;
    const T* x2_row = x2 + 3 * i;
    T x1_c0 = x1_row[0], x1_c1 = x1_row[1], x1_c2 = x1_row[2];
    T x2_c0 = x2_row[0], x2_c1 = x2_row[1], x2_c2 = x2_row[2];
    out_row[0] = x1_c1 * x2_c2 - x1_c2 * x2_c1;
    out_row[1] = x1_c2 * x2_c0 - x1_c0 * x2_c2;
    out_row[2] = x1_c0 * x2_c1 - x1_c1 * x2_c0;
  }
}

template <typename T>
static void eval(int nrows, int repeat) {
  const int num_elems = nrows * 3;
  T* a = (T*)std::malloc(num_elems * sizeof(T));
  T* b = (T*)std::malloc(num_elems * sizeof(T));
  T* o = (T*)std::malloc(num_elems * sizeof(T));
  T* o2 = (T*)std::malloc(num_elems * sizeof(T));
  T* o3 = (T*)std::malloc(num_elems * sizeof(T));
  if (!a || !b || !o || !o2 || !o3) std::exit(1);

  std::default_random_engine g(123);
  std::uniform_real_distribution<T> distr(-2, 2);
  for (int i = 0; i < num_elems; i++) {
    a[i] = distr(g);
    b[i] = distr(g);
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) cross_kernel(nrows, o, a, b, 1, 1, 1);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of cross1 kernel: %f (us)\n", (time * 1e-3f) / repeat);

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) cross_kernel(nrows, o2, a, b, 1, 1, 1);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of cross2 kernel: %f (us)\n", (time * 1e-3f) / repeat);

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) cross3_kernel(nrows, o3, a, b);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of cross3 kernel: %f (us)\n", (time * 1e-3f) / repeat);

  bool ok = true;
  for (int i = 0; i < num_elems; i++) {
    if (std::fabs(o[i] - o2[i]) > 1e-3 || std::fabs(o[i] - o3[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(a); std::free(b); std::free(o); std::free(o2); std::free(o3);
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::printf("Usage: %s <number of rows in a 2D tensor> <repeat>\n", argv[0]);
    return 1;
  }
  int nrows = std::atoi(argv[1]);
  int repeat = std::atoi(argv[2]);
  std::printf("=========== Data type is FP32 ==========\n");
  eval<float>(nrows, repeat);
  std::printf("=========== Data type is FP64 ==========\n");
  eval<double>(nrows, repeat);
  return 0;
}
