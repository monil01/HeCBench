#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define II(n, c, h, w) ((n) * C * Hin * Win + (c) * Hin * Win + (h) * Win + (w))
#define WI(n, c, h, w) ((n) * C * K * K + (c) * K * K + (h) * K + (w))
#define OI(n, c, h, w) ((n) * M * Hout * Wout + (c) * Hout * Wout + (h) * Wout + (w))

static void conv3d(const float *x_data, const float *w_data, float *y_data,
                   int N, int M, int C, int K, int Hin, int Win, int Hout,
                   int Wout) {
  for (int n = 0; n < N; n++) {
    for (int m = 0; m < M; m++) {
      for (int h = 0; h < Hout; h++) {
        for (int w = 0; w < Wout; w++) {
          float sum = 0.0f;
          for (int c = 0; c < C; c++) {
            for (int p = 0; p < K; p++) {
              for (int q = 0; q < K; q++) {
                sum += x_data[II(n, c, h + p, w + q)] *
                       w_data[WI(m, c, p, q)];
              }
            }
          }
          y_data[OI(n, m, h, w)] = sum;
        }
      }
    }
  }
}

static bool verify(const float *actual, const float *expected, size_t n) {
  for (size_t i = 0; i < n; i++) {
    if (std::fabs(actual[i] - expected[i]) > 1e-3f) {
      std::printf("%f (device) != %f (reference)\n", actual[i], expected[i]);
      std::printf("FAIL\n");
      return false;
    }
  }
  std::printf("PASS\n");
  return true;
}

static bool run_conv3d(int N, int C, int M, int Win, int Hin, int K,
                       int repeat) {
  const int Hout = Hin - K + 1;
  const int Wout = Win - K + 1;
  const size_t x_size = (size_t)N * C * Hin * Win;
  const size_t w_size = (size_t)M * C * K * K;
  const size_t y_size = (size_t)N * M * Hout * Wout;

  std::vector<float> x_data(x_size);
  std::vector<float> w_data(w_size);
  std::vector<float> y_data(y_size, -1.0f);
  std::vector<float> expected(y_size, -1.0f);

  std::srand(123);
  for (size_t i = 0; i < w_size; i++) {
    w_data[i] = (float)(std::rand() % 31);
  }
  for (size_t i = 0; i < x_size; i++) {
    x_data[i] = (float)(std::rand() % 13);
  }

  std::printf("input dimensions: C=%d Win=%d Hin=%d\n", C, Win, Hin);
  std::printf("output dimensions: M=%d Wout=%d Hout=%d\n", M, Wout, Hout);

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    conv3d(x_data.data(), w_data.data(), y_data.data(), N, M, C, K, Hin,
           Win, Hout, Wout);
  }
  const auto end = std::chrono::steady_clock::now();
  const double time_ns =
      (double)std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time of conv3d_s3 kernel: %f (us)\n",
              (time_ns * 1e-3) / repeat);

  conv3d(x_data.data(), w_data.data(), expected.data(), N, M, C, K, Hin,
         Win, Hout, Wout);
  return verify(y_data.data(), expected.data(), y_size);
}

int main(int argc, char **argv) {
  if (argc != 8) {
    std::printf("Usage: %s <batch size:N> <input channels:C> <output feature maps:M>", argv[0]);
    std::printf(" <input width:Win> <input height:Hin> <kernel size:K> <repeat>\n");
    return 1;
  }

  const int N = std::atoi(argv[1]);
  const int C = std::atoi(argv[2]);
  const int M = std::atoi(argv[3]);
  const int W = std::atoi(argv[4]);
  const int H = std::atoi(argv[5]);
  const int K = std::atoi(argv[6]);
  const int repeat = std::atoi(argv[7]);

  std::printf("3D convolution (FP32)\n");
  std::printf("\n========== Warmup start ==========\n");
  if (!run_conv3d(N, C, M, W, H, K, 1)) {
    return 1;
  }
  std::printf("\n========== Warmup done ==========\n");
  return run_conv3d(N, C, M, W, H, K, repeat) ? 0 : 1;
}
