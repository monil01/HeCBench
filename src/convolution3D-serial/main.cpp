#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cerrno>
#include <climits>
#include "evidence.h"

#define II(n, c, h, w) ((n) * C * Hin * Win + (c) * Hin * Win + (h) * Win + (w))
#define WI(n, c, h, w) ((n) * C * K * K + (c) * K * K + (h) * K + (w))
#define OI(n, c, h, w) ((n) * M * Hout * Wout + (c) * Hout * Wout + (h) * Wout + (w))
#include "reference.h"

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline,noipa))
#endif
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
                       int repeat, Evidence &evidence, int phase) {
  const int Hout = Hin - K + 1;
  const int Wout = Win - K + 1;
  const size_t x_size = (size_t)N * C * Hin * Win;
  const size_t w_size = (size_t)M * C * K * K;
  const size_t y_size = (size_t)N * M * Hout * Wout;

  std::vector<float> x_data(x_size);
  std::vector<float> w_data(w_size);
  std::vector<float> y_data(y_size, -1.0f);
  std::vector<float> expected(y_size, -1.0f);
  std::vector<uint32_t> draws;
  if(evidence.file)draws.reserve(w_size+x_size);

  std::srand(123);
  for (size_t i = 0; i < w_size; i++) {
    int value=std::rand();
    w_data[i] = (float)(value % 31);
    if(evidence.file)draws.push_back(uint32_t(value));
  }
  for (size_t i = 0; i < x_size; i++) {
    int value=std::rand();
    x_data[i] = (float)(value % 13);
    if(evidence.file)draws.push_back(uint32_t(value));
  }

  std::printf("input dimensions: C=%d Win=%d Hin=%d\n", C, Win, Hin);
  std::printf("output dimensions: M=%d Wout=%d Hout=%d\n", M, Wout, Hout);

  evidence.begin(phase,repeat,N,C,M,Win,Hin,K,w_data,x_data,y_size,draws);
  long long time_ns=0;
  for (int i = 0; i < repeat; i++) {
    const auto start = std::chrono::steady_clock::now();
    conv3d(x_data.data(), w_data.data(), y_data.data(), N, M, C, K, Hin,
           Win, Hout, Wout);
    const auto end = std::chrono::steady_clock::now();
    time_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    evidence.observe(y_data.data(),y_size,i,phase,repeat);
  }
  std::printf("Average kernel execution time of conv3d_s3 kernel: %f (us)\n",
              (time_ns * 1e-3f) / repeat);

  reference<float>(x_data.data(),w_data.data(),expected.data(),N,M,C,K,Hin,Win,Hout,Wout);
  bool ok=verify(y_data.data(), expected.data(), y_size);
  evidence.end(expected,ok);
  std::fflush(stdout);
  return ok;
}

static bool source_int_product(const int *factors,int count) {
  unsigned long long product=1;
  for(int i=0;i<count;++i) {
    if(factors[i]<=0 || product>unsigned(INT_MAX)/unsigned(factors[i]))return false;
    product*=unsigned(factors[i]);
  }
  return true;
}

int main(int argc, char **argv) {
  if (argc != 8) {
    std::printf("Usage: %s <batch size:N> <input channels:C> <output feature maps:M>", argv[0]);
    std::printf(" <input width:Win> <input height:Hin> <kernel size:K> <repeat>\n");
    return 1;
  }

  int dimensions[7];
  for(int i=0;i<7;++i) {
    char *end=nullptr;errno=0;long v=std::strtol(argv[i+1],&end,10);
    if(errno || !*argv[i+1] || *end || v<=0 || v>INT_MAX) {
      std::fprintf(stderr,"positive signed-int arguments required\n");return 1;
    }
    dimensions[i]=int(v);
  }
  const int N=dimensions[0],C=dimensions[1],M=dimensions[2],W=dimensions[3],
            H=dimensions[4],K=dimensions[5],repeat=dimensions[6];
  const int input_factors[]={N,C,H,W},weight_factors[]={M,C,K,K};
  if(K>W || K>H) {std::fprintf(stderr,"kernel exceeds input\n");return 1;}
  const int output_factors[]={N,M,H-K+1,W-K+1};
  if(!source_int_product(input_factors,4)||!source_int_product(weight_factors,4)||
     !source_int_product(output_factors,4)) {
    std::fprintf(stderr,"source signed-int index domain exceeded\n");return 1;
  }
  Evidence evidence(repeat);

  std::printf("3D convolution (FP32)\n");
  std::printf("\n========== Warmup start ==========\n");
  if (!run_conv3d(N, C, M, W, H, K, 1000,evidence,0)) {
    evidence.close();
    return 1;
  }
  std::printf("\n========== Warmup done ==========\n");
  bool ok=run_conv3d(N,C,M,W,H,K,repeat,evidence,1);
  evidence.close();return ok ? 0 : 1;
}
