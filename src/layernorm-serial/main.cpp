/*
Kernels for layernorm forward pass.
*/

#include "common.h"
#include "reference.h"
#include "kernel.h"
#include "capture.h"
#include <vector>
#include <cerrno>
#include <climits>
#include <stdexcept>
static int positive(const char*s){char*e;errno=0;long n=strtol(s,&e,10);
  if(errno||e==s||*e||n<1||n>INT_MAX)throw std::invalid_argument("Expected positive int");
  return n;
}

int main(int argc, char **argv) try {

  if (argc != 5) {
    printf("Usage: %s <batch size> <sequence length> <channel length> <repeat>\n", argv[0]);
    return 1;
  }
  const size_t B = positive(argv[1]);
  const size_t T = positive(argv[2]);
  const size_t C = positive(argv[3]);
  const int repeat = positive(argv[4]);
  if(B>size_t(INT_MAX)/T||B*T>size_t(INT_MAX)/C)throw std::invalid_argument("Original int index range exceeded");

  // create host memory of random numbers
  srand(0);
  std::vector<float> out_storage(B * T * C);float* out=out_storage.data();
  std::vector<float> d_out_storage(B * T * C);float* d_out=d_out_storage.data();
  std::vector<float> mean_storage(B * T);float* mean=mean_storage.data();
  std::vector<float> d_mean_storage(B * T);float* d_mean=d_mean_storage.data();
  std::vector<float> rstd_storage(B * T);float* rstd=rstd_storage.data();
  std::vector<float> d_rstd_storage(B * T);float* d_rstd=d_rstd_storage.data();
  std::vector<float> inp_storage(B * T * C);float* inp=inp_storage.data();
  make_random_float(inp,B * T * C);
  std::vector<float> weight_storage(C);float* weight=weight_storage.data();
  make_random_float(weight,C);
  std::vector<float> bias_storage(C);float* bias=bias_storage.data();
  make_random_float(bias,C);

  // move to GPU
  {

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    layernorm_forward_cpu(out, mean, rstd, inp, weight, bias, B, T, C);

    // check the correctness of the kernel at all block sizes
    for (int block_size : block_sizes) {
        printf("Checking block size %d.\n", block_size);

        layernorm_forward_kernel(d_out, d_mean, d_rstd, inp, weight, bias, B, T, C, block_size);

        validate_result(d_out, out, "out", B * T * C, 1e-5f);
        validate_result(d_mean, mean, "mean", B * T, 1e-5f);
        validate_result(d_rstd, rstd, "rstd", B * T, 1e-5f);
        capture_layernorm(0,block_size,repeat,B,T,C,inp,weight,bias,out,mean,rstd,d_out,d_mean,d_rstd);
    }

    printf("All results match. Starting benchmarks.\n\n");

    // time the kernel at different block sizes
    for (int block_size : block_sizes) {

        auto start = std::chrono::high_resolution_clock::now();

        for (int i = 0; i < repeat; i++) {
          layernorm_forward_kernel(d_out, d_mean, d_rstd, inp, weight, bias, B, T, C, block_size);
        }

        auto stop = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float, std::milli> duration = stop - start;
        capture_layernorm(1,block_size,repeat,B,T,C,inp,weight,bias,out,mean,rstd,d_out,d_mean,d_rstd);
        float elapsed_time = duration.count();
        elapsed_time = elapsed_time / repeat;

        // estimate the memory bandwidth achieved
        // e.g. A100 40GB PCIe is advertised at 1,555GB/s
        long memory_ops = (2 * B * T * C) * 4; // *4 for float
        float memory_bandwidth = memory_ops / elapsed_time / 1e6;

        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_bandwidth);
    }
  }

  return 0;
}catch(const std::exception&e){fprintf(stderr,"LayerNorm error: %s\n",e.what());return 1;}
