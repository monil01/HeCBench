#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef MIN
#define MIN(a, b) (a < b ? a : b)
#endif

#ifndef MAX_GPU_COUNT
#define MAX_GPU_COUNT 4
#endif

const int DATA_N = 1048576;

struct TGPUplan {
  int dataN;
  std::vector<float> h_Data;
  float h_Sum;
  std::vector<float> h_Sum_from_device;
};

void reduceKernel(std::vector<float> &result, const std::vector<float> &input,
                  int N) {
  const int BLOCK_N = 32;
  const int THREAD_N = 256;
  const int ACCUM_N = BLOCK_N * THREAD_N;
  result.assign(ACCUM_N, 0.0f);
  for (int tid = 0; tid < ACCUM_N; ++tid) {
    float sum = 0;
    for (int pos = tid; pos < N; pos += ACCUM_N) sum += input[pos];
    result[tid] = sum;
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  int repeat = atoi(argv[1]);

  std::vector<TGPUplan> plan(MAX_GPU_COUNT);
  float h_SumGPU[MAX_GPU_COUNT] = {};

  const int BLOCK_N = 32;
  const int THREAD_N = 256;
  const int ACCUM_N = BLOCK_N * THREAD_N;

  printf("Starting simpleMultiDevice\n");
  int GPU_N = MIN(MAX_GPU_COUNT, 4);
  printf("GPU device count: %i\n", GPU_N);
  printf("Generating input data of size %d ...\n\n", DATA_N);

  for (int i = 0; i < GPU_N; i++) plan[i].dataN = DATA_N / GPU_N;
  for (int i = 0; i < DATA_N % GPU_N; i++) plan[i].dataN++;

  for (int i = 0; i < GPU_N; i++) {
    plan[i].h_Data.resize(plan[i].dataN);
    plan[i].h_Sum_from_device.resize(ACCUM_N);
    for (int j = 0; j < plan[i].dataN; j++) {
      plan[i].h_Data[j] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    }
  }

  printf("Computing with %d GPUs...\n", GPU_N);
  auto start = std::chrono::steady_clock::now();
  for (int k = 0; k < repeat; k++) {
    for (int i = 0; i < GPU_N; i++) {
      reduceKernel(plan[i].h_Sum_from_device, plan[i].h_Data, plan[i].dataN);
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  printf("  Average GPU Processing time: %f (us)\n\n", time * 1e-3f / repeat);

  for (int i = 0; i < GPU_N; i++) {
    float sum = 0;
    for (int j = 0; j < ACCUM_N; j++) sum += plan[i].h_Sum_from_device[j];
    plan[i].h_Sum = sum;
    h_SumGPU[i] = sum;
  }

  float sumGPU = 0;
  for (int i = 0; i < GPU_N; i++) sumGPU += h_SumGPU[i];

  printf("Computing with Host CPU...\n\n");
  double sumCPU = 0;
  for (int i = 0; i < GPU_N; i++) {
    for (int j = 0; j < plan[i].dataN; j++) sumCPU += plan[i].h_Data[j];
  }

  printf("Comparing GPU and Host CPU results...\n");
  double diff = fabs(sumCPU - sumGPU) / fabs(sumCPU);
  printf("  GPU sum: %f\n  CPU sum: %f\n", sumGPU, sumCPU);
  printf("  Relative difference: %E \n\n", diff);

  return (diff < 1e-5) ? EXIT_SUCCESS : EXIT_FAILURE;
}
