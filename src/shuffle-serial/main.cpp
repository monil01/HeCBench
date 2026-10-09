#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#define BUF_SIZE 256
#define PATTERN 0xDEADBEEF

namespace {

void matrixTransposeCPUReference(float *output, const float *input,
                                 unsigned int numGroups,
                                 unsigned int subGroupSize) {
  for (unsigned i = 0; i < numGroups; ++i) {
    for (unsigned j = 0; j < subGroupSize; j++) {
      output[i * subGroupSize + j] =
          input[i * subGroupSize + subGroupSize - j - 1];
    }
  }
}

void verifyBroadcast(const int *out, const int subGroupSize, int pattern = 0) {
  int expected = pattern;
  if (pattern == 0) {
    for (int i = 0; i < subGroupSize; i++) expected += i;
  }
  int errors = 0;
  for (int i = 0; i < BUF_SIZE; i++) {
    if (out[i] != expected) {
      std::cout << "(sg" << subGroupSize << ") ";
      std::cout << "ERROR @ " << i << ":  " << out[i] << "\n";
      ++errors;
      break;
    }
  }
  std::cout << (errors == 0 ? "PASS\n" : "FAIL\n");
}

void verifyTransposeMatrix(const float *TransposeMatrix,
                           const float *cpuTransposeMatrix, const int total,
                           const int subGroupSize) {
  int errors = 0;
  float eps = 1.0E-6f;
  for (int i = 0; i < total; i++) {
    if (std::fabs(TransposeMatrix[i] - cpuTransposeMatrix[i]) > eps) {
      std::cout << "(sg" << subGroupSize << ") ";
      std::cout << "ITEM: " << i << " cpu: " << cpuTransposeMatrix[i]
                << " gpu: " << TransposeMatrix[i] << "\n";
      errors++;
      break;
    }
  }
  std::cout << (errors == 0 ? "PASS\n" : "FAIL\n");
}

void bcast_xor(int *out, int subgroup) {
  int expected = 0;
  for (int i = 0; i < subgroup; ++i) expected += i;
  for (int i = 0; i < BUF_SIZE; ++i) out[i] = expected;
}

void bcast_pattern(int arg, int *out) {
  for (int i = 0; i < BUF_SIZE; ++i) out[i] = arg;
}

void transpose_shfl(float *out, const float *in, int total, int subgroup) {
  for (int base = 0; base < total; base += subgroup) {
    for (int lane = 0; lane < subgroup; ++lane) {
      out[base + lane] = in[base + subgroup - lane - 1];
    }
  }
}

template <typename Func>
long long time_repeated(int warmup, int repeat, Func fn) {
  std::chrono::steady_clock::time_point begin;
  for (int n = 0; n < warmup + repeat; n++) {
    if (n == warmup) begin = std::chrono::steady_clock::now();
    fn();
  }
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin)
      .count();
}

}  // namespace

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0]
              << " <repeat for broadcast> <repeat for matrix transpose>\n";
    return 1;
  }
  const int repeat = atoi(argv[1]);
  const int repeat2 = atoi(argv[2]);

  std::cout << "Broadcast using the shuffle xor function (subgroup sizes 8, 16, and 32) \n";
  std::vector<int> out(BUF_SIZE);
  int warmup = repeat;

  for (int subgroup : {8, 16, 32}) {
    auto time = time_repeated(warmup, repeat, [&] {
      bcast_xor(out.data(), subgroup);
    });
    std::cout << "Average kernel time (subgroup size = " << subgroup
              << "): " << time * 1e-3f / repeat << " (us)\n";
    verifyBroadcast(out.data(), subgroup);
  }

  std::cout << "Broadcast using the shuffle function (subgroup sizes 8, 16, and 32) \n";
  for (int subgroup : {8, 16, 32}) {
    auto time = time_repeated(warmup, repeat, [&] {
      bcast_pattern(PATTERN, out.data());
    });
    std::cout << "Average kernel time (subgroup size = " << subgroup
              << "): " << time * 1e-3f / repeat << " (us)\n";
    verifyBroadcast(out.data(), subgroup, PATTERN);
  }

  std::cout << "matrix transpose using the shuffle function (subgroup sizes are 8, 16, and 32)\n";
  const int total = 1 << 20;
  std::vector<float> Matrix(total);
  std::vector<float> TransposeMatrix(total);
  std::vector<float> cpuTransposeMatrix(total);

  for (int i = 0; i < total; i++) Matrix[i] = static_cast<float>(i) * 10.0f;

  warmup = repeat2;
  for (int subgroup : {8, 16, 32}) {
    auto time = time_repeated(warmup, repeat2, [&] {
      transpose_shfl(TransposeMatrix.data(), Matrix.data(), total, subgroup);
    });
    std::cout << "Average kernel time (subgroup size = " << subgroup
              << "): " << time * 1e-3f / repeat2 << " (us)\n";
    matrixTransposeCPUReference(cpuTransposeMatrix.data(), Matrix.data(),
                                total / subgroup, subgroup);
    verifyTransposeMatrix(TransposeMatrix.data(), cpuTransposeMatrix.data(),
                          total, subgroup);
  }

  return 0;
}
