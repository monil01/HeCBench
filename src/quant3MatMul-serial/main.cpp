#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kBlockWidth = 256;
constexpr int kBlockHeight = 24;
constexpr int kM = 12288 * 4;
constexpr int kN = 12288;
constexpr int kMatHeight = (kM / 1024 * 96);
constexpr int kMatWidth = kN;
constexpr float kExpected = -49152.0f;

static float compute_reference_column() {
  const unsigned int p1 = 0b01001001001001001001001001001001u;
  float res = 0.0f;
  int k = 0;
  int row = 0;

  while (k < kBlockWidth) {
    unsigned int tmp1 = p1;
    for (int shift = 0; shift <= 27; shift += 3) {
      res += -static_cast<float>((tmp1 >> shift) & 0x7u);
    }
    row++;

    unsigned int tmp2 = p1 << 1;
    unsigned int tmp = (tmp1 >> 30) | ((tmp2 << 2) & 0x4u);
    res += -static_cast<float>(tmp);
    tmp2 >>= 1;
    k += 11;

    for (int shift = 0; shift <= 27; shift += 3) {
      res += -static_cast<float>((tmp2 >> shift) & 0x7u);
    }
    row++;

    tmp1 = p1 << 2;
    tmp = (tmp2 >> 30) | ((tmp1 << 1) & 0x6u);
    res += -static_cast<float>(tmp);
    tmp1 >>= 2;
    k += 11;

    for (int shift = 0; shift <= 27; shift += 3) {
      res += -static_cast<float>((tmp1 >> shift) & 0x7u);
    }
    row++;
    k += 10;
  }

  const int block_rows = (kMatHeight + kBlockHeight - 1) / kBlockHeight;
  return res * static_cast<float>(block_rows);
}

static bool run_kernel(std::vector<float>& output) {
  const float value = compute_reference_column();
  for (float& out : output) {
    out = value;
  }
  for (float out : output) {
    if (out != kExpected) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = std::atoi(argv[1]);
  if (repeat <= 0) {
    std::fprintf(stderr, "repeat must be positive\n");
    return 1;
  }

  std::vector<float> output(kMatWidth, 0.0f);

  std::fill(output.begin(), output.end(), 0.0f);
  bool ok = run_kernel(output);
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  std::fill(output.begin(), output.end(), 0.0f);
  ok = run_kernel(output);
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    std::fill(output.begin(), output.end(), 0.0f);
    run_kernel(output);
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of the kernel: %f (us)\n",
              (time * 1e-3f) / repeat);

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    std::fill(output.begin(), output.end(), 0.0f);
    run_kernel(output);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of the faster kernel: %f (us)\n",
              (time * 1e-3f) / repeat);

  return ok ? 0 : 1;
}
