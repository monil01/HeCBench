#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <getopt.h>
#include <random>
#include <vector>

static bool close_enough(float a, float b, float tol) {
  return std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(b));
}

template <class F>
static double timed(unsigned repeat, F&& f) {
  auto start = std::chrono::steady_clock::now();
  for (unsigned i = 0; i < repeat; ++i) f();
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(end - start).count() / repeat;
}

int main(int argc, char** argv) {
  unsigned size = 512, repeat = 1, block_x = 32, block_y = 4;
  float scale = 0.0625f, zero_point = 0.01f;
  static option options[] = {{"size", required_argument, nullptr, 's'},
      {"iter", required_argument, nullptr, 'i'}, {"block_x", required_argument, nullptr, 'x'},
      {"block_y", required_argument, nullptr, 'y'}, {"scale", required_argument, nullptr, 'u'},
      {"zero_point", required_argument, nullptr, 'v'}, {nullptr, 0, nullptr, 0}};
  int c;
  while ((c = getopt_long(argc, argv, "s:i:x:y:u:v:", options, nullptr)) != -1) {
    switch (c) {
      case 's': size = std::strtoul(optarg, nullptr, 10); break;
      case 'i': repeat = std::strtoul(optarg, nullptr, 10); break;
      case 'x': block_x = std::strtoul(optarg, nullptr, 10); break;
      case 'y': block_y = std::strtoul(optarg, nullptr, 10); break;
      case 'u': scale = std::strtof(optarg, nullptr); break;
      case 'v': zero_point = std::strtof(optarg, nullptr); break;
      default: std::fprintf(stderr, "usage: %s [-s size] [-i iter] [-x block_x] [-y block_y] [-u scale] [-v zero_point]\n", argv[0]); return 2;
    }
  }
  if (!size || !repeat || !block_x || !block_y || size % block_x || size % block_y) {
    std::fprintf(stderr, "size, iter, block_x, and block_y must be nonzero; size must divide block dimensions\n"); return 2;
  }
  std::printf("size=%u, iter=%u\nCPU block_dim (%u, %u)\n", size, repeat, block_x, block_y);
  std::mt19937 gen(19937);
  std::uniform_real_distribution<float> real_dist(0.0f, 1.0f);
  std::uniform_int_distribution<int> int_dist(-128, 127), nibble_dist(0, 15);
  std::vector<float> vec(size), mat(size * size), out(size);
  for (float& x : mat) x = real_dist(gen);
  for (float& x : vec) x = real_dist(gen);
  auto fp16 = [&] {
    for (unsigned r = 0; r < size; ++r) { float sum = 0; for (unsigned j = 0; j < size; ++j) sum += mat[r * size + j] * vec[j]; out[r] = sum; }
  };
  std::vector<float> ref(size);
  fp16(); ref = out;
  double us = timed(repeat, fp16);
  bool ok = true;
  for (unsigned i = 0; i < size; ++i) ok &= close_enough(out[i], ref[i], 1e-5f);
  std::printf("GEMV FP16: Average kernel execution time: %.3f (us)\n", us);

  std::vector<int8_t> qmat(size * size);
  for (auto& x : qmat) x = static_cast<int8_t>(int_dist(gen));
  auto int8_gemv = [&] {
    for (unsigned r = 0; r < size; ++r) { float sum = 0; for (unsigned j = 0; j < size; ++j) sum += (static_cast<float>(qmat[r * size + j]) - zero_point) * scale * vec[j]; out[r] = sum; }
  };
  int8_gemv(); ref = out; us = timed(repeat, int8_gemv);
  for (unsigned i = 0; i < size; ++i) ok &= close_enough(out[i], ref[i], 1e-5f);
  std::printf("GEMV int8 quantized: Average kernel execution time: %.3f (us)\n", us);

  unsigned width = size / 2;
  std::vector<uint8_t> q4(size * width * 2);
  for (auto& x : q4) x = static_cast<uint8_t>(nibble_dist(gen));
  auto int4_gemv = [&] {
    for (unsigned r = 0; r < size; ++r) { float sum = 0; for (unsigned j = 0; j < width; ++j) { auto p = 2 * (r * width + j); sum += (static_cast<float>(q4[p]) - zero_point) * scale * vec[2*j] + (static_cast<float>(q4[p+1]) - zero_point) * scale * vec[2*j+1]; } out[r] = sum; }
  };
  int4_gemv(); ref = out; us = timed(repeat, int4_gemv);
  for (unsigned i = 0; i < size; ++i) ok &= close_enough(out[i], ref[i], 1e-5f);
  std::printf("GEMV int4 quantized: Average kernel execution time: %.3f (us)\n", us);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
