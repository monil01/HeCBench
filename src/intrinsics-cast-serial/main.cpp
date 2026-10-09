#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

template <typename To, typename From>
static To bit_cast_copy(const From value)
{
  To out;
  std::memcpy(&out, &value, sizeof(out));
  return out;
}

static int32_t double_hiint(const double x)
{
  const uint64_t bits = bit_cast_copy<uint64_t>(x);
  return static_cast<int32_t>(bits >> 32);
}

static int32_t double_loint(const double x)
{
  const uint64_t bits = bit_cast_copy<uint64_t>(x);
  return static_cast<int32_t>(bits & 0xffffffffu);
}

static double hiloint2double(const int32_t hi, const int32_t lo)
{
  const uint64_t bits = (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) |
                        static_cast<uint32_t>(lo);
  return bit_cast_copy<double>(bits);
}

static long long cast1(const double x)
{
  int32_t r1 = 0;
  uint32_t r2 = 0;
  int64_t r3 = 0;
  uint64_t r4 = 0;
  const float xf = static_cast<float>(x);

  r1 ^= double_hiint(x);
  r1 ^= double_loint(x);
  r1 ^= static_cast<int32_t>(std::floor(x));
  r1 ^= static_cast<int32_t>(std::nearbyint(x));
  r1 ^= static_cast<int32_t>(std::ceil(x));
  r1 ^= static_cast<int32_t>(std::trunc(x));
  r1 ^= static_cast<int32_t>(std::floor(xf));
  r1 ^= static_cast<int32_t>(std::nearbyint(xf));
  r1 ^= static_cast<int32_t>(std::ceil(xf));
  r1 ^= static_cast<int32_t>(std::trunc(xf));
  r1 ^= bit_cast_copy<int32_t>(xf);

  r2 ^= static_cast<uint32_t>(std::floor(x));
  r2 ^= static_cast<uint32_t>(std::nearbyint(x));
  r2 ^= static_cast<uint32_t>(std::ceil(x));
  r2 ^= static_cast<uint32_t>(std::trunc(x));
  r2 ^= static_cast<uint32_t>(std::floor(xf));
  r2 ^= static_cast<uint32_t>(std::nearbyint(xf));
  r2 ^= static_cast<uint32_t>(std::ceil(xf));
  r2 ^= static_cast<uint32_t>(std::trunc(xf));
  r2 ^= bit_cast_copy<uint32_t>(xf);

  r3 ^= static_cast<int64_t>(std::floor(x));
  r3 ^= static_cast<int64_t>(std::nearbyint(x));
  r3 ^= static_cast<int64_t>(std::ceil(x));
  r3 ^= static_cast<int64_t>(std::trunc(x));
  r3 ^= static_cast<int64_t>(std::floor(xf));
  r3 ^= static_cast<int64_t>(std::nearbyint(xf));
  r3 ^= static_cast<int64_t>(std::ceil(xf));
  r3 ^= static_cast<int64_t>(std::trunc(xf));
  r3 ^= bit_cast_copy<int64_t>(x);

  r4 ^= static_cast<uint64_t>(std::floor(x));
  r4 ^= static_cast<uint64_t>(std::nearbyint(x));
  r4 ^= static_cast<uint64_t>(std::ceil(x));
  r4 ^= static_cast<uint64_t>(std::trunc(x));
  r4 ^= static_cast<uint64_t>(std::floor(xf));
  r4 ^= static_cast<uint64_t>(std::nearbyint(xf));
  r4 ^= static_cast<uint64_t>(std::ceil(xf));
  r4 ^= static_cast<uint64_t>(std::trunc(xf));

  return static_cast<long long>((static_cast<int64_t>(r1) + r2) +
                                (r3 + static_cast<int64_t>(r4)));
}

static long long cast2(const long long x)
{
  float r1 = 0.0f;
  double r2 = 0.0;
  const int32_t xi = static_cast<int32_t>(x);
  const uint32_t xu = static_cast<uint32_t>(x);
  const uint64_t xull = static_cast<uint64_t>(x);

  r1 += static_cast<float>(hiloint2double(static_cast<int32_t>(x >> 32), xi));
  r1 += static_cast<float>(xi);
  r1 += static_cast<float>(xi);
  r1 += static_cast<float>(xi);
  r1 += static_cast<float>(xi);
  r1 += static_cast<float>(xu);
  r1 += static_cast<float>(xu);
  r1 += static_cast<float>(xu);
  r1 += static_cast<float>(xu);
  r1 += bit_cast_copy<float>(xi);
  r1 += bit_cast_copy<float>(xu);
  r1 += static_cast<float>(x);
  r1 += static_cast<float>(x);
  r1 += static_cast<float>(x);
  r1 += static_cast<float>(x);
  r1 += static_cast<float>(xull);
  r1 += static_cast<float>(xull);
  r1 += static_cast<float>(xull);
  r1 += static_cast<float>(xull);

  r2 += static_cast<double>(xi);
  r2 += static_cast<double>(xu);
  r2 += static_cast<double>(x);
  r2 += static_cast<double>(x);
  r2 += static_cast<double>(x);
  r2 += static_cast<double>(x);
  r2 += static_cast<double>(xull);
  r2 += static_cast<double>(xull);
  r2 += static_cast<double>(xull);
  r2 += static_cast<double>(xull);
  r2 += bit_cast_copy<double>(x);

  return bit_cast_copy<long long>(static_cast<double>(r1) + r2);
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const int n = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (n < 0 || repeat <= 0) {
    std::printf("Invalid arguments\n");
    return 1;
  }

  std::vector<double> input1(static_cast<size_t>(n));
  std::vector<long long> output1(static_cast<size_t>(n));
  std::vector<long long> input2(static_cast<size_t>(n));
  std::vector<long long> output2(static_cast<size_t>(n));

  for (int i = 1; i <= n; i++) {
    input1[static_cast<size_t>(i - 1)] = 22.44 / i;
    input2[static_cast<size_t>(i - 1)] = 0x403670A3D70A3D71LL;
  }

  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    for (int i = 0; i < n; i++) {
      output1[static_cast<size_t>(i)] = cast1(input1[static_cast<size_t>(i)]);
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of the cast intrinsics kernel (from FP): %f (us)\n",
              (time * 1e-3f) / repeat);

  long long checksum1 = 0;
  for (int i = 0; i < n; i++) {
    checksum1 ^= output1[static_cast<size_t>(i)];
  }
  std::printf("Checksum = %llx\n", checksum1);

  start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    for (int i = 0; i < n; i++) {
      output2[static_cast<size_t>(i)] = cast2(input2[static_cast<size_t>(i)]);
    }
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of the cast intrinsics kernel (to FP): %f (us)\n",
              (time * 1e-3f) / repeat);

  long long checksum2 = 0;
  for (int i = 0; i < n; i++) {
    checksum2 ^= output2[static_cast<size_t>(i)];
  }
  std::printf("Checksum = %llx\n", checksum2);

  return 0;
}
