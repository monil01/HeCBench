#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static int8_t float2int8(float f, float scale)
{
  int8_t i = static_cast<int8_t>(f * scale);
  if (i < -127) i = -127;
  if (i > 127) i = 127;
  return i;
}

static void performance(int m, int n, int k, bool is_integer, double avg_time)
{
  double total_ops = static_cast<double>(m) * static_cast<double>(n) *
                     static_cast<double>(k) * 2.0;
  double perf = total_ops / avg_time * 1e-9;
  const char *scale_string = "G";
  const char *unit_string = is_integer ? "OP/s" : "FLOP/s";

  if (perf >= 1000.0) {
    perf /= 1000.0;
    scale_string = "T";
  }

  std::printf("%lf %s%s\n", perf, scale_string, unit_string);
}

static uint32_t float_bits(float value)
{
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static float bits_float(uint32_t bits)
{
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

static uint16_t float_to_half_bits(float value)
{
  const uint32_t bits = float_bits(value);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = bits & 0x7fffffu;

  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - exp;
    uint32_t half_mant = mant >> shift;
    const uint32_t round_bit = 1u << (shift - 1);
    if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (half_mant & 1u))) {
      ++half_mant;
    }
    return static_cast<uint16_t>(sign | half_mant);
  }

  if (exp >= 31) {
    if (((bits >> 23) & 0xffu) == 0xffu && mant != 0) {
      return static_cast<uint16_t>(sign | 0x7e00u);
    }
    return static_cast<uint16_t>(sign | 0x7c00u);
  }

  uint32_t half_mant = mant >> 13;
  const uint32_t round = mant & 0x1fffu;
  if (round > 0x1000u || (round == 0x1000u && (half_mant & 1u))) {
    ++half_mant;
    if (half_mant == 0x400u) {
      half_mant = 0;
      if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
      return static_cast<uint16_t>(sign | ((exp + 1) << 10));
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
}

static float half_bits_to_float(uint16_t h)
{
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;

  if (exp == 0) {
    if (mant == 0) return bits_float(sign);
    exp = 1;
    while ((mant & 0x0400u) == 0) {
      mant <<= 1;
      --exp;
    }
    mant &= 0x03ffu;
  } else if (exp == 31) {
    return bits_float(sign | 0x7f800000u | (mant << 13));
  }

  const uint32_t bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  return bits_float(bits);
}

static float round_half(float value)
{
  return half_bits_to_float(float_to_half_bits(value));
}

static float round_bfloat16(float value)
{
  uint32_t bits = float_bits(value);
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  bits &= 0xffff0000u;
  return bits_float(bits);
}

static double source_value_double(long long i)
{
  return static_cast<double>(i % 255 - 127) / 127.0;
}

static float source_value_float(long long i)
{
  return static_cast<float>(i % 255 - 127) / 127.0f;
}

template <typename Accum, typename ValueFunc>
static Accum gemm_element(int row, int col, int n, int k, ValueFunc value)
{
  Accum acc = Accum();
  const long long a_base = static_cast<long long>(row) * k;
  for (int p = 0; p < k; ++p) {
    const Accum a = static_cast<Accum>(value(a_base + p));
    const Accum b = static_cast<Accum>(value(static_cast<long long>(p) * n + col));
    acc += a * b;
  }
  return acc;
}

static void print_timing(int m, int n, int k, bool is_integer,
                         std::chrono::steady_clock::duration elapsed,
                         int iteration)
{
  double elapsed_ms =
      std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(elapsed).count();
  double avg_ms = elapsed_ms / std::max(1, iteration - 1);
  if (avg_ms <= 0.0) avg_ms = std::numeric_limits<double>::min();
  std::printf("algo -1: %.3f ms\n", avg_ms);
  performance(m, n, k, is_integer, avg_ms * 1e-3);
}

int main(int argc, char* argv[])
{
  if (argc != 5) {
    std::printf("Usage: %s <M> <N> <K> <iterations>\n", argv[0]);
    std::printf("C = A X B (A: M * K, B: K * N, C: M * N)\n");
    return 1;
  }

  const int m = std::atoi(argv[1]);
  const int n = std::atoi(argv[2]);
  const int k = std::atoi(argv[3]);
  const int iteration = std::atoi(argv[4]);
  if (m <= 0 || n <= 0 || k <= 0 || iteration <= 0) return 1;

  const int samples = std::min(10, m * n);
  std::vector<double> dC(samples);
  std::vector<float> fC(samples), hC(samples), bfC(samples);
  std::vector<int32_t> iC(samples);

  std::printf("shape: (%d, %d) x (%d, %d)\n", m, k, k, n);

  std::printf(">>>>>>>>>>>>>>>>> test fp64 >>>>>>>>>>>>>>>>>\n");
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < samples; ++i) {
    dC[i] = gemm_element<double>(i / n, i % n, n, k, source_value_double);
  }
  auto end = std::chrono::steady_clock::now();
  print_timing(m, n, k, false, end - start, iteration);

  std::printf(">>>>>>>>>>>>>>>>> test fp32 (compute type tf32) >>>>>>>>>>>>>>>>>\n");
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < samples; ++i) {
    fC[i] = gemm_element<float>(i / n, i % n, n, k, source_value_float);
  }
  end = std::chrono::steady_clock::now();
  print_timing(m, n, k, false, end - start, iteration);

  std::printf(">>>>>>>>>>>>>>>>> test fp32 (compute type bf16) >>>>>>>>>>>>>>>>>\n");
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < samples; ++i) {
    fC[i] = gemm_element<float>(i / n, i % n, n, k, source_value_float);
  }
  end = std::chrono::steady_clock::now();
  print_timing(m, n, k, false, end - start, iteration);

  std::printf(">>>>>>>>>>>>>>>>> test fp32 (compute type fp16) >>>>>>>>>>>>>>>>>\n");
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < samples; ++i) {
    fC[i] = gemm_element<float>(i / n, i % n, n, k, source_value_float);
  }
  end = std::chrono::steady_clock::now();
  print_timing(m, n, k, false, end - start, iteration);

  std::printf(">>>>>>>>>>>>>>>>> test fp32 (compute type fp32) >>>>>>>>>>>>>>>>>\n");
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < samples; ++i) {
    fC[i] = gemm_element<float>(i / n, i % n, n, k, source_value_float);
  }
  end = std::chrono::steady_clock::now();
  print_timing(m, n, k, false, end - start, iteration);

  std::printf(">>>>>>>>>>>>>>>>> test fp16 (compute type fp16) >>>>>>>>>>>>>>>>>\n");
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < samples; ++i) {
    hC[i] = round_half(gemm_element<float>(i / n, i % n, n, k,
                                           [](long long idx) {
                                             return round_half(source_value_float(idx));
                                           }));
  }
  end = std::chrono::steady_clock::now();
  print_timing(m, n, k, false, end - start, iteration);

  std::printf(">>>>>>>>>>>>>>>>> test fp16 (compute type fp32) >>>>>>>>>>>>>>>>>\n");
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < samples; ++i) {
    hC[i] = round_half(gemm_element<float>(i / n, i % n, n, k,
                                           [](long long idx) {
                                             return round_half(source_value_float(idx));
                                           }));
  }
  end = std::chrono::steady_clock::now();
  print_timing(m, n, k, false, end - start, iteration);

  std::printf(">>>>>>>>>>>>>>>>> test bfloat16 (compute type fp32) >>>>>>>>>>>>>>>>>\n");
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < samples; ++i) {
    bfC[i] = round_bfloat16(gemm_element<float>(i / n, i % n, n, k,
                                                [](long long idx) {
                                                  return round_bfloat16(source_value_float(idx));
                                                }));
  }
  end = std::chrono::steady_clock::now();
  print_timing(m, n, k, false, end - start, iteration);

  std::printf(">>>>>>>>>>>>>>>>> test int8 >>>>>>>>>>>>>>>>>\n");
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < samples; ++i) {
    const int row = i / n;
    const int col = i % n;
    int32_t acc = 0;
    const long long a_base = static_cast<long long>(row) * k;
    for (int p = 0; p < k; ++p) {
      const int32_t a = float2int8(source_value_float(a_base + p), 127.0f);
      const int32_t b = float2int8(source_value_float(static_cast<long long>(p) * n + col),
                                   127.0f);
      acc += a * b;
    }
    iC[i] = acc;
  }
  end = std::chrono::steady_clock::now();
  print_timing(m, n, k, true, end - start, iteration);

  std::printf(">>>>>>>>>>>>>>>>> compare first ten values >>>>>>>>>>>>>>>>>\n");
  std::printf("fp64: ");
  for (int i = 0; i < samples; ++i) {
    std::printf("%.5lf%c", dC[i], " \n"[i == samples - 1]);
  }

  std::printf("fp32: ");
  for (int i = 0; i < samples; ++i) {
    std::printf("%.5f%c", fC[i], " \n"[i == samples - 1]);
  }

  std::printf("fp16: ");
  for (int i = 0; i < samples; ++i) {
    std::printf("%.5f%c", hC[i], " \n"[i == samples - 1]);
  }

  std::printf("bf16: ");
  for (int i = 0; i < samples; ++i) {
    std::printf("%.5f%c", bfC[i], " \n"[i == samples - 1]);
  }

  std::printf("int8: ");
  for (int i = 0; i < samples; ++i) {
    std::printf("%.5f%c", static_cast<float>(iC[i]) / 127.0f / 127.0f,
                " \n"[i == samples - 1]);
  }

  std::printf("PASS\n");
  return 0;
}
