// Independent mathematical oracle. This file is not part of the timed benchmark.
#define main flame_benchmark_main
#include "main.cpp"
#undef main
#include <limits>

static int checks = 0;
static long double largest_error = 0;
static void check_half(float x) {
  float expected = static_cast<float>(static_cast<_Float16>(x));
  if (round_binary16(x) != expected) {
    std::fprintf(stderr, "FAIL binary16 rounding for %.9g\n", x);
    std::exit(5);
  }
  ++checks;
}
static void check(float actual, long double expected) {
  long double error = std::fabs(static_cast<long double>(actual) - expected);
  largest_error = std::max(largest_error, error);
  if (!std::isfinite(actual) || error > 1e-3L * std::max(1.0L, std::fabs(expected))) {
    std::fprintf(stderr, "FAIL: actual=%.9g expected=%.12Lg error=%.12Lg\n",
                 actual, expected, error);
    std::exit(1);
  }
  ++checks;
}

// Independently evaluated configured functions, using long double and a
// complex-plane polar form. Does not call the benchmark iteration routine.
static float3 oracle(float2 p, float color, int function, int lane, float random) {
  long double x = p.x / 2.0L + (lane % 3 == 1 ? 0.5L : 0.0L);
  long double y = p.y / 2.0L + (lane % 3 == 2 ? 0.5L : 0.0L);
  if (function == 0) x = static_cast<long double>(1.4f) * x + static_cast<long double>(0.6f) * y;
  else if (function == 1) x += static_cast<long double>(0.4f);
  else { x = static_cast<long double>(0.3f) * x - 1; y -= 1; }
  long double r = std::hypot(x, y);
  long double angle = std::atan2(x, y);
  long double ox, oy;
  const long double pi = static_cast<long double>(3.1415926535f);
  if (function == 0) {
    long double a = angle / 2 + (random > 0.5f ? 0 : pi);
    ox = std::sqrt(r) * std::cos(a);
    oy = std::sqrt(r) * std::sin(a);
  } else if (function == 1) {
    ox = angle / pi + static_cast<long double>(-0.3f) * r * std::sin(angle * r);
    oy = r - 1 - static_cast<long double>(-0.3f) * r * std::cos(angle * r);
  } else {
    ox = r * (std::cos(angle) + std::sin(r));
    oy = r * (std::sin(angle) - std::cos(r));
  }
  return {static_cast<float>(ox), static_cast<float>(oy),
          (color + (function == 0 ? 1.0f : function == 1 ? 0.0f : 0.4f)) / 2};
}

static short oracle_store(float value) {
  return static_cast<short>(static_cast<_Float16>(value));
}

int main() {
  if (store_short(std::numeric_limits<float>::infinity()) != 32767 ||
      store_short(-std::numeric_limits<float>::infinity()) != -32768 ||
      store_short(std::numeric_limits<float>::quiet_NaN()) != 0) return 6;
  // Compiler scalar binary16 conversion provides a distinct rounding oracle.
  for (int i = -32768; i <= 32767; ++i)
    check_half(static_cast<float>(i));
  for (int i = -200000; i <= 200000; ++i) {
    float f = i / 65536.0f;
    check_half(f);
    if (store_short(f) != oracle_store(f)) return 2;
  }
  // All binary16 subnormal and normal midpoints, including ties to even.
  for (int exponent = -24; exponent <= 5; ++exponent) {
    for (int m = 0; m <= 2048; ++m) {
      float f = std::ldexp(m + 0.5f, exponent);
      check_half(f);
      check_half(-f);
    }
  }

  ConstMemParams params{};
  params.enable_sierpinski = 1;
  params.pre_transform_params[0][0] = 1.4f;
  params.pre_transform_params[0][1] = 0.6f;
  params.pre_transform_params[1][0] = 1;
  params.pre_transform_params[1][2] = 0.4f;
  params.pre_transform_params[2][0] = 0.3f;
  params.pre_transform_params[2][2] = -1;
  params.pre_transform_params[2][5] = -1;
  params.function_colors[0] = 1;
  params.function_colors[2] = 0.4f;
  for (int i = 0; i < 3; ++i) {
    params.pre_transform_params[i][4] = 1;
    params.post_transform_params[i][0] = 1;
    params.post_transform_params[i][4] = 1;
    params.variation_parameters[i][0].factor = 1;
  }
  params.variation_parameters[0][0].idx = 13;
  params.variation_parameters[1][0].idx = 5;
  params.variation_parameters[1][1] = {7, -0.3f};
  params.variation_parameters[2][0].idx = 9;
  // Fixed small integer inputs are a mathematical fixture, not standard data.
  std::vector<float> randoms(NUM_RANDOMS);
  for (int i = 0; i < NUM_RANDOMS; ++i) randoms[i] = (i % 17) / 16.0f;
  for (int f = 0; f < 3; ++f)
    for (int x = -3; x <= 3; ++x)
      for (int y = -3; y <= 3; ++y)
        for (int lane = 0; lane < 17; ++lane) {
          float2 p{static_cast<float>(x), static_cast<float>(y)};
          float c = 0.5f;
          float3 expected = oracle(p, c, f, lane, randoms[lane]);
          iteration_fractal_flame(p, c, f, lane, randoms.data(), params);
          check(p.x, expected.x); check(p.y, expected.y); check(c, expected.z);
        }

  float weights[3] = {1.0f, 0.5f, 0.6f};
  int count[3];
  float sum = weights[0] + weights[1] + weights[2];
  count[1] = (weights[1] / sum) * NUM_THREADS;
  count[2] = (weights[2] / sum) * NUM_THREADS;
  count[0] = NUM_THREADS - count[1] - count[2];
  params.thread_function_mapping[0] = count[0];
  params.thread_function_mapping[1] = count[0] + count[1];
  for (int f = 2; f < NUM_FUNCTIONS; ++f) params.thread_function_mapping[f] = NUM_THREADS;
  std::vector<int> function(NUM_THREADS);
  for (int i = 0; i < NUM_THREADS; ++i) {
    int lane = i - i % 32;
    function[i] = lane < count[0] ? 0 : lane < count[0] + count[1] ? 1 : 2;
    if (get_function_idx(i, params) != function[i]) return 3;
  }
  // Exercise the full-sized three-stage pipeline with explicit bijections.
  std::vector<unsigned short> permutation(NUM_THREADS * NUM_PERMUTATIONS);
  for (int p = 0; p < NUM_PERMUTATIONS; ++p)
    for (int i = 0; i < NUM_THREADS; ++i)
      permutation[p * NUM_THREADS + i] = (NUM_THREADS - 1 - i + p * 31) % NUM_THREADS;
  std::vector<float2> starts(NUM_THREADS);
  std::vector<short2> points(NUM_THREADS), expected_points(NUM_THREADS);
  std::vector<short> colors(NUM_THREADS), expected_colors(NUM_THREADS);
  for (int i = 0; i < NUM_THREADS; ++i) {
    starts[i] = {0.0f, 0.0f};
    auto v = oracle(starts[permutation[i]], 0.5f, function[i], i, randoms[i]);
    expected_points[i] = {oracle_store(v.x), oracle_store(v.y)};
    expected_colors[i] = oracle_store(v.z);
  }
  kernel_initialize(points.data(), colors.data(), permutation.data(), 0,
                    starts.data(), randoms.data(), params);
  auto check_states = [&]() {
    for (int i = 0; i < NUM_THREADS; ++i) {
      if (points[i].x != expected_points[i].x || points[i].y != expected_points[i].y ||
          colors[i] != expected_colors[i]) {
        std::fprintf(stderr, "FAIL state at %d\n", i); std::exit(4);
      }
      checks += 3;
    }
  };
  check_states();
  for (int p = 1; p <= NUM_ITERATIONS; ++p) {
    for (int i = 0; i < NUM_THREADS; ++i) {
      int j = permutation[p * NUM_THREADS + i];
      auto v = oracle({static_cast<float>(expected_points[j].x), static_cast<float>(expected_points[j].y)},
                      expected_colors[j], function[i], i, randoms[i]);
      expected_points[j] = {oracle_store(v.x), oracle_store(v.y)};
      expected_colors[j] = oracle_store(v.z);
    }
    kernel_iterate(points.data(), colors.data(), permutation.data(), p, randoms.data(), params);
    check_states();
  }
  std::vector<float3> vertices(NUM_POINTS_PER_THREAD * NUM_THREADS);
  // Start near the last permutation to test the generation wraparound too.
  int position = NUM_PERMUTATIONS - 7;
  kernel_generate_points(vertices.data(), points.data(), colors.data(), permutation.data(),
                         position, randoms.data(), params);
  for (int p = 0; p < NUM_POINTS_PER_THREAD; ++p)
    for (int i = 0; i < NUM_THREADS; ++i) {
      int j = permutation[((position + p) % NUM_PERMUTATIONS) * NUM_THREADS + i];
      auto expected = oracle({static_cast<float>(expected_points[j].x), static_cast<float>(expected_points[j].y)},
                             expected_colors[j], function[i], i, randoms[i]);
      auto actual = vertices[p * NUM_THREADS + i];
      check(actual.x, expected.x); check(actual.y, expected.y); check(actual.z, expected.z);
    }
  check_states(); // Generation must leave convergence state unchanged.
  std::printf("PASS independent math/pipeline: %d checks, max absolute error %.9Lg; tolerance 1e-3*max(1,abs(expected))\n",
              checks, largest_error);
}
