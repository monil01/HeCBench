#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void fill_values(std::vector<float>& ref,
                        std::vector<float>& a,
                        std::vector<float>& b)
{
  for (size_t i = 0; i < a.size(); ++i) {
    float ta = rand() % 2 ? -1.0f : 1.0f;
    float tb = rand() % 2 ? -1.0f : 1.0f;
    ref[i] = ta + tb;
    a[i] = ta;
    b[i] = tb;
  }
}

static bool allclose(const std::vector<float>& ref,
                     const std::vector<float>& got,
                     float atol = 1e-2f)
{
  for (size_t i = 0; i < ref.size(); ++i) {
    float r = ref[i];
    float g = got[i];
    if (std::fabs(r - g) > atol + 1e-5f * std::fabs(r)) {
      std::fprintf(stderr, "  mismatch at [%zu]: ref=%.4f  got=%.4f\n", i, r, g);
      return false;
    }
  }
  return true;
}

static void run_base(const std::vector<float>& a,
                     const std::vector<float>& b,
                     std::vector<float>& c)
{
  for (size_t i = 0; i < c.size(); ++i) {
    c[i] = a[i] + b[i];
  }
}

static constexpr int vec_size = 8;

static void run_vectorized(const std::vector<float>& a,
                           const std::vector<float>& b,
                           std::vector<float>& c)
{
  size_t i = 0;
  for (; i + vec_size <= c.size(); i += vec_size) {
    for (int j = 0; j < vec_size; ++j) {
      c[i + j] = a[i + j] + b[i + j];
    }
  }
  for (; i < c.size(); ++i) {
    c[i] = a[i] + b[i];
  }
}

static constexpr int TILE_M = 16;
static constexpr int TILE_N = 256;
static constexpr int VALS_M = 4;
static constexpr int VALS_N = 8;

static void run_tv_layout(const std::vector<float>& a,
                          const std::vector<float>& b,
                          std::vector<float>& c,
                          int m,
                          int n)
{
  assert(m % TILE_M == 0 && "M must be divisible by TILE_M=16");
  assert(n % TILE_N == 0 && "N must be divisible by TILE_N=256");

  for (int blk_row = 0; blk_row < m; blk_row += TILE_M) {
    for (int blk_col = 0; blk_col < n; blk_col += TILE_N) {
      for (int warp_row = 0; warp_row < TILE_M; warp_row += VALS_M) {
        for (int lane_col = 0; lane_col < TILE_N; lane_col += VALS_N) {
          for (int vm = 0; vm < VALS_M; ++vm) {
            int row = blk_row + warp_row + vm;
            size_t base = static_cast<size_t>(row) * n + blk_col + lane_col;
            for (int vn = 0; vn < VALS_N; ++vn) {
              c[base + vn] = a[base + vn] + b[base + vn];
            }
          }
        }
      }
    }
  }
}

struct BenchResult {
  float avg_ms;
  float gbps;
};

static void print_result(bool pass, BenchResult r, int repeats)
{
  std::printf("  correctness : %s\n", pass ? "PASS" : "FAIL");
  std::printf("  avg  time   : %.3f ms  (%d iters)\n", r.avg_ms, repeats);
  std::printf("  bandwidth   : %.1f GB/s\n\n", r.gbps);
}

template <typename Fn>
static BenchResult time_kernel(Fn fn, int repeat, double bytes_moved)
{
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    fn();
  }
  auto end = std::chrono::steady_clock::now();
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  float ms = static_cast<float>(ns * 1e-6 / repeat);
  float gbps = static_cast<float>(bytes_moved / (ms * 1e-3) / 1e9);
  return {ms, gbps};
}

int main(int argc, char* argv[])
{
  if (argc != 4) {
    std::printf("Usage: %s <number of rows> <number of columns> <repeat>\n", argv[0]);
    return 1;
  }

  const int m = std::atoi(argv[1]);
  const int n = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  if (m <= 0 || n <= 0 || repeat <= 0) {
    std::fprintf(stderr, "All arguments must be positive.\n");
    return 1;
  }

  const size_t total = static_cast<size_t>(m) * n;
  std::vector<float> a(total);
  std::vector<float> b(total);
  std::vector<float> out(total);
  std::vector<float> ref(total);

  srand(42);
  fill_values(ref, a, b);

  double bytes_moved = 3.0 * total * sizeof(float);

  std::printf("=== Base (one thread per element) ===\n");
  run_base(a, b, out);
  bool pass1 = allclose(ref, out);
  BenchResult r1 = time_kernel([&]() { run_base(a, b, out); }, repeat, bytes_moved);
  print_result(pass1, r1, repeat);

  std::printf("=== Vectorised (8xfp16 = 128-bit load per thread) ===\n");
  run_vectorized(a, b, out);
  bool pass2 = allclose(ref, out);
  BenchResult r2 = time_kernel([&]() { run_vectorized(a, b, out); }, repeat, bytes_moved);
  print_result(pass2, r2, repeat);

  std::printf("=== TV-layout (block tile 16x256, 8xfp16 per thread per row) ===\n");
  run_tv_layout(a, b, out, m, n);
  bool pass3 = allclose(ref, out);
  BenchResult r3 = time_kernel([&]() { run_tv_layout(a, b, out, m, n); }, repeat, bytes_moved);
  print_result(pass3, r3, repeat);

  std::printf("-----------------------------------------------------\n");
  std::printf("%-12s  %9s  %10s\n", "Kernel", "Avg(ms)", "BW(GB/s)");
  std::printf("-----------------------------------------------------\n");
  std::printf("%-12s  %9.3f  %10.1f\n", "base", r1.avg_ms, r1.gbps);
  std::printf("%-12s  %9.3f  %10.1f\n", "vectorized", r2.avg_ms, r2.gbps);
  std::printf("%-12s  %9.3f  %10.1f\n", "tv_layout", r3.avg_ms, r3.gbps);
  std::printf("-----------------------------------------------------\n");

  return (pass1 && pass2 && pass3) ? 0 : 2;
}
