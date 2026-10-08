#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Half2 {
  float x;
  float y;
};

static constexpr size_t SERIAL_SIZE = 1u << 20;

static void generate_input(std::vector<Half2>& a)
{
  for (size_t i = 0; i < a.size(); ++i) {
    a[i].x = static_cast<float>(rand() % 922021);
    a[i].y = static_cast<float>(rand() % 922021);
  }
}

static void hmax2(const std::vector<Half2>& a,
                  const std::vector<Half2>& b,
                  std::vector<Half2>& r)
{
  for (size_t i = 0; i < r.size(); ++i) {
    r[i].x = std::max(a[i].x, b[i].x);
    r[i].y = std::max(a[i].y, b[i].y);
  }
}

static void hmax_scalar(const std::vector<Half2>& a,
                        const std::vector<Half2>& b,
                        std::vector<Half2>& r)
{
  for (size_t i = 0; i < r.size(); ++i) {
    r[i].x = std::max(a[i].x, b[i].x);
    r[i].y = std::max(a[i].y, b[i].y);
  }
}

static bool verify(const std::vector<Half2>& a,
                   const std::vector<Half2>& b,
                   const std::vector<Half2>& r,
                   float tol)
{
  for (size_t i = 0; i < r.size(); ++i) {
    float x = std::max(a[i].x, b[i].x);
    float y = std::max(a[i].y, b[i].y);
    if (std::fabs(r[i].x - x) > tol || std::fabs(r[i].y - y) > tol) {
      return false;
    }
  }
  return true;
}

template <typename Fn>
static double time_repeated(Fn fn, int repeat)
{
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    fn();
  }
  auto end = std::chrono::steady_clock::now();
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return (ns * 1e-3) / repeat;
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = std::atoi(argv[1]);
  if (repeat <= 0) {
    std::fprintf(stderr, "repeat must be positive\n");
    return 1;
  }

  std::vector<Half2> a(SERIAL_SIZE);
  std::vector<Half2> b(SERIAL_SIZE);
  std::vector<Half2> r(SERIAL_SIZE);

  srand(123);
  generate_input(a);
  generate_input(b);

  hmax2(a, b, r);
  double us = time_repeated([&]() { hmax2(a, b, r); }, repeat);
  std::printf("Average kernel execution time %f (us)\n", us);
  bool ok = verify(a, b, r, 1e-2f);
  std::printf("fp16_hmax2 %s\n", ok ? "PASS" : "FAIL");

  hmax_scalar(a, b, r);
  us = time_repeated([&]() { hmax_scalar(a, b, r); }, repeat);
  std::printf("Average kernel execution time %f (us)\n", us);
  ok = verify(a, b, r, 1e-3f);
  std::printf("fp16_hmax %s\n", ok ? "PASS" : "FAIL");

  return ok ? 0 : 2;
}
