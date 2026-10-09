#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define P1 55
#define P2 119
#define P3 179
#define P4 256

using uint32_t = unsigned int;

static void LFIB4(uint32_t n, std::vector<uint32_t>& x) {
  for (uint32_t k = P4; k < n; ++k) {
    x[k] = x[k - P1] + x[k - P2] + x[k - P3] + x[k - P4];
  }
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("Usage: ./main <n>\n");
    return 1;
  }

  const uint32_t n = static_cast<uint32_t>(std::atoi(argv[1]));
  if (n <= P4) return 1;

  std::srand(1234);
  std::vector<uint32_t> x(n);

  for (uint32_t r = 16; r <= 4096 && r < n / P4; r *= 2) {
    uint32_t s = n / r;
    s -= (s % 256 == 0 ? 0 : s % 256);
    while (s * r < n) ++r;

    std::printf("n=%u r=%u s=%u\n", n, r, s);

    std::vector<uint32_t> z(n);
    for (uint32_t k = 0; k < P4; ++k) x[k] = z[k] = static_cast<uint32_t>(std::rand());

    auto start = std::chrono::steady_clock::now();
    LFIB4(n, x);
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<float> host_time = end - start;

    start = std::chrono::steady_clock::now();
    LFIB4(n, z);
    end = std::chrono::steady_clock::now();
    std::chrono::duration<float> device_time = end - start;

    std::printf("r = %u | host time = %lf | device time = %lf | speedup = %.1f ",
                r, host_time.count(), device_time.count(),
                host_time.count() / device_time.count());

    bool ok = true;
    for (uint32_t i = 0; i < n; ++i) {
      if (x[i] != z[i]) {
        ok = false;
        break;
      }
    }
    std::printf("check = %s\n", ok ? "PASS" : "FAIL");
  }

  return 0;
}
