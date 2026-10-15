// Independent diagnostics; never used by the timed production kernels.
#include "damage.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>
#include <climits>
static unsigned long long assertions = 0;
static long double max_error = 0;
static void require(bool ok, const char *what) {
  ++assertions;
  if (!ok) throw std::runtime_error(what);
}
static uint64_t wide_next(uint64_t s) {
  // Exact unwrapped multiplication, then modulo; independent of uint64 wrap.
  unsigned __int128 product = (unsigned __int128)2806196910506780709ULL * s + 1;
  return (uint64_t)(product % ((unsigned __int128)1 << 63));
}
static uint64_t verify_inputs(const std::vector<int> &a, const std::vector<int> &f) {
  uint64_t seed = 123;
  std::vector<int> bonds(f.size(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    seed = wide_next(seed);
    // Source double rounding at 2^62: tie-to-even 512-wide upper midpoint.
    int expected = seed > 4611686018427388416ULL ? 1 : -1;
    require(a[i] == expected, "full LCG input/order/threshold mismatch");
    if (a[i] == 1) ++bonds[i / BLOCK_SIZE];
  }
  for (size_t i = 0; i < f.size(); ++i) {
    seed = wide_next(seed);
    // Exact rational floor of s+1+s*state/2^63, no binary64 recurrence here.
    unsigned __int128 numerator = (unsigned __int128)bonds[i] * seed;
    int expected = bonds[i] + 1 + (int)(numerator >> 63);
    require(f[i] == expected, "family rational floor vs source rounding mismatch");
    require(f[i] >= bonds[i]+1 && f[i] <= 2*bonds[i]+1, "family range");
  }
  return seed;
}
static void verify_outputs(const std::vector<int> &a, const std::vector<int> &f,
                           const std::vector<int> &count, const std::vector<double> &d) {
  const int n = (int)a.size(), m = (int)f.size();
  std::vector<int> expected(m), src_n(m);
  std::vector<double> src_d(m);
  // Independent complement tally: valid positions minus broken bonds, in a
  // single global traversal; no production block/tree reduction called.
  for (int i = 0; i < n; ++i) if (a[i] == -1) ++expected[i / BLOCK_SIZE];
  source_cpu(m, n, a.data(), f.data(), src_n.data(), src_d.data());
  unsigned long long total = 0, independent_total = 0;
  for (int i = 0; i < m; ++i) {
    int valid = n - i*BLOCK_SIZE;
    if (valid > BLOCK_SIZE) valid = BLOCK_SIZE;
    expected[i] = valid - expected[i];
    require(count[i] == expected[i], "independent bond tally");
    require(count[i] == src_n[i], "full actual source count");
    require(std::memcmp(&d[i], &src_d[i], sizeof(double)) == 0, "full actual source double bits");
    require(std::isfinite(d[i]), "finite damage");
    long double rational = ((long double)f[i] - expected[i]) / f[i];
    long double err = std::fabs((long double)d[i] - rational);
    if (err > max_error) max_error = err;
    require(err <= 1e-6L, "independent rational damage source epsilon");
    require(count[i] >= 0 && count[i] <= valid, "valid-domain count bound");
    total += count[i];
    independent_total += expected[i];
  }
  require(total == independent_total, "global count conservation");
}
static void exercise(std::vector<int> &a, std::vector<int> &f) {
  const int n = (int)a.size(), m = (int)f.size();
  std::vector<int> count(m);
  std::vector<double> d(m);
  for (int variant = 0; variant < 2; ++variant) {
    // Three physical writes, poison each output to catch missing publication.
    for (int repeat = 0; repeat < 3; ++repeat) {
      for (int i = 0; i < m; ++i) { count[i] = -999; d[i] = std::numeric_limits<double>::quiet_NaN(); }
      if (variant == 0) damage_of_node(n, a.data(), f.data(), count.data(), d.data());
      else damage_of_node_optimized(m, n, a.data(), f.data(), count.data(), d.data());
      verify_outputs(a, f, count, d);
    }
  }
}
static void fixtures() {
  const uint64_t seeds[] = {0, 1, 123, 4611686018427387904ULL, 9223372036854775807ULL, UINT64_MAX};
  for (uint64_t seed : seeds) {
    for (int i = 0; i < 1000; ++i) {
      uint64_t expected = wide_next(seed);
      double u = LCG_random_double(&seed);
      require(seed == expected, "wide LCG state probe");
      require(u == (double)expected / 9223372036854775808.0, "LCG binary64 probe");
    }
  }
  // Exhaust all ten-bit bond patterns, including all-broken and all-intact.
  for (int bits = 0; bits < 1024; ++bits) {
    std::vector<int> a(10), f(1, 13);
    for (int i = 0; i < 10; ++i) a[i] = (bits & (1 << i)) ? 1 : -1;
    exercise(a, f);
  }
  const int sizes[] = {1,2,127,128,255,256,257,383,384,511,512,513,1023,1024,1025,4097};
  for (int n : sizes) {
    int m = (n+255)/256;
    std::vector<int> a(n), f(m);
    for (int pattern = 0; pattern < 5; ++pattern) {
      for (int i = 0; i < n; ++i)
        a[i] = pattern == 0 ? -1 : pattern == 1 ? 1 : pattern == 2 ? (i%2 ? -1 : 0) : (i%3 ? -2 : -1);
      for (int i = 0; i < m; ++i) f[i] = pattern == 4 ? 1 : 513;
      exercise(a, f);
    }
    uint64_t seed = 123;
    initialize(n, a.data(), f.data(), &seed);
    require(verify_inputs(a,f) == seed, "exact RNG draws n+m (no tail padding)");
    exercise(a,f);
  }
}
static void read_exact(const std::string &path, void *p, size_t bytes) {
  FILE *file = std::fopen(path.c_str(), "rb");
  if (!file) throw std::runtime_error("missing capture: " + path);
  bool ok = std::fread(p, 1, bytes, file) == bytes && std::fgetc(file) == EOF;
  std::fclose(file);
  require(ok, "capture length/read");
}
static int size_arg(const char *s) {
  char *end = nullptr;
  long n = std::strtol(s, &end, 10);
  if (end == s || *end || n <= 0 || n > INT_MAX-256) throw std::runtime_error("bad check size");
  return (int)n;
}
int main(int argc, char **argv) {
  try {
    if (argc == 1) fixtures();
    else if ((argc == 3 && !std::strcmp(argv[1], "--scale")) ||
             (argc == 4 && !std::strcmp(argv[1], "--capture"))) {
      bool capture = argc == 4;
      int n = size_arg(argv[capture ? 3 : 2]), m = (n+255)/256;
      std::vector<int> a(n), f(m), count(m);
      std::vector<double> d(m);
      uint64_t seed = 123;
      if (capture) {
        std::string root = argv[2];
        read_exact(root+"/nlist.i32", a.data(), n*sizeof(int));
        read_exact(root+"/family.i32", f.data(), m*sizeof(int));
      } else initialize(n, a.data(), f.data(), &seed);
      uint64_t expected_seed = verify_inputs(a,f);
      if (!capture) require(expected_seed == seed, "final generation seed");
      for (int variant = 0; variant < 2; ++variant) {
        if (capture) {
          std::string base = std::string(argv[2]) + (variant ? "/optimized" : "/tree");
          read_exact(base+"-count.i32", count.data(), m*sizeof(int));
          read_exact(base+"-damage.f64", d.data(), m*sizeof(double));
        } else if (!variant) damage_of_node(n, a.data(), f.data(), count.data(), d.data());
        else damage_of_node_optimized(m, n, a.data(), f.data(), count.data(), d.data());
        verify_outputs(a,f,count,d);
        std::printf("%s variant=%d n=%d groups=%d seed_final=%llu complete-source-and-independent=PASS\n",
                    capture ? "capture" : "scale-diagnostic", variant, n, m, (unsigned long long)expected_seed);
      }
    } else throw std::runtime_error("usage: check [--scale N | --capture DIR N]");
    std::printf("PASS assertions=%llu max_abs_source_vs_rational=%.21Lg calls=%llu,%llu\n",
                assertions, max_error, (unsigned long long)production_calls(0), (unsigned long long)production_calls(1));
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s (assertions=%llu)\n", e.what(), assertions);
    return 1;
  }
}
