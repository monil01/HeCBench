#include "damage.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>
#include <exception>
#include <vector>

static bool positive(const char *s, int *v) {
  char *end = nullptr;
  errno = 0;
  long x = std::strtol(s, &end, 10);
  if (errno || end == s || *end || x <= 0 || x > INT_MAX) return false;
  *v = (int)x;
  return true;
}
static bool arguments(int argc, char **argv, int *n, int *repeat) {
  return argc == 3 && positive(argv[1], n) && positive(argv[2], repeat) &&
         *n <= INT_MAX - (BLOCK_SIZE - 1);
}
static bool dump(const char *directory, const char *name, const void *p, size_t bytes) {
  char path[4096];
  if (std::snprintf(path, sizeof(path), "%s/%s", directory, name) >= (int)sizeof(path)) return false;
  FILE *f = std::fopen(path, "wb");
  if (!f) return false;
  bool ok = std::fwrite(p, 1, bytes, f) == bytes;
  return std::fclose(f) == 0 && ok;
}
int main(int argc, char **argv) {
  int n, repeat;
  if (!arguments(argc, argv, &n, &repeat)) {
    std::fprintf(stderr, "Usage: %s <number of points> <repeat> (positive integers)\n", argv[0]);
    return 1;
  }
  try {
    int m = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    std::vector<int> nlist(n), family(m), n_neigh(m), ref_n(m);
    std::vector<double> damage(m), ref_d(m);
    uint64_t seed = 123;
    initialize(n, nlist.data(), family.data(), &seed);
    source_cpu(m, n, nlist.data(), family.data(), ref_n.data(), ref_d.data());
    const char *capture = std::getenv("DAMAGE_CAPTURE");
    if (capture && (!dump(capture, "nlist.i32", nlist.data(), nlist.size()*sizeof(int)) ||
                    !dump(capture, "family.i32", family.data(), family.size()*sizeof(int)))) return 3;
    std::printf("n=%d groups=%d repeat=%d seed_final=%llu\n", n, m, repeat, (unsigned long long)seed);
    std::fflush(stdout);
    for (int variant = 0; variant < 2; ++variant) {
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; ++i) {
        if (variant == 0) damage_of_node(n, nlist.data(), family.data(), n_neigh.data(), damage.data());
        else damage_of_node_optimized(m, n, nlist.data(), family.data(), n_neigh.data(), damage.data());
      }
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      std::printf("Average kernel execution time %f (s)\n", (time * 1e-9f) / repeat);
      size_t errors = 0;
      for (int i = 0; i < m; ++i)
        if (n_neigh[i] != ref_n[i] || !std::isfinite(damage[i]) || std::fabs(damage[i]-ref_d[i]) > 1e-6) ++errors;
      bool exact = std::memcmp(damage.data(), ref_d.data(), m*sizeof(double)) == 0;
      bool ok = errors == 0 && exact && production_calls(variant) == (uint64_t)repeat;
      std::printf("variant=%d calls=%llu checked=%d source_errors=%zu exact=%d\n%s\n", variant,
                  (unsigned long long)production_calls(variant), m, errors, exact, ok ? "PASS" : "FAIL");
      if (!ok) return 4;
      if (capture) {
        const char *nc = variant ? "optimized-count.i32" : "tree-count.i32";
        const char *dc = variant ? "optimized-damage.f64" : "tree-damage.f64";
        if (!dump(capture, nc, n_neigh.data(), m*sizeof(int)) ||
            !dump(capture, dc, damage.data(), m*sizeof(double))) return 3;
      }
      std::fflush(stdout);
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "allocation/runtime failure: %s\n", e.what());
    return 2;
  }
  return 0;
}
