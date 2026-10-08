#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define BLOCK_SIZE 256

static double lcg_random_double(uint64_t *seed) {
  const uint64_t a = 2806196910506780709ULL;
  const uint64_t c = 1ULL;
  *seed = a * (*seed) + c;
  return (double)(*seed >> 1) / 9223372036854775808.0;
}

static void damage_of_node(int m, int n, const int *nlist, const int *family,
                           int *n_neigh, double *damage) {
  for (int nid = 0; nid < m; nid++) {
    int lb = nid * BLOCK_SIZE;
    int ub = lb + BLOCK_SIZE < n ? lb + BLOCK_SIZE : n;
    int sum = 0;
    for (int i = lb; i < ub; i++) sum += nlist[i] != -1 ? 1 : 0;
    n_neigh[nid] = sum;
    damage[nid] = 1.0 - (double)sum / (double)family[nid];
  }
}

static bool validate(int m, int n, const int *nlist, const int *family,
                     const int *n_neigh, const double *damage) {
  for (int i = 0; i < m; i++) {
    int lb = i * BLOCK_SIZE;
    int ub = lb + BLOCK_SIZE < n ? lb + BLOCK_SIZE : n;
    int sum = 0;
    for (int j = lb; j < ub; j++) sum += nlist[j] != -1 ? 1 : 0;
    double ref_damage = 1.0 - (double)sum / (double)family[i];
    if (n_neigh[i] != sum || fabs(damage[i] - ref_damage) > 1e-6) return false;
  }
  return true;
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of points> <repeat>\n", argv[0]);
    return 1;
  }
  const int n = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  const int m = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  const int padded_n = m * BLOCK_SIZE;

  int *nlist = (int *)std::malloc((size_t)padded_n * sizeof(int));
  int *family = (int *)std::malloc((size_t)m * sizeof(int));
  int *n_neigh = (int *)std::malloc((size_t)m * sizeof(int));
  double *damage = (double *)std::malloc((size_t)m * sizeof(double));
  if (!nlist || !family || !n_neigh || !damage) return 2;

  uint64_t seed = 123;
  for (int i = 0; i < padded_n; i++) {
    nlist[i] = i < n && lcg_random_double(&seed) > 0.5 ? 1 : -1;
  }
  for (int i = 0; i < m; i++) {
    int s = 0;
    for (int j = 0; j < BLOCK_SIZE; j++) {
      s += (nlist[i * BLOCK_SIZE + j] != -1) ? 1 : 0;
    }
    family[i] = s + 1 + (int)(s * lcg_random_double(&seed));
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) damage_of_node(m, n, nlist, family, n_neigh, damage);
  auto end = std::chrono::steady_clock::now();
  long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time %f (s)\n", (time * 1e-9f) / repeat);
  bool ok1 = validate(m, n, nlist, family, n_neigh, damage);
  std::printf("%s\n", ok1 ? "PASS" : "FAIL");

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) damage_of_node(m, n, nlist, family, n_neigh, damage);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time %f (s)\n", (time * 1e-9f) / repeat);
  bool ok2 = validate(m, n, nlist, family, n_neigh, damage);
  std::printf("%s\n", ok2 ? "PASS" : "FAIL");

  std::free(nlist);
  std::free(family);
  std::free(n_neigh);
  std::free(damage);
  return ok1 && ok2 ? 0 : 1;
}
