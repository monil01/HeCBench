#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cfloat>

#define NUM_BLOCKS 1024
#define BLOCK_SIZE 256

template <typename T> void testMin(T* p, int repeat, const char* name) {
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) for (int i = 1; i <= NUM_BLOCKS * BLOCK_SIZE; ++i) if ((T)i < *p) *p = (T)i;
  auto end = std::chrono::steady_clock::now();
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Atomic min for data type %s | Average execution time: %f (s)\n", name, (ns * 1e-9) / repeat);
}
template <typename T> void testMax(T* p, int repeat, const char* name) {
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) for (int i = 1; i <= NUM_BLOCKS * BLOCK_SIZE; ++i) if ((T)i > *p) *p = (T)i;
  auto end = std::chrono::steady_clock::now();
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Atomic max for data type %s | Average execution time: %f (s)\n", name, (ns * 1e-9) / repeat);
}
template <typename T> void testAdd(T* p, int repeat, const char* name) {
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) for (int i = 1; i <= NUM_BLOCKS * BLOCK_SIZE; ++i) *p += (T)i;
  auto end = std::chrono::steady_clock::now();
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Atomic add for data type %s | Average execution time: %f (s)\n", name, ns * 1e-9);
}
int main(int argc, char** argv) {
  if (argc != 2) { std::printf("Usage: %s <repeat>\n", argv[0]); return 1; }
  int repeat = std::atoi(argv[1]);
  unsigned long long u[3] = {ULLONG_MAX, 0, 0};
  long long s[3] = {LLONG_MAX, LLONG_MIN, 0};
  double f[3] = {DBL_MAX, DBL_MIN, 0};
  testMin(u, repeat, "U64"); testMin(s, repeat, "S64"); testMin(f, repeat, "F64");
  testMax(u+1, repeat, "U64"); testMax(s+1, repeat, "S64"); testMax(f+1, repeat, "F64");
  testAdd(u+2, 1, "U64"); testAdd(s+2, 1, "S64"); testAdd(f+2, 1, "F64");
  unsigned long long bound = NUM_BLOCKS * BLOCK_SIZE, sum = 0;
  for (unsigned long long i = 1; i <= bound; ++i) sum += i;
  bool error = false;
  if (u[0] != 1 || s[0] != 1 || f[0] != 1.0) error = true;
  if (u[1] != bound || s[1] != (long long)bound || f[1] != (double)bound) error = true;
  if (u[2] != sum || s[2] != (long long)sum || f[2] != (double)sum) error = true;
  std::printf("%s\n", error ? "FAIL" : "PASS");
  return 0;
}
