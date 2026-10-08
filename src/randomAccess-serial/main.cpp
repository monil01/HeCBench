#include <chrono>
#include <cstdio>
#include <cstdlib>

typedef unsigned long long u64Int;
typedef long long s64Int;

#define POLY 0x0000000000000007ULL
#define PERIOD 1317624576693539401LL

static u64Int HPCC_starts(s64Int n)
{
  int i, j;
  u64Int m2[64], temp, ran;
  while (n < 0) n += PERIOD;
  while (n > PERIOD) n -= PERIOD;
  if (n == 0) return 0x1;
  temp = 0x1;
  for (i = 0; i < 64; i++) {
    m2[i] = temp;
    temp = (temp << 1) ^ ((s64Int)temp < 0 ? POLY : 0);
    temp = (temp << 1) ^ ((s64Int)temp < 0 ? POLY : 0);
  }
  for (i = 62; i >= 0; i--)
    if ((n >> i) & 1) break;
  ran = 0x2;
  while (i > 0) {
    temp = 0;
    for (j = 0; j < 64; j++)
      if ((ran >> j) & 1) temp ^= m2[j];
    ran = temp;
    i--;
    if ((n >> i) & 1) ran = (ran << 1) ^ ((s64Int)ran < 0 ? POLY : 0);
  }
  return ran;
}

int main(int argc, char **argv)
{
  if (argc != 2 && argc != 3) {
    std::printf("Usage: %s <repeat> [total_memory_mib]\n", argv[0]);
    return 1;
  }
  int repeat = std::atoi(argv[1]);
  long memory_mib = (argc == 3) ? std::atol(argv[2]) : 512;
  if (repeat <= 0 || memory_mib <= 0) return 1;

  double totalMem = (double)memory_mib * 1024.0 * 1024.0 / sizeof(u64Int);
  u64Int logTableSize = 0, TableSize = 1;
  for (totalMem *= 0.5; totalMem >= 1.0; totalMem *= 0.5, logTableSize++, TableSize <<= 1) {}
  u64Int NUPDATE = 4 * TableSize;

  std::printf("Table size = %llu\n", TableSize);
  u64Int *Table = (u64Int *)std::malloc((size_t)TableSize * sizeof(u64Int));
  if (!Table) {
    std::fprintf(stderr, "Failed to allocate memory for the update table %llu\n", TableSize);
    return 1;
  }
  std::printf("Main table size   = 2^%llu = %llu words\n", logTableSize, TableSize);
  std::printf("Number of updates = %llu\n", NUPDATE);

  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    for (u64Int i = 0; i < TableSize; i++) Table[i] = i;
    u64Int ran = 0x1;
    for (u64Int i = 0; i < NUPDATE; i++) {
      ran = (ran << 1) ^ ((s64Int)ran < 0 ? POLY : 0);
      Table[ran & (TableSize - 1)] ^= ran;
    }
  }
  auto end = std::chrono::steady_clock::now();
  long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (s)\n", ns * 1e-9f / repeat);

  u64Int temp = 0x1;
  for (u64Int i = 0; i < NUPDATE; i++) {
    temp = (temp << 1) ^ ((s64Int)temp < 0 ? POLY : 0);
    Table[temp & (TableSize - 1)] ^= temp;
  }
  temp = 0;
  for (u64Int i = 0; i < TableSize; i++)
    if (Table[i] != i) temp++;
  bool ok = temp <= (u64Int)(0.01 * TableSize);
  std::printf("Found %llu errors in %llu locations (%s).\n", temp, TableSize, ok ? "PASS" : "FAIL");
  std::free(Table);
  (void)HPCC_starts;
  return ok ? 0 : 1;
}
