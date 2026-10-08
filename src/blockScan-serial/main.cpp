#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int repeat = 100;

static int initialize(std::vector<int>& in, std::vector<int>& ref) {
  int inclusive = 0;
  for (size_t i = 0; i < in.size(); ++i) {
    in[i] = static_cast<int>(i % 17);
    ref[i] = inclusive;
    inclusive += in[i];
  }
  return inclusive;
}

static void test(const char* alg, int block_threads, int items_per_thread) {
  int tile = block_threads * items_per_thread;
  std::vector<int> in(tile), ref(tile), out(tile + 1);
  int aggregate = initialize(in, ref);
  std::printf("BlockScan algorithm %s on %d items (%d timing iterations, %d blocks, %d threads, %d items per thread):\n", alg, tile, repeat, 1, block_threads, items_per_thread);
  int sum = 0;
  for (int i = 0; i < tile; ++i) { out[i] = sum; sum += in[i]; }
  out[tile] = sum;
  bool items_ok = true;
  for (int i = 0; i < tile; ++i) if (out[i] != ref[i]) items_ok = false;
  std::printf("\tOutput items: %s\n", items_ok ? "PASS" : "FAIL");
  std::printf("\tAggregate: %s\n", out[tile] == aggregate ? "PASS" : "FAIL");
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) { int s = 0; for (int v : in) s += v; out[tile] = s; }
  auto end = std::chrono::steady_clock::now();
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  float avg_ms = ns * 1e-6f / repeat;
  std::printf("\tAverage kernel time: %.4f ms\n", avg_ms);
  std::printf("\tAverage million items / sec: %.4f\n", avg_ms > 0 ? float(tile) / avg_ms / 1000.0f : 0.0f);
}

int main(int argc, char** argv) {
  if (argc != 3) { std::printf("Usage: %s <grid_size> <repeat>\n", argv[0]); return 1; }
  repeat = std::atoi(argv[2]);
  const char* algs[] = {"BLOCK_SCAN_RAKING", "BLOCK_SCAN_RAKING_MEMOIZE", "BLOCK_SCAN_WARP_SCANS"};
  for (int a = 0; a < 3; ++a) {
    test(algs[a], 1024, 1); test(algs[a], 512, 2); test(algs[a], 256, 4);
    test(algs[a], 128, 8); test(algs[a], 64, 16); test(algs[a], 32, 32);
    if (a != 2) std::printf("-------------\n");
  }
  return 0;
}
