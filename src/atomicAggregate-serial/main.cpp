#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) { std::printf("Usage: %s <repeat>\n", argv[0]); return 1; }
  const int repeat = std::atoi(argv[1]);
  const int nBlocks = 65536;
  const int blockSize = 256;
  for (int ds = 32; ds >= 1; ds /= 2) {
    std::vector<int> d(ds, 0);
    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) {
      for (int b = 0; b < nBlocks; ++b) {
        for (int t = 0; t < blockSize; ++t) d[t % ds]++;
      }
    }
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<float> time = end - start;
    std::printf("Total kernel time (%d locations): %f (s)\n", ds, time.count());
    bool ok = true;
    for (int v : d) if (v != blockSize / ds * nBlocks * repeat) ok = false;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
  }
  return 0;
}
