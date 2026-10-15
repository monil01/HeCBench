#ifndef SOFTMAX_ONLINE_STATE_IO_H
#define SOFTMAX_ONLINE_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// Opt-in raw evidence, strictly outside all timed intervals. No native dataset
// or workload overrides. Directory must already exist; failures are fatal.
inline bool softmax_state(const float* data, int kernel, int block, int phase,
                          int rows, int cols) {
  const char* dir = std::getenv("SOFTMAX_ONLINE_STATE_DIR");
  if (!dir) return true;
  char path[4096];
  int len = std::snprintf(path, sizeof(path), "%s/k%d-b%d-p%d.bin", dir,
                          kernel, block, phase);
  if (len < 0 || std::size_t(len) >= sizeof(path)) return false;
  FILE* f = std::fopen(path, "wb");
  if (!f) { std::perror("softmax state open"); return false; }
  const std::uint32_t header[7] = {0x534d5831, 1, std::uint32_t(kernel),
    std::uint32_t(block), std::uint32_t(phase), std::uint32_t(rows), std::uint32_t(cols)};
  const std::size_t count = std::size_t(rows) * cols;
  bool ok = std::fwrite(header, sizeof(header), 1, f) == 1;
  if (ok) ok = std::fwrite(data, sizeof(float), count, f) == count;
  if (std::fclose(f)) ok = false;
  if (!ok) std::fprintf(stderr, "softmax state write failed: %s\n", path);
  return ok;
}
#endif
