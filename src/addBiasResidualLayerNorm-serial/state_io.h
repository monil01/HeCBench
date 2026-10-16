#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// Actual observations only, outside kernel clocks; exclusive creation.
inline FILE* residualCapture(int m, int n, int repeat, unsigned width,
                            const void* input, const void* bias, const void* gamma,
                            const void* beta, const void* warm, const void* source)
{
  const char* dir = std::getenv("RESIDUAL_LN_CAPTURE_DIR");
  if (!dir) return nullptr;
  char path[4096];
  int length = std::snprintf(path, sizeof(path), "%s/w%u-n%d.bin", dir, width, n);
  if (length < 0 || static_cast<size_t>(length) >= sizeof(path)) return nullptr;
  FILE* f = std::fopen(path, "wbx");
  if (!f) return nullptr;
  const std::uint32_t h[6] = {0x524c4e31, 1, unsigned(m), unsigned(n), unsigned(repeat), width};
  size_t matrix = size_t(m) * n * width, vector = size_t(n) * width;
  bool ok = std::fwrite(h, sizeof(h), 1, f) == 1 &&
    std::fwrite(input, 1, matrix, f) == matrix &&
    std::fwrite(bias, 1, vector, f) == vector &&
    std::fwrite(gamma, 1, vector, f) == vector &&
    std::fwrite(beta, 1, vector, f) == vector &&
    std::fwrite(warm, 1, matrix, f) == matrix &&
    std::fwrite(source, 1, matrix, f) == matrix;
  if (!ok) { std::fclose(f); return nullptr; }
  return f;
}
