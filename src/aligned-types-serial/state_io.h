#pragma once
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <cstring>
// Optional whole observations outside timing. Never overwrite previous evidence.
inline void saveState(const char *name, const void *data, size_t size) {
  const char *dir = std::getenv("ALIGNED_TYPES_CAPTURE");
  if (!dir) return;
  char path[4096];
  int n = std::snprintf(path, sizeof(path), "%s/%s", dir, name);
  if (n < 0 || static_cast<size_t>(n) >= sizeof(path)) {
    std::fprintf(stderr, "Capture path too long\n"); std::exit(EXIT_FAILURE);
  }
  FILE *f = std::fopen(path, "wbx");
  if (!f) {
    std::fprintf(stderr, "Cannot create capture %s: %s\n", path, std::strerror(errno));
    std::exit(EXIT_FAILURE);
  }
  bool good = std::fwrite(data, 1, size, f) == size;
  if (std::fclose(f) != 0) good = false;
  if (!good) { std::fprintf(stderr, "Capture write failed\n"); std::exit(EXIT_FAILURE); }
}
