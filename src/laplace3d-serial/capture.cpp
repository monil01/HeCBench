#include "capture.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <algorithm>

Capture::Capture(int nx, int ny, int nz, int repeat, size_t count): count_(count) {
  const char* out = std::getenv("LAPLACE3D_CAPTURE");
  const char* in = std::getenv("LAPLACE3D_COMPARE");
  if (out && in) throw std::runtime_error("capture and compare are mutually exclusive");
  if (!out && !in) return;
  compare_ = in != nullptr;
  std::string path = std::string(compare_ ? in : out) + "." + std::to_string(nx) + "x" +
                     std::to_string(ny) + "x" + std::to_string(nz) + ".bin";
  file_ = std::fopen(path.c_str(), compare_ ? "rb" : "wbx");
  if (!file_) throw std::runtime_error("cannot open evidence: " + path);
  uint32_t header[6] = {0x4c503344u, uint32_t(nx), uint32_t(ny), uint32_t(nz), uint32_t(repeat), 3};
  uint32_t saved[6];
  bool ok = compare_ ? (std::fread(saved, sizeof(saved), 1, file_) == 1 &&
                        std::memcmp(header, saved, sizeof(header)) == 0)
                     : std::fwrite(header, sizeof(header), 1, file_) == 1;
  if (!ok) {
    std::fclose(file_); file_ = nullptr;
    throw std::runtime_error("invalid evidence header");
  }
}
Capture::~Capture() { if (file_) std::fclose(file_); }
void Capture::field(const float* values) {
  if (!file_) return;
  if (!compare_) {
    if (std::fwrite(values, sizeof(float), count_, file_) != count_)
      throw std::runtime_error("evidence write failed");
  } else {
    float buffer[4096];
    for (size_t i = 0; i < count_;) {
      size_t n = std::min(size_t(4096), count_ - i);
      if (std::fread(buffer, sizeof(float), n, file_) != n ||
          std::memcmp(buffer, values + i, n * sizeof(float)))
        throw std::runtime_error("full-array evidence differs");
      i += n;
    }
  }
}
void Capture::finish() {
  if (!file_) return;
  if (compare_ && std::fgetc(file_) != EOF) throw std::runtime_error("extra evidence data");
  int result = std::fclose(file_); file_ = nullptr;
  if (result) throw std::runtime_error("evidence close failed");
  std::puts("Full warmup/final/previous evidence: PASS");
}
