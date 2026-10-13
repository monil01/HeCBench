// Independent streaming check: assemble bit planes row-by-row rather than
// calling the production transpose, then verify every bitmap and payload word.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

using U = uint64_t;
static U get(FILE* f) {
  U v;
  if (std::fread(&v, 8, 1, f) != 1) throw std::runtime_error("short oracle read");
  return v;
}
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::runtime_error("usage: verify_oracle raw compressed dimension");
    unsigned dim = std::strtoul(argv[3], nullptr, 10);
    if (dim < 1 || dim > 32) throw std::runtime_error("bad dimension");
    FILE* raw = std::fopen(argv[1], "rb");
    FILE* maps = std::fopen(argv[2], "rb");
    FILE* codes = std::fopen(argv[2], "rb");
    if (!raw || !maps || !codes) throw std::runtime_error("oracle open failed");
    std::fseek(raw, 0, SEEK_END);
    size_t bytes = std::ftell(raw), n = bytes / 8;
    std::rewind(raw);
    if (bytes % 8 || !n) throw std::runtime_error("bad raw length");
    if (get(maps) != ((U(n) << 32) | (0x43504d00 - 1 + dim)))
      throw std::runtime_error("header mismatch");
    std::fseek(codes, (1 + (n + 63) / 64) * 8, SEEK_SET);
    size_t checked = 0, chunks = 0, bitmap_count = 0;
    for (size_t base = 0; base < n; base += 1024) {
      std::array<U, 1024> values{};
      size_t count = n - base < 1024 ? n - base : 1024;
      if (std::fread(values.data(), 8, count, raw) != count)
        throw std::runtime_error("raw read failed");
      U previous = 0;
      for (size_t group = 0; group < 1024; group += 64) {
        std::array<U, 64> columns{};
        for (size_t row = 0; row < 64 && group + row < count; ++row) {
          size_t t = group + row;
          U residual = values[t] - (t >= dim ? values[t - dim] : 0);
          // Row-major scatter, using only set bits; independent of the
          // production column-major gather and 1024-element plane buffer.
          while (residual) {
            unsigned bit = 0;
            U probe = residual;
            while (!(probe & 1)) { ++bit; probe >>= 1; }
            columns[bit] |= U(1) << row;
            residual &= residual - 1;
          }
        }
        U bitmap = 0;
        for (unsigned bit = 0; bit < 64; ++bit) {
          U code = columns[bit] - previous;
          previous = columns[bit];
          if (code) {
            bitmap |= U(1) << bit;
            if (get(codes) != code) throw std::runtime_error("payload mismatch");
            ++checked;
          }
        }
        if (group < count) {
          if (get(maps) != bitmap) throw std::runtime_error("bitmap mismatch");
          ++bitmap_count;
        }
      }
      ++chunks;
    }
    if (std::fgetc(codes) != EOF) throw std::runtime_error("trailing code data");
    std::fclose(raw); std::fclose(maps); std::fclose(codes);
    std::printf("Independent MPC stream verification PASS: %zu doubles, %zu chunks, %zu bitmaps, %zu payload words; exact bits\n",
                n, chunks, bitmap_count, checked);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Independent MPC verification FAIL: %s\n", e.what()); return 1;
  }
}
