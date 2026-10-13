// Independent token-oriented encoder. It derives each candidate run directly
// from the input, skipping the mismatch symbol as the CUDA search does. It
// uses neither the port's per-symbol buffers nor its local prefix scan.
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

static std::vector<uint8_t> read(const char* path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("open failed");
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}
int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::runtime_error("oracle INPUT DUMP");
    auto input = read(argv[1]);
    const size_t original = input.size();
    input.resize((original + 2047) / 2048 * 2048, 0);
    std::vector<uint32_t> words(input.size() / 4);
    std::memcpy(words.data(), input.data(), input.size());
    std::vector<uint32_t> fo{0}, co{0};
    std::vector<uint8_t> flags, coded;
    size_t tokens = 0, matches = 0;
    for (size_t base = 0; base < words.size(); base += 512) {
      size_t pos = 0, token = 0;
      while (pos < 512) {
        size_t best_len = 0, best_distance = 0;
        size_t candidate = pos > 32 ? pos - 32 : 0;
        while (candidate < pos) {
          size_t len = 0;
          while (candidate + len < pos && pos + len < 512 &&
                 words[base + candidate + len] == words[base + pos + len]) ++len;
          if (len > best_len) { best_len = len; best_distance = pos - candidate; }
          candidate += len;
          // A mismatch consumes its window position without retrying it.
          if (candidate < pos && pos + len < 512) ++candidate;
        }
        if (token % 8 == 0) flags.push_back(0);
        if (best_len) {
          flags.back() |= uint8_t(1u << (token % 8));
          coded.push_back(uint8_t(best_len));
          coded.push_back(uint8_t(best_distance));
          pos += best_len;
          ++matches;
        } else {
          coded.insert(coded.end(), input.begin() + (base + pos) * 4,
                       input.begin() + (base + pos + 1) * 4);
          ++pos;
        }
        ++token;
        ++tokens;
      }
      fo.push_back(uint32_t(flags.size()));
      co.push_back(uint32_t(coded.size()));
    }
    std::vector<uint8_t> expected;
    uint32_t sizes[4] = {uint32_t(fo.size()), uint32_t(co.size()),
                         uint32_t(flags.size()), uint32_t(coded.size())};
    auto append = [&](const void* p, size_t n) {
      const auto* bytes = static_cast<const uint8_t*>(p);
      expected.insert(expected.end(), bytes, bytes + n);
    };
    append(sizes, sizeof(sizes)); append(fo.data(), fo.size() * 4);
    append(co.data(), co.size() * 4); append(flags.data(), flags.size());
    append(coded.data(), coded.size());
    if (expected != read(argv[2])) throw std::runtime_error("encoded bytes or offsets differ");
    // Independently decode the oracle stream and compare every padded byte.
    std::vector<uint8_t> decoded;
    for (size_t b = 0; b + 1 < fo.size(); ++b) {
      size_t cursor = co[b], count = 0;
      for (size_t f = fo[b]; f < fo[b + 1]; ++f) {
        for (int bit = 0; bit < 8 && count < 512; ++bit) {
          if ((flags[f] >> bit) & 1) {
            size_t len = coded.at(cursor++), distance = coded.at(cursor++);
            for (size_t j = 0; j < len * 4; ++j)
              decoded.push_back(decoded.at(decoded.size() - distance * 4));
            count += len;
          } else {
            for (int j = 0; j < 4; ++j) decoded.push_back(coded.at(cursor++));
            ++count;
          }
        }
      }
      if (cursor != co[b + 1] || count != 512) throw std::runtime_error("decode shape");
    }
    if (decoded != input) throw std::runtime_error("decoded input differs");
    std::cout << "PASS independent exact encoding and decoding: bytes=" << original
              << " blocks=" << fo.size() - 1 << " tokens=" << tokens
              << " matches=" << matches << " flags=" << flags.size()
              << " data=" << coded.size() << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
  }
}
