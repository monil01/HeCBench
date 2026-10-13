/*
Copyright (c) 2015-2020, Texas State University. All rights reserved.
Authors of MPC: Annie Yang and Martin Burtscher.
Serial adaptation, 2026-10-13.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
* Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
* Neither the name of Texas State University nor the names of its
  contributors may be used to endorse or promote products derived from this
  software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
*/
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Word = uint64_t;
constexpr size_t TPB = 1024;
constexpr Word Magic = 0x43504d00;

static std::vector<Word> read_file(const char* name) {
  FILE* f = std::fopen(name, "rb");
  if (!f) throw std::runtime_error(std::string("cannot open ") + name);
  if (std::fseek(f, 0, SEEK_END)) { std::fclose(f); throw std::runtime_error("seek failed"); }
  long bytes = std::ftell(f);
  if (bytes <= 0 || bytes > 2082408380 || bytes % 8) {
    std::fclose(f); throw std::runtime_error("input must contain 1..2082408380 bytes in 8-byte words");
  }
  std::rewind(f);
  std::vector<Word> data(static_cast<size_t>(bytes) / 8);
  size_t got = std::fread(data.data(), 8, data.size(), f);
  std::fclose(f);
  if (got != data.size()) throw std::runtime_error("short input read");
  return data;
}

static void write_file(const char* name, const std::vector<Word>& data) {
  FILE* f = std::fopen(name, "wb");
  if (!f) throw std::runtime_error(std::string("cannot write ") + name);
  bool ok = std::fwrite(data.data(), 8, data.size(), f) == data.size();
  if (std::fclose(f) || !ok) throw std::runtime_error("output write failed");
}

// 64 rows become 64 columns; column b stores bit b from rows 0..63.
static void transpose(const Word* in, Word* out) {
  for (size_t b = 0; b < 64; ++b) {
    Word v = 0;
    for (size_t r = 0; r < 64; ++r) v |= ((in[r] >> b) & 1) << r;
    out[b] = v;
  }
}

static void compress(const std::vector<Word>& in, unsigned dim,
                     std::vector<Word>& out) {
  const size_t n = in.size(), init = 1 + (n + 63) / 64;
  size_t top = init;
  for (size_t base = 0; base < n; base += TPB) {
    std::array<Word, TPB> delta{}, planes{};
    for (size_t t = 0; t < TPB && base + t < n; ++t)
      delta[t] = in[base + t] - (t >= dim ? in[base + t - dim] : 0);
    for (size_t t = 0; t < TPB; t += 64) transpose(delta.data() + t, planes.data() + t);
    for (size_t t = 0; t < TPB; ++t) {
      // Second difference spans 64-word groups, but resets every 1024 words.
      Word v = planes[t] - (t ? planes[t - 1] : 0);
      if (v) {
        if (base + (t & ~size_t(63)) < n)
          out[1 + (base + t) / 64] |= Word(1) << (t & 63);
        out[top++] = v;
      }
    }
  }
  out.resize(top);
  out[0] = (Word(n) << 32) | (Magic - 1 + dim);
}

static void decompress(const std::vector<Word>& in, std::vector<Word>& out) {
  if (((in[0] >> 8) & 0xffffff) != 0x43504d)
    throw std::runtime_error("invalid MPC magic");
  size_t n = in[0] >> 32;
  unsigned dim = (in[0] & 31) + 1;
  if (!n || n > 2082408380 / 8) throw std::runtime_error("invalid decompressed length");
  size_t cursor = 1 + (n + 63) / 64;
  if (cursor > in.size()) throw std::runtime_error("truncated bitmap");
  if (out.size() != n) throw std::runtime_error("incorrect output allocation");
  for (size_t base = 0; base < n; base += TPB) {
    std::array<Word, TPB> planes{}, delta{};
    Word sum = 0;
    for (size_t t = 0; t < TPB; ++t) {
      Word v = 0;
      if (base + (t & ~size_t(63)) < n &&
          ((in[1 + (base + t) / 64] >> (t & 63)) & 1)) {
        if (cursor == in.size()) throw std::runtime_error("truncated payload");
        v = in[cursor++];
      }
      planes[t] = sum += v;
    }
    for (size_t t = 0; t < TPB; t += 64) transpose(planes.data() + t, delta.data() + t);
    for (size_t t = 0; t < TPB && base + t < n; ++t)
      out[base + t] = delta[t] + (t >= dim ? out[base + t - dim] : 0);
  }
  // CUDA emits at most one unused delta after the final stored bitmap group.
  if (cursor != in.size()) {
    if (n % TPB == 0 || (n % TPB + 63) / 64 == 16 ||
        cursor + 1 != in.size()) throw std::runtime_error("unexpected trailing payload");
    size_t tail = n % TPB, last_group = (tail - 1) & ~size_t(63);
    Word last_plane = 0;
    for (size_t r = 0; r < 64 && last_group + r < tail; ++r) {
      size_t t = last_group + r, base = n - tail;
      Word d = out[base + t] - (t >= dim ? out[base + t - dim] : 0);
      last_plane |= ((d >> 63) & 1) << r;
    }
    if (in[cursor] != Word(0) - last_plane) throw std::runtime_error("invalid padding payload");
  }
}

int main(int argc, char** argv) {
  std::printf("MPC - Massively Parallel Compression [double] (%s)\n", __FILE__);
  std::printf("Copyright 2015-2020 Texas State University\n\n");
  try {
    if (argc != 2 && argc != 3) {
      std::printf("usage: %s file [dimension]\n", argv[0]); return 1;
    }
    Word endian = 1;
    if (*reinterpret_cast<unsigned char*>(&endian) != 1 || sizeof(double) != 8)
      throw std::runtime_error("MPC binary files require little-endian 64-bit double storage");
    auto input = read_file(argv[1]);
    std::vector<Word> output;
    unsigned dim = 0;
    if (argc == 3) {
      char* end = nullptr;
      long d = std::strtol(argv[2], &end, 10);
      if (!*argv[2] || *end || d < 1 || d > 32) throw std::runtime_error("dimension must be 1..32");
      dim = static_cast<unsigned>(d);
      // Capacity also covers the CUDA kernel's padded final chunk.
      output.resize(1 + (input.size() + 63) / 64 + ((input.size() + TPB - 1) / TPB) * TPB);
    } else {
      size_t n = input[0] >> 32;
      if (!n || n > 2082408380 / 8) throw std::runtime_error("invalid decompressed length");
      output.resize(n);
    }
    auto start = std::chrono::steady_clock::now();
    if (argc == 3) compress(input, dim, output); else decompress(input, output);
    auto end = std::chrono::steady_clock::now();
    double ns = std::chrono::duration<double, std::nano>(end - start).count();
    if (argc == 3) {
      std::printf("compression time: %.2f ms\n", ns * 1e-6);
      std::printf("compression throughput: %.3f GB/s\n", 8.0 * input.size() / ns);
      std::printf("compression ratio: %.3f\n\n", double(input.size()) / output.size());
      write_file("compression.txt", output);
    } else {
      std::printf("decompression time: %.2f ms\n", ns * 1e-6);
      std::printf("decompression throughput: %.3f GB/s\n\n", 8.0 * output.size() / ns);
      write_file("decompression.txt", output);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "MPC error: %s\n", e.what()); return 1;
  }
  return 0;
}
