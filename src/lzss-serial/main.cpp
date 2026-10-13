#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr size_t block_bytes = 2048, symbols = 512, window = 32;
struct Encoded {
  std::vector<uint32_t> flag_sizes, data_sizes, flag_offsets, data_offsets;
  std::vector<uint8_t> temp_flags, temp_data, flags, data;
  explicit Encoded(size_t blocks)
      : flag_sizes(blocks + 1), data_sizes(blocks + 1),
        flag_offsets(blocks + 1), data_offsets(blocks + 1),
        temp_flags(blocks * symbols / 8), temp_data(blocks * block_bytes),
        flags(blocks * symbols / 8), data(blocks * block_bytes) {}
};

// Stage I: exact CUDA search order, greedy token selection, local exclusive
// scan, then emission to fixed-size temporary block slots.
static void compress(const std::vector<uint32_t>& input, Encoded& e) {
  const size_t blocks = input.size() / symbols;
  for (size_t b = 0; b < blocks; ++b) {
    const uint32_t* buffer = input.data() + b * symbols;
    std::array<uint8_t, symbols> lengths{}, offsets{};
    std::array<uint32_t, symbols + 1> prefix{};
    for (size_t tid = 0; tid < symbols; ++tid) {
      size_t bp = tid, wp = tid > window ? tid - window : 0;
      uint8_t best = 0, best_offset = 0, len = 0, offset = 0;
      while (wp < tid && bp < symbols) {
        if (buffer[bp] == buffer[wp]) {
          if (offset == 0) offset = static_cast<uint8_t>(bp - wp);
          ++len;
          ++bp;
        } else {
          if (len > best) { best = len; best_offset = offset; }
          len = 0;
          offset = 0;
          bp = tid;
        }
        ++wp;
      }
      if (len > best) { best = len; best_offset = offset; }
      lengths[tid] = best;
      offsets[tid] = best_offset;
    }
    size_t index = 0, token = 0;
    while (index < symbols) {
      if (token % 8 == 0) e.temp_flags[b * 64 + token / 8] = 0;
      if (lengths[index] < 1) {
        prefix[index] = sizeof(uint32_t);
        ++index;
      } else {
        prefix[index] = 2;
        e.temp_flags[b * 64 + token / 8] |= uint8_t(1u << (token % 8));
        index += lengths[index];
      }
      ++token;
    }
    e.flag_sizes[b] = static_cast<uint32_t>((token + 7) / 8);
    uint32_t sum = 0;
    for (size_t i = 0; i < symbols; ++i) {
      uint32_t size = prefix[i];
      prefix[i] = sum;
      sum += size;
    }
    prefix[symbols] = sum;
    e.data_sizes[b] = sum;
    for (size_t i = 0; i < symbols; ++i) {
      if (prefix[i + 1] == prefix[i]) continue;
      uint8_t* dest = e.temp_data.data() + b * block_bytes + prefix[i];
      if (lengths[i] < 1) std::memcpy(dest, buffer + i, sizeof(uint32_t));
      else { dest[0] = lengths[i]; dest[1] = offsets[i]; }
    }
  }
  // Stage II: both CUB exclusive sums, including the zero sentinel element.
  uint32_t fs = 0, ds = 0;
  for (size_t b = 0; b <= blocks; ++b) {
    e.flag_offsets[b] = fs;
    e.data_offsets[b] = ds;
    fs += e.flag_sizes[b];
    ds += e.data_sizes[b];
  }
  // Stage III: compact the independent temporary block streams.
  for (size_t b = 0; b < blocks; ++b) {
    std::memcpy(e.flags.data() + e.flag_offsets[b],
                e.temp_flags.data() + b * 64, e.flag_sizes[b]);
    std::memcpy(e.data.data() + e.data_offsets[b],
                e.temp_data.data() + b * block_bytes, e.data_sizes[b]);
  }
}

static void decompress(const Encoded& e, std::vector<uint32_t>& output) {
  for (size_t b = 0; b < output.size() / symbols; ++b) {
    size_t count = 0, cursor = e.data_offsets[b];
    for (size_t f = e.flag_offsets[b]; f < e.flag_offsets[b + 1]; ++f) {
      for (int bit = 0; bit < 8 && count < symbols; ++bit) {
        if ((e.flags[f] >> bit) & 1) {
          if (cursor + 2 > e.data_offsets[b + 1]) throw std::runtime_error("truncated match");
          size_t len = e.data[cursor++], offset = e.data[cursor++];
          if (!len || !offset || offset > count || count + len > symbols)
            throw std::runtime_error("invalid match");
          for (size_t i = 0; i < len; ++i) {
            output[b * symbols + count] = output[b * symbols + count - offset];
            ++count;
          }
        } else {
          if (cursor + 4 > e.data_offsets[b + 1]) throw std::runtime_error("truncated literal");
          std::memcpy(output.data() + b * symbols + count, e.data.data() + cursor, 4);
          cursor += 4;
          ++count;
        }
      }
    }
    if (count != symbols || cursor != e.data_offsets[b + 1])
      throw std::runtime_error("incomplete block");
  }
}

// Optional verification artifact: four length-prefixed arrays. The standard
// invocation neither reads nor writes compressed output files.
static void dump(const std::string& path, const Encoded& e) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot open dump");
  uint32_t sizes[4] = {uint32_t(e.flag_offsets.size()), uint32_t(e.data_offsets.size()),
                       e.flag_offsets.back(), e.data_offsets.back()};
  out.write(reinterpret_cast<const char*>(sizes), sizeof(sizes));
  out.write(reinterpret_cast<const char*>(e.flag_offsets.data()), sizes[0] * 4ull);
  out.write(reinterpret_cast<const char*>(e.data_offsets.data()), sizes[1] * 4ull);
  out.write(reinterpret_cast<const char*>(e.flags.data()), sizes[2]);
  out.write(reinterpret_cast<const char*>(e.data.data()), sizes[3]);
  if (!out) throw std::runtime_error("dump write failed");
}

int main(int argc, char** argv) {
  try {
    std::string filename, dump_path;
    int repeat = 1;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "-h") {
        std::printf(" Usage for compression and decompression: ./main -i {inputfile} -n {repeat}\n");
        return 0;
      }
      if ((arg == "-i" || arg == "-n" || arg == "--dump") && i + 1 < argc) {
        std::string value = argv[++i];
        if (arg == "-i") filename = value;
        else if (arg == "--dump") dump_path = value;
        else {
          size_t used = 0;
          repeat = std::stoi(value, &used);
          if (used != value.size() || repeat <= 0) throw std::runtime_error("invalid repeat");
        }
      } else throw std::runtime_error("invalid command line");
    }
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("fail to open " + filename);
    auto length = file.tellg();
    // The host helper allocates whole uint32_t symbols; reject its undefined
    // partial-symbol case and empty CUDA grid instead of reading past storage.
    if (length <= 0 || uint64_t(length) % 4 ||
        uint64_t(length) > std::numeric_limits<uint32_t>::max() - block_bytes)
      throw std::runtime_error("input must contain whole uint32_t symbols, be nonempty, and fit 32-bit offsets");
    uint32_t file_size = static_cast<uint32_t>(length);
    size_t padded = (size_t(file_size) + block_bytes - 1) / block_bytes * block_bytes;
    std::vector<uint32_t> input(padded / 4, 0), output(padded / 4, 0);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(input.data()), file_size);
    if (!file) throw std::runtime_error("input read failed");
    Encoded e(padded / block_bytes);
    auto cstart = std::chrono::steady_clock::now();
    for (int n = 0; n < repeat; ++n) compress(input, e);
    auto cstop = std::chrono::steady_clock::now();
    auto dstart = std::chrono::steady_clock::now();
    for (int n = 0; n < repeat; ++n) decompress(e, output);
    auto dstop = std::chrono::steady_clock::now();
    for (size_t i = 0; i < input.size(); ++i) {
      if (input[i] != output[i]) {
        std::printf("verification failed!!! Index %zu is wrong\n", i);
        std::cout << "hostArray: " << input[i] << ", hostOutput: " << output[i] << '\n';
        return 1;
      }
    }
    if (!dump_path.empty()) dump(dump_path, e);
    float original_size = file_size;
    float compressed_size = 8 * e.flag_offsets.size() + e.flag_offsets.back() + e.data_offsets.back();
    std::cout << "compression ratio: " << original_size / compressed_size << '\n';
    float ct = std::chrono::duration<float, std::milli>(cstop - cstart).count();
    float dt = std::chrono::duration<float, std::milli>(dstop - dstart).count();
    // Preserve the reference's throughput formula and displayed unit label.
    std::cout << "compression e2e throughput: " << float(file_size) / 1024 / 1024 / (ct / repeat) << " GB/s\n";
    std::cout << "decompression e2e throughput: " << float(file_size) / 1024 / 1024 / (dt / repeat) << " GB/s\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
