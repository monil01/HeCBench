#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

static uint32_t xorshift32(uint32_t &state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

static void shuffle_row(std::vector<float> &row, uint32_t seed) {
  for (int i = static_cast<int>(row.size()) - 1; i > 0; --i) {
    const int j = static_cast<int>(xorshift32(seed) % static_cast<uint32_t>(i + 1));
    std::swap(row[i], row[j]);
  }
}

int main(int argc, char **argv) {
  if (argc != 3) {
    std::printf("Usage: %s <batch_size> <repeat>\n", argv[0]);
    return 1;
  }
  const int batch_size = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (batch_size <= 0 || repeat <= 0) {
    std::printf("batch_size and repeat must be positive\n");
    return 1;
  }

  const int hidden_sizes[] = {3072, 4096, 8192, 16384, 32768, 65536, 131072};
  const int topks[] = {2048, 1024};
  for (int hidden_size : hidden_sizes) {
    for (int k : topks) {
      std::printf("\nbatch size: %d, hidden size: %d, topk: %d\n",
                  batch_size, hidden_size, k);
      std::vector<float> input(static_cast<size_t>(batch_size) * hidden_size);
      std::vector<float> output(static_cast<size_t>(batch_size) * k);
      for (int b = 0; b < batch_size; ++b) {
        auto row = input.begin() + static_cast<size_t>(b) * hidden_size;
        for (int col = 0; col < hidden_size; ++col) row[col] = static_cast<float>(col);
        std::vector<float> row_copy(row, row + hidden_size);
        shuffle_row(row_copy, 5678u ^ static_cast<uint32_t>(b));
        std::copy(row_copy.begin(), row_copy.end(), row);
      }

      double elapsed = 0.0;
      for (int iteration = 0; iteration < repeat; ++iteration) {
        const auto start = std::chrono::steady_clock::now();
        for (int b = 0; b < batch_size; ++b) {
          auto begin = input.begin() + static_cast<size_t>(b) * hidden_size;
          auto out = output.begin() + static_cast<size_t>(b) * k;
          std::partial_sort(begin, begin + k, begin + hidden_size,
                            std::greater<float>());
          std::copy(begin, begin + k, out);
        }
        const auto end = std::chrono::steady_clock::now();
        elapsed += std::chrono::duration<double>(end - start).count();
      }
      std::printf("Average execution time of topk : %f (us)\n",
                  elapsed * 1.0e6 / repeat);

      bool ok = true;
      for (int b = 0; b < batch_size && ok; ++b) {
        const auto out = output.begin() + static_cast<size_t>(b) * k;
        for (int i = 0; i < k; ++i) {
          const float expected = static_cast<float>(hidden_size - 1 - i);
          if (out[i] != expected) {
            ok = false;
            break;
          }
        }
      }
      std::printf("%s\n", ok ? "PASS" : "FAIL");
      if (!ok) return 1;
    }
  }
  return 0;
}
