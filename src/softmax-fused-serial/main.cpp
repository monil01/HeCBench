#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void reference(std::vector<float>& out, const std::vector<float>& in,
                      const std::vector<uint8_t>& mask, float scale,
                      int pad_batches, int batches, int heads, int query,
                      int key) {
  std::vector<float> row(key);
  for (int b = 0; b < batches; ++b)
    for (int h = 0; h < heads; ++h)
      for (int q = 0; q < query; ++q) {
        const size_t r = (static_cast<size_t>(b) * heads + h) * query + q;
        const size_t mr = pad_batches ? static_cast<size_t>(q) * key
                                      : (static_cast<size_t>(b) * query + q) * key;
        float maxv = -10000.0f;
        for (int k = 0; k < key; ++k) {
          row[k] = mask[mr + k] ? -10000.0f : in[r * key + k] * scale;
          if (row[k] > maxv) maxv = row[k];
        }
        float sum = 0.0f;
        for (float& x : row) { x = std::exp(x - maxv); sum += x; }
        for (int k = 0; k < key; ++k)
          out[r * key + k] = maxv == -10000.0f ? 0.0f : row[k] / sum;
      }
}

static void fused_host(std::vector<float>& out, const std::vector<float>& in,
                       const std::vector<uint8_t>& mask, float scale,
                       int pad_batches, int batches, int heads, int query,
                       int key) {
  for (int b = 0; b < batches; ++b)
    for (int h = 0; h < heads; ++h)
      for (int q = 0; q < query; ++q) {
        const size_t r = (static_cast<size_t>(b) * heads + h) * query + q;
        const size_t mr = pad_batches ? static_cast<size_t>(q) * key
                                      : (static_cast<size_t>(b) * query + q) * key;
        float maxv = -10000.0f;
        for (int k = 0; k < key; ++k) {
          const float x = mask[mr + k] ? -10000.0f : in[r * key + k] * scale;
          if (x > maxv) maxv = x;
        }
        float sum = 0.0f;
        for (int k = 0; k < key; ++k) {
          const float x = mask[mr + k] ? -10000.0f : in[r * key + k] * scale;
          out[r * key + k] = std::exp(x - maxv);
          sum += out[r * key + k];
        }
        for (int k = 0; k < key; ++k)
          out[r * key + k] = maxv == -10000.0f ? 0.0f : out[r * key + k] / sum;
      }
}

static bool run_case(int batches, int heads, int query, int key, int pad, int repeat) {
  const size_t rows = static_cast<size_t>(batches) * heads * query;
  const size_t n = rows * key;
  std::vector<float> input(n), output(n), expected(n);
  std::vector<uint8_t> mask(n, 0);
  std::srand(123);
  for (size_t i = 0; i < n; ++i) input[i] = 2.0f * std::rand() / RAND_MAX - 1.0f;
  for (int b = 0; b < batches; ++b)
    for (int q = 0; q < query; ++q) {
      const size_t mr = pad ? static_cast<size_t>(q) * key
                            : (static_cast<size_t>(b) * query + q) * key;
      const int len = key > 1 ? std::rand() % (key / 2) : 0;
      for (int k = 0; k < len; ++k) mask[mr + k] = 1;
    }
  const float scale = 1.0f / std::sqrt(static_cast<float>(key));
  reference(expected, input, mask, scale, pad, batches, heads, query, key);
  fused_host(output, input, mask, scale, pad, batches, heads, query, key);
  float max_error = 0.0f;
  for (size_t i = 0; i < n; ++i) max_error = std::fmax(max_error, std::fabs(output[i] - expected[i]));
  for (int i = 1; i < repeat; ++i) fused_host(output, input, mask, scale, pad, batches, heads, query, key);
  return max_error <= 1e-6f;
}

int main(int argc, char** argv) {
  if (argc != 6) { std::printf("Usage: %s <batch> <head> <query length> <key length> <repeat>\n", argv[0]); return 1; }
  const int b = std::atoi(argv[1]), h = std::atoi(argv[2]), q = std::atoi(argv[3]);
  const int k = std::atoi(argv[4]), repeat = std::atoi(argv[5]);
  if (b <= 0 || h <= 0 || q <= 0 || k <= 0 || k > 1024 || repeat <= 0) return 1;
  const bool ok = run_case(b, h, q, k, 0, repeat) && run_case(b, h, q, k, 1, repeat);
  std::puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
