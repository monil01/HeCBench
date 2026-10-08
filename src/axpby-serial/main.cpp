#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Tensor {
  std::vector<float> data;
};

static void multi_tensor_axpby(int chunk_size,
                               std::vector<Tensor>& x,
                               std::vector<Tensor>& y,
                               std::vector<Tensor>& out,
                               float a,
                               float b)
{
  auto start = std::chrono::steady_clock::now();

  for (size_t t = 0; t < x.size(); ++t) {
    const int n = static_cast<int>(x[t].data.size());
    for (int chunk = 0; chunk < n; chunk += chunk_size) {
      int end = chunk + chunk_size;
      if (end > n) end = n;
      for (int i = chunk; i < end; ++i) {
        out[t].data[i] = a * x[t].data[i] + b * y[t].data[i];
      }
    }
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Chunk size %8d | Total execution time of multi_tensor_axpby: %f (us)\n",
              chunk_size, time * 1e-3f);
}

static bool verify(const std::vector<Tensor>& x,
                   const std::vector<Tensor>& y,
                   const std::vector<Tensor>& out,
                   float a,
                   float b)
{
  for (size_t t = 0; t < x.size(); ++t) {
    for (size_t i = 0; i < x[t].data.size(); ++i) {
      float ref = a * x[t].data[i] + b * y[t].data[i];
      if (std::fabs(out[t].data[i] - ref) > 1e-3f) {
        std::fprintf(stderr,
                     "mismatch tensor=%zu index=%zu ref=%f got=%f\n",
                     t, i, ref, out[t].data[i]);
        return false;
      }
    }
  }
  return true;
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    std::printf("Usage: %s <number of tensors\n", argv[0]);
    return 1;
  }

  const int max_tensors = std::atoi(argv[1]);
  if (max_tensors <= 0) {
    std::fprintf(stderr, "number of tensors must be positive\n");
    return 1;
  }

  std::vector<Tensor> x(max_tensors);
  std::vector<Tensor> y(max_tensors);
  std::vector<Tensor> out(max_tensors);

  srand(123);
  for (int n = 0; n < max_tensors; ++n) {
    int length = rand() % (1024 * 1024) + 1024;
    x[n].data.resize(length);
    y[n].data.resize(length);
    out[n].data.assign(length, 0.0f);
    for (int i = 0; i < length; ++i) {
      x[n].data[i] = static_cast<float>(rand() % length);
      y[n].data[i] = static_cast<float>(rand() % length);
    }
  }

  const float a = 1.0f;
  const float b = 1.0f;

  for (int chunk_size = 256; chunk_size <= 1024 * 1024; chunk_size *= 2) {
    multi_tensor_axpby(chunk_size, x, y, out, a, b);
    bool ok = verify(x, y, out, a, b);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    if (!ok) return 2;
  }

  return 0;
}
