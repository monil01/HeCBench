#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

static size_t parse_size_arg(char** argv, int argc, int index, size_t fallback) {
  if (index >= argc) return fallback;
  char* end = nullptr;
  unsigned long long value = std::strtoull(argv[index], &end, 10);
  if (end == argv[index] || *end != '\0') return fallback;
  return static_cast<size_t>(value);
}

static int parse_int_arg(char** argv, int argc, int index, int fallback) {
  if (index >= argc) return fallback;
  char* end = nullptr;
  long value = std::strtol(argv[index], &end, 10);
  if (end == argv[index] || *end != '\0' || value <= 0) return fallback;
  return static_cast<int>(value);
}

static std::vector<float> ring_allreduce_reference(const std::vector<float>& data,
                                                   int world_size) {
  if (world_size <= 0) {
    throw std::runtime_error("world_size must be positive");
  }

  std::vector<float> output(data.size(), 0.0f);
  for (int rank = 0; rank < world_size; ++rank) {
    (void)rank;
    for (size_t i = 0; i < data.size(); ++i) {
      output[i] += data[i];
    }
  }
  return output;
}

static bool verify_allreduce(size_t size, size_t iterations, int world_size,
                             double* average_us) {
  std::vector<float> data(size, 1.0f);
  std::vector<float> output;

  double seconds = 0.0;
  for (size_t iter = 0; iter < iterations; ++iter) {
    const auto start = std::chrono::steady_clock::now();
    output = ring_allreduce_reference(data, world_size);
    const auto end = std::chrono::steady_clock::now();
    seconds += std::chrono::duration<double>(end - start).count();

    for (float value : output) {
      if (value != static_cast<float>(world_size)) {
        std::cerr << "Unexpected result from allreduce: " << value << '\n';
        return false;
      }
    }
  }

  *average_us = seconds * 1.0e6 / static_cast<double>(iterations);
  return true;
}

int main(int argc, char** argv) {
  const size_t max_size = parse_size_arg(argv, argc, 1, 65536);
  const size_t iterations = parse_size_arg(argv, argc, 2, 100);
  const int world_size = parse_int_arg(argv, argc, 3, 4);

  const std::vector<size_t> default_sizes = {
      0, 32, 256, 1024, 4096, 16384, 65536};

  bool ok = true;
  for (size_t size : default_sizes) {
    if (size > max_size) continue;
    double average_us = 0.0;
    ok = verify_allreduce(size, iterations, world_size, &average_us) && ok;
    if (ok) {
      std::cout << "Verified allreduce for size " << size << " ("
                << average_us << " us per iteration)" << std::endl;
    }
  }

  std::cout << (ok ? "PASS" : "FAIL") << std::endl;
  return ok ? 0 : 1;
}
