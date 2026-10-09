#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

int parse_positive_int(const char *text, const char *name) {
  char *end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value <= 0) {
    std::cerr << "Invalid " << name << ": " << text << "\n";
    std::exit(EXIT_FAILURE);
  }
  return static_cast<int>(value);
}

void add(int n, const float *x, float *y) {
  for (int i = 0; i < n; ++i) {
    y[i] += x[i];
  }
}

void run_case(const char *label, int num_elements, int repeat) {
  std::printf("%s\n", label);

  std::vector<float> a(num_elements, 1.0f);
  std::vector<float> b(num_elements, 2.0f);

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    add(num_elements, a.data(), b.data());
  }
  const auto end = std::chrono::steady_clock::now();

  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  std::printf("Average execution time: %f (ms)\n",
              time * 1e-6f / repeat);

  float max_error = 0.0f;
  const float expected = static_cast<float>(repeat + 2);
  for (int i = 0; i < num_elements; ++i) {
    max_error = std::max(max_error, std::fabs(b[i] - expected));
  }

  std::printf("%s\n", (max_error == 0.0f) ? "PASS" : "FAIL");
}

} // namespace

int main(int argc, char *argv[]) {
  if (argc != 2 && argc != 3) {
    std::printf("Usage: %s <repeat> [num_elements]\n", argv[0]);
    return 1;
  }

  const int repeat = parse_positive_int(argv[1], "repeat");
  const int num_elements =
      (argc == 3) ? parse_positive_int(argv[2], "num_elements")
                  : 64 * 1024 * 1024;

  std::printf("info: serial CPU execution\n");

  for (int i = 0; i < 10; ++i) {
    run_case("Concurrent managed access with prefetch", num_elements, repeat);
  }

  for (int i = 0; i < 10; ++i) {
    run_case("Concurrent managed access without prefetch", num_elements,
             repeat);
  }

  return 0;
}
