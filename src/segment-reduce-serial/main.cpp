#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int kValue = 1;

bool segreduce(size_t num_elements, int repeat) {
  std::printf("num_elements = %zu\n", num_elements);

  std::vector<int> input(num_elements, kValue);
  std::vector<int> keys(num_elements);
  bool ok = true;

  for (size_t segment_size = 16; segment_size <= 16384; segment_size *= 2) {
    for (size_t i = 0; i < num_elements; ++i) {
      keys[i] = static_cast<int>(i / segment_size);
    }

    const size_t num_segments = num_elements / segment_size;
    std::vector<int> output(num_segments);
    std::vector<int> output_keys(num_segments);

    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) {
      std::fill(output.begin(), output.end(), 0);
      for (size_t i = 0; i < num_elements; ++i) {
        const size_t segment = static_cast<size_t>(keys[i]);
        if (segment < num_segments) {
          output[segment] += input[i];
          output_keys[segment] = static_cast<int>(segment);
        }
      }
    }
    auto end = std::chrono::steady_clock::now();
    const auto time_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    std::printf("num_segments = %zu ", num_segments);
    std::printf("segment_size = %zu ", segment_size);
    std::printf("Throughput = %f (G/s)\n",
                static_cast<double>(num_elements) * repeat / static_cast<double>(time_ns));

    int correct_segment_sum = 0;
    for (size_t i = 0; i < segment_size; ++i) {
      correct_segment_sum += input[i];
    }

    int errors = 0;
    for (size_t i = 0; i < num_segments; ++i) {
      if (output[i] != correct_segment_sum || output_keys[i] != static_cast<int>(i)) {
        ++errors;
        if (errors < 10) {
          std::printf("segment %zu has sum %d (expected %d)\n",
                      i, output[i], correct_segment_sum);
        }
      }
    }

    if (errors > 0) {
      std::printf("segmented reduction does not agree with the reference! %d errors!\n",
                  errors);
      ok = false;
    }
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <multiplier> <repeat>\n", argv[0]);
    std::printf("The total number of elements is 16384 x multiplier\n");
    return 1;
  }

  const int multiplier = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (multiplier <= 0 || repeat <= 0) {
    std::printf("multiplier and repeat must be positive\n");
    return 1;
  }

  const size_t num_elements = 16384 * static_cast<size_t>(multiplier);
  return segreduce(num_elements, repeat) ? 0 : 2;
}
