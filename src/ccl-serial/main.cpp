#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

static int parse_positive_int(const char* text, int fallback) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value <= 0 ||
      value > std::numeric_limits<int>::max()) {
    return fallback;
  }
  return static_cast<int>(value);
}

static std::size_t parse_positive_size(const char* text, std::size_t fallback) {
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (end == text || *end != '\0' || value == 0) {
    return fallback;
  }
  return static_cast<std::size_t>(value);
}

static bool run_allreduce_size(std::size_t size, int repeat, int world_size,
                               double* elapsed_seconds) {
  std::vector<float> send(size, 1.0f);
  std::vector<float> recv(size, 0.0f);

  const auto start = std::chrono::steady_clock::now();
  for (int iter = 0; iter < repeat; ++iter) {
    for (std::size_t i = 0; i < size; ++i) {
      recv[i] = 0.0f;
    }
    for (int rank = 0; rank < world_size; ++rank) {
      (void)rank;
      for (std::size_t i = 0; i < size; ++i) {
        recv[i] += send[i];
      }
    }
  }
  const auto stop = std::chrono::steady_clock::now();
  *elapsed_seconds = std::chrono::duration<double>(stop - start).count();

  for (float value : recv) {
    if (value != static_cast<float>(world_size)) {
      return false;
    }
  }
  return true;
}

int main(int argc, char* argv[]) {
  if (argc < 2 || argc > 4) {
    std::printf("Usage: %s <repeat> [max_elements] [world_size]\n", argv[0]);
    return 1;
  }

  const int repeat = parse_positive_int(argv[1], 1);
  const std::size_t max_elements =
      (argc >= 3) ? parse_positive_size(argv[2], 1024 * 1024) : 1024 * 1024;
  const int world_size = (argc >= 4) ? parse_positive_int(argv[3], 1) : 1;

  std::printf("  MPI rank 0 assigned to CPU serial device 0\n");

  bool all_ok = true;
  for (std::size_t size = 1024 * 1024; size <= max_elements; size *= 10) {
    double elapsed_time = 0.0;
    const bool ok = run_allreduce_size(size, repeat, world_size, &elapsed_time);
    all_ok = all_ok && ok;

    const long int num_B =
        static_cast<long int>(sizeof(float) * size * world_size);
    const long int B_in_GB = 1 << 30;
    const double num_GB = static_cast<double>(num_B) / B_in_GB;
    const double avg_time_per_transfer =
        elapsed_time / static_cast<double>(repeat);

    std::printf(
        "Transfer size (B): %10li, Average Transfer Time (s): %15.9f, "
        "Bandwidth (GB/s): %15.9f\n",
        num_B, avg_time_per_transfer,
        avg_time_per_transfer > 0.0 ? num_GB / avg_time_per_transfer : 0.0);
    std::printf("MPI Rank 0: %s\n", ok ? "PASS" : "FAIL");

    if (size > max_elements / 10) {
      break;
    }
  }

  return all_ok ? 0 : 1;
}
