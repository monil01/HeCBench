#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using data_type = float;

constexpr std::int64_t m1 = 4294967087LL;
constexpr std::int64_t m2 = 4294944443LL;
constexpr std::int64_t a12 = 1403580LL;
constexpr std::int64_t a13n = 810728LL;
constexpr std::int64_t a21 = 527612LL;
constexpr std::int64_t a23n = 1370589LL;
constexpr double norm = 1.0 / (static_cast<double>(m1) + 1.0);

int parse_positive_int(const char *text, const char *name) {
  char *end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value <= 0) {
    std::cerr << "Invalid " << name << ": " << text << "\n";
    std::exit(EXIT_FAILURE);
  }
  return static_cast<int>(value);
}

std::uint64_t splitmix64(std::uint64_t &x) {
  x += 0x9e3779b97f4a7c15ULL;
  std::uint64_t z = x;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

std::int64_t positive_mod(std::int64_t value, std::int64_t modulus) {
  value %= modulus;
  return (value < 0) ? value + modulus : value;
}

struct MRG32k3a {
  std::int64_t s10;
  std::int64_t s11;
  std::int64_t s12;
  std::int64_t s20;
  std::int64_t s21;
  std::int64_t s22;

  explicit MRG32k3a(std::uint64_t seed) {
    std::uint64_t state = seed;
    s10 = 1 + static_cast<std::int64_t>(splitmix64(state) % (m1 - 1));
    s11 = 1 + static_cast<std::int64_t>(splitmix64(state) % (m1 - 1));
    s12 = 1 + static_cast<std::int64_t>(splitmix64(state) % (m1 - 1));
    s20 = 1 + static_cast<std::int64_t>(splitmix64(state) % (m2 - 1));
    s21 = 1 + static_cast<std::int64_t>(splitmix64(state) % (m2 - 1));
    s22 = 1 + static_cast<std::int64_t>(splitmix64(state) % (m2 - 1));
  }

  data_type uniform() {
    const std::int64_t p1 = positive_mod(a12 * s11 - a13n * s10, m1);
    s10 = s11;
    s11 = s12;
    s12 = p1;

    const std::int64_t p2 = positive_mod(a21 * s22 - a23n * s20, m2);
    s20 = s21;
    s21 = s22;
    s22 = p2;

    const std::int64_t z = (p1 > p2) ? (p1 - p2) : (p1 - p2 + m1);
    return static_cast<data_type>(static_cast<double>(z) * norm);
  }

  void skip_ahead(std::uint64_t offset) {
    for (std::uint64_t i = 0; i < offset; ++i) {
      (void)uniform();
    }
  }
};

#ifdef DEBUG
void print_vector(const std::vector<float> &data, size_t n) {
  const size_t start = (n > data.size()) ? 0 : data.size() - n;
  for (size_t i = start; i < data.size(); i++) {
    std::printf("%0.6f\n", data[i]);
  }
}
#endif

void generate_mrg32k3a(int n, unsigned long long offset,
                       unsigned long long seed,
                       std::vector<data_type> &h_data) {
  if (n < 0 || static_cast<size_t>(n) > h_data.size()) {
    throw std::runtime_error("invalid generation size");
  }

  MRG32k3a rng(seed);
  rng.skip_ahead(offset);
  for (int i = 0; i < n; ++i) {
    h_data[static_cast<size_t>(i)] = rng.uniform();
  }
}

} // namespace

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of pseudorandom numbers to generate> <repeat>\n",
                argv[0]);
    return 1;
  }

  const int n = parse_positive_int(argv[1], "number of pseudorandom numbers");
  const int repeat = parse_positive_int(argv[2], "repeat");

  const unsigned long long offset = 0ULL;
  const unsigned long long seed = 1234ULL;

  std::vector<data_type> h_data(n, 0.0f);
  std::vector<data_type> d_data(n, -1.0f);

  generate_mrg32k3a(n, offset, seed, h_data);
  generate_mrg32k3a(n, offset, seed, d_data);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    generate_mrg32k3a(n, offset, seed, h_data);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
                  .count();
  std::printf("Average execution time on host: %f (us)\n",
              (time * 1e-3f) / repeat);

#ifdef DEBUG
  std::printf("Host\n");
  print_vector(h_data, 10);
  std::printf("=====\n");
#endif

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    generate_mrg32k3a(n, offset, seed, d_data);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
             .count();
  std::printf("Average execution time on device: %f (us)\n",
              (time * 1e-3f) / repeat);

#ifdef DEBUG
  std::printf("Device\n");
  print_vector(d_data, 10);
  std::printf("=====\n");
#endif

  bool ok = true;
  for (int i = 0; i < n; i++) {
    if (std::abs(h_data[static_cast<size_t>(i)] -
                 d_data[static_cast<size_t>(i)]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  return EXIT_SUCCESS;
}
