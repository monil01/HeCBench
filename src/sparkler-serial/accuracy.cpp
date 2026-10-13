// Independent dense arithmetic and analytical checksum oracles.
#define main sparkler_cli_main
#include "main.cpp"
#undef main

static size_t oracle_hash(size_t vectors, size_t fields, int iterations, int partitions) {
  size_t hash = 0;
  const int steps = (partitions + 2) / 2;
  for (int p = 0; p < partitions; ++p) {
    const size_t first = vectors * p / partitions;
    const size_t last = vectors * (p + 1) / partitions;
    for (int s = 0; s < steps; ++s) {
      if (!(partitions % 2) && p >= partitions / 2 && s == steps - 1) continue;
      const int q = (p + s) % partitions;
      const size_t first_q = vectors * q / partitions;
      const size_t last_q = vectors * (q + 1) / partitions;
      for (size_t j = first_q; j < last_q; ++j)
        for (size_t i = first; i < last; ++i) {
          if (!s && i - first >= j - first_q) continue;
          const size_t a = i % 499 + 1, b = j % 499 + 1;
          size_t x = a, y = b;
          while (y) { size_t t = x % y; x = y; y = t; }
          const size_t count = (fields - 1) / (a * b / x) + 1;
          hash += 1 + ((count * i * j) & ((size_t(1) << 40) - 1));
        }
    }
  }
  return hash * size_t(iterations);
}
int main(int argc, char** argv) {
  try {
    if (argc == 6) {
      const size_t expected = oracle_hash(parse_number(argv[1]), parse_number(argv[2]),
                                         int(parse_number(argv[3])), int(parse_number(argv[4])));
      require(expected == parse_number(argv[5]), "Analytical checksum mismatch.");
      std::printf("Analytical checksum exact: %zu\n", expected);
      return 0;
    }
    size_t tested = 0;
    const size_t dimensions[] = {2, 7, 18, 502};
    const size_t fields[] = {1, 31, 503};
    for (size_t m : dimensions)
      for (size_t k : fields) {
        Input a(m, k), b(m, k);
        a.initialize(497); b.initialize(1000);
        Result c(m);
        gemm(a, b, c);
        for (size_t j = 0; j < m; ++j)
          for (size_t i = 0; i < m; ++i) {
            float expected = 0;
            for (size_t f = 0; f < k; ++f) {
              const float av = f % ((i + 497) % 499 + 1) == 0 ? 1.0f : 0.0f;
              const float bv = f % ((j + 1000) % 499 + 1) == 0 ? 1.0f : 0.0f;
              expected += av * bv;
            }
            require(c.at(i, j) == expected, "Dense float oracle mismatch.");
            ++tested;
          }
        // Check beta=0 and right reinitialization, including a stride wrap.
        b.initialize(498); gemm(a, b, c);
        check(a, b, c);
      }
    // Check every stride pair at the standard field size analytically.
    Input a(499, 90000), b(499, 90000);
    a.initialize(0); b.initialize(0);
    Result c(499); gemm(a, b, c);
    for (size_t j = 0; j < 499; ++j)
      for (size_t i = 0; i < 499; ++i) {
        const size_t period = std::lcm(i + 1, j + 1);
        require(c.at(i, j) == float(1 + 89999 / period), "Standard-field oracle mismatch.");
      }
    std::printf("Dense float oracle exact: %zu elements; standard-field analytical oracle exact: 249001 elements\n", tested);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Accuracy failure: %s\n", e.what()); return 1;
  }
}
