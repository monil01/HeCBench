// Serial reference derived from sparkler-cuda (BSD-2-Clause; see LICENSE).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

static size_t stride(size_t row) { return 1 + row % 499; }
static size_t product(size_t a, size_t b) {
  if (b && a > std::numeric_limits<size_t>::max() / b)
    throw std::runtime_error("matrix size overflow");
  return a * b;
}
static void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
// Logical input rows repeat every 499 rows. Store each distinct row once,
// with all fields explicitly initialized as in set_input_matrix_kernel.
struct Input {
  size_t rows, fields, base;
  std::vector<float> data;
  Input(size_t m, size_t k) : rows(std::min(m, size_t(499))), fields(k),
    base(0), data(product(rows, k), 0.0f) {}
  void initialize(size_t offset) {
    base = offset;
    for (size_t r = 0; r < rows; ++r)
      for (size_t f = 0; f < fields; ++f)
        data[r * fields + f] = f % stride(r + base) ? 0.0f : 1.0f;
  }
};
struct Result {
  size_t m, leading;
  std::vector<float> data;
  explicit Result(size_t n) : m(n), leading((n + 7) / 8 * 8),
    data(product(leading, leading), 0.0f) {}
  float& at(size_t r, size_t c) { return data[r + leading * c]; }
};
static void gemm(const Input& left, const Input& right, Result& out) {
  // Compute dot products from actual float input values, in field order.
  // Skip left zero products (adding +0 cannot affect these nonnegative sums).
  // Reuse identical rows only within this GEMM; beta=0 overwrites every result.
  std::vector<float> dots(product(left.rows, right.rows));
  for (size_t c = 0; c < right.rows; ++c)
    for (size_t r = 0; r < left.rows; ++r) {
      float sum = 0.0f;
      const size_t step = stride(r + left.base);
      for (size_t f = 0; f < left.fields;) {
        sum += left.data[r * left.fields + f] * right.data[c * right.fields + f];
        if (left.fields - f <= step) break;
        f += step;
      }
      dots[r + left.rows * c] = sum;
    }
  for (size_t c = 0; c < out.m; ++c)
    for (size_t r = 0; r < out.m; ++r)
      out.at(r, c) = dots[r % left.rows + left.rows * (c % right.rows)];
}
static void check(const Input& left, const Input& right, Result& out) {
  for (size_t c = 0; c < out.m; c += 89)
    for (size_t r = 0; r < out.m; r += 113) {
      const size_t a = stride(r + left.base), b = stride(c + right.base);
      const size_t lcm = a / std::gcd(a, b) * b;
      require(out.at(r, c) == 1 + (left.fields - 1) / lcm,
              "Error in computed result.");
    }
}
static size_t parse_number(const char* s) {
  require(s && *s && *s != '-', "Invalid numeric argument.");
  errno = 0;
  char* end = nullptr;
  unsigned long long v = std::strtoull(s, &end, 10);
  require(!errno && end != s && !*end && v <= std::numeric_limits<size_t>::max(),
          "Invalid numeric argument.");
  return size_t(v);
}
static int run(size_t nv, size_t nf, int iterations, int processes) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  const size_t m = product(2, (nv + processes - 1) / processes);
  const int steps = (processes + 2) / 2;
  double flops = 0;
  long long gemm_ns = 0;
  size_t hash = 0;
  std::printf("num_vector %zu num_field %zu num_iterations %i num_proc %i\n",
              nv, nf, iterations, processes);
  // Execute the reference MPI partitions sequentially. Integer reductions
  // become ordinary additions; no process/thread runtime is needed.
  for (int rank = 0; rank < processes; ++rank) {
    const size_t base = nv * rank / processes;
    const size_t local = nv * (rank + 1) / processes - base;
    const int active_steps = processes % 2 == 0 && rank >= processes / 2 ? steps - 1 : steps;
    Input left(m, nf), right(m, nf);
    Result out(m);
    left.initialize(base);
    for (int iteration = 1; iteration <= iterations; ++iteration)
      for (int step = 1; step <= steps; ++step) {
        const bool print = rank == 0 && (!(iteration & (iteration - 1)) ||
                           iteration % 256 == 0 || iteration == iterations);
        if (print) {
          const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
          std::printf("Iteration %i of %i, step %i of %i, elapsed sec %.3f: setup...",
                      iteration, iterations, step, steps, elapsed);
          std::fflush(stdout);
        }
        const int rank_right = (rank + step - 1) % processes;
        const size_t base_right = nv * rank_right / processes;
        const size_t local_right = nv * (rank_right + 1) / processes - base_right;
        const bool active = step <= active_steps;
        if (active) right.initialize(base_right);
        if (print) { std::printf(" GEMM..."); std::fflush(stdout); }
        const auto t1 = Clock::now();
        if (active) {
          gemm(left, right, out);
          flops += 2.0 * m * m * nf;
        }
        gemm_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t1).count();
        if (print) { std::printf(" check..."); std::fflush(stdout); }
        if (active) {
          check(left, right, out);
          for (size_t c = 0; c < local_right; ++c)
            for (size_t r = 0; r < local; ++r) {
              if (step == 1 && r >= c) continue;
              const size_t value = size_t(out.at(r, c));
              hash += 1 + (value * (r + base) * (c + base_right)) % (size_t(1) << 40);
            }
        }
        if (print) { std::printf("\n"); std::fflush(stdout); }
      }
  }
  const double total = std::chrono::duration<double>(Clock::now() - start).count();
  std::printf("TFLOPS %.3f\nGEMM time %.3f (s)\nGEMM TFLOPS/s %.3f\nTotal time %.3f (s)\nhash %zu\n",
              flops / 1e12, gemm_ns * 1e-9, gemm_ns ? flops * 1e-3 / gemm_ns : 0.0, total, hash);
  return 0;
}
int main(int argc, char** argv) {
  try {
    size_t nv = 0, nf = 0;
    int iterations = 1, processes = 4;
    for (int i = 1; i < argc; ++i) {
      const char* option = argv[i];
      require(i + 1 < argc, "Missing option value.");
      const size_t value = parse_number(argv[++i]);
      if (!std::strcmp(option, "--num_vector")) nv = value;
      else if (!std::strcmp(option, "--num_field")) nf = value;
      else if (!std::strcmp(option, "--num_iterations")) {
        require(value <= INT_MAX - 1, "Iteration count too large."); iterations = int(value);
      } else if (!std::strcmp(option, "--serial_partitions")) {
        require(value <= INT_MAX / 2, "Partition count too large."); processes = int(value);
      } else require(false, "Unknown option.");
    }
    require(nv >= 2 && nf >= 1 && iterations >= 1 && processes >= 1, "Invalid problem size.");
    require(nv <= (std::numeric_limits<size_t>::max() - size_t(processes)) / size_t(processes),
            "Vector count overflow.");
    return run(nv, nf, iterations, processes);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Assertion error: %s\n", e.what());
    return EXIT_FAILURE;
  }
}
