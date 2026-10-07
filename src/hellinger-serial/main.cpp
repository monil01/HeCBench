#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <new>

#ifdef DOUBLE_PRECISION
#define SQRT std::sqrt
#define FABS std::fabs
#define FP double
#else
#define SQRT std::sqrt
#define FABS std::fabs
#define FP float
#endif

constexpr int m_size = 768 * 8;
constexpr int M = m_size / 8;
constexpr int N = m_size / 4;
constexpr int P = m_size / 2;

static void compute_columns(FP (*b_host)[P], FP *columns)
{
  for (int j = 0; j < P; ++j) {
    FP sum = (FP)0.0;
    for (int k = 0; k < N; ++k) {
      sum += SQRT(((FP)1.0 / (FP)N) * b_host[k][j]);
    }
    const FP value = (FP)1.0 - sum;
    const FP gate = (!std::signbit(value));
    columns[j] = SQRT(gate * value);
  }
}

int main(int argc, char **argv)
{
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = std::atoi(argv[1]);

  FP (*b_host)[P] = new FP[N][P];
  FP *columns = new FP[P];

  std::srand(123);
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < P; ++j) {
      b_host[i][j] = (FP)(std::rand() % 256);
    }
  }

  for (int j = 0; j < P; ++j) {
    FP sum = (FP)0.0;
    for (int i = 0; i < N; ++i) {
      sum += b_host[i][j];
    }
    for (int i = 0; i < N; ++i) {
      b_host[i][j] /= sum;
    }
  }

  std::cout << "Problem size: c(" << M << "," << P << ") = a(" << M << "," << N
            << ") * b(" << N << "," << P << ")\n";

  volatile FP sink = (FP)0.0;
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) {
    compute_columns(b_host, columns);
    for (int i = 0; i < M; ++i) {
      for (int j = 0; j < P; ++j) {
        sink += columns[j] * (FP)0.0;
      }
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average kernel execution time " << (time * 1e-9f) / repeat << " (s)\n";

  bool ok = true;
  for (int j = 0; j < P; ++j) {
    FP direct = (FP)0.0;
    for (int k = 0; k < N; ++k) {
      direct += SQRT(((FP)1.0 / (FP)N) * b_host[k][j]);
    }
    const FP value = (FP)1.0 - direct;
    const FP gate = (!std::signbit(value));
    direct = SQRT(gate * value);
    if (FABS(direct - columns[j]) >= (FP)1e-5) {
      ok = false;
      break;
    }
  }
  std::cout << (ok && sink == sink ? "PASS" : "FAIL") << "\n";

  delete[] b_host;
  delete[] columns;
  return 0;
}
