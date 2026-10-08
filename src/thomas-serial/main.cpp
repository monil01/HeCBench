#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include "ThomasMatrix.hpp"
#include "utils.hpp"

static void solve_seq(const double* l, const double* d, double* u, double* rhs,
                      int n, int systems) {
  for (int j = 0; j < systems; ++j) {
    int first = j * n;
    int last = first + n - 1;
    u[first] /= d[first];
    rhs[first] /= d[first];
    for (int i = first + 1; i < last; i++) {
      u[i] /= d[i] - l[i] * u[i - 1];
      rhs[i] = (rhs[i] - l[i] * rhs[i - 1]) / (d[i] - l[i] * u[i - 1]);
    }
    rhs[last] = (rhs[last] - l[last] * rhs[last - 1]) / (d[last] - l[last] * u[last - 1]);
    for (int i = last - 1; i >= first; i--) {
      rhs[i] -= u[i] * rhs[i + 1];
    }
  }
}

static void solve_interleaved(double* l, double* d, double* u, double* rhs,
                              int m, int systems) {
  for (int tid = 0; tid < systems; tid++) {
    int first = tid;
    int last = systems * (m - 1) + tid;
    u[first] /= d[first];
    rhs[first] /= d[first];
    for (int i = first + systems; i < last; i += systems) {
      u[i] /= d[i] - l[i] * u[i - systems];
      rhs[i] = (rhs[i] - l[i] * rhs[i - systems]) /
               (d[i] - l[i] * u[i - systems]);
    }
    rhs[last] = (rhs[last] - l[last] * rhs[last - systems]) /
                (d[last] - l[last] * u[last - systems]);
    for (int i = last - systems; i >= first; i -= systems) {
      rhs[i] -= u[i] * rhs[i + systems];
    }
  }
}

int main(int argc, char const* argv[]) {
  if (argc != 5) {
    std::cout << "Usage: %s [system size] [#systems] [thread block size] [repeat]" << std::endl;
    return 1;
  }
  const int m = std::atoi(argv[1]);
  const int systems = std::atoi(argv[2]);
  const int block_size = std::atoi(argv[3]);
  const int repeat = std::atoi(argv[4]);
  (void)block_size;
  const size_t matrix_size = (size_t)m * systems;
  const size_t bytes = matrix_size * sizeof(double);

  ThomasMatrix params = loadThomasMatrixSyn(m);
  double* u_seq = (double*)std::malloc(bytes);
  double* u_host = (double*)std::malloc(bytes);
  double* u_input = (double*)std::malloc(bytes);
  double* d_seq = (double*)std::malloc(bytes);
  double* d_host = (double*)std::malloc(bytes);
  double* d_input = (double*)std::malloc(bytes);
  double* l_seq = (double*)std::malloc(bytes);
  double* l_host = (double*)std::malloc(bytes);
  double* l_input = (double*)std::malloc(bytes);
  double* rhs_seq = (double*)std::malloc(bytes);
  double* rhs_host = (double*)std::malloc(bytes);
  double* rhs_input = (double*)std::malloc(bytes);
  double* rhs_seq_output = (double*)std::malloc(bytes);
  double* rhs_seq_interleave = (double*)std::malloc(bytes);
  if (!u_seq || !u_host || !u_input || !d_seq || !d_host || !d_input ||
      !l_seq || !l_host || !l_input || !rhs_seq || !rhs_host || !rhs_input ||
      !rhs_seq_output || !rhs_seq_interleave) return 1;

  for (int i = 0; i < systems; ++i) {
    for (int j = 0; j < m; ++j) {
      u_seq[i * m + j] = u_input[i * m + j] = params.a[j];
      d_seq[i * m + j] = d_input[i * m + j] = params.d[j];
      l_seq[i * m + j] = l_input[i * m + j] = params.b[j];
      rhs_seq[i * m + j] = rhs_input[i * m + j] = params.rhs[j];
    }
  }

  auto start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) solve_seq(l_seq, d_seq, u_seq, rhs_seq, m, systems);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average serial execution time: %f (ms)\n", (time * 1e-6f) / repeat);
  for (size_t i = 0; i < matrix_size; ++i) rhs_seq_output[i] = rhs_seq[i];

  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < systems; ++j) {
      u_host[i * systems + j] = u_input[j * m + i];
      l_host[i * systems + j] = l_input[j * m + i];
      d_host[i * systems + j] = d_input[j * m + i];
      rhs_host[i * systems + j] = rhs_input[j * m + i];
      rhs_seq_interleave[i * systems + j] = rhs_seq_output[j * m + i];
    }
  }

  start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) solve_interleaved(l_host, d_host, u_host, rhs_host, m, systems);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (ms)\n", (time * 1e-6f) / repeat);
  calcError(rhs_seq_interleave, rhs_host, (int)matrix_size);

  double max_error = 0.0;
  for (size_t i = 0; i < matrix_size; ++i) {
    double e = std::fabs(std::fabs(rhs_seq_interleave[i]) - std::fabs(rhs_host[i]));
    if (e > max_error) max_error = e;
  }
  std::printf("%s\n", max_error < 1e-9 ? "PASS" : "FAIL");

  std::free(params.a); std::free(params.b); std::free(params.d); std::free(params.rhs);
  std::free(u_seq); std::free(u_host); std::free(u_input);
  std::free(d_seq); std::free(d_host); std::free(d_input);
  std::free(l_seq); std::free(l_host); std::free(l_input);
  std::free(rhs_seq); std::free(rhs_host); std::free(rhs_input);
  std::free(rhs_seq_output); std::free(rhs_seq_interleave);
  return max_error < 1e-9 ? 0 : 1;
}
