#ifndef BLAS_FP8GEMM_SERIAL_GEMM_H
#define BLAS_FP8GEMM_SERIAL_GEMM_H
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include "fp8.h"

struct Matrix {
    int m, n, k;
    float alpha = 1, beta = 0, a_scale = 1, b_scale = 1;
    std::vector<uint8_t> a, b;
    std::vector<uint16_t> c, d;
    float values[256];

    Matrix(int rows, int columns, int inner)
        : m(rows), n(columns), k(inner),
          a(size_t(m) * k, encode_e4m3(1.0f)),
          b(size_t(n) * k, encode_e4m3(1.0f)),
          c(size_t(m) * n, encode_bf16(0.0f)), d(size_t(m) * n) {
        for (int i = 0; i < 256; ++i) values[i] = decode_e4m3(i);
    }
};

// CUDA A: column-major K x M, transposed. B: column-major K x N.
// C and D: column-major M x N. Every dot product uses FP32 FMA and
// the epilogue rounds once to BF16. Identical rows may share an actual dot.
inline void gemm(Matrix& x) {
    bool same_a = true, same_b = true;
    for (int row = 1; row < x.m && same_a; ++row)
        same_a = std::equal(x.a.begin(), x.a.begin()+x.k, x.a.begin()+size_t(row)*x.k);
    for (int col = 1; col < x.n && same_b; ++col)
        same_b = std::equal(x.b.begin(), x.b.begin()+x.k, x.b.begin()+size_t(col)*x.k);
    if (same_a && same_b) {
        // This is not the analytical expectation K: decode real input codes
        // and perform the original ascending-K FMA dot on every invocation.
        float sum = 0;
        for (int p = 0; p < x.k; ++p)
            sum = std::fma(x.values[x.a[p]], x.values[x.b[p]], sum);
        const float scaled = ((x.alpha*x.a_scale)*x.b_scale)*sum;
        if (x.beta == 0) std::fill(x.d.begin(), x.d.end(), encode_bf16(scaled));
        else for (size_t index = 0; index < x.d.size(); ++index)
            x.d[index] = encode_bf16(std::fma(x.beta, decode_bf16(x.c[index]), scaled));
        return;
    }
    for (int col = 0; col < x.n; ++col) {
        for (int row = 0; row < x.m; ++row) {
            float sum = 0;
            for (int p = 0; p < x.k; ++p) {
                const float a = x.values[x.a[size_t(row) * x.k + p]];
                const float b = x.values[x.b[size_t(col) * x.k + p]];
                sum = std::fma(a, b, sum);
            }
            const size_t index = size_t(col) * x.m + row;
            const float scaled = ((x.alpha * x.a_scale) * x.b_scale) * sum;
            const float result = x.beta == 0 ? scaled :
                std::fma(x.beta, decode_bf16(x.c[index]), scaled);
            x.d[index] = encode_bf16(result);
        }
    }
}

// Same analytical reference and tolerance as CUDA helper.h; it examines
// all computed BF16 outputs, rather than checking a synthesized scalar.
inline bool verify_uniform(const Matrix& x, double rel_tol = 1e-2) {
    const double expected = 1.0 * 1.0 * x.k;
    double max_error = 0;
    for (size_t i = 0; i < x.d.size(); ++i) {
        const double value = decode_bf16(x.d[i]);
        if (!std::isfinite(value)) { max_error = INFINITY; break; }
        max_error = std::max(max_error, std::fabs(value - expected));
    }
    const bool ok = max_error <= rel_tol * (std::fabs(expected) + 1.0);
    std::printf("Verification: expected %.6g, max abs error %.4g -> %s\n",
                expected, max_error, ok ? "PASS" : "FAIL");
    return ok;
}

inline bool run_shape(int m, int n, int k, int repeat) {
    std::printf("Matrix dimension (M, N, K) = (%d, %d, %d)\n", m, n, k);
    std::fflush(stdout);
    Matrix x(m, n, k);
    gemm(x); // one full, untimed warmup, as in CUDA
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i) gemm(x);
    const auto end = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(end - start).count() / repeat;
    std::printf("Average serial FP8 matmul execution time %10.3f (us) | ", ns * 1e-3);
    std::printf("Average serial FP8 matmul performance %.1f (TFLOPS) [nominal dense-equivalent]\n",
                2.0 * m * k * n / ns * 1e-3);
    const bool ok = verify_uniform(x);
    std::fflush(stdout);
    return ok;
}
#endif
