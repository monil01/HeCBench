// Exact integer oracle independent of both FP32 GEMM implementations.
#define main benchmark_main
#include "main.cpp"
#undef main

static bool test(int impl, uint32_t m, uint32_t n, uint32_t k, bool patterned) {
    std::vector<fp16_value> a(size_t(m) * k), b(size_t(n) * k);
    std::vector<float> c(size_t(m) * n);
    if (patterned) {
        fill_half(a, m, k); fill_half(b, k, n); fill_float(c, m, n);
    } else {
        for (size_t p = 0; p < a.size(); ++p) a[p] = int((p * 7 + p / k) % 19) - 9;
        for (size_t p = 0; p < b.size(); ++p) b[p] = int((p * 3 + p / k) % 17) - 8;
        for (size_t p = 0; p < c.size(); ++p) c[p] = int(p % 11) - 5;
    }
    std::vector<float> d(c.size(), std::numeric_limits<float>::quiet_NaN());
    gemm(impl, m, n, k, a.data(), b.data(), c.data(), d.data(), 0.5f, 2.0f);
    for (uint32_t i = 0; i < m; ++i)
        for (uint32_t j = 0; j < n; ++j) {
            const size_t p = size_t(i) * n + j;
            if (impl == 1 && (i >= m / 64 * 64 || j >= n / 64 * 64)) {
                if (!std::isnan(d[p])) return false;
                continue;
            }
            int64_t exact_sum = 0;
            for (uint32_t h = 0; h < k; ++h)
                exact_sum += int64_t(a[size_t(i) * k + h]) * b[size_t(j) * k + h];
            const double expected = 0.5 * exact_sum + 2.0 * c[p];
            if (d[p] != expected) {
                std::cerr << "Mismatch impl=" << impl << " at " << i << ',' << j << '\n';
                return false;
            }
        }
    return true;
}

int main() {
    for (bool pattern : {false, true}) {
        if (!test(0, 16, 32, 16, pattern) || !test(0, 32, 48, 80, pattern) ||
            !test(1, 64, 128, 16, pattern) || !test(1, 128, 192, 80, pattern) ||
            !test(1, 80, 96, 32, pattern) ||
            !test(0, 16, 16, 8192, pattern) ||
            !test(1, 64, 64, 8192, pattern)) return 1;
    }
    std::cout << "PASSED exact integer oracle: both implementations, rectangular matrices, "
                 "K through 8192, column-major B, deterministic and varied inputs, edge NaNs\n";
}
