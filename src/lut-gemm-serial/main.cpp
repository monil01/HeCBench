// LUT-GEMM, Copyright (c) 2024-present NAVER Cloud Corp. See LICENSE.
#include "problem.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>

int main(int argc, char **argv)
{
    if (argc != 3) {
        std::printf("Usage: %s <test case> <repeat>\nCase 0: K = 1024\nCase 1: K = 4096\nDefault: K = 12288\n", argv[0]);
        return 1;
    }
    const int option = std::atoi(argv[1]), repeat = std::atoi(argv[2]);
    if (repeat <= 0) { std::fprintf(stderr, "ERROR: repeat must be positive\n"); return 1; }
#ifdef LUT_GEMM_SMOKE_ONLY
    const int k = 128;
#else
    const int k = option == 0 ? 1024 : option == 1 ? 4096 : 12288;
#endif
    (void)option;
    std::printf("M = 1, N = %d, K = %d\n", k * 4, k); std::fflush(stdout);
    try {
        for (int bits : {8, 4, 3}) {
            std::printf("LUT-GEMM [INT%d, FP16, FP16]\t", bits); std::fflush(stdout);
            Problem p; p.k = k; p.n = k * 4; p.bits = bits; p.group_size = 128;
            initialize(p); dequantize(p);
            Quantized q; parse_weights(p, q);
            std::vector<Half> dense(p.n), output(p.n), expected(p.n);
            dense_baseline(p, dense.data());
            lut_matvec(q, p.input_half.data(), output.data());
            double error = 0.;
            for (int n = 0; n < p.n; ++n) error += std::abs(double(from_half(dense[n])) - from_half(output[n]));
            std::printf("mean Error: %lf\n", error / p.n);
            std::fflush(stdout);
            scalar_oracle(q, p.input_half.data(), expected.data());
            if (!equal_outputs(output.data(), expected.data(), p.n)) return 1;
            // Source has one real warmup followed by exactly repeat measured calls.
            lut_matvec(q, p.input_half.data(), output.data());
            double sum = 0., minimum = 1e300, maximum = 0.;
            for (int i = 0; i < repeat; ++i) {
                const auto start = std::chrono::steady_clock::now();
                lut_matvec(q, p.input_half.data(), output.data());
                const auto nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
                const double ms = nanoseconds * 1e-6f;
                sum += ms; minimum = std::min(minimum, ms); maximum = std::max(maximum, ms);
            }
            if (!equal_outputs(output.data(), expected.data(), p.n)) return 1;
            std::printf("latency min : %.5fms, max : %.5fms, avg:%.5f\n", minimum, maximum, sum / repeat);
            std::fflush(stdout);
        }
    } catch (const std::exception &error) { std::fprintf(stderr, "FAIL: %s\n", error.what()); return 1; }
    return 0;
}
