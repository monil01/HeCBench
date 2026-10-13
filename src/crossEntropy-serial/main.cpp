/* Copyright (c) 2021-2022 Intel Corporation
 * Licensed under the Apache License, Version 2.0; see NOTICE.
 */
#include "problem.h"
#include <chrono>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <cstdio>

int main(int argc, char **argv)
{
    if (argc != 2) { std::printf("Usage: %s <repeat>\n", argv[0]); return 1; }
    const int repeat = std::atoi(argv[1]);
    if (repeat <= 0) { std::fprintf(stderr, "ERROR: repeat must be positive\n"); return 1; }
#ifdef CROSS_ENTROPY_SMOKE_ONLY
    const int batch = 2, width = 7, height = 65;
#else
    const int batch = 128, width = 81, height = 8732;
#endif
    std::printf("Tensor size (BatchSize * Width * Height) = %d * %d * %d \n", batch, width, height);
    std::fflush(stdout);
    std::srand(1); // C's unseeded rand() sequence is specified to use seed 1.
    std::int64_t errors = 0;
    try {
        for (Precision precision : {FP16, FP32, FP64}) {
            std::printf("=========== Data type is FP%d ==========\n", precision == FP16 ? 16 : precision == FP32 ? 32 : 64);
            std::fflush(stdout);
            Problem problem;
            problem.precision = precision; problem.batch = batch; problem.width = width; problem.height = height;
            initialize(problem);
            const auto allocation_start = std::chrono::steady_clock::now();
            Output output;
            allocate_output(problem, output);
            std::vector<float> sums(positions(problem));
            const float allocation_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - allocation_start).count();
            double elapsed_ms = 0.;
            for (long long k = 0; k < 10LL + repeat; ++k) {
                const auto start = std::chrono::steady_clock::now();
                backward(problem, output, sums.data());
                const float ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                if (k >= 10) elapsed_ms += ms;
            }
            const auto verification_start = std::chrono::steady_clock::now();
            errors += verify(problem, output);
            const float verification_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - verification_start).count();
            std::cout << "Host working memory allocation time (ms) : " << allocation_ms / repeat << '\n';
            std::cout << "Average CPU kernel time (ms) : " << elapsed_ms / repeat << '\n';
            std::cout << "CPU serial time (ms) : " << verification_ms << '\n';
            const int scalar_bytes = precision == FP16 ? 2 : precision == FP32 ? 4 : 8;
            const double all_bytes = scalar_bytes * (predictions(problem) * 2.0 + positions(problem) * 3.0)
                                   + sizeof(std::int64_t) * (positions(problem) * 2.0);
            std::printf("BandWidth = %lf (GB / s)\n", all_bytes / (elapsed_ms / repeat / 1000.) / 1e9);
            std::printf("%s\n", errors == 0 ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    return errors == 0 ? 0 : 1;
}
