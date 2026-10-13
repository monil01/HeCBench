// Copyright (c) 2016 Nicolas Weber and Sandra C. Amend / GCC / TU-Darmstadt.
// All rights reserved. BSD 3-Clause license; see LICENSE.
#include "shared.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

int main(int argc, char **argv)
{
    if (argc != 5) {
        std::printf("Usage: %s <output image width> <output image height> <lambda> <repeat>\n", argv[0]);
        return 1;
    }
    const int width = std::atoi(argv[1]), height = std::atoi(argv[2]), repeat = std::atoi(argv[4]);
    Params p = {};
    p.lambda = static_cast<float>(std::atof(argv[3]));
    if (width == 0 && height == 0) { std::puts("only one dimension (width or height) can be 0!"); return 1; }
    if (width < 0 || height < 0 || repeat <= 0 || !std::isfinite(p.lambda)) {
        std::fprintf(stderr, "ERROR: invalid dimensions, repeat or nonfinite lambda\n"); return 1;
    }
    p.oWidth = width; p.oHeight = height; p.repeat = repeat;
#ifdef DPID_SMOKE_ONLY
    p.iWidth = 64; p.iHeight = 48;
#else
    p.iWidth = 8192; p.iHeight = 8192;
#endif
    if (p.oWidth == 0) p.oWidth = std::round((p.oHeight / double(p.iHeight)) * p.iWidth);
    if (p.oHeight == 0) p.oHeight = std::round((p.oWidth / double(p.iWidth)) * p.iHeight);
    if (!p.oWidth || !p.oHeight) { std::fprintf(stderr, "ERROR: inferred dimension is zero\n"); return 1; }
    p.pWidth = p.iWidth / float(p.oWidth); p.pHeight = p.iHeight / float(p.oHeight);
    try {
        const std::size_t input_count = std::size_t(p.iWidth) * p.iHeight;
        const std::size_t output_count = std::size_t(p.oWidth) * p.oHeight;
        std::vector<Pixel> input(input_count), output(output_count), guidance(output_count), expected(output_count);
        initialize(input.data(), input_count);
        const auto start = std::chrono::steady_clock::now();
        for (std::uint32_t i = 0; i < p.repeat; ++i)
            downsample(p, input.data(), guidance.data(), output.data());
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
        std::printf("Average kernel execution time %f (s)\n", (elapsed * 1e-9f) / p.repeat);
        std::fflush(stdout);
        oracle(p, input.data(), expected.data());
        const Comparison result = compare(output.data(), expected.data(), output_count);
        if (result.mismatches == 0) std::puts("Verification PASS: serial matches independent reference exactly.");
        else {
            std::printf("Verification: %llu / %llu pixels differ (%.2f%%), max channel diff = %d\n",
                        static_cast<unsigned long long>(result.mismatches), static_cast<unsigned long long>(output_count),
                        100. * result.mismatches / output_count, result.max_difference);
            if (result.max_difference <= 1) std::puts("  -> within rounding tolerance (maxDiff<=1, likely OK)");
            else std::puts("  -> WARNING: differences exceed rounding tolerance");
        }
        return result.max_difference <= 1 ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what()); return 1;
    }
}
