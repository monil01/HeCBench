#include "shared.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

static std::uint64_t oracle_next(std::uint64_t state)
{
    // Independent shift-and-add modular multiplication, not native LCG multiply.
    const std::uint64_t mask = 9223372036854775807ULL;
    const std::uint64_t multiplier = 2806196910506780709ULL;
    std::uint64_t sum = 0;
    for (unsigned bit = 0; bit < 63; ++bit) {
        if ((multiplier >> bit) & 1) sum = (sum + state) & mask;
        state = (state << 1) & mask;
    }
    return (sum + 1) & mask;
}

static bool rng_check()
{
    std::uint64_t actual = 123, expected = 123;
    for (int i = 0; i < 256; ++i) {
        expected = oracle_next(expected);
        const double value = lcg_random_double(actual);
        if (actual != expected || value != double(expected) / 9223372036854775808.) return false;
    }
    std::vector<Pixel> image(64);
    initialize(image.data(), image.size());
    expected = 123;
    for (const Pixel &pixel : image) {
        expected = oracle_next(expected); const auto x = static_cast<unsigned char>(256 * (double(expected) / 9223372036854775808.));
        expected = oracle_next(expected); const auto y = static_cast<unsigned char>(256 * (double(expected) / 9223372036854775808.));
        expected = oracle_next(expected); const auto z = static_cast<unsigned char>(256 * (double(expected) / 9223372036854775808.));
        if (pixel.x != x || pixel.y != y || pixel.z != z) return false;
    }
    return true;
}

int main()
{
    if (!rng_check()) { std::puts("FAIL: independent LCG"); return 1; }
    const unsigned shapes[][4] = {
        {1, 1, 1, 1}, {2, 2, 1, 1}, {3, 5, 2, 3}, {7, 9, 3, 4},
        {31, 17, 8, 6}, {64, 48, 13, 9}, {32, 32, 1, 1}, {16, 12, 4, 3},
        {9, 3, 1, 1}, {2, 2, 5, 7}, {16, 16, 16, 16}, {5, 7, 9, 11}
    };
    int cases = 0, largest = 0;
    std::uint64_t channels = 0;
    for (const auto &shape : shapes) {
        Params p = {};
        p.iWidth = shape[0]; p.iHeight = shape[1]; p.oWidth = shape[2]; p.oHeight = shape[3]; p.repeat = 1;
        p.pWidth = p.iWidth / float(p.oWidth); p.pHeight = p.iHeight / float(p.oHeight);
        std::vector<Pixel> input(std::size_t(p.iWidth) * p.iHeight);
        std::vector<Pixel> guidance(std::size_t(p.oWidth) * p.oHeight), output(guidance.size()), expected(guidance.size());
        for (int pattern = 0; pattern < 4; ++pattern) {
            initialize(input.data(), input.size());
            for (std::size_t i = 0; i < input.size(); ++i) {
                if (pattern == 1) input[i] = {0, 0, 0};
                else if (pattern == 2) input[i] = {17, 91, 203};
                else if (pattern == 3) {
                    const unsigned char channel = ((i % p.iWidth + i / p.iWidth) % 2) ? 255 : 0;
                    input[i] = {channel, channel, channel};
                }
            }
            for (float lambda : {0.f, .5f, 1.f, 2.f}) {
                p.lambda = lambda;
                downsample(p, input.data(), guidance.data(), output.data());
                oracle(p, input.data(), expected.data());
                const Comparison comparison = compare(output.data(), expected.data(), output.size());
                largest = std::max(largest, comparison.max_difference);
                if (comparison.max_difference > 1) {
                    std::printf("FAIL: %ux%u -> %ux%u, pattern=%d lambda=%g maxdiff=%d\n",
                                p.iWidth, p.iHeight, p.oWidth, p.oHeight, pattern, lambda, comparison.max_difference);
                    return 2;
                }
                if (lambda == 0.f && compare(output.data(), guidance.data(), output.size()).mismatches) return 3;
                if (pattern == 1) {
                    for (const Pixel &pixel : output) if (pixel.x || pixel.y || pixel.z) return 4;
                }
                // Integer patch extents give exact analytic constant colors, including
                // zero-distance fallback for positive lambda.
                if (pattern == 2 && p.iWidth % p.oWidth == 0 && p.iHeight % p.oHeight == 0)
                    for (const Pixel &pixel : output)
                        if (pixel.x != 17 || pixel.y != 91 || pixel.z != 203) return 5;
                ++cases; channels += output.size() * 3;
            }
        }
    }
    // Verify the comparison rejects materially changed RGB outputs.
    const Pixel expected = {17, 91, 203}, corrupted = {21, 91, 203};
    if (compare(&corrupted, &expected, 1).max_difference != 4) return 6;
    // Negative lambda is accepted where finite; singular 0^negative must fail
    // explicitly rather than invoking undefined float-to-byte conversion.
    Params singular = {1, 1, 1, 1, 1.f, 1.f, -1.f, 1};
    Pixel black = {0, 0, 0}, guidance, output;
    bool rejected = false;
    try { downsample(singular, &black, &guidance, &output); }
    catch (const std::exception &) { rejected = true; }
    if (!rejected) return 7;
    std::printf("PASS: %d independent geometric-oracle cases, %llu channels, maximum byte difference %d\n",
                cases, static_cast<unsigned long long>(channels), largest);
    std::puts("PASS: shift/add LCG oracle, exact constant/black/lambda-zero properties, output corruption and singular-input rejection");
    return 0;
}
