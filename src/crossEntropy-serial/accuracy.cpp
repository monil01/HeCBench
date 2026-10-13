#include "problem.h"
#include "half.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

static bool check_half()
{
    for (unsigned bits = 0; bits < 65536; ++bits) {
        const auto value = static_cast<std::uint16_t>(bits);
        const double expected = oracle_half_value(value);
        const float decoded = half_to_float(value);
        if (std::isnan(expected)) { if (!std::isnan(decoded)) return false; }
        else {
            if (decoded != expected || std::signbit(decoded) != std::signbit(expected)) return false;
            if (half_from_float(decoded) != value || half_from_double(expected) != value) return false;
        }
    }
    for (unsigned bits = 0; bits < 0x7bff; ++bits) {
        const double low = oracle_half_value(bits), high = oracle_half_value(bits + 1);
        const double midpoint = (low + high) / 2.;
        const unsigned nearest_even = (bits & 1) ? bits + 1 : bits;
        if (half_from_double(midpoint) != nearest_even ||
            half_from_float(static_cast<float>(midpoint)) != nearest_even ||
            half_from_double(-midpoint) != (nearest_even | 0x8000) ||
            half_from_double(std::nextafter(midpoint, low)) != bits ||
            half_from_double(std::nextafter(midpoint, high)) != bits + 1 ||
            half_from_float(std::nextafter(static_cast<float>(midpoint), static_cast<float>(low))) != bits ||
            half_from_float(std::nextafter(static_cast<float>(midpoint), static_cast<float>(high))) != bits + 1)
            return false;
    }
    return half_from_double(65520.) == 0x7c00 &&
           half_from_double(std::nextafter(65520., 0.)) == 0x7bff &&
           half_from_float(65520.f) == 0x7c00;
}

static bool generator_check()
{
    Problem p;
    p.precision = FP32; p.batch = 1; p.width = 3; p.height = 2;
    std::srand(1); initialize(p);
    std::srand(1);
    for (float x : p.fp) if (x != static_cast<float>(std::rand() / double(RAND_MAX))) return false;
    for (float x : p.fg) if (x != static_cast<float>(std::rand() / double(RAND_MAX))) return false;
    for (float x : p.fn) if (x != static_cast<float>(std::rand() / double(RAND_MAX))) return false;
    for (float x : p.fw) if (x != static_cast<float>(std::rand() / double(RAND_MAX))) return false;
    for (auto x : p.target) if (x != std::rand() % 2) return false;
    for (auto x : p.mask) { std::rand(); if (x != 0) return false; }
    return true;
}

static void analytic_inputs(Problem &p, bool zero_weight)
{
    std::fill(p.target.begin(), p.target.end(), p.width - 1);
    std::fill(p.mask.begin(), p.mask.end(), 1);
    if (p.precision == FP16) {
        std::fill(p.hp.begin(), p.hp.end(), 0);
        std::fill(p.hg.begin(), p.hg.end(), half_from_float(.25f));
        std::fill(p.hn.begin(), p.hn.end(), half_from_float(.5f));
        std::fill(p.hw.begin(), p.hw.end(), half_from_float(zero_weight ? 0.f : .75f));
    } else if (p.precision == FP32) {
        std::fill(p.fp.begin(), p.fp.end(), 0.f);
        std::fill(p.fg.begin(), p.fg.end(), .25f);
        std::fill(p.fn.begin(), p.fn.end(), .5f);
        std::fill(p.fw.begin(), p.fw.end(), zero_weight ? 0.f : .75f);
    } else {
        std::fill(p.dp.begin(), p.dp.end(), 0.);
        std::fill(p.dg.begin(), p.dg.end(), .25);
        std::fill(p.dn.begin(), p.dn.end(), .5);
        std::fill(p.dw.begin(), p.dw.end(), zero_weight ? 0. : .75);
    }
}

int main()
{
    if (!check_half()) { std::puts("FAIL: binary16 conversion"); return 1; }
    if (!generator_check()) { std::puts("FAIL: source generator order"); return 2; }
    std::srand(1);
    const int shapes[][3] = {{1, 2, 1}, {2, 3, 63}, {2, 5, 64}, {2, 7, 65}, {3, 81, 17}, {1, 81, 129}};
    int cases = 0;
    std::size_t elements = 0;
    double largest[3] = {0., 0., 0.};
    for (Precision precision : {FP16, FP32, FP64}) {
        for (const auto &shape : shapes) {
            Problem p;
            p.precision = precision; p.batch = shape[0]; p.width = shape[1]; p.height = shape[2];
            initialize(p);
            Output output; allocate_output(p, output);
            std::vector<float> sums(positions(p));
            for (int mode = 0; mode < 4; ++mode) {
                if (mode == 1) {
                    for (std::size_t j = 0; j < positions(p); ++j) {
                        p.target[j] = j % p.width;
                        p.mask[j] = j % 3 == 0 ? 0 : j % 3 == 1 ? 1 : 7;
                    }
                } else if (mode >= 2) analytic_inputs(p, mode == 3);
                backward(p, output, sums.data());
                double gap;
                if (verify(p, output, true, &gap)) { std::puts("FAIL: independent oracle"); return 3; }
                largest[precision] = std::max(largest[precision], gap);
                if (mode >= 2) {
                    // With every prediction zero, dense correction is exactly zero.
                    for (std::size_t i = 0; i < predictions(p); ++i) {
                        const int c = (i / p.height) % p.width;
                        const double expected = mode == 2 && c == p.width - 1 ? -.5625 : 0.;
                        const double actual = precision == FP16 ? oracle_half_value(output.half[i]) :
                                              precision == FP32 ? output.single[i] : output.real[i];
                        if (actual != expected) return 4;
                    }
                }
                ++cases; elements += predictions(p);
            }
            if (precision == FP16) output.half[0] = half_from_float(1.f);
            else if (precision == FP32) output.single[0] = 1.f;
            else output.real[0] = 1.;
            if (!verify(p, output, false)) return 5;
            if (precision == FP16) output.half[0] = 0x7e00;
            else if (precision == FP32) output.single[0] = std::numeric_limits<float>::quiet_NaN();
            else output.real[0] = std::numeric_limits<double>::quiet_NaN();
            if (!verify(p, output, false)) return 6;
        }
    }
    // Assert the source's intentionally mixed FP64/float reduction, not all-double math.
    Problem p;
    p.precision = FP64; p.batch = 1; p.width = 2; p.height = 1;
    p.dp = {.9, .123456789012}; p.dg = {.3}; p.dn = {.2}; p.dw = {.7};
    p.target = {0}; p.mask = {0};
    Output output; allocate_output(p, output);
    float sum;
    backward(p, output, &sum);
    const double q = -.3 * .7;
    const float expected_sum = q * .9;
    if (sum != expected_sum || output.real[0] != q - std::exp(.9) * expected_sum ||
        output.real[1] != -std::exp(.123456789012) * expected_sum) return 7;
    std::printf("PASS: %d independent tensor cases, %zu gradient elements; max gaps FP16=%.9g FP32=%.9g FP64=%.9g\n",
                cases, elements, largest[0], largest[1], largest[2]);
    std::puts("PASS: all 65536 binary16 encodings, 31743 midpoint/adjacent rounding cases, source RNG order, analytic outputs, corruption/NaN rejection and mixed FP64 reduction");
    return 0;
}
