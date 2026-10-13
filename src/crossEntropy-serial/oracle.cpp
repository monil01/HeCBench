#include "problem.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

// Arithmetic binary16 decoder independent of the production bit conversion.
double oracle_half_value(std::uint16_t value)
{
    const int exponent = (value >> 10) & 31, fraction = value & 1023;
    double result;
    if (exponent == 31) result = fraction ? std::numeric_limits<double>::quiet_NaN() :
                                         std::numeric_limits<double>::infinity();
    else if (exponent == 0) result = std::ldexp(double(fraction), -24);
    else result = std::ldexp(double(1024 + fraction), exponent - 25);
    return (value & 0x8000) ? -result : result;
}

std::int64_t verify(const Problem &p, const Output &output, bool report, double *max_error)
{
    std::int64_t errors = 0;
    double largest = 0.;
    const std::size_t plane = std::size_t(p.width) * p.height;
    // Algebraic sparse reduction in double precision, independent of the three
    // production passes: q at target only, q*x_target, then dense correction.
    for (int b = 0; b < p.batch; ++b)
        for (int h = 0; h < p.height; ++h) {
            const std::size_t j = std::size_t(b) * p.height + h;
            const std::size_t selected = std::size_t(b) * plane + p.target[j] * p.height + h;
            double g, negative, weight, x;
            if (p.precision == FP16) {
                g = oracle_half_value(p.hg[j]); negative = oracle_half_value(p.hn[j]);
                weight = oracle_half_value(p.hw[j]); x = oracle_half_value(p.hp[selected]);
            } else if (p.precision == FP32) {
                g = p.fg[j]; negative = p.fn[j]; weight = p.fw[j]; x = p.fp[selected];
            } else {
                g = p.dg[j]; negative = p.dn[j]; weight = p.dw[j]; x = p.dp[selected];
            }
            const double q = -(g + (p.mask[j] ? negative : 0.)) * weight;
            const double sum = q * x;
            for (int c = 0; c < p.width; ++c) {
                const std::size_t i = std::size_t(b) * plane + std::size_t(c) * p.height + h;
                double prediction, actual;
                if (p.precision == FP16) {
                    prediction = oracle_half_value(p.hp[i]); actual = oracle_half_value(output.half[i]);
                } else if (p.precision == FP32) {
                    prediction = p.fp[i]; actual = output.single[i];
                } else { prediction = p.dp[i]; actual = output.real[i]; }
                const double expected = (c == p.target[j] ? q : 0.) - std::exp(prediction) * sum;
                const double gap = std::abs(actual - expected);
                largest = std::max(largest, gap);
                if (!std::isfinite(actual) || !std::isfinite(expected) || gap > 4e-3) {
                    ++errors;
                    if (report && errors < 10)
                        std::cout << "Error, output not equal, i=" << i << ", cpu_result = " << expected
                                  << ", serial_result = " << actual << ", gap = " << expected - actual << '\n';
                }
            }
        }
    if (max_error) *max_error = largest;
    return errors;
}
