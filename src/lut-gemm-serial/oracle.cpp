#include "problem.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

double oracle_value(Half bits)
{
    const int exponent = (bits >> 10) & 31, fraction = bits & 1023;
    double value = exponent == 31 ? (fraction ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity()) :
                   exponent == 0 ? std::ldexp(double(fraction), -24) : std::ldexp(double(fraction + 1024), exponent - 25);
    return (bits & 0x8000) ? -value : value;
}
static unsigned round_even(double value)
{
    const unsigned floor = static_cast<unsigned>(std::floor(value));
    const double fraction = value - floor;
    return floor + (fraction > .5 || (fraction == .5 && (floor & 1)));
}
Half oracle_round(double value)
{
    const unsigned sign = std::signbit(value) ? 0x8000 : 0;
    const double x = std::abs(value);
    if (std::isnan(x)) return sign | 0x7e00;
    if (x >= 65520.) return sign | 0x7c00;
    if (x < std::ldexp(1., -14)) return sign | round_even(std::ldexp(x, 24));
    int exponent; std::frexp(x, &exponent);
    unsigned mantissa = round_even(std::ldexp(x, 11 - exponent));
    if (mantissa == 2048) { mantissa = 1024; ++exponent; }
    return sign | ((exponent + 14) << 10) | (mantissa - 1024);
}
void scalar_oracle(const Quantized &q, const Half *input, Half *output)
{
    // Decode only requested octet masks. Memoization avoids repeated scalar
    // reconstruction, but there is no production LUT builder or half arithmetic.
    const int tile = q.bias.empty() ? 64 : 32, prefix = tile == 32 ? 6 : 5;
    std::fill(output, output + q.n, Half(0));
    for (int start = 0; start < q.k; start += tile) {
        Half memo[8][256] = {};
        bool known[8][256] = {};
        for (int n = 0; n < q.n; ++n) {
            double total = 0.;
            const int group = start / q.group_size;
            for (int b = q.bias.empty() ? 0 : -1; b < q.bits; ++b) {
                double dot = 0.;
                for (int octet = 0; octet < tile / 8; ++octet) {
                    const unsigned word = b < 0 ? 0xffffffffu :
                        q.packed[(std::size_t(start / 32 + octet / 4) * q.bits + b) * q.n + n];
                    const unsigned mask = (word >> ((octet % 4) * 8)) & 255;
                    if (!known[octet][mask]) {
                        double value = 0.;
                        for (int bit = 0; bit < 8; ++bit) {
                            const double term = oracle_value(input[start + octet * 8 + bit]) *
                                ((bit < prefix && (mask & (1 << bit))) ? 1. : -1.);
                            // First term has no added zero in the original expression.
                            value = bit == 0 ? term : oracle_value(oracle_round(value + term));
                        }
                        for (int bit = prefix; bit < 8; ++bit)
                            if (mask & (1 << bit)) {
                                const double increment = oracle_value(oracle_round(2. * oracle_value(input[start + octet * 8 + bit])));
                                value = oracle_value(oracle_round(value + increment));
                            }
                        memo[octet][mask] = oracle_round(value); known[octet][mask] = true;
                    }
                    dot = oracle_value(oracle_round(dot + oracle_value(memo[octet][mask])));
                }
                const Half coefficient = b < 0 ? q.bias[std::size_t(group) * q.n + n] :
                    q.alpha[(std::size_t(group) * q.bits + b) * q.n + n];
                const double product = oracle_value(oracle_round(oracle_value(coefficient) * dot));
                total = oracle_value(oracle_round(total + product));
            }
            output[n] = oracle_round(oracle_value(output[n]) + total);
        }
    }
}
bool equal_outputs(const Half *actual, const Half *expected, int count, bool report)
{
    for (int n = 0; n < count; ++n)
        if (!std::isfinite(oracle_value(actual[n])) || oracle_value(actual[n]) != oracle_value(expected[n])) {
            if (report) std::printf("FAIL: column %d actual=%g expected=%g\n", n, oracle_value(actual[n]), oracle_value(expected[n]));
            return false;
        }
    return true;
}
