#include "problem.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

static bool half_check()
{
    for (unsigned bits = 0; bits < 65536; ++bits) {
        const double x = oracle_value(bits);
        if (std::isnan(x)) { if (!std::isnan(from_half(bits))) return false; }
        else if (from_half(bits) != x || std::signbit(from_half(bits)) != std::signbit(x) ||
                 to_half(from_half(bits)) != bits || double_to_half(x) != bits) return false;
    }
    for (unsigned bits = 0; bits < 0x7bff; ++bits) {
        const double a = oracle_value(bits), b = oracle_value(bits + 1), middle = (a + b) / 2.;
        if (double_to_half(middle) != oracle_round(middle) || to_half(float(middle)) != oracle_round(middle) ||
            double_to_half(std::nextafter(middle, a)) != bits ||
            double_to_half(std::nextafter(middle, b)) != bits + 1) return false;
    }
    std::mt19937 rng(123);
    for (int i = 0; i < 20000; ++i) {
        const Half a = (rng() % 0x7c00) | ((rng() & 1) << 15);
        const Half b = (rng() % 0x7c00) | ((rng() & 1) << 15);
        const Half c = (rng() % 0x7c00) | ((rng() & 1) << 15);
        if (half_add(a, b) != oracle_round(oracle_value(a) + oracle_value(b)) ||
            half_mul(a, b) != oracle_round(oracle_value(a) * oracle_value(b)) ||
            half_fma(a, b, c) != oracle_round(oracle_value(a) * oracle_value(b) + oracle_value(c))) return false;
    }
    return true;
}
static bool validate_stages(const Problem &p, const Quantized &q)
{
    for (int n = 0; n < p.n; ++n)
        for (int k = 0; k < p.k; ++k) {
            const int group = k / p.group_size;
            float expected = p.bias.empty() ? 0.f : p.bias[std::size_t(group) * p.n + n];
            for (int b = 0; b < p.bits; ++b) {
                const auto packed = p.packed[(std::size_t(k / 32) * p.bits + b) * p.n + n];
                const int sign = (packed & (std::uint32_t(1) << (k % 32))) ? 1 : -1;
                if (p.signs[(std::size_t(n) * p.bits + b) * p.k + k] != sign) return false;
                expected += p.alpha[(std::size_t(group) * p.bits + b) * p.n + n] * sign;
            }
            const auto index = std::size_t(n) * p.k + k;
            if (p.dense[index] != expected || p.dense_half[index] != oracle_round(expected)) return false;
        }
    if (q.packed != p.packed) return false;
    for (std::size_t i = 0; i < q.alpha.size(); ++i) if (q.alpha[i] != oracle_round(p.alpha[i])) return false;
    for (std::size_t i = 0; i < q.bias.size(); ++i) if (q.bias[i] != oracle_round(p.bias[i])) return false;
    return true;
}
static float expected_random_float()
{
    const int sign_draw = std::rand(), first = std::rand(), second = std::rand();
    const double sign = sign_draw > RAND_MAX / 2 ? 1. : -1.;
    return static_cast<float>(sign * first / RAND_MAX * second / RAND_MAX);
}
static bool rng_check()
{
    Problem p; p.k = 128; p.n = 4; p.bits = 3; p.group_size = 128;
    initialize(p);
    std::srand(123);
    for (float value : p.input) if (value != expected_random_float()) return false;
    std::srand(123);
    for (int n = 0; n < p.n; ++n)
        for (int b = 0; b < p.bits; ++b)
            for (int k = 0; k < p.k; ++k) {
                const bool positive = std::rand() > RAND_MAX / 2;
                if (p.signs[(std::size_t(n) * p.bits + b) * p.k + k] != (positive ? 1 : -1)) return false;
            }
    std::srand(123);
    for (int n = 0; n < p.n; ++n) {
        if (p.bias[n] != expected_random_float() / 8.f) return false;
        for (int b = 0; b < p.bits; ++b)
            if (p.alpha[std::size_t(b) * p.n + n] != expected_random_float() / (1 << b)) return false;
    }
    return true;
}
static bool lut_check(const Half *input, int tile)
{
    Half table[8 * 256]; build_lut(input, tile, table);
    const int prefix = tile == 32 ? 6 : 5;
    for (int octet = 0; octet < tile / 8; ++octet)
        for (int mask = 0; mask < 256; ++mask) {
            double value = 0.;
            for (int bit = 0; bit < 8; ++bit) {
                const double term = oracle_value(input[octet * 8 + bit]) *
                    ((bit < prefix && (mask & (1 << bit))) ? 1. : -1.);
                value = bit ? oracle_value(oracle_round(value + term)) : term;
            }
            for (int bit = prefix; bit < 8; ++bit)
                if (mask & (1 << bit)) value = oracle_value(oracle_round(value +
                    oracle_value(oracle_round(2. * oracle_value(input[octet * 8 + bit])))));
            if (oracle_value(table[octet * 256 + mask]) != oracle_value(oracle_round(value))) return false;
        }
    return true;
}
int main()
{
    if (!half_check()) { std::puts("FAIL: FP16 primitives"); return 1; }
    if (!rng_check()) { std::puts("FAIL: source seeded initialization"); return 7; }
    const int shapes[][3] = {{64, 4, 64}, {128, 8, 64}, {128, 14, 128}, {256, 18, 128}};
    int cases = 0, columns = 0;
    for (const auto &shape : shapes)
        for (int bits : {1, 3, 4, 8})
            for (bool biased : {false, true}) {
                Problem p; p.k = shape[0]; p.n = shape[1]; p.group_size = shape[2]; p.bits = bits;
                initialize(p, biased); dequantize(p);
                Quantized q; parse_weights(p, q);
                if (!validate_stages(p, q) || !lut_check(p.input_half.data(), biased ? 32 : 64)) return 2;
                std::vector<Half> output(p.n), expected(p.n);
                for (int mode = 0; mode < 4; ++mode) {
                    if (mode == 1) std::fill(p.input_half.begin(), p.input_half.end(), to_half(0.f));
                    if (mode >= 2) {
                        std::fill(p.input_half.begin(), p.input_half.end(), to_half(1.f));
                        std::fill(q.alpha.begin(), q.alpha.end(), to_half(.125f));
                        std::fill(q.bias.begin(), q.bias.end(), to_half(.25f));
                        std::fill(q.packed.begin(), q.packed.end(), mode == 2 ? 0xffffffffu : 0u);
                    }
                    lut_matvec(q, p.input_half.data(), output.data());
                    scalar_oracle(q, p.input_half.data(), expected.data());
                    if (!equal_outputs(output.data(), expected.data(), p.n)) return 3;
                    if (mode) {
                        const double value = mode == 1 ? 0. : p.k * ((biased ? .25 : 0.) + (mode == 2 ? 1 : -1) * p.bits * .125);
                        for (Half x : output) if (oracle_value(x) != value) return 4;
                    }
                    ++cases; columns += p.n;
                }
                output[0] = half_add(output[0], to_half(1.f));
                if (equal_outputs(output.data(), expected.data(), p.n, false)) return 5;
                // Literal cuBLAS layout/FP16 accumulation check, independent rounding.
                std::vector<Half> baseline(p.n), baseline_expected(p.n, 0);
                dense_baseline(p, baseline.data());
                for (int n = 0; n < p.n; ++n)
                    for (int k = 0; k < p.k; ++k)
                        baseline_expected[n] = oracle_round(oracle_value(p.input_half[k]) *
                            oracle_value(p.dense_half[std::size_t(k) * p.n + n]) + oracle_value(baseline_expected[n]));
                if (!equal_outputs(baseline.data(), baseline_expected.data(), p.n)) return 6;
            }
    std::printf("PASS: %d exact scalar-oracle/analytic cases, %d output columns, bias/no-bias tiles and grouping checked\n", cases, columns);
    std::puts("PASS: all FP16 encodings, 31743 midpoint cases, 20000 arithmetic triples, seeded RNG order, packing/dequantization/parsing, all LUT entries, baseline layout and corruption rejection");
    return 0;
}
