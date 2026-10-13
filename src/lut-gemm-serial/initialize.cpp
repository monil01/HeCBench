// LUT-GEMM, Copyright (c) 2024-present NAVER Cloud Corp. See LICENSE.
#include "problem.h"
#include <cstdlib>
#include <stdexcept>

static float random_float()
{
    const double sign = std::rand() > RAND_MAX / 2 ? 1. : -1.;
    const int first = std::rand(), second = std::rand();
    return static_cast<float>(sign * first / RAND_MAX * second / RAND_MAX);
}
void initialize(Problem &p, bool with_bias)
{
    if (p.k <= 0 || p.k % 64 || p.n <= 0 || p.n % 2 || p.bits < 1 || p.bits > 8 ||
        p.group_size < 64 || p.group_size % 64 || p.k % p.group_size)
        throw std::runtime_error("invalid source-aligned shape, bit count or grouping");
    p.input.resize(p.k); p.input_half.resize(p.k);
    p.signs.resize(std::size_t(p.n) * p.bits * p.k);
    p.packed.resize(std::size_t(p.k / 32) * p.bits * p.n);
    const int groups = p.k / p.group_size;
    p.alpha.resize(std::size_t(groups) * p.bits * p.n);
    p.bias.resize(with_bias ? std::size_t(groups) * p.n : 0);
    std::srand(123);
    for (int k = 0; k < p.k; ++k) { p.input[k] = random_float(); p.input_half[k] = to_half(p.input[k]); }
    std::srand(123);
    for (int n = 0; n < p.n; ++n)
        for (int b = 0; b < p.bits; ++b)
            for (int k = 0; k < p.k; k += 32) {
                std::uint32_t word = 0;
                for (unsigned bit = 0; bit < 32; ++bit) {
                    const bool positive = std::rand() > RAND_MAX / 2;
                    if (positive) word |= std::uint32_t(1) << bit;
                    p.signs[(std::size_t(n) * p.bits + b) * p.k + k + bit] = positive ? 1 : -1;
                }
                p.packed[(std::size_t(k / 32) * p.bits + b) * p.n + n] = word;
            }
    std::srand(123);
    for (int g = 0; g < groups; ++g)
        for (int n = 0; n < p.n; ++n) {
            // Consume the source bias draw even in the separately tested no-bias path.
            const float bias = random_float() / (1 << p.bits);
            if (with_bias) p.bias[std::size_t(g) * p.n + n] = bias;
            for (int b = 0; b < p.bits; ++b)
                p.alpha[(std::size_t(g) * p.bits + b) * p.n + n] = random_float() / (1 << b);
        }
}
void dequantize(Problem &p)
{
    p.dense.resize(std::size_t(p.n) * p.k); p.dense_half.resize(p.dense.size());
    for (int n = 0; n < p.n; ++n)
        for (int k = 0; k < p.k; ++k) {
            const int group = k / p.group_size;
            float weight = p.bias.empty() ? 0.f : p.bias[std::size_t(group) * p.n + n];
            for (int b = 0; b < p.bits; ++b)
                weight += p.alpha[(std::size_t(group) * p.bits + b) * p.n + n] *
                          p.signs[(std::size_t(n) * p.bits + b) * p.k + k];
            p.dense[std::size_t(n) * p.k + k] = weight;
            p.dense_half[std::size_t(n) * p.k + k] = to_half(weight);
        }
}
void parse_weights(const Problem &p, Quantized &q)
{
    q.k = p.k; q.n = p.n; q.bits = p.bits; q.group_size = p.group_size;
    q.packed = p.packed; q.alpha.resize(p.alpha.size()); q.bias.resize(p.bias.size());
    for (std::size_t i = 0; i < q.alpha.size(); ++i) q.alpha[i] = to_half(p.alpha[i]);
    for (std::size_t i = 0; i < q.bias.size(); ++i) q.bias[i] = to_half(p.bias[i]);
}
