// LUT-GEMM, Copyright (c) 2024-present NAVER Cloud Corp. See LICENSE.
#include "problem.h"
#include <algorithm>

void build_lut(const Half *input, int tile_size, Half *lut)
{
    const int patterns = 256 / (tile_size / 8); // source's 256 threads divided among octets
    int prefix = 0;
    while ((1 << prefix) < patterns) ++prefix;
    for (int octet = 0; octet < tile_size / 8; ++octet) {
        Half *table = lut + octet * 256;
        for (int pattern = 0; pattern < patterns; ++pattern) {
            Half value = input[octet * 8] ^ ((pattern & 1) ? 0 : 0x8000);
            for (int bit = 1; bit < 8; ++bit) {
                const Half term = input[octet * 8 + bit] ^ ((pattern & (1 << bit)) ? 0 : 0x8000);
                value = half_add(value, term);
            }
            table[pattern] = value;
        }
        for (int bit = prefix; bit < 8; ++bit) {
            const Half increment = half_mul(to_half(2.f), input[octet * 8 + bit]);
            for (int pattern = 1 << bit; pattern < (1 << (bit + 1)); ++pattern)
                table[pattern] = half_add(table[pattern - (1 << bit)], increment);
        }
    }
}
void lut_matvec(const Quantized &q, const Half *input, Half *output)
{
    std::fill(output, output + q.n, Half(0)); // source clears output on every call
    const int tile_size = q.bias.empty() ? 64 : 32;
    Half lut[8 * 256];
    for (int start = 0; start < q.k; start += tile_size) {
        build_lut(input + start, tile_size, lut);
        const int group = start / q.group_size;
        Half bias_sum = 0;
        if (!q.bias.empty())
            for (int octet = 0; octet < tile_size / 8; ++octet) bias_sum = half_add(bias_sum, lut[octet * 256 + 255]);
        for (int n = 0; n < q.n; ++n) {
            Half result = 0;
            if (!q.bias.empty()) result = half_add(result, half_mul(q.bias[std::size_t(group) * q.n + n], bias_sum));
            for (int b = 0; b < q.bits; ++b) {
                Half sum = 0;
                for (int word = 0; word < tile_size / 32; ++word) {
                    const auto packed = q.packed[(std::size_t((start / 32) + word) * q.bits + b) * q.n + n];
                    for (unsigned octet = 0; octet < 4; ++octet)
                        sum = half_add(sum, lut[(word * 4 + octet) * 256 + ((packed >> (8 * octet)) & 255)]);
                }
                result = half_add(result, half_mul(q.alpha[(std::size_t(group) * q.bits + b) * q.n + n], sum));
            }
            // Deterministic ascending-tile order replaces unordered half2 atomicAdd.
            output[n] = half_add(output[n], result);
        }
    }
}
void dense_baseline(const Problem &p, Half *output)
{
    std::fill(output, output + p.n, Half(0));
    // Reproduce original cuBLAS OP_N buffer interpretation and leading dimension N,
    // even though dequantize stores dense[n*K+k]. Do not silently transpose/fix it.
    // Deterministic CPU FP16 FMA accumulation; vendor reduction ordering is unavailable.
    for (int k = 0; k < p.k; ++k)
        for (int n = 0; n < p.n; ++n)
            output[n] = half_fma(p.input_half[k], p.dense_half[std::size_t(k) * p.n + n], output[n]);
}
