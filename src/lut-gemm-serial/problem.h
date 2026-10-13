#pragma once
#include "half.h"
#include <cstddef>
#include <vector>

struct Problem {
    int k, n, bits, group_size;
    std::vector<float> input, alpha, bias, dense;
    // Exact +/-1 values in host-friendly [column][bit][k] layout.
    std::vector<signed char> signs;
    std::vector<std::uint32_t> packed;
    std::vector<Half> input_half, dense_half;
};
struct Quantized {
    int k, n, bits, group_size;
    std::vector<std::uint32_t> packed;
    std::vector<Half> alpha, bias;
};
void initialize(Problem &p, bool with_bias = true);
void dequantize(Problem &p);
void parse_weights(const Problem &p, Quantized &q);
void build_lut(const Half *input, int tile_size, Half *lut);
void lut_matvec(const Quantized &q, const Half *input, Half *output);
void dense_baseline(const Problem &p, Half *output);
void scalar_oracle(const Quantized &q, const Half *input, Half *output);
double oracle_value(Half value);
Half oracle_round(double value);
bool equal_outputs(const Half *actual, const Half *expected, int count, bool report = true);
