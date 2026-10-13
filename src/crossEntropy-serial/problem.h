#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

enum Precision { FP16, FP32, FP64 };
struct Problem {
    Precision precision;
    int batch, width, height;
    std::vector<std::uint16_t> hp, hg, hn, hw;
    std::vector<float> fp, fg, fn, fw;
    std::vector<double> dp, dg, dn, dw;
    std::vector<std::int64_t> target, mask;
};
struct Output {
    std::vector<std::uint16_t> half;
    std::vector<float> single;
    std::vector<double> real;
};

std::size_t positions(const Problem &problem);
std::size_t predictions(const Problem &problem);
void initialize(Problem &problem);
void allocate_output(const Problem &problem, Output &output);
void backward(const Problem &problem, Output &output, float *sums);
std::int64_t verify(const Problem &problem, const Output &output, bool report = true,
                    double *max_error = nullptr);
double oracle_half_value(std::uint16_t value);
