#pragma once
#include <cstdint>

struct Pixel { unsigned char x, y, z; };
static_assert(sizeof(Pixel) == 3, "RGB input must be packed like uchar3");
struct Params {
    std::uint32_t oWidth, oHeight, iWidth, iHeight;
    float pWidth, pHeight, lambda;
    std::uint32_t repeat;
};
struct Comparison { std::uint64_t mismatches; int max_difference; };

double lcg_random_double(std::uint64_t &seed);
void initialize(Pixel *image, std::uint64_t pixels);
void downsample(const Params &params, const Pixel *input, Pixel *guidance, Pixel *output);
void oracle(const Params &params, const Pixel *input, Pixel *output);
Comparison compare(const Pixel *actual, const Pixel *expected, std::uint64_t count);
