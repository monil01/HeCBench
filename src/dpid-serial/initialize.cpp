// Copyright (c) 2016 Nicolas Weber and Sandra C. Amend / GCC / TU-Darmstadt.
// All rights reserved. BSD 3-Clause license; see LICENSE.
#include "shared.h"

double lcg_random_double(std::uint64_t &seed)
{
    const std::uint64_t modulus = 9223372036854775808ULL;
    seed = (2806196910506780709ULL * seed + 1ULL) % modulus;
    return double(seed) / double(modulus);
}

void initialize(Pixel *image, std::uint64_t pixels)
{
    std::uint64_t seed = 123;
    for (std::uint64_t i = 0; i < pixels; ++i) {
        image[i].x = static_cast<unsigned char>(256 * lcg_random_double(seed));
        image[i].y = static_cast<unsigned char>(256 * lcg_random_double(seed));
        image[i].z = static_cast<unsigned char>(256 * lcg_random_double(seed));
    }
}
