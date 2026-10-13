#pragma once
#include <cstdint>
using Half = std::uint16_t;
Half to_half(float value);
Half double_to_half(double value);
float from_half(Half value);
Half half_add(Half a, Half b);
Half half_mul(Half a, Half b);
Half half_fma(Half a, Half b, Half c);
