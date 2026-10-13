#include "half.h"
#include <cstring>

static std::uint64_t round_shift(std::uint64_t value, int shift)
{
    const std::uint64_t result = value >> shift;
    const std::uint64_t remainder = value & ((std::uint64_t(1) << shift) - 1);
    const std::uint64_t halfway = std::uint64_t(1) << (shift - 1);
    return result + (remainder > halfway || (remainder == halfway && (result & 1)));
}

std::uint16_t half_from_float(float value)
{
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint16_t sign = (bits >> 16) & 0x8000;
    const int exponent = (bits >> 23) & 255;
    const std::uint32_t fraction = bits & 0x7fffff;
    if (exponent == 255) return sign | (fraction ? 0x7e00 : 0x7c00);
    int e = exponent - 127;
    if (e > 15) return sign | 0x7c00;
    if (e < -25) return sign;
    const std::uint32_t significand = fraction | 0x800000;
    if (e < -14) return sign | round_shift(significand, -e - 1);
    std::uint32_t rounded = round_shift(significand, 13);
    if (rounded == 2048) { rounded = 1024; ++e; }
    if (e > 15) return sign | 0x7c00;
    return sign | ((e + 15) << 10) | (rounded - 1024);
}

std::uint16_t half_from_double(double value)
{
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint16_t sign = (bits >> 48) & 0x8000;
    const int exponent = (bits >> 52) & 2047;
    const std::uint64_t fraction = bits & 0xfffffffffffffULL;
    if (exponent == 2047) return sign | (fraction ? 0x7e00 : 0x7c00);
    int e = exponent - 1023;
    if (e > 15) return sign | 0x7c00;
    if (e < -25) return sign;
    const std::uint64_t significand = fraction | (std::uint64_t(1) << 52);
    if (e < -14) return sign | round_shift(significand, 28 - e);
    std::uint64_t rounded = round_shift(significand, 42);
    if (rounded == 2048) { rounded = 1024; ++e; }
    if (e > 15) return sign | 0x7c00;
    return sign | ((e + 15) << 10) | (rounded - 1024);
}

float half_to_float(std::uint16_t value)
{
    const std::uint32_t sign = std::uint32_t(value & 0x8000) << 16;
    int exponent = (value >> 10) & 31;
    std::uint32_t fraction = value & 1023;
    std::uint32_t bits;
    if (exponent == 0) {
        if (fraction == 0) bits = sign;
        else {
            exponent = -14;
            while (!(fraction & 1024)) { fraction <<= 1; --exponent; }
            bits = sign | (std::uint32_t(exponent + 127) << 23) | ((fraction & 1023) << 13);
        }
    } else if (exponent == 31) bits = sign | 0x7f800000 | (fraction << 13);
    else bits = sign | (std::uint32_t(exponent + 112) << 23) | (fraction << 13);
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
