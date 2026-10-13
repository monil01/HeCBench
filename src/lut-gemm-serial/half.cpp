#include "half.h"
#include <cstring>

static std::uint64_t rounded(std::uint64_t value, int shift)
{
    const auto q = value >> shift, r = value & ((std::uint64_t(1) << shift) - 1);
    const auto middle = std::uint64_t(1) << (shift - 1);
    return q + (r > middle || (r == middle && (q & 1)));
}
Half to_half(float value)
{
    std::uint32_t bits; std::memcpy(&bits, &value, sizeof(bits));
    const Half sign = (bits >> 16) & 0x8000;
    const int exponent = (bits >> 23) & 255;
    const auto fraction = bits & 0x7fffff;
    if (exponent == 255) return sign | (fraction ? 0x7e00 : 0x7c00);
    int e = exponent - 127;
    if (e > 15) return sign | 0x7c00;
    if (e < -25) return sign;
    const auto significand = fraction | 0x800000;
    if (e < -14) return sign | rounded(significand, -e - 1);
    auto q = rounded(significand, 13);
    if (q == 2048) { q = 1024; ++e; }
    if (e > 15) return sign | 0x7c00;
    return sign | ((e + 15) << 10) | (q - 1024);
}
Half double_to_half(double value)
{
    std::uint64_t bits; std::memcpy(&bits, &value, sizeof(bits));
    const Half sign = (bits >> 48) & 0x8000;
    const int exponent = (bits >> 52) & 2047;
    const auto fraction = bits & 0xfffffffffffffULL;
    if (exponent == 2047) return sign | (fraction ? 0x7e00 : 0x7c00);
    int e = exponent - 1023;
    if (e > 15) return sign | 0x7c00;
    if (e < -25) return sign;
    const auto significand = fraction | (std::uint64_t(1) << 52);
    if (e < -14) return sign | rounded(significand, 28 - e);
    auto q = rounded(significand, 42);
    if (q == 2048) { q = 1024; ++e; }
    if (e > 15) return sign | 0x7c00;
    return sign | ((e + 15) << 10) | (q - 1024);
}
float from_half(Half value)
{
    const std::uint32_t sign = std::uint32_t(value & 0x8000) << 16;
    int exponent = (value >> 10) & 31;
    std::uint32_t fraction = value & 1023, bits;
    if (exponent == 0) {
        if (!fraction) bits = sign;
        else {
            exponent = -14;
            while (!(fraction & 1024)) { fraction <<= 1; --exponent; }
            bits = sign | (std::uint32_t(exponent + 127) << 23) | ((fraction & 1023) << 13);
        }
    } else if (exponent == 31) bits = sign | 0x7f800000 | (fraction << 13);
    else bits = sign | (std::uint32_t(exponent + 112) << 23) | (fraction << 13);
    float result; std::memcpy(&result, &bits, sizeof(result)); return result;
}
Half half_add(Half a, Half b) { return to_half(from_half(a) + from_half(b)); }
Half half_mul(Half a, Half b) { return to_half(from_half(a) * from_half(b)); }
Half half_fma(Half a, Half b, Half c)
{
    return double_to_half(double(from_half(a)) * from_half(b) + from_half(c));
}
