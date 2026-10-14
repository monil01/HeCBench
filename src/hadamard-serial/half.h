#ifndef HADAMARD_SERIAL_HALF_H
#define HADAMARD_SERIAL_HALF_H
#include <cstdint>
#include <cstring>
#include <cmath>

// IEEE binary16, round to nearest, ties to even; no platform half extension.
inline uint16_t to_half(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    uint16_t sign = (bits >> 16) & 0x8000;
    uint32_t mantissa = bits & 0x7fffff;
    int exponent = int((bits >> 23) & 255);
    if (exponent == 255) return sign | (mantissa ? 0x7e00 : 0x7c00);
    int e = exponent - 127 + 15;
    if (e >= 31) return sign | 0x7c00;
    if (e <= 0) {
        if (e < -10) return sign;
        mantissa |= 0x800000;
        int shift = 14 - e;
        uint32_t result = mantissa >> shift;
        uint32_t remainder = mantissa & ((uint32_t(1) << shift) - 1);
        uint32_t midpoint = uint32_t(1) << (shift - 1);
        if (remainder > midpoint || (remainder == midpoint && (result & 1))) ++result;
        return sign | result;
    }
    uint32_t result = (uint32_t(e) << 10) | (mantissa >> 13);
    uint32_t remainder = mantissa & 8191;
    if (remainder > 4096 || (remainder == 4096 && (result & 1))) ++result;
    return sign | result;
}

inline float from_half(uint16_t value)
{
    int e = (value >> 10) & 31;
    int m = value & 1023;
    float result;
    if (e == 0) result = std::ldexp(float(m), -24);
    else if (e == 31) result = m ? NAN : INFINITY;
    else result = std::ldexp(float(1024 + m), e - 25);
    return (value & 0x8000) ? -result : result;
}
#endif
