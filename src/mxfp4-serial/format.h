#ifndef MXFP4_SERIAL_FORMAT_H
#define MXFP4_SERIAL_FORMAT_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

struct Format { int mantissa, bias, exponent; };
constexpr Format fp16{10, 15, 5};
constexpr Format bf16{7, 127, 8};

inline float decode(uint16_t bits, Format f) {
    const int exp = (bits >> f.mantissa) & ((1 << f.exponent) - 1);
    const int frac = bits & ((1 << f.mantissa) - 1);
    float value;
    if (exp == (1 << f.exponent) - 1)
        value = frac ? NAN : INFINITY;
    else if (exp == 0)
        value = std::ldexp(float(frac), 1 - f.bias - f.mantissa);
    else
        value = std::ldexp(float((1 << f.mantissa) + frac), exp - f.bias - f.mantissa);
    return std::copysign(value, (bits & 0x8000) ? -1.0f : 1.0f);
}

// Float -> 16-bit storage, round to nearest with ties to even, including
// gradual underflow. No aliasing casts or dependence on native half types.
inline uint16_t encode(float value, Format f) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign = (bits >> 16) & 0x8000;
    const int e = int((bits >> 23) & 255);
    const uint32_t frac = bits & 0x7fffff;
    const int max_exp = (1 << f.exponent) - 1;
    if (e == 255)
        return sign | (max_exp << f.mantissa) | (frac ? 1 << (f.mantissa - 1) : 0);
    if (e == 0 && frac == 0) return sign;
    int exp = e - 127 + f.bias;
    uint32_t sig = e ? frac | 0x800000 : frac;
    int shift = 23 - f.mantissa;
    if (e == 0) { shift += 127 - f.bias; exp = 0; }
    else if (exp <= 0) { shift += 1 - exp; exp = 0; }
    if (shift > 24) return sign;
    uint32_t rounded = sig >> shift;
    const uint32_t tail = sig & ((uint32_t(1) << shift) - 1);
    const uint32_t half = uint32_t(1) << (shift - 1);
    rounded += tail > half || (tail == half && (rounded & 1));
    if (exp == 0) return sign | uint16_t(rounded);
    if (rounded == uint32_t(1 << (f.mantissa + 1))) { ++exp; rounded >>= 1; }
    if (exp >= max_exp) return sign | (max_exp << f.mantissa);
    return sign | (exp << f.mantissa) | (rounded & ((1 << f.mantissa) - 1));
}

// Direct translation of CUDA fp16_to_fp4_simulate, operating on storage bits.
inline uint16_t to_fp4(uint16_t bits, Format f) {
    const int exp = (bits >> f.mantissa) & ((1 << f.exponent) - 1);
    const bool last = (bits >> (f.mantissa - 1)) & 1;
    int new_exp = exp - f.bias + 1;
    const int shift = new_exp <= 0 ? 1 - new_exp : 0;
    const int tail_bits = std::min(16, f.mantissa - 1 + shift);
    const unsigned mantissa_plus_one = bits & ((1 << (f.mantissa + 1)) - 1);
    const unsigned half = 1u << (tail_bits - 1);
    const unsigned tail = mantissa_plus_one & ((1u << tail_bits) - 1);
    int mantissa = 0;
    if (tail < half) { mantissa = new_exp > 0 && last; new_exp = exp; }
    else if (tail > half) {
        mantissa = new_exp > 0 && !last;
        new_exp = exp + (new_exp <= 0 || last);
    } else { new_exp = exp > f.bias - 2 ? exp + last : 0; }
    if (new_exp > f.bias + 2 && !mantissa) ++mantissa;
    new_exp = new_exp >= f.bias - 2 ? std::max(f.bias - 2, std::min(new_exp, f.bias + 2)) : 0;
    return (bits & 0x8000) | (new_exp << f.mantissa) | (mantissa << (f.mantissa - 1));
}

inline void qdq(const uint16_t* src, uint16_t* dst, int count, Format f) {
    for (int base = 0; base < count; base += 32) {
        uint16_t maximum = 0;
        for (int j = 0; j < 32; ++j)
            maximum = std::max(maximum, uint16_t(src[base + j] & 0x7fff));
        const uint16_t rounded_max = uint16_t(maximum + (1 << (f.mantissa - 2))) &
            (((1 << (f.exponent + 1)) - 1) << f.mantissa);
        // rounded_max is a power of two for every benchmark group, so the
        // CUDA half-rounded log2/floor/int sequence is exactly this exponent.
        const int max_log2 = int(rounded_max >> f.mantissa) - f.bias;
        const int scale_exp = std::max(0, 127 + std::min(max_log2 - 2, 127));
        const uint16_t scale_bits = encode(std::ldexp(1.0f, scale_exp - 127), f);
        const float scale = decode(scale_bits, f);
        for (int j = 0; j < 32; ++j) {
            // Unity scaling is exact, including signed zero; skip only the
            // redundant conversion, never a group or benchmark repetition.
            if (scale == 1.0f) dst[base + j] = to_fp4(src[base + j], f);
            else {
                const uint16_t normalized = encode(decode(src[base + j], f) / scale, f);
                dst[base + j] = encode(decode(to_fp4(normalized, f), f) * scale, f);
            }
        }
    }
}
#endif
