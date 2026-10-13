#ifndef BLAS_FP8GEMM_SERIAL_FP8_H
#define BLAS_FP8GEMM_SERIAL_FP8_H
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "IEEE binary32 host required");

// NVIDIA/OCP E4M3 (bias 7), including signed zero and the two NaN codes.
inline float decode_e4m3(uint8_t code) {
    const int exp = (code >> 3) & 15, man = code & 7;
    const float mag = exp == 15 && man == 7 ? NAN :
        (exp == 0 ? man / 512.0f : std::ldexp(1.0f + man / 8.0f, exp - 7));
    return std::copysign(mag, code & 128 ? -1.0f : 1.0f);
}

// Nearest-even, finite saturation, matching __nv_fp8_e4m3(float).
inline uint8_t encode_e4m3(float value) {
    const uint8_t sign = std::signbit(value) ? 128 : 0;
    const float mag = std::fabs(value);
    if (std::isnan(mag)) return sign | 127;
    if (mag >= 448) return sign | 126;
    int lo = 0, hi = 126;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (decode_e4m3(mid) <= mag) lo = mid;
        else hi = mid;
    }
    const double dl = double(mag) - decode_e4m3(lo);
    const double dh = decode_e4m3(hi) - double(mag);
    const int best = dl < dh || (dl == dh && !(lo & 1)) ? lo : hi;
    return sign | best;
}

inline uint16_t encode_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        // Preserve infinity, canonicalize NaN without accidentally rounding
        // a small NaN payload to infinity.
        return (bits >> 16) | ((bits & 0x7fffffu) ? 0x0040 : 0);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return bits >> 16;
}

inline float decode_bf16(uint16_t bits) {
    const uint32_t word = uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}
#endif
