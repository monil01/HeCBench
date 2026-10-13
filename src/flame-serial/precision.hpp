#ifndef FLAME_PRECISION_HPP
#define FLAME_PRECISION_HPP
#include <cmath>
#include <limits>

// CUDA converts float -> binary16 (nearest, ties to even) -> signed short
// (towards zero). The original short arrays contain integers, not half bits.
inline float round_binary16(float x) {
  if (!std::isfinite(x) || x == 0.0f) return x;
  float magnitude = std::fabs(x);
  int exponent;
  std::frexp(magnitude, &exponent);
  int shift = exponent < -13 ? 24 : 11 - exponent;
  float scaled = std::ldexp(magnitude, shift);
  float integral = std::floor(scaled);
  float fraction = scaled - integral;
  if (fraction > 0.5f ||
      (fraction == 0.5f && std::fmod(integral, 2.0f) != 0.0f))
    integral += 1.0f;
  float result = std::ldexp(integral, -shift);
  if (result > 65504.0f) result = std::numeric_limits<float>::infinity();
  return std::copysign(result, x);
}
inline short store_short(float x) {
  float value = round_binary16(x);
  // CUDA's half-to-short conversion also specifies saturation and NaN -> 0.
  if (std::isnan(value)) return 0;
  if (value >= 32767.0f) return 32767;
  if (value <= -32768.0f) return -32768;
  return static_cast<short>(value);
}
inline float load_short(short x) {
  return round_binary16(static_cast<float>(x));
}
#endif
