#pragma once
// Modified host conversion helpers from quantVLLM-cuda/utils.h (Apache-2.0).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

// The benchmark initializes finite inputs; zero dynamic ranges are checked.
static inline int8_t i8(int64_t x) { return static_cast<int8_t>(std::max<int64_t>(-128,std::min<int64_t>(127,x))); }
static inline int32_t i32_rn(float x) {
    const float r = std::nearbyint(x);
    if (r >= static_cast<float>(INT32_MAX)) return INT32_MAX;
    if (r <= static_cast<float>(INT32_MIN)) return INT32_MIN;
    return static_cast<int32_t>(r);
}
static inline int8_t i8_rn(float x) {
    const float r = std::nearbyint(x);
    return static_cast<int8_t>(std::max(-128.f,std::min(127.f,r)));
}

void compute(int mode, const float* input, int8_t* out, int tokens, int hidden,
             float* scales, int32_t* azps);
