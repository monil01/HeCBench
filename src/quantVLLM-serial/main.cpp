// Modified serial host translation of quantVLLM-cuda (Apache-2.0).
#include <algorithm>
#include <cerrno>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

static uint32_t bits(float x) { uint32_t u; std::memcpy(&u,&x,4); return u; }
static float from_bits(uint32_t u) { float x; std::memcpy(&x,&u,4); return x; }

// Portable round-to-nearest-even binary16 conversion, including subnormals.
static uint16_t fp16_bits(float x) {
    const uint32_t u = bits(x), sign = (u>>16)&0x8000, frac = u&0x7fffff;
    const int raw = (u>>23)&255;
    if (raw == 255) return sign | 0x7c00 | (frac ? 0x200 : 0);
    const int exp = raw - 127 + 15;
    if (exp >= 31) return sign | 0x7c00;
    if (exp < -10) return sign;
    const uint32_t mant = exp <= 0 ? frac | 0x800000 : frac;
    const int shift = exp <= 0 ? 14-exp : 13;
    uint32_t rounded = mant >> shift;
    const uint32_t rem = mant & ((1u<<shift)-1), midpoint = 1u<<(shift-1);
    if (rem > midpoint || (rem == midpoint && (rounded&1))) ++rounded;
    return static_cast<uint16_t>(sign | (exp <= 0 ? rounded : (exp<<10)+rounded));
}
static float fp16_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h&0x8000)<<16;
    const int exp = (h>>10)&31;
    uint32_t frac = h&1023;
    if (exp == 31) return from_bits(sign | 0x7f800000 | (frac<<13));
    if (exp) return from_bits(sign | ((exp+112)<<23) | (frac<<13));
    if (!frac) return from_bits(sign);
    int e = -14;
    while (!(frac&1024)) { frac <<= 1; --e; }
    return from_bits(sign | ((e+127)<<23) | ((frac&1023)<<13));
}
static float input_round(float x, int kind) {
    if (kind == 0) return fp16_float(fp16_bits(x));
    if (kind == 1) {
        uint32_t u = bits(x);
        if ((u&0x7fffffff) > 0x7f800000) return from_bits((u&0xffff0000)|0x400000);
        u += 0x7fff + ((u>>16)&1);
        return from_bits(u&0xffff0000);
    }
    return x;
}

#include "quant.h"

// Independent nearest-even oracle, using double floor and parity rather than
// nearbyint/the quantizer's conversion helpers. Float intermediate values are
// retained deliberately: this is exact source-precision validation, not float64
// quantization (which can change decisions around half-way boundaries).
static int64_t oracle_integer(float x) {
    if (std::isnan(x)) throw std::runtime_error("Undefined oracle NaN");
    if (x >= static_cast<float>(INT32_MAX)) return INT32_MAX;
    if (x <= static_cast<float>(INT32_MIN)) return INT32_MIN;
    const double lo = std::floor(static_cast<double>(x)), f = static_cast<double>(x)-lo;
    return static_cast<int64_t>(lo + (f > 0.5 || (f == 0.5 && std::fmod(lo,2.0) != 0.0)));
}
static int8_t oracle_byte(float x, int32_t shift) {
    const int64_t v = oracle_integer(x)+shift;
    return static_cast<int8_t>(v < -128 ? -128 : v > 127 ? 127 : v);
}
static bool verify(int mode, const float* input, const int8_t* out, int tokens, int hidden,
                   const float* scales, const int32_t* azps) {
    for (int t = 0; t < tokens; ++t) {
        const float* row = input + static_cast<size_t>(t)*hidden;
        float scale = 0.1f, mult = 0.f;
        int32_t shift = mode == 1 ? 54 : 0;
        if (mode == 2) {
            const auto largest = std::max_element(row,row+hidden,[](float a,float b){ return std::abs(a)<std::abs(b); });
            const float a = std::abs(*largest);
            scale = a/127.f; mult = 127.f/a;
        } else if (mode == 3) {
            const auto extrema = std::minmax_element(row,row+hidden);
            const float hi = std::max(std::numeric_limits<float>::min(),*extrema.second);
            scale = (hi-*extrema.first)/255.f;
            shift = static_cast<int32_t>(oracle_integer(-128.f-*extrema.first/scale));
        }
        if (mode >= 2 && scales[t] != scale) return false;
        if (mode == 3 && azps[t] != shift) return false;
        for (int k = 0; k < hidden; ++k) {
            const float val = mode == 2 ? row[k]*mult : row[k]/scale;
            if (out[static_cast<size_t>(t)*hidden+k] != oracle_byte(val,shift)) return false;
        }
    }
    return true;
}

static int positive(const char* arg) {
    char* end = nullptr; errno = 0;
    const long n = std::strtol(arg,&end,10);
    if (errno || end == arg || *end || n <= 0 || n > INT32_MAX)
        throw std::runtime_error("Arguments must be positive integers");
    return static_cast<int>(n);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::printf("Usage: %s <number of tokens> <hidden size> <repeat>\n",argv[0]); return 1;
    }
    try {
        if (std::fesetround(FE_TONEAREST)) throw std::runtime_error("Cannot set nearest-even rounding");
        const int tokens = positive(argv[1]), hidden = positive(argv[2]), repeat = positive(argv[3]);
        const size_t n = static_cast<size_t>(tokens)*hidden;
        if (n > static_cast<size_t>(INT32_MAX)) throw std::runtime_error("Input extent exceeds source int index limit");
        const char* labels[] = {"FP16","BF16","FP32"};
        const char* operations[] = {"static_scaled_int8_quant","static_scaled_int8_quant_azp",
                                    "dynamic_scaled_int8_quant","dynamic_scaled_int8_quant_azp"};
        bool all_ok = true;
        for (int kind = 0; kind < 3; ++kind) {
            std::printf("Input type is %s\n",labels[kind]);
            std::fflush(stdout);
            std::vector<float> input(n), scales(tokens);
            std::vector<int8_t> out(n);
            std::vector<int32_t> azps(tokens);
            std::srand(123);
            for (size_t i = 0; i < n; ++i) input[i] = input_round(static_cast<float>(std::rand()%1000-300),kind);
            bool ok = true;
            for (int mode = 0; mode < 4; ++mode) {
                const auto start = std::chrono::steady_clock::now();
                for (int r = 0; r < repeat; ++r)
                    compute(mode,input.data(),out.data(),tokens,hidden,scales.data(),azps.data());
                const auto stop = std::chrono::steady_clock::now();
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
                std::printf("Average execution time of %s kernel: %f (us)\n",operations[mode],(ns*1e-3f)/repeat);
                std::fflush(stdout);
                ok = verify(mode,input.data(),out.data(),tokens,hidden,scales.data(),azps.data()) && ok;
            }
            std::puts(ok ? "PASS" : "FAIL"); std::fflush(stdout);
            all_ok = all_ok && ok;
        }
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"quantVLLM: %s\n",e.what()); return 1;
    }
}
