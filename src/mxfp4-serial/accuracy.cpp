#include <cstdio>
#include <limits>
#include "format.h"

// Independent mathematical oracle: enumerate representable E2M1 values,
// minimize distance, and choose the even encoding on exact midpoint ties.
// This does not call the production bit-rounding routine to obtain expected results.
static uint16_t nearest(float input, bool bfloat) {
    const float levels[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const uint16_t half_bits[] = {0, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600};
    const uint16_t bf_bits[] = {0, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0};
    const double x = std::fabs(double(input));
    int best = 0;
    double distance = std::numeric_limits<double>::infinity();
    // Values above the saturation threshold must not lose their distance
    // difference through floating subtraction at enormous BF16 magnitudes.
    if (x >= 6) best = 7;
    else for (int k = 0; k < 8; ++k) {
        const double d = std::fabs(x - levels[k]);
        if (d < distance || (d == distance && (k % 2 == 0))) { best = k; distance = d; }
    }
    return (bfloat ? bf_bits[best] : half_bits[best]) | (std::signbit(input) ? 0x8000 : 0);
}

// Separate decoder: BF16 expands into binary32, FP16 uses frexp-style value
// reconstruction in double, rather than the production decoder.
static float reference_value(uint16_t bits, bool bfloat) {
    if (bfloat) {
        const uint32_t expanded = uint32_t(bits) << 16;
        float value;
        std::memcpy(&value, &expanded, sizeof(value));
        return value;
    }
    const int exp = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    const double value = exp == 0 ? fraction / 16777216.0 :
        (1.0 + fraction / 1024.0) * std::pow(2.0, exp - 15);
    return float((bits & 0x8000) ? -value : value);
}

int main() {
    unsigned tested = 0;
    for (int kind = 0; kind < 2; ++kind) {
        const Format f = kind ? bf16 : fp16;
        for (unsigned bits = 0; bits <= 65535; ++bits) {
            if (((bits >> f.mantissa) & ((1 << f.exponent) - 1)) == unsigned((1 << f.exponent) - 1)) continue;
            const float value = reference_value(uint16_t(bits), kind);
            const uint16_t expected = nearest(value, kind);
            if (decode(bits, f) != value || std::signbit(decode(bits, f)) != std::signbit(value) ||
                encode(value, f) != bits || to_fp4(bits, f) != expected) {
                std::printf("FAIL kind=%d bits=%04x expected=%04x actual=%04x roundtrip=%04x\n",
                    kind, bits, expected, to_fp4(bits, f), encode(value, f)); return 1;
            }
            ++tested;
        }
        // Every input initialization literal, plus conversion halfway cases.
        const float literal[] = {0.1f, 0.3f, 0.4f, 0.6f, 0.9f};
        const uint16_t half[] = {0x2e66, 0x34cd, 0x3666, 0x38cd, 0x3b33};
        const uint16_t bf[] = {0x3dcd, 0x3e9a, 0x3ecd, 0x3f1a, 0x3f66};
        for (int j = 0; j < 5; ++j)
            if (encode(literal[j], f) != (kind ? bf[j] : half[j]) ||
                encode(-literal[j], f) != uint16_t((kind ? bf[j] : half[j]) | 0x8000)) return 1;
        const float step = std::ldexp(1.0f, -f.mantissa);
        if (encode(1 + step / 2, f) != encode(1, f) ||
            encode(1 + 1.5f * step, f) != encode(1 + 2 * step, f)) return 1;

        // Independent scaled group cases; sentinel +/-6*2^p fixes the scale.
        // Cover both dtypes, negative zero, ties, subnormals and non-unity scales.
        const float levels[] = {0, -0.0f, 0.25f, -0.25f, 0.5f, 0.75f, 1.25f,
            -1.25f, 1.75f, 2.5f, 3.5f, 5, 0.1f, -0.3f, 0.6f, -0.9f};
        for (int p = -10; p <= 10; ++p) {
            uint16_t src[64], dst[64];
            const float scale = std::ldexp(1.0f, p);
            for (int j = 0; j < 64; ++j) src[j] = encode(levels[j % 16] * scale, f);
            src[31] = encode(6 * scale, f);
            src[63] = encode(-6 * scale, f);
            qdq(src, dst, 64, f);
            for (int j = 0; j < 64; ++j) {
                const float normalized = reference_value(src[j], kind) / scale;
                const float expected = reference_value(nearest(normalized, kind), kind) * scale;
                const float actual = reference_value(dst[j], kind);
                if (actual != expected || std::signbit(actual) != std::signbit(expected)) {
                    std::printf("FAIL scaled group kind=%d p=%d j=%d actual=%g expected=%g\n",
                        kind, p, j, actual, expected); return 1;
                }
            }
        }
    }
    std::printf("PASS independent nearest-level oracle: %u finite encodings; 42 scaled cases per dtype pair; initialization and ties\n", tested);
}
