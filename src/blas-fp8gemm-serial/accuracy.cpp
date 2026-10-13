#include <limits>
#include "gemm.h"

// Independent exact integer E4M3 decoder, in units of 2^-9.
static int fp8_units(uint8_t code) {
    const int e = (code >> 3) & 15, f = code & 7;
    const int magnitude = e == 0 ? f : (8 + f) * (1 << (e - 1));
    return code & 128 ? -magnitude : magnitude;
}

// Independent numerical BF16 decoder and nearest-even value oracle.
static double bf_value(uint16_t code) {
    const int e = (code >> 7) & 255, f = code & 127;
    const double magnitude = e == 0 ? std::ldexp(double(f), -133) :
        std::ldexp(double(128 + f), e - 134);
    return std::copysign(magnitude, code & 32768 ? -1.0 : 1.0);
}

static double bf_nearest(double input) {
    const double mag = std::fabs(input);
    if (mag == 0) return input;
    int exponent;
    std::frexp(mag, &exponent);
    const double step = std::ldexp(1.0, std::max(-133, exponent - 8));
    const double scaled = mag / step;
    double integer = std::floor(scaled);
    const double remainder = scaled - integer;
    if (remainder > 0.5 || (remainder == 0.5 && std::fmod(integer, 2) != 0)) ++integer;
    return std::copysign(integer * step, input);
}

static uint32_t next_value(uint32_t& state) {
    state = 1664525u * state + 1013904223u;
    return state;
}

static bool check_formats() {
    for (int code = 0; code < 256; ++code) {
        if ((code & 127) == 127) {
            if (!std::isnan(decode_e4m3(code))) return false;
            continue;
        }
        const float value = std::copysign(std::fabs(fp8_units(code) / 512.0f), code & 128 ? -1.0f : 1.0f);
        if (decode_e4m3(code) != value || std::signbit(decode_e4m3(code)) != std::signbit(value) ||
            encode_e4m3(value) != code) return false;
    }
    for (int lo = 0; lo < 126; ++lo) {
        const float mid = (fp8_units(lo) + fp8_units(lo + 1)) / 1024.0f;
        const int even = lo & 1 ? lo + 1 : lo;
        if (encode_e4m3(mid) != even || encode_e4m3(-mid) != (even | 128) ||
            encode_e4m3(std::nextafter(mid, -INFINITY)) != lo ||
            encode_e4m3(std::nextafter(mid, INFINITY)) != lo + 1) return false;
    }
    if (encode_e4m3(1) != 0x38 || encode_e4m3(448) != 0x7e ||
        encode_e4m3(INFINITY) != 0x7e || encode_e4m3(-INFINITY) != 0xfe ||
        (encode_e4m3(NAN) & 127) != 127) return false;
    unsigned finite = 0;
    for (unsigned code = 0; code < 65536; ++code) {
        if (((code >> 7) & 255) == 255) continue;
        const float value = float(bf_value(code));
        if (decode_bf16(code) != value || std::signbit(decode_bf16(code)) != std::signbit(value) ||
            encode_bf16(value) != code) return false;
        ++finite;
    }
    for (int lo = 0; lo < 0x7f7f; ++lo) {
        const float midpoint = float((bf_value(lo) + bf_value(lo + 1)) / 2);
        const unsigned even = lo & 1 ? lo + 1 : lo;
        if (encode_bf16(midpoint) != even || encode_bf16(-midpoint) != (even | 0x8000)) return false;
    }
    if (!std::isinf(decode_bf16(encode_bf16(INFINITY))) ||
        !std::isnan(decode_bf16(encode_bf16(NAN)))) return false;
    std::printf("PASS independent formats: 254 finite E4M3 codes, %u finite BF16 codes, midpoint/neighbor/saturation tests\n", finite);
    return true;
}

static bool check_gemm(Matrix& x) {
    // Exact double outer-product oracle. It uses different traversal,
    // independent integer input decoding, and numerical BF16 rounding.
    std::vector<double> oracle(size_t(x.m) * x.n, 0);
    for (int p = 0; p < x.k; ++p)
        for (int row = 0; row < x.m; ++row)
            for (int col = 0; col < x.n; ++col)
                oracle[size_t(row) * x.n + col] +=
                    double(fp8_units(x.a[size_t(row) * x.k + p])) *
                    fp8_units(x.b[size_t(col) * x.k + p]) / 262144.0;
    gemm(x);
    for (int row = 0; row < x.m; ++row) {
        for (int col = 0; col < x.n; ++col) {
            const size_t index = size_t(col) * x.m + row;
            const double value = double(x.alpha) * x.a_scale * x.b_scale *
                oracle[size_t(row) * x.n + col] + double(x.beta) * bf_value(x.c[index]);
            const double expected = bf_nearest(value), actual = bf_value(x.d[index]);
            // Chosen binary-rational fixtures accumulate exactly in FP32,
            // hence exact equality after independently derived BF16 rounding.
            if (actual != expected) {
                std::printf("FAIL GEMM row=%d col=%d got=%.17g expected=%.17g\n", row, col, actual, expected);
                return false;
            }
        }
    }
    return true;
}

int main() {
    if (!check_formats()) { std::puts("FAIL format verification"); return 1; }
    uint32_t state = 123; // test-only deterministic fixture seed; source has no RNG
    const uint8_t codes[] = {0, 0x80, 0x18, 0x98, 0x28, 0xa8, 0x30, 0xb0,
        0x38, 0xb8, 0x3a, 0xba, 0x3e, 0xbe, 0x40, 0xc0, 0x48, 0xc8};
    const int dimensions[][3] = {{1, 1, 1}, {2, 3, 7}, {7, 4, 17}, {3, 5, 64}};
    unsigned cases = 0;
    for (const auto& shape : dimensions) {
        for (int mode = 0; mode < 8; ++mode) {
            Matrix x(shape[0], shape[1], shape[2]);
            for (size_t i = 0; i < x.a.size(); ++i) x.a[i] = codes[next_value(state) % 18];
            for (size_t i = 0; i < x.b.size(); ++i) x.b[i] = codes[next_value(state) % 18];
            for (size_t i = 0; i < x.c.size(); ++i)
                x.c[i] = encode_bf16((int(next_value(state) % 17) - 8) / 4.0f);
            const float alphas[] = {1, -0.5f, 0.25f, 0};
            x.alpha = alphas[mode % 4];
            x.beta = mode % 3 == 0 ? 0 : (mode % 3 == 1 ? 1 : -0.5f);
            x.a_scale = mode & 1 ? 2.0f : 0.5f;
            x.b_scale = mode & 2 ? 4.0f : 0.25f;
            if (!check_gemm(x)) return 1;
            ++cases;
        }
    }
    Matrix subnormal(3, 2, 7);
    for (size_t i = 0; i < subnormal.a.size(); ++i) subnormal.a[i] = 1 + i % 7;
    for (size_t i = 0; i < subnormal.b.size(); ++i) subnormal.b[i] = 0x81 + i % 7;
    if (!check_gemm(subnormal)) return 1;
    ++cases;
    // All six standard K values, but explicitly bounded M/N, cover the
    // source's full accumulation depths without replacing its standard run.
    const int ks[] = {1280, 8192, 7168, 8192, 8192, 16384};
    for (int k : ks) {
        Matrix x(2, 3, k);
        if (!check_gemm(x) || !verify_uniform(x)) return 1;
        for (uint16_t code : x.d) if (bf_value(code) != k) return 1;
        ++cases;
    }
    std::printf("PASS independent GEMM oracle: %u cases, nonuniform rectangular layouts/scales/alpha/beta/subnormals; all six standard K depths\n", cases);
    return 0;
}
