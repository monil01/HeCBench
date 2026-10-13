#include "twell.hpp"
#include <cstdio>
#include <limits>

// Independent arithmetic BF16 rounding: round scaled significand to nearest
// even using double arithmetic, rather than the port's bit manipulation.
static double oracle_round(double x) {
    if (x == 0) return x;
    int exp;
    std::frexp(std::fabs(x), &exp);
    int step = std::max(exp - 8, -133);
    return std::ldexp(std::nearbyint(std::ldexp(x, -step)), step);
}
static bool fixture(bool hp, int d, int f, int active) {
    const size_t m = 3;
    auto a = twell::fill(m * d, 0x819, .5f, .25f);
    auto w = twell::weights(d, f, 0x917, 0x456, 0xabc, 0);
    // Positive and negative gates, including feature indices in later tiles.
    for (int j = 0; j < f; ++j)
        for (int k = 0; k < d; ++k)
            w.gate[size_t(j) * d + k] = twell::bits(j % 256 < active ? .00390625f : -.03125f);
    std::vector<twell::BF> actual(m * d);
    std::vector<uint32_t> p(m * (f / 8));
    twell::layer(a, w, p, actual, m, d, f, hp);
    double max_error = 0;
    for (size_t row = 0; row < m; ++row) {
        std::vector<double> hidden(f, 0);
        for (int j = 0; j < f; ++j) {
            double g = 0, up = 0;
            for (int k = 0; k < d; ++k) {
                double x = twell::value(a[row * d + k]);
                g += x * twell::value(w.gate[size_t(j) * d + k]);
                double prod = x * twell::value(w.up[size_t(j) * d + k]);
                up += hp ? prod : oracle_round(prod);
            }
            double gate = oracle_round(std::max(g, 0.0));
            hidden[j] = hp ? gate * up : oracle_round(gate * oracle_round(up));
        }
        for (int k = 0; k < d; ++k) {
            double s = 0;
            for (int j = 0; j < f; ++j) {
                double prod = hidden[j] * twell::value(w.down[size_t(j) * d + k]);
                s += hp ? prod : oracle_round(prod);
            }
            double expected = oracle_round(s), got = twell::value(actual[row * d + k]);
            double delta = std::fabs(expected - got);
            max_error = std::max(max_error, delta);
            if (!std::isfinite(got) || delta > 1e-3 * std::max(1.0, std::fabs(expected))) {
                std::printf("FAIL fixture hp=%d d=%d f=%d active=%d row=%zu col=%d expected=%.9g actual=%.9g\n",
                            hp, d, f, active, row, k, expected, got);
                return false;
            }
        }
        for (int t = 0; t < f / 256; ++t) {
            if (p[row * (f / 8) + t * 32] != unsigned(active)) return false;
            for (int slot = 1; slot <= active; ++slot)
                if ((p[row * (f / 8) + t * 32 + slot] & 0xffffU) != unsigned(t * 256 + slot - 1))
                    return false;
        }
    }
    std::printf("PASS independent dense BF16 oracle hp=%d d=%d f=%d active=%d outputs=%zu max_abs=%.9g\n",
                hp, d, f, active, m * d, max_error);
    return true;
}
int main() {
    // BF16 halfway, signs, subnormal, infinity, NaN; independent rounding check.
    for (float x : {1.00390625f, 1.01171875f, -1.00390625f, -1.01171875f,
                    0.0f, std::ldexp(1.0f, -133), std::ldexp(1.0f, -134)})
        if (twell::round_bf(x) != oracle_round(x)) return 1;
    if (!std::isinf(twell::round_bf(std::numeric_limits<float>::infinity())) ||
        !std::isnan(twell::round_bf(std::numeric_limits<float>::quiet_NaN()))) return 1;
    for (bool hp : {false, true}) {
        for (int active : {0, 1, 12, 31})
            if (!fixture(hp, 256, 512, active)) return 1;
        if (!fixture(hp, 2048, 5632, 3) || !fixture(hp, 2048, 8192, 3)) return 1;
    }
    // Bounded overflow handling is intentionally rejected by native validation.
    auto w = twell::weights(256, 256, 1, 2, 3, 0);
    std::fill(w.gate.begin(), w.gate.end(), twell::bits(.03125f));
    auto a = twell::fill(256, 4, .5f, .25f);
    uint32_t p[32]; twell::pack(a.data(), w.gate.data(), p, 256, 256);
    if (p[0] != 256) return 1;
    std::printf("PASS rounding, packing and overflow count; tolerance=1e-3*max(1,abs(expected))\n");
}
