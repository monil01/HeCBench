// Validation only: original CUDA CPU order plus reverse-column wide dot math.
#include "kernels.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
static std::uint64_t checks;
static void need(bool yes, const char* why) {
    ++checks;
    if (!yes) {
        std::fprintf(stderr, "FAIL %s\n", why);
        std::exit(1);
    }
}
struct Rng {
    std::uint32_t ring[344];
    std::uint64_t pos = 344;
    explicit Rng(unsigned seed) {
        ring[0] = seed;
        for (int i = 1; i < 31; ++i)
            ring[i] = 16807ULL * ring[i - 1] % 2147483647;
        for (int i = 31; i < 34; ++i)
            ring[i] = ring[i - 31];
        for (int i = 34; i < 344; ++i)
            ring[i] = ring[i - 31] + ring[i - 3];
    }
    unsigned next() {
        std::uint32_t v = ring[(pos - 31) % 344] + ring[(pos - 3) % 344];
        ring[pos % 344] = v;
        ++pos;
        return v >> 1;
    }
};
static std::uint32_t bits(float x) {
    std::uint32_t v;
    std::memcpy(&v, &x, 4);
    return v;
}
static std::uint32_t fraction_bits(std::uint32_t x) {
    if (!x)
        return 0;
    unsigned exponent = 0;
    for (unsigned t = x; t >> 1; t >>= 1)
        ++exponent;
    unsigned m;
    if (exponent <= 23)
        m = x << (23 - exponent);
    else {
        unsigned shift = exponent - 23;
        m = x >> shift;
        unsigned r = x & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (r > half || (r == half && (m & 1)))
            ++m;
        if (m == 16777216) {
            m >>= 1;
            ++exponent;
        }
    }
    return ((exponent + 127 - 31) << 23) | (m & 0x7fffff);
}
static std::vector<float> source(std::int64_t rows, std::int64_t cols,
    const std::vector<float>& m, const std::vector<float>& v) {
    std::vector<float> result(rows);
    for (std::int64_t i = 0; i < rows; ++i) {
        float val = 0.f;
        for (std::int64_t j = 0; j < cols; ++j)
            val += m[i * cols + j] * v[j];
        result[i] = val;
    }
    return result;
}
static void check(std::int64_t rows, std::int64_t cols,
    const std::vector<float>& m, const std::vector<float>& v, const float* out,
    const std::vector<float>& cpu) {
    for (std::int64_t i = 0; i < rows; ++i) {
        need(std::isfinite(out[i]) && bits(out[i]) == bits(cpu[i]),
            "ALL source CPU FP32 output bits");
        long double exact = 0;
        for (std::int64_t j = cols; j-- > 0;)
            exact += static_cast<long double>(m[i * cols + j]) * v[j];
        need(std::fabs(static_cast<long double>(out[i]) - exact) <= 1e-3L,
            "EVERY output independent reverse wide dot unchangedabs1e-3");
    }
}
static void get(FILE* f, void* p, size_t n) {
    need(std::fread(p, 1, n, f) == n, "complete actual field");
}
static void actual(const char* path) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
        "source binary32");
    FILE* f = std::fopen(path, "rb");
    need(f, "actual open");
    std::uint64_t h[10];
    get(f, h, sizeof(h));
    need(h[0] == 0x54414331 && h[1] == 1 && h[2] > 0 && h[3] > 0 &&
            h[2] <= INT64_MAX / h[3] && h[2] * h[3] <= SIZE_MAX / 4 &&
            h[4] > 0 && h[4] <= INT_MAX && h[5] == 256 && h[6] == 4 &&
            h[7] == 2 * h[4] && h[8] == 2 * h[4] && h[9] == h[2] * h[3],
        "shape/source4calls-per-repeat/IEEE ABI");
    std::vector<float> m(h[9]), v(h[3]), gold(h[2]), warm(h[2]), raw(h[2]),
        packed(h[2]);
    get(f, m.data(), m.size() * 4);
    get(f, v.data(), v.size() * 4);
    get(f, gold.data(), gold.size() * 4);
    get(f, warm.data(), warm.size() * 4);
    get(f, raw.data(), raw.size() * 4);
    get(f, packed.data(), packed.size() * 4);
    need(std::fgetc(f) == EOF && !std::ferror(f), "exact EOF");
    need(!std::fclose(f), "actual close");
    Rng known(1);
    need(known.next() == 1804289383, "known glibc");
    Rng rng(123);
    need(RAND_MAX == 2147483647, "source RNG platform");
    for (float x : m)
        need(bits(x) == fraction_bits(rng.next()),
            "EVERY actual matrix RNG/IEEE normalization");
    for (float x : v)
        need(bits(x) == fraction_bits(rng.next()),
            "EVERY actual vector RNG/IEEE normalization");
    auto cpu = source(h[2], h[3], m, v);
    check(h[2], h[3], m, v, gold.data(), cpu);
    check(h[2], h[3], m, v, warm.data(), cpu);
    check(h[2], h[3], m, v, raw.data(), cpu);
    check(h[2], h[3], m, v, packed.data(), cpu);
    need(accessor_calls(false) == 0 && accessor_calls(true) == 0,
        "artifact checker no production replay");
    std::printf("PASS ALL actual matrix/vector/reference/warm/raw/packed "
                "rows=%llu cols=%llu repeat=%llu CPUbits and "
                "independentLDdot/RNG abs1e-3 checks=%llu\n",
        (unsigned long long)h[2], (unsigned long long)h[3],
        (unsigned long long)h[4], (unsigned long long)checks);
}
static void fixtures() {
    for (int rows : {1, 2, 17, 257})
        for (int cols : {1, 3, 37, 128})
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<float> m(rows * cols), v(cols), out(rows + 2, -777);
                for (size_t i = 0; i < m.size(); ++i)
                    m[i] = mode == 0 ? 0
                        : mode == 1  ? 1
                                     : float(int(i % 13) - 6) / 16;
                for (int j = 0; j < cols; ++j)
                    v[j] = mode == 3 ? (j % 2 ? -1.f : 1.f) : float(j % 7) / 8;
                auto cpu = source(rows, cols, m, v);
                for (int r = 0; r < 3; ++r) {
                    raw_accessor_kernel(
                        rows, cols, out.data() + 1, m.data(), v.data());
                    check(rows, cols, m, v, out.data() + 1, cpu);
                    tensor_packed_accessor_kernel(
                        rows, cols, out.data() + 1, m.data(), v.data());
                    check(rows, cols, m, v, out.data() + 1, cpu);
                    need(out.front() == -777 && out.back() == -777,
                        "tail guards");
                }
            }
    Rng rng(123);
    std::srand(123);
    for (int i = 0; i < 100000; ++i) {
        unsigned r = rng.next();
        need(r == unsigned(std::rand()), "independent source RNG");
        need(fraction_bits(r) == bits(r / float(RAND_MAX)),
            "independent IEEE round-even normalization");
    }
    need(accessor_calls(false) == 192 && accessor_calls(true) == 192,
        "all physical fixture calls");
    std::printf("PASS dot/zero/constant/signed/cancellation/tail/RNG fixtures "
                "checks=%llu\n",
        (unsigned long long)checks);
}
int main(int argc, char** argv) {
    if (argc == 1) {
        fixtures();
        return 0;
    }
    if (argc == 3 && !std::strcmp(argv[1], "--capture")) {
        actual(argv[2]);
        return 0;
    }
    return 1;
}
