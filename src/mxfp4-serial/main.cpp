#include <chrono>
#include <climits>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>
#include "format.h"
#include "verify.h"

static bool simulate(int count, int repeat, Format f, const char* name) {
    std::printf("\nSimulate conversion between %s and FP4\n", name);
    std::fflush(stdout);
    std::vector<uint16_t> src(count), dst(count);
    const float v[] = {0.0f, 0.5f, 1.0f, 1.5f, 2, 3, 4,
        -0.0f, -0.5f, -1.0f, -1.5f, -2, -3, -4,
        0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5,
        0.1f, 0.3f, 0.4f, 0.6f, 0.9f, -0.1f, -0.3f, -0.4f, -0.6f, -0.9f};
    uint16_t values[sizeof(v) / sizeof(v[0])];
    for (unsigned j = 0; j < sizeof(values) / sizeof(values[0]); ++j) values[j] = encode(v[j], f);
    std::srand(123);
    for (int base = 0; base < count; base += 32) {
        for (int j = 0; j < 32; ++j) src[base + j] = values[std::rand() % (sizeof(v) / sizeof(v[0]))];
        const int r = std::rand() % 32;
        src[base + r] = encode(r < 16 ? 6.0f : -6.0f, f);
    }
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i) qdq(src.data(), dst.data(), count, f);
    const auto end = std::chrono::steady_clock::now();
    const double time = std::chrono::duration<double>(end - start).count() / repeat;
    const double size = 2.0 * sizeof(uint16_t) * count / 1.0e9;
    std::printf("size(GB):%.2f, average time(sec):%f, Bandwidth (GB/sec):%f\n", size, time, size / time);
    const bool ok = verify(src.data(), dst.data(), count, f);
    std::fflush(stdout);
    return ok;
}

static bool positive_int(const char* text, int& value) {
    char* end;
    errno = 0;
    const long parsed = std::strtol(text, &end, 10);
    if (errno || end == text || *end || parsed <= 0 || parsed > INT_MAX) return false;
    value = int(parsed);
    return true;
}

int main(int argc, char** argv) {
    if (argc != 3) { std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]); return 1; }
    int count, repeat;
    if (!positive_int(argv[1], count) || !positive_int(argv[2], repeat)) {
        std::fprintf(stderr, "Expected positive integer element and repeat counts.\n"); return 1;
    }
    if (count % 64) {
        std::printf("Expected qdq_mxfp4 input number of elements to be a multiple of 64, but it is not!"); return 1;
    }
    try {
        const bool half_ok = simulate(count, repeat, fp16, "FP16");
        const bool bf_ok = simulate(count, repeat, bf16, "BF16");
        return half_ok && bf_ok ? 0 : 1;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
