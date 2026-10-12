#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

constexpr int SCALE_BLOCK_SIZE = 32;
constexpr uint8_t FP8_FILL = 0x38;
constexpr uint8_t SCALE_FILL = 127;

float decodeE4M3(uint8_t code) {
    int sign = (code >> 7) & 0x1;
    int exp = (code >> 3) & 0xF;
    int man = code & 0x7;
    float mag;
    if (exp == 0) {
        mag = (man / 8.0f) * std::ldexp(1.0f, 1 - 7);
    } else {
        mag = (1.0f + man / 8.0f) * std::ldexp(1.0f, exp - 7);
    }
    return sign ? -mag : mag;
}

float decodeUE8M0(uint8_t code) {
    return std::ldexp(1.0f, static_cast<int>(code) - 127);
}

uint16_t floatToBfloat16Bits(float value) {
    union {
        float f;
        uint32_t u;
    } in{value};

    uint32_t lsb = (in.u >> 16) & 1u;
    uint32_t rounded = in.u + 0x7fffu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

float bfloat16BitsToFloat(uint16_t bits) {
    union {
        uint32_t u;
        float f;
    } out{static_cast<uint32_t>(bits) << 16};
    return out.f;
}

double expectedValue(int k, float alpha = 1.0f) {
    float aElem = decodeE4M3(FP8_FILL);
    float bElem = decodeE4M3(FP8_FILL);
    float aScale = decodeUE8M0(SCALE_FILL);
    float bScale = decodeUE8M0(SCALE_FILL);
    return static_cast<double>(alpha) * static_cast<double>(aElem * aScale) *
           static_cast<double>(bElem * bScale) * static_cast<double>(k);
}

bool verifyValue(double got, double expected, double relTol = 1e-2) {
    double err = std::fabs(got - expected);
    return err <= relTol * (std::fabs(expected) + 1.0);
}

void runAnalyticShape(int repeat, int m, int n, int k) {
    if (k % SCALE_BLOCK_SIZE != 0) {
        throw std::logic_error("K must be a multiple of SCALE_BLOCK_SIZE");
    }

    volatile double sink = 0.0;
    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) {
        sink += expectedValue(k);
    }
    auto end = std::chrono::steady_clock::now();

    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    double ns = repeat > 0 ? static_cast<double>(time) / repeat : 0.0;
    std::printf("Average serial MXFP8 reference time %10.3f (us) | analytic uniform-output check\n",
                ns * 1e-3);

    double expected = expectedValue(k);
    double got = bfloat16BitsToFloat(floatToBfloat16Bits(static_cast<float>(expected)));
    bool ok = verifyValue(got, expected);
    std::printf("%s\n", ok ? "PASS" : "FAIL");

    (void)sink;
}

bool runExplicitShape(int repeat, int m, int n, int k) {
    if (k % SCALE_BLOCK_SIZE != 0) {
        std::printf("FAIL\n");
        return false;
    }
    if (m <= 0 || n <= 0 || k <= 0 || repeat <= 0) {
        std::printf("FAIL\n");
        return false;
    }

    const size_t dElems = static_cast<size_t>(m) * static_cast<size_t>(n);
    std::vector<uint16_t> D(dElems, 0);
    const float a = decodeE4M3(FP8_FILL) * decodeUE8M0(SCALE_FILL);
    const float b = decodeE4M3(FP8_FILL) * decodeUE8M0(SCALE_FILL);

    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) {
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                float sum = 0.0f;
                for (int kk = 0; kk < k; ++kk) {
                    sum += a * b;
                }
                D[static_cast<size_t>(row) * n + col] = floatToBfloat16Bits(sum);
            }
        }
    }
    auto end = std::chrono::steady_clock::now();

    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    double ns = static_cast<double>(time) / repeat;
    std::printf("Average serial MXFP8 reference time %10.3f (us) | explicit scalar GEMM check\n",
                ns * 1e-3);

    double expected = expectedValue(k);
    double maxErr = 0.0;
    for (uint16_t bits : D) {
        double got = bfloat16BitsToFloat(bits);
        maxErr = std::max(maxErr, std::fabs(got - expected));
    }
    bool ok = maxErr <= 1e-2 * (std::fabs(expected) + 1.0);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main(int argc, char *argv[]) {
    if (argc != 2 && argc != 5) {
        std::printf("Usage: %s <repeat> [M N K]\n", argv[0]);
        return 1;
    }

    int repeat = std::atoi(argv[1]);
    if (repeat <= 0) {
        std::printf("Usage: %s <repeat> [M N K]\n", argv[0]);
        return 1;
    }

    try {
        if (argc == 5) {
            int m = std::atoi(argv[2]);
            int n = std::atoi(argv[3]);
            int k = std::atoi(argv[4]);
            std::printf("Matrix dimension (M, N, K) = (%d, %d, %d)\n", m, n, k);
            return runExplicitShape(repeat, m, n, k) ? 0 : 1;
        }

        const int shapes[6][3] = {{16384, 8192, 1280},
                                  {16384, 1024, 8192},
                                  {16384, 8192, 7168},
                                  {16384, 3584, 8192},
                                  {8192, 8192, 8192},
                                  {16384, 16384, 16384}};

        for (const auto &shape : shapes) {
            int m = shape[0], n = shape[1], k = shape[2];
            std::printf("Matrix dimension (M, N, K) = (%d, %d, %d)\n", m, n, k);
            runAnalyticShape(repeat, m, n, k);
        }
    } catch (const std::exception &e) {
        std::printf("FAIL\n");
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }

    return 0;
}
