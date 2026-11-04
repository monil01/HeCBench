#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "kernels.h"

namespace {

constexpr int SCALE_BLOCK_SIZE = 16;
constexpr uint8_t FP4_PACKED_FILL = 0x22;
constexpr uint8_t SCALE_FILL = 0x38;

float decodeE2M1(uint8_t code) {
    int sign = (code >> 3) & 0x1;
    int exp = (code >> 1) & 0x3;
    int man = code & 0x1;
    float mag;
    if (exp == 0) {
        mag = man * 0.5f;
    } else {
        mag = (1.0f + 0.5f * man) * static_cast<float>(1 << (exp - 1));
    }
    return sign ? -mag : mag;
}

float decodeUE4M3(uint8_t code) {
    int exp = (code >> 3) & 0xF;
    int man = code & 0x7;
    if (exp == 0) {
        return (man / 8.0f) * std::ldexp(1.0f, 1 - 7);
    }
    return (1.0f + man / 8.0f) * std::ldexp(1.0f, exp - 7);
}

float roundToBfloat16(float value) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "float must be 32-bit");
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1U;
    uint32_t rounding_bias = 0x7FFFU + lsb;
    bits = (bits + rounding_bias) & 0xFFFF0000U;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

double expectedValue(int k, float alpha) {
    float a_elem = decodeE2M1(FP4_PACKED_FILL & 0xF);
    float b_elem = decodeE2M1(FP4_PACKED_FILL & 0xF);
    float a_scale = decodeUE4M3(SCALE_FILL);
    float b_scale = decodeUE4M3(SCALE_FILL);
    return static_cast<double>(alpha) * static_cast<double>(a_elem * a_scale) *
           static_cast<double>(b_elem * b_scale) * static_cast<double>(k);
}

bool verify(const std::vector<BFloat16>& output,double expected, double rel_tol = 1e-2) {
    double max_err=0.0;bool finite=true;
    for(const auto x:output) {
        double got=x.value();finite=finite&&std::isfinite(got);
        max_err=std::max(max_err,std::fabs(got-expected));
    }
    bool ok = finite && max_err <= rel_tol * (std::fabs(expected) + 1.0);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok;
}

std::vector<BFloat16> runSerialFp4Matmul(int repeat, int m, int n, int k) {
    if (k % 2 != 0) {
        throw std::logic_error("K must be even for packed FP4");
    }
    if (k % SCALE_BLOCK_SIZE != 0) {
        throw std::logic_error("K must be a multiple of SCALE_BLOCK_SIZE");
    }

    std::vector<uint8_t> a(size_t(m)*k/2,FP4_PACKED_FILL),b(size_t(n)*k/2,FP4_PACKED_FILL);
    std::vector<uint8_t> as(size_t(m)*(k/16),SCALE_FILL),bs(size_t(n)*(k/16),SCALE_FILL);
    std::vector<BFloat16> output(size_t(m)*n);
    fp4Matmul(m,n,k,a.data(),b.data(),as.data(),bs.data(),output.data());

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++) {
        fp4Matmul(m,n,k,a.data(),b.data(),as.data(),bs.data(),output.data());
    }
    auto end = std::chrono::steady_clock::now();

    auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    double ns = static_cast<double>(std::max<long long>(elapsed, 1)) / repeat;
    std::printf("Average serial FP4 matmul execution time %10.3f (us) | ", ns * 1e-3);
    std::printf("Average serial FP4 matmul performance %.1f (TFLOPS)\n",
                2.0 * static_cast<double>(m) * static_cast<double>(k) *
                    static_cast<double>(n) / ns * 1e-3);

    return output;
}

} // namespace

int main(int argc, char *argv[]) {
    if (argc != 2) {
        std::printf("Usage: %s <repeat>\n", argv[0]);
        return 1;
    }

    int repeat = std::atoi(argv[1]);
    if (repeat <= 0) {
        std::printf("Usage: %s <repeat>\n", argv[0]);
        return 1;
    }

    const int shapes[6][3] = {{16384, 8192, 1280},
                              {16384, 1024, 8192},
                              {16384, 8192, 7168},
                              {16384, 3584, 8192},
                              {8192, 8192, 8192},
                              {16384, 16384, 16384}};

    bool all_ok = true;
    for (const auto &shape : shapes) {
        int m = shape[0];
        int n = shape[1];
        int k = shape[2];
        std::printf("Matrix dimension (M, N, K) = (%d, %d, %d)\n", m, n, k);

        double expected = expectedValue(k, 1.0f);
        auto output=runSerialFp4Matmul(repeat, m, n, k);
        all_ok = verify(output,expected) && all_ok;
    }

    return all_ok ? 0 : 2;
}
