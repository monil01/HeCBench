#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "kernels.h"
#include "reference.h"

static uint32_t bits(float value) {
    uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
}

static float value(uint32_t word) {
    float result;
    std::memcpy(&result, &word, sizeof(result));
    return result;
}

int main() {
    static_assert(sizeof(float) == 4, "32-bit float storage required");
    // Hand-derived off-diagonal tile/local-coordinate cases distinguish
    // coarse and fine operations from copies and full transposes.
    if (source_index(2, 4 * 32 + 19, 32) != 20 * 32 + 3 ||
        source_index(3, 19 * 32 + 4, 32) != 20 * 32 + 3 ||
        source_index(4, 3 * 32 + 20, 32) != 20 * 32 + 3) return 1;
    unsigned cases = 0;
    size_t tested = 0;
    const int sizes[] = {16, 32, 48, 64, 128};
    for (int size : sizes) {
        const size_t count = size_t(size) * size;
        for (int fixture = 0; fixture < 2; ++fixture) {
            std::vector<float> input(count), output(count + 2);
            for (size_t i = 0; i < count; ++i) {
                // Source initialization or deterministic signed/nonuniform
                // binary32 payloads (including zeros, infinities and NaNs).
                const uint32_t word = 0x3f000000u | ((uint32_t(i) * 16777619u) & 0x007fffffu) |
                    (i & 1 ? 0x80000000u : 0);
                input[i] = fixture == 0 ? float(i) : value(word);
            }
            if (fixture) {
                const uint32_t special[] = {0, 0x80000000, 0x7f800000, 0xff800000,
                    0x7fc12345, 0xffc23456, 1, 0x80000001};
                for (int i = 0; i < 8; ++i) input[i] = value(special[i]);
            }
            const std::vector<float> original = input;
            for (int k = 0; k < 9; ++k) {
                for (float& f : output) f = value(0x7fc54321);
                kernel_function(k)(output.data() + 1, input.data(), size, size);
                if (bits(output.front()) != 0x7fc54321 || bits(output.back()) != 0x7fc54321 ||
                    std::memcmp(input.data(), original.data(), count * sizeof(float))) {
                    std::printf("FAIL guard/input mutation size=%d kind=%d\n", size, k); return 1;
                }
                // Inverse destination->source map is independent of the
                // production tile loads/stores, padding, XOR and scheduling.
                std::vector<unsigned char> seen(count, 0);
                for (size_t destination = 0; destination < count; ++destination) {
                    const size_t source = source_index(k, destination, size);
                    if (source >= count || seen[source]++ || bits(output[destination + 1]) != bits(original[source])) {
                        std::printf("FAIL oracle size=%d kind=%d fixture=%d destination=%zu\n",
                                    size, k, fixture, destination); return 1;
                    }
                    ++tested;
                }
                ++cases;
            }
        }
    }
    // Source's large-index initialization rounds to binary32, not an
    // integer/double surrogate. Check the transition past 2^24 explicitly.
    if (bits(float(size_t(16777217))) != bits(16777216.0f) ||
        bits(float(size_t(16777219))) != bits(16777220.0f)) return 1;
    std::printf("PASS independent inverse-coordinate oracle: %u kernel/fixture cases, %zu bit-exact outputs; guards, input immutability, partial maps and binary32 payloads\n", cases, tested);
}
