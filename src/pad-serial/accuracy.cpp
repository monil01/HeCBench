#include "padding.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Out-of-place forward append oracle. It never reads overwritten data and
// uses neither tile coordinates nor the source's reverse row traversal.
static bool equal(const std::vector<T> &actual, const std::vector<T> &expected) {
    if (actual.size() != expected.size()) return false;
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (std::memcmp(&actual[i], &expected[i], sizeof(T)) != 0) return false;
    return true;
}

static bool check(std::size_t rows, std::size_t columns, std::size_t extra,
                  std::size_t lanes, bool seeded) {
    const std::size_t count = rows * columns;
    std::vector<T> input(rows * (columns + extra), T(-777));
    if (seeded) std::srand(123);
    for (std::size_t i = 0; i < count; ++i)
        input[i] = seeded ? T(std::rand()) / RAND_MAX
                         : T(static_cast<int>(i % 61) - 30) / T(8);
    std::vector<T> expected;
    expected.reserve(input.size());
    auto source = input.begin();
    for (std::size_t row = 0; row < rows; ++row) {
        expected.insert(expected.end(), source, source + columns);
        source += columns;
        expected.insert(expected.end(), extra, T(0));
    }
    std::vector<T> registers(lanes * REGISTERS);
    padding(input.data(), rows, columns, extra, registers);
    if (!equal(input, expected)) {
        std::fprintf(stderr, "FAIL rows=%zu columns=%zu extra=%zu lanes=%zu\n",
                     rows, columns, extra, lanes);
        return false;
    }
    // Ensure this oracle rejects a corrupted value and a corrupted pad.
    input[0] += T(1);
    if (equal(input, expected)) return false;
    input[0] = expected[0];
    if (extra) {
        input[columns] = T(1);
        if (equal(input, expected)) return false;
    }
    return true;
}

int main() {
    std::size_t cases = 0, elements = 0;
    for (std::size_t lanes : {1u, 3u, 32u, 255u, 256u})
        for (std::size_t rows : {1u, 2u, 7u, 33u})
            for (std::size_t columns : {1u, 9u, 31u, 32u, 33u, 255u, 999u})
                for (std::size_t extra : {0u, 1u, 3u, 37u}) {
                    if (!check(rows, columns, extra, lanes, false)) return 1;
                    ++cases;
                    elements += rows * (columns + extra);
                }
    // Tile boundary and partial final task regressions.
    for (std::size_t columns : {8191u, 8192u, 8193u}) {
        if (!check(3, columns, 1, 256, true)) return 1;
        ++cases;
        elements += 3 * (columns + 1);
    }
    if (!check(1000, 999, 1, 256, true)) return 1;
    ++cases;
    elements += 1000000;
    std::printf("Independent accuracy PASS: %zu cases, %zu elements, "
                "%zu-bit precision, bit-exact (source relative L1 < 1e-6)\n",
                cases, elements, sizeof(T) * 8);
    return 0;
}
