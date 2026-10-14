#define main benchmark_main
#include "main.cpp"
#undef main

// Expected positions are computed with base-two digit arithmetic, independently
// of the scalar exchange-mask production index reversal.
static index_t digit_reverse(index_t value, unsigned bits)
{
    index_t result = 0;
    for (unsigned k = 0; k < bits; ++k) {
        result = result * 2 + value % 2;
        value /= 2;
    }
    return result;
}

int main()
{
    size_t checked = 0;
    for (unsigned bits = 1; bits <= 17; ++bits) {
        const size_t n = size_t(1) << bits;
        std::vector<fr_t> input(n), separate(n, 0), inplace(n), expected(n);
        for (size_t i = 0; i < n; ++i) {
            input[i] = static_cast<fr_t>(i) * 17 - 1000;
            expected[i] = static_cast<fr_t>(digit_reverse(i, bits)) * 17 - 1000;
        }
        inplace = input;
        bit_rev_permutation(separate.data(), input.data(), bits);
        bit_rev_permutation(inplace.data(), inplace.data(), bits);
        if (separate != expected || inplace != expected) return 1;
        for (unsigned r = 0; r < 5; ++r) {
            bit_rev_permutation(inplace.data(), inplace.data(), bits);
            if (inplace != (r % 2 ? expected : input)) return 1;
        }
        checked += n * 7;
    }
    uint32_t state = 123;
    for (size_t i = 0; i < 1000000; ++i) {
        state = state * 1664525u + 1013904223u;
        if (reverse_bits(state) != digit_reverse(state, 32)) return 1;
        ++checked;
    }
    std::printf("PASS: %zu independent exact permutation/index checks\n", checked);
    return 0;
}
