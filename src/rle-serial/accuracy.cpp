#include "rle.h"
#include <cstdio>
#include <random>
#include <vector>

// Verify by decoding every run and checking maximality, independent of encoding.
static bool valid(const std::vector<int> &input, const std::vector<int> &keys,
                  const std::vector<int> &lengths, int runs)
{
    if (runs < 0 || runs > static_cast<int>(input.size())) return false;
    std::size_t position = 0;
    for (int r = 0; r < runs; ++r) {
        if (lengths[r] <= 0 || (r && keys[r] == keys[r - 1])) return false;
        for (int j = 0; j < lengths[r]; ++j) {
            if (position >= input.size() || input[position++] != keys[r]) return false;
        }
    }
    return position == input.size();
}

int main()
{
    std::mt19937 rng(20261013);
    int cases = 0;
    for (int size : {0, 1, 2, 15, 16, 17, 255, 256, 257, 65535, 65536, 65537}) {
        for (int mode = 0; mode < 5; ++mode) {
            std::vector<int> input(size), keys(size), lengths(size);
            for (int i = 0; i < size; ++i) {
                if (mode == 0) input[i] = -7;
                else if (mode == 1) input[i] = i;
                else if (mode == 2) input[i] = i % 2;
                else if (mode == 3) input[i] = i / 17 - 100;
                else input[i] = static_cast<int>(rng() % 7) - 3;
            }
            const int runs = encode(input.data(), size, keys.data(), lengths.data());
            if (!valid(input, keys, lengths, runs)) return 1;
            if (runs) {
                ++lengths[0];
                if (valid(input, keys, lengths, runs)) return 2;
                --lengths[0];
                ++keys[0];
                if (valid(input, keys, lengths, runs)) return 3;
                --keys[0];
                if (valid(input, keys, lengths, runs - 1)) return 4;
            }
            ++cases;
        }
        std::vector<int> ones(size, 1), keys(size), lengths(size);
        const int runs = encode(nullptr, size, keys.data(), lengths.data());
        if (!valid(ones, keys, lengths, runs)) return 5;
        ++cases;
    }
    std::printf("PASS: %d independent decode/maximality cases; key, length, count mutations rejected\n", cases);
    return 0;
}
