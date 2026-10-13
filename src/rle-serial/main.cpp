// Derived from the Duane Merrill / NVIDIA benchmark; see LICENSE.
#include "rle.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <typeinfo>
#include <vector>

static bool verbose = false;
static int iterations = 0;
static volatile int timed_count = 0;

static void display(const int *data, int count)
{
    for (int i = 0; i < count; ++i) std::cout << data[i] << ", ";
    std::printf("\n");
}

static void initialize(std::vector<int> &input, int entropy, int max_segment)
{
    const unsigned int max_int = static_cast<unsigned int>(-1);
    const int size = static_cast<int>(input.size());
    int key = 0;
    for (int i = 0; i < size; ++key) {
        int repeat = 1;
        if (max_segment < 0) repeat = size;
        else if (max_segment >= 2) {
            std::mt19937 mt(19937u + static_cast<unsigned int>(i));
            std::uniform_int_distribution<int> dist(0, std::numeric_limits<int>::max());
            repeat = dist(mt);
            for (int n = 1; n <= entropy; ++n) repeat &= dist(mt);
            repeat = static_cast<int>((double(repeat) * double(max_segment)) / double(max_int));
            repeat = std::max(1, repeat);
        }
        const int end = i + std::min(repeat, size - i);
        while (i < end) input[i++] = key;
    }
    if (verbose) {
        std::printf("Input:\n");
        display(input.data(), size);
        std::printf("\n\n");
    }
}

// Independent reference: collect boundaries, then difference consecutive offsets.
// This does not call the timed streaming encoder or share its length accumulator.
static void reference(const int *input, int size, std::vector<int> &keys,
                      std::vector<int> &lengths)
{
    std::vector<int> boundaries;
    for (int i = 0; i < size; ++i)
        if (i == 0 || (input && input[i] != input[i - 1])) boundaries.push_back(i);
    boundaries.push_back(size);
    for (std::size_t r = 0; r + 1 < boundaries.size(); ++r) {
        keys.push_back(input ? input[boundaries[r]] : 1);
        lengths.push_back(boundaries[r + 1] - boundaries[r]);
    }
}

static bool compare(const int *expected, const int *actual, int size)
{
    if (size && verbose) {
        std::printf("Reference:\n"); display(expected, size);
        std::printf("\nComputed:\n"); display(actual, size);
        std::printf("\n");
    }
    for (int i = 0; i < size; ++i) {
        if (expected[i] != actual[i]) {
            std::printf("INCORRECT: [%d]: %d != %d", i, actual[i], expected[i]);
            return false;
        }
    }
    return true;
}

static bool test(int size, bool constant, int entropy = 0, int max_segment = 1)
{
    std::vector<int> input(constant ? 0 : size);
    if (!constant) initialize(input, entropy, max_segment);
    const int *data = constant ? nullptr : input.data();
    std::vector<int> ref_keys, ref_lengths;
    reference(data, size, ref_keys, ref_lengths);
    const int runs = static_cast<int>(ref_keys.size());
    // Preserve the source's 0/0 average for its explicitly requested empty case.
    const float average = float(size) / float(runs);
    const char *type = typeid(int).name();
    if (constant)
        std::printf("\nTest iterator: on %d items, %d segments (avg run length %.3f), {%s key, %s offset, %s length}\n",
                    size, runs, average, type, type, type);
    else
        std::printf("\nTest pointer: %d items, %d segments (avg run length %.3f), {%s key, %s offset, %s length}, max_segment %d, entropy_reduction %d\n",
                    size, runs, average, type, type, type, max_segment, entropy);
    std::fflush(stdout);
    std::vector<int> keys(size), lengths(size);
    const int count = encode(data, size, keys.data(), lengths.data());
    const bool keys_ok = compare(ref_keys.data(), keys.data(), runs);
    std::printf("\t Keys %s\n", keys_ok ? "PASS" : "FAIL");
    const bool lengths_ok = compare(ref_lengths.data(), lengths.data(), runs);
    std::printf("\t Lengths %s\n", lengths_ok ? "PASS" : "FAIL");
    const bool count_ok = compare(&runs, &count, 1);
    std::printf("\t Count %s\n", count_ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i)
        timed_count = encode(data, size, keys.data(), lengths.data());
    const auto end = std::chrono::steady_clock::now();
    if (iterations > 0) {
        const double ms = std::chrono::duration<double, std::milli>(end - start).count() / iterations;
        const double bytes = double(size) * sizeof(int) + double(runs) * 2 * sizeof(int);
        std::printf(", %.3f avg ms, %.3f billion items/s, %.3f logical GB/s",
                    ms, double(size) / ms / 1e6, bytes / ms / 1e6);
    }
    std::printf("\n\n");
    return keys_ok && lengths_ok && count_ok;
}

int main(int argc, char **argv)
{
    int size = -1;
    bool help = false;
    // Match CommandLineArgs: --key=value, repeated values win, other args ignored.
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg.compare(0, 2, "--") != 0) continue;
        const auto equal = arg.find('=');
        const std::string key = arg.substr(2, equal == std::string::npos ? equal : equal - 2);
        if (key == "v") verbose = true;
        if (key == "help") help = true;
        if (equal != std::string::npos) {
            std::istringstream value(arg.substr(equal + 1));
            int parsed;
            if (value >> parsed) {
                if (key == "n") size = parsed;
                if (key == "i") iterations = parsed;
            }
        }
    }
    if (help) {
        std::printf("%s [--n=<input items> [--i=<timing iterations> [--v] \n", argv[0]);
        return 0;
    }
    if (size < 0) size = 1000000;
    std::printf("\n");
    try {
        bool ok = test(size, true);
        const int limit = std::min(size, 1 << 16);
        for (int segment = 1, entropy = 0; segment <= limit; segment <<= 4, ++entropy)
            ok = test(size, false, entropy, segment) && ok;
        return ok ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
