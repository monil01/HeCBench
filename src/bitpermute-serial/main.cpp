// Copyright Supranational LLC
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cerrno>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#define MAX_LG_DOMAIN_SIZE 28

#if MAX_LG_DOMAIN_SIZE <= 32
using index_t = unsigned int;
#else
using index_t = size_t;
#endif

using fr_t = long;

// Reverse a single scalar index by exchanging adjacent 1,2,4,8,16-bit groups.
// These are ordinary integer operations, not SIMD or an accelerator intrinsic.
static index_t reverse_bits(index_t num)
{
    static_assert(sizeof(index_t) == 4, "source uses 32-bit indices");
    num = ((num >> 1) & 0x55555555u) | ((num & 0x55555555u) << 1);
    num = ((num >> 2) & 0x33333333u) | ((num & 0x33333333u) << 2);
    num = ((num >> 4) & 0x0f0f0f0fu) | ((num & 0x0f0f0f0fu) << 4);
    num = ((num >> 8) & 0x00ff00ffu) | ((num & 0x00ff00ffu) << 8);
    return (num >> 16) | (num << 16);
}

static index_t bit_rev(index_t i, unsigned int nbits)
{
    return reverse_bits(i) >> (32 - nbits);
}

static void bit_rev_permutation(fr_t *out, const fr_t *in, uint32_t lg_domain_size)
{
    const size_t domain_size = static_cast<size_t>(1) << lg_domain_size;

    if (out == in) {
        for (index_t i = 0; i < domain_size; i++) {
            const index_t r = bit_rev(i, lg_domain_size);
            if (i < r) {
                const fr_t tmp = out[i];
                out[i] = out[r];
                out[r] = tmp;
            }
        }
        return;
    }

    for (index_t i = 0; i < domain_size; i++) {
        const index_t r = bit_rev(i, lg_domain_size);
        out[r] = in[i];
    }
}

static void bit_rev_identity_reference(fr_t *out, uint32_t lg_domain_size)
{
    const size_t domain_size = static_cast<size_t>(1) << lg_domain_size;

    for (index_t i = 0; i < domain_size; i++) {
        // Independent base-two digit arithmetic, no production helper calls.
        index_t value = i, reversed = 0;
        for (uint32_t digit = 0; digit < lg_domain_size; ++digit) {
            reversed = reversed * 2 + value % 2;
            value /= 2;
        }
        out[i] = static_cast<fr_t>(reversed);
    }
}

static bool bit_permute(const int lg_domain_size, const int repeat)
{
    assert(lg_domain_size <= MAX_LG_DOMAIN_SIZE);
    const size_t domain_size = static_cast<size_t>(1) << lg_domain_size;

    if (domain_size > static_cast<size_t>(std::numeric_limits<fr_t>::max())) {
        std::fprintf(stderr, "domain size does not fit in fr_t\n");
        return false;
    }

    std::printf("Domain size is %zu\n", domain_size);

    std::vector<fr_t> inout;
    std::vector<fr_t> expected;
    try {
        inout.resize(domain_size);
        expected.resize(domain_size);
    } catch (const std::bad_alloc &) {
        std::fprintf(stderr, "allocation failed for domain size %zu\n", domain_size);
        return false;
    }

    for (size_t i = 0; i < domain_size; i++) {
        inout[i] = static_cast<fr_t>(i);
        expected[i] = static_cast<fr_t>(i);
    }

    bit_rev_permutation(inout.data(), inout.data(), lg_domain_size);
    bit_rev_identity_reference(expected.data(), lg_domain_size);

    const int error = std::memcmp(expected.data(), inout.data(),
                                  sizeof(fr_t) * domain_size);
    std::printf("%s\n", error ? "FAIL" : "PASS");

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
        bit_rev_permutation(inout.data(), inout.data(), lg_domain_size);
    }

    auto end = std::chrono::steady_clock::now();
    const auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    const double average_us = repeat > 0 ? (time * 1e-3) / repeat : 0.0;
    std::printf("Average execution time of the kernel: %f (us)\n\n", average_us);

    // One initial permutation plus repeat timed permutations: reversal is an
    // involution. Check every final value outside the timed region.
    bool final_ok = true;
    for (size_t i = 0; i < domain_size; ++i) {
        const fr_t wanted = repeat % 2 ? static_cast<fr_t>(i) : expected[i];
        if (inout[i] != wanted) { final_ok = false; break; }
    }
    if (!final_ok) std::fprintf(stderr, "FAIL: post-timing permutation\n");
    return error == 0 && final_ok;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        std::printf("Usage: %s <repeat>\n", argv[0]);
        return 1;
    }

    char *end = nullptr;
    errno = 0;
    const long parsed = std::strtol(argv[1], &end, 10);
    if (errno || end == argv[1] || *end || parsed <= 0 ||
        parsed > std::numeric_limits<int>::max()) {
        std::fprintf(stderr, "repeat must be a positive integer\n");
        return 1;
    }
    const int repeat = static_cast<int>(parsed);
    bool ok = true;

    ok = bit_permute(10, repeat) && ok;
    ok = bit_permute(11, repeat) && ok;
    ok = bit_permute(15, repeat) && ok;
    ok = bit_permute(27, repeat) && ok;
    ok = bit_permute(28, repeat) && ok;

    return ok ? 0 : 1;
}
