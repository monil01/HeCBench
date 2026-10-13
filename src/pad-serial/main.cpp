// Serial translation of pad-cuda. See LICENSE for upstream terms.
#include "padding.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <limits>
#include <new>
#include <unistd.h>

struct Params {
    int threads = 256, blocks = 8, hosts = 4, warmup = 5, reps = 1000;
    int rows = 1000, columns = 999, extra = 1;
    float alpha = 0.1f;
};

static void usage() {
    std::fprintf(stderr,
        "\nUsage: ./pad [options]\n"
        "  -h        help\n"
        "  -i <I>    logical device threads per block (default=256)\n"
        "  -g <G>    logical device blocks (default=8)\n"
        "  -t <T>    logical host threads (default=4)\n"
        "  -w <W>    warmup iterations (default=5)\n"
        "  -r <R>    repetition iterations (default=1000)\n"
        "  -a <A>    host partition fraction (default=0.1)\n"
        "  -m <M>    rows (default=1000)\n"
        "  -n <N>    columns (default=999)\n"
        "  -e <B>    extra columns (default=1)\n"
        "All tasks execute sequentially. Timing includes resets and warmups,\n"
        "as in the original driver. DP=yes accepts dynamic fractions.\n");
}

static bool integer(const char *text, int &value) {
    char *end;
    const long parsed = std::strtol(text, &end, 10);
    if (!*text || *end || parsed < 0 || parsed > INT_MAX) return false;
    value = static_cast<int>(parsed);
    return true;
}

// Independent source cpu_padding oracle, row-wise rather than tile-wise.
static bool verify(const std::vector<T> &output, std::vector<T> &reference,
                   const Params &p) {
    const std::size_t width = std::size_t(p.columns) + p.extra;
    for (int row = p.rows - 1; row >= 0; --row)
        for (std::size_t x = width; x-- > 0;)
            reference[std::size_t(row) * width + x] = x < std::size_t(p.columns)
                ? reference[std::size_t(row) * p.columns + x] : T(0);
    double difference = 0, norm = 0;
    for (std::size_t i = 0; i < output.size(); ++i) {
        if (!std::isfinite(output[i]) || !std::isfinite(reference[i])) return false;
        difference += std::fabs(output[i] - reference[i]);
        norm += std::fabs(reference[i]);
    }
    return norm == 0 ? difference == 0 : difference / norm < 1e-6;
}

int main(int argc, char **argv) {
    Params p;
    int opt;
    while ((opt = getopt(argc, argv, "hi:g:t:w:r:a:m:n:e:")) != -1) {
        if (opt == 'h') { usage(); return 0; }
        bool valid = true;
        switch (opt) {
        case 'i': valid = integer(optarg, p.threads); break;
        case 'g': valid = integer(optarg, p.blocks); break;
        case 't': valid = integer(optarg, p.hosts); break;
        case 'w': valid = integer(optarg, p.warmup); break;
        case 'r': valid = integer(optarg, p.reps); break;
        case 'm': valid = integer(optarg, p.rows); break;
        case 'n': valid = integer(optarg, p.columns); break;
        case 'e': valid = integer(optarg, p.extra); break;
        case 'a': {
            char *end;
            p.alpha = std::strtof(optarg, &end);
            valid = *optarg && !*end && std::isfinite(p.alpha);
            break;
        }
        default: valid = false;
        }
        if (!valid) { std::fprintf(stderr, "Invalid option value\n"); return 1; }
    }
    bool valid = optind == argc && p.rows > 0 && p.columns > 0 &&
                 p.threads > 0 && p.threads <= 256 &&
                 p.warmup <= INT_MAX - p.reps && p.warmup + p.reps > 0;
    if (p.alpha == 0) valid = valid && p.blocks > 0;
    else if (p.alpha == 1) valid = valid && p.hosts > 0;
    else if (p.alpha > 0 && p.alpha < 1)
        valid = valid && p.blocks > 0 && p.hosts > 0;
    else {
#ifdef DYNAMIC_PARTITION
        valid = valid && (p.blocks > 0 || p.hosts > 0);
#else
        valid = false;
#endif
    }
    const std::size_t width = std::size_t(p.columns) + p.extra;
    const std::size_t tile = std::size_t(p.threads) * REGISTERS;
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (!valid || width > maximum / std::size_t(p.rows) ||
        width * p.rows > maximum / sizeof(T) ||
        width * p.rows > maximum - tile) {
        std::fprintf(stderr, "Invalid dimensions, iteration count or workers\n");
        return 1;
    }
    try {
        const std::size_t size = width * p.rows;
        std::vector<T> matrix(size), backup(size), registers(tile);
        std::srand(123);
        for (std::size_t i = 0; i < std::size_t(p.rows) * p.columns; ++i)
            backup[i] = T(std::rand()) / RAND_MAX;
        // vector initialization supplies the source's zero-filled tail.
        const auto start = std::chrono::steady_clock::now();
        for (int rep = 0; rep < p.warmup + p.reps; ++rep) {
            std::memcpy(matrix.data(), backup.data(), size * sizeof(T));
            padding(matrix.data(), p.rows, p.columns, p.extra, registers);
        }
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        std::printf("Total padding execution time for %d iterations: %f (ms)\n",
                    p.warmup + p.reps, ms);
        const bool pass = verify(matrix, backup, p);
        std::puts(pass ? "Test Passed" : "Test failed");
        return pass ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "Allocation error: %s\n", error.what());
        return 1;
    }
}
