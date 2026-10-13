// Plain CPU reference for the stable integer stream compaction in sc-cuda.
// Derived from University of Cordoba / University of Illinois (2016) sources;
// see LICENSE for the retained copyright, permissions and disclaimer.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <stdexcept>
#include <vector>
#include <unistd.h>

#ifndef REGISTERS
#define REGISTERS 32
#endif
static_assert(REGISTERS > 0, "REGISTERS must be positive");
static_assert(sizeof(int) == 4, "sc requires 32-bit integers");

struct Params {
    int n_gpu_threads = 256, n_gpu_blocks = 1024, n_threads = 4;
    int n_warmup = 5, n_reps = 100, in_size = 8388608;
    int compaction_factor = 50, remove_value = 0;
    float alpha = 0.1f;
};

static void usage() {
    std::fprintf(stderr,
        "Usage: ./main [options]\n"
        "  -h        help\n"
        "  -i <I>    device threads per block (default=256)\n"
        "  -g <G>    device blocks (default=1024)\n"
        "  -t <T>    host threads (default=4)\n"
        "  -w <W>    warmup iterations (default=5)\n"
        "  -r <R>    repetition iterations (default=100)\n"
        "  -a <A>    host fraction, 0..1 (default=0.1)\n"
        "  -n <N>    input size (default=8388608)\n"
        "  -c <C>    compaction factor, 0..100 (default=50)\n"
        "Worker and partition options are accepted; all work runs serially.\n");
}

static int integer(const char *s) {
    char *end = nullptr;
    errno = 0;
    long v = std::strtol(s, &end, 10);
    if (errno || end == s || *end || v < INT_MIN || v > INT_MAX)
        throw std::invalid_argument("invalid integer argument");
    return static_cast<int>(v);
}

static Params parse_args(int argc, char **argv) {
    Params p;
    int opt;
    while ((opt = getopt(argc, argv, "hi:g:t:w:r:a:n:c:")) != -1) {
        switch (opt) {
        case 'h': usage(); std::exit(0);
        case 'i': p.n_gpu_threads = integer(optarg); break;
        case 'g': p.n_gpu_blocks = integer(optarg); break;
        case 't': p.n_threads = integer(optarg); break;
        case 'w': p.n_warmup = integer(optarg); break;
        case 'r': p.n_reps = integer(optarg); break;
        case 'n': p.in_size = integer(optarg); break;
        case 'c': p.compaction_factor = integer(optarg); break;
        case 'a': {
            char *end = nullptr;
            errno = 0;
            // Match source atof-to-float conversion.
            p.alpha = static_cast<float>(std::strtod(optarg, &end));
            if (errno || end == optarg || *end || !std::isfinite(p.alpha))
                throw std::invalid_argument("invalid partition fraction");
            break;
        }
        default: throw std::invalid_argument("unrecognized option");
        }
    }
    if (optind != argc || p.in_size < 0 || p.in_size > INT_MAX - 2 ||
        p.compaction_factor < 0 || p.compaction_factor > 100 ||
        p.n_warmup < 0 || p.n_reps < 0 ||
        static_cast<long long>(p.n_warmup) + p.n_reps < 1 ||
        static_cast<long long>(p.n_warmup) + p.n_reps > INT_MAX ||
        p.n_gpu_threads <= 0 || p.n_gpu_blocks < 0 || p.n_threads < 0)
        throw std::invalid_argument("invalid size, iteration count, or worker count");
#ifndef DYNAMIC_PARTITION
    if (p.alpha < 0.0f || p.alpha > 1.0f)
        throw std::invalid_argument("alpha must be between 0 and 1 (DP=no)");
#endif
    if ((p.alpha == 0.0f && p.n_gpu_blocks == 0) ||
        (p.alpha == 1.0f && p.n_threads == 0) ||
        (p.alpha > 0.0f && p.alpha < 1.0f &&
         (p.n_gpu_blocks == 0 || p.n_threads == 0)) ||
        ((p.alpha < 0.0f || p.alpha > 1.0f) &&
         p.n_gpu_blocks == 0 && p.n_threads == 0) ||
        (p.n_gpu_blocks > 0 && p.n_gpu_threads > 256))
        throw std::invalid_argument("invalid source worker configuration");
    return p;
}

static size_t retained_size(const Params &p) {
    return static_cast<size_t>(static_cast<long long>(p.in_size) *
                               p.compaction_factor / 100);
}

static void read_input(std::vector<int> &input, const Params &p) {
    std::srand(123);
    std::fill(input.begin(), input.end(), p.remove_value);
    size_t remaining = retained_size(p);
    while (remaining > 0) {
        // Preserve the source float arithmetic, including possible x == N.
        int x = static_cast<int>(p.in_size *
                    (static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX)));
        if (x < p.in_size && input[x] == p.remove_value) {
            input[x] = x + 2;
            --remaining;
        }
    }
}

// Serial equivalent of host_sc's tile load, count, prefix offset and scatter.
// Scratch protects in-place stores; offsets accumulate in input tile order.
static size_t compact(std::vector<int> &data, int value, std::vector<int> &tile) {
    size_t output = 0;
    for (size_t base = 0; base < data.size();) {
        size_t count = std::min(tile.size(), data.size() - base);
        std::copy_n(data.begin() + base, count, tile.begin());
        for (size_t j = 0; j < count; ++j)
            if (tile[j] != value) data[output++] = tile[j];
        base += count;
    }
    return output;
}

// Independent out-of-place oracle. Also retain the source normalized L1 check;
// integer output must match exactly, a stricter requirement than L1 < 1e-6.
static bool verify(const std::vector<int> &out, const std::vector<int> &backup,
                   size_t count, const Params &p) {
    std::vector<int> reference;
    reference.reserve(retained_size(p));
    std::copy_if(backup.begin(), backup.end(), std::back_inserter(reference),
                 [=](int v) { return v != p.remove_value; });
    if (count != retained_size(p) || count != reference.size()) return false;
    double delta = 0.0, ref = 0.0;
    bool exact = true;
    for (size_t j = 0; j < count; ++j) {
        exact = exact && out[j] == reference[j];
        delta += std::abs(static_cast<double>(out[j]) - reference[j]);
        ref += std::abs(static_cast<double>(reference[j]));
    }
    return exact && delta / (ref == 0.0 ? 1.0 : ref) < 1e-6;
}

int main(int argc, char **argv) {
    try {
        const Params p = parse_args(argc, argv);
        std::vector<int> data(p.in_size);
        read_input(data, p);
        const std::vector<int> backup = data;
        std::vector<int> tile(static_cast<size_t>(p.n_gpu_threads) * REGISTERS);
        size_t count = 0;
        // Source times reset and compaction for warmups AND repetitions.
        const auto start = std::chrono::steady_clock::now();
        for (int rep = 0; rep < p.n_warmup + p.n_reps; ++rep) {
            std::copy(backup.begin(), backup.end(), data.begin());
            count = compact(data, p.remove_value, tile);
        }
        const auto end = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(end - start).count();
        std::printf("Total stream compaction time for %d iterations: %f (ms)\n",
                    p.n_warmup + p.n_reps, ms);
        const bool ok = verify(data, backup, count, p);
        std::printf("%s\n", ok ? "Test Passed" : "Test failed");
        return ok ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "sc-serial: %s\n", e.what());
        return 1;
    }
}
