// Serial translation of Andrej Karpathy's qkv CUDA benchmark (see LICENSE).
#include <algorithm>
#include <cerrno>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

static size_t product(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() / b)
        throw std::runtime_error("Dimension overflow");
    return a * b;
}

static int positive(const char* arg) {
    char* end = nullptr;
    errno = 0;
    long value = std::strtol(arg, &end, 10);
    if (errno || end == arg || *end || value <= 0 || value > 2147483647L)
        throw std::runtime_error("Arguments must be positive integers");
    return static_cast<int>(value);
}

static void random_fill(std::vector<float>& a) {
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = std::rand() / static_cast<float>(RAND_MAX) * 2.f - 1.f;
}

// wt[k,oc] is a host layout copy of weight[oc,k]. Blocking output channels
// keeps the reference affordable without changing any output's reduction order.
// No fast math, parallelism, BLAS, or explicit SIMD is used.
static void forward(int kernel, float* out, const float* inp,
                    const float* wt, const float* bias, size_t BT, int C, int OC) {
    const int width = kernel == 4 ? 8 : 32;
    for (size_t row = 0; row < BT; ++row) {
        for (int col = 0; col < OC; col += width) {
            const int count = std::min(width, OC - col);
            float acc[32] = {};
            if (bias && (kernel == 1 || kernel == 4))
                for (int j = 0; j < count; ++j) acc[j] = bias[col + j];
            // CUDA kernel4 rotates each 32-channel chunk by si_start % 32,
            // where tx = (row % 128)/8 and ty = (col % 128)/8.
            const int rotation = kernel == 4 ?
                (4 * (16 * ((col % 128) / 8) + (row % 128) / 8)) % 32 : 0;
            for (int base = 0; base < C; base += 32) {
                const int n = std::min(32, C - base);
                for (int s = 0; s < n; ++s) {
                    const int k = base + (s + rotation) % n;
                    const float x = inp[row * C + k];
                    const float* w = wt + static_cast<size_t>(k) * OC + col;
                    for (int j = 0; j < count; ++j) {
                        if (kernel == 1 || kernel == 4)
                            acc[j] = std::fma(x, w[j], acc[j]);
                        else
                            acc[j] += x * w[j];
                    }
                }
            }
            for (int j = 0; j < count; ++j) {
                if (bias && (kernel == 2 || kernel == 3)) acc[j] += bias[col+j];
                out[row * OC + col + j] = acc[j];
            }
        }
    }
}

// Independent oracle: original row-major weights, unblocked double dot products.
// Validate every output, never a second call to forward. The source's tolerance
// is 0.1 + FLT_EPSILON*abs(reference). Double removes oracle rounding ambiguity.
static bool validate(const float* out, const float* inp, const float* weight,
                     const float* bias, size_t BT, int C, int OC) {
    int faults = 0;
    for (size_t row = 0; row < BT; ++row) {
        for (int col = 0; col < OC; ++col) {
            double expected = bias ? bias[col] : 0.0;
            for (int k = 0; k < C; ++k)
                expected += static_cast<double>(inp[row*C+k]) *
                            static_cast<double>(weight[static_cast<size_t>(col)*C+k]);
            const size_t index = row * OC + col;
            if (!std::isfinite(out[index]) ||
                std::abs(expected - out[index]) > 0.1f + std::abs(expected)*FLT_EPSILON) {
                std::printf("Mismatch of out at %zu: CPU_ref: %f vs serial: %f\n",
                            index, expected, out[index]);
                if (++faults == 10) return false;
            }
        }
    }
    return faults == 0;
}

int main(int argc, char** argv) {
    try {
        if (argc > 7) throw std::runtime_error("Usage: main [kernel [B T C OC repeats]]");
        const int kernel = argc > 1 ? positive(argv[1]) : 1;
        if (kernel > 4) { std::puts("Invalid kernel number"); return 1; }
        const int B = argc > 2 ? positive(argv[2]) : 4;
        const int T = argc > 3 ? positive(argv[3]) : 1024;
        const int C = argc > 4 ? positive(argv[4]) : 768;
        const int OC = argc > 5 ? positive(argv[5]) : 2304;
        const int repeats = argc > 6 ? positive(argv[6]) : 100;
        const size_t BT = product(B, T);
        std::vector<float> inp(product(BT, C)), weight(product(OC, C)), bias(OC);
        std::vector<float> out(product(BT, OC)), wt(weight.size());
        std::srand(0);
        random_fill(inp);
        random_fill(weight);
        random_fill(bias);
        for (int k = 0; k < C; ++k)
            for (int col = 0; col < OC; ++col)
                wt[static_cast<size_t>(k)*OC+col] = weight[static_cast<size_t>(col)*C+k];
        std::puts("Device 0: serial CPU");
        std::puts("enable_tf32: 0");
        std::printf("Using kernel %d\n", kernel);
        forward(kernel, out.data(), inp.data(), wt.data(), bias.data(), BT, C, OC);
        if (!validate(out.data(), inp.data(), weight.data(), bias.data(), BT, C, OC)) return 1;
        std::puts("All results match. Starting benchmarks.\n");
        std::fflush(stdout);
        double elapsed = 0;
        for (int r = 0; r < repeats; ++r) {
            const auto start = std::chrono::steady_clock::now();
            forward(kernel, out.data(), inp.data(), wt.data(), bias.data(), BT, C, OC);
            const auto stop = std::chrono::steady_clock::now();
            elapsed += std::chrono::duration<double, std::milli>(stop-start).count();
        }
        const double ms = elapsed / repeats;
        const float tflops = static_cast<float>(B)*T*C*OC*2 / static_cast<float>(ms)*1e3f/1e12f;
        std::printf("time %.4f ms | tflops %.2f\n", ms, tflops);
        // Consume and recheck the last timed output outside the timed region.
        return validate(out.data(), inp.data(), weight.data(), bias.data(), BT, C, OC) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qkv: %s\n", e.what());
        return 1;
    }
}
