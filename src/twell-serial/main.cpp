#include "twell.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

struct Args {
    int hidden = 2048, intermediate = 8192, batch = 2, seq = 2048;
    int layers = 16, reps = 50, warmup = 10;
    bool high_precision = false, smoke = false;
    float gate_bias = -.0013f;
};
static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            return argv[++i];
        };
        if (k == "--hidden") a.hidden = std::atoi(next());
        else if (k == "--intermediate") a.intermediate = std::atoi(next());
        else if (k == "--batch") a.batch = std::atoi(next());
        else if (k == "--seq") a.seq = std::atoi(next());
        else if (k == "--layers") a.layers = std::atoi(next());
        else if (k == "--reps") a.reps = std::atoi(next());
        else if (k == "--warmup") a.warmup = std::atoi(next());
        else if (k == "--gate-bias") a.gate_bias = float(std::atof(next()));
        else if (k == "--high-precision") a.high_precision = true;
        else if (k == "--smoke") a.smoke = true;
        else if (k == "--help" || k == "-h") {
            std::printf("Usage: %s [options]\n"
                        "  --hidden N         hidden size / OUT_DIM (must be 2048)\n"
                        "  --intermediate N   intermediate / FEATURE_DIM (5632 or 8192)\n"
                        "  --batch N          batch size (default 2)\n"
                        "  --seq N            sequence length (default 2048)\n"
                        "  --layers N         gated MLP layers in stack (default 16)\n"
                        "  --reps N           timed reps (default 50)\n"
                        "  --warmup N         warmup reps (default 10)\n"
                        "  --high-precision   use fp32 fused gated path\n"
                        "  --gate-bias F      negative GATE bias for sparsity (default -0.0013)\n"
                        "  --smoke            distinct small test: M=2 hidden=2048 intermediate=512\n", argv[0]);
            std::exit(0);
        } else throw std::runtime_error("unknown argument: " + k);
    }
    if (a.smoke) { a.hidden = 2048; a.intermediate = 512; a.batch = 1; a.seq = 2; }
    if (a.batch <= 0 || a.seq <= 0 || a.layers <= 0 || a.reps <= 0 || a.warmup < 0 || !std::isfinite(a.gate_bias))
        throw std::runtime_error("dimensions/layers/reps must be positive; warmup nonnegative; gate bias finite");
    size_t m = size_t(a.batch) * a.seq;
    if (!a.smoke) {
        if (a.hidden != 2048) throw std::runtime_error("--hidden must be 2048");
        if (a.intermediate != 5632 && a.intermediate != 8192)
            throw std::runtime_error("--intermediate must be 5632 or 8192");
        if (m % 256) throw std::runtime_error("batch*seq must be divisible by 256");
    }
    if (m > size_t(std::numeric_limits<int>::max())) throw std::runtime_error("too many tokens");
    return a;
}

static bool validate(const Args& a) {
    const size_t m = size_t(a.batch) * a.seq, n = m * a.hidden;
    const int d = a.hidden, f = a.intermediate;
    std::printf("Device: serial CPU\n");
    std::printf("Validate: M=%zu hidden=%d intermediate=%d gate_bias=%.5f precision=%s\n",
                m, d, f, a.gate_bias, a.high_precision ? "fp32" : "bf16");
    auto w = twell::weights(d, f, 0x11, 0x22, 0x33, a.gate_bias);
    auto x = twell::fill(n, 0x44, .50f, .25f);
    std::vector<twell::BF> ref(n), actual(n);
    std::vector<int> counts;
    twell::dense_reference(x, w, ref, counts, m, d, f);
    size_t total = 0; int max_tile = 0;
    for (int c : counts) { total += c; max_tile = std::max(max_tile, c); }
    std::printf("Gate sparsity: density=%.3f%%  avg_nnz/tile=%.1f  max_nnz/tile=%d (budget=31)\n",
                double(total) / (m * f) * 100, double(total) / counts.size(), max_tile);
    bool overflow = max_tile > 31;
    if (overflow)
        std::printf("WARNING: max_nnz/tile exceeds the 31-slot packed budget; TwELL is\n"
                    "         lossy in this regime. Increase |--gate-bias| for a valid test.\n");
    std::vector<uint32_t> packed(m * (f / 8));
    twell::layer(x, w, packed, actual, m, d, f, a.high_precision);
    double max_abs = 0, sum_abs = 0, sum_ref = 0, max_ref = 0;
    bool finite = true;
    for (size_t i = 0; i < n; ++i) {
        double r = twell::value(ref[i]), t = twell::value(actual[i]);
        finite = finite && std::isfinite(r) && std::isfinite(t);
        double delta = std::fabs(r - t);
        max_abs = std::max(max_abs, delta); sum_abs += delta;
        sum_ref += std::fabs(r); max_ref = std::max(max_ref, std::fabs(r));
    }
    double mean_abs = sum_abs / n, mean_ref = sum_ref / n;
    std::printf("\nCorrectness (TwELL %s vs fp32 reference)\n", a.high_precision ? "fp32" : "bf16");
    std::printf("  reference   : mean|out|=%.5f  max|out|=%.5f\n", mean_ref, max_ref);
    std::printf("  abs error   : mean=%.6f  max=%.6f\n", mean_abs, max_abs);
    std::printf("  rel error   : mean=%.4f%%  max(vs mean|out|)=%.4f%%\n",
                mean_abs / (mean_ref + 1e-12) * 100, max_abs / (mean_ref + 1e-12) * 100);
    bool pass = finite && !overflow && mean_abs / (mean_ref + 1e-12) < .03;
    std::printf("  RESULT      : %s\n", pass ? "PASS" : "FAIL");
    return pass;
}
static void benchmark(const Args& a) {
    size_t m = size_t(a.batch) * a.seq, n = m * a.hidden;
    int d = a.hidden, f = a.intermediate;
    std::printf("Device: serial CPU\n");
    std::printf("Config: tokens(M)=%zu hidden=%d intermediate=%d layers=%d reps=%d warmup=%d precision=%s gate_bias=%.5f\n",
                m, d, f, a.layers, a.reps, a.warmup, a.high_precision ? "fp32" : "bf16", a.gate_bias);
    std::vector<twell::Weights> w;
    for (int l = 0; l < a.layers; ++l)
        w.push_back(twell::weights(d, f, 0x1000U + l, 0x2000U + l, 0x3000U + l, a.gate_bias));
    auto act_a = twell::fill(n, 0xabcd, .50f, .25f);
    std::vector<twell::BF> act_b(n);
    std::vector<uint32_t> packed(m * (f / 8));
    // Pointers restart at act_a for every rep, exactly as main.cu. In particular,
    // an even-layer stack overwrites act_a: no reset between warmup/timed reps.
    auto stack = [&]() {
        auto* in = &act_a; auto* out = &act_b;
        for (int l = 0; l < a.layers; ++l) {
            twell::layer(*in, w[l], packed, *out, m, d, f, a.high_precision);
            std::swap(in, out);
        }
    };
    std::printf("Warmup (%d reps)...\n", a.warmup);
    for (int r = 0; r < a.warmup; ++r) stack();
    std::printf("Timing (%d reps)...\n", a.reps);
    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < a.reps; ++r) stack();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    double per = ms / a.reps;
    double flops = double(m) * f * (6.0 * d + 1) * a.layers;
    std::printf("\nResults\n  total time            : %.3f ms (%d reps)\n", ms, a.reps);
    std::printf("  per forward (stack)   : %.4f ms\n", per);
    std::printf("  per gated MLP layer   : %.4f ms\n", per / a.layers);
    std::printf("  input throughput      : %.1f tokens/s\n", m * 1000.0 / per);
    std::printf("  dense-equivalent perf : %.2f TFLOP/s\n", flops / (per / 1000) / 1e12);
}
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        Args a = parse(argc, argv);
        if (a.smoke) std::printf("SMOKE: reduced test, not the standard workload\n");
        if (!validate(a)) return 1;
        benchmark(a);
    } catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
    return 0;
}
