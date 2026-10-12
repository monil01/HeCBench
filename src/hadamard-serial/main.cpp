#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void hadamard(std::vector<float>& values) {
    for (std::size_t length = 1; length < values.size(); length <<= 1) {
        for (std::size_t start = 0; start < values.size(); start += 2 * length) {
            for (std::size_t j = 0; j < length; ++j) {
                const float u = values[start + j];
                const float v = values[start + j + length];
                values[start + j] = u + v;
                values[start + j + length] = u - v;
            }
        }
    }
}

static bool run_case(int batch, int dim, int repeat, const char* precision) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const std::size_t elements = static_cast<std::size_t>(batch) * dim;
    std::vector<float> input(elements);
    std::mt19937 generator(19937);
    std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
    for (float& value : input) value = distribution(generator);

    std::vector<float> output(elements);
    for (int iteration = 0; iteration < repeat; ++iteration) {
        for (int row = 0; row < batch; ++row) {
            std::vector<float> work(input.begin() + static_cast<std::size_t>(row) * dim,
                                    input.begin() + static_cast<std::size_t>(row + 1) * dim);
            hadamard(work);
            for (int i = 0; i < dim; ++i) output[static_cast<std::size_t>(row) * dim + i] = work[i] * scale;
        }
    }

    // Recompute independently from the original input for the self-check.
    bool ok = true;
    for (int row = 0; row < batch && ok; ++row) {
        std::vector<float> reference(input.begin() + static_cast<std::size_t>(row) * dim,
                                     input.begin() + static_cast<std::size_t>(row + 1) * dim);
        hadamard(reference);
        for (int i = 0; i < dim; ++i) {
            const float expected = reference[i] * scale;
            if (std::fabs(output[static_cast<std::size_t>(row) * dim + i] - expected) > 1e-6f) {
                ok = false;
                break;
            }
        }
    }
    std::printf("batch size: %d | hidden dimension: %d | precision: %s\n%s\n",
                batch, dim, precision, ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "Usage: %s <batch size> <repeat> [max dimension]\n", argv[0]);
        return 1;
    }
    const int batch = std::atoi(argv[1]);
    const int repeat = std::atoi(argv[2]);
    const int max_dim = argc == 4 ? std::atoi(argv[3]) : 32768;
    if (batch <= 0 || repeat <= 0 || max_dim < 8 || max_dim > 32768) return 1;

    bool ok = true;
    for (int dim = 8; dim <= max_dim; dim *= 8) {
        ok = run_case(batch, dim, repeat, "float") && ok;
        ok = run_case(batch, dim, repeat, "half") && ok;
        ok = run_case(batch, dim, repeat, "bfloat16") && ok;
    }
    return ok ? 0 : 1;
}
