#include "kernels.h"
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

static std::int64_t positive(const char* s) {
    char* end = nullptr;
    errno = 0;
    long long n = std::strtoll(s, &end, 10);
    if (errno || end == s || *end || n < 1)
        throw std::runtime_error("positive integer required");
    return n;
}

int main(int argc, char** argv) try {
    if (argc != 4) {
        std::printf("Usage: %s <number of rows> <number of columns> <repeat>\n",
            argv[0]);
        return 1;
    }
    const int64_t rows = positive(argv[1]);
    const int64_t cols = positive(argv[2]);
    const int64_t parsed_repeat = positive(argv[3]);
    if (parsed_repeat > INT_MAX || rows > INT64_MAX / cols ||
        std::uint64_t(rows) * cols > std::uint64_t(INT64_MAX) / sizeof(float) ||
        std::uint64_t(rows) * cols > SIZE_MAX / sizeof(float))
        throw std::runtime_error(
            "source dimensions/repeat/byte count overflow");
    const int repeat = int(parsed_repeat);
    const char* capture = std::getenv("TENSOR_ACCESSOR_CAPTURE");
    std::vector<float> warm(capture ? size_t(rows) : 0), raw(warm.size());
    std::vector<float> matrix(static_cast<size_t>(rows * cols));
    std::vector<float> vector(static_cast<size_t>(cols));
    std::vector<float> result(static_cast<size_t>(rows));
    std::vector<float> reference(static_cast<size_t>(rows));
    std::srand(123);
    for (float& value : matrix)
        value = std::rand() / static_cast<float>(RAND_MAX);
    for (float& value : vector)
        value = std::rand() / static_cast<float>(RAND_MAX);
    for (int64_t i = 0; i < rows; ++i)
        for (int64_t j = 0; j < cols; ++j)
            reference[i] += matrix[i * cols + j] * vector[j];

    std::printf("Warmup..\n");
    for (int i = 0; i < repeat; ++i) {
        tensor_packed_accessor_kernel(
            rows, cols, result.data(), matrix.data(), vector.data());
        raw_accessor_kernel(
            rows, cols, result.data(), matrix.data(), vector.data());
    }
    if (capture)
        warm = result;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i)
        raw_accessor_kernel(
            rows, cols, result.data(), matrix.data(), vector.data());
    auto end = std::chrono::steady_clock::now();
    double raw_us =
        std::chrono::duration<double, std::micro>(end - start).count() / repeat;
    std::printf(
        "Average execution time of raw_accessor_kernel: %f (us)\n", raw_us);
    if (capture)
        raw = result;
    start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i)
        tensor_packed_accessor_kernel(
            rows, cols, result.data(), matrix.data(), vector.data());
    end = std::chrono::steady_clock::now();
    double accessor_us =
        std::chrono::duration<double, std::micro>(end - start).count() / repeat;
    std::printf(
        "Average execution time of tensor_packed_accessor_kernel: %f (us)\n",
        accessor_us);
    bool ok = true;
    for (int64_t i = 0; i < rows; ++i)
        if (!std::isfinite(result[i]) || !std::isfinite(reference[i]) ||
            std::fabs(result[i] - reference[i]) > 1e-3f) {
            ok = false;
            break;
        }
    ok = ok && accessor_calls(false) == 2ULL * repeat &&
        accessor_calls(true) == 2ULL * repeat;
    if (capture) {
        FILE* f = std::fopen(capture, "wbx");
        if (!f)
            throw std::runtime_error("capture must be a new writable path");
        const std::uint64_t h[10] = {0x54414331, 1, std::uint64_t(rows),
            std::uint64_t(cols), unsigned(repeat), 256, 4,
            accessor_calls(false), accessor_calls(true),
            std::uint64_t(rows) * cols};
        bool io = std::fwrite(h, sizeof(h), 1, f) == 1;
        auto field = [&](const std::vector<float>& v) {
            if (std::fwrite(v.data(), 4, v.size(), f) != v.size())
                io = false;
        };
        field(matrix);
        field(vector);
        field(reference);
        field(warm);
        field(raw);
        field(result);
        if (std::fclose(f))
            io = false;
        if (!io)
            throw std::runtime_error("complete capture write/close failed");
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "tensorAccessor: %s\n", e.what());
    return 1;
}
