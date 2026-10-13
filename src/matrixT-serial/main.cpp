#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>
#include "kernels.h"
#include "reference.h"

static void show_help() {
    std::printf("\nCommand line options\n");
    std::printf("\t<row_dim_size> (matrix row    dimensions)\n");
    std::printf("\t<col_dim_size> (matrix column dimensions)\n");
    std::printf("\t<repeat> (kernel execution count)\n");
}

static bool parse_positive(const char* text, int& result) {
    char* end;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno || text == end || *end || value <= 0 || value > INT_MAX) return false;
    result = int(value);
    return true;
}

int main(int argc, char** argv) {
    if (argc != 4) { show_help(); return 0; }
    int width, height, repeat;
    if (!parse_positive(argv[1], width) || !parse_positive(argv[2], height) || !parse_positive(argv[3], repeat)) {
        std::fprintf(stderr, "Expected positive integer dimensions and repeat count.\n"); return 1;
    }
    if (width != height) {
        std::printf("Error: non-square matrices (row_dim_size(%d) != col_dim_size(%d))\nExiting...\n\n", width, height);
        return 1;
    }
    if (width % tile_dim || height % tile_dim) {
        std::printf("Matrix size must be integral multiple of tile size\nExiting...\n\n"); return 1;
    }
    const size_t count = size_t(width) * height;
    if (count > INT_MAX) {
        std::fprintf(stderr, "Matrix element count exceeds source signed-index range.\n"); return 1;
    }
    try {
        std::vector<float> input(count), output(count), transpose_gold(count);
        for (size_t i = 0; i < count; ++i) input[i] = float(i);
        // Original CPU transpose reference, outside every timed region.
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                transpose_gold[size_t(x) * height + y] = input[size_t(y) * width + x];
        std::printf("\nMatrix size: %dx%d (%dx%d tiles), tile size: %dx%d, block size: %dx%d\n\n",
                    width, height, width / tile_dim, height / tile_dim,
                    tile_dim, tile_dim, tile_dim, block_rows);
        std::fflush(stdout);
        bool success = true;
        for (int k = 0; k < 9; ++k) {
            const Kernel kernel = kernel_function(k);
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < repeat; ++i) kernel(output.data(), input.data(), width, height);
            const auto end = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(end - start).count() / repeat;
            std::printf("Average kernel (%s) execution time: %f (us)\n", kernel_name(k), us);
            bool ok = true;
            for (size_t i = 0; i < count; ++i) {
                const float expected = k <= 1 ? input[i] :
                    (k <= 3 ? input[source_index(k, i, width)] : transpose_gold[i]);
                if (!std::isfinite(output[i]) || std::fabs(expected - output[i]) > 0.01f) { ok = false; break; }
            }
            if (!ok) { std::printf("*** %s kernel FAILED ***\n", kernel_name(k)); success = false; }
            std::fflush(stdout);
        }
        std::printf("%s\n", success ? "PASS" : "FAIL");
        return success ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what()); return 1;
    }
}
