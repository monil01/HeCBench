#ifndef BLAS_FP8GEMM_SERIAL_CLI_H
#define BLAS_FP8GEMM_SERIAL_CLI_H
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>

inline bool parse_repeat(int argc, char** argv, int& repeat) {
    if (argc != 2) {
        std::printf("Usage: %s <repeat>\n", argv[0]); return false;
    }
    char* end;
    errno = 0;
    const long value = std::strtol(argv[1], &end, 10);
    if (errno || end == argv[1] || *end || value <= 0 || value > INT_MAX) {
        std::fprintf(stderr, "Expected a positive integer repeat count.\n"); return false;
    }
    repeat = int(value);
    return true;
}
#endif
