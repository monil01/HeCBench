// Explicitly separate bounded fixture. main.cpp always keeps the six CUDA
// dimensions; this executable shares the complete computation and checker.
#include <exception>
#include "cli.h"
#include "gemm.h"

int main(int argc, char** argv) {
    int repeat;
    if (!parse_repeat(argc, argv, repeat)) return 1;
    std::puts("Bounded smoke fixture (NOT standard workload)");
    const int shapes[6][3] = {{13, 7, 1280}, {7, 3, 8192}, {5, 11, 7168},
        {3, 9, 8192}, {8, 5, 8192}, {2, 3, 16384}};
    bool ok = true;
    try {
        for (int i = 0; i < 6; ++i) {
            const bool result = run_shape(shapes[i][0], shapes[i][1], shapes[i][2], repeat);
            ok = result && ok;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what()); return 1;
    }
    return ok ? 0 : 1;
}
