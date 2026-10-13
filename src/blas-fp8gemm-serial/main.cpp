#include <exception>
#include "cli.h"
#include "gemm.h"

int main(int argc, char** argv) {
    int repeat;
    if (!parse_repeat(argc, argv, repeat)) return 1;
    const int shapes[6][3] = {{16384, 8192, 1280}, {16384, 1024, 8192},
        {16384, 8192, 7168}, {16384, 3584, 8192}, {8192, 8192, 8192},
        {16384, 16384, 16384}};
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
