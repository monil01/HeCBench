#pragma once
#include <cstdlib>
#include <new>
// Literal local helper extraction from ../groupnorm-cuda/common.h; BSD-3-Clause.
inline float* make_random_float(size_t N) {
    float* arr = (float*)malloc(N * sizeof(float));
    if (!arr) throw std::bad_alloc();
    for (size_t i = 0; i < N; i++) {
        arr[i] = rand() / (float)RAND_MAX * 2.f - 1.f;
    }
    return arr;
}
inline int max_int(int a, int b) { return a > b ? a : b; }
inline int min_int(int a, int b) { return a < b ? a : b; }
