// Copyright 1993-2015 NVIDIA Corporation. All rights reserved.
// Please refer to the NVIDIA end user license agreement associated with
// the source matrixT-cuda/main.cu for terms governing its use.
#ifndef MATRIXT_SERIAL_KERNELS_H
#define MATRIXT_SERIAL_KERNELS_H
#include <cstddef>

constexpr int tile_dim = 16;
constexpr int block_rows = 16;
using Kernel = void (*)(float*, const float*, int, int);

inline void copy(float* out, const float* in, int width, int height) {
    for (size_t i = 0; i < size_t(width) * height; ++i) out[i] = in[i];
}

inline void copy_shared(float* out, const float* in, int width, int height) {
    for (int by = 0; by < height / tile_dim; ++by) {
        for (int bx = 0; bx < width / tile_dim; ++bx) {
            float tile[tile_dim][tile_dim];
            for (int y = 0; y < tile_dim; ++y)
                for (int x = 0; x < tile_dim; ++x)
                    tile[y][x] = in[size_t(by * tile_dim + y) * width + bx * tile_dim + x];
            // Complete the load phase before beginning the store phase.
            for (int y = 0; y < tile_dim; ++y)
                for (int x = 0; x < tile_dim; ++x)
                    out[size_t(by * tile_dim + y) * width + bx * tile_dim + x] = tile[y][x];
        }
    }
}

inline void transpose_coarse(float* out, const float* in, int width, int height) {
    for (int by = 0; by < height / tile_dim; ++by) {
        for (int bx = 0; bx < width / tile_dim; ++bx) {
            float tile[tile_dim][tile_dim + 1];
            for (int y = 0; y < tile_dim; ++y)
                for (int x = 0; x < tile_dim; ++x)
                    tile[y][x] = in[size_t(by * tile_dim + y) * width + bx * tile_dim + x];
            for (int y = 0; y < tile_dim; ++y)
                for (int x = 0; x < tile_dim; ++x)
                    out[size_t(bx * tile_dim + y) * height + by * tile_dim + x] = tile[y][x];
        }
    }
}

inline void transpose_fine(float* out, const float* in, int width, int height) {
    for (int by = 0; by < height / tile_dim; ++by) {
        for (int bx = 0; bx < width / tile_dim; ++bx) {
            float tile[tile_dim][tile_dim + 1];
            for (int y = 0; y < tile_dim; ++y)
                for (int x = 0; x < tile_dim; ++x)
                    tile[y][x] = in[size_t(by * tile_dim + y) * width + bx * tile_dim + x];
            for (int y = 0; y < tile_dim; ++y)
                for (int x = 0; x < tile_dim; ++x)
                    out[size_t(by * tile_dim + y) * width + bx * tile_dim + x] = tile[x][y];
        }
    }
}

inline void transpose_naive(float* out, const float* in, int width, int height) {
    for (int by = 0; by < height / tile_dim; ++by)
        for (int bx = 0; bx < width / tile_dim; ++bx)
            for (int y = 0; y < tile_dim; ++y)
                for (int x = 0; x < tile_dim; ++x) {
                    const int row = by * tile_dim + y, col = bx * tile_dim + x;
                    out[size_t(col) * height + row] = in[size_t(row) * width + col];
                }
}

inline void transpose_tile(float* out, const float* in, int width, int height,
                           int bx, int by, int stride) {
    float tile[tile_dim * (tile_dim + 1)];
    for (int y = 0; y < tile_dim; ++y)
        for (int x = 0; x < tile_dim; ++x)
            tile[y * stride + x] = in[size_t(by * tile_dim + y) * width + bx * tile_dim + x];
    for (int y = 0; y < tile_dim; ++y)
        for (int x = 0; x < tile_dim; ++x)
            out[size_t(bx * tile_dim + y) * height + by * tile_dim + x] = tile[x * stride + y];
}

inline void transpose_coalesced(float* out, const float* in, int width, int height) {
    for (int by = 0; by < height / tile_dim; ++by)
        for (int bx = 0; bx < width / tile_dim; ++bx)
            transpose_tile(out, in, width, height, bx, by, tile_dim);
}

inline void transpose_pad(float* out, const float* in, int width, int height) {
    for (int by = 0; by < height / tile_dim; ++by)
        for (int bx = 0; bx < width / tile_dim; ++bx)
            transpose_tile(out, in, width, height, bx, by, tile_dim + 1);
}

inline void transpose_swizzle(float* out, const float* in, int width, int height) {
    for (int by = 0; by < height / tile_dim; ++by) {
        for (int bx = 0; bx < width / tile_dim; ++bx) {
            float tile[tile_dim][tile_dim];
            for (int y = 0; y < tile_dim; ++y)
                for (int x = 0; x < tile_dim; ++x)
                    tile[y][x ^ y] = in[size_t(by * tile_dim + y) * width + bx * tile_dim + x];
            for (int y = 0; y < tile_dim; ++y)
                for (int x = 0; x < tile_dim; ++x)
                    out[size_t(bx * tile_dim + y) * height + by * tile_dim + x] = tile[x][x ^ y];
        }
    }
}

inline void transpose_diagonal(float* out, const float* in, int width, int height) {
    const int gx = width / tile_dim, gy = height / tile_dim;
    for (int by = 0; by < gy; ++by) {
        for (int bx = 0; bx < gx; ++bx) {
            int reordered_x, reordered_y;
            if (width == height) {
                reordered_y = bx;
                reordered_x = (bx + by) % gx;
            } else {
                const int bid = bx + gx * by;
                reordered_y = bid % gy;
                reordered_x = (bid / gy + reordered_y) % gx;
            }
            transpose_tile(out, in, width, height, reordered_x, reordered_y, tile_dim + 1);
        }
    }
}

inline const char* kernel_name(int k) {
    static const char* names[] = {"simple memory copy  ", "shared memory copy  ",
        "coarse-grained      ", "fine-grained        ", "transpose naive     ",
        "transpose coalesced ", "transpose smem pad  ", "transpose swizzle   ",
        "transpose diagonal  "};
    return names[k];
}

inline Kernel kernel_function(int k) {
    static const Kernel functions[] = {copy, copy_shared, transpose_coarse,
        transpose_fine, transpose_naive, transpose_coalesced, transpose_pad,
        transpose_swizzle, transpose_diagonal};
    return functions[k];
}
#endif
