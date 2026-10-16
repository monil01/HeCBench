#ifndef SERIAL_TENSOR_ACCESSOR_KERNELS_H
#define SERIAL_TENSOR_ACCESSOR_KERNELS_H
#include <cstdint>
void raw_accessor_kernel(std::int64_t rows, std::int64_t cols, float* result,
    const float* matrix, const float* vector);
void tensor_packed_accessor_kernel(std::int64_t rows, std::int64_t cols,
    float* result, const float* matrix, const float* vector);
std::uint64_t accessor_calls(bool packed);
#endif
