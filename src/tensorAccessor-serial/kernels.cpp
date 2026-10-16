// Direct source CUDA accessor bodies on contiguous row-major host storage.
#include "kernels.h"
static std::uint64_t raw_calls, packed_calls;
void raw_accessor_kernel(std::int64_t rows, std::int64_t cols, float* result,
    const float* matrix, const float* vector) {
    for (std::int64_t i = 0; i < rows; ++i) {
        float val = 0.f;
        for (std::int64_t j = 0; j < cols; ++j)
            val += matrix[i * cols + j] * vector[j];
        result[i] = val;
    }
    ++raw_calls;
}
void tensor_packed_accessor_kernel(std::int64_t rows, std::int64_t cols,
    float* result, const float* matrix, const float* vector) {
    for (std::int64_t i = 0; i < rows; ++i) {
        const float* row =
            matrix + i * cols; // Source sizes={rows,cols},strides={cols,1}.
        float val = 0.f;
        for (std::int64_t j = 0; j < cols; ++j)
            val += row[j] * vector[j];
        result[i] = val;
    }
    ++packed_calls;
}
std::uint64_t accessor_calls(bool packed) {
    return packed ? packed_calls : raw_calls;
}
