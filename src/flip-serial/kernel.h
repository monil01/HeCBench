#ifndef FLIP_SERIAL_KERNEL_H
#define FLIP_SERIAL_KERNEL_H
#include <cstdint>
template <typename scalar_t>
void flip_kernel(
    const scalar_t* in_tensor,
          scalar_t* out_tensor,
    int64_t  n,
    const int64_t* flip_dims,
    const int64_t  flip_dims_size,
    const int64_t* strides,
    const int64_t* strides_contiguous,
    const int64_t* shape,
    const int64_t  total_dims) ;
#endif
