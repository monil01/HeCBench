#ifndef BSEARCH_SERIAL_KERNELS_H
#define BSEARCH_SERIAL_KERNELS_H
#include <cstddef>
// Original CUDA kernel template signatures, scalar host launch translation.
template <typename T>void kernel_BS(const T*,const T*,size_t*,size_t,size_t);
template <typename T>void kernel_BS2(const T*,const T*,size_t*,size_t,size_t);
template <typename T>void kernel_BS3(const T*,const T*,size_t*,size_t,size_t);
template <typename T>void kernel_BS4(const T*,const T*,size_t*,size_t,size_t);
#endif
