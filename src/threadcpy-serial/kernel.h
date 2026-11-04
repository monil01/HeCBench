#pragma once
#include <cstddef>
#include <cstdint>
// Original CUDA packet shape, projected with scalar components, not intrinsics.
template <typename T,int VEC_SIZE>
struct alignas(sizeof(T)*VEC_SIZE) data_t {T data[VEC_SIZE];};
template <typename T>
void threads_copy_kernel_base(const T *in,T *out,size_t n);
template <typename T,int vec_size>
void threads_copy_kernel(const T *in,T *out,size_t n);
struct KernelCalls {uint64_t base,packet;};
void reset_kernel_calls();
KernelCalls kernel_calls();
