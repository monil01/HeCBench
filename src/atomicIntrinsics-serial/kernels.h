#ifndef ATOMIC_INTRINSICS_KERNELS_H
#define ATOMIC_INTRINSICS_KERNELS_H
#include <cstddef>
template <class T> void testKernelSerial(T *data, size_t len);
extern template void testKernelSerial<int>(int*, size_t);
extern template void testKernelSerial<unsigned int>(unsigned int*, size_t);
#endif
