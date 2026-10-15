#ifndef ATOMIC_COST_KERNELS_H
#define ATOMIC_COST_KERNELS_H
// Existing original template families, instantiated in a separate opaque TU.
template <typename T> void woAtomicOnGlobalMem(T*, int size, int n);
template <typename T> void wiAtomicOnGlobalMem(T*, int size, int n);
extern template void woAtomicOnGlobalMem<double>(double*,int,int);
extern template void woAtomicOnGlobalMem<int>(int*,int,int);
extern template void woAtomicOnGlobalMem<float>(float*,int,int);
extern template void wiAtomicOnGlobalMem<double>(double*,int,int);
extern template void wiAtomicOnGlobalMem<int>(int*,int,int);
extern template void wiAtomicOnGlobalMem<float>(float*,int,int);
#endif
