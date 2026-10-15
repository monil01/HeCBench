// Original ../atomicCost-omp/main.cpp loop bodies, only pragmas removed.
#include "kernels.h"
template <typename T>
void woAtomicOnGlobalMem(T* result, int size, int n)
{
  for (unsigned int tid = 0; tid < (unsigned int)n; tid++) {
    for ( unsigned int i = tid * size; i < (tid + 1) * size; i++) {
      result[tid] += i % 2;
    }
  }
}
template <typename T>
void wiAtomicOnGlobalMem(T* result, int size, int n)
{
  for (unsigned int tid = 0; tid < (unsigned int)n; tid++) {
    for ( unsigned int i = tid * size; i < (tid + 1) * size; i++) {
      result[tid] += i % 2;
    }
  }
}
template void woAtomicOnGlobalMem<double>(double*,int,int);
template void woAtomicOnGlobalMem<int>(int*,int,int);
template void woAtomicOnGlobalMem<float>(float*,int,int);
template void wiAtomicOnGlobalMem<double>(double*,int,int);
template void wiAtomicOnGlobalMem<int>(int*,int,int);
template void wiAtomicOnGlobalMem<float>(float*,int,int);
