#ifndef ADJACENT_SERIAL_KERNELS_H
#define ADJACENT_SERIAL_KERNELS_H
template <int BLOCK_THREADS>
void BlockAdjDiffKernel(const int*,int*,bool,int);
#endif
