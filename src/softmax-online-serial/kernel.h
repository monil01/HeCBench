#ifndef SOFTMAX_ONLINE_SERIAL_KERNEL_H
#define SOFTMAX_ONLINE_SERIAL_KERNEL_H

// Plain host translation of the OpenMP benchmark's two kernels.
void softmax_forward(int kernel_num, float* out, const float* inp, int N, int C,
                     int block_size);
#endif
