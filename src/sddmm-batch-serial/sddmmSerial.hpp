#ifndef SDDMM_SERIAL_HPP
#define SDDMM_SERIAL_HPP

void prepare_b(int batches, int inner, int cols, const float* b, float* bt);
void sddmm_serial(int batches, int rows, int inner, int cols, int nnz,
                  const float* a, const float* bt, const int* offsets,
                  const int* columns, float* values);

#endif
