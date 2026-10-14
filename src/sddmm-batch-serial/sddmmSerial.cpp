#include "sddmmSerial.hpp"
#include <cstddef>

void prepare_b(int batches, int inner, int cols, const float* b, float* bt) {
  const size_t stride=static_cast<size_t>(inner)*cols;
  for (int batch=0; batch<batches; ++batch)
    for (int col=0; col<cols; ++col)
      for (int k=0; k<inner; ++k)
        bt[batch*stride+static_cast<size_t>(col)*inner+k]=
          b[batch*stride+static_cast<size_t>(k)*cols+col];
}

// CUDA_R_32F mathematical operation, alpha=1 and beta=0. The vendor's
// instruction/reduction order is unavailable. Use a deterministic FP32 forest
// of sixteen accumulators and a balanced FP32 merge (documented P1).
// Separate translation unit and no LTO: each timed call executes its full dots.
void sddmm_serial(int batches, int rows, int inner, int cols, int nnz,
                  const float* a, const float* bt, const int* offsets,
                  const int* columns, float* values) {
  const size_t a_stride=static_cast<size_t>(rows)*inner;
  const size_t b_stride=static_cast<size_t>(inner)*cols;
  for (int batch=0; batch<batches; ++batch) {
    const int* rowptr=offsets+static_cast<size_t>(batch)*(rows+1);
    const int* colidx=columns+static_cast<size_t>(batch)*nnz;
    for (int row=0; row<rows; ++row) {
      const float* ar=a+batch*a_stride+static_cast<size_t>(row)*inner;
      for (int p=rowptr[row]; p<rowptr[row+1]; ++p) {
        const float* bc=bt+batch*b_stride+static_cast<size_t>(colidx[p])*inner;
        float partial[16]={};
        for (int k=0; k<inner; ++k) {
          const float product=ar[k]*bc[k];
          partial[k%16]+=product;
        }
        for (int width=8; width>0; width/=2)
          for (int j=0; j<width; ++j) partial[j]+=partial[j+width];
        values[static_cast<size_t>(batch)*nnz+p]=partial[0];
      }
    }
  }
}
