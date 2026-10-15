// Literal rotate_matrix_serial helper from src/matrix-rotate-omp/main.cpp.
// Standalone extraction: no nonserial includes, omp.h, driver or offload code.
#include "rotate.hpp"
void rotate_matrix_serial(float *matrix, const int n) {
  for (int layer = 0; layer < n / 2; ++layer) {
    int first = layer;
    int last = n - 1 - layer;
    for(int i = first; i < last; ++i) {
      int offset = i - first;
      float top = matrix[first*n+i];
      matrix[first*n+i] = matrix[(last-offset)*n+first];
      matrix[(last-offset)*n+first] = matrix[last*n+(last-offset)];
      matrix[last*n+(last-offset)] = matrix[i*n+last];
      matrix[i*n+last] = top;
    }
  }
}
uint64_t source_calls=0;
void source_rotate(float* matrix,int n){++source_calls;rotate_matrix_serial(matrix,n);}
