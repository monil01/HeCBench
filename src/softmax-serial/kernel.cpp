#include "kernel.h"
#include <cmath>
// Original OMP per-row body, scalar traversal; no work/precision changes.
void softMax(int numSlice,int sliceSize,const float* input,float* output_gpu){
      for (int i = 0; i < numSlice; i++) {
        float max_ = input[i * sliceSize];
        for (int j = 1; j < sliceSize; j++) {
          max_ = (max_ < input[i * sliceSize + j]) ? input[i * sliceSize + j] : max_;
        }
        float sum = 0;
        for (int j = 0; j < sliceSize; j++) {
          sum += expf(input[i * sliceSize + j] - max_);
        }
        for (int j = 0; j < sliceSize; j++) {
          output_gpu[i * sliceSize + j] = expf(input[i * sliceSize + j] - max_) / sum;
        }
      }
}
