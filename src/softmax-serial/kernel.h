#ifndef SOFTMAX_BASIC_SERIAL_KERNEL_H
#define SOFTMAX_BASIC_SERIAL_KERNEL_H
void softMax(int numSlice,int sliceSize,const float* input,float* output_gpu);
void softMax_cpu(int numSlice,int sliceSize,const float* src,float* dest);
#endif
