#ifndef ATOMIC_REDUCTION_SERIAL_KERNEL_H
#define ATOMIC_REDUCTION_SERIAL_KERNEL_H
#include <climits>
static_assert(sizeof(int)==4&&CHAR_BIT==8,"Original reduction int32/byte ABI required");
int reduction1(const int* array,int arrayLength);
int reduction2(const int* array,int arrayLength);
int reduction4(const int* array,int arrayLength);
int reduction8(const int* array,int arrayLength);
int reduction16(const int* array,int arrayLength);
#endif
