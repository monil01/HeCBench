#ifndef BITONIC_SORT_SERIAL_KERNEL_H
#define BITONIC_SORT_SERIAL_KERNEL_H
#include <climits>
static_assert(sizeof(int)==4&&CHAR_BIT==8,"Source sorting network requires int32/8-bit byte");
void bitonic_network(int* input,int n,int size);
#endif
