#ifndef POPCOUNT_SERIAL_KERNEL_H
#define POPCOUNT_SERIAL_KERNEL_H
#include <climits>
static_assert(sizeof(unsigned long)==8 && CHAR_BIT==8 && sizeof(int)==4,
              "Original popcount requires LP64/8-bit byte/32-bit int");
void pc1(const unsigned long*,int*,int);
void pc2(const unsigned long*,int*,int);
void pc3(const unsigned long*,int*,int);
void pc4(const unsigned long*,int*,int);
void pc5(const unsigned long*,int*,int);
void pc6(const unsigned long*,int*,int);
#endif
