#ifndef BACKGROUND_SUBTRACT_SERIAL_KERNEL_H
#define BACKGROUND_SUBTRACT_SERIAL_KERNEL_H
#include <cstddef>
void findMovingPixels(std::size_t,const unsigned char*,const unsigned char*,const unsigned char*,const unsigned char*,unsigned char*);
void updateBackground(std::size_t,const unsigned char*,const unsigned char*,unsigned char*);
void updateThreshold(std::size_t,const unsigned char*,const unsigned char*,const unsigned char*,unsigned char*);
void merge(std::size_t,const unsigned char*,const unsigned char*,const unsigned char*,unsigned char*,unsigned char*);
#endif
