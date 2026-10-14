#ifndef MEDIANFILTER_SERIAL_H
#define MEDIANFILTER_SERIAL_H
#include <vector>
#include <cstddef>
extern "C" void MedianFilterHost(unsigned int *,unsigned int *,int,int);
double MedianFilterSerial(const unsigned int *,unsigned int *,int,int);
std::vector<unsigned int> loadImage(const char *,unsigned &,unsigned &);
#endif
