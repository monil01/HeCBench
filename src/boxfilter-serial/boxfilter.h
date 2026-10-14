#ifndef BOXFILTER_SERIAL_H
#define BOXFILTER_SERIAL_H
#include <vector>
void BoxFilterHost(unsigned int *,unsigned int *,unsigned int *,int,int,int,float);
void BoxFilterSerial(unsigned int *,unsigned int *,unsigned int *,int,int,int,float,int);
std::vector<unsigned int> loadImage(const char *,unsigned &,unsigned &);
#endif
