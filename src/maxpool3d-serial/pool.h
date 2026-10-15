#ifndef SERIAL_POOL_H
#define SERIAL_POOL_H
#include <cstddef>
void pool_kernel(const float *,float *,int,int,int);
void pool_source(const float *,float *,int,int,int);
bool pool_capture(const float *,const float *,const float *,int,int,int,int);
#endif
