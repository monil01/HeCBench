#ifndef BACKPROP_SERIAL_KERNELS_H
#define BACKPROP_SERIAL_KERNELS_H
#include "backprop.h"
void forward_teams(const float *input,float *weights,float *partials,int in,int hid);
void adjust_teams(const float *input,float *weights,const float *delta,float *old,int in,int hid);
#endif
