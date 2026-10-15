#ifndef BACKPROP_TRAINING_H
#define BACKPROP_TRAINING_H
#include "backprop.h"
float *production_train(BPNN *net,float *flat_weights,const float *initial_old,
                        float *partial,float *eo,float *eh);
#endif
