#ifndef BACKPROP_STATE_IO_H
#define BACKPROP_STATE_IO_H
#include "backprop.h"
#include <cstdio>
FILE *state_open(const BPNN *net);
bool state_record(FILE *file,unsigned phase,const BPNN *net,
                  const float *flat_weights,const float *flat_old,
                  const float *partials,float eo,float eh);
bool state_close(FILE *file);
#endif
