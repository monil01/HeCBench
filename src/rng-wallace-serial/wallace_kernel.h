#ifndef WALLACE_SERIAL_KERNEL_H
#define WALLACE_SERIAL_KERNEL_H
#include <stdio.h>
#include <stdlib.h>
#include "constants.h"
void Hadamard4x4a(float &p,float &q,float &r,float &s);
void Hadamard4x4b(float &p,float &q,float &r,float &s);
// Native default is ALWAYS all16384blocks. Block argument is for test fixtures.
void rng_wallace(unsigned seed,float *pool,float *output,const float *corrections,
                 unsigned blocks=WALLACE_NUM_BLOCKS);
#endif
