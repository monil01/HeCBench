#ifndef PHMM_KERNEL_H
#define PHMM_KERNEL_H
#include "constants_types.h"
void pair_HMM_forward(int teams,int threads,int cur_i,int cur_j,
    const fArray *forward_matrix_in,const tArray *transitions,
    const fArray *emissions,const lArray *likelihood,
    const sArray *start_transitions,fArray *forward_matrix_out);
#endif

