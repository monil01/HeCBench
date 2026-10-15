// Copyright © 2020 Intel Corporation
// SPDX-License-Identifier: MIT
#include "kernel.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
void bitonic_network(int* input,int n,int size){
  if(!input||n<0||n>=30||size!=(1<<n)){
    std::fprintf(stderr,"Invalid bitonic network geometry\n");std::exit(EXIT_FAILURE);
  }
    for (int step = 0; step < n; step++) {
      // for each step s, stage goes s, s-1, ..., 0
      for (int stage = step; stage >= 0; stage--) {
        // In each state, construct a number (num_seq) of bitonic sequences of
        // size seq_len (2, 4, ...) num_seq stores the number of bitonic sequences
        // at each stage. seq_len stores the length of the bitonic sequence at
        // each stage.
        int seq_len = pow(2, stage + 1);
        // Constant used in the kernel: 2**(step-stage).
        int two_power = 1 << (step - stage);

        // Offload the work to kernel.
        for (int i = 0; i < size; i++) {
          // Assign the bitonic sequence number.
          int seq_num = i / seq_len;

          // Variable used to identified the swapped element.
          int swapped_ele = -1;

          // Because the elements in the first half in the bitonic
          // sequence may swap with elements in the second half,
          // only the first half of elements in each sequence is
          // required (seq_len/2).
          int h_len = seq_len / 2;

          if (i < (seq_len * seq_num) + h_len) swapped_ele = i + h_len;

          // Check whether increasing or decreasing order.
          int odd = seq_num / two_power;

          // Boolean variable used to determine "increasing" or
          // "decreasing" order.
          bool increasing = ((odd % 2) == 0);

          // Swap the elements in the bitonic sequence if needed
          if (swapped_ele != -1) {
            if (((input[i] > input[swapped_ele]) && increasing) ||
                ((input[i] < input[swapped_ele]) && !increasing)) {
              int temp = input[i];
              input[i] = input[swapped_ele];
              input[swapped_ele] = temp;
            }
          }
        }
      }  // end stage
    }
}
