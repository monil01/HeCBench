/* Copyright 1993-2016 NVIDIA Corporation. All rights reserved.
 * Upstream source notice refers to the associated NVIDIA EULA; see NOTICE. */
#include "kernels.h"
// Keep these complete loops in a separate TU from the step definitions.
// No authored repeat collapse, closed form, cache, atomics or concurrency.
void gpu_phase(Word state[10],unsigned blocks,unsigned threads,int loops,Counters&counts){
  for(unsigned block=0;block<blocks;++block)
    for(unsigned lane=0;lane<threads;++lane){
      const Word tid=block*threads+lane;
      for(int i=0;i<loops;++i){gpu_step(state,tid,static_cast<Word>(i));++counts.visits;}
    }
}
void cpu_phase(Word state[10],unsigned lanes,int loops,Counters&counts){
  for(unsigned i=lanes;i<2*lanes;++i)
    for(int j=0;j<loops;++j){Attempts attempts=cpu_step(state,i,static_cast<Word>(j));++counts.visits;counts.max_attempts+=attempts.max;counts.min_attempts+=attempts.min;}
}
