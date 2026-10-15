/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include "kernel.h"
#include <algorithm>

void call_TaskQueue_gpu(int blocks,int threads,const task_t* task_queue,
                        int* data_queue,int* consumed,int iterations,int offset,
                        int queue_size,QueueTrace& trace) {
  std::fill(trace.owner.begin(),trace.owner.end(),-1);
  std::fill(trace.visits.begin(),trace.visits.end(),0);
  trace.additions=0;
  // Canonical lane-zero atomic captures: all initial teams in ascending order.
  for(int block=0;block<blocks;++block) {
    TeamState& shared=trace.team[block];
    shared.next=(*consumed)++;
    shared.task=shared.next<queue_size ? task_queue[shared.next] : task_t{-1,0};
  }
  bool any;
  do {
    any=false;
    for(int block=0;block<blocks;++block) {
      TeamState& shared=trace.team[block];
      if(shared.next>=queue_size) continue;
      any=true;
      const task_t task=shared.task; // Published by lane zero before team barrier.
      trace.owner[shared.next]=block;
      ++trace.visits[shared.next];
      for(int tid=0;tid<threads;++tid) {
        // Volatile retains every original integer update, not a closed-form
        // CPU replacement or compiler-strength-reduced heavy loop.
        volatile int* cell=&data_queue[(task.id-offset)*threads+tid];
        if(task.op==SIGNAL_WORK_KERNEL) {
          for(int i=0;i<iterations;++i) { *cell+=threads; ++trace.additions; }
          *cell+=task.id; ++trace.additions;
        }
        if(task.op==SIGNAL_NOTWORK_KERNEL) {
          for(int i=0;i<1;++i) { *cell+=threads; ++trace.additions; }
          *cell+=task.id; ++trace.additions;
        }
      }
      // All lanes complete before this team's next lane-zero claim/publication.
      shared.next=(*consumed)++;
      // Source reads before checking bounds. Exhausted fields are never used;
      // define safe sentinel publication, retaining every counter increment.
      shared.task=shared.next<queue_size ? task_queue[shared.next] : task_t{-1,0};
    }
  } while(any);
}
