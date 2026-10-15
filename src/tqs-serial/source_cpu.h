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

#ifndef TQS_SOURCE_CPU_H
#define TQS_SOURCE_CPU_H
#include "kernel.h"
// Validation-only replay of the original lane bodies and atomic/barrier phases.
// Separate next/task arrays rather than production TeamState storage.
static void source_cpu(const task_t* queue,int* data,int& consumed,int blocks,int lanes,
                       int iterations,int offset,int count,QueueTrace& result) {
  std::vector<int> next(blocks);
  std::vector<task_t> task(blocks);
  std::fill(result.owner.begin(),result.owner.end(),-1);
  std::fill(result.visits.begin(),result.visits.end(),0);
  result.additions=0;
  for(int b=0;b<blocks;++b) {
    next[b]=consumed++;
    if(next[b]<count) task[b]=queue[next[b]];
    else task[b]={-1,0};
  }
  bool more=true;
  while(more) {
    more=false;
    for(int b=0;b<blocks;++b) {
      if(next[b]>=count) continue;
      more=true;
      result.owner[next[b]]=b; ++result.visits[next[b]];
      for(int tid=0;tid<lanes;++tid) {
        volatile int* target=&data[(task[b].id-offset)*lanes+tid];
        if(task[b].op==SIGNAL_WORK_KERNEL) {
          for(int i=0;i<iterations;++i) { *target+=lanes; ++result.additions; }
          *target+=task[b].id; ++result.additions;
        }
        if(task[b].op==SIGNAL_NOTWORK_KERNEL) {
          for(int i=0;i<1;++i) { *target+=lanes; ++result.additions; }
          *target+=task[b].id; ++result.additions;
        }
      }
      next[b]=consumed++;
      if(next[b]<count) task[b]=queue[next[b]];
      else task[b]={-1,0};
    }
  }
  for(int b=0;b<blocks;++b) result.team[b]={next[b],task[b]};
}
#endif
