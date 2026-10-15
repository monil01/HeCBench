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

#include "config.h"
#include "kernel.h"
#include "support/verify.h"
#include <algorithm>
#include <chrono>
static_assert(sizeof(task_t)==2*sizeof(int),"capture task ABI");
static_assert(sizeof(TeamState)==3*sizeof(int),"capture team ABI");
int main(int argc,char** argv) {
  Params p;
  if(!parse(argc,argv,p)) { usage(); return 1; }
  std::vector<int> all,pattern;
  std::vector<task_t> tasks;
  if(!setup(p,all,pattern,tasks)) { fprintf(stderr,"Unable to read complete pattern file/index\n"); return 1; }
  std::vector<task_t> host_queue(p.queue_size),device_queue(p.queue_size);
  std::vector<int> pool((size_t)p.pool_size*p.n_gpu_threads,0);
  std::vector<int> host_data((size_t)p.queue_size*p.n_gpu_threads,0),device_data(host_data.size(),0);
  const int host_consumed=0;
  int device_consumed=0;
  QueueTrace trace(p.n_gpu_blocks,p.queue_size);
  FILE* capture=nullptr;
  if(const char* path=getenv("TQS_CAPTURE")) {
    capture=fopen(path,"wb");
    if(!capture) return 2;
    int header[11]={0x54515331,p.n_gpu_threads,p.n_gpu_blocks,p.n_threads,p.n_warmup,
      p.n_reps,p.pattern,p.pool_size,p.queue_size,p.iterations,(int)all.size()};
    put(capture,header,sizeof header);
    put(capture,all.data(),all.size()*sizeof(int));
    put(capture,pattern.data(),pattern.size()*sizeof(int));
    put(capture,tasks.data(),tasks.size()*sizeof(task_t));
  }
  using clock=std::chrono::steady_clock;
  long long excluded=0;
  auto start=clock::now();
  for(int rep=0;rep<p.n_reps+p.n_warmup;++rep) {
    std::fill(pool.begin(),pool.end(),0);
    int written=0;
    for(int offset=0;offset<p.pool_size;offset+=p.queue_size) {
      int count=std::min(p.queue_size,p.pool_size-offset);
      host_insert_tasks(host_queue.data(),host_data.data(),tasks.data(),pool.data(),
                        &written,count,offset,p.n_gpu_threads);
      std::memcpy(device_queue.data(),host_queue.data(),count*sizeof(task_t));
      device_consumed=host_consumed; // Original target update uploads unchanged host0.
      std::memcpy(device_data.data(),host_data.data(),(size_t)count*p.n_gpu_threads*sizeof(int));
      if(capture) {
        auto a=clock::now();
        int record[6]={rep,offset,count,written,host_consumed,device_consumed};
        put(capture,record,sizeof record);
        put(capture,host_queue.data(),count*sizeof(task_t));
        put(capture,device_queue.data(),count*sizeof(task_t));
        put(capture,host_data.data(),(size_t)count*p.n_gpu_threads*sizeof(int));
        put(capture,device_data.data(),(size_t)count*p.n_gpu_threads*sizeof(int));
        excluded+=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-a).count();
      }
      call_TaskQueue_gpu(p.n_gpu_blocks,p.n_gpu_threads,device_queue.data(),device_data.data(),
                         &device_consumed,p.iterations,offset,count,trace);
      std::memcpy(&pool[(size_t)offset*p.n_gpu_threads],device_data.data(),
                  (size_t)count*p.n_gpu_threads*sizeof(int));
      if(capture) {
        auto a=clock::now();
        put(capture,&device_consumed,sizeof device_consumed);
        put(capture,&trace.additions,sizeof trace.additions);
        put(capture,trace.team.data(),trace.team.size()*sizeof(TeamState));
        put(capture,trace.owner.data(),count*sizeof(int));
        put(capture,trace.visits.data(),count*sizeof(int));
        put(capture,device_data.data(),(size_t)count*p.n_gpu_threads*sizeof(int));
        excluded+=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-a).count();
      }
    }
    if(capture) {
      auto a=clock::now();
      int record[2]={rep,written};
      put(capture,record,sizeof record);
      put(capture,pool.data(),pool.size()*sizeof(int));
      excluded+=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-a).count();
    }
  }
  auto end=clock::now();
  auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count()-excluded;
  printf("Total task execution time for %d iterations: %f (ms)\n",p.n_reps+p.n_warmup,time*1e-6f);
  if(capture && fclose(capture)!=0) return 2;
  if(!verify(pool.data(),pattern.data(),p.pool_size,p.iterations,p.n_gpu_threads)) return 3;
  printf("Test Passed\n");
  return 0;
}
