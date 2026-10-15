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
#include "source_cpu.h"
#include "support/verify.h"
#include <algorithm>
#include <numeric>

static void require(bool value,const char* what) {
  if(!value) { fprintf(stderr,"accuracy FAIL: %s\n",what); std::exit(3); }
}
static void get(FILE* file,void* output,size_t bytes) {
  require(fread(output,1,bytes,file)==bytes,"complete capture data");
}
static void same(const void* a,const void* b,size_t bytes,const char* what) {
  require(bytes==0 || std::memcmp(a,b,bytes)==0,what);
}
static void trace_math(const task_t* tasks,const int* before,const int* after,
                       int n,int lanes,int blocks,int offset,int iterations,
                       int consumed,const QueueTrace& trace) {
  require(consumed==n+blocks,"one valid claim/task plus one terminal claim/team");
  uint64_t updates=0;
  for(int pos=0;pos<n;++pos) {
    require(trace.owner[pos]==pos%blocks && trace.visits[pos]==1,"canonical ownership and exact-once queue coverage");
    int row=tasks[pos].id-offset;
    require(row>=0 && row<n,"task id bounds");
    int steps=tasks[pos].op==SIGNAL_WORK_KERNEL ? iterations : 1;
    updates+=(uint64_t)lanes*(steps+1);
    for(int lane=0;lane<lanes;++lane) {
      int64_t expected=(int64_t)before[row*lanes+lane]+(int64_t)lanes*steps+tasks[pos].id;
      require(after[row*lanes+lane]==expected,"independent affine task mathematics");
    }
  }
  require(trace.additions==updates,"actual repeated-addition operation counter");
  for(int b=0;b<blocks;++b) {
    int last=n+blocks-1;
    int terminal=last-((last-b)%blocks);
    require(trace.team[b].next==terminal && terminal>=n,"exhausted per-team next-claim state");
    require(trace.team[b].task.id==-1 && trace.team[b].task.op==0,"guarded exhausted publication sentinel");
  }
}
static void exact_trace(const QueueTrace& a,const QueueTrace& b,int count) {
  require(a.additions==b.additions,"source CPU operation counter");
  same(a.team.data(),b.team.data(),a.team.size()*sizeof(TeamState),"every source CPU team terminal state");
  same(a.owner.data(),b.owner.data(),count*sizeof(int),"every source CPU task owner");
  same(a.visits.data(),b.visits.data(),count*sizeof(int),"every source CPU task visit");
}
static void fixtures() {
  unsigned long long cases=0;
  for(int n=0;n<=4;++n) {
    std::vector<int> order(n); std::iota(order.begin(),order.end(),0);
    do {
      for(int bits=0;bits<(1<<n);++bits)
        for(int blocks=1;blocks<=5;++blocks)
          for(int lanes: {1,3})
            for(int iterations: {0,1,4}) {
              int offset=7;
              std::vector<task_t> tasks(n);
              for(int j=0;j<n;++j) tasks[j]={offset+order[j],(bits&(1<<order[j])) ? 1 : 2};
              std::vector<int> guarded((size_t)n*lanes+2,123456789);
              for(int i=0;i<n*lanes;++i) guarded[i+1]=(i%5)-2;
              std::vector<int> before(guarded.begin()+1,guarded.end()-1),ref=before;
              QueueTrace actual(blocks,n),expected(blocks,n);
              int a=0,b=0;
              call_TaskQueue_gpu(blocks,lanes,tasks.data(),guarded.data()+1,&a,iterations,offset,n,actual);
              source_cpu(tasks.data(),ref.data(),b,blocks,lanes,iterations,offset,n,expected);
              require(guarded.front()==123456789 && guarded.back()==123456789,"queue data boundary canaries");
              same(guarded.data()+1,ref.data(),ref.size()*sizeof(int),"source CPU exhaustive outputs");
              require(a==b,"source CPU consumed counter"); exact_trace(actual,expected,n);
              trace_math(tasks.data(),before.data(),guarded.data()+1,n,lanes,blocks,offset,iterations,a,actual);
              ++cases;
            }
    } while(std::next_permutation(order.begin(),order.end()));
  }
  // Known zero-heavy, light, global-id and wide-lane limiting cases.
  for(int lanes: {64,255,256}) {
    task_t tasks[2]={{512,1},{513,2}};
    std::vector<int> before(2*lanes,0),after=before;
    QueueTrace trace(3,2);
    int counter=0;
    call_TaskQueue_gpu(3,lanes,tasks,after.data(),&counter,0,512,2,trace);
    require(after[0]==512 && after[lanes]==513+lanes,"zero-heavy and one-step light known math");
    trace_math(tasks,before.data(),after.data(),2,lanes,3,512,0,counter,trace);
    ++cases;
  }
  printf("fixtures PASS: %llu exhaustive queue permutations/op patterns/teams/lanes/iterations plus boundary limits\n",cases);
}
static void independent_patterns(const char* path,const std::vector<int>& all) {
  FILE* file=fopen(path,"r"); require(file!=nullptr,"independent pattern open");
  for(int expected:all) {
    int value; require(fscanf(file,"%d",&value)==1 && value==expected,"all actual independent pattern entries");
  }
  int extra;
  require(fscanf(file,"%d",&extra)==EOF,"independent pattern full size");
  fclose(file);
}
int main(int argc,char** argv) {
  fixtures();
  if(argc==1) return 0;
  if(argc==3 && strcmp(argv[1],"--input")==0) {
    std::vector<int> all;
    require(patterns(argv[2],all),"full input shape/binary validation");
    independent_patterns(argv[2],all);
    printf("input PASS: %zu rows/%zu binary entries\n",all.size()/512,all.size());
    return 0;
  }
  require(argc==3,"accuracy patternfile capture");
  FILE* file=fopen(argv[2],"rb"); require(file!=nullptr,"capture open");
  int h[11]; get(file,h,sizeof h);
  require(h[0]==0x54515331,"capture magic");
  Params p;
  p.n_gpu_threads=h[1]; p.n_gpu_blocks=h[2]; p.n_threads=h[3]; p.n_warmup=h[4];
  p.n_reps=h[5]; p.pattern=h[6]; p.pool_size=h[7]; p.queue_size=h[8]; p.iterations=h[9];
  require(h[10]>0 && h[10]%512==0 && p.pool_size>0 && p.queue_size>0 && p.n_gpu_blocks>0,"capture dimensions");
  std::vector<int> all(h[10]),pattern(p.pool_size);
  std::vector<task_t> tasks(p.pool_size);
  get(file,all.data(),all.size()*sizeof(int));
  get(file,pattern.data(),pattern.size()*sizeof(int)); get(file,tasks.data(),tasks.size()*sizeof(task_t));
  independent_patterns(argv[1],all);
  for(int i=0;i<p.pool_size;++i) {
    require(pattern[i]==all[(size_t)p.pattern*512+i%512],"selected row/pool pattern repetition");
    require(tasks[i].id==i && tasks[i].op==(pattern[i]==1 ? 1 : 2),"all input tasks/id/op");
  }
  unsigned long long batches=0,actual_tasks=0,cells=0,additions=0;
  std::vector<int> expected_pool((size_t)p.pool_size*p.n_gpu_threads),actual_pool(expected_pool.size());
  QueueTrace source_trace(p.n_gpu_blocks,p.queue_size),trace(p.n_gpu_blocks,p.queue_size);
  for(int rep=0;rep<p.n_warmup+p.n_reps;++rep) {
    std::fill(expected_pool.begin(),expected_pool.end(),0);
    for(int offset=0;offset<p.pool_size;offset+=p.queue_size) {
      int count=std::min(p.queue_size,p.pool_size-offset);
      int record[6]; get(file,record,sizeof record);
      require(record[0]==rep && record[1]==offset && record[2]==count &&
        record[3]==offset+count && record[4]==0 && record[5]==0,"actual host enqueue/written/reset counters");
      std::vector<task_t> host(count),device(count);
      std::vector<int> host_input((size_t)count*p.n_gpu_threads),device_input(host_input.size());
      get(file,host.data(),count*sizeof(task_t)); get(file,device.data(),count*sizeof(task_t));
      get(file,host_input.data(),host_input.size()*sizeof(int));
      get(file,device_input.data(),device_input.size()*sizeof(int));
      same(host.data(),tasks.data()+offset,count*sizeof(task_t),"all actual host enqueued tasks");
      same(device.data(),host.data(),count*sizeof(task_t),"all actual device task uploads");
      same(host_input.data(),expected_pool.data()+(size_t)offset*p.n_gpu_threads,host_input.size()*sizeof(int),"source host queue input data");
      same(device_input.data(),host_input.data(),host_input.size()*sizeof(int),"actual device input publication");
      int consumed; get(file,&consumed,sizeof consumed);
      get(file,&trace.additions,sizeof trace.additions);
      get(file,trace.team.data(),trace.team.size()*sizeof(TeamState));
      get(file,trace.owner.data(),count*sizeof(int)); get(file,trace.visits.data(),count*sizeof(int));
      std::vector<int> output(host_input.size()),source_output=device_input;
      get(file,output.data(),output.size()*sizeof(int));
      int ref_consumed=0;
      source_cpu(device.data(),source_output.data(),ref_consumed,p.n_gpu_blocks,
                 p.n_gpu_threads,p.iterations,offset,count,source_trace);
      require(consumed==ref_consumed,"all actual source consumed counters");
      same(output.data(),source_output.data(),output.size()*sizeof(int),"all actual source CPU lane outputs");
      exact_trace(trace,source_trace,count);
      trace_math(device.data(),device_input.data(),output.data(),count,p.n_gpu_threads,
                 p.n_gpu_blocks,offset,p.iterations,consumed,trace);
      std::copy(source_output.begin(),source_output.end(),expected_pool.begin()+(size_t)offset*p.n_gpu_threads);
      ++batches; actual_tasks+=count; cells+=output.size(); additions+=trace.additions;
    }
    int record[2]; get(file,record,sizeof record);
    require(record[0]==rep && record[1]==p.pool_size,"final repetition host written state");
    get(file,actual_pool.data(),actual_pool.size()*sizeof(int));
    same(actual_pool.data(),expected_pool.data(),actual_pool.size()*sizeof(int),"full actual host output pool");
    require(verify(actual_pool.data(),pattern.data(),p.pool_size,p.iterations,p.n_gpu_threads),"native all heavy/light lanes");
    if(rep%100==0 || rep==p.n_reps+p.n_warmup-1) {
      printf("repeat%d all task/output/counter/state/source/math PASS\n",rep); fflush(stdout);
    }
  }
  require(fgetc(file)==EOF,"capture no trailing bytes"); fclose(file);
  printf("PASS: %d physical repetitions, %llu batches, %llu actual tasks, %llu lane outputs plus same full host pools, %llu scalar additions\n",
    p.n_warmup+p.n_reps,batches,actual_tasks,cells,additions);
}
