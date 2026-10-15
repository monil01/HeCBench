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

#ifndef TQS_CONFIG_H
#define TQS_CONFIG_H
#include "support/task.h"
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cerrno>
#include <cstring>
#include <unistd.h>
#include <vector>
#include <string>
#include <sstream>
#include <fstream>
#include <cstdint>
struct Params {
  int n_gpu_threads=64,n_gpu_blocks=320,n_threads=1,n_warmup=5,n_reps=1000;
  const char* file_name="input/patternsNP100NB512FB25.txt";
  int pattern=1,pool_size=3200,queue_size=320,iterations=1000;
};
static void usage() {
  fprintf(stderr,"Usage: ./main [-f patterns] [-i lanes=64] [-g teams=320] [-t unused_host_threads=1]\n"
    " [-w warmups=5] [-r reps=1000] [-k zero_based_pattern=1] [-s pool=3200] [-q queue=320] [-n heavy_iterations=1000]\n");
}
static bool integer(const char* s,int& value,bool zero_allowed=false) {
  errno=0; char* end;
  long n=strtol(s,&end,10);
  if(errno || !*s || *end || n<(zero_allowed ? 0 : 1) || n>INT_MAX) return false;
  value=(int)n; return true;
}
[[maybe_unused]] static bool parse(int argc,char** argv,Params& p) {
  int opt;
  while((opt=getopt(argc,argv,"hi:g:t:w:r:f:k:s:q:n:"))!=-1) {
    bool ok=true;
    switch(opt) {
      case 'h': usage(); std::exit(0);
      case 'i': ok=integer(optarg,p.n_gpu_threads); break;
      case 'g': ok=integer(optarg,p.n_gpu_blocks); break;
      case 't': ok=integer(optarg,p.n_threads); break;
      case 'w': ok=integer(optarg,p.n_warmup,true); break;
      case 'r': ok=integer(optarg,p.n_reps); break;
      case 'f': p.file_name=optarg; break;
      case 'k': ok=integer(optarg,p.pattern,true); break;
      case 's': ok=integer(optarg,p.pool_size); break;
      case 'q': ok=integer(optarg,p.queue_size); break;
      case 'n': ok=integer(optarg,p.iterations,true); break;
      default: return false;
    }
    if(!ok) return false;
  }
  return optind==argc && p.n_gpu_threads<=256 &&
    (int64_t)p.n_reps+p.n_warmup<=INT_MAX &&
    (int64_t)p.pool_size*p.n_gpu_threads<=INT_MAX &&
    (int64_t)p.queue_size*p.n_gpu_threads<=INT_MAX &&
    (int64_t)p.queue_size+p.n_gpu_blocks<=INT_MAX &&
    (int64_t)p.iterations*p.n_gpu_threads+p.pool_size-1<=INT_MAX;
}
static bool patterns(const char* path,std::vector<int>& all) {
  std::ifstream file(path);
  if(!file) return false;
  std::string line; all.clear();
  while(std::getline(file,line)) {
    std::istringstream row(line);
    for(int k=0;k<512;++k) {
      int bit;
      if(!(row>>bit) || (bit!=0 && bit!=1)) return false;
      all.push_back(bit);
    }
    std::string extra;
    if(row>>extra) return false;
  }
  return !all.empty() && all.size()<=INT_MAX;
}
[[maybe_unused]] static bool setup(const Params& p,std::vector<int>& all,std::vector<int>& pattern,
                  std::vector<task_t>& tasks) {
  if(!patterns(p.file_name,all) || (size_t)p.pattern>=all.size()/512) return false;
  pattern.resize(p.pool_size); tasks.resize(p.pool_size);
  for(int i=0;i<p.pool_size;++i) {
    pattern[i]=all[(size_t)p.pattern*512+i%512];
    tasks[i]={i,pattern[i]==1 ? SIGNAL_WORK_KERNEL : SIGNAL_NOTWORK_KERNEL};
  }
  return true;
}
[[maybe_unused]] static void put(FILE* file,const void* data,size_t bytes) {
  if(fwrite(data,1,bytes,file)!=bytes) { fprintf(stderr,"capture write failed\n"); std::exit(2); }
}
#endif
