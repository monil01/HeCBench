#include "rotate.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <stdexcept>
struct Frame{std::vector<float> values;};
static FILE *capture=nullptr,*progress=nullptr;
static Header config;
static const float *addresses[2];
static std::vector<float> initial;
static std::vector<Frame> frames;
static uint64_t checked[2]={0,0},written=0;
int64_t observer_ns=0;
static void put(const void* p,size_t bytes){if(bytes>2000000000ULL-written||fwrite(p,1,bytes,capture)!=bytes)throw std::runtime_error("lossless capture write/2GB budget failed");written+=bytes;}
void observe_begin(float* source,float* timed,int n,int repeat){
  const char* path=getenv("ROTATE_CAPTURE");if(!path||!*path)return;
  size_t count=size_t(n)*n;
  validate_initial(timed,n);
  if(memcmp(source,timed,count*4))throw std::runtime_error("actual source/production initial inputs differ");
  initial.assign(timed,timed+count);addresses[0]=source;addresses[1]=timed;
  capture=fopen(path,"wbx");if(!capture)throw std::runtime_error("ROTATE_CAPTURE must be new");
  const char* log=getenv("ROTATE_PROGRESS");if(log&&*log){progress=fopen(log,"wx");if(!progress)throw std::runtime_error("ROTATE_PROGRESS must be new");}
  config={0x4d523031,1,unsigned(n),unsigned(repeat)};written=0;put(&config,sizeof(config));put(timed,count*4);
}
void observe_call(const float* actual,unsigned stage,unsigned step){
  if(!capture)return;
  auto start=std::chrono::steady_clock::now();
  if(stage>1||actual!=addresses[stage])throw std::runtime_error("source in-place pointer identity changed");
  validate_coordinates(actual,initial.data(),config.n,step+1);
  size_t count=initial.size();checked[stage]+=count;
  // LOSSLESS observer-only raw-frame deduplication. It uses whole-matrix bytes,
  // NOT step%4 or a permutation table. Production/reference never read frames.
  unsigned id=0;for(;id<frames.size();++id)if(!memcmp(actual,frames[id].values.data(),count*4))break;
  bool is_new=id==frames.size();
  if(is_new){if(frames.size()==4)throw std::runtime_error("unexpected fifth unique state; no sampled/falsePASS allowed");Frame f;f.values.assign(actual,actual+count);frames.push_back(std::move(f));}
  Record rec={stage,step,id,unsigned(is_new),source_calls,work};put(&rec,sizeof(rec));if(is_new)put(actual,count*4);
  if(progress&&(step==0||(step+1)%10==0||step+1==config.repeat)){
    fprintf(progress,"stage=%s call=%u/%u ALLcells=%zu coordinate_bits=PASS unique_raw_frames=%zu checked_source=%llu checked_production=%llu physical_source_calls=%llu physical_production_calls=%llu cycles=%llu\n",stage?"production":"sourceCPU",step+1,config.repeat,count,frames.size(),(unsigned long long)checked[0],(unsigned long long)checked[1],(unsigned long long)source_calls,(unsigned long long)work.calls,(unsigned long long)work.cycles);fflush(progress);fflush(capture);
  }
  observer_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
}
void observe_end(bool error){if(!capture)return;Receipt end={3,unsigned(error),unsigned(frames.size()),0,source_calls,checked[0],checked[1],work};put(&end,sizeof(end));FILE* f=capture;capture=nullptr;if(fclose(f))throw std::runtime_error("capture close failed");if(progress){fclose(progress);progress=nullptr;}}
