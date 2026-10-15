#include "chi2.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#include <string>
#include <stdexcept>
static FILE *dump=nullptr,*progress=nullptr;
static Config config;
static std::vector<ColumnState> actual,previous,oracle;
static std::vector<unsigned char> mask;
static uint64_t bytes_written=0,comparisons=0;
int64_t observer_ns=0;
static void put(const void* p,size_t size,size_t n) {
  if(uint64_t(size)*n>2000000000ULL-bytes_written)throw std::runtime_error("lossless capture exceeded2GB; no sampled PASS permitted");
  if(fwrite(p,size,n,dump)!=n)throw std::runtime_error("capture write failed");
  bytes_written+=uint64_t(size)*n;
}
static void get(FILE* f,void* p,size_t size,size_t n){if(fread(p,size,n,f)!=n)throw std::runtime_error("short oracle");}
static void ready(const char* suffix) {
  if(fflush(dump))throw std::runtime_error("capture flush failed");
  std::string path=std::string(getenv("CHI2_DUMP"))+suffix;FILE* f=fopen(path.c_str(),"wx");
  if(!f)throw std::runtime_error("capture once-ready marker exists or unwritable");
  fprintf(f,"%u %u\n",config.rows,config.cols);fclose(f);
}
ColumnState* capture_begin(const Config& c,const unsigned char* data) {
  const char* path=getenv("CHI2_DUMP");if(!path||!*path)return nullptr;
  config=c;observer_ns=0;bytes_written=comparisons=0;
  const char* opath=getenv("CHI2_ORACLE");
  if(opath&&*opath){FILE* f=fopen(opath,"rb");if(!f)throw std::runtime_error("oracle open failed");DiskHeader h;get(f,&h,sizeof(h),1);if(h.magic!=0x4f434832||h.version!=1||memcmp(&h.config,&c,sizeof(c))||h.bytes!=uint64_t(c.rows)*c.cols)throw std::runtime_error("oracle original config mismatch");oracle.resize(c.cols);get(f,oracle.data(),sizeof(ColumnState),c.cols);fclose(f);}
  dump=fopen(path,"wbx");if(!dump)throw std::runtime_error("CHI2_DUMP must be new");
  const char* log=getenv("CHI2_PROGRESS");if(log&&*log){progress=fopen(log,"wx");if(!progress)throw std::runtime_error("progress path must be new");}
  actual.resize(c.cols);previous.resize(c.cols);mask.resize((size_t(c.cols)+7)/8);
  DiskHeader header={0x43484932,1,c,uint64_t(c.rows)*c.cols};put(&header,sizeof(header),1);put(data,1,header.bytes);ready(".input-ready");
  return actual.data();
}
void capture_call(const float* results,unsigned iteration) {
  if(!dump)return;
  auto start=std::chrono::high_resolution_clock::now();
  unsigned changed=0;std::fill(mask.begin(),mask.end(),0);
  for(unsigned c=0;c<config.cols;++c){
    if(memcmp(&results[c],&actual[c].value,4)||!std::isfinite(results[c]))throw std::runtime_error("actual result/state nonfinite or inconsistent");
    if(!oracle.empty()){comparisons+=7;if(memcmp(&actual[c],&oracle[c],sizeof(ColumnState)))throw std::runtime_error("actual sourceFP32/counts differ from full source+independent oracle");}
    if(iteration==0||memcmp(&actual[c],&previous[c],sizeof(ColumnState))){mask[c/8]|=static_cast<unsigned char>(1u<<(c%8));++changed;}
  }
  uint32_t record[4]={2,iteration,changed,iteration==0?0u:uint32_t(mask.size())};put(record,4,4);put(&work,sizeof(work),1);
  if(iteration==0)put(actual.data(),sizeof(ColumnState),actual.size());
  else {put(mask.data(),1,mask.size());for(unsigned c=0;c<config.cols;++c)if(mask[c/8]&(1u<<(c%8)))put(&actual[c],sizeof(ColumnState),1);}
  previous=actual;
  if(progress&&(iteration<2||(iteration+1)%10==0||iteration+1==config.repeat)){
    fprintf(progress,"call=%u/%u actual_columns=%u source_and_independent_oracle=%s field_comparisons=%llu reads=%llu changed_lossless_records=%u\n",iteration+1,config.repeat,config.cols,oracle.empty()?"NOT_REQUESTED":"PASS",(unsigned long long)comparisons,(unsigned long long)work.reads,changed);fflush(progress);
  }
  if(iteration==0)ready(".first-call-ready");
  observer_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now()-start).count();
}
void capture_end(const float* reference,int errors) {
  if(!dump)return;
  uint32_t end[3]={3,uint32_t(errors),config.repeat};put(end,4,3);put(reference,4,config.cols);put(&work,sizeof(work),1);put(&comparisons,8,1);
  FILE* f=dump;dump=nullptr;if(fclose(f))throw std::runtime_error("capture close failed");if(progress){fclose(progress);progress=nullptr;}
}
